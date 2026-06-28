"""
垂柳窟间对比 + 地区标注 + 地区平均得分
"""
import torch, clip, os, numpy as np, cv2
from PIL import Image
from transformers import AutoModelForCausalLM, AutoImageProcessor
from huggingface_hub import snapshot_download
from sklearn.linear_model import Ridge
from collections import defaultdict

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42); np.random.seed(42)
print(f"使用设备: {device}")

# ==================== 模型加载 ====================
local_model_path = "E:\\文献\\CLIP-main\\fg-clip2-base-local"
if not os.path.exists(local_model_path):
    snapshot_download(repo_id="qihoo360/fg-clip2-base", local_dir=local_model_path,
                      local_dir_use_symlinks=False, resume_download=True)
fg_model = AutoModelForCausalLM.from_pretrained(local_model_path, trust_remote_code=True).to(device)
image_processor = AutoImageProcessor.from_pretrained(local_model_path)

clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

SIGMA = 0.3; ALPHA = 0.7
extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

base_folder = "垂柳原图"
compare_folder = "其他地区垂柳"

attribute_prompts = [
    "枝条多层分级，主干之上有分支，分支之上再生二级分支",
    "柳条先扬后垂，顶部枝条下垂转折弧度大于下部",
    "叶片狭长披针形，互生于小枝，有交叉穿插",
    "小枝排列有欹侧，高低错落，长短参差"
]

# ==================== BBOX（沿用附录C） ====================
BRANCH_HIERARCHY_BBOX = {
    "《涅槃经变》1.png": (0.374, 0.209, 0.861, 0.689),
    "七佛图1.png": (0.210, 0.202, 0.783, 0.835),
    "七佛图2.png": (0.365, 0.264, 0.695, 0.845),
    "东壁右甬道.png": (0.402, 0.111, 0.828, 0.451),
    "涅槃经变2.png": (0.330, 0.223, 0.835, 0.663),
    "司马金龙.jpg": (0.097, 0.176, 0.404, 0.443),
    "孝子石棺.jpg": (0.430, 0.196, 0.667, 0.544),
    "宁懋.png": (0.526, 0.513, 0.798, 0.679),
    "康业墓.jpg": (0.480, 0.218, 0.744, 0.658),
    "莫高窟285窟.png": (0.271, 0.176, 0.421, 0.269),
    "西千佛洞.jpg": (0.346, 0.355, 0.465, 0.460),
    "洛神赋1.png": (0.454, 0.351, 0.725, 0.763),
    "洛神赋2.png": (0.352, 0.281, 0.658, 0.809),
    "洛神赋3.png": (0.462, 0.318, 0.753, 0.647),
    "竹林七贤1.png": (0.283, 0.395, 0.758, 0.782),
    "竹林七贤2.png": (0.420, 0.353, 0.727, 0.824),
}

LEAF_BBOX = {
    "《涅槃经变》1.png": (0.687, 0.140, 0.903, 0.231),
    "七佛图1.png": (0.688, 0.072, 0.869, 0.163),
    "七佛图2.png": (0.640, 0.196, 0.808, 0.320),
    "东壁右甬道.png": (0.168, 0.230, 0.470, 0.369),
    "涅槃经变2.png": (0.796, 0.052, 0.997, 0.173),
    "司马金龙.jpg": (0.381, 0.091, 0.594, 0.265),
    "孝子石棺.jpg": (0.701, 0.020, 0.920, 0.316),
    "宁懋.png": (0.737, 0.279, 0.920, 0.427),
    "康业墓.jpg": (0.261, 0.188, 0.371, 0.327),
    "莫高窟285窟.png": (0.430, 0.493, 0.882, 0.717),
    "西千佛洞.jpg": (0.186, 0.333, 0.290, 0.469),
    "洛神赋1.png": (0.572, 0.286, 0.792, 0.429),
    "洛神赋2.png": (0.614, 0.443, 0.840, 0.584),
    "洛神赋3.png": (0.677, 0.120, 0.905, 0.338),
    "竹林七贤1.png": (0.078, 0.301, 0.135, 0.424),
    "竹林七贤2.png": (0.035, 0.277, 0.229, 0.337),
}

# ==================== 地区分类 ====================
REGION_MAP = {
    "司马金龙.jpg": "洛阳/河洛",
    "孝子石棺.jpg": "洛阳/河洛",
    "宁懋.png": "洛阳/河洛",
    "康业墓.jpg": "长安",
    "莫高窟285窟.png": "敦煌",
    "西千佛洞.jpg": "敦煌",
    "洛神赋1.png": "南朝",
    "洛神赋2.png": "南朝",
    "洛神赋3.png": "南朝",
    "竹林七贤1.png": "南朝",
    "竹林七贤2.png": "南朝",
}

# ==================== 辅助函数 ====================
def load_images(folder):
    paths, names = [], []
    if not os.path.exists(folder): return paths, names
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(extensions):
            paths.append(os.path.join(folder, f))
            names.append(f)
    return paths, names

def load_images_from_folder(folder):
    paths = []
    if not os.path.exists(folder): return paths
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(extensions):
            paths.append(os.path.join(folder, f))
    return paths

def crop_to_lineart(img_path, bbox):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x1,y1,x2,y2 = int(w*bbox[0]), int(h*bbox[1]), int(w*bbox[2]), int(h*bbox[3])
    crop = img.crop((x1,y1,x2,y2))
    gray = np.array(crop.convert("L"))
    binary = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,11,2)
    binary = 255 - binary
    return Image.fromarray(cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB))

def extract_fg_visual(img_path):
    image = Image.open(img_path).convert("RGB")
    inputs = image_processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        feat = fg_model.get_image_features(**inputs)
        feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
    return feat.cpu().numpy().flatten()

def extract_lineart_feature(img_path, bbox, sigma=SIGMA):
    lineart = crop_to_lineart(img_path, bbox)
    cw, ch = lineart.size
    x = np.linspace(-1,1,cw); y = np.linspace(-1,1,ch)
    X,Y = np.meshgrid(x,y)
    mask = np.exp(-(X**2+Y**2)/(2*sigma**2)); mask /= mask.max()
    arr = np.array(lineart).astype(np.float32)
    weighted = (arr * np.stack([mask]*3, axis=-1)).astype(np.uint8)
    inp = preprocess(Image.fromarray(weighted)).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = clip_model.encode_image(inp)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().flatten()

def extract_clip_text_features(prompts):
    text_tokens = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        text_feats = clip_model.encode_text(text_tokens)
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
    return text_feats.mean(dim=0).cpu().numpy()

def fit_projection(src_feats, tgt_feats, alpha_reg=0.1):
    model = Ridge(alpha=alpha_reg, fit_intercept=False)
    model.fit(src_feats, tgt_feats)
    return model.coef_.T

def apply_projection(src_feat, proj_matrix):
    return src_feat @ proj_matrix

# ==================== 主程序 ====================
print("加载图像...")
orig_paths, orig_names = load_images(base_folder)
comp_single_paths, comp_single_names = load_images(compare_folder)

print("提取全局融合特征...")
orig_visual = np.array([extract_fg_visual(p) for p in orig_paths])
text_feat_512 = extract_clip_text_features(attribute_prompts)
text_feat_512 = text_feat_512 / (np.linalg.norm(text_feat_512)+1e-8)
orig_text_feats_512 = np.tile(text_feat_512, (len(orig_visual), 1))
proj_matrix = fit_projection(orig_text_feats_512, orig_visual, alpha_reg=0.1)
text_feat_768 = apply_projection(text_feat_512, proj_matrix)
text_feat_768 = text_feat_768 / (np.linalg.norm(text_feat_768)+1e-8)

orig_fused = ALPHA * orig_visual + (1-ALPHA) * text_feat_768
orig_fused = orig_fused / (np.linalg.norm(orig_fused, axis=1, keepdims=True)+1e-8)
prototype = np.mean(orig_fused, axis=0); prototype /= np.linalg.norm(prototype)+1e-8

print("提取局部线描特征...")
search_folders = ["垂柳原图","其他地区垂柳","其他地区垂柳/洛神赋","其他地区垂柳/竹林七贤"]
name_to_path = {}
for folder in search_folders:
    if not os.path.exists(folder): continue
    for f in os.listdir(folder):
        if f.lower().endswith(extensions):
            name_to_path[f] = os.path.join(folder, f)

branch_feats = {}
leaf_feats = {}
for name in BRANCH_HIERARCHY_BBOX:
    path = name_to_path.get(name)
    if path is None: continue
    branch_feats[name] = extract_lineart_feature(path, BRANCH_HIERARCHY_BBOX[name])
    leaf_feats[name] = extract_lineart_feature(path, LEAF_BBOX[name])

# 枝条锚点
multi_group = ["《涅槃经变》1.png","七佛图1.png","七佛图2.png","东壁右甬道.png","涅槃经变2.png"]
multi_center = np.mean([branch_feats[n] for n in multi_group], axis=0)
multi_center /= np.linalg.norm(multi_center)+1e-8
single_center = branch_feats["莫高窟285窟.png"]
single_center /= np.linalg.norm(single_center)+1e-8

# 叶片锚点
leafy_group = multi_group
leafless_group = ["竹林七贤1.png","竹林七贤2.png","宁懋.png"]
leafy_center = np.mean([leaf_feats[n] for n in leafy_group], axis=0)
leafy_center /= np.linalg.norm(leafy_center)+1e-8
leafless_center = np.mean([leaf_feats[n] for n in leafless_group], axis=0)
leafless_center /= np.linalg.norm(leafless_center)+1e-8

# 自动分类赋权
auto_branch = {}
auto_leaf = {}
auto_twig = {}
for name in BRANCH_HIERARCHY_BBOX:
    if name not in branch_feats: continue
    sm = np.dot(branch_feats[name], multi_center)
    ss = np.dot(branch_feats[name], single_center)
    if sm > ss:
        if sm >= 0.93: auto_branch[name] = 1.05
        elif sm >= 0.88: auto_branch[name] = 1.02
        else: auto_branch[name] = 1.00
    else:
        auto_branch[name] = 0.95

    sl = np.dot(leaf_feats[name], leafy_center)
    sn = np.dot(leaf_feats[name], leafless_center)
    is_leafy = sl > sn
    auto_leaf[name] = 1.05 if is_leafy else 0.95

    if not is_leafy:
        auto_twig[name] = 0.95
    else:
        st = np.dot(leaf_feats[name], leafy_center)
        if st >= 0.92: auto_twig[name] = 1.05
        elif st >= 0.88: auto_twig[name] = 1.02
        else: auto_twig[name] = 0.98

# 对比样本处理
compare_units = []
for p, n in zip(comp_single_paths, comp_single_names):
    compare_units.append(("单张", n, [p]))
for sub in ["洛神赋", "竹林七贤"]:
    fp = os.path.join(compare_folder, sub)
    imgs = load_images_from_folder(fp)
    if imgs:
        compare_units.append(("文件夹", sub, imgs))

results = []
for ut, uname, upaths in compare_units:
    fg_list = [extract_fg_visual(p) for p in upaths]
    fused_list = ALPHA * np.array(fg_list) + (1-ALPHA) * text_feat_768
    fused_list = fused_list / (np.linalg.norm(fused_list, axis=1, keepdims=True)+1e-8)
    combined = np.mean(fused_list, axis=0)
    combined /= np.linalg.norm(combined)+1e-8
    g_sim = np.dot(prototype, combined)
    
    bw = np.mean([auto_branch.get(os.path.basename(p), 1.0) for p in upaths])
    lw = np.mean([auto_leaf.get(os.path.basename(p), 1.0) for p in upaths])
    tw = np.mean([auto_twig.get(os.path.basename(p), 1.0) for p in upaths])
    final = g_sim * bw * lw * tw
    
    # 确定地区
    if uname in REGION_MAP:
        region = REGION_MAP[uname]
    elif ut == "文件夹":
        region = "南朝" if uname in ["洛神赋", "竹林七贤"] else "其他"
    else:
        region = "其他"
    
    results.append((uname, region, g_sim, bw, lw, tw, final))

results.sort(key=lambda x: x[6], reverse=True)

print("\n表4-18  垂柳候选样本最终相似度得分排序")
print(f"{'排名':<4} {'样本名称':<25} {'来源地区':<12} {'最终得分':<8} {'全局融合':<8} {'枝条权重':<8} {'叶片权重':<8} {'参差权重':<8}")
print("-" * 83)
for i, (name, region, g, bw, lw, tw, f) in enumerate(results, 1):
    print(f"{i:<4} {name:<25} {region:<12} {f:<8.4f} {g:<8.4f} {bw:<8.2f} {lw:<8.2f} {tw:<8.2f}")

# 地区平均得分
region_scores = defaultdict(list)
for name, region, _, _, _, _, final in results:
    region_scores[region].append(final)

print("\n表4-19  垂柳各地区候选样本平均最终相似度得分")
print(f"{'来源地区':<15} {'样本数':<6} {'平均最终得分':<12}")
for region, scores in sorted(region_scores.items(), key=lambda x: np.mean(x[1]), reverse=True):
    avg = np.mean(scores)
    print(f"{region:<15} {len(scores):<6} {avg:<12.4f}")