"""
白杨树窟间对比 + 地区标注 + 地区平均得分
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

base_folder = "白杨原图"
compare_folder = "其他地区白杨图"

attribute_prompts = [
    "树冠呈长椭圆形或广圆形，树冠约占整棵树木的二分之一",
    "树干通直纤细，多棵并排而立，间距均匀",
    "叶片狭长披针形，先端尖锐，互生于小枝",
    "树木成排紧密环绕于场景四周，形成围合式布局"
]

# ==================== BBOX（沿用附录B） ====================
FULL_TREE_BBOX = {
    "北壁.png": (0.240, 0.044, 0.984, 0.999),
    "南披《睒子本生》白杨树形象.jpeg": (0.049, 0.126, 0.944, 0.852),
    "南披《睒子本生》白杨树形象2.jpeg": (0.133, 0.082, 0.903, 0.952),
    "南披《睒子本生》白杨树形象3.jpeg": (0.012, 0.183, 0.947, 0.818),
    "南披《睒子本生》白杨树形象4.png": (0.176, 0.121, 0.831, 0.671),
    "西披1.png": (0.187, 0.152, 0.886, 0.835),
    "西披2.png": (0.264, 0.117, 0.962, 0.739),
    "莫高窟.jpg": (0.290, 0.105, 0.810, 0.798),
    "龙门.jpg": (0.548, 0.038, 0.848, 0.677),
}
CROWN_BASE_BBOX = {
    "北壁.png": (0.276, 0.322, 0.368, 0.418),
    "南披《睒子本生》白杨树形象.jpeg": (0.072, 0.419, 0.245, 0.512),
    "南披《睒子本生》白杨树形象2.jpeg": (0.153, 0.471, 0.245, 0.568),
    "南披《睒子本生》白杨树形象3.jpeg": (0.015, 0.623, 0.135, 0.701),
    "南披《睒子本生》白杨树形象4.png": (0.219, 0.433, 0.380, 0.497),
    "西披1.png": (0.203, 0.646, 0.320, 0.716),
    "西披2.png": (0.268, 0.462, 0.427, 0.521),
    "莫高窟.jpg": (0.437, 0.563, 0.584, 0.639),
    "龙门.jpg": (0.579, 0.478, 0.651, 0.548),
}
CROWN_TOP_BBOX = {
    "北壁.png": (0.446, 0.166, 0.670, 0.345),
    "南披《睒子本生》白杨树形象.jpeg": (0.273, 0.115, 0.972, 0.365),
    "南披《睒子本生》白杨树形象2.jpeg": (0.419, 0.030, 0.910, 0.330),
    "南披《睒子本生》白杨树形象3.jpeg": (0.074, 0.157, 0.937, 0.378),
    "南披《睒子本生》白杨树形象4.png": (0.230, 0.114, 0.835, 0.217),
    "西披1.png": (0.234, 0.164, 0.892, 0.272),
    "西披2.png": (0.339, 0.107, 0.962, 0.195),
    "莫高窟.jpg": (0.270, 0.125, 0.577, 0.303),
    "龙门.jpg": (0.553, 0.019, 0.849, 0.109),
}

# ==================== 地区分类 ====================
REGION_MAP = {
    "龙门.jpg": "洛阳/河洛",
    "莫高窟.jpg": "敦煌",
    # 若有其他地区样本，请补充
}

# 若对比文件夹中有更多样本，但未在REGION_MAP中，则归为“其他”

# ==================== 特征提取函数 ====================
def load_images(folder, exclude_list=None):
    paths, names = [], []
    if not os.path.exists(folder): return paths, names
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(extensions) and f not in (exclude_list or []):
            paths.append(os.path.join(folder, f))
            names.append(f)
    return paths, names

def crop_to_lineart(img_path, bbox):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x1,y1,x2,y2 = int(w*bbox[0]), int(h*bbox[1]), int(w*bbox[2]), int(h*bbox[3])
    crop = img.crop((x1,y1,x2,y2))
    gray = np.array(crop.convert("L"))
    binary = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,11,2)
    binary = 255 - binary
    return Image.fromarray(cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB))

def extract_fg_visual_from_lineart(img_path, bbox):
    lineart = crop_to_lineart(img_path, bbox)
    inputs = image_processor(images=lineart, return_tensors="pt").to(device)
    with torch.no_grad():
        feat = fg_model.get_image_features(**inputs)
        feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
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

def extract_center_weighted_feature(img_path, bbox, sigma=SIGMA):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x1,y1,x2,y2 = int(w*bbox[0]), int(h*bbox[1]), int(w*bbox[2]), int(h*bbox[3])
    crop = img.crop((x1,y1,x2,y2))
    cw, ch = crop.size
    x = np.linspace(-1,1,cw); y = np.linspace(-1,1,ch)
    X,Y = np.meshgrid(x,y)
    mask = np.exp(-(X**2+Y**2)/(2*sigma**2)); mask /= mask.max()
    arr = np.array(crop).astype(np.float32)
    weighted = (arr * np.stack([mask]*3, axis=-1)).astype(np.uint8)
    inp = preprocess(Image.fromarray(weighted)).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = clip_model.encode_image(inp)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().flatten()

# ==================== 主程序 ====================
print("加载图像...")
orig_paths, orig_names = load_images(base_folder)
comp_paths, comp_names = load_images(compare_folder)

print("提取全局融合特征...")
orig_visual = np.array([extract_fg_visual_from_lineart(p, FULL_TREE_BBOX[n])
                        for p, n in zip(orig_paths, orig_names) if n in FULL_TREE_BBOX])
text_feat_512 = extract_clip_text_features(attribute_prompts)
text_feat_512 = text_feat_512 / (np.linalg.norm(text_feat_512)+1e-8)
orig_text_feats_512 = np.tile(text_feat_512, (len(orig_visual), 1))
proj_matrix = fit_projection(orig_text_feats_512, orig_visual, alpha_reg=0.1)
text_feat_768 = apply_projection(text_feat_512, proj_matrix)
text_feat_768 = text_feat_768 / (np.linalg.norm(text_feat_768)+1e-8)

orig_fused = ALPHA * orig_visual + (1-ALPHA) * text_feat_768
orig_fused = orig_fused / (np.linalg.norm(orig_fused, axis=1, keepdims=True)+1e-8)
prototype = np.mean(orig_fused, axis=0); prototype /= np.linalg.norm(prototype)+1e-8

comp_visual = np.array([extract_fg_visual_from_lineart(p, FULL_TREE_BBOX[n])
                        for p, n in zip(comp_paths, comp_names) if n in FULL_TREE_BBOX])
comp_fused = ALPHA * comp_visual + (1-ALPHA) * text_feat_768
comp_fused = comp_fused / (np.linalg.norm(comp_fused, axis=1, keepdims=True)+1e-8)
global_sims = prototype @ comp_fused.T

# 树冠底部权重
base_feats = {}
for name in orig_names + comp_names:
    folder = base_folder if name in orig_names else compare_folder
    path = os.path.join(folder, name)
    if name in CROWN_BASE_BBOX:
        base_feats[name] = extract_center_weighted_feature(path, CROWN_BASE_BBOX[name])
orig_base = [base_feats[n] for n in orig_names if n in base_feats]
base_proto = np.mean(orig_base, axis=0); base_proto /= np.linalg.norm(base_proto)+1e-8
orig_base_sims = [np.dot(f, base_proto) for f in orig_base]

top_feats = {}
for name in orig_names + comp_names:
    folder = base_folder if name in orig_names else compare_folder
    path = os.path.join(folder, name)
    if name in CROWN_TOP_BBOX:
        top_feats[name] = extract_center_weighted_feature(path, CROWN_TOP_BBOX[name])
orig_top = [top_feats[n] for n in orig_names if n in top_feats]
top_proto = np.mean(orig_top, axis=0); top_proto /= np.linalg.norm(top_proto)+1e-8
orig_top_sims = [np.dot(f, top_proto) for f in orig_top]

def map_weight(sim, sim_list):
    sim_min, sim_max = min(sim_list), max(sim_list)
    if sim_max - sim_min < 1e-8: return 1.0
    return 0.95 + (sim - sim_min) / (sim_max - sim_min) * 0.10

results = []
for i, name in enumerate(comp_names):
    if name not in FULL_TREE_BBOX: continue
    g = global_sims[i]
    bs = np.dot(base_feats[name], base_proto) if name in base_feats else 0
    ts = np.dot(top_feats[name], top_proto) if name in top_feats else 0
    bw = map_weight(bs, orig_base_sims)
    tw = map_weight(ts, orig_top_sims)
    final = g * bw * tw
    region = REGION_MAP.get(name, "其他")
    results.append((name, region, g, bw, tw, final))

results.sort(key=lambda x: x[5], reverse=True)

print("\n表4-16  白杨树候选样本最终相似度得分排序")
print(f"{'排名':<4} {'样本名称':<30} {'来源地区':<12} {'最终得分':<8} {'全局融合':<8} {'树冠底部权重':<10} {'树冠顶部权重':<10}")
print("-" * 82)
for i, (name, region, g, bw, tw, f) in enumerate(results, 1):
    print(f"{i:<4} {name:<30} {region:<12} {f:<8.4f} {g:<8.4f} {bw:<10.4f} {tw:<10.4f}")

# 地区平均得分
region_scores = defaultdict(list)
for name, region, _, _, _, final in results:
    region_scores[region].append(final)

print("\n表4-17  白杨树各地区候选样本平均最终相似度得分")
print(f"{'来源地区':<15} {'样本数':<6} {'平均最终得分':<12}")
for region, scores in sorted(region_scores.items(), key=lambda x: np.mean(x[1]), reverse=True):
    avg = np.mean(scores)
    print(f"{region:<15} {len(scores):<6} {avg:<12.4f}")