"""
松树完整分析（双权重最终版）+ 地区标注 + 地区平均得分
全局特征：整图线描图 FG‑CLIP 768维 + 文本投影融合 (α=0.7)
局部权重1：树干粗细 [0.95, 1.05]
局部权重2：松针簇形态 [0.95, 1.05]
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

# ==================== 模型 ====================
local_model_path = "E:\\文献\\CLIP-main\\fg-clip2-base-local"
if not os.path.exists(local_model_path):
    snapshot_download(repo_id="qihoo360/fg-clip2-base", local_dir=local_model_path,
                      local_dir_use_symlinks=False, resume_download=True)
fg_model = AutoModelForCausalLM.from_pretrained(local_model_path, trust_remote_code=True).to(device)
image_processor = AutoImageProcessor.from_pretrained(local_model_path)

clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

SIGMA = 0.3
ALPHA = 0.7
extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

attribute_prompts = [
    "松树，主干挺直，枝杈分明",
    "主干两侧分生平展大枝，每枝又出数组小枝",
    "小枝末端以簇点表现松针，树冠呈卵状圆锥形",
    "松针簇生，先端尖，四季常青"
]

TRUNK_BBOX = {
    "东壁南侧甬道.png": (0.432, 0.764, 0.529, 0.853),
    "西披.png": (0.578, 0.708, 0.685, 0.818),
    "8 隋 莫 420 窟.JPG": (0.273, 0.508, 0.300, 0.567),
    "北魏 孝子石棺.JPG": (0.440, 0.741, 0.506, 0.858),
    "南朝 南京狮子冲画像砖.JPG": (0.426, 0.803, 0.505, 0.913),
    "南朝 西善桥画像砖.JPG": (0.758, 0.871, 0.832, 0.951),
    "南朝 邓县画像砖.JPG": (0.478, 0.649, 0.514, 0.782),
    "唐 兴教寺捣练图.JPG": (0.498, 0.567, 0.599, 0.703),
    "榆林窟29窟西夏.png": (0.496, 0.568, 0.545, 0.598),
    "隋 莫高窟276窟.JPG": (0.464, 0.492, 0.552, 0.635),
}

PINE_NEEDLE_BBOX = {
    "东壁南侧甬道.png": (0.305, 0.036, 0.757, 0.131),
    "西披.png": (0.350, 0.165, 0.702, 0.236),
    "8 隋 莫 420 窟.JPG": (0.868, 0.329, 0.958, 0.479),
    "北魏 孝子石棺.JPG": (0.445, 0.094, 0.726, 0.314),
    "南朝 南京狮子冲画像砖.JPG": (0.305, 0.020, 0.540, 0.107),
    "南朝 西善桥画像砖.JPG": (0.419, 0.001, 0.823, 0.117),
    "南朝 邓县画像砖.JPG": (0.238, 0.075, 0.475, 0.170),
    "唐 兴教寺捣练图.JPG": (0.641, 0.251, 0.931, 0.401),
    "榆林窟29窟西夏.png": (0.472, 0.161, 0.614, 0.253),
    "隋 莫高窟276窟.JPG": (0.259, 0.159, 0.357, 0.307),
}

# ==================== 地区分类 ====================
REGION_MAP = {
    "8 隋 莫 420 窟.JPG": "敦煌",
    "隋 莫高窟276窟.JPG": "敦煌",
    "北魏 孝子石棺.JPG": "洛阳/河洛",
    "南朝 南京狮子冲画像砖.JPG": "南朝",
    "南朝 西善桥画像砖.JPG": "南朝",
    "南朝 邓县画像砖.JPG": "南朝",
    "唐 兴教寺捣练图.JPG": "长安",
    "榆林窟29窟西夏.png": "敦煌",
}

ORIG_NAMES = ["东壁南侧甬道.png", "西披.png"]
COMP_NAMES = [n for n in TRUNK_BBOX.keys() if n not in ORIG_NAMES]

search_folders = ["松树原图", "松树其他地区图"]
name_to_path = {}
for folder in search_folders:
    if not os.path.exists(folder): continue
    for fname in os.listdir(folder):
        if fname.lower().endswith(extensions):
            name_to_path[fname] = os.path.join(folder, fname)

def crop_to_lineart(img_path, bbox):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x1,y1,x2,y2 = int(w*bbox[0]), int(h*bbox[1]), int(w*bbox[2]), int(h*bbox[3])
    crop = img.crop((x1,y1,x2,y2))
    gray = np.array(crop.convert("L"))
    binary = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,11,2)
    binary = 255 - binary
    return Image.fromarray(cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB))

def extract_fg_global(img_path):
    lineart = crop_to_lineart(img_path, (0,0,1,1))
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

def map_weight(sim, sim_min, sim_max):
    if sim_max - sim_min < 1e-8: return 1.0
    return 0.95 + (sim - sim_min) / (sim_max - sim_min) * 0.10

# ==================== 主程序 ====================
print("加载图像...")
orig_paths = [name_to_path[n] for n in ORIG_NAMES if n in name_to_path]
comp_paths = [name_to_path[n] for n in COMP_NAMES if n in name_to_path]
valid_comp_names = [n for n in COMP_NAMES if n in name_to_path]

orig_visual = np.array([extract_fg_global(p) for p in orig_paths])
text_feat_512 = extract_clip_text_features(attribute_prompts)
text_feat_512 = text_feat_512 / (np.linalg.norm(text_feat_512)+1e-8)
proj_matrix = fit_projection(np.tile(text_feat_512, (len(orig_visual), 1)), orig_visual, alpha_reg=0.1)
text_feat_768 = apply_projection(text_feat_512, proj_matrix)
text_feat_768 = text_feat_768 / (np.linalg.norm(text_feat_768)+1e-8)

orig_fused = ALPHA * orig_visual + (1-ALPHA) * text_feat_768
orig_fused = orig_fused / (np.linalg.norm(orig_fused, axis=1, keepdims=True)+1e-8)
prototype = np.mean(orig_fused, axis=0); prototype /= np.linalg.norm(prototype)+1e-8

comp_visual = np.array([extract_fg_global(p) for p in comp_paths])
comp_fused = ALPHA * comp_visual + (1-ALPHA) * text_feat_768
comp_fused = comp_fused / (np.linalg.norm(comp_fused, axis=1, keepdims=True)+1e-8)
global_sims = prototype @ comp_fused.T

trunk_feats = {}
for name in ORIG_NAMES + valid_comp_names:
    path = name_to_path.get(name)
    if path and name in TRUNK_BBOX:
        trunk_feats[name] = extract_lineart_feature(path, TRUNK_BBOX[name])
orig_trunk = [trunk_feats[n] for n in ORIG_NAMES if n in trunk_feats]
trunk_proto = np.mean(orig_trunk, axis=0); trunk_proto /= np.linalg.norm(trunk_proto)+1e-8
comp_trunk_sims = [np.dot(trunk_feats[n], trunk_proto) for n in valid_comp_names if n in trunk_feats]
trunk_min, trunk_max = (min(comp_trunk_sims), max(comp_trunk_sims)) if comp_trunk_sims else (0,0)

needle_feats = {}
for name in ORIG_NAMES + valid_comp_names:
    path = name_to_path.get(name)
    if path and name in PINE_NEEDLE_BBOX:
        needle_feats[name] = extract_lineart_feature(path, PINE_NEEDLE_BBOX[name])
orig_needle = [needle_feats[n] for n in ORIG_NAMES if n in needle_feats]
needle_proto = np.mean(orig_needle, axis=0); needle_proto /= np.linalg.norm(needle_proto)+1e-8
comp_needle_sims = [np.dot(needle_feats[n], needle_proto) for n in valid_comp_names if n in needle_feats]
needle_min, needle_max = (min(comp_needle_sims), max(comp_needle_sims)) if comp_needle_sims else (0,0)

# 排序
results = []
for i, name in enumerate(valid_comp_names):
    g = global_sims[i]
    ts = np.dot(trunk_feats[name], trunk_proto) if name in trunk_feats else 0
    ns = np.dot(needle_feats[name], needle_proto) if name in needle_feats else 0
    tw = map_weight(ts, trunk_min, trunk_max)
    nw = map_weight(ns, needle_min, needle_max)
    final = g * tw * nw
    region = REGION_MAP.get(name, "其他")
    results.append((name, region, g, tw, nw, final))
results.sort(key=lambda x: x[5], reverse=True)

print("\n表4-24  松树候选样本最终相似度得分排序")
print(f"{'排名':<4} {'样本名称':<35} {'来源地区':<15} {'最终得分':<10} {'全局融合':<10} {'树干权重':<10} {'松针权重':<10}")
print("-" * 95)
for i, (name, region, g, tw, nw, f) in enumerate(results, 1):
    print(f"{i:<4} {name:<35} {region:<15} {f:<10.4f} {g:<10.4f} {tw:<10.4f} {nw:<10.4f}")

# 地区平均得分
region_scores = defaultdict(list)
for name, region, _, _, _, final in results:
    region_scores[region].append(final)

print("\n表4-25  松树各地区候选样本平均最终相似度得分")
print(f"{'来源地区':<20} {'样本数':<6} {'平均最终得分':<12}")
for region, scores in sorted(region_scores.items(), key=lambda x: np.mean(x[1]), reverse=True):
    avg = np.mean(scores)
    print(f"{region:<20} {len(scores):<6} {avg:<12.4f}")