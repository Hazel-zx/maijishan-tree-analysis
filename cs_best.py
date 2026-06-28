"""
丛树窟间对比 + 地区标注 + 地区平均得分（基于附录E）
全局融合 × 树冠形状权重[0.98,1.02] × 树干粗细权重[0.95,1.05]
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
    "树冠呈三角形或广圆形，低矮丛生状",
    "主干直立，分出多簇细枝，成排或分组出现",
    "叶片以点染方式表现，形体简练",
    "多株树木沿地平线排列，形成节奏序列"
]

# ==================== 完整坐标字典 ====================
CROWN_SHAPE_BBOX = {
    "127窟南披A型丛树.jpeg": (0.484, 0.352, 0.525, 0.479),
    "北披1 .42.png": (0.469, 0.539, 0.524, 0.574),
    "北披2.png": (0.504, 0.257, 0.574, 0.365),
    "西披.png": (0.494, 0.297, 0.577, 0.406),
    "莫高窟257窟.JPG": (0.397, 0.231, 0.494, 0.308),
    "莫高窟285窟.JPG": (0.539, 0.225, 0.616, 0.317),
    "西魏 莫高窟285窟.JPG": (0.683, 0.022, 0.718, 0.148),
    "3-4世纪克孜尔118窟.JPG": (0.560, 0.105, 0.689, 0.193),
    "南朝邓县画像砖.JPG": (0.343, 0.015, 0.431, 0.073),
    "北魏元谧石棺.JPG": (0.369, 0.293, 0.444, 0.355),
    "北齐郅县造像碑.JPG": (0.170, 0.218, 0.230, 0.321),
    "孝子石棺.png": (0.253, 0.035, 0.354, 0.100),
    "南披原图.png": (0.178, 0.147, 0.232, 0.242),
    "南披辅助线描.jpg": (0.569, 0.025, 0.645, 0.148),
    "龙门宾阳洞.png": (0.734, 0.041, 0.775, 0.142),
    "孝昌三年宁懋石室.png": (0.240, 0.354, 0.311, 0.462),
    "库木吐拉16窟唐代.png": (0.340, 0.307, 0.415, 0.378),
    "洛神赋图.png": (0.300, 0.089, 0.416, 0.181),
    "北魏孝子石棺.JPG": (0.423, 0.174, 0.554, 0.249),
    "西魏莫高窟285窟.JPG": (0.724, 0.057, 0.782, 0.145),
    "汉内蒙古墓壁画.JPG": (0.091, 0.056, 0.945, 0.343),
    "盛唐 日想观 莫高窟第320窟.png": (0.652, 0.141, 0.745, 0.265),
}

TRUNK_THICKNESS_BBOX = {
    "127窟南披A型丛树.jpeg": (0.066, 0.433, 0.091, 0.492),
    "北披1 .42.png": (0.450, 0.717, 0.496, 0.749),
    "北披2.png": (0.283, 0.596, 0.318, 0.637),
    "西披.png": (0.291, 0.389, 0.350, 0.445),
    "莫高窟257窟.JPG": (0.500, 0.726, 0.535, 0.829),
    "莫高窟285窟.JPG": (0.439, 0.649, 0.556, 0.770),
    "西魏 莫高窟285窟.JPG": (0.325, 0.516, 0.357, 0.558),
    "3-4世纪克孜尔118窟.JPG": (0.641, 0.720, 0.687, 0.795),
    "南朝邓县画像砖.JPG": (0.478, 0.718, 0.528, 0.815),
    "北魏元谧石棺.JPG": (0.359, 0.811, 0.401, 0.896),
    "北齐郅县造像碑.JPG": (0.709, 0.331, 0.744, 0.401),
    "孝子石棺.png": (0.392, 0.229, 0.413, 0.289),
    "南披原图.png": (0.251, 0.421, 0.263, 0.521),
    "南披辅助线描.jpg": (0.211, 0.600, 0.251, 0.717),
    "龙门宾阳洞.png": (0.633, 0.408, 0.679, 0.601),
    "孝昌三年宁懋石室.png": (0.460, 0.670, 0.491, 0.749),
    "库木吐拉16窟唐代.png": (0.309, 0.494, 0.336, 0.538),
    "洛神赋图.png": (0.426, 0.406, 0.454, 0.469),
    "北魏孝子石棺.JPG": (0.367, 0.530, 0.439, 0.623),
    "西魏莫高窟285窟.JPG": (0.221, 0.477, 0.276, 0.555),
    "汉内蒙古墓壁画.JPG": (0.474, 0.702, 0.551, 0.749),
    "盛唐 日想观 莫高窟第320窟.png": (0.223, 0.706, 0.237, 0.740),
}

# ==================== 地区分类（对比样本） ====================
REGION_MAP = {
    "莫高窟257窟.JPG": "敦煌",
    "莫高窟285窟.JPG": "敦煌",
    "西魏 莫高窟285窟.JPG": "敦煌",
    "西魏莫高窟285窟.JPG": "敦煌",
    "盛唐 日想观 莫高窟第320窟.png": "敦煌",
    "南朝邓县画像砖.JPG": "南朝",
    "洛神赋图.png": "南朝",
    "北魏元谧石棺.JPG": "洛阳/河洛",
    "北魏孝子石棺.JPG": "洛阳/河洛",
    "孝子石棺.png": "洛阳/河洛",
    "龙门宾阳洞.png": "洛阳/河洛",
    "孝昌三年宁懋石室.png": "洛阳/河洛",
    "北齐郅县造像碑.JPG": "其他（北齐）",
    "汉内蒙古墓壁画.JPG": "其他",
    "3-4世纪克孜尔118窟.JPG": "西域",
    "库木吐拉16窟唐代.png": "西域",
}

# ==================== 合并分组 ====================
ALL_ORIG_NAMES = [
    "127窟南披A型丛树.jpeg", "北披1 .42.png", "北披2.png", "西披.png",
    "南披原图.png"
]
B_ORIG_LINEART_NAME = "南披辅助线描.jpg"

ALL_COMP_NAMES = [
    "莫高窟257窟.JPG", "莫高窟285窟.JPG", "西魏 莫高窟285窟.JPG",
    "3-4世纪克孜尔118窟.JPG", "南朝邓县画像砖.JPG",
    "北魏元谧石棺.JPG", "北齐郅县造像碑.JPG", "孝子石棺.png",
    "龙门宾阳洞.png", "孝昌三年宁懋石室.png", "库木吐拉16窟唐代.png",
    "洛神赋图.png", "北魏孝子石棺.JPG", "西魏莫高窟285窟.JPG",
    "汉内蒙古墓壁画.JPG",
    "盛唐 日想观 莫高窟第320窟.png"
]

# ==================== 路径映射 ====================
search_folders = [
    "丛树A型原图", "丛树A型其他地区图",
    "丛树B型原图", "丛树B型其他地区图"
]
name_to_path = {}
for folder in search_folders:
    if not os.path.exists(folder):
        continue
    for fname in os.listdir(folder):
        if fname.lower().endswith(extensions):
            name_to_path[fname] = os.path.join(folder, fname)

# ==================== 特征提取函数 ====================
def crop_to_lineart(img_path, bbox):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x1, y1, x2, y2 = int(w*bbox[0]), int(h*bbox[1]), int(w*bbox[2]), int(h*bbox[3])
    crop = img.crop((x1, y1, x2, y2))
    gray = np.array(crop.convert("L"))
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    binary = 255 - binary
    return Image.fromarray(cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB))

def extract_fg_global(img_path):
    lineart = crop_to_lineart(img_path, (0, 0, 1, 1))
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
    x = np.linspace(-1, 1, cw)
    y = np.linspace(-1, 1, ch)
    X, Y = np.meshgrid(x, y)
    mask = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    mask /= mask.max()
    arr = np.array(lineart).astype(np.float32)
    weighted = (arr * np.stack([mask]*3, axis=-1)).astype(np.uint8)
    inp = preprocess(Image.fromarray(weighted)).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = clip_model.encode_image(inp)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().flatten()

def map_crown_weight(sim, sim_min, sim_max):
    if sim_max - sim_min < 1e-8:
        return 1.0
    normalized = (sim - sim_min) / (sim_max - sim_min)
    return 0.98 + normalized * 0.04

def map_trunk_weight(sim, sim_min, sim_max):
    if sim_max - sim_min < 1e-8:
        return 1.0
    normalized = (sim - sim_min) / (sim_max - sim_min)
    return 0.95 + normalized * 0.10

# ==================== 主程序 ====================
print("加载图像...")
orig_paths = [name_to_path[n] for n in ALL_ORIG_NAMES if n in name_to_path]
comp_paths = [name_to_path[n] for n in ALL_COMP_NAMES if n in name_to_path]
valid_comp_names = [n for n in ALL_COMP_NAMES if n in name_to_path]

print(f"原图: {len(orig_paths)} 张")
print(f"对比: {len(comp_paths)} 张")

# ---- 全局融合特征 ----
print("\n提取全局融合特征...")
orig_visual = np.array([extract_fg_global(p) for p in orig_paths])
text_feat_512 = extract_clip_text_features(attribute_prompts)
text_feat_512 = text_feat_512 / (np.linalg.norm(text_feat_512) + 1e-8)
proj_matrix = fit_projection(np.tile(text_feat_512, (len(orig_visual), 1)), orig_visual, alpha_reg=0.1)
text_feat_768 = apply_projection(text_feat_512, proj_matrix)
text_feat_768 = text_feat_768 / (np.linalg.norm(text_feat_768) + 1e-8)

orig_fused = ALPHA * orig_visual + (1 - ALPHA) * text_feat_768
orig_fused = orig_fused / (np.linalg.norm(orig_fused, axis=1, keepdims=True) + 1e-8)
prototype = np.mean(orig_fused, axis=0)
prototype /= np.linalg.norm(prototype) + 1e-8

comp_visual = np.array([extract_fg_global(p) for p in comp_paths])
comp_fused = ALPHA * comp_visual + (1 - ALPHA) * text_feat_768
comp_fused = comp_fused / (np.linalg.norm(comp_fused, axis=1, keepdims=True) + 1e-8)
global_sims = prototype @ comp_fused.T

# ---- 局部权重1：树冠形状 ----
print("提取树冠形状特征...")
crown_feats = {}
for i, name in enumerate(ALL_ORIG_NAMES):
    if name == "南披原图.png":
        img_path = name_to_path.get(B_ORIG_LINEART_NAME)
        lookup_name = B_ORIG_LINEART_NAME
    else:
        img_path = orig_paths[i]
        lookup_name = name
    if img_path and lookup_name in CROWN_SHAPE_BBOX:
        crown_feats[name] = extract_lineart_feature(img_path, CROWN_SHAPE_BBOX[lookup_name])
for i, name in enumerate(valid_comp_names):
    if name in CROWN_SHAPE_BBOX:
        crown_feats[name] = extract_lineart_feature(comp_paths[i], CROWN_SHAPE_BBOX[name])

orig_crown = [crown_feats[n] for n in ALL_ORIG_NAMES if n in crown_feats]
crown_proto = np.mean(orig_crown, axis=0) if orig_crown else np.zeros(512)
crown_proto /= np.linalg.norm(crown_proto) + 1e-8
comp_crown_sims = [np.dot(crown_feats[n], crown_proto) for n in valid_comp_names if n in crown_feats]
crown_min, crown_max = (min(comp_crown_sims), max(comp_crown_sims)) if comp_crown_sims else (0, 0)

# ---- 局部权重2：树干粗细 ----
print("提取树干粗细特征...")
trunk_feats = {}
for i, name in enumerate(ALL_ORIG_NAMES):
    if name == "南披原图.png":
        img_path = name_to_path.get(B_ORIG_LINEART_NAME)
        lookup_name = B_ORIG_LINEART_NAME
    else:
        img_path = orig_paths[i]
        lookup_name = name
    if img_path and lookup_name in TRUNK_THICKNESS_BBOX:
        trunk_feats[name] = extract_lineart_feature(img_path, TRUNK_THICKNESS_BBOX[lookup_name])
for i, name in enumerate(valid_comp_names):
    if name in TRUNK_THICKNESS_BBOX:
        trunk_feats[name] = extract_lineart_feature(comp_paths[i], TRUNK_THICKNESS_BBOX[name])

orig_trunk = [trunk_feats[n] for n in ALL_ORIG_NAMES if n in trunk_feats]
trunk_proto = np.mean(orig_trunk, axis=0) if orig_trunk else np.zeros(512)
trunk_proto /= np.linalg.norm(trunk_proto) + 1e-8
comp_trunk_sims = [np.dot(trunk_feats[n], trunk_proto) for n in valid_comp_names if n in trunk_feats]
trunk_min, trunk_max = (min(comp_trunk_sims), max(comp_trunk_sims)) if comp_trunk_sims else (0, 0)

# ---- 最终排序 ----
print("\n表4-22  丛树候选样本最终相似度得分排序")
results = []
for i, name in enumerate(valid_comp_names):
    g = global_sims[i]
    cs = np.dot(crown_feats[name], crown_proto) if name in crown_feats else 0
    ts = np.dot(trunk_feats[name], trunk_proto) if name in trunk_feats else 0
    cw = map_crown_weight(cs, crown_min, crown_max)
    tw = map_trunk_weight(ts, trunk_min, trunk_max)
    final = g * cw * tw
    region = REGION_MAP.get(name, "其他")
    results.append((name, region, g, cs, cw, ts, tw, final))

results.sort(key=lambda x: x[7], reverse=True)

print(f"{'排名':<4} {'样本名称':<35} {'来源地区':<15} {'最终得分':<10} {'全局融合':<10} {'树冠相似':<10} {'树冠权重':<10} {'树干相似':<10} {'树干权重':<10}")
print("-" * 115)
for i, (name, region, g, cs, cw, ts, tw, f) in enumerate(results, 1):
    print(f"{i:<4} {name:<35} {region:<15} {f:<10.4f} {g:<10.4f} {cs:<10.4f} {cw:<10.4f} {ts:<10.4f} {tw:<10.4f}")

# ---- 地区平均得分 ----
region_scores = defaultdict(list)
for name, region, _, _, _, _, _, final in results:
    region_scores[region].append(final)

print("\n表4-23  丛树各地区候选样本平均最终相似度得分")
print(f"{'来源地区':<20} {'样本数':<6} {'平均最终得分':<12}")
for region, scores in sorted(region_scores.items(), key=lambda x: np.mean(x[1]), reverse=True):
    avg = np.mean(scores)
    print(f"{region:<20} {len(scores):<6} {avg:<12.4f}")