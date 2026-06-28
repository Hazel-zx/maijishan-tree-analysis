"""
旱柳完整分析（新增郭巨埋儿 + 双权重 + 地区标注 + 地区平均得分）
全局特征：整图线描图 FG‑CLIP 768维 + 文本投影融合 (α=0.7)
局部权重1：枝条末梢上扬弧度，映射到 [0.98, 1.02]
局部权重2：树干形态比例，映射到 [0.98, 1.02]
"""
import torch, clip, os, numpy as np, cv2
from PIL import Image
from transformers import AutoModelForCausalLM, AutoImageProcessor
from huggingface_hub import snapshot_download
from sklearn.linear_model import Ridge
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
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
base_folder = "旱柳原图"
compare_folder = "其他地区旱柳"

attribute_prompts = [
    "树冠呈广圆形，主干生出两个分支，树枝繁茂",
    "树梢末端纤细且呈上扬之势，枝条直立或斜展",
    "叶互生，叶狭披针形，先端渐长尖，基部楔形",
    "枝叶间有交叉穿插关系，层次丰富"
]

# 旧坐标 + 新增郭巨埋儿.png
TWIG_TIP_BBOX = {
    "东披.png": (0.119, 0.307, 0.324, 0.542),
    "南披.png": (0.654, 0.002, 0.922, 0.199),
    "南顶.png": (0.536, 0.079, 0.738, 0.245),
    "竹林七贤.jpg": (0.248, 0.066, 0.789, 0.334),
    "竹林七贤与荣启期.png": (0.169, 0.060, 0.576, 0.337),
    "郭巨埋儿.png": (0.142, 0.231, 0.300, 0.419),
}

TRUNK_SHAPE_BBOX = {
    "东披.png": (0.427, 0.607, 0.582, 0.889),
    "南披.png": (0.526, 0.679, 0.658, 0.897),
    "南顶.png": (0.416, 0.725, 0.579, 0.945),
    "竹林七贤.jpg": (0.698, 0.515, 0.902, 0.849),
    "竹林七贤与荣启期.png": (0.531, 0.535, 0.707, 0.861),
    "郭巨埋儿.png": (0.811, 0.644, 0.865, 0.776),
}

# ==================== 地区分类 ====================
REGION_MAP = {
    "竹林七贤.jpg": "南朝",
    "竹林七贤与荣启期.png": "南朝",
    "郭巨埋儿.png": "南朝",
}

def load_images(folder):
    paths, names = [], []
    if not os.path.exists(folder): return paths, names
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(extensions) and '线描' not in f:
            paths.append(os.path.join(folder, f)); names.append(f)
    return paths, names

def crop_to_lineart(img_path, bbox, double=False):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x1,y1,x2,y2 = int(w*bbox[0]), int(h*bbox[1]), int(w*bbox[2]), int(h*bbox[3])
    crop = img.crop((x1,y1,x2,y2))
    gray = np.array(crop.convert("L"))
    binary = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,11,2)
    binary = 255 - binary
    if double:
        binary = cv2.adaptiveThreshold(binary,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,11,2)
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

def extract_lineart_feature(img_path, bbox, double=False, sigma=SIGMA):
    lineart = crop_to_lineart(img_path, bbox, double=double)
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
    normalized = (sim - sim_min) / (sim_max - sim_min)
    return 0.98 + normalized * 0.04

# ==================== 主程序 ====================
print("加载图像...")
orig_paths, orig_names = load_images(base_folder)
comp_paths, comp_names = load_images(compare_folder)
print(f"旱柳原图: {orig_names}")
print(f"对比样本: {comp_names}")

# ---- 全局线描融合特征 ----
print("\n提取全局线描融合特征...")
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

# ---- 局部特征提取（南披二次二值化） ----
print("提取枝条末梢特征...")
twig_feats = {}
for name in orig_names + comp_names:
    folder = base_folder if name in orig_names else compare_folder
    path = os.path.join(folder, name)
    if name in TWIG_TIP_BBOX:
        twig_feats[name] = extract_lineart_feature(path, TWIG_TIP_BBOX[name], double=(name=="南披.png"))

print("提取树干形态特征...")
trunk_feats = {}
for name in orig_names + comp_names:
    folder = base_folder if name in orig_names else compare_folder
    path = os.path.join(folder, name)
    if name in TRUNK_SHAPE_BBOX:
        trunk_feats[name] = extract_lineart_feature(path, TRUNK_SHAPE_BBOX[name], double=(name=="南披.png"))

# ---- 计算原型和权重 ----
orig_twig = [twig_feats[n] for n in orig_names if n in twig_feats]
twig_proto = np.mean(orig_twig, axis=0); twig_proto /= np.linalg.norm(twig_proto)+1e-8
comp_twig_sims = [np.dot(twig_feats[n], twig_proto) for n in comp_names if n in twig_feats]
twig_min, twig_max = (min(comp_twig_sims), max(comp_twig_sims)) if comp_twig_sims else (0,0)

orig_trunk = [trunk_feats[n] for n in orig_names if n in trunk_feats]
trunk_proto = np.mean(orig_trunk, axis=0); trunk_proto /= np.linalg.norm(trunk_proto)+1e-8
comp_trunk_sims = [np.dot(trunk_feats[n], trunk_proto) for n in comp_names if n in trunk_feats]
trunk_min, trunk_max = (min(comp_trunk_sims), max(comp_trunk_sims)) if comp_trunk_sims else (0,0)

# ---- 窟间对比 ----
print("\n表4-20  旱柳候选样本最终相似度得分排序")
results = []
for i, name in enumerate(comp_names):
    g = global_sims[i]
    ts = np.dot(twig_feats[name], twig_proto) if name in twig_feats else 0
    trs = np.dot(trunk_feats[name], trunk_proto) if name in trunk_feats else 0
    tw = map_weight(ts, twig_min, twig_max)
    trw = map_weight(trs, trunk_min, trunk_max)
    final = g * tw * trw
    region = REGION_MAP.get(name, "其他")
    results.append((name, region, g, ts, tw, trs, trw, final))
results.sort(key=lambda x: x[7], reverse=True)

print(f"{'排名':<4} {'样本名称':<30} {'来源地区':<12} {'最终得分':<10} {'全局融合':<10} {'末梢相似':<10} {'末梢权重':<10} {'树干相似':<10} {'树干权重':<10}")
print("-" * 100)
for i, (name, region, g, ts, tw, trs, trw, f) in enumerate(results, 1):
    print(f"{i:<4} {name:<30} {region:<12} {f:<10.4f} {g:<10.4f} {ts:<10.4f} {tw:<10.4f} {trs:<10.4f} {trw:<10.4f}")

# ---- 地区平均得分 ----
region_scores = defaultdict(list)
for name, region, _, _, _, _, _, final in results:
    region_scores[region].append(final)

print("\n表4-21  旱柳各地区候选样本平均最终相似度得分")
print(f"{'来源地区':<15} {'样本数':<6} {'平均最终得分':<12}")
for region, scores in sorted(region_scores.items(), key=lambda x: np.mean(x[1]), reverse=True):
    avg = np.mean(scores)
    print(f"{region:<15} {len(scores):<6} {avg:<12.4f}")

# ---- 窟内聚类 ----
print("\n" + "=" * 60)
print("窟内旱柳原图相似度（联合特征：全局线描 + 枝条末梢线描 + 树干形态线描）")
print("=" * 60)

cave_features = []
for name in orig_names:
    f_global = orig_visual[orig_names.index(name)]
    f_twig = twig_feats.get(name, np.zeros(512))
    f_trunk = trunk_feats.get(name, np.zeros(512))
    combined = np.concatenate([f_global, f_twig, f_trunk])
    combined = combined / (np.linalg.norm(combined) + 1e-8)
    cave_features.append(combined)
cave_features = np.array(cave_features)

print("\n内部两两余弦相似度（联合特征）:")
for i in range(len(orig_names)):
    for j in range(i+1, len(orig_names)):
        sim = np.dot(cave_features[i], cave_features[j])
        print(f"  {orig_names[i]:<20} {orig_names[j]:<20} {sim:.4f}")

sim_matrix = cave_features @ cave_features.T
n = len(orig_names)
pairwise = sim_matrix[~np.eye(n, dtype=bool)]
print(f"\n统计: 均值={np.mean(pairwise):.4f}, 最高={np.max(pairwise):.4f}, 最低={np.min(pairwise):.4f}, 标准差={np.std(pairwise):.4f}")

if n >= 2:
    dist_matrix = pdist(cave_features, metric='cosine')
    Z = linkage(dist_matrix, method='ward')
    print("\n层次聚类分组:")
    for t in [0.08, 0.10, 0.12, 0.15]:
        clusters = fcluster(Z, t=t, criterion='distance')
        groups = {}
        for i, c in enumerate(clusters):
            groups.setdefault(c, []).append(orig_names[i])
        print(f"\n 截断距离={t:.2f} ({len(groups)}组):")
        for c, members in groups.items():
            if len(members) > 1: print(f"   组{c}: {members}")
            else: print(f"   组{c} (单张): {members}")

# ---- 三个维度详细对比 ----
print("\n" + "=" * 60)
print("三个维度详细相似度")
print("=" * 60)

print("\n【全局线描相似度】")
for i in range(len(orig_names)):
    for j in range(i+1, len(orig_names)):
        sim = np.dot(orig_visual[i], orig_visual[j])
        print(f"  {orig_names[i]:<15} ↔ {orig_names[j]:<15} {sim:.4f}")

print("\n【枝条末梢相似度】")
for i in range(len(orig_names)):
    for j in range(i+1, len(orig_names)):
        sim = np.dot(twig_feats[orig_names[i]], twig_feats[orig_names[j]])
        print(f"  {orig_names[i]:<15} ↔ {orig_names[j]:<15} {sim:.4f}")

print("\n【树干形态相似度】")
best_sim = 0
best_pair = ""
for i in range(len(orig_names)):
    for j in range(i+1, len(orig_names)):
        sim = np.dot(trunk_feats[orig_names[i]], trunk_feats[orig_names[j]])
        if sim > best_sim:
            best_sim = sim
            best_pair = f"{orig_names[i]} ↔ {orig_names[j]}"
for i in range(len(orig_names)):
    for j in range(i+1, len(orig_names)):
        sim = np.dot(trunk_feats[orig_names[i]], trunk_feats[orig_names[j]])
        mark = " ← 最高！" if sim == best_sim else ""
        print(f"  {orig_names[i]:<15} ↔ {orig_names[j]:<15} {sim:.4f}{mark}")