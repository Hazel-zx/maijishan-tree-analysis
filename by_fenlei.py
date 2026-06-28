"""
白杨树综合得分排序与K-Means自动分组
结构特征：FG-CLIP线描图（整树+树冠底部+树冠顶部联合特征）
综合得分 = 结构倾向得分 + 0.10×色彩倾向 + 0.05×笔触倾向
分组：一维K-Means (k=2) 自动二分
"""
import os, numpy as np, cv2, torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoImageProcessor
from huggingface_hub import snapshot_download
from sklearn.linear_model import Ridge

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42); np.random.seed(42)

W_COLOR = 0.10
W_BRUSH = 0.05
SIGMA = 0.3
ALPHA = 0.7

# 模型加载
local_model_path = "E:\\文献\\CLIP-main\\fg-clip2-base-local"
if not os.path.exists(local_model_path):
    snapshot_download(repo_id="qihoo360/fg-clip2-base", local_dir=local_model_path,
                      local_dir_use_symlinks=False, resume_download=True)
fg_model = AutoModelForCausalLM.from_pretrained(local_model_path, trust_remote_code=True).to(device)
image_processor = AutoImageProcessor.from_pretrained(local_model_path)

import clip
clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

# 白杨树配置
FOLDER = "白杨原图"
FILES = [
    "北壁.png",
    "南披《睒子本生》白杨树形象.jpeg",
    "南披《睒子本生》白杨树形象2.jpeg",
    "南披《睒子本生》白杨树形象3.jpeg",
    "南披《睒子本生》白杨树形象4.png",
    "西披1.png",
    "西披2.png"
]
HIGH_ANCHOR = [
    "南披《睒子本生》白杨树形象.jpeg",
    "南披《睒子本生》白杨树形象2.jpeg",
    "南披《睒子本生》白杨树形象3.jpeg"
]
LOW_ANCHOR = ["北壁.png"]

# BBox配置（整树+树冠底部+树冠顶部）
FULL_TREE_BBOX = {
    "北壁.png": (0.240, 0.044, 0.984, 0.999),
    "南披《睒子本生》白杨树形象.jpeg": (0.049, 0.126, 0.944, 0.852),
    "南披《睒子本生》白杨树形象2.jpeg": (0.133, 0.082, 0.903, 0.952),
    "南披《睒子本生》白杨树形象3.jpeg": (0.012, 0.183, 0.947, 0.818),
    "南披《睒子本生》白杨树形象4.png": (0.176, 0.121, 0.831, 0.671),
    "西披1.png": (0.187, 0.152, 0.886, 0.835),
    "西披2.png": (0.264, 0.117, 0.962, 0.739),
}
CROWN_BASE_BBOX = {
    "北壁.png": (0.276, 0.322, 0.368, 0.418),
    "南披《睒子本生》白杨树形象.jpeg": (0.072, 0.419, 0.245, 0.512),
    "南披《睒子本生》白杨树形象2.jpeg": (0.153, 0.471, 0.245, 0.568),
    "南披《睒子本生》白杨树形象3.jpeg": (0.015, 0.623, 0.135, 0.701),
    "南披《睒子本生》白杨树形象4.png": (0.219, 0.433, 0.380, 0.497),
    "西披1.png": (0.203, 0.646, 0.320, 0.716),
    "西披2.png": (0.268, 0.462, 0.427, 0.521),
}
CROWN_TOP_BBOX = {
    "北壁.png": (0.446, 0.166, 0.670, 0.345),
    "南披《睒子本生》白杨树形象.jpeg": (0.273, 0.115, 0.972, 0.365),
    "南披《睒子本生》白杨树形象2.jpeg": (0.419, 0.030, 0.910, 0.330),
    "南披《睒子本生》白杨树形象3.jpeg": (0.074, 0.157, 0.937, 0.378),
    "南披《睒子本生》白杨树形象4.png": (0.230, 0.114, 0.835, 0.217),
    "西披1.png": (0.234, 0.164, 0.892, 0.272),
    "西披2.png": (0.339, 0.107, 0.962, 0.195),
}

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

def extract_fg_lineart(img_path, bbox):
    lineart = crop_to_lineart(img_path, bbox)
    inputs = image_processor(images=lineart, return_tensors="pt").to(device)
    with torch.no_grad():
        feat = fg_model.get_image_features(**inputs)
        feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
    return feat.cpu().numpy().flatten()

def extract_clip_lineart(img_path, bbox, sigma=SIGMA):
    lineart = crop_to_lineart(img_path, bbox)
    cw, ch = lineart.size
    x = np.linspace(-1, 1, cw); y = np.linspace(-1, 1, ch)
    X, Y = np.meshgrid(x, y)
    mask = np.exp(-(X**2+Y**2)/(2*sigma**2)); mask /= mask.max()
    arr = np.array(lineart).astype(np.float32)
    weighted = (arr * np.stack([mask]*3, axis=-1)).astype(np.uint8)
    inp = preprocess(Image.fromarray(weighted)).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = clip_model.encode_image(inp)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().flatten()

def extract_color_vector(img_path):
    img = Image.open(img_path).convert("RGB")
    crop = np.array(img)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [36], [0, 180]).flatten()
    h_peak = h_hist.argmax() / 36.0
    s_mean = hsv[:,:,1].mean() / 255.0
    v_mean = hsv[:,:,2].mean() / 255.0
    v_hist = cv2.calcHist([hsv], [2], None, [20], [0, 256]).flatten(); v_hist /= v_hist.sum()
    is_layered = 1.0 if (v_hist[12:].sum() > 0.3 and v_hist[:8].sum() > 0.3) else 0.0
    s_std = hsv[:,:,1].std()
    is_gradient = 1.0 if s_std > 50 else 0.0
    return np.array([h_peak, s_mean, v_mean, is_layered, is_gradient])

def extract_brush_vector(img_path):
    img = Image.open(img_path).convert("RGB")
    crop = np.array(img)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = edges.sum() / (gray.shape[0] * gray.shape[1])
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    gabor_means, gabor_stds = [], []
    for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
        kernel = cv2.getGaborKernel((21,21), 4.0, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F)
        filtered = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kernel)
        gabor_means.append(filtered.mean()); gabor_stds.append(filtered.std())
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    boundary_clarity = 1.0 if gradient_mag.mean() > 30 else 0.0
    return np.array([edge_density, lap_var/10000.0] + gabor_means + gabor_stds + [boundary_clarity])

# ==================== 主程序 ====================
print("提取特征...")
paths = {f: os.path.join(FOLDER, f) for f in FILES if os.path.exists(os.path.join(FOLDER, f))}

# 联合结构特征（整树FG-CLIP + 树冠底部CLIP + 树冠顶部CLIP）
struct_feats = {}
for f in paths:
    f_global = extract_fg_lineart(paths[f], FULL_TREE_BBOX[f])
    f_base = extract_clip_lineart(paths[f], CROWN_BASE_BBOX[f])
    f_top = extract_clip_lineart(paths[f], CROWN_TOP_BBOX[f])
    combined = np.concatenate([f_global, f_base, f_top])
    struct_feats[f] = combined / (np.linalg.norm(combined) + 1e-8)

# 锚点与结构倾向得分
high_center = np.mean([struct_feats[f] for f in HIGH_ANCHOR if f in struct_feats], axis=0)
low_center = np.mean([struct_feats[f] for f in LOW_ANCHOR if f in struct_feats], axis=0)
high_center /= np.linalg.norm(high_center) + 1e-8
low_center /= np.linalg.norm(low_center) + 1e-8

raw_scores = {}
for f in paths:
    raw_scores[f] = np.dot(struct_feats[f], high_center) - np.dot(struct_feats[f], low_center)
raw_min, raw_max = min(raw_scores.values()), max(raw_scores.values())
struct_scores = {f: (raw_scores[f] - raw_min) / (raw_max - raw_min + 1e-8) for f in raw_scores}

# 色彩与笔触
color_vecs = {f: extract_color_vector(paths[f]) for f in paths}
brush_vecs = {f: extract_brush_vector(paths[f]) for f in paths}
high_color_avg = np.mean([color_vecs[f] for f in HIGH_ANCHOR if f in color_vecs], axis=0)
low_color_avg = np.mean([color_vecs[f] for f in LOW_ANCHOR if f in color_vecs], axis=0)
high_brush_avg = np.mean([brush_vecs[f] for f in HIGH_ANCHOR if f in brush_vecs], axis=0)
low_brush_avg = np.mean([brush_vecs[f] for f in LOW_ANCHOR if f in brush_vecs], axis=0)

# 综合得分
results = []
for f in paths:
    struct = struct_scores[f]
    sim_hc = np.dot(color_vecs[f], high_color_avg) / (np.linalg.norm(color_vecs[f])*np.linalg.norm(high_color_avg)+1e-8)
    sim_lc = np.dot(color_vecs[f], low_color_avg) / (np.linalg.norm(color_vecs[f])*np.linalg.norm(low_color_avg)+1e-8)
    color_t = sim_hc - sim_lc
    sim_hb = np.dot(brush_vecs[f], high_brush_avg) / (np.linalg.norm(brush_vecs[f])*np.linalg.norm(high_brush_avg)+1e-8)
    sim_lb = np.dot(brush_vecs[f], low_brush_avg) / (np.linalg.norm(brush_vecs[f])*np.linalg.norm(low_brush_avg)+1e-8)
    brush_t = sim_hb - sim_lb
    composite = struct + W_COLOR*color_t + W_BRUSH*brush_t
    results.append([f, struct, color_t, brush_t, composite])

results.sort(key=lambda x: x[4], reverse=True)

# 一维K-Means自动分组
composites = [r[4] for r in results]
n = len(composites)
best_split, best_sse = 0, float('inf')
for i in range(n-1):
    m1, m2 = np.mean(composites[:i+1]), np.mean(composites[i+1:])
    sse = np.sum((composites[:i+1]-m1)**2) + np.sum((composites[i+1:]-m2)**2)
    if sse < best_sse:
        best_sse, best_split = sse, i

groupA, groupB = [], []
for i, r in enumerate(results):
    group = "组A(高分)" if i <= best_split else "组B(低分)"
    (groupA if group == "组A(高分)" else groupB).append(r[0])
    r.append(group)

# 输出
print("\n" + "="*100)
print("白杨树综合得分排序与K-Means自动分组")
print("="*100)
print(f"{'图像':<35} {'结构得分':<10} {'色彩倾向':<10} {'笔触倾向':<10} {'综合得分':<10} {'分组':<12}")
print("-"*87)
for f, struct, color_t, brush_t, comp, group in results:
    print(f"{f:<35} {struct:<10.4f} {color_t:<+10.4f} {brush_t:<+10.4f} {comp:<10.4f} {group:<12}")

print(f"\nK-Means切分点：第{best_split+1}与第{best_split+2}之间")
print(f"组A（{len(groupA)}张）: {groupA}")
print(f"组B（{len(groupB)}张）: {groupB}")