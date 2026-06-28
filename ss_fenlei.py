"""
松树联合特征相似矩阵 + 层次聚类验证
整树原图CLIP + 0.10×色彩 + 0.05×笔触
"""
import os, numpy as np, cv2, torch
from PIL import Image
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42); np.random.seed(42)
SIGMA = 0.3

import clip
clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

FOLDER = "新松树"
extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
FILES = sorted([f for f in os.listdir(FOLDER) if f.lower().endswith(extensions)])

W_COLOR = 0.10
W_BRUSH = 0.05

def extract_structure_feature(img_path, sigma=SIGMA):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    cw, ch = w, h
    x = np.linspace(-1, 1, cw); y = np.linspace(-1, 1, ch)
    X, Y = np.meshgrid(x, y)
    mask = np.exp(-(X**2+Y**2)/(2*sigma**2)); mask /= mask.max()
    arr = np.array(img).astype(np.float32)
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

print(f"提取新松树特征（{len(FILES)}张）...")
paths = {f: os.path.join(FOLDER, f) for f in FILES}
file_list = sorted(paths.keys())

struct_feats = {f: extract_structure_feature(paths[f]) for f in file_list}
color_feats = {f: extract_color_vector(paths[f]) for f in file_list}
brush_feats = {f: extract_brush_vector(paths[f]) for f in file_list}

combined = {}
for f in file_list:
    c = np.concatenate([struct_feats[f], W_COLOR*color_feats[f], W_BRUSH*brush_feats[f]])
    combined[f] = c / (np.linalg.norm(c) + 1e-8)

# 简化名称
short_names = {
    "东壁南侧甬道.png": "东壁甬道",
    "北披《车马出行图》1.png": "北披1",
    "北披《车马出行图》2.png": "北披2",
    "西披《舍身饲虎》.png": "西披",
}
names_list = [short_names[f] for f in file_list]

# ==================== 相似矩阵 ====================
print("\n表4-8  松树联合特征相似矩阵")
print("（整树原图CLIP + 0.10×色彩 + 0.05×笔触）\n")
header = "        " + "  ".join(f"{n:<8}" for n in names_list)
print(header)
print("-" * (8 + 10*len(names_list)))
for i, ni in enumerate(names_list):
    row = [f"{ni:<8}"]
    for j in range(len(names_list)):
        if i == j:
            row.append("    —   ")
        elif j > i:
            sim = np.dot(combined[file_list[i]], combined[file_list[j]])
            row.append(f"{sim:.4f}  ")
        else:
            row.append("        ")
    print("  ".join(row))

sims = []
for i in range(len(file_list)):
    for j in range(i+1, len(file_list)):
        sims.append(np.dot(combined[file_list[i]], combined[file_list[j]]))
print(f"\n均值={np.mean(sims):.4f}  最低={np.min(sims):.4f}  最高={np.max(sims):.4f}  标准差={np.std(sims):.4f}")

# ==================== 层次聚类 ====================
feat_matrix = np.array([combined[f] for f in file_list])
dist_matrix = pdist(feat_matrix, metric='cosine')
Z = linkage(dist_matrix, method='ward')

print("\n" + "=" * 60)
print("层次聚类合并顺序（Ward法，余弦距离）：")
print("=" * 60)
for i, row in enumerate(Z):
    a, b, dist, count = int(row[0]), int(row[1]), row[2], int(row[3])
    name_a = file_list[a] if a < len(file_list) else f"簇{a-len(file_list)}"
    name_b = file_list[b] if b < len(file_list) else f"簇{b-len(file_list)}"
    print(f"  第{i+1}步: {short_names.get(name_a, name_a)} + {short_names.get(name_b, name_b)} → 余弦距离={dist:.4f}, 成员={count}")

print("\n" + "=" * 60)
print("分组方案：")
print("=" * 60)
for t in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]:
    clusters = fcluster(Z, t=t, criterion='distance')
    groups = {}
    for i, c in enumerate(clusters):
        groups.setdefault(c, []).append(short_names[file_list[i]])
    n_groups = len(groups)
    marker = ""
    if n_groups == 2: marker = " ← 二分方案"
    elif n_groups == 3: marker = " ← 三分方案"
    print(f"\nt={t:.2f} → {n_groups}组{marker}")
    for c, members in groups.items():
        print(f"  {members}")