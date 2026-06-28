"""
丛树分组：全组联合特征相似矩阵 + 质心距离离群检测
联合特征 = 整树原图CLIP + 0.10×色彩 + 0.05×笔触
分组依据：南披原图质心距离超出主体组(均值+2σ) → 独立成组
"""
import os, numpy as np, cv2, torch
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42); np.random.seed(42)
SIGMA = 0.3
W_COLOR, W_BRUSH = 0.10, 0.05

import clip
clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

FOLDER = "新丛树"
extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
all_files = sorted([f for f in os.listdir(FOLDER) if f.lower().endswith(extensions)])
print(f"图像总数: {len(all_files)}")

# ==================== 特征提取函数 ====================
def extract_structure(img_path):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x = np.linspace(-1, 1, w); y = np.linspace(-1, 1, h)
    X, Y = np.meshgrid(x, y)
    mask = np.exp(-(X**2 + Y**2) / (2 * SIGMA**2)); mask /= mask.max()
    arr = np.array(img).astype(np.float32)
    weighted = (arr * np.stack([mask]*3, axis=-1)).astype(np.uint8)
    inp = preprocess(Image.fromarray(weighted)).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = clip_model.encode_image(inp)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().flatten()

def extract_color(img_path):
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

def extract_brush(img_path):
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

# ==================== 特征提取与联合 ====================
paths = {f: os.path.join(FOLDER, f) for f in all_files}
struct_vecs = {f: extract_structure(paths[f]) for f in all_files}
color_vecs  = {f: extract_color(paths[f]) for f in all_files}
brush_vecs  = {f: extract_brush(paths[f]) for f in all_files}

combined = {}
for f in all_files:
    vec = np.concatenate([struct_vecs[f], W_COLOR*color_vecs[f], W_BRUSH*brush_vecs[f]])
    combined[f] = vec / (np.linalg.norm(vec) + 1e-8)

# ==================== 全组相似矩阵 ====================
# 简化名称
def short_name(f):
    if "南披" in f:
        if "原图" in f: return "南披原图"
        if "A型" in f: return "南披A"
    if "北披" in f:
        num = f.split("图》")[-1].replace(".png","").strip()
        return f"北{num}"
    if "西披" in f:
        num = f.split("图》")[-1].replace(".png","").strip()
        return f"西{num}"
    return f[:8]

names = [short_name(f) for f in all_files]

print("\n表4-9  丛树联合特征相似矩阵（13张）")
print("（整树原图CLIP + 0.10×色彩 + 0.05×笔触）\n")
header = "         " + "  ".join(f"{n:<8}" for n in names)
print(header)
print("-" * (9 + 10*len(names)))
for i, fi in enumerate(all_files):
    row = [f"{names[i]:<8}"]
    for j, fj in enumerate(all_files):
        if i == j:
            row.append("    —    ")
        elif j > i:
            sim = np.dot(combined[fi], combined[fj])
            row.append(f"{sim:.4f}   ")
        else:
            row.append("         ")
    print("  ".join(row))

# 统计
sims = []
for i in range(len(all_files)):
    for j in range(i+1, len(all_files)):
        sims.append(np.dot(combined[all_files[i]], combined[all_files[j]]))
print(f"\n全组相似度：均值={np.mean(sims):.4f}  最低={np.min(sims):.4f}  最高={np.max(sims):.4f}  标准差={np.std(sims):.4f}")

# ==================== 质心距离分析 ====================
# 计算全组联合特征质心
all_vecs = np.array([combined[f] for f in all_files])
centroid = np.mean(all_vecs, axis=0)
centroid /= np.linalg.norm(centroid) + 1e-8

# 每个样本到质心的余弦距离
from scipy.spatial.distance import cosine
distances = []
for f in all_files:
    d = cosine(combined[f], centroid)
    distances.append((f, d))

distances.sort(key=lambda x: x[1], reverse=True)

print("\n表4-9附  各图像到全组质心的余弦距离（按距离降序）")
print("-" * 50)
print(f"{'图像':<25} {'质心距离':<12}")
for f, d in distances:
    print(f"{short_name(f):<25} {d:<12.6f}")

# 主体组（排除南披原图）的统计
target = "南披《晱子本生》原图.png"
main_files = [f for f in all_files if f != target]
main_dists = [cosine(combined[f], centroid) for f in main_files]
mean_d = np.mean(main_dists)
std_d  = np.std(main_dists)
target_d = cosine(combined[target], centroid)

print(f"\n主体组（12张）质心距离：均值={mean_d:.6f}，标准差={std_d:.6f}")
print(f"南披原图质心距离：{target_d:.6f}")
print(f"离群阈值（均值+2σ）：{mean_d + 2*std_d:.6f}")

if target_d > mean_d + 2*std_d:
    print("→ 南披原图为离群点，独立成组。")
    south_group = [target]
else:
    # 再检查是否为组内最大值
    if target_d > max(main_dists):
        print("→ 南披原图距离超过主体组最大值，视为边缘独立组。")
        south_group = [target]
    else:
        print("→ 南披原图未显著离群，全组同质。")
        south_group = []

# ==================== 最终分组 ====================
if south_group:
    main_final = [f for f in all_files if f not in south_group]
    print(f"\n最终分组：")
    print(f"  南披粉本组（1张）：{south_group}")
    print(f"  主体组（{len(main_final)}张）：{main_final}")
else:
    print("\n全组视为同质，不分组。")