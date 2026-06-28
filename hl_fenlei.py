"""
旱柳联合特征相似矩阵（整树原图CLIP + 色彩 + 笔触）——四位小数版
"""
import os, numpy as np, cv2, torch
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42); np.random.seed(42)
SIGMA = 0.3

import clip
clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

FOLDER = "旱柳原图"
FILES = ["东披.png", "南披.png", "南顶.png"]
FULL_TREE_BBOX = {f: (0, 0, 1, 1) for f in FILES}
W_COLOR = 0.10
W_BRUSH = 0.05

def extract_structure_feature(img_path, bbox, sigma=SIGMA):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    x1, y1 = int(w*bbox[0]), int(h*bbox[1])
    x2, y2 = int(w*bbox[2]), int(h*bbox[3])
    crop = img.crop((x1, y1, x2, y2))
    cw, ch = crop.size
    x = np.linspace(-1, 1, cw); y = np.linspace(-1, 1, ch)
    X, Y = np.meshgrid(x, y)
    mask = np.exp(-(X**2+Y**2)/(2*sigma**2)); mask /= mask.max()
    arr = np.array(crop).astype(np.float32)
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

print("提取旱柳特征...")
paths = {f: os.path.join(FOLDER, f) for f in FILES if os.path.exists(os.path.join(FOLDER, f))}
file_list = list(paths.keys())

struct_feats = {f: extract_structure_feature(paths[f], FULL_TREE_BBOX[f]) for f in file_list}
color_feats = {f: extract_color_vector(paths[f]) for f in file_list}
brush_feats = {f: extract_brush_vector(paths[f]) for f in file_list}

combined = {}
for f in file_list:
    c = np.concatenate([struct_feats[f], W_COLOR*color_feats[f], W_BRUSH*brush_feats[f]])
    combined[f] = c / (np.linalg.norm(c) + 1e-8)

short_names = {"东披.png": "东披", "南披.png": "南披", "南顶.png": "南顶"}
names = [short_names[f] for f in file_list]

print("\n表4-6  旱柳联合特征相似矩阵")
print("（整树原图CLIP + 0.10×色彩 + 0.05×笔触）\n")
header = "        " + "  ".join(f"{n:<6}" for n in names)
print(header)
print("-" * (8 + 8*len(names)))
for i, ni in enumerate(names):
    row = [f"{ni:<6}"]
    for j in range(len(names)):
        if i == j:
            row.append("  —   ")
        elif j > i:
            sim = np.dot(combined[file_list[i]], combined[file_list[j]])
            row.append(f"{sim:.4f} ")
        else:
            row.append("       ")
    print("  ".join(row))

sims = []
for i in range(len(file_list)):
    for j in range(i+1, len(file_list)):
        sims.append(np.dot(combined[file_list[i]], combined[file_list[j]]))
print(f"\n均值={np.mean(sims):.4f}  最低={np.min(sims):.4f}  最高={np.max(sims):.4f}")