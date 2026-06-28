"""
扇形叶树综合得分计算与排序
结构得分使用表19（中心加权CLIP曲直倾向得分，已归一化）
综合得分 = 结构得分 + 0.10×色彩倾向 + 0.05×笔触倾向
"""
import os
import numpy as np
import cv2
from PIL import Image

# ==================== 已计算好的结构得分（弯曲-挺直倾向得分） ====================
STRUCT_SCORES = {
    "南顶2.png": 1.0000,
    "北顶2.png": 0.9844,
    "北顶1.png": 0.9822,
    "南顶1.png": 0.8359,
    "北壁3.png": 0.7487,
    "北壁2.png": 0.6546,
    "东壁2.png": 0.5976,
    "东壁5.png": 0.5453,
    "西壁2.png": 0.4951,
    "北壁4.png": 0.4852,
    "北壁1.png": 0.4665,
    "东壁4.png": 0.4358,
    "东壁3.png": 0.3343,
    "东壁1.png": 0.3320,
    "西壁4.png": 0.2731,
    "西壁3.png": 0.2366,
    "西壁1.png": 0.0000,
}

ALL_FILES = list(STRUCT_SCORES.keys())
FOLDER = "扇形叶原图"  # 请确保该文件夹存在且包含上述所有图片

# ==================== 特征提取函数 ====================
def extract_color_vector(img_path):
    """提取5维色彩特征"""
    img = Image.open(img_path).convert("RGB")
    crop = np.array(img)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    # 色相峰值 bin
    h_hist = cv2.calcHist([hsv], [0], None, [36], [0, 180]).flatten()
    h_peak = h_hist.argmax() / 36.0
    # 饱和度均值
    s_mean = hsv[:, :, 1].mean() / 255.0
    # 明度均值
    v_mean = hsv[:, :, 2].mean() / 255.0
    # 分层设色标识
    v_hist = cv2.calcHist([hsv], [2], None, [20], [0, 256]).flatten()
    v_hist = v_hist / v_hist.sum()
    is_layered = 1.0 if (v_hist[12:].sum() > 0.3 and v_hist[:8].sum() > 0.3) else 0.0
    # 渐变晕染标识
    s_std = hsv[:, :, 1].std()
    is_gradient = 1.0 if s_std > 50 else 0.0
    return np.array([h_peak, s_mean, v_mean, is_layered, is_gradient])

def extract_brush_vector(img_path):
    """提取15维笔触特征"""
    img = Image.open(img_path).convert("RGB")
    crop = np.array(img)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    # 边缘密度
    edges = cv2.Canny(gray, 50, 150)
    edge_density = edges.sum() / (gray.shape[0] * gray.shape[1])
    # 拉普拉斯方差
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    # Gabor响应均值与标准差（4方向各2维 = 8维）
    gabor_means, gabor_stds = [], []
    for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
        kernel = cv2.getGaborKernel((21,21), 4.0, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F)
        filtered = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kernel)
        gabor_means.append(filtered.mean())
        gabor_stds.append(filtered.std())
    # 边界清晰度（Sobel梯度幅值均值）
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    boundary_clarity = 1.0 if gradient_mag.mean() > 30 else 0.0
    return np.array([edge_density, lap_var/10000.0] + gabor_means + gabor_stds + [boundary_clarity])

# ==================== 提取所有图像特征 ====================
print("正在提取色彩与笔触特征...")
color_vecs = {}
brush_vecs = {}
for fname in ALL_FILES:
    path = os.path.join(FOLDER, fname)
    if not os.path.exists(path):
        print(f"警告：文件不存在 {path}")
        continue
    color_vecs[fname] = extract_color_vector(path)
    brush_vecs[fname] = extract_brush_vector(path)

# ==================== 锚点设置与倾向计算 ====================
# 色彩与笔触的高分锚点（弯曲组代表）和低分锚点（挺直组代表）
HIGH_ANCHORS = ["北顶2.png", "南顶2.png"]
LOW_ANCHORS  = ["西壁1.png", "西壁3.png", "西壁4.png"]

# 计算锚点平均特征
high_color_avg = np.mean([color_vecs[f] for f in HIGH_ANCHORS], axis=0)
low_color_avg  = np.mean([color_vecs[f] for f in LOW_ANCHORS], axis=0)
high_brush_avg = np.mean([brush_vecs[f] for f in HIGH_ANCHORS], axis=0)
low_brush_avg  = np.mean([brush_vecs[f] for f in LOW_ANCHORS], axis=0)

# 计算每张图的色彩倾向与笔触倾向
results = []
for fname in ALL_FILES:
    struct = STRUCT_SCORES[fname]
    # 色彩倾向
    sim_hc = np.dot(color_vecs[fname], high_color_avg) / (
        np.linalg.norm(color_vecs[fname]) * np.linalg.norm(high_color_avg) + 1e-8)
    sim_lc = np.dot(color_vecs[fname], low_color_avg) / (
        np.linalg.norm(color_vecs[fname]) * np.linalg.norm(low_color_avg) + 1e-8)
    color_tendency = sim_hc - sim_lc
    # 笔触倾向
    sim_hb = np.dot(brush_vecs[fname], high_brush_avg) / (
        np.linalg.norm(brush_vecs[fname]) * np.linalg.norm(high_brush_avg) + 1e-8)
    sim_lb = np.dot(brush_vecs[fname], low_brush_avg) / (
        np.linalg.norm(brush_vecs[fname]) * np.linalg.norm(low_brush_avg) + 1e-8)
    brush_tendency = sim_hb - sim_lb
    # 综合得分
    composite = struct + 0.10 * color_tendency + 0.05 * brush_tendency
    results.append((fname, struct, color_tendency, brush_tendency, composite))

# 按综合得分降序排序
results.sort(key=lambda x: x[4], reverse=True)

# ==================== 输出表格 ====================
print("\n" + "=" * 90)
print("表4-1  扇形叶树综合得分排序")
print("=" * 90)
print(f"{'图像':<15} {'结构得分':<10} {'色彩倾向':<10} {'笔触倾向':<10} {'综合得分':<10} {'分组':<12}")
print("-" * 67)
bend_group = []
straight_group = []
for fname, struct, ct, bt, comp in results:
    # 根据自然断档（0.8359→0.7487）分组，也可用综合得分≥0.8自动划为弯曲组
    group = "弯曲组" if comp >= 0.83 else "挺直组"
    if group == "弯曲组":
        bend_group.append(fname)
    else:
        straight_group.append(fname)
    print(f"{fname:<15} {struct:<10.4f} {ct:<+10.4f} {bt:<+10.4f} {comp:<10.4f} {group:<12}")

print(f"\n弯曲组（{len(bend_group)}张）：{bend_group}")
print(f"挺直组（{len(straight_group)}张）：{straight_group}")