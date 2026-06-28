"""
扇形叶树稳健性测试：高斯模糊 + 随机擦除（修正版）
"""
import torch, clip, os, numpy as np, cv2
from PIL import Image
from transformers import AutoModelForCausalLM, AutoImageProcessor
from huggingface_hub import snapshot_download
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

device = "cpu"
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
base_folder = "扇形叶原图"
single_compare_folder = "其他地区扇形叶图"

EXCLUDE_FILES = ["洛阳石碑.jpeg", "洛阳北魏石刻河南洛阳出土.jpg"]

# ==================== BBOX坐标 ====================
MANUAL_BBOX = {
    "东汉.png": (0.442, 0.171, 0.582, 0.286),
    "东魏美国纽约大都会艺术馆藏.jpg": (0.579, 0.179, 0.632, 0.235),
    "凝懋.png": (0.328, 0.200, 0.516, 0.280),
    "北周清水鲁恭姬造像碑右侧面.jpg": (0.545, 0.386, 0.680, 0.476),
    "北周秦安王铺乡第二面.jpg": (0.601, 0.156, 0.725, 0.221),
    "北朝壁画吉林高句丽遗址.jpg": (0.452, 0.288, 0.591, 0.347),
    "北魏晚期秦安县第三面.jpg": (0.651, 0.238, 0.792, 0.322),
    "南京画像砖.png": (0.330, 0.226, 0.387, 0.288),
    "响堂山石窟.jpg": (0.413, 0.108, 0.536, 0.192),
    "天龙山第3窟.jpg": (0.604, 0.329, 0.768, 0.437),
    "巩县第1窟.png": (0.171, 0.245, 0.456, 0.333),
    "河南洛阳出土北魏石刻.jpg": (0.561, 0.366, 0.715, 0.457),
    "河南荥阳出土北魏造像碑.jpg": (0.672, 0.235, 0.849, 0.317),
    "洛神赋.png": (0.401, 0.281, 0.512, 0.355),
    "洛阳北魏孝子棺线刻画.png": (0.631, 0.148, 0.749, 0.221),
    "石碑.jpeg": (0.056, 0.496, 0.112, 0.604),
    "秦安.jpg": (0.117, 0.303, 0.194, 0.356),
    "莫高窟.jpg": (0.495, 0.332, 0.528, 0.384),
    "西魏五龙乡龙林观.jpg": (0.430, 0.310, 0.543, 0.374),
    "西魏大统二年秦安第三层第一面.jpg": (0.113, 0.290, 0.188, 0.355),
    "陕北.jpg": (0.419, 0.335, 0.479, 0.423),
    "龙陵关.jpg": (0.528, 0.329, 0.586, 0.371),
    "龙门皇浦公.png": (0.349, 0.216, 0.517, 0.321),
}

TRUNK_BBOX = {
    "东汉.png": (0.328, 0.669, 0.532, 0.921),
    "东魏美国纽约大都会艺术馆藏.jpg": (0.478, 0.541, 0.648, 0.964),
    "凝懋.png": (0.551, 0.780, 0.715, 1.000),
    "北周清水鲁恭姬造像碑右侧面.jpg": (0.460, 0.407, 0.625, 0.904),
    "北周秦安王铺乡第二面.jpg": (0.081, 0.451, 0.247, 0.967),
    "北朝壁画吉林高句丽遗址.jpg": (0.339, 0.638, 0.510, 0.923),
    "北魏晚期秦安县第三面.jpg": (0.135, 0.576, 0.340, 0.951),
    "南京画像砖.png": (0.313, 0.617, 0.433, 0.993),
    "响堂山石窟.jpg": (0.034, 0.513, 0.234, 0.995),
    "天龙山第3窟.jpg": (0.695, 0.645, 0.897, 0.964),
    "巩县第1窟.png": (0.360, 0.375, 0.552, 0.606),
    "河南洛阳出土北魏石刻.jpg": (0.413, 0.474, 0.492, 0.623),
    "河南荥阳出土北魏造像碑.jpg": (0.443, 0.560, 0.564, 0.977),
    "洛神赋.png": (0.458, 0.659, 0.569, 0.923),
    "洛阳北魏孝子棺线刻画.png": (0.415, 0.677, 0.618, 0.926),
    "石碑.jpeg": (0.610, 0.454, 0.826, 0.565),
    "秦安.jpg": (0.078, 0.386, 0.246, 0.889),
    "莫高窟.jpg": (0.119, 0.584, 0.146, 0.916),
    "西魏五龙乡龙林观.jpg": (0.611, 0.607, 0.990, 0.942),
    "西魏大统二年秦安第三层第一面.jpg": (0.092, 0.438, 0.234, 0.891),
    "陕北.jpg": (0.386, 0.544, 0.477, 0.979),
    "龙陵关.jpg": (0.630, 0.503, 0.806, 0.760),
}

# 文本提示
attribute_prompts = [
    "扇形叶片，边缘波状起伏",
    "叶柄与枝条连接处有梭形镂空孔洞",
    "树干双生，挺拔通直，分枝点位于上部三分之一处",
    "叶片表面有细密叶脉或以重色点染表现风动"
]

# ==================== 辅助函数 ====================
def load_images(folder, exclude_list=None):
    paths, names = [], []
    if not os.path.exists(folder): return paths, names
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(extensions) and f not in (exclude_list or []):
            paths.append(os.path.join(folder, f))
            names.append(f)
    return paths, names

def extract_fg_image_features(image_paths):
    feats = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        inputs = image_processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            img_feat = fg_model.get_image_features(**inputs)
            img_feat = img_feat / img_feat.norm(p=2, dim=-1, keepdim=True)
        feats.append(img_feat.cpu().numpy().flatten())
    return np.array(feats)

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

def compute_fused_features(image_paths, text_feat_768, alpha=0.7):
    img_feats = extract_fg_image_features(image_paths)
    fused = alpha * img_feats + (1 - alpha) * text_feat_768
    norms = np.linalg.norm(fused, axis=1, keepdims=True) + 1e-8
    return fused / norms

def extract_local_clip_feature(image_path, bbox):
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    crop = image.crop((int(w*bbox[0]), int(h*bbox[1]), int(w*bbox[2]), int(h*bbox[3])))
    img_input = preprocess(crop).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = clip_model.encode_image(img_input)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().flatten()

# 孔洞锚点
POSITIVE_ANCHORS = ["凝懋.png", "龙门皇浦公.png"]
GENERAL_ANCHOR = "巩县第1窟.png"
PSEUDO_ANCHOR = "石碑.jpeg"
WIRELESS_ANCHORS = ["莫高窟.jpg", "洛神赋.png", "龙陵关.jpg"]

def get_anchor_feat(anchor_list, folder=single_compare_folder):
    feats = []
    for fname in anchor_list:
        if fname in MANUAL_BBOX:
            path = os.path.join(folder, fname) if fname != "龙门皇浦公.png" else os.path.join("龙门石窟", fname)
            feats.append(extract_local_clip_feature(path, MANUAL_BBOX[fname]))
    return np.mean(feats, axis=0)

anchor_pos = get_anchor_feat(POSITIVE_ANCHORS); anchor_pos /= np.linalg.norm(anchor_pos)+1e-8
anchor_general = get_anchor_feat([GENERAL_ANCHOR]); anchor_general /= np.linalg.norm(anchor_general)+1e-8
anchor_pseudo = get_anchor_feat([PSEUDO_ANCHOR]); anchor_pseudo /= np.linalg.norm(anchor_pseudo)+1e-8
anchor_wireless = get_anchor_feat(WIRELESS_ANCHORS); anchor_wireless /= np.linalg.norm(anchor_wireless)+1e-8

def classify_hole_and_weight(image_path):
    fname = os.path.basename(image_path)
    if fname not in MANUAL_BBOX: return 1.0, "未标注"
    local_feat = extract_local_clip_feature(image_path, MANUAL_BBOX[fname])
    sims = {
        "清晰孔洞": np.dot(local_feat, anchor_pos),
        "概括性镂空": np.dot(local_feat, anchor_general),
        "伪孔洞": np.dot(local_feat, anchor_pseudo),
        "无线纹": np.dot(local_feat, anchor_wireless)
    }
    category = max(sims, key=sims.get)
    weights = {"清晰孔洞": 1.02, "概括性镂空": 1.01, "伪孔洞": 0.97, "无线纹": 0.95}
    return weights[category], category

TRUNK_THICK = "凝懋.png"; TRUNK_THIN = "莫高窟.jpg"
trunk_thick_feat = extract_local_clip_feature(os.path.join(single_compare_folder, TRUNK_THICK), TRUNK_BBOX[TRUNK_THICK])
trunk_thick_feat /= np.linalg.norm(trunk_thick_feat)+1e-8
trunk_thin_feat = extract_local_clip_feature(os.path.join(single_compare_folder, TRUNK_THIN), TRUNK_BBOX[TRUNK_THIN])
trunk_thin_feat /= np.linalg.norm(trunk_thin_feat)+1e-8

def get_trunk_weight(image_path):
    fname = os.path.basename(image_path)
    if fname not in TRUNK_BBOX: return 1.0
    local_feat = extract_local_clip_feature(image_path, TRUNK_BBOX[fname])
    diff = np.dot(local_feat, trunk_thick_feat) - np.dot(local_feat, trunk_thin_feat)
    return np.clip(0.95 + (diff + 0.15) / 0.5 * 0.1, 0.95, 1.05)

# 扰动函数
def gaussian_blur(img):
    return Image.fromarray(cv2.GaussianBlur(np.array(img), (5,5), 1.0))

def random_erase(img, size=64):
    arr = np.array(img).copy()
    h, w = arr.shape[:2]
    if w > size and h > size:
        x = np.random.randint(0, w - size)
        y = np.random.randint(0, h - size)
        arr[y:y+size, x:x+size] = 0
    return Image.fromarray(arr)

# ==================== 主程序 ====================
print("加载原始图像...")
orig_paths, _ = load_images(base_folder)
other_paths, other_names = load_images(single_compare_folder, EXCLUDE_FILES)

# 学习原始投影
orig_img_feats = extract_fg_image_features(orig_paths)
base_text_feat_512 = extract_clip_text_features(attribute_prompts)
base_text_feat_512 = base_text_feat_512 / (np.linalg.norm(base_text_feat_512)+1e-8)
orig_text_feats_512 = np.tile(base_text_feat_512, (len(orig_paths), 1))
proj_matrix = fit_projection(orig_text_feats_512, orig_img_feats, alpha_reg=0.1)
base_text_feat_768 = apply_projection(base_text_feat_512, proj_matrix)
base_text_feat_768 = base_text_feat_768 / (np.linalg.norm(base_text_feat_768) + 1e-8)

orig_fused = compute_fused_features(orig_paths, base_text_feat_768, ALPHA)
prototype = np.mean(orig_fused, axis=0); prototype /= np.linalg.norm(prototype) + 1e-8

# 原始得分
print("计算原始最终得分...")
other_fused = compute_fused_features(other_paths, base_text_feat_768, ALPHA)
base_sims = prototype @ other_fused.T
original_scores = []
for path, name, base_sim in zip(other_paths, other_names, base_sims):
    hole_w, _ = classify_hole_and_weight(path)
    trunk_w = get_trunk_weight(path)
    final = base_sim * hole_w * trunk_w
    original_scores.append(final)
original_scores = np.array(original_scores)
original_ranks = np.argsort(np.argsort(-original_scores)) + 1

# 扰动特征计算函数
def compute_perturbed_scores(perturb_fn):
    """扰动后重新提取全局融合特征并计算最终得分"""
    perturbed_scores = []
    for path in other_paths:
        img = Image.open(path).convert("RGB")
        perturbed_img = perturb_fn(img)
        # 保存临时文件以提取特征
        tmp_path = "temp_perturb.png"
        perturbed_img.save(tmp_path)
        # 提取扰动图像的FG-CLIP特征并融合
        img_feat = extract_fg_image_features([tmp_path])[0]
        fused = ALPHA * img_feat + (1 - ALPHA) * base_text_feat_768
        fused = fused / (np.linalg.norm(fused) + 1e-8)
        g_sim = np.dot(prototype, fused)
        hole_w, _ = classify_hole_and_weight(path)  # 局部权重用原图
        trunk_w = get_trunk_weight(path)
        final = g_sim * hole_w * trunk_w
        perturbed_scores.append(final)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return np.array(perturbed_scores)

# 测试高斯模糊
print("测试高斯模糊...")
blur_scores = compute_perturbed_scores(gaussian_blur)
blur_ranks = np.argsort(np.argsort(-blur_scores)) + 1
rho_blur, p_blur = spearmanr(original_ranks, blur_ranks)
print(f"高斯模糊 Spearman ρ = {rho_blur:.4f}, p = {p_blur:.4f}")

# 测试随机擦除
print("测试随机擦除...")
erase_scores = compute_perturbed_scores(random_erase)
erase_ranks = np.argsort(np.argsort(-erase_scores)) + 1
rho_erase, p_erase = spearmanr(original_ranks, erase_ranks)
print(f"随机擦除 Spearman ρ = {rho_erase:.4f}, p = {p_erase:.4f}")

print("\n稳健性测试完成。")