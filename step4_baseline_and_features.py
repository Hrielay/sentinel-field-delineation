import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import sobel, binary_closing, binary_opening
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import jaccard_score, f1_score, precision_score, recall_score

print("1. Загружаем растры и проверяем диапазоны значений...")
with rasterio.open("Sentinel-2L2A.tiff") as src2:
    s2 = src2.read().astype(np.float32)
    profile_s2 = src2.profile

with rasterio.open("Sentinel-1.tiff") as src1:
    s1 = src1.read().astype(np.float32)

with rasterio.open("ground_truth_classes.tif") as src_gt:
    gt_classes = src_gt.read(1)

print("S2 B04 min/max:", s2[3].min(), s2[3].max())
print("S2 SCL unique:", np.unique(s2[15])[:15])
print("S2 dataMask unique:", np.unique(s2[16])[:10])
print("S1 VV min/max:", s1[0].min(), s1[0].max())
print("S1 dataMask unique:", np.unique(s1[5])[:10])

# Бинарная целевая маска: 1 = поле (bare_soil или vegetation), 0 = не поле
y_binary = (gt_classes > 0).astype(np.uint8)

# 2. Базовые оптические признаки Sentinel-2 (Этап 2 методички: 4 понятных признака)
eps = 1e-6
b02, b03, b04, b08, b11 = s2[1], s2[2], s2[3], s2[7], s2[10]

ndvi = (b08 - b04) / (b08 + b04 + eps)
bsi = ((b11 + b04) - (b08 + b02)) / ((b11 + b04) + (b08 + b02) + eps)
ndwi = (b03 - b08) / (b03 + b08 + eps)

# Градиент Собеля по NDVI (показывает кромки полей)
grad_x = sobel(ndvi, axis=1)
grad_y = sobel(ndvi, axis=0)
ndvi_grad = np.hypot(grad_x, grad_y)

# 3. Восстанавливаем карту tile_id для честного пространственного разбиения (Spatial Split)
df_tiles = pd.read_csv("dataset.csv", usecols=["x", "y", "tile_id"])
H, W = y_binary.shape
tile_map = np.full((H, W), -1, dtype=np.int32)
tile_map[df_tiles["y"].to_numpy(), df_tiles["x"].to_numpy()] = df_tiles["tile_id"].to_numpy()

# Важно: в CSV записаны только пиксели полей (y_binary == 1), поэтому у фона tile_id == -1.
# Разделим всю карту на 10 пространственных полос (блоков) по горизонтали для честного Spatial Split!
block_map = (np.arange(W)[None, :] // (W // 10 + 1)).repeat(H, axis=0)
val_mask = np.isin(block_map, [2, 7])   # 20% территории (2 пространственные полосы) в валидацию
train_mask = ~val_mask

print(f"\nДоля полей в Train: {y_binary[train_mask].mean():.3f}, в Val: {y_binary[val_mask].mean():.3f}")

# --- BASELINE 1: Простая пороговая сегментация по индексам + морфология ---
# Поля обычно имеют либо высокий NDVI (посевы), либо высокий BSI (вспаханная земля) и низкий градиент внутри
raw_pred = ((ndvi > 0.35) | (bsi > 0.05)) & (ndvi_grad < 0.15)
clean_pred = binary_opening(raw_pred, structure=np.ones((3, 3)))
clean_pred = binary_closing(clean_pred, structure=np.ones((5, 5)))

y_val = y_binary[val_mask]
p_val_rule = clean_pred[val_mask].astype(np.uint8)

print("\n=== РЕЗУЛЬТАТЫ BASELINE 1 (Правила по NDVI/BSI + морфология) ===")
print(f"IoU:       {jaccard_score(y_val, p_val_rule):.4f}")
print(f"Dice/F1:   {f1_score(y_val, p_val_rule):.4f}")
print(f"Precision: {precision_score(y_val, p_val_rule):.4f}")
print(f"Recall:    {recall_score(y_val, p_val_rule):.4f}")

# --- BASELINE 2: Random Forest на 4 базовых признаках Sentinel-2 (подвыборка 200 тыс. пикселей) ---
X_stack = np.stack([ndvi, bsi, ndwi, ndvi_grad], axis=-1)
rng = np.random.default_rng(42)

train_indices = np.flatnonzero(train_mask)
sample_idx = rng.choice(train_indices, size=200_000, replace=False)

X_train_sub = X_stack.reshape(-1, 4)[sample_idx]
y_train_sub = y_binary.reshape(-1)[sample_idx]

rf = RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=42)
rf.fit(X_train_sub, y_train_sub)

# Предсказание на валидационной полосе
X_val_flat = X_stack[val_mask]
p_val_rf = rf.predict(X_val_flat)

print("\n=== РЕЗУЛЬТАТЫ BASELINE 2 (Random Forest на 4 признаках S2) ===")
print(f"IoU:       {jaccard_score(y_val, p_val_rf):.4f}")
print(f"Dice/F1:   {f1_score(y_val, p_val_rf):.4f}")
print(f"Precision: {precision_score(y_val, p_val_rf):.4f}")
print(f"Recall:    {recall_score(y_val, p_val_rf):.4f}")