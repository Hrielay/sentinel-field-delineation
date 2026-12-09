import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
import matplotlib.pyplot as plt

print("1. Читаем только легкие колонки разметки из dataset.csv...")
cols_to_use = ["class", "x", "y", "tile_x", "tile_y", "tile_id"]
df = pd.read_csv("dataset.csv", usecols=cols_to_use)

print(f"Всего размеченных пикселей в CSV: {len(df):,}")
print("\nРаспределение классов в dataset.csv:")
print(df["class"].value_counts(dropna=False))
print(f"\nУникальных тайлов (tile_id): {df['tile_id'].nunique()}")
print(f"Диапазон x: [{df['x'].min()}, {df['x'].max()}], y: [{df['y'].min()}, {df['y'].max()}]")

# Читаем метаданные Sentinel-2 и назначаем правильную CRS (WGS84 = EPSG:4326)
with rasterio.open("Sentinel-2L2A.tiff") as src:
    H, W = src.height, src.width
    transform = src.transform
    s2 = src.read()

crs_wgs84 = CRS.from_epsg(4326)

# Кодируем строковые классы в числа (0 = нет данных / фон)
unique_classes = sorted(df["class"].dropna().unique())
class_to_id = {name: idx + 1 for idx, name in enumerate(unique_classes)}
print("\nСловарь классов:", class_to_id)

# Собираем 2D-растр разметки (3788 x 4721)
gt_mask = np.zeros((H, W), dtype=np.uint8)
tile_mask = np.full((H, W), -1, dtype=np.int32)

# Проверяем, что x и y попадают в границы изображения (x -> ширина/столбец, y -> высота/строка)
valid_coords = (df["x"] >= 0) & (df["x"] < W) & (df["y"] >= 0) & (df["y"] < H)
df_valid = df[valid_coords]

xs = df_valid["x"].to_numpy()
ys = df_valid["y"].to_numpy()
gt_mask[ys, xs] = df_valid["class"].map(class_to_id).fillna(0).astype(np.uint8)
tile_mask[ys, xs] = df_valid["tile_id"].to_numpy()

# Сохраняем маску разметки как GeoTIFF с координатной привязкой
gt_profile = {
    "driver": "GTiff",
    "height": H,
    "width": W,
    "count": 1,
    "dtype": "uint8",
    "crs": crs_wgs84,
    "transform": transform,
    "compress": "lzw",
}
with rasterio.open("ground_truth_classes.tif", "w", **gt_profile) as dst:
    dst.write(gt_mask, 1)
print("\nСохранен файл ground_truth_classes.tif (можно сразу открыть в QGIS!)")

# Проверка облачности по каналу SCL (16-й канал, индекс 15)
scl = s2[15]
data_mask = s2[16] == 1
cloud_px = np.isin(scl[data_mask], [3, 8, 9, 10]).sum()
print(f"Доля облаков и теней на Sentinel-2: {cloud_px / data_mask.sum() * 100:.2f}%")

# Читаем VV-канал Sentinel-1 (индекс 0)
with rasterio.open("Sentinel-1.tiff") as src1:
    vv = src1.read(1)

# Строим обзорную картинку (уменьшаем в 4 раза для быстрого рендера)
step = 4
rgb = np.stack([s2[3, ::step, ::step], s2[2, ::step, ::step], s2[1, ::step, ::step]], axis=-1).astype(np.float32)
p2, p98 = np.percentile(rgb[rgb > 0], (2, 98))
rgb_norm = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)

vv_sub = vv[::step, ::step]
vv_db = 10 * np.log10(np.maximum(vv_sub, 1e-6))

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
axes[0].imshow(rgb_norm)
axes[0].set_title("Sentinel-2 RGB (B04, B03, B02)")
axes[0].axis("off")

axes[1].imshow(vv_db, cmap="gray", vmin=np.percentile(vv_db, 2), vmax=np.percentile(vv_db, 98))
axes[1].set_title("Sentinel-1 VV (dB)")
axes[1].axis("off")

im = axes[2].imshow(gt_mask[::step, ::step], cmap="tab10", interpolation="nearest")
axes[2].set_title(f"Разметка из CSV: {class_to_id}")
axes[2].axis("off")
plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig("eda_overview.png", dpi=200)
print("Обзорная карта сохранена в eda_overview.png")