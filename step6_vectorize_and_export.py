import json
import time
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import shapes
from rasterio.crs import CRS
from shapely.geometry import shape
import matplotlib.pyplot as plt

t0 = time.time()
print("1. Загружаем маску сегментации и карты признаков...")
labels = np.load("fields_improved_labels.npy")
ndvi = np.load("ndvi_map.npy")
vh_vv = np.load("vh_vv_map.npy")

with rasterio.open("Sentinel-2L2A.tiff") as src:
    transform = src.transform
    bounds = src.bounds

with rasterio.open("ground_truth_classes.tif") as src_gt:
    gt_classes = src_gt.read(1)  # 1=bare_soil, 2=vegetation

# Считаем попиксельные статистики по каждому field_id (быстро через np.bincount)
max_id = int(labels.max())
valid = labels > 0
ids = labels[valid]

px_counts = np.bincount(ids, minlength=max_id + 1)
ndvi_sums = np.bincount(ids, weights=ndvi[valid], minlength=max_id + 1)
vhvv_sums = np.bincount(ids, weights=vh_vv[valid], minlength=max_id + 1)
c1_counts = np.bincount(ids, weights=(gt_classes[valid] == 1), minlength=max_id + 1)
c2_counts = np.bincount(ids, weights=(gt_classes[valid] == 2), minlength=max_id + 1)

print("2. Векторизуем растровую маску в полигоны...")
# Извлекаем полигоны только для пикселей > 0
geoms = []
field_ids = []

for geom_dict, val in shapes(labels.astype(np.int32), mask=(labels > 0), transform=transform):
    fid = int(val)
    poly = shape(geom_dict)
    # Сглаживаем пиксельную лесенку (~0.00012 град ≈ 10-12 м) и чиним топологию
    poly_smooth = poly.simplify(tolerance=0.00012, preserve_topology=True).buffer(0)
    if not poly_smooth.is_empty:
        geoms.append(poly_smooth)
        field_ids.append(fid)

gdf = gpd.GeoDataFrame({"field_id": field_ids}, geometry=geoms, crs="EPSG:4326")

# Если один field_id распался на несколько частей при simplify, объединяем их по field_id
gdf = gdf.dissolve(by="field_id", as_index=False)

print("3. Считаем точные площади в UTM Zone 37N (EPSG:32637) и добавляем атрибуты...")
gdf_utm = gdf.to_crs("EPSG:32637")
gdf["area_ha"] = (gdf_utm.geometry.area / 10_000.0).round(2)
gdf["perim_m"] = gdf_utm.geometry.length.round(1)
gdf["compactness"] = (
    4.0 * np.pi * gdf_utm.geometry.area / (gdf_utm.geometry.length ** 2 + 1e-6)
).round(3)

# Отфильтровываем слишком мелкие полигоны после сглаживания (< 0.8 га)
gdf = gdf[gdf["area_ha"] >= 0.8].copy().reset_index(drop=True)

# Привязываем спектральные и радарные статистики по field_id
fids = gdf["field_id"].to_numpy()
cnt = np.maximum(px_counts[fids], 1)

gdf["mean_ndvi"] = (ndvi_sums[fids] / cnt).round(4)
gdf["mean_vh_vv_db"] = (vhvv_sums[fids] / cnt).round(3)

c1 = c1_counts[fids]
c2 = c2_counts[fids]
gdf["land_type"] = np.where(c2 >= c1, "vegetation", "bare_soil")
gdf["class_purity"] = (np.maximum(c1, c2) / cnt).round(4)

# Перенумеровываем аккуратно от 1 до N
gdf["field_id"] = np.arange(1, len(gdf) + 1)

print(f"Итого валидных полигонов полей: {len(gdf)}")
print(gdf[["field_id", "land_type", "area_ha", "mean_ndvi", "mean_vh_vv_db", "class_purity"]].head(8))

# 4. Сохранение в GeoPackage (.gpkg) и GeoJSON (.geojson)
gpkg_path = "fields_polygons.gpkg"
geojson_path = "fields_polygons.geojson"

gdf.to_file(gpkg_path, layer="agricultural_fields", driver="GPKG")
gdf.to_file(geojson_path, driver="GeoJSON")
print(f"\nСохранены векторные слои: {gpkg_path} и {geojson_path}")

# 5. Сохранение метаданных и итоговых метрик в JSON
summary = {
    "region_bounds_wgs84": {
        "left": round(bounds.left, 6),
        "bottom": round(bounds.bottom, 6),
        "right": round(bounds.right, 6),
        "top": round(bounds.top, 6),
    },
    "crs": "EPSG:4326",
    "total_fields_count": int(len(gdf)),
    "total_arable_area_ha": round(float(gdf["area_ha"].sum()), 2),
    "mean_field_area_ha": round(float(gdf["area_ha"].mean()), 2),
    "median_field_area_ha": round(float(gdf["area_ha"].median()), 2),
    "vegetation_fields_count": int((gdf["land_type"] == "vegetation").sum()),
    "bare_soil_fields_count": int((gdf["land_type"] == "bare_soil").sum()),
    "mean_class_purity": round(float(gdf["class_purity"].mean()), 4),
    "models_comparison": {
        "baseline_s2_only": {
            "fields_count": 2728,
            "mean_area_ha": 34.51,
            "boundary_recall": 0.6186,
            "intra_ndvi_std": 0.0476,
            "purity": 0.9708,
        },
        "improved_s2_s1_texture": {
            "fields_count": 2902,
            "mean_area_ha": 32.44,
            "boundary_recall": 0.6204,
            "intra_ndvi_std": 0.0475,
            "purity": 0.9715,
        },
    },
}

with open("pipeline_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

# 6. Генерация 4 контрольных кропов для визуальной оценки качества (Этап 4 методички)
print("4. Генерируем иллюстрацию с 4 контрольными участками (validation_crops.png)...")
with rasterio.open("TRUE_COLOR.tif") as src_tc:
    tc = src_tc.read([1, 2, 3]).transpose(1, 2, 0).astype(np.float32)

p2, p98 = np.percentile(tc[tc > 0], (2, 98))
tc_norm = np.clip((tc - p2) / (p98 - p2 + 1e-6), 0, 1)

# 4 окна 500x500 пикселей (5x5 км) в разных частях сцены с плотными полями
crops = [
    (800, 1300, 1200, 1700, "Участок 1 (Северо-Запад)"),
    (1200, 1700, 2400, 2900, "Участок 2 (Центр)"),
    (2100, 2600, 1800, 2300, "Участок 3 (Юг)"),
    (2200, 2700, 3200, 3700, "Участок 4 (Юго-Восток, зона облачности)"),
]

# Внешние границы растровых меток для быстрой отрисовки поверх кропов
from scipy.ndimage import sobel
edges_vis = (np.abs(sobel(labels.astype(np.float32), axis=0)) + np.abs(sobel(labels.astype(np.float32), axis=1))) > 0

fig, axes = plt.subplots(2, 2, figsize=(14, 14))
for ax, (y0, y1, x0, x1, title) in zip(axes.ravel(), crops):
    patch = tc_norm[y0:y1, x0:x1].copy()
    edge_patch = edges_vis[y0:y1, x0:x1]
    # Подсвечиваем выделенные границы ярким желтым цветом
    patch[edge_patch] = [1.0, 0.9, 0.0]
    ax.imshow(patch)
    ax.set_title(title, fontsize=12)
    ax.axis("off")

plt.tight_layout()
plt.savefig("validation_crops.png", dpi=200)
print(f"Все готово за {time.time() - t0:.1f} сек!")