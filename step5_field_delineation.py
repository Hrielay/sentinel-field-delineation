import time
import numpy as np
import rasterio
from scipy.ndimage import sobel, gaussian_filter, uniform_filter, distance_transform_edt, label
from skimage.segmentation import watershed
from skimage.feature import peak_local_max

t0 = time.time()
print("1. Загружаем растры Sentinel-2, Sentinel-1 и карту классов...")
with rasterio.open("Sentinel-2L2A.tiff") as src2:
    s2 = src2.read().astype(np.float32)
    transform = src2.transform

with rasterio.open("Sentinel-1.tiff") as src1:
    s1 = src1.read().astype(np.float32)

with rasterio.open("ground_truth_classes.tif") as src_gt:
    gt_classes = src_gt.read(1)  # 0=фон, 1=bare_soil, 2=vegetation

# Валидная зона пахотных земель (исключаем зануленный фон)
roi = gt_classes > 0
H, W = roi.shape
eps = 1e-6

print("2. Считаем спектральные индексы Sentinel-2...")
# Каналы S2 (0-based): B02=1, B03=2, B04=3, B08=7, B11=10, B12=11
b02, b03, b04, b08, b11, b12 = s2[1], s2[2], s2[3], s2[7], s2[10], s2[11]

ndvi = np.where(roi, (b08 - b04) / (b08 + b04 + eps), 0.0)
bsi = np.where(roi, ((b11 + b04) - (b08 + b02)) / ((b11 + b04) + (b08 + b02) + eps), 0.0)
ndmi = np.where(roi, (b08 - b11) / (b08 + b11 + eps), 0.0)  # чувствителен к влаге и стерне

print("3. Считаем радарные признаки Sentinel-1 с подавлением спекл-шума...")
# Заполняем редкие NaN внутри ROI нулями и сглаживаем спекл-шум (фильтр 5x5)
vv = np.nan_to_num(s1[0], nan=0.0)
vh = np.nan_to_num(s1[1], nan=0.0)

vv_smooth = uniform_filter(vv, size=5)
vh_smooth = uniform_filter(vh, size=5)

vv_db = np.where(roi, 10.0 * np.log10(np.maximum(vv_smooth, 1e-5)), 0.0)
vh_db = np.where(roi, 10.0 * np.log10(np.maximum(vh_smooth, 1e-5)), 0.0)
rvi = np.where(roi, (4.0 * vh_smooth) / (vv_smooth + vh_smooth + eps), 0.0)  # Radar Vegetation Index

def norm_grad(arr, mask, sigma=1.2):
    """Считает нормированный модуль градиента Собеля внутри ROI."""
    sm = gaussian_filter(arr, sigma=sigma)
    gx = sobel(sm, axis=1)
    gy = sobel(sm, axis=0)
    g = np.hypot(gx, gy)
    g = np.where(mask, g, 0.0)
    p98 = np.percentile(g[mask], 98) + eps
    return np.clip(g / p98, 0.0, 1.5)

print("4. Строим карты градиентов (Baseline S2 vs Multi-sensor S2+S1)...")
g_ndvi = norm_grad(ndvi, roi, sigma=1.2)
g_bsi = norm_grad(bsi, roi, sigma=1.2)
g_ndmi = norm_grad(ndmi, roi, sigma=1.2)

# Текстурный контраст (локальное std по NDVI в окне 5x5)
ndvi_sq_mean = uniform_filter(ndvi**2, size=5)
ndvi_mean_sq = uniform_filter(ndvi, size=5) ** 2
tex_ndvi = np.sqrt(np.maximum(ndvi_sq_mean - ndvi_mean_sq, 0.0))
tex_ndvi = np.clip(tex_ndvi / (np.percentile(tex_ndvi[roi], 98) + eps), 0.0, 1.5)

# Радарные градиенты
g_vh = norm_grad(vh_db, roi, sigma=1.5)
g_rvi = norm_grad(rvi, roi, sigma=1.5)

# Карта границ для BASELINE (только 2 оптических признака S2)
edge_baseline = 0.6 * g_ndvi + 0.4 * g_bsi

# Карта границ для IMPROVED (синергия оптики S2 + SWIR + радара S1 + текстуры)
edge_improved = (
    0.35 * g_ndvi +
    0.20 * g_bsi +
    0.15 * g_ndmi +
    0.15 * g_vh +
    0.05 * g_rvi +
    0.10 * tex_ndvi
)

def segment_fields_watershed(edge_map, roi_mask, min_dist=18, min_area_px=100):
    """
    Выделяет отдельные поля методом Watershed:
    1. Находит центры однородных участков (максимумы удаленности от границ).
    2. Запускает водораздел по карте градиентов edge_map.
    3. Удаляет слишком мелкие сегменты (< min_area_px, ~1 га при 10м пикселе).
    """
    # Участки с низким градиентом считаем внутренностью полей
    interior = roi_mask & (edge_map < np.percentile(edge_map[roi_mask], 55))
    dist = distance_transform_edt(interior)
    dist_smooth = gaussian_filter(dist, sigma=3.0)

    # Локальные максимумы расстояния от границ = маркеры центров отдельных полей
    coords = peak_local_max(dist_smooth, min_distance=min_dist, labels=roi_mask)
    markers = np.zeros_like(roi_mask, dtype=np.int32)
    markers[coords[:, 0], coords[:, 1]] = np.arange(1, len(coords) + 1)

    # Водораздел по рельефу градиентов внутри ROI
    labels_ws = watershed(edge_map, markers, mask=roi_mask)

    # Фильтрация мелких осколков (< 100 пикселей ≈ 1 га)
    counts = np.bincount(labels_ws.ravel())
    small_ids = np.where(counts < min_area_px)[0]
    labels_clean = labels_ws.copy()
    labels_clean[np.isin(labels_clean, small_ids)] = 0

    # Перенумеровываем сегменты подряд: 1..N
    unique_ids = np.unique(labels_clean)
    unique_ids = unique_ids[unique_ids > 0]
    remap = np.zeros(labels_clean.max() + 1, dtype=np.int32)
    remap[unique_ids] = np.arange(1, len(unique_ids) + 1)
    return remap[labels_clean]

print("5. Запускаем сегментацию Watershed для обеих моделей...")
fields_base = segment_fields_watershed(edge_baseline, roi, min_dist=18, min_area_px=100)
fields_impr = segment_fields_watershed(edge_improved, roi, min_dist=18, min_area_px=100)

# Эталонные границы между классами bare_soil (1) и vegetation (2) внутри пашни
# (настоящая межа между паром и посевами, которую модель обязана находить!)
gt_edge = (
    (np.abs(sobel(gt_classes.astype(np.float32), axis=0)) +
     np.abs(sobel(gt_classes.astype(np.float32), axis=1))) > 0
) & roi

def evaluate_segmentation(seg_labels, name):
    n_fields = seg_labels.max()
    areas_px = np.bincount(seg_labels.ravel())[1:]
    # 1 пиксель ~ 10x10 м = 100 м² = 0.01 га
    areas_ha = areas_px * 0.01

    # Границы выделенных сегментов (с допуском +-1 пиксель)
    seg_grad = (
        (np.abs(sobel(seg_labels.astype(np.float32), axis=0)) +
         np.abs(sobel(seg_labels.astype(np.float32), axis=1))) > 0
    ) & roi
    from scipy.ndimage import binary_dilation
    seg_grad_dilated = binary_dilation(seg_grad, iterations=2)

    # Boundary Recall по реальным стыкам bare_soil / vegetation
    boundary_recall = seg_grad_dilated[gt_edge].mean()

    # Внутриполевая однородность (среднее std NDVI внутри каждого выделенного поля — чем ниже, тем лучше)
    # Считаем быстро через суммы и суммы квадратов по id сегмента
    valid = seg_labels > 0
    ids = seg_labels[valid]
    vals = ndvi[valid]
    cnt = np.bincount(ids)[1:]
    s1_sum = np.bincount(ids, weights=vals)[1:]
    s2_sum = np.bincount(ids, weights=vals**2)[1:]
    intra_std = np.sqrt(np.maximum(s2_sum / cnt - (s1_sum / cnt)**2, 0.0)).mean()

    # Чистота классов (насколько каждый полигон состоит только из bare_soil или только из vegetation)
    c1 = np.bincount(ids, weights=(gt_classes[valid] == 1))[1:]
    c2 = np.bincount(ids, weights=(gt_classes[valid] == 2))[1:]
    purity = (np.maximum(c1, c2) / cnt).mean()

    print(f"\n=== {name} ===")
    print(f"Выделено отдельных полей:      {n_fields}")
    print(f"Средняя площадь поля (га):     {areas_ha.mean():.2f} (медиана: {np.median(areas_ha):.2f})")
    print(f"Boundary Recall (стыки классов): {boundary_recall:.4f}")
    print(f"Внутриполевая однородность (std NDVI, ниже=лучше): {intra_std:.4f}")
    print(f"Классовая чистота полей (Purity): {purity:.4f}")

evaluate_segmentation(fields_base, "BASELINE (Только оптика S2: NDVI + BSI)")
evaluate_segmentation(fields_impr, "IMPROVED (Синергия S2 + SWIR + Радар S1 + Текстуры)")

# Сохраняем лучшую растровую сегментацию для следующего шага (векторизация в .gpkg)
np.save("fields_improved_labels.npy", fields_impr)
np.save("ndvi_map.npy", ndvi.astype(np.float32))
np.save("vh_vv_map.npy", (vh_db - vv_db).astype(np.float32))
print(f"\nГотово за {time.time() - t0:.1f} сек! Маски сохранены для векторизации в .gpkg.")