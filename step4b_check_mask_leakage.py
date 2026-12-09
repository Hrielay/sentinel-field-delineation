import numpy as np
import rasterio

with rasterio.open("ground_truth_classes.tif") as src:
    gt = src.read(1)

with rasterio.open("Sentinel-2L2A.tiff") as src:
    s2_b04 = src.read(4)
    s2_mask = src.read(17)

with rasterio.open("Sentinel-1.tiff") as src:
    s1_vv = src.read(1)
    s1_mask = src.read(6)

with rasterio.open("TRUE_COLOR.tif") as src:
    tc_r = src.read(1)
    tc_a = src.read(4)

outside = (gt == 0)
inside = (gt > 0)

print("=== ПРОВЕРКА ЗНАЧЕНИЙ ВНУТРИ ПОЛЕЙ (gt > 0) И СНАРУЖИ (gt == 0) ===")
print(f"S2 B04 != 0 внутри полей: {(s2_b04[inside] != 0).mean()*100:.2f}%, снаружи: {(s2_b04[outside] != 0).mean()*100:.2f}%")
print(f"S2 dataMask > 0 внутри:   {(s2_mask[inside] > 0).mean()*100:.2f}%, снаружи: {(s2_mask[outside] > 0).mean()*100:.2f}%")
print(f"S1 VV valid внутри:       {(~np.isnan(s1_vv[inside])).mean()*100:.2f}%, снаружи: {(~np.isnan(s1_vv[outside])).mean()*100:.2f}%")
print(f"TRUE_COLOR != 0 внутри:   {(tc_r[inside] != 0).mean()*100:.2f}%, снаружи: {(tc_r[outside] != 0).mean()*100:.2f}%")