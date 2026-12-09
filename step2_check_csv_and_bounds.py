import pandas as pd
import rasterio

# 1. Смотрим географические координаты (bounds) растра, чтобы понять, где находится территория
with rasterio.open("Sentinel-2L2A.tiff") as src:
    print("=== ГЕОГРАФИЧЕСКИЙ ОХВАТ (BOUNDS) ===")
    print(src.bounds)
    print("Transform:", src.transform)

# 2. Читаем ТОЛЬКО первые 5 строк dataset.csv (не грузим 11.8 ГБ в RAM!)
print("\n=== ПЕРВЫЕ 5 СТРОК dataset.csv ===")
df_sample = pd.read_csv("dataset.csv", nrows=5)
print("Колонки:", list(df_sample.columns))
print(df_sample)