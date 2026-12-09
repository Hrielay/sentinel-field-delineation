import os
from pathlib import Path
import pandas as pd
import rasterio
import numpy as np
import matplotlib.pyplot as plt

# Укажи путь к папке с твоим датасетом ("." — текущая папка)
DATA_DIR = Path(__file__).resolve().parent

print("=========================================")
print("1. СПИСОК ВСЕХ ФАЙЛОВ В ДАТАСЕТЕ")
print("=========================================")
for root, _, files in os.walk(DATA_DIR):
    for f in files:
        p = Path(root) / f
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f" - {p} ({size_mb:.2f} MB)")

print("\n=========================================")
print("2. СОДЕРЖИМОЕ EXCEL-ФАЙЛОВ")
print("=========================================")
excel_files = list(DATA_DIR.rglob("*.xls*"))
if not excel_files:
    print("Excel-файлы не найдены в этой папке.")
for p in excel_files:
    print(f"\nФайл: {p.name}")
    xl = pd.ExcelFile(p)
    for sheet in xl.sheet_names:
        df = xl.parse(sheet)
        print(f"Лист '{sheet}' | строк: {len(df)}, столбцов: {len(df.columns)}")
        print(df.head(5))

print("\n=========================================")
print("3. МЕТАДАННЫЕ ВСЕХ TIFF / TIF ФАЙЛОВ")
print("=========================================")
tif_files = sorted(list(DATA_DIR.rglob("*.tif*")))
for p in tif_files:
    with rasterio.open(p) as src:
        print(f"{p.name:25s} | каналов: {src.count:2d} | размер: {src.height}x{src.width} | тип: {src.dtypes[0]} | CRS: {src.crs} | res: {src.res}")