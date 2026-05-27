import json
from pathlib import Path
import rasterio
from shapely.geometry import shape

root = Path(r"M:/train/train-expds-2")

# Берём одну пару где есть объекты (городища)
tif_files = list(root.rglob("*SpOr*.tif")) + list(root.rglob("*SpOr*.tiff"))
geo_files = list(root.rglob("*городищ*.geojson"))

print(f"TIF файлов: {len(tif_files)}")
print(f"GeoJSON городищ: {len(geo_files)}")

if not tif_files or not geo_files:
    print("Файлы не найдены!")
    exit()

tif_path = tif_files[0]
geo_path = geo_files[0]

print(f"\nTIF:     {tif_path.name}")
print(f"GeoJSON: {geo_path.name}")

# Смотрим CRS и bbox TIF
with rasterio.open(tif_path) as src:
    print(f"\n--- TIFF ---")
    print(f"  CRS:    {src.crs}")
    print(f"  bounds: {src.bounds}")
    print(f"  size:   {src.width} x {src.height} px")
    print(f"  transform: {src.transform}")
    tif_bounds = src.bounds
    tif_crs = src.crs

# Смотрим bbox GeoJSON
with open(geo_path, encoding="utf-8") as f:
    gj = json.load(f)

print(f"\n--- GeoJSON ---")
print(f"  CRS в файле: {gj.get('crs', 'НЕ УКАЗАН')}")
print(f"  Объектов: {len(gj['features'])}")

all_coords = []
for feat in gj["features"]:
    geom = shape(feat["geometry"])
    all_coords.append(geom.bounds)
    print(f"  Полигон bounds: {geom.bounds}")

print(f"\n--- Сравнение ---")
print(f"  TIF bounds:     {tif_bounds}")
print(f"  GeoJSON bounds: {all_coords[0] if all_coords else 'нет'}")