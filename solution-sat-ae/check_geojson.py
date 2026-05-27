import json
from pathlib import Path

# Ищем первый попавшийся geojson в папке с данными
root = Path(r"M:/train/train-expds-2")  # ← ваша папка с данными

geojson_files = list(root.rglob("*.geojson"))
print(f"Найдено geojson файлов: {len(geojson_files)}")

# Берём первый файл для проверки
gj_path = geojson_files[0]
print(f"Проверяем: {gj_path}")
print()

with open(gj_path, encoding="utf-8") as f:
    gj = json.load(f)

print(f"Всего объектов: {len(gj['features'])}")
print()

for i, feat in enumerate(gj["features"][:5]):
    print(f"--- Объект {i} ---")
    print(f"  geometry type: {feat['geometry']['type']}")
    print(f"  properties:    {feat.get('properties')}")