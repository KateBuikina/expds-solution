"""
Диагностика: какие файлы есть для Шумгоры
"""
from pathlib import Path

root = Path("M:/train/train-expds-2/025_ШУМГОРА")

print("="*80)
print("ФАЙЛЫ РЕГИОНА ШУМГОРА\n")

# Все TIFF
tifs = list(root.rglob("*.tif")) + list(root.rglob("*.tiff"))
print(f"TIFF файлы ({len(tifs)}):")
for t in tifs:
    print(f"  {t.name}")
    print(f"    Путь: {t.relative_to(root)}")
    print(f"    Содержит 'SpOr': {'SpOr' in str(t)}")
    print(f"    Содержит 'Sp': {'Sp' in str(t)}")
    print()

# Все GeoJSON
geos = list(root.rglob("*.geojson"))
print(f"\nGeoJSON файлы ({len(geos)}):")
for g in geos:
    print(f"  {g.name}")
    print(f"    Путь: {g.relative_to(root)}")
    print(f"    Содержит 'SpOr' в ПУТИ: {'SpOr' in str(g)}")
    print(f"    Содержит 'SpOr' в ИМЕНИ: {'SpOr' in g.name}")
    print(f"    Содержит 'Sp' в ИМЕНИ: {'Sp' in g.name}")
    print()

# Анализ
print("="*80)
print("АНАЛИЗ СОПОСТАВЛЕНИЯ\n")

print("1. TIFF с 'SpOr':")
spor_tifs = [t for t in tifs if 'SpOr' in str(t)]
for t in spor_tifs:
    print(f"   ✅ {t.name}")

print(f"\n2. GeoJSON с 'SpOr' в имени:")
spor_geos_name = [g for g in geos if 'SpOr' in g.name]
if not spor_geos_name:
    print(f"   ❌ НЕТ!")
for g in spor_geos_name:
    print(f"   ✅ {g.name}")

print(f"\n3. GeoJSON с 'Sp' в имени (без 'Or'):")
sp_geos = [g for g in geos if 'Sp' in g.name and 'SpOr' not in g.name]
for g in sp_geos:
    print(f"   ⚠️  {g.name}")

print(f"\n4. GeoJSON с другими типами съёмки:")
other_geos = [g for g in geos if 'Sp' not in g.name]
for g in other_geos:
    print(f"   ℹ️  {g.name}")

print("\n" + "="*80)
print("ВЫВОД:")
if spor_geos_name:
    print(f"✅ Для SpOr TIFF есть {len(spor_geos_name)} GeoJSON с 'SpOr' в имени")
elif sp_geos:
    print(f"⚠️  Для SpOr TIFF НЕТ GeoJSON с 'SpOr' в имени")
    print(f"   Но ЕСТЬ {len(sp_geos)} GeoJSON с 'Sp_' в имени")
    print(f"   НУЖНО: захватывать файлы с 'Sp_' для SpOr съёмки!")
