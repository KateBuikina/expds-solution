"""
Детальный анализ содержимого GeoJSON файлов.
Показывает, сколько объектов каждого класса в каждом типе съёмки.
"""

import json
from pathlib import Path
from collections import defaultdict

root = Path("M:/train/train-expds-2")

# Находим все GeoJSON
all_geojson = list(root.rglob("*.geojson"))

print("=" * 80)
print(f"ДЕТАЛЬНЫЙ АНАЛИЗ GEOJSON ФАЙЛОВ")
print(f"Всего найдено: {len(all_geojson)} файлов\n")
print("=" * 80)

# Группируем по типу съёмки
by_survey_type = defaultdict(list)
by_class = defaultdict(list)

for gj_path in all_geojson:
    name = gj_path.stem.lower()

    # Определяем тип съёмки
    if '_spor_' in name or name.startswith('spor_'):
        survey_type = 'SpOr (спутник)'
    elif '_sp_' in name or name.startswith('sp_'):
        survey_type = 'Sp (спутник)'
    elif '_li_' in name or name.startswith('li_'):
        survey_type = 'Li (LiDAR)'
    elif '_ae_' in name or '_ае_' in name:
        survey_type = 'Ae (аэрофото)'
    elif '_la_' in name:
        survey_type = 'La (другое)'
    else:
        survey_type = 'Неизвестно'

    # Определяем класс из имени файла
    if 'целые' in name or 'tselye' in name:
        obj_class = 'kurgany_tselye'
    elif 'поврежд' in name or 'povr' in name:
        obj_class = 'kurgany_povrezhdennye'
    elif 'городищ' in name or 'gorodish' in name:
        obj_class = 'gorodishcha'
    elif 'фортифик' in name or 'fortif' in name:
        obj_class = 'fortifikatsii'
    elif 'архитект' in name or 'arkhit' in name:
        obj_class = 'arkhitektury'
    else:
        obj_class = 'unknown'

    # Читаем количество объектов
    try:
        with open(gj_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        num_features = len(data.get('features', []))
    except Exception as e:
        num_features = 0
        print(f"⚠️  Ошибка чтения {gj_path.name}: {e}")

    by_survey_type[survey_type].append({
        'path': gj_path,
        'class': obj_class,
        'features': num_features
    })

    by_class[obj_class].append({
        'path': gj_path,
        'survey': survey_type,
        'features': num_features
    })

# ============================================================================
# ОТЧЁТ ПО ТИПАМ СЪЁМКИ
# ============================================================================

print("\n📊 РАСПРЕДЕЛЕНИЕ ПО ТИПАМ СЪЁМКИ:\n")

for survey_type in sorted(by_survey_type.keys()):
    files = by_survey_type[survey_type]
    total_features = sum(f['features'] for f in files)

    print(f"{'=' * 80}")
    print(f"🔹 {survey_type}")
    print(f"   Файлов: {len(files)}")
    print(f"   Объектов: {total_features}")
    print()

    # Группируем по классам
    class_stats = defaultdict(lambda: {'files': 0, 'features': 0})
    for f in files:
        class_stats[f['class']]['files'] += 1
        class_stats[f['class']]['features'] += f['features']

    for cls in sorted(class_stats.keys()):
        stats = class_stats[cls]
        print(f"   [{cls}]")
        print(f"      Файлов:   {stats['files']}")
        print(f"      Объектов: {stats['features']}")

    print()

# ============================================================================
# ОТЧЁТ ПО КЛАССАМ
# ============================================================================

print("\n📊 РАСПРЕДЕЛЕНИЕ ПО КЛАССАМ:\n")

for obj_class in sorted(by_class.keys()):
    files = by_class[obj_class]
    total_features = sum(f['features'] for f in files)

    print(f"{'=' * 80}")
    print(f"🔹 {obj_class}")
    print(f"   Файлов: {len(files)}")
    print(f"   Объектов: {total_features}")
    print()

    # Группируем по типам съёмки
    survey_stats = defaultdict(lambda: {'files': 0, 'features': 0})
    for f in files:
        survey_stats[f['survey']]['files'] += 1
        survey_stats[f['survey']]['features'] += f['features']

    for survey in sorted(survey_stats.keys()):
        stats = survey_stats[survey]
        print(f"   [{survey}]")
        print(f"      Файлов:   {stats['files']}")
        print(f"      Объектов: {stats['features']}")

    print()

# ============================================================================
# СРАВНЕНИЕ ФИЛЬТРОВ
# ============================================================================

print("\n📊 СРАВНЕНИЕ ФИЛЬТРОВ:\n")
print("=" * 80)

# Фильтр "SpOr"
spor_files = [f for files in by_survey_type.values() for f in files
              if 'SpOr' in f['path'].stem or 'Sp_' in f['path'].stem]
spor_features = sum(f['features'] for f in spor_files)

# Без фильтра
all_features = sum(f['features'] for files in by_survey_type.values() for f in files)

print(f"Фильтр 'SpOr' (только спутниковые с Sp/SpOr в имени):")
print(f"   Файлов:   {len(spor_files)}")
print(f"   Объектов: {spor_features}")
print()

print(f"Без фильтра (все типы съёмки):")
print(f"   Файлов:   {len(all_geojson)}")
print(f"   Объектов: {all_features}")
print()

print(f"Разница:")
print(
    f"   Файлов:   +{len(all_geojson) - len(spor_files)} (+{100 * (len(all_geojson) - len(spor_files)) / max(len(spor_files), 1):.0f}%)")
print(
    f"   Объектов: +{all_features - spor_features} (+{100 * (all_features - spor_features) / max(spor_features, 1):.0f}%)")

print("\n" + "=" * 80)
print("\n💡 РЕКОМЕНДАЦИЯ:")
if all_features > spor_features * 2:
    print("   ✅ ИСПОЛЬЗУЙТЕ ВСЕ ТИПЫ СЪЁМКИ (filter_keyword: \"\")")
    print(f"   Вы получите в {all_features / max(spor_features, 1):.1f}x больше данных для обучения!")
else:
    print("   ⚠️  Большинство данных уже используется с фильтром 'SpOr'")
    print("   Можете оставить текущий фильтр")

print("\n" + "=" * 80)
