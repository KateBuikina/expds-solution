"""
Проверяет, определена ли функция filter_empty_pairs в dataset.py
"""
import sys
from pathlib import Path

print("=" * 70)
print("ПРОВЕРКА filter_empty_pairs")
print("=" * 70)

# Проверяем dataset.py
try:
    import dataset

    if hasattr(dataset, 'filter_empty_pairs'):
        print("\n✅ filter_empty_pairs ОПРЕДЕЛЕНА в dataset.py")

        # Тестируем функцию
        from my_utils.file_scanner import FileScanner
        import yaml

        from paths import resolve_data_root

        _cfg = Path(__file__).resolve().parent / "config.yaml"
        with open(_cfg, encoding='utf-8') as f:
            cfg = yaml.safe_load(f)

        _root = resolve_data_root(cfg["data"]["root_dir"], _cfg)
        scanner = FileScanner.from_data_cfg(_root, cfg["data"])
        pairs = scanner.scan()

        print(f"\nВсего пар: {len(pairs)}")

        filtered = dataset.filter_empty_pairs(pairs, cfg["classes"]["names"])
        removed = len(pairs) - len(filtered)

        print(f"После фильтрации: {len(filtered)}")
        print(f"Удалено пустых: {removed}")

        if removed > 0:
            print(f"\n✅ ФУНКЦИЯ РАБОТАЕТ! Удалено {removed} пустых масок")
        else:
            print("\n⚠️  ФУНКЦИЯ НЕ УДАЛЯЕТ ПУСТЫЕ МАСКИ!")
            print("   Возможно, все маски содержат объекты")
            print("   Или функция работает некорректно")
    else:
        print("\n❌ filter_empty_pairs НЕ ОПРЕДЕЛЕНА в dataset.py!")
        print("\n→ Нужно добавить функцию в dataset.py")
        print("→ Используйте: dataset_with_filter.py")

except ImportError as e:
    print(f"\n❌ ОШИБКА импорта dataset.py: {e}")
except Exception as e:
    print(f"\n❌ ОШИБКА: {e}")
    import traceback

    traceback.print_exc()

print("=" * 70)
