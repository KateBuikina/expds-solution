"""Проверяет, какие классы присутствуют в масках датасета."""
import sys, yaml
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from my_utils.file_scanner import FileScanner
from dataset import ArchaeologicalDataset
from paths import resolve_data_root

_cfg = Path(__file__).resolve().parent / "config.yaml"
with open(_cfg, encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

data_cfg = cfg["data"]
_root = resolve_data_root(data_cfg["root_dir"], _cfg)
scanner = FileScanner.from_data_cfg(_root, data_cfg)
pairs = scanner.scan()
print(f"Найдено пар: {len(pairs)}")

ds = ArchaeologicalDataset(
    pairs=pairs,
    class_names=cfg["classes"]["names"],
    chunk_size=tuple(data_cfg["chunk_size"]),
    cache=False,
)

class_counter = Counter()
empty_masks = 0

for i, sample in enumerate(ds):
    mask = sample["mask"].numpy()
    unique, counts = np.unique(mask, return_counts=True)
    for cls, cnt in zip(unique, counts):
        class_counter[int(cls)] += int(cnt)
    if mask.max() == 0:
        empty_masks += 1
    if i % 10 == 0:
        print(f"  [{i}/{len(ds)}] обработано...", end="\r")

print(f"\n{'='*50}")
print(f"Чанков с пустыми масками (только фон): {empty_masks}/{len(ds)}")
print(f"\nРаспределение пикселей по классам:")
total = sum(class_counter.values())
for cls_idx, name in enumerate(cfg["classes"]["names"]):
    cnt = class_counter.get(cls_idx, 0)
    pct = 100 * cnt / total if total > 0 else 0
    bar = "█" * int(pct / 2)
    print(f"  [{cls_idx}] {name:<30} {cnt:>12,} px  {pct:5.2f}%  {bar}")