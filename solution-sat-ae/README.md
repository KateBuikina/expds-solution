# Archaeological Object Detector — Training System

Модульная система обучения нейросети для семантической сегментации
археологических объектов по геопространственным данным (GeoTIFF + GeoJSON).

---

## 📂 Структура проекта

```
archaeological_detector/
├── config.yaml              # Главный конфиг
├── train.py                 # Точка входа
├── dataset.py               # PyTorch Dataset
├── dataloader.py            # DataLoader + аугментации
├── model.py                 # U-Net / SegFormer
├── losses.py                # CE, Dice, CE+Dice
├── metrics.py               # IoU, Dice coefficient
├── requirements.txt
├── utils/
│   ├── __init__.py
│   ├── file_scanner.py      # Рекурсивный поиск SpOr-файлов
│   └── logger.py            # Логирование (консоль + CSV + TensorBoard)
├── data/                    # Ваши данные (создайте вручную)
│   └── ... (SpOr*.tif / SpOr*.geojson)
├── checkpoints/             # Создаётся автоматически
└── logs/                    # Создаётся автоматически
```

---

## ⚙️ Установка

### 1. Создайте виртуальное окружение

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows
```

### 2. Установите зависимости

```bash
pip install -r requirements.txt
```

Для **предобученного U-Net энкодера** (опционально):
```bash
pip install segmentation-models-pytorch
```

Для **SegFormer** (опционально):
```bash
pip install transformers timm
```

---

## 📁 Подготовка данных

Разместите чанки в директории `data/` (или укажите другой путь в конфиге):

```
data/
  site_A/
    SpOr_chunk_001.tif
    SpOr_chunk_001.geojson
    nested/
      SpOr_chunk_042.tif
      SpOr_chunk_042.geojson
  SpOr_chunk_100.tif
  SpOr_chunk_100.geojson
```

**Требования к GeoJSON:**
- Каждый `Feature` должен иметь поле `properties.class` со значением одного из:
  `background`, `kurgany_tselye`, `kurgany_povrezhdennye`,
  `gorodishcha`, `fortifikatsii`, `arkhitektury`
- Геометрия: `Polygon` или `MultiPolygon` (предпочтительно)

**Пример GeoJSON:**
```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {
        "type": "Polygon",
        "coordinates": [[[...], [...]]]
      },
      "properties": {
        "class": "kurgany_tselye",
        "id": 1
      }
    }
  ]
}
```

---

## 🚀 Запуск обучения

### Базовый запуск

```bash
python train.py
```

### С указанием конфига

```bash
python train.py --config config.yaml
```

### Возобновление с чекпоинта

```bash
python train.py --config config.yaml --resume checkpoints/last.pt
```

---

## 🔧 Ключевые параметры конфига

| Параметр | Описание |
|---|---|
| `data.root_dir` | Корневая папка данных |
| `data.filter_keyword` | Фильтр имён файлов (default: `"SpOr"`) |
| `data.chunk_size` | Размер чанка `[H, W]` |
| `data.num_channels` | Число каналов TIFF (RGB=3, RGB+NIR=4) |
| `model.architecture` | `unet` или `segformer` |
| `model.encoder` | Энкодер для U-Net (resnet34, resnet50, …) |
| `model.pretrained` | Использовать ImageNet-веса |
| `training.epochs` | Число эпох |
| `training.batch_size` | Размер батча |
| `training.fp16` | Mixed precision (AMP) |
| `loss.name` | `cross_entropy` / `bce_dice` / `ce_dice` |
| `classes.class_weights` | Веса классов (null = равные) |

---

## 📊 TensorBoard

```bash
tensorboard --logdir logs/tb
```

Открыть в браузере: http://localhost:6006

---

## 📦 Результаты

После обучения:

| Файл | Описание |
|---|---|
| `checkpoints/best.pt` | Лучшая модель (по val_iou) |
| `checkpoints/last.pt` | Последний чекпоинт |
| `logs/training.csv` | Метрики по эпохам |
| `logs/<exp>.log` | Текстовый лог |
| `logs/tb/` | TensorBoard события |

### Загрузка весов

```python
import torch
from model import build_model
import yaml

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

model = build_model(cfg)
ckpt = torch.load("checkpoints/best.pt", map_location="cpu")
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Инференс
with torch.no_grad():
    logits = model(image_tensor)          # (B, C, H, W)
    prob_map = logits.softmax(dim=1)      # (B, C, H, W) — карта вероятностей
    pred_mask = prob_map.argmax(dim=1)    # (B, H, W)    — предсказанные классы
```

---

## 🩺 Проверка сканера файлов

```bash
python my_utils/file_scanner.py ./data SpOr
```

---

## 📋 Классы

| Индекс | Имя |
|---|---|
| 0 | background |
| 1 | kurgany_tselye |
| 2 | kurgany_povrezhdennye |
| 3 | gorodishcha |
| 4 | fortifikatsii |
| 5 | arkhitektury |
