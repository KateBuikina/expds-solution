# Система ИИ для поиска археологических объектов

**Курсовая работа** | группа **8ПМ5Л**  
**Участники:** Буйкина Екатерина, Ядрушкин Амаду, Казанцев Александр

## Постановка задачи

Создание системы ИИ для поиска и идентификации объектов на поверхности и на глубине до 5 м по данным сенсоров (аэрофото, спутник, лидар, магнитометрия). Цель — сегментация археологических объектов и экспорт в GeoJSON.

## Что сделано

| Модальность | Данные | Модель |
|-------------|--------|--------|
| MAG | GeoTIFF (`maggr`) | U-Net, 3 класса |
| LAS | LAS/LAZ | U-Net ResNet34, 4→6 |
| LI | 4 TIFF (`_c/_ch/_g/_i`) | U-Net ResNet34, 4→6 |
| SAT | GeoTIFF (`SpOr`, `ae`) | U-Net ResNet34, 4→6 |
| ORTO | RGB GeoTIFF (`Or`) | U-Net ResNet34, 3→6 |

Классификатор модальности, маршрутизация, векторизация, CLI, GUI, Docker (`sgromovtech/archeology-inference:v1`).

Классы: `kurgany_tselye`, `kurgany_povrezhdennye`, `gorodishcha`, `arkhitektury`, `fortifikatsii`.

## Архитектура

```
GeoTIFF/LAS → маршрутизация → router → segmenter (MAG/LAS/LI/SAT/ORTO) → GeoJSON
```

- `final_solution/inference/main.py` — CLI
- `pipeline_core/` — router, classifier, segmenter
- `utils/` — vectorizer, geo_export, las_grid, li_group
- `configs/pipeline.yaml` — веса, пороги, тайлинг

Веса в `final_solution/models/*.safetensors`, классификатор — `classifier_mobilenet_v3_small.pt`.

## Структура репозитория

```
expds-solution/
├── final_solution/     # inference, GUI, Docker
├── solution-mag/       # обучение MAG
├── solution-las/       # обучение LAS
├── solution-li/        # обучение LI
├── solution-sat-ae/    # обучение SAT
└── solution_orto/      # обучение ORTO
```

Данные: `../train-expds-2` (вне репозитория).

## Обучение

```bash
cd solution-<modality>
pip install -r requirements.txt
python train.py --config config.yaml
python train.py --config config.yaml --resume checkpoints/last
```

Ортофото: `cd solution_orto && python run_train_expds.py`

Веса после обучения — в `final_solution/models/` (`dispatch_table` в `pipeline.yaml`).

## Запуск инференса

Требуется Python 3.10+ и CUDA GPU.

```bash
cd final_solution
pip install -r requirements.txt
python inference/main.py /path/to/input /path/to/result.geojson
python gui_app.py   # GUI
```

Docker:

```bash
docker build -t sgromovtech/archeology-inference:v1 .
docker run --gpus all -v /input:/data/input -v /output:/data/output sgromovtech/archeology-inference:v1
```

Переменные: `INPUT_DIR`, `OUTPUT_GEOJSON`, `INFERENCE_TIME_BUDGET_SEC` (1500 с).

## Результат

GeoJSON FeatureCollection (EPSG:3857): `class_name`, `region_name`, `confidence`, `crs_hint`.
