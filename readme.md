# TTCD Robustness Pilot

Пилотный проект для проверки пайплайна исследования робастности детектора
временных устройств управления дорожным движением (TTCD) в зонах дорожных работ.

## Цель пилота

Проверить сквозную цепочку: данные → аугментация → обучение → оценка → метрики,
**не подбирая решения по тестовым результатам**.

## Критерии успеха пилота

1. Пайплайн выполняется без ошибок на всех конфигурациях.
2. Визуальная инспекция аугментаций: ≥ 90% применений выглядят реалистично.
3. Метрики на пилотном val согласуются с ручной проверкой (расхождение < 5%).
4. Экстраполированное время основной серии ≤ доступного бюджета.

## Структура репозитория

├── configs/ # Конфигурации обучения
│ ├── pilot_baseline.yaml
│ └── pilot_proposed.yaml
├── data/processed/ # Обработанные данные (не коммитятся)
│ └── splits_manifest/ # Списки кадров по сплитам
├── docs/ # Документация
│ ├── versions.md
│ └── annotation_protocol.md
├── results/pilot/ # Результаты пилота
│ ├── baseline/ # Baseline модель
│ │ ├── args.yaml # Параметры обучения
│ │ ├── results.csv # Лог эпох
│ │ ├── stratified_results_v2.json # Результаты стратифицированной оценки
│ │ └── weights/best.pt # Лучшие веса
│ └── proposed/ # Proposed модель
├── scripts/ # Скрипты
│ ├── convert_gtsdb_to_coco.py
│ ├── prepare_gtsdb_splits.py
│ ├── run_pilot_baseline.py
│ ├── run_pilot_proposed.py
│ ├── evaluate_stratified_v2.py
│ ├── diagnose_high_iou_v2.py
│ ├── count_objects_per_split.py
│ └── verify_artifacts.py
└── REPRODUCIBILITY.md # Инструкция по воспроизведению

## Воспроизведение

## 1. Установка
Требуется Python 3.11.9 (pyenv).

~/.pyenv/versions/3.11.9/bin/python -m venv .venv
source .venv/bin/activate.fish
pip install -r requirements.txt

## 2. Данные
1. Скачать GTSDB: http://benchmark.ini.rub.de/?section=gtsdb&subsection=dataset

2. Распаковать в data/raw/gtsdb/FullIJCNN2013/

3. Конвертация и разбиение:
    python scripts/convert_gtsdb_to_coco.py
    python scripts/prepare_gtsdb_splits.py

## 3. Обучение
Baseline (стандартные аугментации):

python scripts/run_pilot_baseline.py

Proposed (усиленные геометрические аугментации):

python scripts/run_pilot_proposed.py

## 4. Оценка
Стратифицированная оценка (Baseline + Proposed):

python scripts/evaluate_stratified_v2.py

## 5. Диагностика
Детальная диагностика уровня High с IoU:

python scripts/diagnose_high_iou_v2.py

## Таблица контрольных сумм SHA256

| Файл | SHA256 |
|------|--------|
| `yolov8m.pt` (предобученные веса) | `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5` |
| `results/pilot/baseline/weights/best.pt` | `a7d40ea0bfcba95fc742aa32b452c642e88c7f570fdda654059f950eaf20aaa5` |
| `results/pilot/proposed/weights/best.pt` | `c41c97ff41383cdcb9153afff8062910be002d4de0f86665fe2a2fbae4052d00` |

## Таблица результатов стратифицированной оценки

| Уровень искажения | Baseline mAP@0.5 | Proposed mAP@0.5 |
|-------------------|------------------|------------------|
| Clean             | 0.9793           | 0.9691           |
| Medium            | 0.7707           | 0.7491           |
| High              | 0.6779           | 0.6677           |

## Таблица ключевых параметров

| Параметр | Значение |
|----------|----------|
| Архитектура | YOLOv8m (25.8M параметров) |
| Датасет | GTSDB (900 изображений, 1213 объекта, 4 класса) |
| Разбиение | 630 / 135 / 135 (собственное, seed=42) |
| Размер входа | 640×640 |
| Batch size | 8 |
| Эпохи | 30 (early stopping patience=10) |
| Optimizer | AdamW (auto-selected, lr=0.00125) |
| Выбор checkpoint | `best.pt` по максимуму `mAP50-95` на validation |
| Ultralytics | 8.3.40 |
| PyTorch | 2.5.1+cu124 |
| OpenCV | 4.10.0 |
| GPU | NVIDIA GeForce RTX 3060 Laptop (6 GB VRAM) |
| Random seed | 42 |
| Порог уверенности при инференсе | 0.5 |
| Порог IoU при оценке | 0.7 |

## Таблица эпох best.pt

| Модель | Эпоша best.pt | mAP50 | mAP50-95 | fitness |
|-------------------|------------------|------------------|------------------|------------------|
| Baseline            | 30           | 	0.9792          | 0.8297 | 0.8447 |
| Proposed          | 28           | 0.9664           | 0.7477 | 0.7477 |