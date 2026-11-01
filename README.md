# NIR Dialogue Classification (NPC Intent & Sentiment Router)

Многозадачная мультиязычная (RU / EN) система классификации диалоговых реплик NPC для игровых движков и RPG-диалогов.

Модели одновременно классифицируют каждую фразу по двум независимым выходам (Multi-Task Heads):
1. **Dialogue Intent** (8 классов): `greeting`, `farewell`, `quest`, `trade`, `threat`, `lore`, `gratitude`, `other`.
2. **Dialogue Sentiment** (3 класса): `friendly`, `aggressive`, `neutral`.

Репозиторий весов на Hugging Face: [**XJoyken/nir-classification-models**](https://huggingface.co/XJoyken/nir-classification-models)

---

## 1. Линейка моделей

| Версия | Архитектура и токенизация | Особенности и назначение | RU Intent F1 / Acc | EN Intent F1 / Acc | CPU Latency |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **`v1`** | FastText (300d) + Bi-LSTM (hidden=128) | Базовая легковесная модель на сырых данных `unl_pred.csv` | 0.824 / 89.9% | 0.832 / 90.5% | ~0.8 мс |
| **`v2`** | FastText (300d) + Bi-LSTM (hidden=128) | Обучена на отфильтрованном золотом датасете `gold-ds.csv` | 0.847 / 93.0% | 0.852 / 93.1% | ~0.8 мс |
| **`v3`** | FastText + **Bi-LSTM + Additive Attention** | Внимание над всеми токенами, балансировка редких классов (`threat`/`quest`), BPE-16k для RU (0% OOV) | 0.846 / 92.7% | 0.845 / 92.7% | **~1.0 мс** |
| **`v4`** | **Компактный контекстный трансформер** | `cointegrated/rubert-tiny2` (RU) и `sentence-transformers/all-MiniLM-L6-v2` (EN). Глубокий контекст, понимание скрытых угроз | **0.882 / 94.4%** | **0.929 / 96.6%** | **~2.0–5.6 мс** |

---

## 2. Быстрый старт

### Установка окружения

```bash
# Клонирование репозитория
git clone git@github.com:XJoyken/NIR.git
cd NIR

# Создание и активация виртуального окружения
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

# Установка зависимостей
pip install -r requirements.txt
```

---

### Скачивание весов моделей (Hugging Face)

Тяжёлые бинарные веса моделей (`.pt`) и словари (`.pkl`) централизованно хранятся на Hugging Face Hub. 

Вы можете скачать их одной командой:

```bash
# Скачать все недостающие версии моделей (v1..v4 для RU и EN):
python code/download_weights.py

# Или скачать конкретную версию (например, v4):
python code/download_weights.py --version 4

# Доступные флаги:
#   --version <1|2|3|4|all>   Номер версии
#   --lang <ru|en|both>       Язык (по умолчанию оба)
#   --force                   Принудительно перезаписать файлы
```

> **Примечание:** Если вы не запустили скачивание вручную, скрипт инференса автоматически определит отсутствие весов и сам скачает нужную версию с Hugging Face при первом обращении.

---

## 3. Запуск инференса и классификации

Основной инструмент для работы с моделями — [`code/nir-classification.py`](code/nir-classification.py).

### 3.1. Интерактивная консоль (REPL-режим)

Запуск консоли с последней версией (`v4`):
```bash
python code/nir-classification.py
```

Команды внутри консоли:
* Введите любую фразу и нажмите Enter — модель мгновенно выведет топ интентов и сентиментов с вероятностями.
* `:v <1..4>` — переключить версию модели на лету (например, `:v 3`, `:v 2`).
* `:lang <ru|en>` — переключить язык (например, `:lang en`, `:l ru`).
* `:list` — показать список установленных версий.
* `:info` — показать детальную информацию об активной архитектуре.
* `q` или `exit` — выход из консоли.

---

### 3.2. Одиночные предсказания из терминала

```bash
# Классификация фразы на русском новейшей моделью v4:
python code/nir-classification.py 4 "Куда делся верховный лорд?"

# Запрос задания (квест):
python code/nir-classification.py 4 "Мне нужно найти пропавший древний свиток."

# Торговля и экипировка:
python code/nir-classification.py 4 "Сколько стоит этот заколдованный меч?"

# Классификация на английском языке (версия 4):
python code/nir-classification.py en 4 "How much does this enchanted sword cost?"

# Сравнение предсказаний между версиями (например, v2, v3 и v4):
python code/nir-classification.py 2 "Спасибо за помощь в шахте, ты спас нас."
python code/nir-classification.py 3 "Спасибо за помощь в шахте, ты спас нас."
python code/nir-classification.py 4 "Спасибо за помощь в шахте, ты спас нас."

# Запуск встроенного набора демо-фраз:
python code/nir-classification.py --demo
python code/nir-classification.py --lang en 4 --demo
```

---

## 4. Обучение и воспроизведение моделей

Все эксперименты обучаются на корпусе [`code/gold-ds.csv`](code/gold-ds.csv) (`103,494` строк) с единым зафиксированным разбиением (`seed=42`, 80% train / 20% val).

```bash
# Обучение модели Bi-LSTM + Attention (v3):
python code/run_experiment.py --version v3 --epochs 10 --skip-grid

# Обучение компактного трансформера RuBERT-tiny2 & MiniLM (v4):
python code/run_transformer.py --version v4 --epochs 5

# Быстрый проверочный прогон на подмножестве (например, 100 строк):
python code/run_experiment.py --version test --epochs 1 --subset 100 --skip-grid
```

После завершения обучения пайплайн автоматически формирует:
* Веса и метаданные в `code/model-versions/v{N}/`
* Машиночитаемые метрики в `code/versions/results_v{N}.json`
* Подробный markdown-отчёт в `code/versions/nir-classification-v{N}.md`

---

## 5. Запуск автотестов

Репозиторий включает набор из 20 автоматических тестов, проверяющих:
* 100% обратную совместимость `v1` и `v2` (побайтовое совпадение `MD5` и вероятностей).
* Работу внимания, пулинга и BPE-токенизации.
* Работу трансформера `v4` на краевых случаях (пустые строки, опечатки, растянутый сленг).
* Позиционные аргументы CLI и переключение версий в REPL.

Запуск тестов:
```bash
python code/test_versions.py
```

---

## 6. Структура проекта

```text
NIR/
├── README.md                      # Главная документация проекта
├── requirements.txt               # Зависимости Python
├── .gitignore                     # Исключение весов (*.pt, *.pkl), кэшей и временных файлов
│
├── code/
│   ├── download_weights.py        # Скрипт скачивания весов с Hugging Face Hub
│   ├── nir-classification.py      # Консольный инференс и интерактивный REPL
│   ├── model_def.py               # Bi-LSTM + Attention + Focal Loss (v1, v2, v3)
│   ├── transformer_model_def.py   # MultiHeadTransformer (v4: rubert-tiny2 & MiniLM)
│   ├── version_utils.py           # Загрузчик моделей с авто-скачиванием и версионированием
│   ├── run_experiment.py          # Пайплайн обучения Bi-LSTM (v1-v3)
│   ├── run_transformer.py         # Пайплайн обучения трансформеров (v4)
│   ├── test.py                    # Проверочный скрипт
│   ├── test_versions.py           # Полный набор из 20 автотестов
│   ├── gold-ds.csv                # Обучающий датасет (103k диалогов)
│   │
│   ├── model-versions/            # Локальные веса моделей (загружаются с HF)
│   │   ├── v1/ ... v4/            # nir_model_{ru,en}.pt и nir_meta_{ru,en}.pkl
│   │
│   └── versions/                  # Отчёты об экспериментах
│       ├── nir-classification-v1.md ... nir-classification-v4.md
│       └── results_v1.json ... results_v4.json
```

---

## 7. Лицензия и ограничения

* Веса моделей на Hugging Face предоставлены по лицензии **`cc-by-nc-nd-4.0`** (только для личного и некоммерческого тестирования, без права создания коммерческих производных).
* Код проекта защищён авторским правом.

