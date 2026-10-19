# NIR Dialogue Classification — Multilingual Pipeline & Inference Engine

Welcome to the **NIR Dialogue Classification** codebase. This module provides an end-to-end deep learning pipeline for multi-task gameplay dialogue classification, supporting both **Russian (`ru`)** and **English (`en`)** speech.

The models simultaneously classify speech into:
1. **Dialogue Intent** (8 classes): `farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`.
2. **Dialogue Sentiment** (3 classes): `aggressive`, `friendly`, `neutral`.

---

## Table of Contents

- [1. Architecture & Design Principles](#1-architecture--design-principles)
- [2. Directory & Asset Structure](#2-directory--asset-structure)
- [3. Datasets & Preprocessing](#3-datasets--preprocessing)
- [4. Training Pipeline (`run_experiment.py`)](#4-training-pipeline-run_experimentpy)
  - [Pipeline Overview](#pipeline-overview)
  - [CLI Arguments & Terminal Usage](#cli-arguments--terminal-usage)
  - [Execution Examples](#execution-examples)
- [5. Interactive & CLI Inference Tool (`nir-classification.py`)](#5-interactive--cli-inference-tool-nir-classificationpy)
  - [Terminal Arguments & Syntax](#terminal-arguments--syntax)
  - [Interactive REPL Mode & In-Console Commands](#interactive-repl-mode--in-console-commands)
  - [Single Phrase Prediction](#single-phrase-prediction)
  - [Demo Mode](#demo-mode)
- [6. Verification & Dataset Testing (`test.py`)](#6-verification--dataset-testing-testpy)
  - [CLI Arguments & Terminal Usage](#cli-arguments--terminal-usage-1)
- [7. Automated Test Suite (`test_versions.py`)](#7-automated-test-suite-test_versionspy)
- [8. Benchmark & Evaluation Results](#8-benchmark--evaluation-results)
  - [Dataset Version Comparison: v1 vs v2](#dataset-version-comparison-v1-vs-v2)
  - [Cross-Lingual Comparison: Russian (`ru`) vs English (`en`)](#cross-lingual-comparison-russian-ru-vs-english-en)
  - [Detailed Class-by-Class Performance (v2)](#detailed-class-by-class-performance-v2)
  - [Confidence Thresholding & OOV Analysis](#confidence-thresholding--oov-analysis)
  - [Architectural Grid Search Summary](#architectural-grid-search-summary)
- [9. Supporting Modules & Notebooks](#9-supporting-modules--notebooks)
- [10. Quick Start Guide](#10-quick-start-guide)

---

## 1. Architecture & Design Principles

### Model Architecture (`model_def.py`)
The primary model is `MultiHeadTextModel`:
- **Embedding Layer**: 300-dimensional embeddings loaded from compressed FastText vectors:
  - Russian (`ru`): `geowac_small.bin` (pre-trained on GeoWAC / Russian web corpora).
  - English (`en`): `english_ft.bin` (pre-trained on Common Crawl / Wikipedia).
  - Embeddings are fine-tuned end-to-end (`ready_ft` variant) during training.
- **Encoder**: Bidirectional Long Short-Term Memory network (**Bi-LSTM**, `hidden=128`, 2 layers combined forward + backward yielding a 256-dimensional representation). A 1D Convolutional encoder (**CNN**, filter sizes 2, 3, 4 with 64 feature maps each) is also available and benchmarked.
- **Sequence Handling**: Dynamic sequence lengths handled via PyTorch's `pack_padded_sequence` and `pad_sequence` with minimum padding length of 4 tokens.
- **Classification Heads**: Dual parallel linear classification heads with dropout (`p=0.3`):
  - `intent_head`: $\mathbb{R}^{256} \to \mathbb{R}^{8}$
  - `sent_head`: $\mathbb{R}^{256} \to \mathbb{R}^{3}$
- **Objective Function**: Multi-task joint loss:
  $$\mathcal{L} = \mathcal{L}_{\text{CE}}(\text{Intent}) + \mathcal{L}_{\text{CE}}(\text{Sentiment})$$

### Strict Directory-Based Versioning (`version_utils.py`)
- Checkpoints are saved strictly under versioned subdirectories: `model-versions/v{N}/`.
- Both languages are co-located in the version directory:
  - `nir_model_ru.pt` & `nir_meta_ru.pkl`
  - `nir_model_en.pt` & `nir_meta_en.pkl`
- **Zero Root Pollution**: Root copies (legacy `npc_*` or duplicates) are eliminated.
- **Dynamic Auto-Increment**: The training pipeline inspects existing directories and assigns the next increment (`v1` and `v2` exist $\to$ next is `v3`). If a temporary folder is deleted, it safely rolls back.

---

## 2. Directory & Asset Structure

```text
code/
├── README.md                      # This documentation file
├── gold-ds.csv                    # Filtered gold-standard dataset (103,494 rows, sep='|')
├── geowac_small.bin               # Compressed FastText embeddings for Russian (300d)
├── english_ft.bin                 # Compressed FastText embeddings for English (300d)
│
├── model_def.py                   # PyTorch MultiHeadTextModel definition (Bi-LSTM & CNN)
├── version_utils.py               # Version resolution, auto-increment, and checkpoint loaders
├── run_experiment.py              # Unified multilingual training & evaluation pipeline
├── nir-classification.py          # Interactive CLI inference REPL & single prediction tool
├── test.py                        # Dataset verification & sanity check script
├── test_versions.py               # Comprehensive 17-test automated test suite
│
├── clean-ds.ipynb                 # Notebook that filtered raw unl_pred.csv down to gold-ds.csv
├── fasttext_experiment.ipynb      # FastText exploratory training & seed benchmarking
├── test.ipynb                     # Exploratory analysis notebook
│
├── model-versions/                # Checkpoint repository
│   ├── v1/                        # v1 Models (trained on unl_pred.csv, 118,463 rows)
│   │   ├── nir_model_ru.pt        # Russian model weights (Bi-LSTM)
│   │   ├── nir_meta_ru.pkl        # Russian vocabulary (24,556 tokens) & class mappings
│   │   ├── nir_model_en.pt        # English model weights (Bi-LSTM)
│   │   └── nir_meta_en.pkl        # English vocabulary (11,137 tokens) & class mappings
│   └── v2/                        # v2 Models (trained on gold-ds.csv, 103,494 rows) [LATEST]
│       ├── nir_model_ru.pt        # Russian model weights (Bi-LSTM)
│       ├── nir_meta_ru.pkl        # Russian vocabulary (22,481 tokens) & class mappings
│       ├── nir_model_en.pt        # English model weights (Bi-LSTM)
│       └── nir_meta_en.pkl        # English vocabulary (10,329 tokens) & class mappings
│
└── versions/                      # Performance logs & detailed markdown reports
    ├── nir-classification-v1.md   # Unified RU + EN report for v1
    ├── nir-classification-v2.md   # Unified RU + EN report for v2
    ├── results_v1.json            # Machine-readable evaluation metrics for v1
    └── results_v2.json            # Machine-readable evaluation metrics for v2
```

---

## 3. Datasets & Preprocessing

### Datasets Overview
- **`unl_pred.csv`** (118,463 rows): Baseline raw subtitle dialogue dataset used to train **v1**.
- **`gold-ds.csv`** (103,494 rows): Golden clean dataset produced via [clean-ds.ipynb](file:///Users/daniel/Code/NLP/code/clean-ds.ipynb) and used to train **v2**.
  - Rows flagged with `needs_review == True` (uncertain/conflicting labels) or `intent_pred == "drop"` were filtered out.
  - Retains columns: `sub_id`, `english`, `russian`, `sentiment_pred`, `intent_pred`, `p_intent`, `p_sent`, `needs_review`, `rule_reason`.

### Data Preprocessing & Splitting
- **Delimiter**: Pipe-separated values (`sep='|'`).
- **Splits**: 80% Train (`82,795` rows) and 20% Validation (`20,699` rows), stratified by `intent_pred`.
- **Tokenization**: Regex lowercase word-level tokenization (`re.findall(r"\w+", text.lower())`).
- **Vocabulary**: Frequency threshold `min_freq=2`.
  - Special tokens: `<pad>` at index `0`, `<unk>` at index `1`.
  - Vocabulary sizes:
    - **v2 Russian**: 22,481 unique tokens.
    - **v2 English**: 10,329 unique tokens (significantly more compact due to morphology).

---

## 4. Training Pipeline (`run_experiment.py`)

[run_experiment.py](file:///Users/daniel/Code/NLP/code/run_experiment.py) is a unified training pipeline that trains both Russian and English models in a single execution or independently.

### Pipeline Overview
For each selected language:
1. **Asset Validation**: Checks for local FastText weights (`geowac_small.bin` or `english_ft.bin`) and automatically downloads them if absent.
2. **Vocabulary & Pretrained Matrix**: Builds vocabulary and extracts 300d embeddings. Trains an auxiliary in-domain FastText model on the corpus for architectural benchmarking.
3. **TF-IDF Baseline**: Trains a `char_wb` (n-grams 2–5) Logistic Regression baseline for intent and sentiment.
4. **Architectural Grid Search** *(optional, skippable)*: Evaluates 10 combinations (5 embedding modes $\times$ 2 encoders: LSTM vs CNN) over 8 epochs on a 50k train / 20k validation subset.
5. **Full Model Training**: Trains the full Bi-LSTM with fine-tuned FastText embeddings (`ready_ft`) using Adam (`lr=1e-3`, batch size 256) over $N$ epochs. Best checkpoint is tracked by validation $(\text{Intent F1} + \text{Sentiment F1})$.
6. **Detailed Evaluation**:
   - Generates full `classification_report` for both heads.
   - Computes confidence threshold curves ($\ge 0.0, 0.5, 0.7, 0.9$).
   - Calculates Out-Of-Vocabulary (OOV) rate and performance on `<unk>` vs clean samples.
7. **Artifact Export**:
   - Saves model weights to `model-versions/v{N}/nir_model_{lang}.pt`.
   - Saves vocabulary and label mappings to `model-versions/v{N}/nir_meta_{lang}.pkl`.
   - Writes unified metrics to `versions/results_v{N}.json`.
   - Generates a human-readable comparative report in `versions/nir-classification-v{N}.md`.

### CLI Arguments & Terminal Usage

```bash
python code/run_experiment.py [pos_version] [pos_csv] [options]
```

#### Positional Arguments
- `pos_version` *(optional)*: Target version label (e.g., `1`, `2`, `v3`, `auto`). Overridden by `--version` if both are supplied. Default: `auto` (automatically creates next version folder).
- `pos_csv` *(optional)*: Path to the dataset CSV file. Overridden by `--csv` if supplied. Default: `code/gold-ds.csv`.

#### Optional Arguments & Flags
| Flag | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `-v`, `--version` | `str` | `auto` | Target version folder name (e.g., `auto`, `v3`, `3`). |
| `-l`, `--lang` | `str` | `both` | Languages to train. Choices: `both`, `all`, `ru`, `en`, `russian`, `english`. |
| `--csv` | `str` | `gold-ds.csv` | Explicit path to dataset CSV (`gold-ds.csv` or `unl_pred.csv`). |
| `--epochs` | `int` | `10` | Number of training epochs for the full Bi-LSTM model. |
| `--subset` | `int` | `None` | Subsample dataset to $N$ rows for fast dry-run / verification. |
| `--skip-grid` | flag | `False` | Skip the 10-variant architectural grid search to save time. |
| `--device` | `str` | `None` | Compute device (`cuda`, `mps`, `cpu`). Auto-detects CUDA/MPS by default. |

### Execution Examples

#### 1. Full Production Training (Both Languages, Next Version)
```bash
python code/run_experiment.py --epochs 10
```
*Trains both Russian and English models on `gold-ds.csv`, runs grid search, performs full evaluation, and writes checkpoints to `model-versions/v3/`.*

#### 2. Fast Training Skipping Grid Search
```bash
python code/run_experiment.py --skip-grid --epochs 10
```

#### 3. Single-Language Training (English Only)
```bash
python code/run_experiment.py -l en --skip-grid --version v2
```

#### 4. Quick Verification Run on Small Subset
```bash
python code/run_experiment.py --subset 500 --epochs 2 --skip-grid
```

---

## 5. Interactive & CLI Inference Tool (`nir-classification.py`)

[nir-classification.py](file:///Users/daniel/Code/NLP/code/nir-classification.py) is the primary user-facing tool for classifying gameplay dialogue. It provides a terminal REPL, single-shot phrase classification, model version listing, and demo modes.

### Terminal Arguments & Syntax

```bash
python code/nir-classification.py [pos_args...] [options]
```

#### Intelligent Positional Argument Resolution
You can pass language, version, and text directly as positional parameters in any order:
```bash
# Classify Russian phrase with latest default model (v2, RU):
python code/nir-classification.py "Мне нужно найти пропавший свиток"

# Classify English phrase with latest model (v2, EN):
python code/nir-classification.py en "I need to find the lost scroll"

# Classify English phrase using version 1:
python code/nir-classification.py en 1 "I need to find the lost scroll"
python code/nir-classification.py 1 english "I need to find the lost scroll"

# Launch interactive REPL directly into English mode:
python code/nir-classification.py en
python code/nir-classification.py en 2
```

#### Flags and Named Arguments
| Flag | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `-l`, `--lang` | `str` | `ru` | Language model to load (`ru`, `en`, `russian`, `english`, `rus`, `eng`). |
| `-v`, `--version` | `str` | `latest` | Model version (`1`, `2`, `v1`, `v2`, `latest`). |
| `-p`, `--phrase`, `--text` | `str` | `None` | Phrase to classify non-interactively. |
| `-k`, `--top` | `int` | `3` | Number of top predicted classes to display. |
| `--demo` | flag | `False` | Run predefined gameplay test phrases for the active language. |
| `--list-versions` | flag | `False` | List all installed model versions and supported languages, then exit. |
| `--device` | `str` | `None` | Compute device (`cpu`, `cuda`, `mps`). |

### Interactive REPL Mode & In-Console Commands

Running without a phrase enters the interactive REPL:
```bash
python code/nir-classification.py
```

Console prompt displays active language and version: `[RU:v2] Phrase > `

#### In-Console Commands:
| Command | Example | Description |
| :--- | :--- | :--- |
| `:v <num>` | `:v 1` or `:v 2` | Hot-swap active model version without restarting the process. |
| `:lang <lang>` | `:lang en` or `:l ru` | Hot-swap active language model (`ru` $\leftrightarrow$ `en`). |
| `:list` / `:ls` | `:list` | Print table of all installed versions and language support flags. |
| `:info` | `:info` | Display active model metadata (vocabulary size, classes, device). |
| `:help` / `?` | `:help` | Show interactive command help. |
| `q` / `exit` | `q` | Exit the REPL. |

**Example Interactive Session:**
```text
=================================================================
NIR Dialogue Classification - Interactive Testing Console
=================================================================
  Active Version  : v2
  Active Language : RU
  Vocabulary Size : 22,481 tokens
  Intent Classes  : 8 (farewell, gratitude, greeting, lore, other, quest, threat, trade)
  Sentiment Head  : 3 (aggressive, friendly, neutral)
  Inference Device: cuda
-----------------------------------------------------------------
[RU:v2] Phrase > Привет, путник!
--------------------------------------------------
Phrase: "Привет, путник!"
  Intent    : greeting     ( 99.1%)
  Sentiment : friendly     ( 92.4%)
  Top Intents    : greeting (99.1%) | other (0.5%) | quest (0.2%)
  Top Sentiments : friendly (92.4%) | neutral (7.2%) | aggressive (0.4%)
--------------------------------------------------

[RU:v2] Phrase > :lang en
[SWITCH] Switched active language to: EN (Version: v2, Vocab: 10,329)

[EN:v2] Phrase > How much for this sword?
--------------------------------------------------
Phrase: "How much for this sword?"
  Intent    : trade        ( 98.7%)
  Sentiment : neutral      ( 96.1%)
  Top Intents    : trade (98.7%) | other (0.8%) | quest (0.3%)
  Top Sentiments : neutral (96.1%) | friendly (3.2%) | aggressive (0.7%)
--------------------------------------------------

[EN:v2] Phrase > :v 1
[SWITCH] Switched active model to version: v1 (EN, Vocab: 11,137)

[EN:v1] Phrase > q
Exiting.
```

### Single Phrase Prediction
```bash
# Russian:
python code/nir-classification.py -p "Отдай кошелек или я перережу тебе глотку!"

# English:
python code/nir-classification.py en -p "Give me your purse or I'll slit your throat!"
```

### Demo Mode
Run built-in test phrases curated across all 8 intents:
```bash
# Run Russian demo:
python code/nir-classification.py --demo

# Run English demo on version 2:
python code/nir-classification.py en --demo --version 2
```

### List Model Versions
```bash
python code/nir-classification.py --list-versions
```
**Output:**
```text
Available model versions:
  - v1: [RU, EN]
  - v2: [RU [latest], EN [latest]]
```

---

## 6. Verification & Dataset Testing (`test.py`)

[test.py](file:///Users/daniel/Code/NLP/code/test.py) is a standalone verification script used to validate dataset integrity, check column structures, and test forward pass inference on loaded models.

### CLI Arguments & Terminal Usage

```bash
python code/test.py [pos_args...] [options]
```

#### Arguments
- `pos_args`: Positional language (`ru`, `en`) or version (`1`, `2`, `latest`).
- `-l`, `--lang`: Language (`ru` or `en`, default: `ru`).
- `-v`, `--version`: Model version (default: `latest`).
- `--dataset-only`: Only verify dataset loading without loading model weights.

#### Examples
```bash
# Verify dataset and latest Russian model:
python code/test.py

# Verify English v2 model:
python code/test.py english 2

# Verify dataset only:
python code/test.py --dataset-only
```

---

## 7. Automated Test Suite (`test_versions.py`)

[test_versions.py](file:///Users/daniel/Code/NLP/code/test_versions.py) contains **17 automated unit and integration tests** ensuring full system stability across both languages and versions:

1. `test_available_versions`: Detects valid versions (`v1`, `v2`) for `ru`, `en`, and any language.
2. `test_empty_directory_handling`: Confirms corrupted/empty folders are ignored by `only_valid=True` but reserved for next version numbering.
3. `test_latest_and_next_version`: Validates latest resolution (`v2`) and next version increment (`v3`).
4. `test_normalize_version`: Tests parsing of aliases (`1`, `'v1'`, `'latest'`, `'auto'`, file paths, directory paths).
5. `test_load_default_and_explicit_ru_and_en`: Verifies weights loading and correct vocabulary sizes (22,481 for RU v2, 10,329 for EN v2).
6. `test_normalize_lang`: Tests language normalization (`ru`, `en`, `russian`, `english`, case variations).
7. `test_load_with_full_language_names`: Verifies loading with full strings (`"russian"`, `"english"`).
8. `test_weights_are_different`: Checks MD5 checksums and tensor shapes to confirm v1 and v2 weights are distinct.
9. `test_dynamic_next_version_and_deletion`: Tests atomic version creation and safe rollback upon deletion.
10. `test_no_root_duplicate_artifacts`: Ensures root directory `code/` remains clean of duplicate weights or pickles.
11. `test_sync_root_alias_is_noop_and_never_creates_root_copies`: Verifies no-op alias resolution.
12. `test_invalid_version_error`: Checks clean exception throwing on nonexistent versions.
13. `test_inference_prediction_ru_and_en`: Tests single-phrase predictions on sample greeting phrases.
14. `test_repl_interaction_and_switching`: Simulates interactive REPL session with `:v` and `:lang` switching.
15. `test_cli_positional_arguments`: Executes 10 CLI subprocess calls testing positional combinations and aliases.
16. `test_edge_case_inputs`: Asserts resilience against empty strings, punctuation-only (`???`), and digits.
17. `test_run_experiment_quick_training`: Executes an end-to-end training cycle on a 60-sample subset, creates `v3`, validates outputs, and cleans up.

### Running the Test Suite
```bash
python code/test_versions.py
```
*(All 17 tests execute in ~18 seconds).*

---

## 8. Benchmark & Evaluation Results

All detailed metrics are automatically logged to [versions/nir-classification-v2.md](file:///Users/daniel/Code/NLP/code/versions/nir-classification-v2.md) and [versions/results_v2.json](file:///Users/daniel/Code/NLP/code/versions/results_v2.json).

### Dataset Version Comparison: v1 vs v2

| Parameter / Metric | Version 1 (`v1`) | Version 2 (`v2`) | Impact of Data Cleaning |
| :--- | :---: | :---: | :--- |
| **Source Dataset** | `unl_pred.csv` | `gold-ds.csv` | Filtered ambiguous / noisy labels |
| **Total Rows** | 118,463 | 103,494 | -14,969 noisy rows removed |
| **Validation Rows** | 23,693 | 20,699 | Clean 20% validation set |
| **RU Intent Macro-F1** | 0.8243 | **0.8467** | **+0.0224** (+2.7% relative gain) |
| **RU Intent Accuracy** | 89.95% | **93.03%** | **+3.08%** absolute gain |
| **RU Sentiment Macro-F1** | 0.7789 | **0.7898** | **+0.0109** |
| **RU Sentiment Accuracy** | 85.74% | **87.49%** | **+1.75%** |
| **EN Intent Macro-F1** | 0.8359 | **0.8521** | **+0.0162** |
| **EN Intent Accuracy** | 90.04% | **93.05%** | **+3.01%** |
| **EN Sentiment Macro-F1** | 0.7963 | **0.8126** | **+0.0163** |
| **EN Sentiment Accuracy** | 86.43% | **88.22%** | **+1.79%** |

### Cross-Lingual Comparison: Russian (`ru`) vs English (`en`)

Evaluation on the **v2** validation dataset (20,699 rows):

| Metric | Russian Model (`ru`) | English Model (`en`) | Delta (EN vs RU) | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Vocabulary Size** | 22,481 | 10,329 | **-12,152** | English morphology is far more compact |
| **OOV Rate (`<unk>`)** | 33.5% | **12.4%** | **-21.1%** | 2.7x fewer out-of-vocabulary words in English |
| **Intent Macro-F1** | 0.8467 | **0.8521** | **+0.0054** | English slightly outperforms Russian |
| **Intent Accuracy** | 93.03% | **93.05%** | **+0.02%** | Equivalent top-1 accuracy |
| **Sentiment Macro-F1** | 0.7898 | **0.8126** | **+0.0228** | Significantly cleaner sentiment signal in English |
| **Sentiment Accuracy** | 87.49% | **88.22%** | **+0.73%** | English sentiment leads by +0.73% |

### Detailed Class-by-Class Performance (v2)

#### Intent Classification (8 classes)
| Class | Support | Russian F1-Score | English F1-Score | Best Performing Language |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 1,015 | **0.8139** | 0.7691 | Russian (+0.0448) |
| `gratitude` | 706 | **0.9482** | 0.9394 | Russian (+0.0088) |
| `greeting` | 419 | **0.8074** | 0.7852 | Russian (+0.0222) |
| `lore` | 977 | 0.8115 | **0.8536** | English (+0.0421) |
| `other` | 15,689 | **0.9602** | 0.9601 | Balanced (~0.960) |
| `quest` | 869 | 0.8329 | **0.8420** | English (+0.0091) |
| `threat` | 541 | 0.7645 | **0.8069** | English (+0.0424) |
| `trade` | 483 | 0.8347 | **0.8604** | English (+0.0257) |
| **Macro Average** | **20,699** | **0.8467** | **0.8521** | **English (+0.0054)** |

#### Sentiment Classification (3 classes)
| Class | Support | Russian F1-Score | English F1-Score | Delta (EN vs RU) |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 3,117 | 0.6809 | **0.7318** | **+0.0509** |
| `friendly` | 2,228 | 0.7664 | **0.7798** | **+0.0134** |
| `neutral` | 15,354 | 0.9223 | **0.9263** | **+0.0040** |
| **Macro Average** | **20,699** | **0.7898** | **0.8126** | **+0.0228** |

### Confidence Thresholding & OOV Analysis

Filtering predictions by model confidence allows trading coverage for near-perfect precision in production gameplay systems:

| Confidence Threshold | RU Coverage | RU Accuracy | EN Coverage | EN Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| **All Predictions ($\ge 0.0$)** | 100.0% | 93.03% | 100.0% | 93.05% |
| **High Confidence ($\ge 0.5$)** | 99.0% | 93.48% | 99.3% | 93.42% |
| **Very High ($\ge 0.7$)** | 93.8% | 95.32% | 95.0% | 95.20% |
| **Extreme ($\ge 0.9$)** | 84.5% | **97.39%** | 87.9% | **97.05%** |

#### Out-Of-Vocabulary (OOV) Impact
- **Russian Model**:
  - Validation rows containing `<unk>`: 33.5% (6,939 rows).
  - Performance on samples with `<unk>`: Intent Macro-F1 = `0.7964`, Sentiment Macro-F1 = `0.7434`.
  - Performance on clean in-vocab samples: Intent Macro-F1 = `0.8689`, Sentiment Macro-F1 = `0.8158`.
- **English Model**:
  - Validation rows containing `<unk>`: 12.4% (2,572 rows).
  - Performance on samples with `<unk>`: Intent Macro-F1 = `0.7914`, Sentiment Macro-F1 = `0.7625`.
  - Performance on clean in-vocab samples: Intent Macro-F1 = `0.8601`, Sentiment Macro-F1 = `0.8208`.

### Architectural Grid Search Summary

Evaluated on 50,000 training and 20,000 validation samples (8 epochs):

| Embedding Variant | Encoder | Russian Intent F1 | Russian Sent F1 | English Intent F1 | English Sent F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `random` | LSTM | 0.7961 | 0.7637 | 0.8349 | 0.8053 |
| `random` | CNN | 0.7680 | 0.7377 | 0.8199 | 0.7840 |
| `ready_frozen` | LSTM | 0.8105 | 0.7656 | 0.7764 | 0.7497 |
| `ready_frozen` | CNN | 0.8049 | 0.7601 | 0.7747 | 0.7625 |
| **`ready_ft` (Selected)** | **LSTM** | **0.8288** | **0.7840** | **0.8248** | **0.7955** |
| `ready_ft` | CNN | 0.8189 | 0.7826 | 0.8300 | 0.7866 |
| `own_frozen` | LSTM | 0.7646 | 0.7320 | 0.8076 | 0.7809 |
| `own_frozen` | CNN | 0.6672 | 0.6387 | 0.7358 | 0.7150 |
| `own_ft` | LSTM | 0.8236 | 0.7781 | 0.8485 | 0.8108 |
| `own_ft` | CNN | 0.7979 | 0.7580 | 0.8122 | 0.7899 |

*Conclusion*: Fine-tuning pre-trained FastText vectors with a Bi-LSTM encoder (`ready_ft` + LSTM) provides the strongest generalized multi-task representations across both languages.

---

## 9. Supporting Modules & Notebooks

- **[clean-ds.ipynb](file:///Users/daniel/Code/NLP/code/clean-ds.ipynb)**: Data hygiene notebook that reads raw predictions, filters out ambiguous rows (`needs_review == False` and `intent_pred != "drop"`), and exports `gold-ds.csv`.
- **[fasttext_experiment.ipynb](file:///Users/daniel/Code/NLP/code/fasttext_experiment.ipynb)**: Exploratory research notebook evaluating various FastText embedding parameters, training dynamics across multiple random seeds, and learning rate schedules.
- **[test.ipynb](file:///Users/daniel/Code/NLP/code/test.ipynb)**: Interactive notebook for inspecting dataset distributions, examining tokenization boundaries, and debugging tensor representations.
- **[model_def.py](file:///Users/daniel/Code/NLP/code/model_def.py)**: Standalone definition of `MultiHeadTextModel`.
- **[version_utils.py](file:///Users/daniel/Code/NLP/code/version_utils.py)**: Versioning management helper functions (`load_model_and_meta`, `save_model_version`, `resolve_model_paths`, `get_next_version`, `list_available_versions`, `normalize_lang`).

---

## 10. Quick Start Guide

### Step 1: Environment Setup
Ensure PyTorch and required dependencies are installed:
```bash
pip install torch numpy pandas scikit-learn gensim compress-fasttext
```

### Step 2: Run Tests
Run the test suite to verify model checkpoints and CLI utilities:
```bash
python code/test_versions.py
```

### Step 3: Interactive Dialogue Classification
Launch the testing REPL:
```bash
python code/nir-classification.py
```
*(Switch to English at any time using `:lang en` or to version 1 using `:v 1`).*

### Step 4: Retrain or Create a New Version
Train `v3` across both languages:
```bash
python code/run_experiment.py --epochs 10
```
*(Results and updated reports will automatically be written to `versions/results_v3.json` and `versions/nir-classification-v3.md`).*

