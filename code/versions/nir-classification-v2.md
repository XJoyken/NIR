# NIR Dialogue Classification — Unified Model Report (v2)

**Date:** October 2026  
**Target Tasks:** Multi-Head Dialogue Classification: `Intent` (8 classes) & `Sentiment` (3 classes)  
**Supported Languages:** Russian (`ru`) and English (`en`)  
**Dataset Reference:** `gold-ds.csv` (103,494 total rows)  
**Base Architecture:** FastText Pretrained Embeddings (`geowac_small.bin` for RU, `english_ft.bin` for EN, 300d) + Bi-LSTM Encoder (`hidden=128`, bidirectional, 256 feat dim)  
**Execution Hardware:** NVIDIA GeForce RTX 3080 via `cuda`  

---

## 1. Overview & Dataset Volume

- **Total Filtered Dataset Rows:** `103,494`
- **Russian Split:** Train `82,795` | Val `20,699` | Vocab `22,481` unique tokens
- **English Split:** Train `82,795` | Val `20,699` | Vocab `10,329` unique tokens
- **Shared Classification Heads:**
  - **Intent (8 classes):** `farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`
  - **Sentiment (3 classes):** `aggressive`, `friendly`, `neutral`

---

## 2. Russian Model Performance (`ru`)

**Model Artifacts:** `model-versions/v2/nir_model_ru.pt` & `nir_meta_ru.pkl`  
**Embedding Backbone:** FastText `geowac_small.bin` (300d)  
**Best Epoch:** 4 (Training time: 40.4s)  

### 2.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8020 | 91.70% | 0.8082 | 88.97% |
| **FastText (`ready_ft`) + Bi-LSTM** (Best Ep 4) | **0.8467** | **93.03%** | **0.7898** | **87.49%** |

### 2.2 Architectural Grid Search (RU)

| Embedding Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Best Epoch | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `random` | LSTM | 0.7961 | 0.7637 | 8 | 22.3s |
| `random` | CNN | 0.7680 | 0.7377 | 8 | 11.0s |
| `ready_frozen` | LSTM | 0.8105 | 0.7656 | 8 | 18.7s |
| `ready_frozen` | CNN | 0.8049 | 0.7601 | 8 | 8.9s |
| `ready_ft` | LSTM | 0.8288 | 0.7840 | 5 | 20.9s |
| `ready_ft` | CNN | 0.8189 | 0.7826 | 4 | 10.7s |
| `own_frozen` | LSTM | 0.7646 | 0.7320 | 8 | 18.8s |
| `own_frozen` | CNN | 0.6672 | 0.6387 | 8 | 8.8s |
| `own_ft` | LSTM | 0.8236 | 0.7781 | 8 | 21.0s |
| `own_ft` | CNN | 0.7979 | 0.7580 | 8 | 10.7s |

### 2.3 Detailed Class-by-Class Intent Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.8200 | 0.8079 | **0.8139** | 1,015 |
| `gratitude` | 0.9635 | 0.9334 | **0.9482** | 706 |
| `greeting` | 0.9027 | 0.7303 | **0.8074** | 419 |
| `lore` | 0.8433 | 0.7820 | **0.8115** | 977 |
| `other` | 0.9505 | 0.9702 | **0.9602** | 15,689 |
| `quest` | 0.8398 | 0.8262 | **0.8329** | 869 |
| `threat` | 0.8523 | 0.6932 | **0.7645** | 541 |
| `trade` | 0.8547 | 0.8157 | **0.8347** | 483 |
| **Macro Average** | **0.8783** | **0.8199** | **0.8467** | **20,699** |
| **Weighted Average** | **0.9290** | **0.9303** | **0.9291** | **20,699** |
| **Accuracy** | — | — | **93.03%** | 20,699 |

### 2.4 Detailed Class-by-Class Sentiment Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.7949 | 0.5954 | **0.6809** | 3,117 |
| `friendly` | 0.8318 | 0.7105 | **0.7664** | 2,228 |
| `neutral` | 0.8913 | 0.9555 | **0.9223** | 15,354 |
| **Macro Average** | **0.8393** | **0.7538** | **0.7898** | **20,699** |
| **Weighted Average** | **0.8703** | **0.8749** | **0.8691** | **20,699** |
| **Accuracy** | — | — | **87.49%** | 20,699 |

### 2.5 Confidence Thresholding & OOV Analysis (RU)

| Confidence Threshold | Coverage (%) | Intent Accuracy |
| :---: | :---: | :---: |
| $\ge 0.0$ | 100.0% | 93.03% |
| $\ge 0.5$ | 99.0% | 93.48% |
| $\ge 0.7$ | 93.8% | 95.32% |
| $\ge 0.9$ | 84.5% | 97.39% |

- **Validation OOV Rate (`<unk>`):** 33.5% (6,939 lines)
- **Performance with `<unk>`:** Intent Macro-F1: `0.7964` | Sentiment Macro-F1: `0.7434`
- **Performance without `<unk>`:** Intent Macro-F1: `0.8689` | Sentiment Macro-F1: `0.8158`

---

## 3. English Model Performance (`en`)

**Model Artifacts:** `model-versions/v2/nir_model_en.pt` & `nir_meta_en.pkl`  
**Embedding Backbone:** FastText `english_ft.bin` (300d)  
**Best Epoch:** 8 (Training time: 43.8s)  

### 3.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8014 | 91.61% | 0.8168 | 89.37% |
| **FastText (`ready_ft`) + Bi-LSTM** (Best Ep 8) | **0.8521** | **93.05%** | **0.8126** | **88.22%** |

### 3.2 Architectural Grid Search (EN)

| Embedding Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Best Epoch | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `random` | LSTM | 0.8349 | 0.8053 | 8 | 23.1s |
| `random` | CNN | 0.8199 | 0.7840 | 8 | 10.4s |
| `ready_frozen` | LSTM | 0.7764 | 0.7497 | 7 | 21.0s |
| `ready_frozen` | CNN | 0.7747 | 0.7625 | 7 | 8.9s |
| `ready_ft` | LSTM | 0.8248 | 0.7955 | 7 | 22.7s |
| `ready_ft` | CNN | 0.8300 | 0.7866 | 8 | 10.2s |
| `own_frozen` | LSTM | 0.8076 | 0.7809 | 8 | 21.1s |
| `own_frozen` | CNN | 0.7358 | 0.7150 | 7 | 9.1s |
| `own_ft` | LSTM | 0.8485 | 0.8108 | 8 | 22.7s |
| `own_ft` | CNN | 0.8122 | 0.7899 | 8 | 10.4s |

### 3.3 Detailed Class-by-Class Intent Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.7545 | 0.7842 | **0.7691** | 1,015 |
| `gratitude` | 0.9342 | 0.9448 | **0.9394** | 706 |
| `greeting` | 0.8133 | 0.7589 | **0.7852** | 419 |
| `lore` | 0.8662 | 0.8414 | **0.8536** | 977 |
| `other` | 0.9566 | 0.9637 | **0.9601** | 15,689 |
| `quest` | 0.8738 | 0.8124 | **0.8420** | 869 |
| `threat` | 0.8400 | 0.7763 | **0.8069** | 541 |
| `trade` | 0.8658 | 0.8551 | **0.8604** | 483 |
| **Macro Average** | **0.8630** | **0.8421** | **0.8521** | **20,699** |
| **Weighted Average** | **0.9301** | **0.9305** | **0.9302** | **20,699** |
| **Accuracy** | — | — | **93.05%** | 20,699 |

### 3.4 Detailed Class-by-Class Sentiment Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.7556 | 0.7093 | **0.7318** | 3,117 |
| `friendly` | 0.7823 | 0.7774 | **0.7798** | 2,228 |
| `neutral` | 0.9202 | 0.9325 | **0.9263** | 15,354 |
| **Macro Average** | **0.8194** | **0.8064** | **0.8126** | **20,699** |
| **Weighted Average** | **0.8806** | **0.8822** | **0.8813** | **20,699** |
| **Accuracy** | — | — | **88.22%** | 20,699 |

### 3.5 Confidence Thresholding & OOV Analysis (EN)

| Confidence Threshold | Coverage (%) | Intent Accuracy |
| :---: | :---: | :---: |
| $\ge 0.0$ | 100.0% | 93.05% |
| $\ge 0.5$ | 99.3% | 93.42% |
| $\ge 0.7$ | 95.0% | 95.20% |
| $\ge 0.9$ | 87.9% | 97.05% |

- **Validation OOV Rate (`<unk>`):** 12.4% (2,572 lines)
- **Performance with `<unk>`:** Intent Macro-F1: `0.7914` | Sentiment Macro-F1: `0.7625`
- **Performance without `<unk>`:** Intent Macro-F1: `0.8601` | Sentiment Macro-F1: `0.8208`

---

## 4. Cross-Lingual Comparison Summary (Russian vs English)

| Metric | Russian (`ru`) | English (`en`) | Delta (EN vs RU) |
| :--- | :---: | :---: | :---: |
| **Vocabulary Size** | 22,481 | 10,329 | -12,152 |
| **Intent Macro-F1** | 0.8467 | 0.8521 | +0.0054 |
| **Intent Accuracy** | 93.03% | 93.05% | +0.02% |
| **Sentiment Macro-F1** | 0.7898 | 0.8126 | +0.0228 |
| **Sentiment Accuracy** | 87.49% | 88.22% | +0.73% |
| **Validation OOV Rate** | 33.5% | 12.4% | -21.1% |

---

## 5. Maintained Artifacts

- `code/model-versions/v2/nir_model_ru.pt`: Russian PyTorch model weights
- `code/model-versions/v2/nir_meta_ru.pkl`: Russian vocab & label mappings
- `code/model-versions/v2/nir_model_en.pt`: English PyTorch model weights
- `code/model-versions/v2/nir_meta_en.pkl`: English vocab & label mappings
- `code/versions/results_v2.json`: Unified machine-readable JSON metrics
- `code/versions/nir-classification-v2.md`: Unified documentation report
