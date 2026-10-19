# NIR Dialogue Classification — Unified Model Report (v1)

**Date:** October 2026  
**Target Tasks:** Multi-Head Dialogue Classification: `Intent` (8 classes) & `Sentiment` (3 classes)  
**Supported Languages:** Russian (`ru`) and English (`en`)  
**Dataset Reference:** `unl_pred.csv` (118,463 total rows)  
**Base Architecture:** FastText Pretrained Embeddings (`geowac_small.bin` for RU, `english_ft.bin` for EN, 300d) + Bi-LSTM Encoder (`hidden=128`, bidirectional, 256 feat dim)  
**Execution Hardware:** NVIDIA GeForce RTX 3080 via `cuda`  

---

## 1. Overview & Dataset Volume

- **Total Filtered Dataset Rows:** `118,463`
- **Russian Split:** Train `94,770` | Val `23,693` | Vocab `24,556` unique tokens
- **English Split:** Train `94,770` | Val `23,693` | Vocab `11,137` unique tokens
- **Shared Classification Heads:**
  - **Intent (8 classes):** `farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`
  - **Sentiment (3 classes):** `aggressive`, `friendly`, `neutral`

---

## 2. Russian Model Performance (`ru`)

**Model Artifacts:** `model-versions/v1/nir_model_ru.pt` & `nir_meta_ru.pkl`  
**Embedding Backbone:** FastText `geowac_small.bin` (300d)  
**Best Epoch:** 4 (Training time: 46.4s)  

### 2.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.7979 | 89.34% | 0.7827 | 86.87% |
| **FastText (`ready_ft`) + Bi-LSTM** (Best Ep 4) | **0.8243** | **89.95%** | **0.7789** | **85.74%** |

### 2.2 Architectural Grid Search (RU)

| Embedding Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Best Epoch | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `random` | LSTM | 0.7646 | 0.7378 | 8 | 22.3s |
| `random` | CNN | 0.7282 | 0.7043 | 7 | 11.1s |
| `ready_frozen` | LSTM | 0.7771 | 0.7327 | 8 | 18.6s |
| `ready_frozen` | CNN | 0.7666 | 0.7264 | 7 | 8.8s |
| `ready_ft` | LSTM | 0.8051 | 0.7598 | 4 | 20.8s |
| `ready_ft` | CNN | 0.7988 | 0.7546 | 5 | 10.7s |
| `own_frozen` | LSTM | 0.7434 | 0.6942 | 8 | 18.5s |
| `own_frozen` | CNN | 0.6386 | 0.6217 | 7 | 8.9s |
| `own_ft` | LSTM | 0.7976 | 0.7549 | 8 | 20.9s |
| `own_ft` | CNN | 0.7574 | 0.7379 | 8 | 10.6s |

### 2.3 Detailed Class-by-Class Intent Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.8659 | 0.8093 | **0.8366** | 1,620 |
| `gratitude` | 0.9632 | 0.9236 | **0.9430** | 851 |
| `greeting` | 0.8333 | 0.6870 | **0.7531** | 655 |
| `lore` | 0.8095 | 0.7816 | **0.7953** | 1,479 |
| `other` | 0.9327 | 0.9487 | **0.9406** | 16,189 |
| `quest` | 0.7954 | 0.7922 | **0.7938** | 1,256 |
| `threat` | 0.7121 | 0.7565 | **0.7336** | 1,043 |
| `trade` | 0.8193 | 0.7783 | **0.7983** | 600 |
| **Macro Average** | **0.8414** | **0.8096** | **0.8243** | **23,693** |
| **Weighted Average** | **0.8989** | **0.8995** | **0.8988** | **23,693** |
| **Accuracy** | — | — | **89.95%** | 23,693 |

### 2.4 Detailed Class-by-Class Sentiment Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.7202 | 0.6485 | **0.6825** | 3,787 |
| `friendly` | 0.8033 | 0.6951 | **0.7453** | 2,650 |
| `neutral` | 0.8903 | 0.9282 | **0.9089** | 17,256 |
| **Macro Average** | **0.8046** | **0.7573** | **0.7789** | **23,693** |
| **Weighted Average** | **0.8534** | **0.8574** | **0.8544** | **23,693** |
| **Accuracy** | — | — | **85.74%** | 23,693 |

### 2.5 Confidence Thresholding & OOV Analysis (RU)

| Confidence Threshold | Coverage (%) | Intent Accuracy |
| :---: | :---: | :---: |
| $\ge 0.0$ | 100.0% | 89.95% |
| $\ge 0.5$ | 98.4% | 90.63% |
| $\ge 0.7$ | 91.1% | 93.38% |
| $\ge 0.9$ | 78.0% | 96.30% |

- **Validation OOV Rate (`<unk>`):** 32.1% (7,595 lines)
- **Performance with `<unk>`:** Intent Macro-F1: `0.7577` | Sentiment Macro-F1: `0.7331`
- **Performance without `<unk>`:** Intent Macro-F1: `0.8489` | Sentiment Macro-F1: `0.7988`

---

## 3. English Model Performance (`en`)

**Model Artifacts:** `model-versions/v1/nir_model_en.pt` & `nir_meta_en.pkl`  
**Embedding Backbone:** FastText `english_ft.bin` (300d)  
**Best Epoch:** 10 (Training time: 50.1s)  

### 3.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.7938 | 89.01% | 0.7901 | 87.46% |
| **FastText (`ready_ft`) + Bi-LSTM** (Best Ep 10) | **0.8322** | **90.52%** | **0.7928** | **86.84%** |

### 3.2 Architectural Grid Search (EN)

| Embedding Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Best Epoch | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `random` | LSTM | 0.8043 | 0.7795 | 8 | 22.6s |
| `random` | CNN | 0.7946 | 0.7679 | 8 | 10.3s |
| `ready_frozen` | LSTM | 0.7576 | 0.7277 | 8 | 20.7s |
| `ready_frozen` | CNN | 0.7529 | 0.7255 | 8 | 8.9s |
| `ready_ft` | LSTM | 0.8010 | 0.7742 | 8 | 22.5s |
| `ready_ft` | CNN | 0.8028 | 0.7661 | 8 | 10.5s |
| `own_frozen` | LSTM | 0.7825 | 0.7580 | 8 | 20.5s |
| `own_frozen` | CNN | 0.7007 | 0.6978 | 7 | 8.9s |
| `own_ft` | LSTM | 0.8227 | 0.7886 | 8 | 22.5s |
| `own_ft` | CNN | 0.7934 | 0.7599 | 8 | 10.2s |

### 3.3 Detailed Class-by-Class Intent Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.8431 | 0.7698 | **0.8048** | 1,620 |
| `gratitude` | 0.9641 | 0.9154 | **0.9391** | 851 |
| `greeting` | 0.8010 | 0.7435 | **0.7712** | 655 |
| `lore` | 0.8312 | 0.8526 | **0.8418** | 1,479 |
| `other` | 0.9339 | 0.9563 | **0.9449** | 16,189 |
| `quest` | 0.8323 | 0.7707 | **0.8003** | 1,256 |
| `threat` | 0.7587 | 0.7354 | **0.7468** | 1,043 |
| `trade` | 0.8623 | 0.7617 | **0.8088** | 600 |
| **Macro Average** | **0.8533** | **0.8132** | **0.8322** | **23,693** |
| **Weighted Average** | **0.9038** | **0.9052** | **0.9041** | **23,693** |
| **Accuracy** | — | — | **90.52%** | 23,693 |

### 3.4 Detailed Class-by-Class Sentiment Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.7530 | 0.6924 | **0.7214** | 3,787 |
| `friendly` | 0.8116 | 0.6811 | **0.7407** | 2,650 |
| `neutral` | 0.8977 | 0.9357 | **0.9163** | 17,256 |
| **Macro Average** | **0.8208** | **0.7697** | **0.7928** | **23,693** |
| **Weighted Average** | **0.8649** | **0.8684** | **0.8655** | **23,693** |
| **Accuracy** | — | — | **86.84%** | 23,693 |

### 3.5 Confidence Thresholding & OOV Analysis (EN)

| Confidence Threshold | Coverage (%) | Intent Accuracy |
| :---: | :---: | :---: |
| $\ge 0.0$ | 100.0% | 90.52% |
| $\ge 0.5$ | 99.2% | 90.88% |
| $\ge 0.7$ | 93.9% | 92.99% |
| $\ge 0.9$ | 85.5% | 95.24% |

- **Validation OOV Rate (`<unk>`):** 11.5% (2,725 lines)
- **Performance with `<unk>`:** Intent Macro-F1: `0.7697` | Sentiment Macro-F1: `0.7353`
- **Performance without `<unk>`:** Intent Macro-F1: `0.8397` | Sentiment Macro-F1: `0.8009`

---

## 4. Cross-Lingual Comparison Summary (Russian vs English)

| Metric | Russian (`ru`) | English (`en`) | Delta (EN vs RU) |
| :--- | :---: | :---: | :---: |
| **Vocabulary Size** | 24,556 | 11,137 | -13,419 |
| **Intent Macro-F1** | 0.8243 | 0.8322 | +0.0079 |
| **Intent Accuracy** | 89.95% | 90.52% | +0.57% |
| **Sentiment Macro-F1** | 0.7789 | 0.7928 | +0.0139 |
| **Sentiment Accuracy** | 85.74% | 86.84% | +1.09% |
| **Validation OOV Rate** | 32.1% | 11.5% | -20.6% |

---

## 5. Maintained Artifacts

- `code/model-versions/v1/nir_model_ru.pt`: Russian PyTorch model weights
- `code/model-versions/v1/nir_meta_ru.pkl`: Russian vocab & label mappings
- `code/model-versions/v1/nir_model_en.pt`: English PyTorch model weights
- `code/model-versions/v1/nir_meta_en.pkl`: English vocab & label mappings
- `code/versions/results_v1.json`: Unified machine-readable JSON metrics
- `code/versions/nir-classification-v1.md`: Unified documentation report
