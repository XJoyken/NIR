# NIR Dialogue Classification — Unified Model Report (v5)

**Date:** October 2026  
**Target Tasks:** Multi-Head Dialogue Classification: `Intent` (8 classes) & `Sentiment` (3 classes)  
**Supported Languages:** Russian (`ru`) and English (`en`)  
**Dataset Reference:** `gold-ds-v5.csv` (84,514 total rows)  
**Base Architecture:** Compact Pretrained Transformers (`cointegrated/rubert-tiny2` for RU, `sentence-transformers/all-MiniLM-L6-v2` for EN) + Multi-Head MLP Classifiers  
**Execution Hardware:** NVIDIA GeForce RTX 3080 via `cuda`  

---

## 1. Overview & Dataset Volume

- **Total Filtered Dataset Rows:** `84,514`
- **Russian Split:** Train `67,611` | Val `16,903` | Vocab `83,828` unique tokens
- **English Split:** Train `67,611` | Val `16,903` | Vocab `30,522` unique tokens
- **Shared Classification Heads:**
  - **Intent (8 classes):** `farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`
  - **Sentiment (3 classes):** `aggressive`, `friendly`, `neutral`

---

## 2. Russian Model Performance (`ru`)

**Model Artifacts:** `model-versions/v5/nir_model_ru.pt` & `nir_meta_ru.pkl`  
**Backbone:** cointegrated/rubert-tiny2  
**Best Epoch:** 6 (Training time: 81.6s, CPU Latency: 2.44 ms/phrase)  

### 2.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8229 | 90.33% | 0.8169 | 88.43% |
| **Transformer (`cointegrated/rubert-tiny2`)** (Best Ep 6) | **0.8922** | **93.48%** | **0.8595** | **90.21%** |

### 2.2 Architectural / Epoch Progression (RU)

| Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Epoch | Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rubert-tiny2_ep1` | TRANSFORMER_CLS | 0.8362 | 0.8146 | 1 | 14.1s |
| `rubert-tiny2_ep2` | TRANSFORMER_CLS | 0.8550 | 0.8475 | 2 | 13.5s |
| `rubert-tiny2_ep3` | TRANSFORMER_CLS | 0.8771 | 0.8541 | 3 | 13.5s |
| `rubert-tiny2_ep4` | TRANSFORMER_CLS | 0.8829 | 0.8599 | 4 | 13.5s |
| `rubert-tiny2_ep5` | TRANSFORMER_CLS | 0.8852 | 0.8524 | 5 | 13.6s |
| `rubert-tiny2_ep6` | TRANSFORMER_CLS | 0.8922 | 0.8595 | 6 | 13.5s |

### 2.3 Detailed Class-by-Class Intent Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.8197 | 0.8690 | **0.8436** | 1,015 |
| `gratitude` | 0.9470 | 0.9457 | **0.9463** | 718 |
| `greeting` | 0.8581 | 0.8638 | **0.8610** | 448 |
| `lore` | 0.8745 | 0.9488 | **0.9101** | 1,094 |
| `other` | 0.9691 | 0.9490 | **0.9589** | 11,600 |
| `quest` | 0.8836 | 0.8716 | **0.8776** | 880 |
| `threat` | 0.8272 | 0.9054 | **0.8645** | 645 |
| `trade` | 0.8460 | 0.9066 | **0.8752** | 503 |
| **Macro Average** | **0.8782** | **0.9075** | **0.8922** | **16,903** |
| **Weighted Average** | **0.9366** | **0.9348** | **0.9354** | **16,903** |
| **Accuracy** | — | — | **93.48%** | 16,903 |

### 2.4 Detailed Class-by-Class Sentiment Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.7964 | 0.8387 | **0.8170** | 2,845 |
| `friendly` | 0.8165 | 0.8345 | **0.8254** | 2,042 |
| `neutral` | 0.9440 | 0.9286 | **0.9362** | 12,016 |
| **Macro Average** | **0.8523** | **0.8672** | **0.8595** | **16,903** |
| **Weighted Average** | **0.9037** | **0.9021** | **0.9028** | **16,903** |
| **Accuracy** | — | — | **90.21%** | 16,903 |

### 2.5 Confidence Thresholding & OOV Analysis (RU)

| Confidence Threshold | Coverage (%) | Intent Accuracy |
| :---: | :---: | :---: |

- **Validation OOV Rate (`<unk>`):** 0.0% (0 lines)
- **Performance with `<unk>`:** Intent Macro-F1: `0.0000` | Sentiment Macro-F1: `0.0000`
- **Performance without `<unk>`:** Intent Macro-F1: `0.0000` | Sentiment Macro-F1: `0.0000`

---

## 3. English Model Performance (`en`)

**Model Artifacts:** `model-versions/v5/nir_model_en.pt` & `nir_meta_en.pkl`  
**Backbone:** sentence-transformers/all-MiniLM-L6-v2  
**Best Epoch:** 6 (Training time: 106.5s, CPU Latency: 6.18 ms/phrase)  

### 3.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8278 | 90.46% | 0.8297 | 89.29% |
| **Transformer (`sentence-transformers/all-MiniLM-L6-v2`)** (Best Ep 6) | **0.9399** | **96.44%** | **0.9065** | **93.51%** |

### 3.2 Architectural / Epoch Progression (EN)

| Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Epoch | Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `all-MiniLM-L6-v2_ep1` | TRANSFORMER_MEAN | 0.9067 | 0.8799 | 1 | 18.0s |
| `all-MiniLM-L6-v2_ep2` | TRANSFORMER_MEAN | 0.9100 | 0.8899 | 2 | 17.6s |
| `all-MiniLM-L6-v2_ep3` | TRANSFORMER_MEAN | 0.9300 | 0.8998 | 3 | 17.8s |
| `all-MiniLM-L6-v2_ep4` | TRANSFORMER_MEAN | 0.9362 | 0.9012 | 4 | 17.7s |
| `all-MiniLM-L6-v2_ep5` | TRANSFORMER_MEAN | 0.9394 | 0.9034 | 5 | 17.7s |
| `all-MiniLM-L6-v2_ep6` | TRANSFORMER_MEAN | 0.9399 | 0.9065 | 6 | 17.7s |

### 3.3 Detailed Class-by-Class Intent Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.9031 | 0.9182 | **0.9106** | 1,015 |
| `gratitude` | 0.9434 | 0.9749 | **0.9589** | 718 |
| `greeting` | 0.9127 | 0.9330 | **0.9227** | 448 |
| `lore` | 0.9384 | 0.9744 | **0.9561** | 1,094 |
| `other` | 0.9839 | 0.9722 | **0.9780** | 11,600 |
| `quest` | 0.9184 | 0.9341 | **0.9262** | 880 |
| `threat` | 0.9201 | 0.9457 | **0.9327** | 645 |
| `trade` | 0.9241 | 0.9443 | **0.9341** | 503 |
| **Macro Average** | **0.9305** | **0.9496** | **0.9399** | **16,903** |
| **Weighted Average** | **0.9648** | **0.9644** | **0.9645** | **16,903** |
| **Accuracy** | — | — | **96.44%** | 16,903 |

### 3.4 Detailed Class-by-Class Sentiment Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.8642 | 0.9170 | **0.8898** | 2,845 |
| `friendly` | 0.8520 | 0.8937 | **0.8724** | 2,042 |
| `neutral` | 0.9685 | 0.9464 | **0.9573** | 12,016 |
| **Macro Average** | **0.8949** | **0.9191** | **0.9065** | **16,903** |
| **Weighted Average** | **0.9369** | **0.9351** | **0.9357** | **16,903** |
| **Accuracy** | — | — | **93.51%** | 16,903 |

### 3.5 Confidence Thresholding & OOV Analysis (EN)

| Confidence Threshold | Coverage (%) | Intent Accuracy |
| :---: | :---: | :---: |

- **Validation OOV Rate (`<unk>`):** 0.0% (0 lines)
- **Performance with `<unk>`:** Intent Macro-F1: `0.0000` | Sentiment Macro-F1: `0.0000`
- **Performance without `<unk>`:** Intent Macro-F1: `0.0000` | Sentiment Macro-F1: `0.0000`

---

## 4. Cross-Lingual Comparison Summary (Russian vs English)

| Metric | Russian (`ru`) | English (`en`) | Delta (EN vs RU) |
| :--- | :---: | :---: | :---: |
| **Vocabulary Size** | 83,828 | 30,522 | -53,306 |
| **Intent Macro-F1** | 0.8922 | 0.9399 | +0.0478 |
| **Intent Accuracy** | 93.48% | 96.44% | +2.96% |
| **Sentiment Macro-F1** | 0.8595 | 0.9065 | +0.0470 |
| **Sentiment Accuracy** | 90.21% | 93.51% | +3.30% |
| **Validation OOV Rate** | 0.0% | 0.0% | +0.0% |
| **CPU Latency (1 phrase)** | 2.44 ms | 6.18 ms | +3.74 ms |

---

## 5. Maintained Artifacts

- `code/model-versions/v5/nir_model_ru.pt`: Russian PyTorch model weights
- `code/model-versions/v5/nir_meta_ru.pkl`: Russian vocab & label mappings
- `code/model-versions/v5/nir_model_en.pt`: English PyTorch model weights
- `code/model-versions/v5/nir_meta_en.pkl`: English vocab & label mappings
- `code/versions/results_v5.json`: Unified machine-readable JSON metrics
- `code/versions/nir-classification-v5.md`: Unified documentation report
