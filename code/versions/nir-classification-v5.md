# NIR Dialogue Classification — Unified Model Report (v5)

**Date:** October 2026  
**Target Tasks:** Multi-Head Dialogue Classification: `Intent` (8 classes) & `Sentiment` (3 classes)  
**Supported Languages:** Russian (`ru`) and English (`en`)  
**Dataset Reference:** `gold-ds-v5.csv` (87,490 total rows)  
**Base Architecture:** Compact Pretrained Transformers (`cointegrated/rubert-tiny2` for RU, `sentence-transformers/all-MiniLM-L6-v2` for EN) + Multi-Head MLP Classifiers  
**Execution Hardware:** NVIDIA GeForce RTX 3080 via `cuda`  

---

## 1. Overview & Dataset Volume

- **Total Filtered Dataset Rows:** `87,490`
- **Russian Split:** Train `69,992` | Val `17,498` | Vocab `83,828` unique tokens
- **English Split:** Train `69,992` | Val `17,498` | Vocab `30,522` unique tokens
- **Shared Classification Heads:**
  - **Intent (8 classes):** `farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`
  - **Sentiment (3 classes):** `aggressive`, `friendly`, `neutral`

---

## 2. Russian Model Performance (`ru`)

**Model Artifacts:** `model-versions/v5/nir_model_ru.pt` & `nir_meta_ru.pkl`  
**Backbone:** cointegrated/rubert-tiny2  
**Best Epoch:** 5 (Training time: 85.7s, CPU Latency: 2.13 ms/phrase)  

### 2.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8318 | 90.57% | 0.8321 | 88.74% |
| **Transformer (`cointegrated/rubert-tiny2`)** (Best Ep 5) | **0.9002** | **93.81%** | **0.8745** | **90.92%** |

### 2.2 Architectural / Epoch Progression (RU)

| Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Epoch | Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rubert-tiny2_ep1` | TRANSFORMER_CLS | 0.8568 | 0.8427 | 1 | 14.8s |
| `rubert-tiny2_ep2` | TRANSFORMER_CLS | 0.8780 | 0.8583 | 2 | 14.4s |
| `rubert-tiny2_ep3` | TRANSFORMER_CLS | 0.8827 | 0.8696 | 3 | 14.2s |
| `rubert-tiny2_ep4` | TRANSFORMER_CLS | 0.8915 | 0.8695 | 4 | 14.1s |
| `rubert-tiny2_ep5` | TRANSFORMER_CLS | 0.9002 | 0.8745 | 5 | 14.2s |
| `rubert-tiny2_ep6` | TRANSFORMER_CLS | 0.9005 | 0.8735 | 6 | 14.0s |

### 2.3 Detailed Class-by-Class Intent Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.8307 | 0.8798 | **0.8545** | 1,015 |
| `gratitude` | 0.9313 | 0.9443 | **0.9378** | 718 |
| `greeting` | 0.8879 | 0.8559 | **0.8716** | 444 |
| `lore` | 0.8266 | 0.9640 | **0.8900** | 999 |
| `other` | 0.9695 | 0.9518 | **0.9606** | 11,834 |
| `quest` | 0.9105 | 0.8749 | **0.8923** | 895 |
| `threat` | 0.9078 | 0.9194 | **0.9136** | 1,092 |
| `trade` | 0.8668 | 0.8962 | **0.8813** | 501 |
| **Macro Average** | **0.8914** | **0.9108** | **0.9002** | **17,498** |
| **Weighted Average** | **0.9399** | **0.9381** | **0.9385** | **17,498** |
| **Accuracy** | — | — | **93.81%** | 17,498 |

### 2.4 Detailed Class-by-Class Sentiment Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.8672 | 0.8478 | **0.8573** | 3,488 |
| `friendly` | 0.8042 | 0.8511 | **0.8270** | 2,089 |
| `neutral` | 0.9408 | 0.9373 | **0.9391** | 11,921 |
| **Macro Average** | **0.8707** | **0.8787** | **0.8745** | **17,498** |
| **Weighted Average** | **0.9098** | **0.9092** | **0.9094** | **17,498** |
| **Accuracy** | — | — | **90.92%** | 17,498 |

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
**Best Epoch:** 6 (Training time: 109.2s, CPU Latency: 5.92 ms/phrase)  

### 3.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8343 | 90.73% | 0.8461 | 89.67% |
| **Transformer (`sentence-transformers/all-MiniLM-L6-v2`)** (Best Ep 6) | **0.9380** | **96.22%** | **0.9133** | **93.74%** |

### 3.2 Architectural / Epoch Progression (EN)

| Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Epoch | Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `all-MiniLM-L6-v2_ep1` | TRANSFORMER_MEAN | 0.8910 | 0.8584 | 1 | 18.6s |
| `all-MiniLM-L6-v2_ep2` | TRANSFORMER_MEAN | 0.9264 | 0.9053 | 2 | 18.2s |
| `all-MiniLM-L6-v2_ep3` | TRANSFORMER_MEAN | 0.9319 | 0.9065 | 3 | 18.0s |
| `all-MiniLM-L6-v2_ep4` | TRANSFORMER_MEAN | 0.9350 | 0.9128 | 4 | 18.0s |
| `all-MiniLM-L6-v2_ep5` | TRANSFORMER_MEAN | 0.9324 | 0.9071 | 5 | 18.1s |
| `all-MiniLM-L6-v2_ep6` | TRANSFORMER_MEAN | 0.9380 | 0.9133 | 6 | 18.2s |

### 3.3 Detailed Class-by-Class Intent Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.8660 | 0.9360 | **0.8996** | 1,015 |
| `gratitude` | 0.9333 | 0.9749 | **0.9537** | 718 |
| `greeting` | 0.8957 | 0.9279 | **0.9115** | 444 |
| `lore` | 0.9269 | 0.9650 | **0.9456** | 999 |
| `other` | 0.9854 | 0.9668 | **0.9760** | 11,834 |
| `quest` | 0.9246 | 0.9318 | **0.9282** | 895 |
| `threat` | 0.9540 | 0.9689 | **0.9614** | 1,092 |
| `trade` | 0.9036 | 0.9541 | **0.9282** | 501 |
| **Macro Average** | **0.9237** | **0.9532** | **0.9380** | **17,498** |
| **Weighted Average** | **0.9633** | **0.9622** | **0.9625** | **17,498** |
| **Accuracy** | — | — | **96.22%** | 17,498 |

### 3.4 Detailed Class-by-Class Sentiment Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.8961 | 0.9269 | **0.9112** | 3,488 |
| `friendly` | 0.8465 | 0.8976 | **0.8713** | 2,089 |
| `neutral` | 0.9675 | 0.9475 | **0.9574** | 11,921 |
| **Macro Average** | **0.9033** | **0.9240** | **0.9133** | **17,498** |
| **Weighted Average** | **0.9388** | **0.9374** | **0.9379** | **17,498** |
| **Accuracy** | — | — | **93.74%** | 17,498 |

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
| **Intent Macro-F1** | 0.9002 | 0.9380 | +0.0378 |
| **Intent Accuracy** | 93.81% | 96.22% | +2.42% |
| **Sentiment Macro-F1** | 0.8745 | 0.9133 | +0.0388 |
| **Sentiment Accuracy** | 90.92% | 93.74% | +2.82% |
| **Validation OOV Rate** | 0.0% | 0.0% | +0.0% |
| **CPU Latency (1 phrase)** | 2.13 ms | 5.92 ms | +3.79 ms |

---

## 5. Maintained Artifacts

- `code/model-versions/v5/nir_model_ru.pt`: Russian PyTorch model weights
- `code/model-versions/v5/nir_meta_ru.pkl`: Russian vocab & label mappings
- `code/model-versions/v5/nir_model_en.pt`: English PyTorch model weights
- `code/model-versions/v5/nir_meta_en.pkl`: English vocab & label mappings
- `code/versions/results_v5.json`: Unified machine-readable JSON metrics
- `code/versions/nir-classification-v5.md`: Unified documentation report
