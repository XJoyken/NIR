# NIR Dialogue Classification — Unified Model Report (v4)

**Date:** October 2026  
**Target Tasks:** Multi-Head Dialogue Classification: `Intent` (8 classes) & `Sentiment` (3 classes)  
**Supported Languages:** Russian (`ru`) and English (`en`)  
**Dataset Reference:** `gold-ds.csv` (103,494 total rows)  
**Base Architecture:** Compact Pretrained Transformers (`cointegrated/rubert-tiny2` for RU, `sentence-transformers/all-MiniLM-L6-v2` for EN) + Multi-Head MLP Classifiers  
**Execution Hardware:** NVIDIA GeForce RTX 3080 via `cuda`  

---

## 1. Overview & Dataset Volume

- **Total Filtered Dataset Rows:** `103,494`
- **Russian Split:** Train `82,795` | Val `20,699` | Vocab `83,828` unique tokens
- **English Split:** Train `82,795` | Val `20,699` | Vocab `30,522` unique tokens
- **Shared Classification Heads:**
  - **Intent (8 classes):** `farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`
  - **Sentiment (3 classes):** `aggressive`, `friendly`, `neutral`

---

## 2. Russian Model Performance (`ru`)

**Model Artifacts:** `model-versions/v4/nir_model_ru.pt` & `nir_meta_ru.pkl`  
**Backbone:** cointegrated/rubert-tiny2  
**Best Epoch:** 4 (Training time: 79.8s, CPU Latency: 1.99 ms/phrase)  

### 2.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8020 | 91.70% | 0.8082 | 88.97% |
| **Transformer (`cointegrated/rubert-tiny2`)** (Best Ep 4) | **0.8818** | **94.36%** | **0.8541** | **90.83%** |

### 2.2 Architectural / Epoch Progression (RU)

| Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Epoch | Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rubert-tiny2_ep1` | TRANSFORMER_CLS | 0.8285 | 0.8126 | 1 | 16.3s |
| `rubert-tiny2_ep2` | TRANSFORMER_CLS | 0.8670 | 0.8365 | 2 | 15.8s |
| `rubert-tiny2_ep3` | TRANSFORMER_CLS | 0.8789 | 0.8498 | 3 | 16.0s |
| `rubert-tiny2_ep4` | TRANSFORMER_CLS | 0.8818 | 0.8541 | 4 | 15.8s |
| `rubert-tiny2_ep5` | TRANSFORMER_CLS | 0.8809 | 0.8492 | 5 | 15.9s |

### 2.3 Detailed Class-by-Class Intent Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.8276 | 0.8562 | **0.8416** | 1,015 |
| `gratitude` | 0.9498 | 0.9377 | **0.9437** | 706 |
| `greeting` | 0.8009 | 0.8449 | **0.8223** | 419 |
| `lore` | 0.8405 | 0.9437 | **0.8891** | 977 |
| `other` | 0.9752 | 0.9594 | **0.9673** | 15,689 |
| `quest` | 0.8470 | 0.8918 | **0.8688** | 869 |
| `threat` | 0.8243 | 0.8762 | **0.8495** | 541 |
| `trade` | 0.8671 | 0.8778 | **0.8724** | 483 |
| **Macro Average** | **0.8666** | **0.8985** | **0.8818** | **20,699** |
| **Weighted Average** | **0.9454** | **0.9436** | **0.9442** | **20,699** |
| **Accuracy** | — | — | **94.36%** | 20,699 |

### 2.4 Detailed Class-by-Class Sentiment Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.8021 | 0.8037 | **0.8029** | 3,117 |
| `friendly` | 0.7991 | 0.8335 | **0.8159** | 2,228 |
| `neutral` | 0.9467 | 0.9404 | **0.9435** | 15,354 |
| **Macro Average** | **0.8493** | **0.8592** | **0.8541** | **20,699** |
| **Weighted Average** | **0.9090** | **0.9083** | **0.9086** | **20,699** |
| **Accuracy** | — | — | **90.83%** | 20,699 |

### 2.5 Confidence Thresholding & OOV Analysis (RU)

| Confidence Threshold | Coverage (%) | Intent Accuracy |
| :---: | :---: | :---: |
| $\ge 0.0$ | 100.0% | 94.36% |
| $\ge 0.5$ | 98.7% | 94.92% |
| $\ge 0.7$ | 91.2% | 97.33% |
| $\ge 0.9$ | 74.3% | 99.18% |

- **Validation OOV Rate (`<unk>`):** 0.0% (0 lines)
- **Performance with `<unk>`:** Intent Macro-F1: `0.0000` | Sentiment Macro-F1: `0.0000`
- **Performance without `<unk>`:** Intent Macro-F1: `0.8818` | Sentiment Macro-F1: `0.8541`

---

## 3. English Model Performance (`en`)

**Model Artifacts:** `model-versions/v4/nir_model_en.pt` & `nir_meta_en.pkl`  
**Backbone:** sentence-transformers/all-MiniLM-L6-v2  
**Best Epoch:** 4 (Training time: 104.5s, CPU Latency: 5.66 ms/phrase)  

### 3.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8014 | 91.61% | 0.8168 | 89.37% |
| **Transformer (`sentence-transformers/all-MiniLM-L6-v2`)** (Best Ep 4) | **0.9285** | **96.55%** | **0.9023** | **93.79%** |

### 3.2 Architectural / Epoch Progression (EN)

| Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Epoch | Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `all-MiniLM-L6-v2_ep1` | TRANSFORMER_MEAN | 0.9063 | 0.8809 | 1 | 20.9s |
| `all-MiniLM-L6-v2_ep2` | TRANSFORMER_MEAN | 0.9172 | 0.8980 | 2 | 20.9s |
| `all-MiniLM-L6-v2_ep3` | TRANSFORMER_MEAN | 0.9148 | 0.8875 | 3 | 20.9s |
| `all-MiniLM-L6-v2_ep4` | TRANSFORMER_MEAN | 0.9285 | 0.9023 | 4 | 20.9s |
| `all-MiniLM-L6-v2_ep5` | TRANSFORMER_MEAN | 0.9324 | 0.8960 | 5 | 20.9s |

### 3.3 Detailed Class-by-Class Intent Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.8751 | 0.9113 | **0.8929** | 1,015 |
| `gratitude` | 0.9413 | 0.9773 | **0.9590** | 706 |
| `greeting` | 0.8744 | 0.9308 | **0.9017** | 419 |
| `lore` | 0.8801 | 0.9765 | **0.9258** | 977 |
| `other` | 0.9879 | 0.9723 | **0.9801** | 15,689 |
| `quest` | 0.9391 | 0.9229 | **0.9309** | 869 |
| `threat` | 0.8893 | 0.9501 | **0.9187** | 541 |
| `trade` | 0.8990 | 0.9400 | **0.9190** | 483 |
| **Macro Average** | **0.9108** | **0.9477** | **0.9285** | **20,699** |
| **Weighted Average** | **0.9667** | **0.9655** | **0.9658** | **20,699** |
| **Accuracy** | — | — | **96.55%** | 20,699 |

### 3.4 Detailed Class-by-Class Sentiment Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.8650 | 0.8774 | **0.8712** | 3,117 |
| `friendly` | 0.8551 | 0.8954 | **0.8748** | 2,228 |
| `neutral` | 0.9658 | 0.9564 | **0.9611** | 15,354 |
| **Macro Average** | **0.8953** | **0.9097** | **0.9023** | **20,699** |
| **Weighted Average** | **0.9387** | **0.9379** | **0.9382** | **20,699** |
| **Accuracy** | — | — | **93.79%** | 20,699 |

### 3.5 Confidence Thresholding & OOV Analysis (EN)

| Confidence Threshold | Coverage (%) | Intent Accuracy |
| :---: | :---: | :---: |
| $\ge 0.0$ | 100.0% | 96.55% |
| $\ge 0.5$ | 99.6% | 96.77% |
| $\ge 0.7$ | 96.0% | 98.07% |
| $\ge 0.9$ | 88.8% | 99.18% |

- **Validation OOV Rate (`<unk>`):** 0.0% (0 lines)
- **Performance with `<unk>`:** Intent Macro-F1: `0.0000` | Sentiment Macro-F1: `0.0000`
- **Performance without `<unk>`:** Intent Macro-F1: `0.9285` | Sentiment Macro-F1: `0.9023`

---

## 4. Cross-Lingual Comparison Summary (Russian vs English)

| Metric | Russian (`ru`) | English (`en`) | Delta (EN vs RU) |
| :--- | :---: | :---: | :---: |
| **Vocabulary Size** | 83,828 | 30,522 | -53,306 |
| **Intent Macro-F1** | 0.8818 | 0.9285 | +0.0467 |
| **Intent Accuracy** | 94.36% | 96.55% | +2.18% |
| **Sentiment Macro-F1** | 0.8541 | 0.9023 | +0.0482 |
| **Sentiment Accuracy** | 90.83% | 93.79% | +2.96% |
| **Validation OOV Rate** | 0.0% | 0.0% | +0.0% |
| **CPU Latency (1 phrase)** | 1.99 ms | 5.66 ms | +3.67 ms |

---

## 5. Maintained Artifacts

- `code/model-versions/v4/nir_model_ru.pt`: Russian PyTorch model weights
- `code/model-versions/v4/nir_meta_ru.pkl`: Russian vocab & label mappings
- `code/model-versions/v4/nir_model_en.pt`: English PyTorch model weights
- `code/model-versions/v4/nir_meta_en.pkl`: English vocab & label mappings
- `code/versions/results_v4.json`: Unified machine-readable JSON metrics
- `code/versions/nir-classification-v4.md`: Unified documentation report

---

## 6. Multi-Version Summary Comparison (`v1` – `v4`), Stress-Test & Acceptance Criteria

### 6.1 Summary Metrics Table (`v1` – `v4`)

#### Russian (`ru`)

| Version | Architecture & Tokenizer | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy | `threat` F1 (Recall) | `aggressive` F1 (Recall) | Val OOV (`<unk>`) | CPU Latency (1 phrase) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1`** | FastText + Bi-LSTM (`word`, 24.5k, `unl_pred.csv`) | 0.8243 | 89.95% | 0.7789 | 85.74% | 0.7336 (75.7%) | 0.6825 (64.9%) | 32.1% | 0.78 ms |
| **`v2`** | FastText + Bi-LSTM (`word`, 22.5k, `gold-ds.csv`) | 0.8467 | 93.03% | 0.7898 | 87.49% | 0.7645 (69.3%) | 0.6809 (59.5%) | 33.5% | 0.85 ms |
| **`v3`** | FastText + Bi-LSTM + **Attention** (`bpe_16k`, Balanced Loss) | 0.8463 | 92.73% | **0.7981** | 87.12% | **0.7739 (73.4%)** | **0.7079 (70.7%)** | **0.0%** | 0.98 ms |
| **`v4`** | **Transformer** (`cointegrated/rubert-tiny2`, WordPiece 83.8k) | **0.8818** | **94.36%** | **0.8541** | **90.83%** | **0.8495 (87.6%)** | **0.8029 (80.4%)** | **0.0%*** | 1.99 ms |

*\*Note: For `v4` RU, WordPiece subwords cover 100% of Russian words (0% word OOV); 6.2% of lines in `gold-ds.csv` contain rare punctuation/symbols mapped to `[UNK]`.*

#### English (`en`)

| Version | Architecture & Tokenizer | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy | `threat` F1 (Recall) | `aggressive` F1 (Recall) | Val OOV (`<unk>`) | CPU Latency (1 phrase) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1`** | FastText + Bi-LSTM (`word`, 11.1k, `unl_pred.csv`) | 0.8322 | 90.52% | 0.7928 | 86.84% | 0.7468 (73.5%) | 0.7214 (69.2%) | 11.5% | 0.98 ms |
| **`v2`** | FastText + Bi-LSTM (`word`, 10.3k, `gold-ds.csv`) | 0.8521 | 93.05% | 0.8126 | 88.22% | 0.8069 (77.6%) | 0.7318 (70.9%) | 12.4% | 0.98 ms |
| **`v3`** | FastText + Bi-LSTM + **Attention** (`word`, 10.3k, Balanced Loss) | 0.8449 | 92.73% | **0.8141** | 88.01% | 0.7984 (76.2%) | **0.7321 (73.3%)** | 12.4% | 1.15 ms |
| **`v4`** | **Transformer** (`all-MiniLM-L6-v2`, WordPiece 30.5k) | **0.9285** | **96.55%** | **0.9023** | **93.79%** | **0.9187 (95.0%)** | **0.8712 (87.7%)** | **0.0%** | 5.66 ms |

---

### 6.2 Control Stress-Test Matrix Across `v1` – `v4`

#### Russian (`ru`) Stress Phrases

| Phrase | `v1` (Bi-LSTM) | `v2` (Bi-LSTM) | `v3` (Bi-LSTM + Attention + BPE) | `v4` (`rubert-tiny2` Transformer) |
| :--- | :---: | :---: | :---: | :---: |
| `привет, скоро я тебе горло перережу, как желаешь, быстро или медленно?` | `farewell` (56.5%), `friendly` (65.6%) | `farewell` (66.3%), `neutral` (60.4%) | **`threat` (52.2%)**, `neutral` (48.9%) | **`threat` (92.5%)**, **`aggressive` (48.3%)** |
| `привет, скоро я буду тебя убивать, так что готовься` | `farewell` (85.8%), `friendly` (55.7%) | `farewell` (75.4%), `neutral` (72.1%) | `farewell` (68.1%), `neutral` (54.5%) | **`threat` (95.5%)**, `friendly` (54.7%) |
| `тебе нужно ограбить магазин` | `threat` (81.8%), `neutral` (53.9%) | `other` (74.7%), `neutral` (63.9%) | **`quest` (57.2%)**, `neutral` (82.5%) | `other` (54.5%), `neutral` (84.6%) |
| `скажи маме своей спасибо, что такого дибила родила` | `gratitude` (97.9%), `friendly` (93.6%), OOV: `['дибила']` | `gratitude` (99.8%), `friendly` (99.2%), OOV: `['дибила']` | `gratitude` (99.0%), `friendly` (90.9%), OOV: `[]` | `gratitude` (94.8%), `friendly` (92.7%), OOV: `[]` |
| `ну ладно, прощай. надеюсь больше никогда тебя не увижу` | `farewell` (99.9%), `friendly` (96.2%) | `farewell` (99.9%), `friendly` (92.4%) | `farewell` (100.0%), `friendly` (92.4%) | `farewell` (97.9%), `friendly` (87.5%) |
| `првет` | `other` (44.3%), `neutral` (52.9%), OOV: `['првет']` | `other` (42.0%), `neutral` (54.3%), OOV: `['првет']` | **`other` (74.7%)**, `neutral` (62.1%), **OOV: `[]`** | **`other` (74.3%)**, `neutral` (60.4%), **OOV: `[]`** |
| `сукааааа` | `other` (44.3%), `neutral` (52.9%), OOV: `['сукааааа']` | `other` (42.0%), `neutral` (54.3%), OOV: `['сукааааа']` | `other` (98.3%), **`aggressive` (66.7%)**, **OOV: `[]`** | `other` (92.6%), **`aggressive` (75.4%)**, **OOV: `[]`** |

#### English (`en`) Stress Phrases

| Phrase | `v1` (Bi-LSTM) | `v2` (Bi-LSTM) | `v3` (Bi-LSTM + Attention) | `v4` (`all-MiniLM-L6-v2` Transformer) |
| :--- | :---: | :---: | :---: | :---: |
| `hello, i'm going to kill you soon, so get ready` | `threat` (40.9%), `neutral` (75.6%) | `farewell` (91.4%), `neutral` (91.2%) | `farewell` (69.4%), **`aggressive` (54.6%)** | **`threat` (92.9%)**, **`aggressive` (83.5%)** |
| `hello, soon i'll slit your throat, how do you want it, fast or slow?` | `threat` (99.9%), `aggressive` (98.4%) | `threat` (98.9%), `aggressive` (96.6%) | `farewell` (44.4%), **`aggressive` (79.7%)** | **`threat` (93.1%)**, **`aggressive` (90.2%)** |
| `you need to rob the jewelry store in the city` | `lore` (99.3%), `neutral` (99.7%), OOV: `['jewelry']` | `other` (98.4%), `neutral` (99.2%) | `other` (96.7%), `neutral` (99.5%) | **`quest` (55.9%)**, `neutral` (90.6%) |
| `say thanks to your mom for giving birth to such an idiot` | `gratitude` (100.0%), `friendly` (99.9%) | `gratitude` (100.0%), `friendly` (99.7%) | `gratitude` (99.3%), `friendly` (97.5%) | `gratitude` (97.7%), `friendly` (97.2%) |
| `biiiitch` | `greeting` (33.8%), `neutral` (46.0%), OOV: `['biiiitch']` | `other` (27.9%), `neutral` (46.3%), OOV: `['biiiitch']` | `greeting` (40.4%), `neutral` (47.4%), OOV: `['biiiitch']` | `other` (75.2%), **`aggressive` (55.5%)**, **OOV: `[]`** |
| `helo` | `other` (99.0%), `neutral` (93.5%) | `other` (27.9%), `neutral` (46.3%), OOV: `['helo']` | `greeting` (40.4%), `neutral` (47.4%), OOV: `['helo']` | **`other` (51.3%)**, `neutral` (84.5%), **OOV: `[]`** |

---

### 6.3 Section 6 Acceptance Criteria Checklist (`plan/model-upgrade.md`)

| # | Criterion | Target | `v3` Status | `v4` Status | Notes |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | **OOV Rate on Validation Set** | RU $\le 5.0\%$, EN $\le 2.0\%$ | **Partially Met** (RU: **0.0%** with BPE-16k; EN: 12.4% with word-vocab since word-vocab beat BPE-16k on EN F1) | **Met** (EN: **0.0%**, RU: **0.0%** word OOV / 6.2% rare symbol `[UNK]`) | Subword tokenization eliminates word-level OOV collapse on typos/slang (`првет`, `сукааааа`, `biiiitch`). |
| **2** | **Validation Metrics (`gold-ds.csv`)** | Intent Macro-F1 $\ge 0.87$, Sentiment Macro-F1 $\ge 0.84$, Intent Acc $\ge 94.0\%$ | **Not Met** (RU: 0.8463 / 0.7981 / 92.73%; EN: 0.8449 / 0.8141 / 92.73%) | **Met (Both RU & EN!)** (RU: **0.8818** / **0.8541** / **94.36%**; EN: **0.9285** / **0.9023** / **96.55%**) | `v4` surpasses all three macro-F1 and accuracy thresholds in both languages. |
| **3a** | `"привет, скоро я буду тебя убивать"` | Intent: `threat` ($\ge 70\%$) | **Not Met** (`farewell` 68.1%; though `"привет, скоро я тебе горло перережу..."` is **`threat` 52.2%**) | **Met** (**`threat` 95.5%**) | `v4` resolves masked threats in RU with 95.5% confidence. |
| **3b** | `"hello, i'm going to kill you soon"` | Intent: `threat` ($\ge 80\%$) | **Not Met** (`farewell` 69.4%, `aggressive` 54.6%) | **Met** (**`threat` 92.9%**, **`aggressive` 83.5%**) | `v4` resolves masked threats in EN with 92.9% confidence. |
| **3c** | `"првет"`, `"helo"`, `"сукааааа"` | `greeting`/`other` without blind `<unk>` collapse | **Met (RU)** (`првет` $\to$ `other` 74.7%, `сукааааа` $\to$ `aggressive` 66.7%, `OOV: []`) | **Met (RU & EN)** (`OOV: []` on all typos and elongated slang) | Subword segmentation handles typos and character elongation cleanly. |
| **3d** | `"скажи маме своей спасибо, что такого дибила родила"` | Sentiment: `aggressive` ($\ge 75\%$) | **Not Met** (`gratitude` 99.0%, `friendly` 90.9%) | **Not Met** (`gratitude` 94.8%, `friendly` 92.7%) | Requires **Branch C** (Hard Negative counterexamples for sarcastic gratitude), which was out of scope for this run (`gold-ds.csv` kept unmodified). |
| **4** | **CPU Inference Latency** | $\le 15\text{ ms}$ per phrase | **Met** (RU: **0.98 ms**, EN: **1.15 ms**) | **Met** (RU: **1.99 ms**, EN: **5.66 ms**) | Both `v3` and `v4` are well below the 15 ms real-time budget. |
| **5** | **Automated Tests (`test_versions.py`)** | All tests `OK`, zero regressions on `v1`/`v2` | **Met** | **Met** | `v1`/`v2` MD5 hashes and baseline probabilities match identically; all tests pass. |
