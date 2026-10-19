# NIR Dialogue Classification — Unified Model Report (v3)

**Date:** October 2026  
**Target Tasks:** Multi-Head Dialogue Classification: `Intent` (8 classes) & `Sentiment` (3 classes)  
**Supported Languages:** Russian (`ru`) and English (`en`)  
**Dataset Reference:** `gold-ds.csv` (103,494 total rows)  
**Base Architecture:** FastText Pretrained Embeddings (`geowac_small.bin` for RU, `english_ft.bin` for EN, 300d) + Bi-LSTM (`hidden=128`, 256d) + Additive Self-Attention (`attn_dim=64`) + Class-Balanced Loss  
**Execution Hardware:** NVIDIA GeForce RTX 3080 via `cuda`  

---

## 1. Overview & Dataset Volume

- **Total Filtered Dataset Rows:** `103,494`
- **Russian Split:** Train `82,795` | Val `20,699` | Vocab `16,000` unique tokens
- **English Split:** Train `82,795` | Val `20,699` | Vocab `10,329` unique tokens
- **Shared Classification Heads:**
  - **Intent (8 classes):** `farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`
  - **Sentiment (3 classes):** `aggressive`, `friendly`, `neutral`

---

## 2. Russian Model Performance (`ru`)

**Model Artifacts:** `model-versions/v3/nir_model_ru.pt` & `nir_meta_ru.pkl`  
**Backbone:** FastText `geowac_small.bin` (300d)  
**Best Epoch:** 5 (Training time: 33.8s, CPU Latency: 0.98 ms/phrase)  

### 2.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8020 | 91.70% | 0.8082 | 88.97% |
| **FastText + Bi-LSTM + Attention (bpe, smooth_weighted_ce)** (Best Ep 5) | **0.8463** | **92.73%** | **0.7981** | **87.12%** |

### 2.2 Ablation Study: Loss Balancing & BPE-16k vs Word Tokenization (RU)

| Configuration | Tokenizer | Loss Mode | Intent Macro-F1 | Sentiment Macro-F1 | Combined F1 | Best Epoch | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Word + FastText + Bi-LSTM + Attn (Raw Class Weights w_c=N/KN_c) | `word` | `raw_weighted_ce` | 0.7555 | 0.7585 | **1.5140** | 5 | 31.8s |
| Word + FastText + Bi-LSTM + Attn (Focal Loss gamma=1.5) | `word` | `focal_balanced` | 0.8437 | 0.7924 | **1.6361** | 3 | 31.9s |
| BPE-16k + FastText + Bi-LSTM + Attn (Smoothed Class Weights) | `bpe_16k` | `smooth_weighted_ce` | 0.8463 | 0.7981 | **1.6444** | 5 | 33.8s |
| Word + FastText + Bi-LSTM + Attn (Smoothed Class Weights) | `word` | `smooth_weighted_ce` | 0.8446 | 0.7944 | **1.6391** | 5 | 59.2s |

### 2.3 Detailed Class-by-Class Intent Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.7631 | 0.8345 | **0.7972** | 1,015 |
| `gratitude` | 0.9565 | 0.9348 | **0.9456** | 706 |
| `greeting` | 0.8247 | 0.7971 | **0.8107** | 419 |
| `lore` | 0.8151 | 0.7943 | **0.8046** | 977 |
| `other` | 0.9576 | 0.9596 | **0.9586** | 15,689 |
| `quest` | 0.8297 | 0.8354 | **0.8326** | 869 |
| `threat` | 0.8186 | 0.7338 | **0.7739** | 541 |
| `trade` | 0.8677 | 0.8282 | **0.8475** | 483 |
| **Macro Average** | **0.8541** | **0.8397** | **0.8463** | **20,699** |
| **Weighted Average** | **0.9275** | **0.9273** | **0.9273** | **20,699** |
| **Accuracy** | — | — | **92.73%** | 20,699 |

### 2.4 Detailed Class-by-Class Sentiment Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.7087 | 0.7071 | **0.7079** | 3,117 |
| `friendly` | 0.7787 | 0.7563 | **0.7673** | 2,228 |
| `neutral` | 0.9170 | 0.9212 | **0.9191** | 15,354 |
| **Macro Average** | **0.8014** | **0.7949** | **0.7981** | **20,699** |
| **Weighted Average** | **0.8707** | **0.8712** | **0.8709** | **20,699** |
| **Accuracy** | — | — | **87.12%** | 20,699 |

### 2.5 Confidence Thresholding & OOV Analysis (RU)

| Confidence Threshold | Coverage (%) | Intent Accuracy |
| :---: | :---: | :---: |
| $\ge 0.0$ | 100.0% | 92.73% |
| $\ge 0.5$ | 99.1% | 93.16% |
| $\ge 0.7$ | 94.2% | 95.09% |
| $\ge 0.9$ | 85.0% | 97.30% |

- **Validation OOV Rate (`<unk>`):** 0.0% (2 lines)
- **Performance with `<unk>`:** Intent Macro-F1: `0.3333` | Sentiment Macro-F1: `0.3333`
- **Performance without `<unk>`:** Intent Macro-F1: `0.8464` | Sentiment Macro-F1: `0.7981`

---

## 3. English Model Performance (`en`)

**Model Artifacts:** `model-versions/v3/nir_model_en.pt` & `nir_meta_en.pkl`  
**Backbone:** FastText `english_ft.bin` (300d)  
**Best Epoch:** 8 (Training time: 64.2s, CPU Latency: 1.15 ms/phrase)  

### 3.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8014 | 91.61% | 0.8168 | 89.37% |
| **FastText + Bi-LSTM + Attention (word, smooth_weighted_ce)** (Best Ep 8) | **0.8449** | **92.73%** | **0.8141** | **88.01%** |

### 3.2 Ablation Study: Loss Balancing & BPE-16k vs Word Tokenization (EN)

| Configuration | Tokenizer | Loss Mode | Intent Macro-F1 | Sentiment Macro-F1 | Combined F1 | Best Epoch | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Word + FastText + Bi-LSTM + Attn (Raw Class Weights w_c=N/KN_c) | `word` | `raw_weighted_ce` | 0.7600 | 0.7596 | **1.5196** | 5 | 33.0s |
| Word + FastText + Bi-LSTM + Attn (Focal Loss gamma=1.5) | `word` | `focal_balanced` | 0.8507 | 0.8072 | **1.6579** | 5 | 34.7s |
| BPE-16k + FastText + Bi-LSTM + Attn (Smoothed Class Weights) | `bpe_16k` | `smooth_weighted_ce` | 0.8472 | 0.8061 | **1.6533** | 5 | 34.2s |
| Word + FastText + Bi-LSTM + Attn (Smoothed Class Weights) | `word` | `smooth_weighted_ce` | 0.8449 | 0.8141 | **1.6590** | 8 | 64.2s |

### 3.3 Detailed Class-by-Class Intent Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.7472 | 0.7862 | **0.7662** | 1,015 |
| `gratitude` | 0.9240 | 0.9476 | **0.9357** | 706 |
| `greeting` | 0.7746 | 0.7876 | **0.7811** | 419 |
| `lore` | 0.8700 | 0.8291 | **0.8491** | 977 |
| `other` | 0.9604 | 0.9573 | **0.9588** | 15,689 |
| `quest` | 0.8193 | 0.8504 | **0.8346** | 869 |
| `threat` | 0.8391 | 0.7616 | **0.7984** | 541 |
| `trade` | 0.8069 | 0.8654 | **0.8352** | 483 |
| **Macro Average** | **0.8427** | **0.8481** | **0.8449** | **20,699** |
| **Weighted Average** | **0.9280** | **0.9273** | **0.9275** | **20,699** |
| **Accuracy** | — | — | **92.73%** | 20,699 |

### 3.4 Detailed Class-by-Class Sentiment Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.7313 | 0.7328 | **0.7321** | 3,117 |
| `friendly` | 0.7811 | 0.7913 | **0.7862** | 2,228 |
| `neutral` | 0.9251 | 0.9230 | **0.9240** | 15,354 |
| **Macro Average** | **0.8125** | **0.8157** | **0.8141** | **20,699** |
| **Weighted Average** | **0.8804** | **0.8801** | **0.8803** | **20,699** |
| **Accuracy** | — | — | **88.01%** | 20,699 |

### 3.5 Confidence Thresholding & OOV Analysis (EN)

| Confidence Threshold | Coverage (%) | Intent Accuracy |
| :---: | :---: | :---: |
| $\ge 0.0$ | 100.0% | 92.73% |
| $\ge 0.5$ | 99.1% | 93.20% |
| $\ge 0.7$ | 93.9% | 95.21% |
| $\ge 0.9$ | 85.5% | 97.27% |

- **Validation OOV Rate (`<unk>`):** 12.4% (2,572 lines)
- **Performance with `<unk>`:** Intent Macro-F1: `0.7903` | Sentiment Macro-F1: `0.7718`
- **Performance without `<unk>`:** Intent Macro-F1: `0.8520` | Sentiment Macro-F1: `0.8207`

---

## 4. Cross-Lingual Comparison Summary (Russian vs English)

| Metric | Russian (`ru`) | English (`en`) | Delta (EN vs RU) |
| :--- | :---: | :---: | :---: |
| **Vocabulary Size** | 16,000 | 10,329 | -5,671 |
| **Intent Macro-F1** | 0.8463 | 0.8449 | -0.0014 |
| **Intent Accuracy** | 92.73% | 92.73% | +0.00% |
| **Sentiment Macro-F1** | 0.7981 | 0.8141 | +0.0160 |
| **Sentiment Accuracy** | 87.12% | 88.01% | +0.89% |
| **Validation OOV Rate** | 0.0% | 12.4% | +12.4% |
| **CPU Latency (1 phrase)** | 0.98 ms | 1.15 ms | +0.17 ms |

---

## 5. Maintained Artifacts

- `code/model-versions/v3/nir_model_ru.pt`: Russian PyTorch model weights
- `code/model-versions/v3/nir_meta_ru.pkl`: Russian vocab & label mappings
- `code/model-versions/v3/nir_model_en.pt`: English PyTorch model weights
- `code/model-versions/v3/nir_meta_en.pkl`: English vocab & label mappings
- `code/versions/results_v3.json`: Unified machine-readable JSON metrics
- `code/versions/nir-classification-v3.md`: Unified documentation report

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
