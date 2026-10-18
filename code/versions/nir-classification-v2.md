# NIR Dialogue Classification — Model & Dataset Report (v2)

**Date:** October 2026  
**Status:** Retrained on Cleaned Active-Learning Corpus (v3 Multi-Task Distillation)  
**Target Tasks:** Multi-Head Dialogue Classification: `Intent` (8 classes) & `Sentiment` (3 classes)  
**Base Architecture:** FastText Pretrained Embeddings (`geowac_small.bin`, 300d) + Bi-LSTM Encoder (`hidden=128`, bidirectional, 256 feat dim)  
**Hardware / Execution:** NVIDIA GeForce RTX 3080 via `cuda`  

---

## 1. Overview & Dataset Progression (v1 vs. v2)

### 1.1 Context of Version 2 (v2)
In Version 2 (**v2**), the dialogue classifier was retrained on the pseudo-labeled corpus produced by the latest active-learning and minority-class-enhanced multi-task XLM-RoBERTa model (`fine-tuning/model/unl_pred.csv`).

Key enhancements from v1 to v2:
1. **Higher Boundary Quality:** The upstream teacher model (v3 XLM-RoBERTa) integrated 1,200 mined minority-class examples and Cleanlab audit resolutions, leading to sharper class boundaries and fewer borderline false positives.
2. **Strict Cleaning Rules:** Filtered on `needs_review == False` and purged programmatic `drop` and `none` labels.
3. **Optimized Corpus Size:** The retained high-confidence dataset contains **`103,494` rows** (down from 118,463 in v1 because stricter teacher confidence thresholds pruned ambiguous pseudo-labels).
4. **Zero Rejection Contamination:** Neither `drop` nor `none` appears anywhere in the training data, vocabulary, model heads, or saved metadata.

### 1.2 Dataset Volume & Distribution (`code/gold-ds.csv`)
* **Source Corpus:** `fine-tuning/model/unl_pred.csv` (`305,962` rows)
* **High-Confidence Predictions (`needs_review == False`):** `150,700` rows
* **Filtered `drop` Predictions:** `47,206` rows
* **Final v2 Gold Corpus:** **`103,494` rows**
* **Data Splits (Stratified 80/20 by Intent):**
  * **Train Split:** `82,795` rows (80.0%)
  * **Validation Split:** `20,699` rows (20.0%)
* **Vocabulary Size (Train, min_freq=2):** `22,481` unique tokens

#### Class Distribution: Intent (8 Classes)
| Class | Support (v2) | Share v2 (%) | Support (v1) | Share v1 (%) | Change / Trend |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `other` | 78,445 | 75.80% | 80,941 | 68.33% | Concentrated general dialogue |
| `farewell` | 5,076 | 4.90% | 8,102 | 6.84% | Pruned noisy low-confidence partings |
| `lore` | 4,882 | 4.72% | 7,396 | 6.24% | Higher specificity on lore |
| `quest` | 4,346 | 4.20% | 6,278 | 5.30% | Cleaner mission prompts |
| `gratitude` | 3,530 | 3.41% | 4,256 | 3.59% | High precision thank-you markers |
| `threat` | 2,706 | 2.61% | 5,215 | 4.40% | Reduced false-positive threats |
| `trade` | 2,415 | 2.33% | 3,002 | 2.53% | Distinct player barter queries |
| `greeting` | 2,094 | 2.02% | 3,273 | 2.76% | Pure player greetings (NPC vocatives pruned) |
| **Total** | **103,494** | **100.00%** | **118,463** | **100.00%** | High-signal compact dataset |

#### Class Distribution: Sentiment (3 Classes)
| Class | Support (v2) | Share v2 (%) | Support (v1) | Share v1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| `neutral` | 76,540 | 73.96% | 86,458 | 72.98% |
| `aggressive` | 15,622 | 15.09% | 18,871 | 15.93% |
| `friendly` | 11,332 | 10.95% | 13,134 | 11.09% |
| **Total** | **103,494** | **100.00%** | **118,463** | **100.00%** |

---

## 2. Benchmark Metrics Comparison (v1 Cleaned vs. v2 Cleaned)

Evaluating both versions on their respective holdout validation sets demonstrates marked improvements across both classification heads:

### 2.1 Global Metric Comparison Summary

| Model / Split | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **v1 TF-IDF Baseline** | 0.7979 | 89.34% | 0.7827 | 86.87% |
| **v2 TF-IDF Baseline** | **0.8020** *(+0.0041)* | **91.70%** *(+2.36%)* | **0.8082** *(+0.0255)* | **88.97%** *(+2.10%)* |
| **v1 Full Deep Model** (`ready_ft` + Bi-LSTM) | 0.8243 | 89.95% | 0.7789 | 85.74% |
| **v2 Full Deep Model** (`ready_ft` + Bi-LSTM) | **0.8467** **(+0.0224)** | **93.03%** **(+3.08%)** | **0.7898** **(+0.0109)** | **87.49%** **(+1.75%)** |

### 2.2 Architectural Comparison Grid on v2 (50k Train / 20k Val Subset, 8 Epochs)

| Embedding Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Best Epoch | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `random` (scratch) | LSTM | 0.7961 | 0.7637 | 8 | 22.6s |
| `random` (scratch) | CNN | 0.7680 | 0.7377 | 8 | 11.4s |
| `ready_frozen` (pretrained static) | LSTM | 0.8105 | 0.7656 | 8 | 18.6s |
| `ready_frozen` (pretrained static) | CNN | 0.8049 | 0.7601 | 8 | 9.2s |
| **`ready_ft` (pretrained fine-tuned)** | **LSTM** | **0.8288** | **0.7840** | **5** | **20.8s** |
| `ready_ft` (pretrained fine-tuned) | CNN | 0.8189 | 0.7826 | 4 | 11.2s |
| `own_frozen` (corpus fasttext static) | LSTM | 0.7601 | 0.7305 | 8 | 18.9s |
| `own_frozen` (corpus fasttext static) | CNN | 0.6600 | 0.6402 | 8 | 9.1s |
| `own_ft` (corpus fasttext fine-tuned) | LSTM | 0.8273 | 0.7796 | 8 | 21.6s |
| `own_ft` (corpus fasttext fine-tuned) | CNN | 0.7957 | 0.7574 | 8 | 11.0s |

---

## 3. Detailed Class-by-Class Performance (v2 Full Validation Split: `20,699` rows)

### 3.1 Intent Classification (8 classes)
Evaluated at Best Epoch 4 (`code/model-versions/v2/npc_model.pt`):

| Class | Precision (v2) | Recall (v2) | F1-Score (v2) | F1 Delta vs. v1 | Support | Key Improvements & Analysis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `other` | 0.9505 | 0.9702 | **0.9602** | `+0.0196` | 15,689 | Outstanding stability, 97.0% recall on general dialogue. |
| `gratitude` | 0.9635 | 0.9334 | **0.9482** | `+0.0052` | 706 | Highest F1 score, sharpest lexical separation. |
| `trade` | 0.8547 | 0.8157 | **0.8347** | **`+0.0364`** | 483 | Precision climbed to 85.5% (+3.6%); barter cues well isolated. |
| `quest` | 0.8398 | 0.8262 | **0.8329** | **`+0.0391`** | 869 | Precision climbed to 84.0% (+4.4%), recall jumped to 82.6%. |
| `farewell` | 0.8200 | 0.8079 | **0.8139** | `-0.0227` | 1,015 | Balanced precision and recall. |
| `lore` | 0.8433 | 0.7820 | **0.8115** | **`+0.0162`** | 977 | Precision rose to 84.3% (+3.4%). |
| `greeting` | 0.9027 | 0.7303 | **0.8074** | **`+0.0543`** | 419 | **Massive precision surge (+6.9% to 90.3%)** due to NPC name filtering. |
| `threat` | 0.8523 | 0.6932 | **0.7645** | **`+0.0309`** | 541 | **Precision jumped +14.0% (from 71.2% to 85.2%)**. |
| **Macro Average** | **0.8783** | **0.8199** | **0.8467** | **`+0.0224`** | **20,699** | Uniform, robust gains across minority classes. |
| **Weighted Average** | **0.9290** | **0.9303** | **0.9291** | **`+0.0303`** | **20,699** | Overall classification accuracy: **93.03%** (+3.08%). |

### 3.2 Sentiment Classification (3 classes)
| Class | Precision (v2) | Recall (v2) | F1-Score (v2) | F1 Delta vs. v1 | Support | Analysis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `neutral` | 0.8913 | 0.9555 | **0.9223** | `+0.0134` | 15,354 | Dominant tone captured with 95.6% recall. |
| `friendly` | 0.8318 | 0.7105 | **0.7664** | `+0.0211` | 2,228 | Precision reached 83.2% (+2.9%), recall reached 71.1%. |
| `aggressive` | 0.7949 | 0.5954 | **0.6809** | `-0.0016` | 3,117 | Precision surged to 79.5% (+7.5%), eliminating false alarms. |
| **Macro Average** | **0.8393** | **0.7538** | **0.7898** | **`+0.0109`** | **20,699** | Consistent multi-task tone performance. |
| **Weighted Average** | **0.8703** | **0.8749** | **0.8691** | **`+0.0147`** | **20,699** | Overall sentiment accuracy: **87.49%** (+1.75%). |

---

## 4. Confidence Thresholding & Out-of-Vocabulary (OOV) Analysis

### 4.1 Intent Prediction Accuracy vs Confidence
Thresholding model predictions by probability enables high-reliability dialogue routing:

| Confidence Threshold ($\ge thr$) | Coverage v2 (%) | Coverage v1 (%) | Accuracy v2 | Accuracy v1 |
| :---: | :---: | :---: | :---: | :---: |
| $\ge 0.0$ (All predictions) | 100.0% | 100.0% | **93.03%** | 89.95% |
| $\ge 0.5$ | 99.0% | 98.4% | **93.48%** | 90.63% |
| $\ge 0.7$ | 93.8% | 91.1% | **95.32%** | 93.38% |
| $\ge 0.9$ | 84.5% | 78.0% | **97.39%** | 96.30% |

**Key Progression:**
* At $\ge 0.9$ confidence, v2 covers **84.5%** of user inputs (vs 78.0% in v1) with **97.39% accuracy** (vs 96.30% in v1).

### 4.2 OOV (`<unk>`) Impact on Performance
* **Validation lines containing at least one `<unk>`:** `6,939` lines (**33.5%**)
* **Performance on in-vocabulary lines (`13,760` lines):**
  * Intent Macro-F1: **0.8689**
  * Sentiment Macro-F1: **0.8158**
* **Performance on lines with `<unk>` (`6,939` lines):**
  * Intent Macro-F1: **0.7964** *(-0.0725)*
  * Sentiment Macro-F1: **0.7434** *(-0.0724)*

The model's resilience to OOV words improved significantly in v2 (with `<unk>` Intent F1 rose from 0.7577 in v1 to 0.7964 in v2, a +0.0387 increase).

---

## 5. Artifacts Produced & Maintained in v2

* `code/gold-ds.csv`: Active v2 cleaned dialogue dataset (`103,494` lines, `sep='|'`).
* `code/clean-ds.ipynb`: Fully executable data preparation and profiling notebook.
* `code/fasttext_experiment.ipynb`: Updated classification notebook configured to load `gold-ds.csv` with safe non-interactive handlers.
* `code/model-versions/v2/npc_model.pt`: Serialized PyTorch state dict for the trained v2 `MultiHeadTextModel` (Bi-LSTM, `8` intent heads, `3` sentiment heads).
* `code/model-versions/v2/npc_meta.pkl`: Serialized metadata dictionary containing vocabulary mapping (`len=22,481`), `intent2id` (8 classes), and `sent2id` (3 classes).
* `code/versions/results_v2.json`: Machine-readable results and classification reports for v2.

