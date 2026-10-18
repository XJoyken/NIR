# NIR Dialogue Classification — Model & Dataset Report (v1)

**Date:** October 2026  
**Status:** Cleaned v1 Baseline Retrained (Excluding `drop` & `none`)  
**Target Tasks:** Multi-Head Dialogue Classification: `Intent` (8 classes) & `Sentiment` (3 classes)  
**Base Architecture:** FastText Pretrained Embeddings (`geowac_small.bin`, 300d) + Bi-LSTM Encoder (`hidden=128`, bidirectional, 256 feat dim)  
**Hardware / Execution:** NVIDIA GeForce RTX 3080 via `cuda`  

---

## 1. Overview & Context of Version 1 (v1)

### 1.1 The Legacy Defect & Purpose of v1 Re-run
In earlier iterations of the downstream classification pipeline, the dataset included the programmatic rejection class `drop` (`85,699` lines in raw unlabeled data) and pseudo-sentiment `none`. This distorted the task into a hybrid rejection-plus-classification problem where the model allocated significant capacity to filtering garbage/NPC lines rather than classifying player dialogue intents and emotional nuances.

In this version (**v1**):
1. **Filtering Filtered Subsets:** From the initial 305k corpus predictions (`code/unl_pred.csv`), we strictly filtered for `needs_review == False` and purged all lines with `intent == 'drop'`.
2. **Elimination of Pseudo-Labels:** All instances of `drop` and corresponding `sentiment == 'none'` were completely excised from both intent and sentiment vocabularies.
3. **Apples-to-Apples Clean Classification:** The classification heads were reconfigured to predict strictly valid gameplay actions (**8 intent classes**) and emotional tones (**3 sentiment classes**).

### 1.2 Dataset Volume & Distribution (`code/gold-ds.csv`)
* **Raw v1 Unlabeled Predictions:** `305,962` rows (`code/unl_pred.csv`)
* **Retained High-Confidence Subset (`needs_review == False`):** `171,467` rows (56.0%)
* **Excluded `drop` Rows:** `53,004` rows
* **Final v1 Gold Corpus:** **`118,463` rows**
* **Data Splits (Stratified 80/20 by Intent):**
  * **Train Split:** `94,770` rows (80.0%)
  * **Validation Split:** `23,693` rows (20.0%)
* **Vocabulary Size (Train, min_freq=2):** `24,556` unique tokens

#### Class Distribution: Intent (8 Classes)
| Class | Support (Total Rows) | Share (%) | Description / Role |
| :--- | :---: | :---: | :--- |
| `other` | 80,941 | 68.33% | General dialogue, statements, reactions |
| `farewell` | 8,102 | 6.84% | Parting phrases and goodbyes |
| `lore` | 7,396 | 6.24% | World lore inquiries and backstory questions |
| `quest` | 6,278 | 5.30% | Mission objectives, contracts, task progression |
| `threat` | 5,215 | 4.40% | Intimidation, hostility, extortion |
| `gratitude` | 4,256 | 3.59% | Expressions of thanks and appreciation |
| `greeting` | 3,273 | 2.76% | Salutations and opening greetings |
| `trade` | 3,002 | 2.53% | Purchasing, selling, barter requests |
| **Total** | **118,463** | **100.00%** | |

#### Class Distribution: Sentiment (3 Classes)
| Class | Support (Total Rows) | Share (%) | Description |
| :--- | :---: | :---: | :--- |
| `neutral` | 86,458 | 72.98% | Matter-of-fact, narrative, objective tone |
| `aggressive` | 18,871 | 15.93% | Hostile, confrontational, angry tone |
| `friendly` | 13,134 | 11.09% | Warm, polite, respectful tone |
| **Total** | **118,463** | **100.00%** | |

---

## 2. Benchmark Metrics & Model Exploration

### 2.1 TF-IDF Baseline vs Full Deep Architecture
Evaluated on the full holdout validation split (`23,693` rows):

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb n-grams 2–5) | 0.7979 | 89.34% | 0.7827 | 86.87% |
| **FastText (`ready_ft`) + Bi-LSTM** (10 epochs, Best Ep 4) | **0.8243** *(+0.0264)* | **89.95%** *(+0.61%)* | **0.7789** | **85.74%** |

### 2.2 Architectural Comparison Grid (50k Train / 20k Val Subset, 8 Epochs)
Benchmarked across 5 embedding strategies and 2 encoder backbones on RTX 3080:

| Embedding Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Best Epoch | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `random` (scratch) | LSTM | 0.7646 | 0.7378 | 8 | 22.8s |
| `random` (scratch) | CNN | 0.7282 | 0.7043 | 7 | 11.5s |
| `ready_frozen` (pretrained static) | LSTM | 0.7771 | 0.7327 | 8 | 18.9s |
| `ready_frozen` (pretrained static) | CNN | 0.7666 | 0.7264 | 7 | 9.3s |
| **`ready_ft` (pretrained fine-tuned)** | **LSTM** | **0.8051** | **0.7598** | **4** | **21.4s** |
| `ready_ft` (pretrained fine-tuned) | CNN | 0.7988 | 0.7546 | 5 | 10.7s |
| `own_frozen` (corpus fasttext static) | LSTM | 0.7360 | 0.6949 | 8 | 19.1s |
| `own_frozen` (corpus fasttext static) | CNN | 0.6339 | 0.6170 | 7 | 9.3s |
| `own_ft` (corpus fasttext fine-tuned) | LSTM | 0.8001 | 0.7585 | 8 | 20.8s |
| `own_ft` (corpus fasttext fine-tuned) | CNN | 0.7584 | 0.7402 | 8 | 11.1s |

**Key Takeaways:**
* Pretrained GeoWAC FastText vectors with gradient fine-tuning (`ready_ft`) combined with bidirectional LSTM yielded the strongest representation across both heads.
* CNN encoders trained ~2x faster than LSTM, but trailed by ~0.6–0.7% F1 on complex multi-turn sentence structures.

---

## 3. Detailed Class-by-Class Performance (v1 Full Validation Split: `23,693` rows)

### 3.1 Intent Classification (8 classes)
Evaluated at Best Epoch 4 (Checkpoint weights stored in `code/model-versions/v1/npc_model.pt`):

| Class | Precision | Recall | F1-Score | Support (Count) | Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gratitude` | 0.9632 | 0.9236 | **0.9430** | 851 | Near-perfect identification due to salient lexical stems. |
| `other` | 0.9327 | 0.9487 | **0.9406** | 16,189 | High stability on the broad dialogue majority. |
| `farewell` | 0.8659 | 0.8093 | **0.8366** | 1,620 | Reliable detection of parting phrases. |
| `trade` | 0.8193 | 0.7783 | **0.7983** | 600 | High precision on commercial queries. |
| `lore` | 0.8095 | 0.7816 | **0.7953** | 1,479 | Strong performance on world-inquiry queries. |
| `quest` | 0.7954 | 0.7922 | **0.7938** | 1,256 | Balanced precision/recall on mission dialogue. |
| `greeting` | 0.8333 | 0.6870 | **0.7531** | 655 | High precision (83.3%), lower recall due to multi-clause greetings. |
| `threat` | 0.7121 | 0.7565 | **0.7336** | 1,043 | Aggressive cues captured adequately. |
| **Macro Average** | **0.8414** | **0.8096** | **0.8243** | **23,693** | Unweighted mean across all 8 actionable classes. |
| **Weighted Average** | **0.8989** | **0.8995** | **0.8988** | **23,693** | Overall classification accuracy: **89.95%**. |

### 3.2 Sentiment Classification (3 classes)
| Class | Precision | Recall | F1-Score | Support (Count) | Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `neutral` | 0.8903 | 0.9282 | **0.9089** | 17,256 | Dominant baseline emotion captured with high recall (92.8%). |
| `friendly` | 0.8033 | 0.6951 | **0.7453** | 2,650 | Strong precision (80.3%) on polite and warm interactions. |
| `aggressive` | 0.7202 | 0.6485 | **0.6825** | 3,787 | Sarcasm and passive aggression remain challenging. |
| **Macro Average** | **0.8046** | **0.7573** | **0.7789** | **23,693** | Robust 3-way emotional tone separation. |
| **Weighted Average** | **0.8534** | **0.8574** | **0.8544** | **23,693** | Overall sentiment accuracy: **85.74%**. |

---

## 4. Confidence Thresholding & Out-of-Vocabulary (OOV) Analysis

### 4.1 Intent Prediction Accuracy vs Confidence
Filtering predictions by the model's Softmax maximum probability allows selective routing:

| Confidence Threshold ($\ge thr$) | Coverage (% of Validation Set) | Subset Accuracy |
| :---: | :---: | :---: |
| $\ge 0.0$ (All predictions) | 100.0% | 89.95% |
| $\ge 0.5$ | 98.4% | 90.63% |
| $\ge 0.7$ | 91.1% | 93.38% |
| $\ge 0.9$ | 78.0% | **96.30%** |

At $\ge 0.9$ confidence, the model routes 78% of incoming dialogue with **96.3% empirical accuracy**.

### 4.2 OOV (`<unk>`) Impact on Performance
* **Validation lines containing at least one `<unk>`:** `7,595` lines (**32.1%**)
* **Performance on purely in-vocabulary lines (`16,098` lines):**
  * Intent Macro-F1: **0.8489**
  * Sentiment Macro-F1: **0.7988**
* **Performance on lines with `<unk>` (`7,595` lines):**
  * Intent Macro-F1: **0.7577** *(-0.0912)*
  * Sentiment Macro-F1: **0.7331** *(-0.0657)*

Even with unknown words, the subword / contextual embeddings in Bi-LSTM preserve strong classification utility.

---

## 5. Artifacts Produced in v1

* `code/gold-ds.csv`: Filtered dialogue dataset (`118,463` lines, `sep='|'`).
* `code/clean-ds.ipynb`: Cleaning and distribution profiling notebook.
* `code/model-versions/v1/npc_model.pt`: Serialized PyTorch state dict for `MultiHeadTextModel` (Bi-LSTM, `8` intent heads, `3` sentiment heads).
* `code/model-versions/v1/npc_meta.pkl`: Serialized metadata dictionary containing vocabulary mapping (`len=24,556`), `intent2id` (8 classes), and `sent2id` (3 classes).
* `code/versions/results_v1.json`: Machine-readable results and classification reports.

