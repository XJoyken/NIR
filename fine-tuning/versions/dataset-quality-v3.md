# Dataset Quality Report — Version 3 (v3)

**Date:** October 2026  
**Status:** Active Learning / Minority Class Mining Integrated & 5-Fold Retrained (`CUDA`)  
**Target Tasks:** Multi-label dialogue classification: `Intent` (9 classes) & `Sentiment` (3 classes)  
**Base Architecture:** Multi-Task `xlm-roberta-base` (Ensemble 5-fold CV, trained on NVIDIA GeForce RTX 3080 via `cuda`)  

---

## 1. Overview & Dataset Scope

This document tracks the third iteration (`v3`) of the dialogue dataset extracted from RPG subtitles (*Kingdom Come: Deliverance I & II*, *Cyberpunk 2077*, and *The Elder Scrolls V: Skyrim*). In this iteration, we implemented an Active Learning mining pipeline (`mine_minority.py`) to systematically resolve the extreme data scarcity of rare gameplay mechanics identified in v2.

We mined **`1,200` high-confidence, filtered examples** (`200` rows per minority class: `trade`, `threat`, `quest`, `farewell`, `greeting`, `lore`) from the 305k unlabeled corpus (`unl_pred.csv`). The candidates underwent strict programmatic filtering:
1. **NPC-Speech & Vocative Removal:** Filtered NPC utterances addressing the player by name (`Henry`, `Hal`, `Heinrich`, `Jindrich`, `V`, `Ви`), titles (`Thane`, `тан`, `Dragonborn`, `Довакин`, `Listener`, `Слышащий`, `Arch-Mage`), or patronizing terms (`youngster`, `юноша`, `my boy`, `lad`, `сынок`), while preserving legitimate player self-introductions (`"I am Henry"`, `"They call me V"`).
2. **Merchant Pitch Filtering:** Filtered store advertisement lines in `trade` (`"take a look at my wares"`, `"fair prices for all"`, `"I don't haggle"`) to ensure samples capture player purchasing intents.
3. **Cross-Split Collision Immunity:** Enforced normalized string deduplication against both `trainval.csv` and `test_clean.csv` to ensure zero leakage across splits.
4. **Near-Duplicate Suppression:** Enforced Jaccard word-overlap filtering on non-stopwords to eliminate repetitive dialogue tree variants and ensure maximum semantic diversity.
5. **Intent-Centric Selection & Sentiment Protection:** Ranked candidates strictly by model confidence on intent ($p_{intent} \ge 0.929$), leaving sentiment unlabeled ($sent\_id = -100$) on mined rows to prevent pseudo-label confirmation bias from degrading the multi-task sentiment head.

### Volume & Data Splits
* **Raw Initial Labeled Sample:** `6,001` bilingual pairs (`subs/subs_sample_labeled.csv`).
* **Original TrainVal Split:** `5,001` pairs (`fine-tuning/notebooks/trainval.csv`), with cumulative gold corrections from Waves 1 & 2 (`gold.csv`).
* **Mined Minority Dataset (`mined_minority.csv`):** `1,200` high-confidence pairs (`200` per class across `trade`, `threat`, `quest`, `farewell`, `greeting`, `lore`), exactly `40` examples per class per fold.
* **Active TrainVal Set (v3, `trainval_clean.csv`):** **`6,201`** total pairs (`6,159` active non-drop pairs; `42` programmatic rule drops: `32` foreign, `10` only_marks).
* **Independent Holdout Test Set (`test_clean.csv`):** `1,000` pairs (untouched and unaudited, strictly held out, with `13` deterministic rule drops).
* **Unlabeled Full Corpus:** `305,962` subtitle pairs (`subs/subs_clean_copy.csv` -> `unl_pred.csv`).
* **Cleanlab Audit Wave 4 (`audit4_intent.csv`, `audit4_sent.csv`):** Generated from retrained v3 OOF predictions strictly on the human-annotated original training lines (`300` intent candidates, `200` sentiment candidates).

---

## 2. Benchmark Metrics Comparison (v0 -> v1 -> v2 -> v3)

Retraining the 5-fold `xlm-roberta-base` ensemble with the mined minority dataset produced immediate, robust performance gains on rare gameplay mechanics and drove the original benchmark OOF intent macro-F1 past **`0.600`** to **`0.607`**.

### Global Metric Summary

| Stage / Model | Evaluated Corpus | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v0 Baseline** (`BGE-M3` + Logistic Regression) | Raw Sample (5-fold OOF) | **0.498** | 58.3% | **0.663** | ~75.0% |
| **v1 Model** (`xlm-roberta-base` Multi-Task) | Wave 1 Cleaned TrainVal (5-fold OOF) | **0.556** *(+0.058)* | **66.4%** *(+8.1%)* | **0.710** *(+0.047)* | **80.5%** *(+5.5%)* |
| **v2 Retrained Model** (`xlm-roberta-base` Multi-Task) | Wave 2 Cleaned TrainVal (5-fold OOF) | **0.567** *(+0.011 vs v1)* | **68.9%** *(+2.5% vs v1)* | **0.728** *(+0.018 vs v1)* | **82.4%** *(+1.9% vs v1)* |
| **v3 Retrained Model** (`xlm-roberta-base` + Mined Minority) | **Original TrainVal Benchmark** (`4,959` active rows) | **0.607** *(+0.040 vs v2)* | **71.3%** *(+2.4% vs v2)* | **0.737** *(+0.009 vs v2)* | **82.3%** *(equal)* |
| **v3 Retrained Model** (`xlm-roberta-base` + Mined Minority) | **All TrainVal Rows** (`6,159` active rows: Orig + Mined) | **0.793** *(+0.226 vs v2)* | **76.9%** *(+8.0% vs v2)* | **0.737** *(clean gold subset)* | **82.3%** |
| **v2 Holdout Test Ensemble** (5-Fold Average, `thr = 0.6`) | Unaudited Holdout Test (`1,000` rows) | **0.568** *(CI: 0.509–0.619)* | **67.3%** | **0.744** | **82.2%** |
| **v3 Holdout Test Ensemble** (5-Fold Average, `thr = 0.6`) | **Unaudited Holdout Test (`1,000` rows)** | **0.587** *(CI: 0.524–0.640)* *(+0.019)* | **68.9%** *(+1.6%)* | **0.744** *(preserved, 0.000 vs v2)* | **82.2%** |

---

## 3. Detailed Class-by-Class Performance (v3 Retrained Model)

### 3.1 Intent Classification — Apples-to-Apples Evaluation on Original Benchmark (`4,959` active rows)

Evaluated strictly on the `4,959` original validation lines (excluding programmatic rule drops and excluding pseudo-labeled mined rows) to guarantee 100% comparability with v1 and v2.

| Class | Precision (v3) | Recall (v3) | F1-Score (v3) | F1 Delta vs. v2 | Support (Count) | Assessment & Impact |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `other` | 0.774 | 0.781 | **0.778** | `+0.016` | 2,636 | Dominant majority class. High precision and recall. |
| `gratitude` | 0.659 | 0.909 | **0.764** | `+0.005` | 66 | High recall maintained (90.9%). |
| `drop` | 0.745 | 0.652 | **0.696** | `+0.016` | 1,502 | Rejection class recall rose from 62.4% to 65.2% (+2.8%). |
| `lore` | 0.598 | 0.778 | **0.676** | `+0.055` | 126 | Precision surged from 51.3% to 59.8% (+8.5%). |
| `farewell` | 0.576 | 0.722 | **0.640** | `+0.059` | 158 | Precision climbed from 51.2% to 57.6% (+6.4%), recall rose to 72.2%. |
| `greeting` | 0.570 | 0.648 | **0.606** | `+0.058` | 88 | Precision surged from 49.5% to 57.0% (+7.5%). |
| `trade` | 0.440 | 0.649 | **0.525** | `+0.095` | 57 | **Highest minority gain (+0.095 F1)**: recall jumped to 64.9%, precision to 44.0%. |
| `quest` | 0.384 | 0.456 | **0.417** | `+0.020` | 193 | Precision rose from 33.7% to 38.4% (+4.7%). |
| `threat` | 0.378 | 0.338 | **0.357** | `+0.028` | 133 | Precision rose from 29.7% to 37.8% (+8.1%). |
| **Macro Average** | **0.569** | **0.659** | **0.607** | **`+0.040`** | **4,959** | Consistent gains across all 9 classes, setting a new benchmark record. |
| **Weighted Average** | **0.720** | **0.713** | **0.714** | **`+0.019`** | **4,959** | Overall accuracy reached 71.3% on original data. |

### 3.2 Intent Classification — 5-Fold OOF Across All Active Data (`6,159` active rows)

Evaluated across the full combined dataset (`4,959` original + `1,200` mined rows):

| Class | Precision | Recall | F1-Score | Support (Count) | Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `trade` | 0.835 | 0.922 | **0.876** | 257 | Balanced shopping/barter patterns with 92.2% recall. |
| `greeting` | 0.857 | 0.892 | **0.874** | 288 | +200 clean non-NPC player salutations. |
| `lore` | 0.819 | 0.914 | **0.864** | 326 | World-knowledge queries achieved 91.4% recall. |
| `farewell` | 0.789 | 0.877 | **0.831** | 358 | Clean parting dialogue patterns. |
| `other` | 0.774 | 0.781 | **0.778** | 2,636 | Dominant dialogue baseline. |
| `gratitude` | 0.659 | 0.909 | **0.764** | 66 | High recall. |
| `threat` | 0.768 | 0.736 | **0.752** | 333 | Intimidation/coercion classification stabilized. |
| `quest` | 0.671 | 0.733 | **0.701** | 393 | Contract and objective tracking. |
| `drop` | 0.745 | 0.652 | **0.696** | 1,502 | Rejection filter. |
| **Macro Average** | **0.769** | **0.824** | **0.793** | **6,159** | Broad stability across all 9 categories. |
| **Weighted Average** | **0.769** | **0.769** | **0.768** | **6,159** | 76.9% overall accuracy across the combined dataset. |

#### OOF Non-Drop Confidence Thresholding (`audit.py --wave 4`)
| Threshold (`thr`) | Non-Drop Predictions | Non-Drop Precision | Intent Macro-F1 (All) | Intent Macro-F1 (Orig) |
| :---: | :---: | :---: | :---: | :---: |
| `0.0` (argmax) | 4,844 | 0.702 | **0.793** | **0.607** |
| **`0.4` (optimal F1)** | **4,457** | **0.734** | **0.801** | **0.612** |
| `0.5` | 3,901 | 0.772 | 0.803 | 0.604 |
| `0.6` | 3,351 | 0.808 | 0.793 | 0.584 |
| `0.7` | 2,718 | 0.851 | 0.779 | 0.551 |
| `0.8` | 2,051 | 0.884 | 0.742 | 0.475 |
| `0.9` | 1,363 | 0.918 | 0.668 | 0.346 |

### 3.3 Sentiment Classification — 5-Fold OOF (`3,457` active non-drop rows)

* Macro-F1: **`0.737`** (`+0.009 vs v2`, `+0.027 vs v1`).
* Accuracy: **`82.3%`**, Weighted F1: **`0.820`**.
* `neutral`: 0.871 precision, 0.901 recall, **0.886** F1 (2,425 rows).
* `aggressive`: 0.715 precision, 0.639 recall, **0.675** F1 (598 rows, `+0.006 vs v2`).
* `friendly`: 0.667 precision, 0.636 recall, **0.651** F1 (434 rows, `+0.023 vs v2`).

---

## 4. Holdout Test Set & 305k Unlabeled Corpus Inference (`predict.py`)

### 4.1 Independent Holdout Test (`test_clean.csv`, `1,000` rows)

The holdout test set has never been trained on, never audited, and contains zero overlap with mined lines.
* **Holdout Intent Macro-F1:** **`0.587`** (up from `0.568` in v2, **`+0.019`** absolute gain).
* **95% Bootstrap Confidence Interval:** **`0.524 – 0.640`** (up from `0.509 – 0.619` in v2; the lower bound increased by `+0.015`).
* **Holdout Intent Accuracy:** **`68.9%`** (up from `67.3%` in v2).
* **Holdout Per-Class Performance:**
  * `threat`: **`0.538`** F1 (up from `0.444` in v2, **`+0.094`** gain; precision jumped from 38.5% to 56.0%).
  * `greeting`: **`0.514`** F1 (up from `0.410` in v2, **`+0.104`** gain; precision jumped from 36.0% to 52.9%).
  * `quest`: **`0.411`** F1 (up from `0.349` in v2, **`+0.062`** gain; precision jumped from 30.6% to 39.5%).
  * `trade`: **`0.485`** F1 (recall rose from 53.8% to **61.5%**, precision **40.0%**).
  * `lore`: **`0.582`** F1 (up from `0.567` in v2; precision jumped from 44.7% to 57.1%).
  * `other`: **`0.754`** F1 (up from `0.747` in v2).
  * `drop`: **`0.656`** F1 (up from `0.645` in v2).
  * `farewell`: **`0.603`** F1 (precision 53.7%, recall 68.8%).
  * `gratitude`: **`0.741`** F1 (precision 71.4%, recall 76.9%).
* **Holdout Sentiment Macro-F1 (on `686` non-drop rows):** **`0.744`**, Accuracy: **`82.2%`**, Weighted F1: **`0.817`** (`neutral`: `0.880` F1, `aggressive`: `0.686` F1, `friendly`: `0.667` F1). Zero degradation vs. v2 baseline.

### 4.2 Unlabeled 305k Corpus (`unl_pred.csv`, `305,962` rows)

The retrained ensemble produced a substantial reduction in model uncertainty across the full corpus:

| Intent Class | 305k Predicted Share (`pred_300k`) | Holdout Labeled Share (`labeled`) | Delta vs. Ground Truth |
| :--- | :---: | :---: | :---: |
| `other` | **54.0%** | 52.1% | `+1.9%` |
| `drop` | **27.6%** | 31.4% | `-3.8%` |
| `quest` | **4.2%** | 3.5% | `+0.7%` |
| `farewell` | **4.1%** | 3.2% | `+0.9%` |
| `lore` | **2.8%** | 2.7% | `+0.1%` |
| `threat` | **2.4%** | 2.7% | `-0.3%` |
| `greeting` | **1.7%** | 1.8% | `-0.1%` |
| `gratitude` | **1.7%** | 1.3% | `+0.4%` |
| `trade` | **1.6%** | 1.3% | `+0.3%` |

* **`needs_review` Flag (`thr = 0.6`):** **`155,262` rows (`50.7%`)**.
  * Compared to v2 (`190,739` rows, `62.3%`), the uncertain prediction pool **decreased by 35,477 lines (-11.6 percentage points)**.
  * Over **`150,700` rows (`49.3%`)** of the 305k subtitle corpus now meet high-precision confidence criteria without requiring human review.

---

## 5. Wave 4 Residual Error Candidates (`audit4_intent.csv` & `audit4_sent.csv`)

Rebuilt from retrained v3 OOF probability matrices, strictly isolated to the original human-annotated `trainval` lines:
* **`audit4_intent.csv` (`300` rows):** Cleanlab candidates ranked by self-confidence on original trainval data.
* **`audit4_sent.csv` (`200` rows):** Cleanlab candidates for sentiment tone refinement.

---

## 6. Summary of Interventions & Next Steps

1. **Active Learning Script (`mine_minority.py`):** Added automated, reproducible candidate extraction from `unl_pred.csv` with regex-based NPC vocative filtering, Skyrim player title filtering, merchant pitch rejection, quote normalization, and near-duplicate suppression via Jaccard token overlap.
2. **Sentiment Isolation:** Preserved sentiment on mined rows as unlabeled (`sent_id = -100`), preventing artificial confirmation bias and protecting the multi-task sentiment head from degradation.
3. **Pipeline Integration (`prepare.py`):** Supported seamless incorporation of `mined_minority.csv` while maintaining deterministic rule filtering and collision checking with holdout test data.
4. **Dual Reporting in Model Training (`train.py`):** Implemented separate evaluation for original human-audited validation lines vs. total combined data, preventing checkpoint selection bias on pseudo-labels.
5. **Next Steps for v4:**
   * Review Wave 4 Cleanlab audit candidates (`audit4_intent.csv` and `audit4_sent.csv`) or execute LLM-as-a-judge arbitration (`llm_judge.py`).
   * Add synthetic dialogue samples to boost borderline distinctions (`threat` vs `other`, subtle `trade` vs `quest`).
