# Dataset Quality Report — Version 2 (v2)

**Date:** October 2026  
**Status:** Wave 2 Audited, Cumulative Gold Integrated & 5-Fold Retrained (`CUDA`)  
**Target Tasks:** Multi-label dialogue classification: `Intent` (9 classes) & `Sentiment` (3 classes)  
**Base Architecture:** Multi-Task `xlm-roberta-base` (Ensemble 5-fold CV, trained on NVIDIA GeForce RTX 3080 via `cuda`)  

---

## 1. Overview & Dataset Scope

This document tracks the second iteration (`v2`) of the dialogue dataset extracted from RPG subtitles (*Kingdom Come: Deliverance I & II*, *Cyberpunk 2077*, and *The Elder Scrolls V: Skyrim*) following the full manual review of Wave 2 Cleanlab candidates (`audit2_intent.csv` and `audit2_sent.csv`), cumulative gold integration in `prepare.py`, 5-fold model retraining (`train.py`), Wave 3 Cleanlab audit generation (`audit.py --wave 3`), and full 305k corpus inference (`predict.py`).

### Volume & Data Splits
* **Raw Initial Labeled Sample:** `6,001` bilingual pairs (`subs/subs_sample_labeled.csv`).
* **TrainVal Split:** `5,001` pairs (`fine-tuning/model/trainval_clean.csv`), stratified across intents.
  * Active training samples (after rule exclusions): `4,959` pairs (`3,457` active non-drop pairs, 100% with valid sentiment).
  * Rule drop samples: `42` pairs (`32` foreign, `10` only_marks) excluded from training.
  * Rule exceptions (`rule_drop == True` but gold label != `drop`): reduced from `3` to `2` (`fine-tuning/model/rule_exceptions.csv`).
* **Independent Holdout Test Set:** `1,000` pairs (`fine-tuning/model/test_clean.csv`), including `13` deterministic rule drops (`10` foreign, `2` only_marks, `1` lang_tag; `686` non-drop pairs with sentiment).
* **Unlabeled Full Corpus:** `305,962` subtitle pairs (`subs/subs_clean_copy.csv` -> `unl_pred.csv`), including `2,918` deterministic rule drops (`2,368` foreign, `512` only_marks, `35` lang_tag, `3` service).
* **Verified Gold Corrections (`gold.csv`):** Expanded from `196` (v1) to **`684`** verified rows (`683` verified intents, `684` verified sentiments — up from `400` intents / `616` sentiments prior to the v1.2 completion of `audit2_sent.csv` and Wave 1 cross-task verification), resulting in **`228` intent label corrections** and **`240` sentiment label corrections** applied to `trainval_clean.csv`.

---

## 2. Benchmark Metrics Comparison (v0 -> v1 -> v2)

Retraining the 5-fold `xlm-roberta-base` multi-task ensemble on the Wave 2 cleaned dataset (`trainval_clean.csv`) yields consistent gains in both intent and sentiment classification, particularly in overall accuracy, weighted F1, sentiment precision/recall across all 3 tones, and minority intents (`quest`, `lore`, `farewell`, `trade`, `threat`).

### Global Metric Summary

| Stage / Model | Evaluated Corpus | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v0 Baseline** (`BGE-M3` + Logistic Regression) | Raw Sample (5-fold OOF) | **0.498** | 58.3% | **0.663** | ~75.0% |
| **v1 Model** (`xlm-roberta-base` Multi-Task) | Wave 1 Cleaned TrainVal (5-fold OOF) | **0.556** *(+0.058)* | **66.4%** *(+8.1%)* | **0.710** *(+0.047)* | **80.5%** *(+5.5%)* |
| **v2 Pre-Retrain Eval** (v1 OOF vs. Wave 2 Labels) | Wave 2 Cleaned TrainVal (5-fold OOF) | **0.562** *(+0.006 vs v1)* | **67.7%** *(+1.3% vs v1)* | **0.723** *(+0.013 vs v1)* | **81.6%** *(+1.1% vs v1)* |
| **v2 Retrained Model** (`xlm-roberta-base` Multi-Task) | Wave 2 Cleaned TrainVal (5-fold OOF) | **0.567** *(+0.011 vs v1)* | **68.9%** *(+2.5% vs v1)* | **0.728** *(+0.018 vs v1)* | **82.4%** *(+1.9% vs v1)* |
| **v2 Retrained Thresholded OOF** (`thr = 0.4` on non-drop) | Wave 2 Cleaned TrainVal (5-fold OOF) | **0.578** *(+0.022 vs v1)* | — | — | — |
| **v2 Holdout Test Ensemble** (5-Fold Average, `thr = 0.6`) | Unaudited Holdout Test (`1,000` rows) | **0.568** *(CI: 0.509–0.619)* | **67.3%** | **0.744** | **82.2%** |

---

## 3. Detailed Class-by-Class Performance (v2 Retrained Model)

### 3.1 Intent Classification — 5-Fold OOF (`4,959` active rows)

Evaluated across `4,959` active validation rows (excluding programmatic rule drops).

| Class | Precision | Recall | F1-Score (v2) | F1 Delta vs. v1 | Support (Count) | Assessment & Impact |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `other` | 0.772 | 0.753 | **0.762** | `+0.027` | 2,636 | Dominant majority class (53.2%). Recall rose +4.7% after cleaning noisy minority tags. |
| `gratitude` | 0.652 | 0.909 | **0.759** | `-0.005` | 66 | High recall (90.9%) and improved precision (+0.3%) after removing false gratitude tags. |
| `drop` | 0.748 | 0.624 | **0.680** | `+0.014` | 1,502 | Rejection class. Precision rose +3.0% (74.8% vs 71.8% in v1) after restoring valid dialogue lines. |
| `lore` | 0.513 | 0.786 | **0.621** | `+0.028` | 126 | Strong gain in both precision (+2.3%) and recall (+3.6%). |
| `farewell` | 0.512 | 0.671 | **0.581** | `+0.020` | 158 | Improved precision (+2.5%) and recall (+0.8%) on parting phrases. |
| `greeting` | 0.495 | 0.614 | **0.548** | `-0.038` | 88 | Borderline salutations bundled with questions/other remain challenging. |
| `trade` | 0.348 | 0.561 | **0.430** | `+0.012` | 57 | **Critical minority**: recall rose +2.8% despite small support (57 rows). |
| `quest` | 0.337 | 0.482 | **0.397** | `+0.035` | 193 | **Largest minority F1 gain (+0.035)**: precision rose +5.5% (from 28.2% to 33.7%) after Wave 2 audit. |
| `threat` | 0.297 | 0.368 | **0.329** | `+0.006` | 133 | **Lowest performer**: precision improved +1.9% (from 27.8% to 29.7%), though subtle threats remain hard. |
| **Macro Average** | **0.519** | **0.641** | **0.567** | **`+0.011`** | **4,959** | Balanced unweighted metric across all 9 categories. |
| **Weighted Average** | **0.709** | **0.689** | **0.695** | **`+0.022`** | **4,959** | Strong overall accuracy (68.9%, +2.5% vs v1) across dominant dialogue classes. |

#### OOF Non-Drop Confidence Thresholding (`audit.py`)
| Threshold (`thr`) | Non-Drop Predictions | Non-Drop Precision | Intent Macro-F1 |
| :---: | :---: | :---: | :---: |
| `0.0` (argmax) | 3,706 | 0.669 | **0.567** |
| **`0.4` (optimal F1)** | **3,077** | **0.717** | **0.578** |
| `0.5` | 2,376 | 0.769 | 0.575 |
| `0.6` | 1,652 | 0.826 | 0.546 |
| `0.7` | 997 | 0.870 | 0.495 |
| `0.8` | 449 | 0.891 | 0.423 |
| `0.9` | 159 | 0.950 | 0.304 |

### 3.2 Sentiment Classification — 5-Fold OOF (`3,457` non-drop rows)

Evaluated across all `3,457` active non-drop lines (`+43` valid sentiment rows recovered compared to `v1`, with zero missing sentiment labels on non-drop rows).

| Class | Precision | Recall | F1-Score (v2) | F1 Delta vs. v1 | Support (Count) | Assessment & Impact |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `neutral` | 0.859 | 0.921 | **0.889** | `+0.016` | 2,425 | Dominant baseline tone. Improved both precision (+0.9%) and recall (+2.3%). |
| `aggressive` | 0.744 | 0.607 | **0.669** | `+0.022` | 598 | Precision jumped +4.1% (from 70.3% to 74.4%) after correcting over-labeled aggressive lines to `neutral`. |
| `friendly` | 0.683 | 0.581 | **0.628** | `+0.018` | 434 | Precision jumped +3.9% (from 64.4% to 68.3%) after resolving friendly/neutral ambiguities. |
| **Macro Average** | **0.762** | **0.703** | **0.728** | **`+0.018`** | **3,457** | Substantial improvement across all 3 emotional tones (+1.8 F1 points vs v1). |
| **Weighted Average** | **0.817** | **0.824** | **0.818** | **`+0.018`** | **3,457** | 82.4% overall sentiment agreement (+1.9% accuracy vs v1). |

---

## 4. Holdout Test Set & 305k Unlabeled Corpus Inference (`predict.py`)

### 4.1 Independent Holdout Test (`test_clean.csv`, `1,000` rows)
Note: Holdout test labels have **not** been manually audited via Cleanlab, so these metrics represent a conservative lower bound against noisy ground-truth test labels.
* **Holdout Intent Macro-F1:** **`0.568`** (95% bootstrap confidence interval: **`0.509 – 0.619`**), Accuracy: **`67.3%`**, Weighted F1: **`0.676`**.
  * Per-class Holdout F1: `gratitude` (**`0.815`**), `other` (**`0.747`**), `drop` (**`0.645`**), `farewell` (**`0.632`**), `lore` (**`0.567`**), `trade` (**`0.500`**), `threat` (**`0.444`**), `greeting` (**`0.410`**), `quest` (**`0.349`**).
* **Holdout Sentiment Macro-F1 (on `686` non-drop rows):** **`0.744`**, Accuracy: **`82.2%`**, Weighted F1: **`0.815`** (`neutral`: `0.881` F1, `aggressive`: `0.681` F1, `friendly`: `0.671` F1).

### 4.2 Unlabeled 305k Corpus (`unl_pred.csv`, `305,962` rows)
Predicted class distribution on the 305k unlabeled dataset closely mirrors the labeled holdout distribution:

| Intent Class | 305k Predicted Share (`pred_300k`) | Holdout Labeled Share (`labeled`) |
| :--- | :---: | :---: |
| `other` | **52.5%** | 52.1% |
| `drop` | **26.5%** | 31.4% |
| `quest` | **4.9%** | 3.5% |
| `farewell` | **4.2%** | 3.2% |
| `lore` | **3.4%** | 2.7% |
| `threat` | **3.3%** | 2.7% |
| `greeting` | **1.9%** | 1.8% |
| `trade` | **1.8%** | 1.3% |
| `gratitude` | **1.7%** | 1.3% |

* **`needs_review` Flag (`thr = 0.6`):** `190,739` rows (**`62.3%`** of `305,962`; leaving `115,223` high-confidence rows with `needs_review == False`). Because `train.py` uses inverse-square-root class weighting and `label_smoothing = 0.1` across 9 intent classes, raw maximum softmax probabilities on `other`/`drop` are softer (typically `0.40 – 0.60`), making `thr = 0.4` the optimal F1 operating point (`0.578` Macro-F1 on OOF) while `thr = 0.6` serves as a high-precision filter (`82.6%` non-drop precision).

---

## 5. Wave 2 Audit Analysis & Wave 3 Candidates

1. **Cumulative Gold Preservation (`prepare.py`):**
   * `prepare.py` loads existing `gold.csv` records first, preserves verified entries against stale Wave 1 `notebooks/audit_*.csv` files, and merges Wave 2+ audit files (`model/audit2_*.csv` and future `audit{N}_*.csv`) in wave order.
   * Full support for cross-task fixes (`fix_sent` in `audit*_intent.csv` and `fix_intent` in `audit*_sent.csv`): `"ok"` preserves the original label, explicit labels override the label, and any row resolving to `gold_intent == "drop"` automatically enforces `gold_sent = "none"`.
2. **Wave 2 Audit Error Rates (`audit2_intent.csv` & `audit2_sent.csv`):**
   * **Intent Audit (`300` rows in `audit2_intent.csv`):** `160` confirmed matching original intent (53.3%), **`140` errors fixed (46.7% true error rate)** — down from 59.0% in Wave 1.
   * **Sentiment Audit (`200` rows in `audit2_sent.csv`):** `135` confirmed matching original sentiment (67.5%), **`65` sentiment errors fixed (32.5% true error rate)** — down from 43.0% in Wave 1 (plus `30` secondary intent errors fixed via `fix_intent`).
3. **Regenerated Wave 3 Residual Error Candidates (`audit3_intent.csv` & `audit3_sent.csv`):**
   * Rebuilt from the retrained v2 OOF probability matrices (`oof_xlmr_int.npy`, `oof_xlmr_sent.npy`) excluding the `683` verified intents (`seen_int`) and `684` verified sentiments (`seen_sent`).
   * `audit3_intent.csv` (`300` rows): median `p_given` is **`0.095`** (range `0.007 – 0.136`).
   * `audit3_sent.csv` (`185` rows — Cleanlab exhausted all remaining unverified sentiment issues under `200`): median `p_given` is **`0.196`** (range `0.024 – 0.455`), confirming that almost all severe sentiment annotation errors have been resolved.
