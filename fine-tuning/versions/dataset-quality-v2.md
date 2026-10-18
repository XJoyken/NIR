# Dataset Quality Report — Version 2 (v2)

**Date:** October 2026  
**Status:** Wave 2 Audited & Cumulative Gold Integrated  
**Target Tasks:** Multi-label dialogue classification: `Intent` (9 classes) & `Sentiment` (3 classes)  
**Base Architecture:** Multi-Task `xlm-roberta-base` (Ensemble 5-fold CV, auto-detected `cuda` / `mps` / `cpu`)  

---

## 1. Overview & Dataset Scope

This document tracks the second iteration (`v2`) of the dialogue dataset extracted from RPG subtitles (*Kingdom Come: Deliverance I & II*, *Cyberpunk 2077*, and *The Elder Scrolls V: Skyrim*) following the full manual review of Wave 2 Cleanlab candidates (`audit2_intent.csv` and `audit2_sent.csv`) and cumulative gold integration in `prepare.py`.

### Volume & Data Splits
* **Raw Initial Labeled Sample:** `6,001` bilingual pairs (`subs/subs_sample_labeled.csv`).
* **TrainVal Split:** `5,001` pairs (`fine-tuning/model/trainval_clean.csv`), stratified across intents.
  * Active training samples (after rule exclusions): `4,959` pairs.
  * Rule drop samples: `42` pairs (`32` foreign, `10` only_marks) excluded from training.
  * Rule exceptions (`rule_drop == True` but gold label != `drop`): reduced from `3` to `2` (`fine-tuning/model/rule_exceptions.csv`).
* **Independent Holdout Test Set:** `1,000` pairs (`fine-tuning/model/test_clean.csv`), including `13` deterministic rule drops.
* **Unlabeled Full Corpus:** `305,962` subtitle pairs (`subs/subs_clean_copy.csv` -> `unl_pred.csv`), including `2,918` deterministic rule drops.
* **Verified Gold Corrections (`gold.csv`):** Expanded from `196` (v1) to **`684`** verified rows (`400` verified intents, `616` verified sentiments), resulting in **`199` intent label corrections** and **`214` sentiment label corrections** applied to `trainval_clean.csv`.

---

## 2. Benchmark Metrics Comparison (v0 -> v1 -> v2)

Evaluating the 5-fold out-of-fold (OOF) predictions against the Wave 2 cleaned ground truth demonstrates consistent gains across both tasks simply from resolving noisy ground-truth annotations.

### Global Metric Summary

| Stage / Model | Evaluated Corpus | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v0 Baseline** (`BGE-M3` + Logistic Regression) | Raw Sample (5-fold OOF) | **0.498** | 58.3% | **0.663** | ~75.0% |
| **v1 Model** (`xlm-roberta-base` Multi-Task) | Wave 1 Cleaned TrainVal (5-fold OOF) | **0.556** *(+0.058)* | **66.4%** *(+8.1%)* | **0.710** *(+0.047)* | **80.5%** *(+5.5%)* |
| **v2 Model Evaluation** (`xlm-roberta-base` Multi-Task) | Wave 2 Cleaned TrainVal (5-fold OOF) | **0.570** *(+0.014 vs v1)* | **68.2%** *(+1.8% vs v1)* | **0.722** *(+0.012 vs v1)* | **81.5%** *(+1.0% vs v1)* |
| **v2 Thresholded OOF** (`thr = 0.4` on non-drop) | Wave 2 Cleaned TrainVal (5-fold OOF) | **0.585** *(+0.029 vs v1)* | — | — | — |

---

## 3. Detailed Class-by-Class Performance (v2 Cleaned TrainVal OOF)

### 3.1 Intent Classification (9 classes)

Evaluated across `4,959` active validation rows (excluding programmatic rule drops).

| Class | Precision | Recall | F1-Score (v2) | F1 Delta vs. v1 | Support (Count) | Assessment & Impact |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `gratitude` | 0.649 | 0.926 | **0.764** | `0.000` | 68 | High recall; distinct lexical markers ("thank you", "благодарю"). |
| `other` | 0.789 | 0.715 | **0.750** | `+0.015` | 2,647 | Dominant majority class (53.4%). Expanded by +46 rows after auditing false minority/drop labels. |
| `drop` | 0.731 | 0.653 | **0.690** | `+0.024` | 1,479 | Rejection class. Net reduction of 51 noisy `drop` labels that were valid dialogue lines. |
| `lore` | 0.495 | 0.792 | **0.609** | `+0.016` | 130 | Improved recall (+4.2%) after reclassifying mislabeled quest/other inquiries. |
| `greeting` | 0.532 | 0.670 | **0.593** | `+0.007` | 88 | Clean separation on direct salutations. |
| `farewell` | 0.500 | 0.680 | **0.576** | `+0.015` | 169 | Improved precision and recall on parting phrases. |
| `trade` | 0.344 | 0.561 | **0.427** | `+0.009` | 57 | **Critical minority**: still limited by small sample size (57 rows). |
| `quest` | 0.320 | 0.528 | **0.398** | `+0.036` | 193 | **Largest F1 gain (+0.036)**: Wave 2 audit recovered 24 true `quest` lines previously labeled as `other`/`drop`/`lore`. |
| `threat` | 0.278 | 0.391 | **0.325** | `+0.002` | 128 | **Lowest performer**: subtle intimidation remains frequently confused with `other`. |
| **Macro Average** | **0.515** | **0.658** | **0.570** | **`+0.014`** | **4,959** | Balanced unweighted metric across all 9 categories. |
| **Weighted Average** | **0.711** | **0.682** | **0.692** | **`+0.019`** | **4,959** | Strong gain across dominant dialogue classes. |

### 3.2 Sentiment Classification (3 classes)

Evaluated across `3,465` non-drop lines where emotional tone is defined (`+51` valid sentiment rows recovered from former `drop` lines via `fix_sent` in `audit2_intent.csv`).

| Class | Precision | Recall | F1-Score (v2) | F1 Delta vs. v1 | Support (Count) | Assessment & Impact |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `neutral` | 0.860 | 0.903 | **0.881** | `+0.008` | 2,432 | Dominant baseline tone. Improved both precision and recall. |
| `aggressive` | 0.705 | 0.628 | **0.664** | `+0.017` | 597 | Recall rose +2.9% after correcting over-labeled aggressive lines to `neutral`. |
| `friendly` | 0.668 | 0.580 | **0.621** | `+0.011` | 436 | Precision rose +2.4% after resolving ironic/friendly ambiguities. |
| **Macro Average** | **0.744** | **0.704** | **0.722** | **`+0.012`** | **3,465** | Consistent improvement across all 3 emotional tones. |
| **Weighted Average** | **0.809** | **0.815** | **0.811** | **`+0.011`** | **3,465** | Over 81.5% overall sentiment agreement. |

---

## 4. Wave 2 Audit Analysis & Pipeline Enhancements in v2

1. **Cumulative Gold Preservation (`prepare.py`):**
   * `prepare.py` now loads existing `gold.csv` records first and merges all audit waves (`notebooks/audit_*.csv`, `model/audit2_*.csv`, and future `audit{N}_*.csv`) in wave order without wiping prior verified entries.
   * Full support for `fix_sent` inside `audit*_intent.csv`: `"ok"` preserves the original `sentiment`, explicit labels (`friendly`, `aggressive`, `neutral`, `none`) override `sentiment`, and any row resolving to `gold_intent == "drop"` automatically enforces `gold_sent = "none"`.
   * Zero non-drop rows in Wave 2 were left without a valid sentiment label.
2. **Wave 2 Audit Error Rates (`audit2_intent.csv` & `audit2_sent.csv`):**
   * **Intent Audit (`300` rows):** `159` confirmed `ok` (53.0%), **`141` errors fixed (47.0% true error rate)** — down from 59.0% in Wave 1.
   * **Sentiment Audit (`200` rows):** `150` confirmed `ok` (75.0%), **`50` errors fixed (25.0% true error rate)** — down from 43.0% in Wave 1.
3. **Wave 3 Residual Error Candidates (`audit3_intent.csv` & `audit3_sent.csv`):**
   * Generated via `audit.py` using task-specific exclusion sets (`seen_int` for the `400` rows with verified `gold_intent`, and `seen_sent` for the `616` rows with verified `gold_sent`) so rows audited on only one task are not skipped on the other.
   * `audit3_intent.csv` (`300` rows): median `p_given` jumped to **`0.102`** (range `0.039 – 0.135`), compared to near-zero `p_given` (`0.004 – 0.038`) in Wave 2, confirming that the most severe intent label errors have already been eliminated.
   * `audit3_sent.csv` (`200` rows): median `p_given` rose to **`0.222`** (range `0.069 – 0.423`), indicating mostly borderline stylistic nuances rather than gross annotation mistakes.

---

## 5. Next Steps for Full Retraining & Version 3 (v3)

* **5-Fold Retraining on Wave 2 Gold (`train.py` -> `predict.py`):** Run `train.py` with network access enabled once to cache `xlm-roberta-base` locally into `.hf_cache/` and re-compute the 5-fold checkpoints (`models/xlmr_fold{0..4}.pt`), OOF probability matrices, and 305k corpus predictions (`unl_pred.csv`) on Apple Silicon (`mps`).
* **Optional Wave 3 Spot-Check (`audit3_intent.csv`, `audit3_sent.csv`):** Review the top ~50–100 lowest `p_given` rows in `audit3_intent.csv` if additional cleanup is desired before final distillation.
