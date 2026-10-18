# Dataset Quality Report — Version 1 (v1)

**Date:** October 2026  
**Status:** Baseline Cleaned & Validated  
**Target Tasks:** Multi-label dialogue classification: `Intent` (9 classes) & `Sentiment` (3 classes)  
**Base Architecture:** Multi-Task `xlm-roberta-base` (Ensemble 5-fold CV)  

---

## 1. Overview & Dataset Scope

This document tracks the initial cleaned baseline (`v1`) of the dialogue dataset extracted from RPG subtitles (*Kingdom Come: Deliverance I & II*, *Cyberpunk 2077*, and *The Elder Scrolls V: Skyrim*).

### Volume & Data Splits
* **Raw Initial Labeled Sample:** `6,001` bilingual pairs (`subs/subs_sample_labeled.csv`).
* **TrainVal Split:** `5,001` pairs (`fine-tuning/model/trainval_clean.csv`), stratified across intents.
  * Active training samples (after rule exclusions): `4,959` pairs.
  * Rule drop samples: `42` pairs excluded from training.
* **Independent Holdout Test Set:** `1,000` pairs (`fine-tuning/model/test_clean.csv`).
* **Unlabeled Full Corpus:** `305,962` subtitle pairs (`subs/subs_clean_copy.csv` -> `unl_pred.csv`).
* **Verified Gold Corrections:** `196` manually audited and resolved rows (`fine-tuning/model/gold.csv`).

---

## 2. Benchmark Metrics Comparison (v0 Raw Baseline vs. v1 Cleaned)

Before cleaning, the raw annotations suffered from severe label noise (~59% error rate in suspicious samples discovered via Cleanlab). Below is the benchmark progression from raw feature embeddings to the fine-tuned RoBERTa model on cleaned data.

### Global Metric Summary

| Stage / Model | Evaluated Corpus | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v0 Baseline** (`BGE-M3` + Logistic Regression) | Raw Sample (5-fold OOF) | **0.498** | 58.3% | **0.663** | ~75.0% |
| **v1 Model** (`xlm-roberta-base` Multi-Task) | Cleaned TrainVal (5-fold OOF) | **0.556** *(+0.058)* | **66.4%** *(+8.1%)* | **0.710** *(+0.047)* | **80.5%** *(+5.5%)* |
| **v1 Pseudo-Label Baseline** (TF-IDF on `unl_pred.csv`) | 305k Corpus (Holdout 20%) | **0.646** | — | **0.710** | — |

---

## 3. Detailed Class-by-Class Performance (v1 XLM-RoBERTa OOF)

### 3.1 Intent Classification (9 classes)

Evaluated across `4,959` active validation rows (excluding programmatic rule drops).

| Class | Precision | Recall | F1-Score | Support (Count) | Assessment & Impact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gratitude` | 0.649 | 0.926 | **0.764** | 68 | High recall; distinct lexical markers ("thank you", "благодарю"). |
| `other` | 0.765 | 0.706 | **0.735** | 2,601 | Dominant majority class (52.4%). Good stability, occasional confusion with `lore`. |
| `drop` | 0.718 | 0.620 | **0.666** | 1,530 | Rejection class (gibberish, NPC speech, stage directions). Reliable filter. |
| `lore` | 0.490 | 0.750 | **0.593** | 136 | Moderate precision; model often confuses general world questions with `other`. |
| `greeting` | 0.523 | 0.667 | **0.586** | 87 | Good separation on explicit greetings; lower when greeting is bundled with trade. |
| `farewell` | 0.487 | 0.663 | **0.561** | 169 | Stable detection of parting phrases. |
| `trade` | 0.344 | 0.533 | **0.418** | 60 | **Critical minority**: severely underrepresented; confused with quest rewards. |
| `quest` | 0.282 | 0.506 | **0.362** | 178 | **High false positive rate**: low precision (28.2%) pulls down Macro-F1. |
| `threat` | 0.278 | 0.385 | **0.323** | 130 | **Lowest performer**: nuanced aggressive cues are frequently missed or classified as `other`. |
| **Macro Average** | **0.504** | **0.640** | **0.556** | **4,959** | Balanced unweighted metric across all 9 categories. |
| **Weighted Average** | **0.693** | **0.664** | **0.673** | **4,959** | Reflects high performance on majority classes (`other`, `drop`). |

### 3.2 Sentiment Classification (3 classes)

Evaluated across `3,414` non-drop lines where emotional tone is defined.

| Class | Precision | Recall | F1-Score | Support (Count) | Assessment & Impact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `neutral` | 0.850 | 0.898 | **0.873** | 2,377 | Dominant baseline tone. Reliable identification. |
| `aggressive` | 0.703 | 0.599 | **0.647** | 616 | Good precision; misses subtle sarcasm and cold threats. |
| `friendly` | 0.644 | 0.580 | **0.610** | 421 | Polite markers and compliments detected adequately. |
| **Macro Average** | **0.732** | **0.692** | **0.710** | **3,414** | Robust multi-class tone benchmark. |
| **Weighted Average** | **0.798** | **0.805** | **0.800** | **3,414** | Strong overall sentence-level sentiment performance. |

---

## 4. Dataset Hygiene & Cleansing Actions Applied in v1

1. **Deterministic Rule Drops (`common.py` / `prepare.py`):**
   * `only_marks`: Removed lines containing purely markup tags or empty punctuation (`512` in unlabeled corpus).
   * `lang_tag`: Removed internal engine language tags such as `[ru_RU]` or `[en_US]` (`35` instances).
   * `service`: Removed developer placeholder text (`please ignore`, `placeholder`, `do not translate`, `TBD`) (`3` instances).
   * `foreign`: Identified non-English/Russian text via FastText language detection (`lid.176.bin`, confidence > 0.8, `2,368` instances).
2. **First Audit Wave (`audit_intent.csv`, `audit_sent.csv`):**
   * `196` conflicting lines resolved into `gold.csv`.
   * True error rate discovered in audit sample: **59%** in intent annotations, **43%** in sentiment annotations.
   * Confirmed that automated model-assisted audit is drastically superior to manual ad-hoc corrections.

---

## 5. Current Bottlenecks & Impact on Downstream Models

1. **Extreme Class Imbalance:**
   * `trade` (60), `greeting` (87), and `gratitude` (68) constitute <2% of the training sample each, compared to `other` (2,601) and `drop` (1,530).
   * Result: The classifier has weak feature separation for minority mechanics, causing low precision on downstream game actions.
2. **High Uncertainty in 300k Unlabeled Data (`unl_pred.csv`):**
   * `134,495` rows (**44.0%**) currently have `needs_review == True` (prediction confidence < 0.6 or ambiguous sentiment).
   * Training an offline Bi-LSTM / FastText router on unfiltered pseudo-labels at this stage carries notable label noise.
3. **Pending Wave 2 Audits:**
   * `audit2_intent.csv` (`300` candidate errors) and `audit2_sent.csv` (`200` candidate errors) generated by Cleanlab remain unreviewed.

---

## 6. Targets for Version 2 (v2)

* **Intent Macro-F1 Target:** `>= 0.650` (increase of +0.094).
* **Minority Class Boost:** Raise `threat`, `quest`, and `trade` F1 scores above `0.550`.
* **Confidence Threshold Reduction:** Reduce `needs_review` percentage in `unl_pred.csv` from `44.0%` down to `< 25.0%`.
* **Gold Verification Volume:** Expand `gold.csv` from `196` to `>= 700` verified records via Wave 2 audit and LLM-assisted arbitration.
