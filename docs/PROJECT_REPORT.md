# NIR: Bilingual Multi-Task Intent & Sentiment Routing with Conditional Diffusion Planning for Autonomous Game NPCs

**Academic NLP Project Report (`v5` Defense Release)**  
**Author:** Solo Project (`XJoyken/NIR`)  
**Date:** November 2026

---

## Abstract

Interactive video games predominantly constrain player-to-NPC communication to static dialogue trees because general-purpose Large Language Models (LLMs) exceed local frame-time (< 10 ms) and consumer RAM budgets on offline gaming hardware. We present **NIR (NPC Intent Router)**, an end-to-end real-time bilingual (Russian and English) NLP system that maps free-form spoken or typed player dialogue to structured tactical NPC actions. Our core NLP contribution is a compact multi-task Transformer (`v5`) fine-tuned jointly on **8 gameplay intents** and **3 sentiment classes** using class-weighted **Focal Loss ($\gamma = 2.0$)** over `cointegrated/rubert-tiny2` (RU, 29.26M params) and `sentence-transformers/all-MiniLM-L6-v2` (EN, 22.79M params), paired with a 2-tier out-of-distribution (OOD) rejection gate and dynamic INT8 ONNX quantization. Crucially, we audit and eliminate cross-split duplicate leakage from legacy splits, enforcing a strict **70% / 15% / 15%** punctuation-grouped split with **0.00% overlap**. On the untouched Held-Out Test split (`n = 15,484` EN; `n = 15,233` RU), our INT8 ONNX Transformer achieves **`0.9241` Intent Macro-F1** (`96.11%` Acc, `0.9968` OvR ROC-AUC, `0.9735` PR-AUC, `1.78 ms` p50 CPU) on English—outperforming TF-IDF + Logistic Regression by **`+8.63 pp`** and calibrated LinearSVC by **`+4.63 pp`**—and **`0.8594` Intent Macro-F1** (`0.8347` Sentiment Macro-F1, `0.9920` ROC-AUC, `0.9309` PR-AUC, `0.59 ms` p50 CPU, `3.99×` smaller than FP32) on Russian, with tight 3-seed stability (`std ≤ 0.0029`). Downstream, a 116K-parameter **Decision Diffuser Model (DDM)** converts NLU outputs and 10-d game state into 4-step NPC tactical plans with **`100.0%` Action Validity Rate** in `2.96 ms` CPU, deployed natively inside Unreal Engine 5.8 and a FastAPI Web Sandbox.

---

## 1. Problem Statement & Objectives

### 1.1 Motivation
Players increasingly expect natural, unscripted interaction with game characters. Cloud or local 7B+ LLMs introduce 300–2,000 ms latency, require 4–16 GB VRAM/RAM, suffer from hallucinations, and cannot deterministically respect game physics constraints (e.g., an unarmed civilian drawing a sword or attacking inside a guarded safe zone).

### 1.2 Formal Task Definition
Given a raw player utterance $x$ in language $\ell \in \{\text{ru}, \text{en}\}$:
1. **Multi-Task Classification:** Jointly predict:
   - Intent $y_I \in \{\text{farewell}, \text{gratitude}, \text{greeting}, \text{lore}, \text{other}, \text{quest}, \text{threat}, \text{trade}\}$ ($K_I = 8$)
   - Sentiment $y_S \in \{\text{aggressive}, \text{friendly}, \text{neutral}\}$ ($K_S = 3$)
2. **Selective OOD Rejection:** Reject non-speech keyboard noise, engine tags, and low-confidence ambiguous inputs as `DROP` rather than triggering erratic NPC behavior.
3. **Real-Time Deployment Constraints:** Single-utterance CPU latency $< 5\text{ ms}$, total offline footprint $< 30\text{ MB}$ per language, zero internet dependency, and seamless downstream conditioning of a 4-step NPC action planner.

### 1.3 Why Macro-F1 and PR-AUC Are Primary Metrics
In natural RPG dialogue, `~75.7%` of utterances belong to general conversational `other`, whereas gameplay-critical intents such as `greeting` (`2.0%`), `trade` (`2.3%`), and `threat` (`2.8%`) are up to 37× rarer. A trivial majority-class baseline achieves **`75.74%` Accuracy** while failing completely on every actionable intent (`0.1077` Macro-F1). Therefore, **Macro-F1** and **One-vs-Rest PR-AUC** govern model selection and evaluation, complemented by Accuracy, ROC-AUC, 95% Bootstrap CIs, ECE, and CPU latency/footprint.

---

## 2. Related Work & Baseline Rationale

Short-utterance intent detection and joint intent/slot or intent/sentiment modeling trace back to character/word n-gram linear models (TF-IDF + Logistic Regression / Linear SVM) and recurrent encoders (Bi-LSTM / Bi-GRU + Attention), later superseded by compact pretrained Transformers such as MiniLM (Wang et al., 2020) and distilled multilingual/Russian BERT variants (`rubert-tiny2`, Dale 2021). Focal Loss (Lin et al., 2017) down-weights easy majority-class examples to improve recall on rare classes under severe class imbalance. For downstream sequential behavior synthesis, Decision Diffuser (Ajay et al., 2023) formulates conditional trajectory planning as iterative denoising with Classifier-Free Guidance (CFG), accelerated via DDIM (Song et al., 2021).

To establish rigorous, apples-to-apples evidence on the **exact same clean Held-Out Test split**, we compare our proposed compact Multi-Task Transformer against three progressively stronger baselines:
1. **Dummy Classifier (`most_frequent`):** Quantifies class-imbalance inflation in Accuracy.
2. **TF-IDF (`char_wb 2–5`, 120K features) + Logistic Regression:** Strong subword-level linear baseline resilient to Slavic morphology and typos.
3. **TF-IDF (`word 1–2` + `char_wb 2–5`, 140K features) + Calibrated `LinearSVC`:** High-capacity sparse SVM baseline with Platt probability calibration (`cv=3`)—often highly competitive on short lexical intent classification.

---

## 3. Dataset, Splitting Strategy & Leakage Audit

Full schema, provenance, and class definitions are documented in [DATASET_CARD.md](DATASET_CARD.md).

### 3.1 Corpus Composition
We merge three bilingual sources (`105,089` valid rows before deduplication):
- **`code/gold-ds.csv` (`103,494` rows):** Parallel EN/RU RPG subtitle lines (`gold_ds`), with rule-based noise remediation on Russian homonym `"пока"` (`22` aggressive expulsion rows relabeled to `other`/`aggressive`; `59` temporal conjunction rows relabeled to `other`).
- **`data/adversarial_hard_cases.csv` (`995` rows):** Curated hard negatives targeting sarcasm, typos, and polite-word threats.
- **`data/voice_colloquial_cases.csv` (`600` rows):** Short ASR-style spoken phrases (farewell vs. `"пока"` conjunction contrasts, pursuit/chase commands, robbery threats).
- **External Zero-Overlap Holdout (`fine-tuning/model/test_clean.csv`):** Independent human-audited evaluation corpus (`1,000` raw → `686` non-drop → `676` RU / `680` EN rows with `0` overlap against Train).

### 3.2 Eliminating Data Leakage (Audit & Remediation)
Auditing the earlier prototype split (`gold-ds-v5.csv`) uncovered **8.18% RU (`1,422 / 17,379`)** and **5.86% EN (`1,018 / 17,379`)** exact text leakage between train and validation caused by pre-existing duplicates and applying `×3`/`×4` oversampling prior to splitting, plus reporting metrics on the same validation set used for epoch selection.

In [code/prepare_defense_splits.py](../code/prepare_defense_splits.py) (`seed = 42`), we eliminate leakage completely:
1. **Exact Normalized Deduplication BEFORE Splitting** (priority `voice_colloquial > adversarial > gold_ds`), removing `2,179` RU and `266` EN exact duplicates.
2. **Punctuation-Group Splitting:** Group all texts by punctuation-stripped lowercase alphanumeric keys (`101,549` RU groups; `103,226` EN groups) so punctuation variants (e.g., `"Пока"` vs. `"Пока!"`) cannot span across splits.
3. **Stratified 70% / 15% / 15% Split** on joint `(intent, sentiment)` into **Train**, **Validation**, and **Held-Out Test**. Validation (`15,232` RU / `15,484` EN) and Test (`15,233` RU / `15,484` EN) keep strictly 1 canonical row per group and receive **zero oversampling**.
4. **Train-Only Rebalancing:** Inside Train only, `gold_ds` `other` is downsampled by `28%`, `adversarial` is oversampled `×3`, and `voice_colloquial` is oversampled `×4` → final Train size `59,550` (RU) and `60,660` (EN).

Automated assertions confirm **`0` raw, `0` normalized, and `0` alphanumeric overlap** across every split pair (`Train∩Val`, `Train∩Test`, `Val∩Test`). A 2,000-sample char-ngram TF-IDF cosine audit (`>= 0.95`) measures a low **`1.000%` (RU)** and **`0.850%` (EN)** near-duplicate rate (short common phrases differing by one word).

![Class Distribution Across Leak-Free 3-Way Splits](../results/plots/01_class_distribution.png)

---

## 4. Preprocessing & Tokenization Pipeline

All inputs pass through a deterministic typographic normalizer (`TYPO_REPLACEMENTS`: ellipsis, typographic dashes, curved quotes, diacritics) followed by Rust `tokenizers` WordPiece encoding truncated to `max_length = 64` (`83,828`-token vocab for `rubert-tiny2`; `30,522`-token vocab for `all-MiniLM-L6-v2`). Subword tokenization yields **`0.00%` `[UNK]` rate** across both Held-Out Test sets (`0 / 15,233` RU; `0 / 15,484` EN), eliminating the out-of-vocabulary failures observed in earlier word-level Bi-GRU models (`v1–v2`).

At runtime, a **Tier-1 Technical Pre-Gate** (`< 0.05 ms`) filters empty strings, pure digits/punctuation, engine template tags (`<script>`, `{{var}}`), consonant-only keyboard mashing, and inputs lacking any lexical anchor (within Levenshtein distance $\le 1$) before invoking neural inference.

---

## 5. Architecture & Training Methodology

### 5.1 Multi-Task Compact Transformer (`MultiHeadTransformer`)
Both languages share one encoder feeding two lightweight MLP heads (`H → 128 → 8` Intent; `H → 64 → 3` Sentiment, `ReLU`, `Dropout = 0.2`):
- **RU (`cointegrated/rubert-tiny2`):** 3 layers, 12 heads, `H = 312`, **`29,255,091` params** (all trainable), **`[CLS]` pooling** (aligned with BERT NSP/CLS pretraining).
- **EN (`sentence-transformers/all-MiniLM-L6-v2`):** 6 layers, 12 heads, `H = 384`, **`22,788,363` params** (all trainable), **attention-masked mean pooling** (aligned with Sentence-Transformers contrastive pretraining).

### 5.2 Loss Function, Optimization & Quantization
- **Joint Focal Loss ($\gamma = 2.0$):** $\mathcal{L} = \mathcal{L}_{\text{focal}}(I; w_I) + \mathcal{L}_{\text{focal}}(S; w_S)$, where $w_c \propto (N / (K \cdot N_c))^{0.30}$ is clipped (`[0.4, 2.5]` Intent; `[0.5, 2.0]` Sentiment) and normalized to unit mean.
- **Optimizer & Schedule:** `AdamW` (`weight_decay = 0.01`) with differential LRs (`5e-5` encoder, `5e-4` heads), `10%` linear warmup + linear decay to `5%`, `batch_size = 128`, `epochs = 6`, gradient norm clipping `1.0`, CUDA FP16 mixed precision, Early Stopping (`patience = 3`).
- **Checkpoint Selection Rule:** Best epoch maximizes `0.65 * val_intent_macro_f1 + 0.35 * val_sent_macro_f1` strictly on Validation. The untouched Held-Out Test split is evaluated **once** after checkpoint restoration.
- **Production Deployment:** Exported to FP32 ONNX (verified numerical parity `max|PyTorch - ONNX| <= 1e-4`), then dynamically quantized to **INT8 ONNX** (`QuantType.QInt8`).

### 5.3 Downstream Decision Diffuser Model (DDM)
To close the loop from NLP to autonomous game behavior, `TrajectoryDiffusionNet` (`115,984` params, 3 residual 1D-CNN blocks, `hidden_dim = 64`) denoises 4-step × 16-action trajectories conditioned on $c \in \mathbb{R}^{21}$ (`8` intent + `3` sentiment + `10` game state scalars) with `10%` condition dropout for Classifier-Free Guidance (`cfg_scale = 1.5`). Unrolling `6` DDIM steps into a single INT8 ONNX graph (`0.569 MB`) enables `2.96 ms` CPU planning, guarded by deterministic physical masks (`TransitionValidator`).

---

## 6. Experimental Setup, Learning Curves & Multi-Seed Stability

### 6.1 Hardware & Reproducibility
All final training and benchmark runs executed on an **NVIDIA GeForce RTX 3080 (10.0 GB VRAM)** (`Windows 11`, Python `3.12.10`, `torch 2.6.0+cu124`, `transformers 5.18.0`, `scikit-learn 1.9.1`, `onnxruntime 1.31.1`) using [configs/nlu_v5_defense.json](../configs/nlu_v5_defense.json) across **3 random seeds (`42, 123, 2026`)** (total 6-run wall time `668.5 s`; `67.4 s/run` RU at `989.2 MB` peak VRAM, `89.1 s/run` EN at `1,233.3 MB` peak VRAM).

### 6.2 Learning Curves (Primary Seed `42`)

| Epoch | RU Train Loss | RU Val Loss | RU Val Int F1 | RU Val Sent F1 | EN Train Loss | EN Val Loss | EN Val Int F1 | EN Val Sent F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.7405 | 0.2757 | 0.8051 | 0.8036 | 0.6185 | 0.1843 | 0.8439 | 0.8610 |
| 2 | 0.2664 | 0.2326 | 0.8493 | 0.8224 | 0.1536 | 0.1423 | 0.8871 | 0.8738 |
| 3 | 0.1915 | 0.2225 | 0.8429 | 0.8257 | 0.0999 | **0.1338** | 0.9025 | 0.8875 |
| 4 | 0.1547 | 0.2218 | 0.8534 | 0.8314 | 0.0745 | 0.1409 | 0.9049 | 0.8889 |
| 5 | 0.1309 | **0.2213** | **0.8577\*** | 0.8315 | 0.0577 | 0.1447 | 0.9148 | 0.8858 |
| 6 | 0.1185 | 0.2231 | 0.8531 | 0.8327 | 0.0468 | 0.1454 | **0.9161\*** | **0.8920\*** |

*\*Selected checkpoints: Epoch 5 for RU (`val_loss = 0.2213`, `test_loss = 0.2193`); Epoch 6 for EN (`val_loss = 0.1454`, `test_loss = 0.1339`). Notice that RU val loss plateaus cleanly at Epoch 5 and slightly upticks at Epoch 6, validating our checkpoint selection rule; EN Focal loss rises mildly after Epoch 3 while Macro-F1 continues climbing steadily through Epoch 6 (classic Focal-loss confidence sharpening without boundary degradation).*

![RU Learning Curves](../results/plots/02_learning_curves_ru.png)

![EN Learning Curves](../results/plots/03_learning_curves_en.png)

### 6.3 Multi-Seed Variance (3 Independent Seeds: `42, 123, 2026`, Held-Out Test)

| Language | Backbone | Test Intent Macro-F1 (`mean ± std`) | Test Intent Acc (`mean ± std`) | Test Sent Macro-F1 (`mean ± std`) | Test Sent Acc (`mean ± std`) |
|---|---|---:|---:|---:|---:|
| **Russian (`RU`)** | `rubert-tiny2` | **0.8567 ± 0.0016** | **92.79% ± 0.08%** | **0.8360 ± 0.0028** | **89.36% ± 0.34%** |
| **English (`EN`)** | `all-MiniLM-L6-v2` | **0.9285 ± 0.0029** | **96.32% ± 0.14%** | **0.8959 ± 0.0005** | **93.25% ± 0.01%** |

Standard deviation across seeds is under `0.003` Macro-F1 on every head, demonstrating highly stable optimization.

---

## 7. Held-Out Test Evaluation & Baseline Comparison

All 5 models are evaluated strictly on the same untouched Held-Out Test split (`15,484` EN; `15,233` RU) with 1,000-resample 95% Bootstrap Confidence Intervals.

### 7.1 Unified Benchmark Tables

#### English (`EN`, Held-Out Test `n = 15,484`)

| Model | Intent Macro-F1 [95% CI] | Intent Acc | Sent Macro-F1 | Sent Acc | Intent ROC-AUC | Intent PR-AUC | Intent ECE | CPU p50 (ms) | CPU Thr (s/s) | Size (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (Most Frequent) | 0.1076 `[0.1071, 0.1081]` | 75.58% | 0.2826 | 73.59% | 0.5000 | 0.1250 | 0.2442 | 0.001 | — | 0.00 |
| TF-IDF (`char 2–5`) + LogReg | 0.8378 `[0.8279, 0.8484]` | 92.65% | 0.8090 | 88.73% | 0.9890 | 0.9071 | 0.0450 | 0.577 | 17,227 | 11.85 |
| TF-IDF (`word+char`) + LinearSVC | 0.8778 `[0.8693, 0.8865]` | 94.25% | 0.8350 | 90.11% | 0.9931 | 0.9350 | 0.0302 | 4.757 | 13,409 | 40.14 |
| **Transformer v5 FP32** | **0.9285** `[0.9222, 0.9345]` | **96.28%** | **0.8957** | **93.24%** | **0.9974** | **0.9776** | **0.0298** | 5.356 | 503 | 86.97 |
| **Transformer v5 INT8 ONNX** | **0.9241** `[0.9176, 0.9302]` | **96.11%** | **0.8894** | **92.99%** | **0.9968** | **0.9735** | 0.0336 | **1.776** | 257 | **21.90** |

#### Russian (`RU`, Held-Out Test `n = 15,233`)

| Model | Intent Macro-F1 [95% CI] | Intent Acc | Sent Macro-F1 | Sent Acc | Intent ROC-AUC | Intent PR-AUC | Intent ECE | CPU p50 (ms) | CPU Thr (s/s) | Size (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (Most Frequent) | 0.1077 `[0.1072, 0.1083]` | 75.74% | 0.2822 | 73.41% | 0.5000 | 0.1250 | 0.2426 | 0.001 | — | 0.00 |
| TF-IDF (`char 2–5`) + LogReg | 0.8234 `[0.8135, 0.8335]` | 92.33% | 0.8044 | 88.35% | 0.9868 | 0.8972 | 0.0461 | 0.577 | 16,733 | 14.45 |
| TF-IDF (`word+char`) + LinearSVC | 0.8546 `[0.8456, 0.8634]` | 93.34% | 0.8193 | 89.01% | 0.9878 | 0.9113 | 0.0272 | 4.854 | 13,157 | 40.94 |
| **Transformer v5 FP32** | **0.8570** `[0.8476, 0.8660]` | 92.75% | **0.8337** | 89.04% | **0.9921** | **0.9308** | 0.0672 | 2.095 | 2,103 | 111.62 |
| **Transformer v5 INT8 ONNX** | **0.8594** `[0.8501, 0.8682]` | **92.90%** | **0.8347** | **89.12%** | **0.9920** | **0.9309** | 0.0673 | **0.594** | 1,188 | **27.99** |

**Key Takeaways:**
- On **EN**, our 6-layer `all-MiniLM-L6-v2` decisively surpasses TF-IDF+LogReg by **`+9.07 pp` Intent Macro-F1** (`+8.67 pp` Sent F1) and strong calibrated LinearSVC by **`+5.07 pp` Intent Macro-F1** (`+6.07 pp` Sent F1) in FP32 (`+8.63 pp` / `+4.63 pp` in INT8), with completely non-overlapping 95% CIs.
- On **RU**, the ultra-compact 3-layer `rubert-tiny2` INT8 ONNX beats TF-IDF+LogReg by **`+3.60 pp` Intent F1** and **`+3.03 pp` Sent F1** (non-overlapping CIs). Against the heavy `40.94 MB` calibrated LinearSVC, Intent Macro-F1 is **statistically comparable** with overlapping 95% CIs (`0.8594 [0.8501, 0.8682]` vs `0.8546 [0.8456, 0.8634]`), and LinearSVC retains higher RU Intent Accuracy (`93.34%` vs `92.90%`), lower ECE (`0.0272` vs `0.0673`), and higher F1 on 4 lexically anchored classes (`greeting`, `threat`, `farewell`, `other`). However, `rubert-tiny2` INT8 delivers clear gains on **Sentiment Macro-F1 (`+1.54 pp`)**, **PR-AUC (`+1.96 pp`)**, **ROC-AUC (`0.9920` vs `0.9878`)**, and semantic classes (`lore`, `quest`), while running **`8.17×` faster (`0.59 ms` vs `4.85 ms` p50)** and using **`32%` less memory (`27.99 MB` vs `40.94 MB`)**.
- **INT8 Quantization & Threading Note:** Dynamic INT8 quantization yields `~4.0×` model compression and `3.0–3.5×` single-utterance (`batch=1`) CPU speedup with **`99.21%` (RU)** and **`98.15%` (EN)** prediction agreement against FP32. Note on the `CPU Thr (s/s)` column and Figure 10: in `code/evaluate_defense.py`, ONNX Runtime INT8 is intentionally pinned to **`intra_op_num_threads = 1`** to match Unreal Engine 5's single-thread real-time frame budget, whereas PyTorch FP32 runs with default multi-threading (`16` CPU threads on the Windows benchmark host)—which explains why 1-thread ONNX INT8 dominates real-time `batch=1` latency (`0.59–1.78 ms`) while showing lower `batch=64` bulk throughput than 16-thread PyTorch.

![Baseline Comparison](../results/plots/04_baseline_comparison.png)

![Efficiency FP32 vs INT8 ONNX](../results/plots/10_efficiency_fp32_vs_int8.png)

### 7.2 Per-Class Performance, Confusion Matrices & ROC/PR Curves

#### Per-Class Intent Results (`Transformer v5 INT8 ONNX`, Held-Out Test)

| Intent Class | RU Support | RU Prec | RU Rec | RU F1 | RU PR-AUC | EN Support | EN Prec | EN Rec | EN F1 | EN PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gratitude` | 513 | 0.9388 | 0.9571 | **0.9479** | 0.9733 | 520 | 0.9522 | 0.9577 | **0.9549** | 0.9809 |
| `other` | 11,538 | 0.9735 | 0.9408 | **0.9569** | 0.9936 | 11,703 | 0.9867 | 0.9669 | **0.9767** | 0.9976 |
| `lore` | 743 | 0.8333 | 0.9219 | **0.8754** | 0.9539 | 760 | 0.9318 | 0.9526 | **0.9421** | 0.9825 |
| `quest` | 640 | 0.8591 | 0.8672 | **0.8631** | 0.9316 | 651 | 0.8619 | 0.9493 | **0.9035** | 0.9716 |
| `trade` | 355 | 0.7789 | 0.8732 | **0.8234** | 0.9006 | 364 | 0.9156 | 0.9533 | **0.9341** | 0.9782 |
| `threat` | 423 | 0.7456 | 0.8936 | **0.8129** | 0.9199 | 428 | 0.8937 | 0.9229 | **0.9080** | 0.9648 |
| `greeting` | 300 | 0.7848 | 0.8267 | **0.8052** | 0.8901 | 309 | 0.8800 | 0.9256 | **0.9022** | 0.9633 |
| `farewell` | 721 | 0.7222 | 0.8724 | **0.7902** | 0.8845 | 749 | 0.8183 | 0.9319 | **0.8714** | 0.9487 |

#### Per-Class Sentiment Results (`Transformer v5 INT8 ONNX`, Held-Out Test)

| Sentiment Class | RU Support | RU Prec | RU Rec | RU F1 | RU PR-AUC | EN Support | EN Prec | EN Rec | EN F1 | EN PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `neutral` | 11,183 | 0.9460 | 0.9178 | **0.9317** | 0.9813 | 11,395 | 0.9596 | 0.9536 | **0.9566** | 0.9916 |
| `friendly` | 1,679 | 0.7860 | 0.7939 | **0.7899** | 0.8653 | 1,699 | 0.8490 | 0.8540 | **0.8515** | 0.9259 |
| `aggressive` | 2,371 | 0.7365 | 0.8347 | **0.7825** | 0.8671 | 2,390 | 0.8494 | 0.8711 | **0.8602** | 0.9325 |
| **Macro Avg** | **15,233** | **0.8228** | **0.8488** | **0.8347** | **0.9046** | **15,484** | **0.8860** | **0.8929** | **0.8894** | **0.9500** |

Notice how class-weighted Focal Loss drives **high recall (`87–96%`) on every rare gameplay class** (`threat`, `trade`, `lore`, `quest`) at a modest precision trade-off against `other`—preferable in game AI where missing a player's threat or trade request breaks immersion more than a cautious NPC reaction.

![Per-Class F1 Comparison](../results/plots/09_per_class_f1_comparison.png)

![RU Confusion Matrix](../results/plots/05_confusion_matrix_ru.png)

![EN Confusion Matrix](../results/plots/06_confusion_matrix_en.png)

![RU ROC and PR Curves](../results/plots/07_roc_pr_curves_ru.png)

![EN ROC and PR Curves](../results/plots/08_roc_pr_curves_en.png)

### 7.3 Confidence Calibration & Tier-2 DROP Gate Evaluation

Because game NPCs can ask *"Speak clearly, citizen"* on uncertain inputs (`DROP`), we evaluate selective accuracy versus coverage across thresholds `0.50–0.95`. Applying our production Tier-2 gate (`conf >= 0.75` and `margin >= 0.45`):
- **EN:** Accepts **`91.99%`** (`14,243 / 15,484`) of Held-Out Test inputs at **`98.55%` Selective Accuracy**, while the dropped `8.01%` carry a `31.83%` error rate (22× higher error density).
- **RU:** Accepts **`80.37%`** (`12,243 / 15,233`) at **`98.16%` Selective Accuracy** (dropped `19.63%` have `28.66%` error rate). Adding the Sentiment-Aware Aggressive Override raises RU coverage to **`82.53%`** at `97.44%` accuracy without dropping genuine aggressive threats.

![Confidence Threshold Sweep](../results/plots/11_confidence_threshold_sweep.png)

### 7.4 External Human-Audited Holdout (`fine-tuning/model/test_clean.csv`)
Evaluating zero-overlap rows from the independent strictly human-audited `test_clean.csv` (`676` RU; `680` EN, with only `13–35` samples per minority class) yields:
- **EN:** Transformer INT8 achieves **`0.6113` Intent Macro-F1** (`78.97%` Acc, `0.7351` Sent Macro-F1) vs. TF-IDF+LogReg `0.5707` Intent F1 (`+4.06 pp` advantage under distribution shift).
- **RU:** Transformer INT8 achieves `0.5526` Intent Macro-F1 (`76.92%` Acc, `0.6956` Sent Macro-F1) vs. TF-IDF+LogReg `0.5978` Intent F1.

**Diagnostic Explanation:** This ~25–30 pp drop relative to our clean internal Test split is **not overfitting** (validation and test losses match closely: `0.2213` vs. `0.2193` RU; `0.1454` vs. `0.1339` EN), nor data leakage (0.00% verified). Rather, it exposes **silver-to-gold annotation shift**: `gold-ds.csv` was originally annotated by an XLM-RoBERTa teacher + Cleanlab rules, whereas `test_clean.csv` contains strictly human-curated labels where figurative RPG metaphors and edge-case `farewell`/`threat`/`lore` boundaries differ systematically. Reporting this transparently identifies human relabeling of boundary strata as the single highest-leverage avenue for future accuracy gains.

### 7.5 Downstream DDM Evaluation
Retrained deterministically (`seed = 42`, 20 epochs, `43.7 s` on RTX 3080), `TrajectoryDiffusionNet` achieves **`28.89×` MSE loss reduction** (`1.1615 → 0.0402`, best at Epoch 18). Note that unlike NLU (which uses a strict 3-way Train/Val/Held-Out Test split), the downstream synthetic DDM trajectory benchmark (`data/ddm/trajectories_val.npz`) currently evaluates across its `10,000`-scenario validation split (`cfg_scale = 1.5`, 6-step DDIM):
- **Action Validity Rate (AVR):** **`100.00%`** (`0` unarmed weapon violations, `0` coward offensive attacks, `0` friendly-safe-zone attacks)
- **Condition Adherence:** **`0.9335`** (`93.35%`) | **Smoothness:** `0.1859` (reflecting deliberate multi-stage tactical escalation, e.g., `LOOK → READY_WEAPON → WARN → ATTACK`)
- **INT8 ONNX CPU Latency:** **`2.957 ms` p50** (`3.064 ms` p95), footprint **`0.569 MB`**.

![DDM Convergence & Evaluation](../results/plots/12_ddm_convergence.png)

---

## 8. Error Analysis & Metric Limitations

From [results/defense/error_analysis.json](../results/defense/error_analysis.json) (`transformer_v5_int8_onnx` on Held-Out Test: `1,082 / 15,233` RU intent errors = `7.10%`; `602 / 15,484` EN intent errors = `3.89%`):

### 8.1 Dominant Failure Modes
1. **Top Confused Intent Pairs:** On both languages, **`other → farewell`** is the #1 error mode (`220` cases = `20.33%` of RU errors; `143` = `23.75%` of EN errors), followed by `other → lore` (`11.0%` RU / `7.81%` EN), `other → threat` (`10.44%` RU / `6.81%` EN), and `other → quest` (`6.65%` RU / `13.79%` EN). This asymmetry is directly caused by class-weighted Focal Loss boosting minority-class recall.
2. **Top Confused Sentiment Pairs:** **`neutral ↔ aggressive`** accounts for `57.2%` of RU and `53.4%` of EN sentiment errors (`603` + `345` RU; `307` + `272` EN), reflecting gruff medieval/cyberpunk tone that lacks explicit slurs.
3. **Performance by Data Source:** On RU Held-Out Test, accuracy is strong across all three strata: `adversarial` **`93.81%`** (`n=113`), `gold_ds` **`92.89%`** (`n=15,083`), and `voice_colloquial` **`91.89%`** (`n=37`). On EN: `gold_ds` **`96.18%`**, `adversarial` **`92.17%`**, `voice_colloquial` **`83.33%`**.

### 8.2 Concrete Representative Examples from Held-Out Test

| Lang | Utterance (Held-Out Test) | True → Pred (Intent) | Conf / Margin | Error / Outcome Category |
|---|---|---|---:|---|
| RU | *"Привет, Баг. У меня тут материал из «Компэки плаза». Брейнданс."* | `quest` → `greeting` | 98.6% / 98.1% | **Compound multi-intent:** starts with `"Привет"` before delivering quest item |
| RU | *"Меня на это не купишь."* ("You can't buy me with that.") | `other` → `trade` | 95.4% / 91.0% | **Idiomatic metaphor:** literal verb `"купишь"` triggers `trade` |
| RU | *"Пока ничего."* ("Nothing for now.") | `other` → `farewell` | 59.8% / 20.0% | **Homonym `"пока"` — CAUGHT by Tier-2 DROP gate** (`conf < 75%`) |
| EN | *"What'll it be? Gonna buy a new toy today?"* | `other` → `trade` | 98.7% / 97.8% | **Silver label noise:** model prediction (`trade`) is semantically cleaner than `other` |
| EN | *"I sent my husband with the money... and one on top as a thank you."* | `quest` → `gratitude` | 96.8% / 94.9% | **Compound multi-intent:** quest report ending with `"thank you"` |
| EN | *"I will think about it for now."* | `other` → `farewell` | 53.9% / 8.0% | **Low-margin boundary — CAUGHT by Tier-2 DROP gate** (`margin < 45%`) |
| EN | *"thanksss for the help, pal!"* (`adversarial`) | `gratitude` → `gratitude` | 99.0% / 98.4% | **Correct (Typo resilience)** via WordPiece subwords |
| RU | *"Догоню — костей не соберёшь!"* (`voice_colloquial`) | `threat` → `threat` | 83.7% / 68.5% | **Correct (Colloquial spoken threat)** + `aggressive` sentiment |

### 8.3 What Standard Classification Metrics Do Not Measure
1. **OOD / Gibberish Robustness:** Macro-F1 only scores in-domain utterances; our Tier-1 + Tier-2 gate evaluation (`98.16–98.55%` selective accuracy) fills this gap.
2. **Multi-Turn Dialogue Coherence:** Single-utterance F1 ignores prior emotional state (e.g., an NPC already fleeing in panic); handled downstream by UE 5.8 emotional inertia and DDM.
3. **Real-World ASR Noise:** Clean text benchmarks miss Whisper transcription drops/homophones; verified separately via `verify_nlu_voice_cases.py` (`21/25` strict pass on clean RU weights, with remaining 4 safely dropped rather than misrouted) and 5-stage Whisper + Silero VAD filtering.
4. **Multi-Intent Utterances:** Single-label ground truth penalizes valid secondary intents in compound sentences.

---

## 9. Limitations, Ethics & Responsible Deployment

- **RU Model Capacity Trade-off:** `rubert-tiny2` (3 layers, 312d) trades ~6.5 pp Intent F1 versus 6-layer EN `MiniLM-L6` in exchange for **`0.59 ms`** CPU latency (`3×` faster than EN). Upgrading RU to a 6-layer Russian MiniLM/DistilRuBERT is a straightforward drop-in when higher CPU latency (~2 ms) is acceptable.
- **Silver-to-Gold Domain Shift:** Closing the External Holdout gap requires human re-annotation of ~2,000 high-uncertainty boundary utterances (active learning via margin sampling).
- **Ethical & Safety Considerations:** The dataset contains fictional RPG combat threats and profanity (`adversarial_hard_cases.csv`) solely to ensure NPCs recognize hostile player speech and react realistically (e.g., fleeing, surrendering, calling guards). The system is **strictly classification + discrete action selection**—it never generates open-ended toxic text (all NPC spoken replies come from curated medieval dialogue banks). All processing runs **100% locally offline**, preserving player voice privacy with zero cloud telemetry.

---

## 10. Conclusion & Future Work

We delivered a methodologically rigorous, leak-free, real-time bilingual NPC intelligence pipeline that satisfies both strict academic NLP standards and hard game-engine engineering budgets:
- **0.00% cross-split leakage** verified across `15,233` RU and `15,484` EN Held-Out Test utterances.
- **Strong empirical gains over classical baselines:** **`0.9241` EN** and **`0.8594` RU** Intent Macro-F1 in **INT8 ONNX** (`0.59–1.78 ms` p50 CPU, `21.9–28.0 MB`), verified across 3 random seeds (`std ≤ 0.0029`) and 1,000-sample 95% Bootstrap CIs.
- **Full end-to-end integration:** Coupled with a `2.96 ms` DDM planner (`100%` AVR on synthetic val scenarios), CLI `--explain` inspector, FastAPI Web Sandbox, and native offline C++ Unreal Engine 5.8 plugin (`344/344` C++ mock + `61/61` core non-ASR Python tests passing).

**Future Work:** (1) Multi-label intent formulation to resolve compound utterances cleanly; (2) temperature scaling to reduce RU ECE (`0.067 → < 0.025`); (3) active-learning human audit of top margin-uncertain boundary pairs to close the silver-to-gold external holdout gap.
