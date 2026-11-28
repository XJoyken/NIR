# NIR Defense Presentation — 10-Minute Solo Deck (12 Slides, English Only)

**Format:** Solo Presentation (1 presenter) | **Total Duration:** **10:00 minutes** (strict pacing: `1.0 + 1.5 + 2.0 + 2.0 + 2.0 + 1.5 = 10.0 min`)  
**Language:** 100% English | **Focus Split:** ~85% Multi-Task NLU + ~15% DDM & Live Demo

---

## Timing Overview

| Section | Slides | Duration | Cumulative |
|---|---|---:|---:|
| 1. Title, Problem & Motivation | Slides 1–2 | 1:00 | 1:00 |
| 2. Dataset, Leakage Audit & Preprocessing | Slides 3–4 | 1:30 | 2:30 |
| 3. Architecture, Loss & Training Methodology | Slides 5–6 | 2:00 | 4:30 |
| 4. Held-Out Test Benchmarks & Quantization | Slides 7–8 | 2:00 | 6:30 |
| 5. Error Analysis, Calibration & Downstream DDM | Slides 9–10 | 2:00 | 8:30 |
| 6. Live Demo (`--explain` / Web / UE5) & Conclusion | Slides 11–12 | 1:30 | 10:00 |

---

## Slide 1 — Title & Elevator Pitch (`0:00 – 0:25`)
**Title:** NIR: Real-Time Bilingual Multi-Task NLU & Conditional Diffusion Planning for Autonomous Game NPCs  
**Visual:** Clean architecture hero diagram (Voice/Text → Multi-Task Transformer INT8 → DDM → UE 5.8 NPC).  
**Bullets:**
- Solo NLP Project | Russian (`rubert-tiny2`) & English (`all-MiniLM-L6-v2`)
- **0.924 EN / 0.859 RU** Intent Macro-F1 on leak-free Held-Out Test
- **0.59–1.78 ms** CPU latency (`INT8 ONNX`), **100% offline** in Unreal Engine 5.8

> **Speaker Notes (~55 words):**  
> "Hello everyone. I'm presenting NIR — the NPC Intent Router — a real-time bilingual NLP system that lets players speak or type freely to game NPCs instead of clicking static dialogue trees. It runs 100% offline on CPU in under two milliseconds per utterance and powers autonomous NPC actions directly inside Unreal Engine 5.8."

---

## Slide 2 — Problem Statement & Constraints (`0:25 – 1:00`)
**Title:** Why General LLMs Don't Fit Game NPCs — Problem & Metrics  
**Bullets:**
- **Goal:** Jointly classify free-form RU/EN player utterances into **8 Intents** (`greeting`, `farewell`, `gratitude`, `trade`, `quest`, `lore`, `threat`, `other`) + **3 Sentiments** (`friendly`, `neutral`, `aggressive`), while rejecting gibberish/OOD as `DROP`.
- **Hard Engine Budget:** `< 5 ms` CPU inference, `< 30 MB` RAM per model, zero cloud dependency.
- **Severe Imbalance:** `other` = **75.7%** of dialogue; rare classes (`greeting` 2.0%, `trade` 2.3%, `threat` 2.8%) are up to 37× rarer.
- **Primary Metrics:** **Macro-F1** & **OvR PR-AUC** (not Accuracy alone — a majority dummy gets **75.7% Acc** with **0.108 Macro-F1**).

> **Speaker Notes (~80 words):**  
> "Why not just drop a 7-billion-parameter LLM into a game? Because LLMs take hundreds of milliseconds, gigabytes of memory, and can hallucinate illegal actions. Our task is strict real-time multi-task classification across 8 gameplay intents and 3 sentiments in both Russian and English, plus reliable OOD rejection. Because 75.7% of natural RPG dialogue is generic `other`, Accuracy is misleading — a dummy majority baseline scores 75.7% accuracy but 0.108 Macro-F1. That's why Macro-F1 and PR-AUC are our primary metrics."

---

## Slide 3 — Dataset & Zero-Leakage Audit (`1:00 – 1:50`)
**Title:** Corpus Composition & Eliminating Cross-Split Data Leakage  
**Figure:** `results/plots/01_class_distribution.png`  
**Bullets:**
- **105,089 raw rows:** `gold-ds.csv` (103,494 RPG subtitles) + `adversarial_hard_cases.csv` (995) + `voice_colloquial_cases.csv` (600) + `test_clean.csv` external human holdout (`676` RU / `680` EN).
- **Leakage Discovery & Fix:** Legacy split had **8.18% RU / 5.86% EN** train/val overlap due to source duplicates and pre-split oversampling.
- **Clean Protocol (`seed=42`):** Exact dedup → punctuation-stripped canonical grouping (`101.5K` RU / `103.2K` EN groups) → stratified **70% / 15% / 15%** Train/Val/Test → rebalancing (`other` -28%, adv ×3, voice ×4) **strictly inside Train**.
- **Verified Proof:** **0 exact raw, 0 normalized, 0 alphanumeric overlaps** across all pairs (`Train∩Val`, `Train∩Test`, `Val∩Test`); near-dup cosine ≥ 0.95 is `1.00%` RU / `0.85%` EN.

> **Speaker Notes (~110 words):**  
> "Our dataset merges 103.5 thousand bilingual RPG dialogue lines with 1,595 curated adversarial and colloquial voice samples. During our audit, we caught a serious methodological flaw in an earlier split: 8.2% of Russian validation rows leaked into training because oversampling happened before splitting. We rebuilt the pipeline from scratch: first exact deduplication, then grouping punctuation-only clones together, then a stratified 70/15/15 Train/Val/Test split, and only then applying rebalancing strictly inside Train. Automated assertions verify zero raw, normalized, or punctuation-stripped overlap across every pair of splits, leaving over 15,200 untouched held-out test utterances per language."

---

## Slide 4 — Preprocessing & Tokenization Pipeline (`1:50 – 2:30`)
**Title:** Typographic Normalization, WordPiece & Tier-1 Pre-Gate  
**Visual:** Compact pipeline box: `Raw Text → Tier-1 Pre-Gate (<0.05 ms) → Typo Norm → WordPiece (max_len=64) → input_ids & attention_mask`  
**Bullets:**
- **Tier-1 Technical Pre-Gate (`< 0.05 ms`):** Deterministically drops empty text, pure digits/punctuation, engine tags (`<script>`, `{{var}}`), keyboard mashing, and strings with no lexical anchor (Levenshtein ≤ 1).
- **Typographic Normalization:** Unifies smart quotes, dashes, ellipses, and diacritics identically in Python & C++.
- **Subword WordPiece (`max_length = 64`):**
  - RU `rubert-tiny2`: `83,828` vocab → **`0.00%` `[UNK]`** on Held-Out Test.
  - EN `all-MiniLM-L6-v2`: `30,522` vocab → **`0.00%` `[UNK]`** on Held-Out Test.
- Bit-exact C++ tokenizer (`FNIRWordPieceTokenizer`) parity in UE 5.8.

> **Speaker Notes (~85 words):**  
> "Before the neural network even runs, a deterministic Tier-1 Pre-Gate filters keyboard gibberish and engine tags in under 0.05 milliseconds using vowel heuristics and a Levenshtein-1 lexical anchor check. Valid text passes through typographic normalization into WordPiece tokenization with max length 64. Thanks to subword tokenization, our out-of-vocabulary UNK rate on both held-out test sets is literally zero percent — and we reimplemented the exact same WordPiece tokenizer in C++ for Unreal Engine with bit-exact token ID parity."

---

## Slide 5 — Multi-Task Architecture & Focal Loss (`2:30 – 3:30`)
**Title:** Compact Multi-Head Transformer & Class-Weighted Focal Loss  
**Visual:** Architecture diagram (`Encoder → Pooling → Dropout(0.2) → Intent MLP (H→128→8) & Sentiment MLP (H→64→3)`)  
**Bullets:**
- **RU (`cointegrated/rubert-tiny2`):** 3 layers, 312d, **29.26M params**, **`[CLS]` pooling** (matches RuBERT pretraining).
- **EN (`all-MiniLM-L6-v2`):** 6 layers, 384d, **22.79M params**, **mean pooling** (matches Sentence-Transformers pretraining).
- **Loss Function:** Joint **Focal Loss ($\gamma = 2.0$)** with smoothed inverse-frequency class weights ($w_c \propto (N / (K N_c))^{0.30}$) to focus gradients on hard rare classes (`threat`, `trade`, `quest`, `lore`).
- **Optimization:** `AdamW` with differential LR (`5e-5` encoder, `5e-4` heads), 10% linear warmup + linear decay, `batch_size = 128`, FP16 AMP on RTX 3080 (~67–89 s/run, ~1 GB VRAM).

> **Speaker Notes (~120 words):**  
> "Our model pairs a compact Transformer encoder with two lightweight MLP heads sharing one forward pass — cutting inference cost in half compared to separate models. For Russian we use 3-layer RuBERT-tiny2 with CLS pooling; for English we use 6-layer MiniLM-L6 with attention-masked mean pooling, matching each backbone's pretraining objective. To beat the 75% class imbalance without hurting calibration, we train with joint class-weighted Focal Loss with gamma equal to 2.0 and smoothed inverse-frequency weights. We use AdamW with differential learning rates — 5e-5 for the pretrained encoder and 5e-4 for the new heads — plus 10% linear warmup. One full training run takes just 67 seconds on an RTX 3080."

---

## Slide 6 — Learning Curves & Multi-Seed Stability (`3:30 – 4:30`)
**Title:** Convergence, Checkpoint Selection & 3-Seed Reproducibility  
**Figures:** `results/plots/02_learning_curves_ru.png` & `results/plots/03_learning_curves_en.png`  
**Bullets:**
- **Explicit Checkpoint Rule:** Maximize `0.65 · Val Intent Macro-F1 + 0.35 · Val Sent Macro-F1` strictly on Validation (early stopping `patience = 3`).
  - RU best: **Epoch 5** (`val_loss = 0.2213`, `test_loss = 0.2193` — zero overfit).
  - EN best: **Epoch 6** (`val_loss = 0.1454`, `test_loss = 0.1339`).
- **3-Seed Stability (`42, 123, 2026`, Held-Out Test):**
  - **EN:** Intent F1 **`0.9285 ± 0.0029`** | Acc **`96.32% ± 0.14%`** | Sent F1 **`0.8959 ± 0.0005`**
  - **RU:** Intent F1 **`0.8567 ± 0.0016`** | Acc **`92.79% ± 0.08%`** | Sent F1 **`0.8360 ± 0.0028`**

> **Speaker Notes (~110 words):**  
> "These learning curves track both training and validation Focal Loss alongside validation Macro-F1 across 6 epochs. We select checkpoints strictly on validation using a fixed weighted Macro-F1 rule and touch the held-out test set only once afterward. On Russian, validation loss reaches its minimum at Epoch 5 and nudges upward at Epoch 6, so our rule cleanly selects Epoch 5 — and test loss closely matches validation loss at 0.219 versus 0.221, proving zero overfitting. Repeating training across three independent seeds — 42, 123, and 2026 — yields standard deviations below 0.003 Macro-F1 on both languages."

---

## Slide 7 — Held-Out Test Benchmark vs. Baselines (`4:30 – 5:35`)
**Title:** Apples-to-Apples Held-Out Test Results (5 Models, 95% Bootstrap CI)  
**Figures:** `results/plots/04_baseline_comparison.png` & `results/plots/09_per_class_f1_comparison.png`  
**Bullets:**
- **EN Held-Out Test (`n = 15,484`):**
  - Dummy: `0.1076` Int F1 (`75.58%` Acc)
  - TF-IDF+LogReg: `0.8378` Int F1 (`0.8090` Sent F1)
  - TF-IDF+LinearSVC: `0.8778` Int F1 (`0.8350` Sent F1)
  - **Transformer v5 FP32 / INT8:** **`0.9285` / `0.9241`** Int F1 (**`+4.6–5.1 pp`** over LinearSVC, **`+8.6–9.1 pp`** over LogReg), **`0.9968` ROC-AUC**, **`0.9735` PR-AUC**.
- **RU Held-Out Test (`n = 15,233`):**
  - TF-IDF+LogReg: `0.8234` Int F1 (`0.8044` Sent F1)
  - TF-IDF+LinearSVC: `0.8546` `[0.8456, 0.8634]` Int F1 (`93.34%` Acc, `0.8193` Sent F1, `4.85 ms`, `40.9 MB`)
  - **Transformer v5 INT8:** **`0.8594`** `[0.8501, 0.8682]` Int F1 (comparable CI to LinearSVC; **`+3.60 pp`** over LogReg), **`0.8347`** Sent F1 (**`+1.54 pp`**), **`0.9309`** PR-AUC (**`+1.96 pp`**), **`8.17×` faster (`0.59 ms`)** & **`32%` smaller (`28 MB`)** than LinearSVC.

> **Speaker Notes (~125 words):**  
> "Here is our apples-to-apples benchmark on the untouched held-out test sets with 1,000-resample 95% bootstrap confidence intervals. On English, our Transformer reaches 0.9285 Intent Macro-F1 in FP32 and 0.9241 in INT8 — beating TF-IDF Logistic Regression by nearly 9 points and calibrated LinearSVC by over 5 points, with non-overlapping confidence intervals and 0.974 PR-AUC. On Russian, our ultra-compact 3-layer RuBERT-tiny2 INT8 beats Logistic Regression by 3.6 points and matches the heavy 41-megabyte LinearSVC within overlapping confidence intervals on Intent F1 — LinearSVC still edges it on accuracy and 4 lexical classes, while our Transformer wins on Sentiment F1 by 1.54 points, PR-AUC by 1.96 points, and semantic lore/quest classes, running 8.2 times faster at 0.59 milliseconds with 32% less RAM."

---

## Slide 8 — Production Efficiency: FP32 PyTorch vs. INT8 ONNX (`5:35 – 6:30`)
**Title:** Dynamic INT8 Quantization & Real-Time Deployment Budget  
**Figures:** `results/plots/10_efficiency_fp32_vs_int8.png` (+ mini ROC/PR callout `07`/`08`)  
**Bullets:**
- **RU (`rubert-tiny2`):** `111.6 MB → 28.0 MB` (**`3.99×` smaller**), p50 CPU `2.10 ms → 0.59 ms` (**`3.53×` faster**), **`99.21%` FP32–INT8 agreement**.
- **EN (`MiniLM-L6`):** `87.0 MB → 21.9 MB` (**`3.97×` smaller**), p50 CPU `5.36 ms → 1.78 ms` (**`3.02×` faster**), **`98.15%` FP32–INT8 agreement**.
- **Parity & Threading Note:** FP32 PyTorch ↔ ONNX max logit diff `≤ 1e-4` before quantization. ONNX INT8 is pinned to **`1` CPU thread** (UE5 real-time frame budget), explaining why `batch=1` latency is `3–3.5×` faster while `batch=64` bulk throughput is lower than 16-thread PyTorch.
- **Total In-Game Budget (UE 5.8):** Single `UGameInstanceSubsystem` shared across all NPCs (~31 MB RAM, `< 5 ms` total NLU + DDM per utterance, 0 HTTP overhead).

> **Speaker Notes (~100 words):**  
> "To deploy inside Unreal Engine without Python or cloud servers, we export both models to ONNX after verifying PyTorch-to-ONNX parity within 1e-4, then apply dynamic INT8 quantization. Quantization shrinks both models by 4× — down to 28 megabytes for Russian and 22 megabytes for English — and speeds up single-utterance CPU latency by 3 to 3.5×, down to 0.59 milliseconds for Russian and 1.78 milliseconds for English, while preserving over 98–99% prediction agreement. Because one subsystem serves every NPC in the world, total runtime RAM stays around 31 megabytes."

---

## Slide 9 — Error Analysis, Calibration & External Holdout (`6:30 – 7:45`)
**Title:** Confusion Analysis, Tier-2 DROP Calibration & Honest Limitations  
**Figures:** `results/plots/05_confusion_matrix_ru.png` & `results/plots/11_confidence_threshold_sweep.png`  
**Bullets:**
- **Top Confusion Mode:** `other → farewell` (`20.3%` RU / `23.8%` EN of intent errors) & `neutral ↔ aggressive` sentiment (`57%` RU / `53%` EN).
- **Root Causes (Real Test Examples):**
  - *Compound multi-intent:* `"Привет, Баг. У меня тут материал..."` (`quest` → `greeting`)
  - *Idiomatic lexical trap:* `"Меня на это не купишь."` (`other` → `trade`)
  - *Homonym `"пока"` caught by Tier-2 Gate:* `"Пока ничего."` (`conf=59.8%` → safely `DROP`ped!)
- **Tier-2 Gate (`conf ≥ 0.75, margin ≥ 0.45`):** Raises selective accuracy to **`98.55%` (EN, 92% coverage)** and **`98.16%` (RU, 80.4% coverage)**; dropped slice has `~30%` error density.
- **External Human Holdout (`test_clean.csv`):** `0.611` EN / `0.553` RU Macro-F1 — honestly exposes **silver-to-gold annotation shift** between XLM-R teacher labels and strict human labels.

> **Speaker Notes (~140 words):**  
> "Looking closely at the confusion matrices, our main remaining error pattern is `other` mispredicted as `farewell` — roughly 20 to 24 percent of errors — driven by Focal Loss prioritizing minority recall. Concrete test examples show three clear causes: compound multi-intent sentences that start with a greeting, idiomatic metaphors like 'you can't buy me' triggering trade, and Russian homonym 'пока'. Importantly, our Tier-2 confidence-and-margin gate catches uncertain boundary errors like 'Пока ничего' and lifts selective accuracy to 98.6% on English and 98.2% on Russian. Finally, testing on an external strictly human-annotated set yields 0.611 EN and 0.553 RU Macro-F1 — revealing label shift between silver teacher annotations and pure human gold labels, which is our #1 target for future active-learning relabeling."

---

## Slide 10 — Downstream Application: Decision Diffuser (DDM) (`7:45 – 8:30`)
**Title:** From NLU to Autonomous NPC Tactics — Decision Diffuser Model  
**Figure:** `results/plots/12_ddm_convergence.png`  
**Bullets:**
- **Why DDM?** Maps `c ∈ R^21` (`8` intent + `3` sentiment + `10` normalized game state: health, weapons, courage, aggression, safe zone, distance) → coherent **4-step × 16-action** tactical plan.
- **Tiny Conditional 1D-CNN Diffusion:** `115,984` params (`0.57 MB` INT8 ONNX), 6 unrolled DDIM steps with CFG (`scale = 1.5`).
- **Verified Results (10,000 Val Trajectories):**
  - **`28.89×` MSE loss reduction** (`1.1615 → 0.0402`, Epoch 18, `43.7 s` on RTX 3080)
  - **`100.00%` Action Validity Rate** (`0` physical constraint violations)
  - **`93.35%` Condition Adherence** | **`2.96 ms` p50 CPU latency**

> **Speaker Notes (~90 words):**  
> "Briefly, how does our NLU drive real NPC behavior? Its outputs combine with 10 game-state variables — like weapon status, safe zones, and courage — into a 21-dimensional conditioning vector for our lightweight Decision Diffuser Model. With just 116 thousand parameters and 6 unrolled DDIM steps in a 0.57-megabyte ONNX graph, DDM converges with a 28.9× MSE reduction and achieves 100% Action Validity Rate across 10,000 validation trajectories in under 3 milliseconds — meaning zero unarmed NPCs ever draw nonexistent weapons."

---

## Slide 11 — Live Demo (`8:30 – 9:35`)
**Title:** Live Demo — End-to-End Pipeline Inspection (`--explain` / Web / UE 5.8)  
**Demo Script (1:05 live on unseen inputs!):**
1. **CLI `--explain` on an unseen English threat** (ask examiner for a phrase, or run):  
   `python code/nir-classification.py en v5 --explain --phrase "Hand over your gold or you won't leave this alley alive!"`  
   *Point out on screen:* Normalized text → WordPiece tokens → `input_ids` → `attention_mask (len/64)` → Top-3 Intent (`threat 98.8%`, `margin 97.8%`) → Sentiment (`aggressive 98.9%`) → Tier-2 Gate (`VALID`) → latency.
2. **CLI `--explain` or FastAPI Web UI Pipeline Inspector** on an unseen **Russian trade phrase** (`"Сколько золотых ты хочешь за этот клинок?"`) + **gibberish OOD test** (`"asdfghjk 12345"` → instant `DROP` in `0.05 ms` + in-character NPC reply).
3. *(If UE 5.8 PIE window is open, 15 sec glimpse):* Speak or type to an NPC and show real-time intent → 4-step animation/behavior execution offline.

> **Speaker Notes (~75 words while driving live demo):**  
> "Let's run the system live on unseen phrases — feel free to suggest one! Here in `--explain` mode you can inspect every step: raw input, typographic normalization, WordPiece subword tokens, exact `input_ids`, `attention_mask`, Top-3 intent and sentiment probabilities, confidence margin, the Tier-2 gate decision, and latency. Now let's pass keyboard gibberish in the Web Sandbox — Tier-1 drops it in 0.05 milliseconds and triggers a safe in-character NPC fallback reply."

---

## Slide 12 — Summary, Contributions & Future Work (`9:35 – 10:00`)
**Title:** Key Contributions & Future Work  
**Bullets:**
- **Rigorous Methodology:** Eliminated legacy leakage (`0.00%` verified across 70/15/15 splits), 5-model apples-to-apples benchmark, 95% Bootstrap CIs, 3-seed stability, honest external holdout audit.
- **Strong Real-Time Results:** `0.9241` EN / `0.8594` RU Intent Macro-F1 in **INT8 ONNX** (`0.59–1.78 ms` CPU, `22–28 MB`), `98.2–98.6%` selective accuracy with Tier-2 gate, `100%` DDM AVR.
- **Production Engineering:** Full CLI, FastAPI + Whisper ASR, and native offline C++ Unreal Engine 5.8 plugin (`344/344` C++ + `61/61` core non-ASR Python tests passing).
- **Future Work:** Multi-label intents for compound utterances, temperature scaling for RU ECE, and active-learning human relabeling.
- **Thank you — Questions?**

> **Speaker Notes (~55 words):**  
> "To wrap up: we built a leak-free, reproducible bilingual NLU and diffusion planning pipeline that beats strong classical baselines while running completely offline in under 2 milliseconds on CPU inside Unreal Engine 5.8. Next steps include multi-label intent support, temperature calibration, and active-learning relabeling of boundary cases. Thank you — I'm happy to take your questions."
