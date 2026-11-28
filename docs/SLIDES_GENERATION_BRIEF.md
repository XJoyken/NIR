# AI Presentation Generator Brief — NIR Academic NLP Defense (12 Slides + Appendix, 10 Minutes, English Only)

> **How to use this file:**  
> Upload this single Markdown file **together with the PNG chart files listed in Section 1 below** (from `results/plots/`) to your slide-generation AI (Gamma, ChatGPT/Claude PPTX builder, Canva AI, SlidesAI, Marp, etc.).  
> Every single number, table, split count, confidence interval, and error example below is **100% verified from actual experiment JSON artifacts** (`results/defense/*.json`, `code/versions/results_v5.json`). **Do NOT alter, round inconsistently, or fabricate any numbers.**

---

## 0. Global Instructions for the Slide Generator

- **Project Name:** **NIR — NPC Intent Router & Decision Diffuser Model** (`github.com/XJoyken/NIR`)
- **Presentation Format:** Solo academic NLP technical defense — **100% English**, **12 main slides** + **2 optional Q&A backup slides**, exact **10:00 minute** pacing (`1.0 + 1.5 + 2.0 + 2.0 + 2.0 + 1.5 min`).
- **Focus Balance:** ~85% Core Multi-Task NLP (`v5` NLU: data leakage audit, preprocessing/WordPiece, Transformer architecture, Focal Loss, learning curves, 5-model benchmark, error analysis, quantization) + ~15% Downstream DDM Planner & Live Demo.
- **Visual Style & Design Rules:**
  - Clean, modern **academic-engineering** theme: crisp white slide background (`#FFFFFF`) or subtle cool gray (`#F8FAFC`) for data-heavy slides (so all 300-DPI white-background Matplotlib charts integrate seamlessly without ugly dark-mode boxes!), deep navy headers (`#0F172A`), electric blue primary accent (`#1D4ED8`), emerald green highlight for winning metrics (`#059669`), coral/amber for warnings/baselines (`#D97706` / `#DC2626`).
  - **16:9 Widescreen** (`1920×1080`). Clean geometric sans-serif font (`Inter`, `DM Sans`, or `Roboto`); monospace (`JetBrains Mono` / `Consolas`) for code, tokens, `input_ids`, and CLI output.
  - **Keep text crisp & scannable:** max 4–5 short bullets or 1 compact table per slide; let the embedded high-res charts do the heavy lifting. Put detailed narrative strictly into **Speaker Notes**.
  - Every metric must clearly state its **split** (`Held-Out Test`, `Validation`, `External Holdout`).

---

## 1. Complete Image Assets Manifest (Files to Upload from `results/plots/`)

Upload these PNG files from `results/plots/` alongside this brief. Every chart is 300 DPI, English-labeled, and verified against `results/defense/*.json`:

### Primary Charts (Embed in Main Slides 1–12)

| File Name (`results/plots/`) | Target Slide | What the Chart Shows |
|---|---|---|
| `01_class_distribution.png` | **Slide 3** | 4-panel bar chart showing RU & EN class shares across Train (Balanced), Validation (Clean), and Held-Out Test (Clean) for all 8 Intents & 3 Sentiments (`other = 75.7%`, `greeting = 2.0%`). |
| `02_learning_curves_ru.png` | **Slide 6 (left)** | RU (`rubert-tiny2`) Train vs. Val Focal Loss + Val Macro-F1 / Accuracy curves over 6 epochs, marking Selected Checkpoint at **Epoch 5**. |
| `03_learning_curves_en.png` | **Slide 6 (right)** | EN (`all-MiniLM-L6-v2`) Train vs. Val Focal Loss + Val Macro-F1 / Accuracy curves over 6 epochs, marking Selected Checkpoint at **Epoch 6**. |
| `04_baseline_comparison.png` | **Slide 7 (main)** | 5-model apples-to-apples Held-Out Test Macro-F1 bar chart (Intent + Sentiment) with 95% Bootstrap CI error bars for both RU (`n=15,233`) and EN (`n=15,484`). |
| `09_per_class_f1_comparison.png` | **Slide 7 (secondary) or Slide 13 Appendix** | Per-class Intent F1 across all 8 classes (ordered rarest → most frequent) comparing TF-IDF+LogReg, TF-IDF+LinearSVC, and Transformer v5 INT8 on RU & EN. |
| `10_efficiency_fp32_vs_int8.png` | **Slide 8** | 3-panel efficiency chart: Single-Utterance CPU p50 Latency (`3.0–3.5×` speedup), Batch-64 Throughput (with explicit `16-thr PyTorch vs 1-thr ONNX UE5` note), and Model Size (`4.0×` compression). |
| `05_confusion_matrix_ru.png` | **Slide 9 (left)** | Row-normalized 8×8 Intent + 3×3 Sentiment Confusion Matrices on RU Held-Out Test (`n=15,233`), clearly showing recall diagonal (`82.7%–95.7%`) and top confusion `other → farewell (220)`. |
| `11_confidence_threshold_sweep.png` | **Slide 9 (right)** | Selective Intent Accuracy & Macro-F1 vs. Coverage curve across `θ_conf ∈ [0.50, 0.95]` marking Tier-2 Gate (`0.75` → `98.2–98.6%` selective accuracy) and UE5 Panic (`0.85`). |
| `12_ddm_convergence.png` | **Slide 10** | 2-panel DDM chart: Denoising MSE loss convergence over 20 epochs (`28.89×` reduction, Best Epoch 18) + 6-step DDIM evaluation (`100.00%` AVR, `93.35%` Condition Adherence, `2.96 ms` p50 CPU). |

### Backup / Appendix Charts (Use on Slide 13–14 Q&A Appendix or Swap-In)

| File Name (`results/plots/`) | Target Slide | What the Chart Shows |
|---|---|---|
| `06_confusion_matrix_en.png` | **Appendix Slide A1** | Row-normalized 8×8 Intent + 3×3 Sentiment Confusion Matrices on EN Held-Out Test (`n=15,484`, recall `92.3%–96.7%`). |
| `07_roc_pr_curves_ru.png` | **Appendix Slide A2 (left)** | RU One-vs-Rest ROC (`Macro AUC = 0.9920`) and Precision-Recall (`Macro AP = 0.9309`) curves for all 8 intents. |
| `08_roc_pr_curves_en.png` | **Appendix Slide A2 (right)** | EN One-vs-Rest ROC (`Macro AUC = 0.9968`) and Precision-Recall (`Macro AP = 0.9735`) curves for all 8 intents. |

*(Optional custom diagrams the slide AI should draw natively as clean vector graphics: **Slide 1** hero pipeline strip, **Slide 4** preprocessing/tokenization flow box, **Slide 5** MultiHeadTransformer dual-head block diagram, **Slide 11** live terminal `--explain` mockup.)*

---

## 2. Timing Map (Strictly 10:00 Minutes)

| Defense Section (PDF Sec. 2) | Slides | Time | Cumulative |
|---|---|---:|---:|
| 1. Problem Definition & NLP Task | Slides 1–2 | 1:00 | 1:00 |
| 2. Dataset & Text Preprocessing | Slides 3–4 | 1:30 | 2:30 |
| 3. Model Architecture & Design | Slide 5 | 1:15 | 3:45 |
| 4. Training & Experimental Measurements | Slide 6 | 1:00 | 4:45 |
| 5. Evaluation, Baselines, Quantization & Error Analysis | Slides 7–9 | 2:45 | 7:30 |
| 6. Downstream DDM, Live Demo & Conclusion | Slides 10–12 | 2:30 | 10:00 |

---

## 3. Detailed Slide-by-Slide Blueprint

---

### SLIDE 1 — Title & Elevator Pitch (`0:00 – 0:25`)
- **Section:** 1. Problem Definition (Title)
- **Layout:** Clean hero cover slide. Top-left title & subtitle; bottom horizontal 4-step vector pipeline diagram (`Voice/Text Input → Tier-1 Pre-Gate & WordPiece → Multi-Task Transformer v5 (INT8 ONNX) → DDM Tactical Planner → Unreal Engine 5.8 NPC`); 3 bold KPI badges in the middle.
- **Title:** **NIR: Real-Time Bilingual Multi-Task NLU & Conditional Diffusion Planning for Autonomous Game NPCs**
- **Subtitle:** Leak-Free Fine-Tuned Transformers (`RU` + `EN`), Dynamic INT8 ONNX & Offline Unreal Engine 5.8 Deployment
- **3 KPI Badges:**
  1. **`0.924` EN / `0.859` RU** — Intent Macro-F1 (Clean Held-Out Test, `0.00%` leakage)
  2. **`0.59 – 1.78 ms`** — Single-Utterance CPU Latency (`INT8 ONNX`, 1 thread)
  3. **`100%` Offline** — `22–28 MB` / model, native C++ UE 5.8 plugin + FastAPI + CLI
- **Footer:** Solo Academic NLP Defense · Repository: `github.com/XJoyken/NIR` · November 2026
- **Images:** None (clean vector diagram only).
- **Speaker Notes:**
  > "Hello everyone. I'm presenting NIR — the NPC Intent Router — a real-time bilingual NLP system that lets players speak or type freely to game NPCs instead of clicking static dialogue trees. It runs 100% offline on CPU in under two milliseconds per utterance and drives autonomous NPC actions directly inside Unreal Engine 5.8."

---

### SLIDE 2 — Problem Statement, Task Formulation & Metrics (`0:25 – 1:00`)
- **Section:** 1. Problem Definition & NLP Task
- **Layout:** Two-column layout. Left: Problem & Formal Task Definition card; Right: Hard Engine Constraints + Why Macro-F1 / PR-AUC (with a high-contrast callout box showing the Dummy Accuracy Trap).
- **Title:** Problem Statement: Real-Time Free-Form NPC Understanding
- **Left Column — Formal Multi-Task NLP Problem:**
  - **Motivation:** General 7B+ LLMs take `300–2,000 ms`, require `4–16 GB` RAM/VRAM, and hallucinate illegal game actions.
  - **Input:** Free-form Russian (`ru`) or English (`en`) player utterance $x$ (typed text or `whisper.cpp` ASR transcript).
  - **Joint Outputs:**
    - **Intent ($K = 8$):** `greeting`, `farewell`, `gratitude`, `trade`, `quest`, `lore`, `threat`, `other`
    - **Sentiment ($K = 3$):** `friendly`, `neutral`, `aggressive`
  - **Selective Rejection:** Reject gibberish, engine tags, and low-confidence OOD speech as `DROP`.
- **Right Column — Deployment Budget & Evaluation Rationale:**
  - **Hard Real-Time Constraints:** `< 5 ms` CPU inference, `< 30 MB` RAM per model, zero cloud dependency.
  - **Severe Class Imbalance:** Generic `other` = **`75.7%`** of dialogue; actionable intents like `greeting` (`2.0%`), `trade` (`2.3%`), and `threat` (`2.8%`) are up to **37× rarer**.
  - **Callout Box — Why Not Accuracy Alone?**
    - `DummyClassifier (most_frequent)` scores **`75.74%` Accuracy** by predicting `other` every time, yet gets **`0.1077` Macro-F1** (0% on all 7 gameplay intents).
    - **Primary Metrics:** **Macro-F1** & **One-vs-Rest PR-AUC** + 95% Bootstrap CIs, ECE, and CPU latency.
- **Images:** None (structured cards + callout box).
- **Speaker Notes:**
  > "Why not just drop an LLM into a game? Because LLMs cost hundreds of milliseconds, gigabytes of RAM, and can hallucinate illegal physics actions. We formulate a strict real-time multi-task classification problem: jointly predicting 8 gameplay intents and 3 sentiments in Russian and English, plus reliable OOD rejection, under a 5-millisecond CPU budget. Because 75.7% of RPG dialogue is generic `other`, accuracy alone is deceptive — a majority dummy gets 75.7% accuracy with just 0.108 Macro-F1. Therefore Macro-F1 and PR-AUC govern our entire evaluation."

---

### SLIDE 3 — Dataset Composition & Eliminating Data Leakage (`1:00 – 1:50`)
- **Section:** 2. Dataset & Text Preprocessing (Part 1)
- **Layout:** Left 45% = Audit → Fix → Verified Proof bullets + compact split size table; Right 55% = embedded chart `01_class_distribution.png`.
- **Title:** Bilingual RPG Corpus & Verified 0.00% Cross-Split Leakage Audit
- **Image to Embed (Right):** `results/plots/01_class_distribution.png`
- **Left Column Content:**
  - **105,089 Raw Bilingual Rows:**
    - `code/gold-ds.csv` (`103,494`): parallel EN/RU RPG subtitles (silver-labeled + rule-cleaned `"пока"` homonym noise).
    - `data/adversarial_hard_cases.csv` (`995`): sarcasm, typos, polite threats.
    - `data/voice_colloquial_cases.csv` (`600`): spoken ASR-style phrases.
    - External zero-overlap human holdout: `test_clean.csv` (`676` RU / `680` EN).
  - **Critical Audit Discovery:** Legacy split had **`8.18%` RU / `5.86%` EN** exact train/val leakage (source duplicates + pre-split oversampling).
  - **Zero-Leakage Protocol (`seed = 42`):**
    1. Exact normalized dedup **before** split (`2,179` RU / `266` EN removed).
    2. Punctuation-stripped alphanumeric grouping (`101.5K` RU / `103.2K` EN groups) so `"Пока"` and `"Пока!"` never split across sets.
    3. Stratified **70% / 15% / 15%** Train / Val / Held-Out Test.
    4. Rebalancing (`other` `-28%`, adv `×3`, voice `×4`) **strictly inside Train**.
  - **Compact Split Table:**
    | Lang | Train (Balanced) | Val (Clean) | Held-Out Test (Clean) | Raw / Norm / Alnum Overlap |
    |---|---:|---:|---:|---:|
    | **RU** | 59,550 | 15,232 | 15,233 | **`0 / 0 / 0` (0.00%)** |
    | **EN** | 60,660 | 15,484 | 15,484 | **`0 / 0 / 0` (0.00%)** |
  - *Near-dup audit (char TF-IDF cosine ≥ 0.95, 2K sample): `1.00%` RU / `0.85%` EN.*
- **Speaker Notes:**
  > "Our corpus merges 103.5 thousand bilingual RPG dialogue lines with 1,595 curated adversarial and colloquial voice samples. During our audit, we caught a serious flaw in an earlier prototype split: 8.2% of Russian validation rows leaked into training because oversampling occurred before splitting. We rebuilt the split pipeline from scratch: exact deduplication first, then grouping punctuation-only clones together, then a stratified 70/15/15 Train/Val/Test split, and applying rebalancing strictly inside Train. Automated assertions verify zero raw, normalized, or alphanumeric overlap across all split pairs, leaving over 15,200 untouched held-out test utterances per language."

---

### SLIDE 4 — Preprocessing, Tier-1 Pre-Gate & WordPiece Tokenization (`1:50 – 2:30`)
- **Section:** 2. Dataset & Text Preprocessing (Part 2)
- **Layout:** Top full-width clean horizontal 5-step vector pipeline diagram; Bottom two-column detail cards (Left: Tier-1 Pre-Gate & Normalization; Right: WordPiece Tokenization & Live Token Example).
- **Title:** End-to-End Text Preprocessing & Subword Tokenization
- **Top Vector Diagram:**
  `Raw Utterance` → `Tier-1 Technical Pre-Gate (< 0.05 ms)` → `Typographic Normalizer` → `WordPiece Tokenizer (max_len = 64)` → `input_ids & attention_mask`
- **Bottom-Left Card — Cleaning & Noise Defense:**
  - **Tier-1 Technical Pre-Gate (`< 0.05 ms`):** Deterministically drops empty text, pure digits/punctuation, engine tags (`<script>`, `{{var}}`), consonant-only keyboard mashing (`"asdfghjkl"`), and strings lacking any lexical anchor (Levenshtein distance ≤ 1).
  - **Typographic Normalizer (`TYPO_REPLACEMENTS`):** Unifies smart quotes, dashes (`—`, `–`), ellipses (`…`), and diacritics identically in Python & C++.
- **Bottom-Right Card — Subword WordPiece Representation:**
  - **RU (`rubert-tiny2`):** Cased WordPiece, `83,828` vocab → **`0.00%` `[UNK]`** (`0 / 15,233` Test).
  - **EN (`all-MiniLM-L6-v2`):** Uncased WordPiece, `30,522` vocab → **`0.00%` `[UNK]`** (`0 / 15,484` Test).
  - **Sequence Handling:** Truncation at `max_length = 64` (covers > 99.8% of utterances); dynamic batch padding (`pad_token_id = 0`) + explicit binary `attention_mask`.
  - **Example (Monospace Box):**
    - `"Сколько золотых за клинок?"` → `['[CLS]', 'Сколько', 'золотых', 'за', 'клинок', '?', '[SEP]']` → `input_ids: [2, 33420, 41894, 650, 72911, 35, 3]`
  - **C++ Parity:** `FNIRWordPieceTokenizer` in UE 5.8 matches Hugging Face token IDs bit-for-bit.
- **Images:** None (vector pipeline + monospace token box).
- **Speaker Notes:**
  > "Before the neural network even runs, a deterministic Tier-1 Pre-Gate filters keyboard gibberish and engine tags in under 0.05 milliseconds using vowel heuristics and a Levenshtein-1 lexical anchor check. Valid speech passes through typographic normalization into WordPiece tokenization with max length 64. Subword tokenization eliminates out-of-vocabulary failures completely — our UNK rate on both held-out test sets is zero percent — and our C++ tokenizer inside Unreal Engine matches Hugging Face token IDs bit-for-bit."

---

### SLIDE 5 — Multi-Task Transformer Architecture & Focal Loss (`2:30 – 3:45`)
- **Section:** 3. Model Architecture & Design
- **Layout:** Left 50% = Clean vector block diagram of `MultiHeadTransformer` (`Input IDs + Mask → Pretrained Encoder → Pooling ([CLS] / Mean) → Dropout(0.2) → [Intent MLP H→128→8] & [Sentiment MLP H→64→3] → Joint Focal Loss`); Right 50% = Backbone comparison table + Loss & Optimization card.
- **Title:** Shared-Encoder Multi-Task Transformer & Class-Weighted Focal Loss
- **Right Top — Backbone Comparison Table:**
  | Spec | Russian (`RU`) | English (`EN`) |
  |---|---|---|
  | Pretrained Backbone | `cointegrated/rubert-tiny2` | `sentence-transformers/all-MiniLM-L6-v2` |
  | Layers / Heads / Hidden $H$ | 3L / 12H / `312` | 6L / 12H / `384` |
  | Pooling (matches pretraining) | **`[CLS]` token** | **Attention-masked Mean** |
  | Trainable Params (100% fine-tuned) | **`29,255,091`** | **`22,788,363`** |
  | FP32 → INT8 ONNX Size | `111.6 MB → 28.0 MB` | `87.0 MB → 21.9 MB` |
- **Right Bottom — Loss & Training Configuration (`configs/nlu_v5_defense.json`):**
  - **Why Shared Encoder?** Predicts Intent + Sentiment in **one** forward pass (halves latency & RAM).
  - **Joint Class-Weighted Focal Loss ($\gamma = 2.0$):**
    $\mathcal{L} = \mathcal{L}_{\text{focal}}(I; w_I) + 1.0 \cdot \mathcal{L}_{\text{focal}}(S; w_S)$, with smoothed weights $w_c \propto (N / (K N_c))^{0.30}$ (clipped `[0.4, 2.5]` Intent; `[0.5, 2.0]` Sentiment) to focus gradients on hard rare classes.
  - **Optimization:** `AdamW` (`weight_decay = 0.01`), differential LRs (`5e-5` encoder, `5e-4` heads), `10%` linear warmup → linear decay, `batch_size = 128`, `epochs = 6`, grad clip `1.0`, CUDA FP16 AMP on **RTX 3080** (`67.4 s` RU / `89.1 s` EN per run, `~1.0–1.2 GB` VRAM).
- **Images:** None (native vector architecture diagram + compact table).
- **Speaker Notes:**
  > "Our MultiHeadTransformer shares one compact encoder across two lightweight MLP heads — Intent and Sentiment — cutting inference cost in half. For Russian we use 3-layer RuBERT-tiny2 with CLS pooling; for English we use 6-layer MiniLM-L6 with attention-masked mean pooling, matching each backbone's pretraining objective. To handle the 75% class imbalance without hurting rare-class recall, we train with joint class-weighted Focal Loss with gamma equal to 2.0 and smoothed inverse-frequency weights. We fine-tune all parameters with AdamW and differential learning rates — 5e-5 for the encoder and 5e-4 for the heads — completing a full run in just 67 to 89 seconds on an RTX 3080."

---

### SLIDE 6 — Training Dynamics, Checkpoint Selection & 3-Seed Stability (`3:45 – 4:45`)
- **Section:** 4. Training & Experimental Measurements
- **Layout:** Top 60% = Side-by-side charts `02_learning_curves_ru.png` (left) and `03_learning_curves_en.png` (right); Bottom 40% = Checkpoint Rule card (left) + 3-Seed Stability table (right).
- **Title:** Learning Curves, Validation Checkpoint Rule & 3-Seed Stability
- **Images to Embed (Top, Side-by-Side):**
  - Left: `results/plots/02_learning_curves_ru.png`
  - Right: `results/plots/03_learning_curves_en.png`
- **Bottom-Left — Checkpoint Selection & Generalization:**
  - **Rule (strictly on Validation):** Maximize `0.65 · Val Intent Macro-F1 + 0.35 · Val Sent Macro-F1` + Early Stopping (`patience = 3`). Held-Out Test touched **once** after restoration.
  - **RU (Best Epoch 5):** `val_loss = 0.2213` vs `test_loss = 0.2193` — stops right before Epoch 6 uptick (`0.2231`), zero overfitting.
  - **EN (Best Epoch 6):** `val_loss` nudges `0.1338 → 0.1454` (Focal-loss confidence sharpening) while Val Macro-F1 rises steadily (`0.9025 → 0.9161`) and `test_loss = 0.1339`.
- **Bottom-Right — 3-Seed Stability (`seeds = 42, 123, 2026`, Held-Out Test, RTX 3080):**
  | Lang | Test Intent Macro-F1 (`mean ± std`) | Test Intent Acc | Test Sent Macro-F1 | Train Time / Run |
  |---|---:|---:|---:|---:|
  | **RU** | **`0.8567 ± 0.0016`** | `92.79% ± 0.08%` | `0.8360 ± 0.0028` | `67.4 s` (`989 MB` VRAM) |
  | **EN** | **`0.9285 ± 0.0029`** | `96.32% ± 0.14%` | `0.8959 ± 0.0005` | `89.1 s` (`1.23 GB` VRAM) |
- **Speaker Notes:**
  > "These learning curves plot training and validation Focal Loss alongside validation Macro-F1 across 6 epochs. We select checkpoints strictly on validation using a fixed weighted Macro-F1 score and evaluate the held-out test set only once afterward. On Russian, validation loss bottoms out at Epoch 5 and slightly rises at Epoch 6, so our rule cleanly picks Epoch 5 — with held-out test loss matching validation loss at 0.219 versus 0.221. Repeating training across three independent seeds — 42, 123, and 2026 — confirms tight stability with standard deviations under 0.003 Macro-F1 on every head."

---

### SLIDE 7 — Apples-to-Apples Held-Out Test Benchmark vs. Baselines (`4:45 – 5:50`)
- **Section:** 5. Evaluation & Baseline Comparison (Part 1)
- **Layout:** Top 52% = Embedded chart `04_baseline_comparison.png`; Bottom 48% = Compact Unified Benchmark Table (EN + RU highlights) + Honest Takeaway callout. *(Keep `09_per_class_f1_comparison.png` on Appendix A1 or as a small right inset if space permits — better to keep Slide 7 uncluttered with `04_baseline_comparison.png` large and legible!)*
- **Title:** Held-Out Test Benchmark: 5 Models Trained & Evaluated on Identical Clean Splits
- **Image to Embed (Top):** `results/plots/04_baseline_comparison.png`
- **Bottom Compact Table (Held-Out Test: `n = 15,484` EN; `n = 15,233` RU; 1,000-resample 95% Bootstrap CI):**
  | Model (Same Leak-Free Splits) | EN Int F1 [95% CI] | EN Sent F1 | RU Int F1 [95% CI] | RU Sent F1 | RU PR-AUC | RU p50 (ms) | RU Size |
  |---|---|---:|---|---:|---:|---:|---:|
  | Dummy (Most Frequent) | `0.1076` `[.107,.108]` | `0.2826` | `0.1077` `[.107,.108]` | `0.2822` | `0.1250` | `0.001` | `0 MB` |
  | TF-IDF (`char 2–5`) + LogReg | `0.8378` `[.828,.848]` | `0.8090` | `0.8234` `[.814,.834]` | `0.8044` | `0.8972` | `0.58` | `14.5 MB` |
  | TF-IDF (`word+char`) + LinearSVC | `0.8778` `[.869,.887]` | `0.8350` | `0.8546` `[.846,.863]` | `0.8193` | `0.9113` | `4.85` | `40.9 MB` |
  | **Transformer v5 FP32** | **`0.9285`** `[.922,.935]` | **`0.8957`** | **`0.8570`** `[.848,.866]` | **`0.8337`** | `0.9308` | `2.10` | `111.6 MB` |
  | **Transformer v5 INT8 ONNX** | **`0.9241`** `[.918,.930]` | **`0.8894`** | **`0.8594`** `[.850,.868]` | **`0.8347`** | **`0.9309`** | **`0.59`** | **`28.0 MB`** |
- **Key Honest Takeaway (Bottom Strip):**
  - **EN (`MiniLM-L6`):** Decisively beats all baselines (`+4.6–5.1 pp` over LinearSVC, `+8.6–9.1 pp` over LogReg; non-overlapping CIs; `0.9735` PR-AUC).
  - **RU (`rubert-tiny2`, 3 layers):** Beats LogReg by **`+3.60 pp`** (non-overlapping CI). Matches heavy `40.9 MB` LinearSVC within overlapping CIs on Intent F1 (LinearSVC edges Acc `93.3%` vs `92.9%` & ECE), while winning clearly on **Sentiment F1 (`+1.54 pp`)**, **PR-AUC (`+1.96 pp`)**, **`8.17×` faster latency (`0.59 ms`)**, and **`32%` smaller RAM**.
- **Speaker Notes:**
  > "All three classical baselines — Dummy, TF-IDF Logistic Regression, and calibrated word-plus-char LinearSVC — were trained from scratch on the exact same leak-free 70% split and tested on the exact same 15% held-out split. On English, our 6-layer MiniLM decisively beats LinearSVC by over 4.6 to 5.1 points and LogReg by nearly 9 points, with zero confidence interval overlap. On Russian, we chose an ultra-compact 3-layer RuBERT-tiny2 to stay under 1 millisecond: it beats LogReg by 3.6 points and matches LinearSVC within overlapping CIs on Intent F1 — LinearSVC still edges accuracy and calibration — while our Transformer wins clearly on Sentiment F1 by 1.54 points, PR-AUC by 1.96 points, running 8.2 times faster with 32% less memory."

---

### SLIDE 8 — Quantization Efficiency & Real-Time Deployment (`5:50 – 6:35`)
- **Section:** 5. Evaluation & Efficiency (Part 2)
- **Layout:** Top 60% = Embedded chart `10_efficiency_fp32_vs_int8.png`; Bottom 40% = 3 concise engineering callout cards (Compression & Latency, Numerical Parity & Threading, UE 5.8 Memory Budget).
- **Title:** Dynamic INT8 ONNX Quantization & Production Frame Budget
- **Image to Embed (Top):** `results/plots/10_efficiency_fp32_vs_int8.png`
- **Bottom 3 Cards:**
  1. **4× Smaller, 3–3.5× Faster (`batch=1`):**
     - **RU:** `111.6 → 28.0 MB` (`3.99×`), p50 CPU `2.10 → 0.59 ms` (`3.53×`), **`99.21%`** FP32–INT8 agreement.
     - **EN:** `87.0 → 21.9 MB` (`3.97×`), p50 CPU `5.36 → 1.78 ms` (`3.02×`), **`98.15%`** FP32–INT8 agreement.
  2. **Parity & Threading Transparency:**
     - FP32 PyTorch ↔ ONNX verified `max|diff| <= 1e-4` before INT8 quantization.
     - ONNX INT8 is pinned to **`1` CPU thread** (matching UE5's real-time frame budget), while PyTorch used `16` threads—explaining why 1-thread ONNX wins `3–3.5×` on real-time `batch=1` latency while 16-thread PyTorch shows higher `batch=64` bulk throughput.
  3. **Zero-HTTP UE 5.8 Architecture:**
     - Single `UNIRBrainSubsystem` (`UGameInstanceSubsystem`) serves every NPC in the world (`~31 MB` total NLU+DDM RAM, `< 5 ms` total latency, 0 Python/HTTP overhead).
- **Speaker Notes:**
  > "To run offline inside Unreal Engine without Python or cloud calls, we verify PyTorch-to-ONNX numerical parity within 1e-4 and apply dynamic INT8 quantization. Quantization shrinks both models 4× down to 22–28 megabytes and cuts single-utterance CPU latency 3 to 3.5× down to 0.59 milliseconds for Russian and 1.78 milliseconds for English, keeping over 98–99% prediction agreement. Notice on the middle chart: ONNX is intentionally pinned to 1 CPU thread to fit Unreal Engine's game loop, while PyTorch uses 16 CPU threads — so 1-thread ONNX dominates real-time single-utterance latency while 16-thread PyTorch gets higher bulk batch-64 throughput."

---

### SLIDE 9 — Error Analysis, Tier-2 DROP Gate & External Holdout (`6:35 – 7:30`)
- **Section:** 5. Error Analysis & Limitations
- **Layout:** Top 52% = Side-by-side charts `05_confusion_matrix_ru.png` (left) and `11_confidence_threshold_sweep.png` (right); Bottom 48% = Compact Real Test Error Examples Table + External Holdout Honest Finding.
- **Title:** Error Analysis, Selective Accuracy Calibration & Domain Shift
- **Images to Embed (Top, Side-by-Side):**
  - Left: `results/plots/05_confusion_matrix_ru.png`
  - Right: `results/plots/11_confidence_threshold_sweep.png`
- **Bottom-Left — Real Held-Out Test Examples (from `error_analysis.json`):**
  | Lang | Utterance (Held-Out Test) | True → Pred | Conf / Margin | Failure / Gate Pattern |
  |---|---|---|---:|---|
  | RU | *"Привет, Баг. У меня тут материал из «Компэки плаза»..."* | `quest → greeting` | 98.6% / 98.1% | Compound multi-intent |
  | RU | *"Меня на это не купишь."* ("Can't buy me with that") | `other → trade` | 95.4% / 91.0% | Idiomatic lexical trap |
  | RU | *"Пока ничего."* ("Nothing for now") | `other → farewell` | 59.8% / 20.0% | **Caught by Tier-2 DROP** |
  | EN | *"I will think about it for now."* | `other → farewell` | 53.9% / 8.0% | **Caught by Tier-2 DROP** |
- **Bottom-Right — Calibration & Honest External Holdout:**
  - **Top Confusion:** `other → farewell` (`20.3%` RU / `23.8%` EN of intent errors; price of Focal Loss boosting rare-class recall to `87–96%`).
  - **Tier-2 Gate (`conf ≥ 0.75, margin ≥ 0.45`):** Lifts selective accuracy to **`98.55%`** (EN, `92.0%` cov.) and **`98.16%`** (RU, `80.4%` cov.); dropped slice has `~30%` error density.
  - **External Human Holdout (`test_clean.csv`, `n=676/680`):** `0.611` EN (`+4.1 pp` vs LogReg) / `0.553` RU Macro-F1 — honestly exposes **silver-to-gold annotation shift** between XLM-R teacher labels and strict human labels.
- **Speaker Notes:**
  > "Looking at the confusion matrix, our top remaining error mode is `other` predicted as `farewell` — roughly 20 to 24 percent of errors — an intentional trade-off from Focal Loss maximizing rare-class recall. Concrete test errors show three causes: compound multi-intent sentences, idiomatic metaphors like 'you can't buy me' triggering trade, and the Russian homonym 'пока'. Crucially, our Tier-2 confidence-and-margin gate catches uncertain boundary cases like 'Пока ничего' and boosts selective accuracy above 98.1% on both languages. Finally, our zero-overlap external human holdout scores 0.611 EN and 0.553 RU Macro-F1, transparently exposing silver-to-gold label shift as our top target for future active-learning relabeling."

---

### SLIDE 10 — Downstream Module: Decision Diffuser Model (`7:30 – 8:15`)
- **Section:** 6. Downstream Integration (15% Focus)
- **Layout:** Left 42% = DDM architecture & game-state conditioning bullets; Right 58% = Embedded chart `12_ddm_convergence.png`.
- **Title:** Closing the Loop: Conditional Diffusion Tactical Planner (DDM)
- **Image to Embed (Right):** `results/plots/12_ddm_convergence.png`
- **Left Column Content:**
  - **Role:** Maps 21-d conditioning vector $c \in \mathbb{R}^{21}$ (`8` NLU intent probs + `3` sentiment probs + `10` normalized game-state scalars: HP, weapon status, courage, aggression, safe zone, distance) → coherent **4-step × 16-action** tactical plan (e.g., `LOOK → READY_WEAPON → WARN → ATTACK`).
  - **Compact 1D-CNN Diffusion (`TrajectoryDiffusionNet`):**
    - `115,984` trainable params, 3 residual temporal conv blocks (`hidden = 64`), `10%` condition dropout for Classifier-Free Guidance (`cfg_scale = 1.5`).
    - Unrolled `6`-step DDIM exported to **`0.57 MB` INT8 ONNX** (`2.96 ms` p50 CPU).
  - **Verified Evaluation (`10,000` Synthetic Validation Scenarios, `seed = 42`):**
    - **`28.89×` MSE loss reduction** (`1.1615 → 0.0402`, Best Epoch 18, `43.7 s` on RTX 3080).
    - **`100.00%` Action Validity Rate (AVR)** (`0` unarmed weapon / coward / safe-zone violations via `TransitionValidator`).
    - **`93.35%` Condition Adherence** | `18.59%` Smoothness (multi-stage escalation).
- **Speaker Notes:**
  > "Briefly, how does our NLU drive real autonomous NPC behavior? Its output probabilities concatenate with 10 game-state features — like weapon status, safe zones, and courage — into a 21-dimensional vector conditioning our lightweight Decision Diffuser Model. With just 116 thousand parameters and 6 unrolled DDIM steps in a 0.57-megabyte ONNX graph, DDM achieves a 28.9× denoising MSE reduction and 100% Action Validity Rate across 10,000 synthetic validation trajectories in under 3 milliseconds, ensuring an unarmed NPC never draws a nonexistent weapon."

---

### SLIDE 11 — Live Demo: End-to-End Pipeline Inspection (`8:15 – 9:30`)
- **Section:** 6. Live Demo (Section 2.6 PDF)
- **Layout:** Left 58% = Dark-themed monospace terminal box showing an actual verified `--explain` output (backup visual + guide for audience); Right 42% = Live Demo Checklist (3 unseen test probes: EN Threat, RU Trade, Gibberish OOD + UE 5.8).
- **Title:** Live Demo — Live Pipeline Inspection on Unseen Inputs
- **Left Column — Verified CLI `--explain` Trace (Monospace Terminal Visual):**
  ```text
  $ python code/nir-classification.py en v5 --explain --phrase \
      "Hand over your gold or you won't leave this alley alive!"

  [1] Raw Input        : "Hand over your gold or you won't leave this alley alive!"
  [2] Normalized Text  : "hand over your gold or you won't leave this alley alive!"
  [3] WordPiece Tokens : ['[CLS]', 'hand', 'over', 'your', 'gold', 'or', 'you',
                          'won', "'", 't', 'leave', 'this', 'alley', 'alive', '!', '[SEP]'] (16/64)
  [4] input_ids        : [101, 2192, 2058, 2115, 2751, 2030, 2017, 2180, 1005, 1056, ...]
  [5] attention_mask   : [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  [6] Intent (Top-3)   : threat (98.8%) | other (1.0%) | farewell (0.1%)
      -> Selected      : threat (conf=98.8%, margin=97.8%)
  [7] Sentiment (Top-3): aggressive (98.9%) | neutral (1.0%) | friendly (0.1%)
  [8] Tier-2 Gate      : VALID
  ```
- **Right Column — Live Demo Script (Instructor-Provided or Unseen Examples):**
  1. **Unseen EN Phrase (CLI `--explain`):** Ask examiner for any phrase → inspect tokens, IDs, mask, probabilities, margin, gate.
  2. **Unseen RU Phrase (CLI / Web Pipeline Inspector):** `"Сколько золотых ты хочешь за этот клинок?"` → `trade (96.5%)`, `margin 94.3%`, **`1.72 ms`**.
  3. **OOD Gibberish Test (Web Sandbox):** `"asdfghjk 12345"` → Tier-1 Pre-Gate `DROP` in **`< 0.05 ms`** + safe in-character NPC fallback reply.
  4. **Unreal Engine 5.8 Native C++ (if open):** Offline speech/text → NLU + DDM → live NPC animation & dialogue.
- **Images:** None (crisp terminal trace graphic + numbered live steps).
- **Speaker Notes:**
  > "Now let's run the pipeline live on unseen phrases — feel free to give me any English or Russian sentence! In `--explain` mode you can inspect every transformation live: raw input, normalization, WordPiece subwords, exact `input_ids`, `attention_mask`, Top-3 intent and sentiment probabilities, confidence margin, Tier-2 gate decision, and CPU latency. Next, let's test a Russian trade phrase and keyboard gibberish in the Web Sandbox to see Tier-1 drop noise in under 0.05 milliseconds."

---

### SLIDE 12 — Summary, Limitations & Future Work (`9:30 – 10:00`)
- **Section:** 6. Conclusion
- **Layout:** Top 3 impact summary pillars (Methodological Rigor, Real-Time NLP Performance, End-to-End Engineering); Bottom 2-column box (Key Limitations vs. Concrete Future Work) + Contact / GitHub footer.
- **Title:** Key Contributions, Limitations & Next Steps
- **Top 3 Pillars:**
  1. **Evidence-Based NLP Rigor:** `0.00%` verified cross-split leakage (`70/15/15`), 5-model apples-to-apples Held-Out Test benchmark, 95% Bootstrap CIs, 3-seed stability (`std ≤ 0.0029`), honest external holdout audit.
  2. **Real-Time Bilingual Performance:** **`0.9241` EN** (`+4.6 pp` vs LinearSVC) & **`0.8594` RU** Intent Macro-F1 in **INT8 ONNX** (`0.59–1.78 ms` p50 CPU, `22–28 MB`), **`98.2–98.6%`** selective accuracy with Tier-2 gate.
  3. **Production Reproducibility:** One-command GPU reproduction (`run_gpu_defense_pipeline.py`), CLI `--explain`, FastAPI + `whisper.cpp`, and native C++ UE 5.8 plugin (`344/344` C++ + `61/61` core Python tests passing).
- **Bottom-Left — Limitations:**
  - Single-label formulation struggles on compound multi-intent utterances.
  - Silver-to-gold annotation shift (`~25–30 pp` drop on external human `test_clean.csv`).
  - 3-layer RU `rubert-tiny2` trades capacity (overlapping Intent CI vs LinearSVC, higher ECE `0.067`) for `< 1 ms` latency.
- **Bottom-Right — Future Work:**
  - Multi-label intent head (`BCEWithLogitsLoss`) for compound player utterances.
  - Temperature scaling calibration to cut RU ECE (`0.067 → < 0.025`).
  - Active-learning human relabeling of top ~2,000 margin-uncertain boundary cases + 6-layer RU encoder option.
- **Footer:** **Thank you — Ready for Technical Questions!** · `github.com/XJoyken/NIR` · `huggingface.co/XJoyken/nir-classification-models`
- **Images:** None.
- **Speaker Notes:**
  > "To summarize: we delivered a leak-free, reproducible bilingual NLU and diffusion planning pipeline that meets strict academic evaluation standards and runs completely offline in under 2 milliseconds on CPU inside Unreal Engine 5.8. We transparently analyzed remaining limits — compound utterances, RU calibration, and silver-to-gold label shift — which directly guide our next steps: multi-label heads, temperature scaling, and active-learning relabeling. Thank you, I'm happy to answer your questions."

---

## 4. Optional Q&A Appendix Slides (Hidden Backup — Show Only If Examiner Asks!)

### APPENDIX SLIDE A1 — Per-Class Intent F1 & EN Confusion Matrix
- **Title:** Backup — Per-Class Intent Performance & EN Confusion Matrix
- **Images to Embed (Side-by-Side):**
  - Left: `results/plots/09_per_class_f1_comparison.png`
  - Right: `results/plots/06_confusion_matrix_en.png`
- **Key Talking Points (for Q&A):**
  - Shows high rare-class recall (`87–96%` RU / `92–96%` EN) across `threat`, `trade`, `lore`, `quest`, `gratitude`.
  - Transparently shows that on RU, LinearSVC edges `rubert-tiny2` on 4 lexical classes (`greeting`, `threat`, `farewell`, `other`) while `rubert-tiny2` wins clearly on semantic `lore` (`0.88` vs `0.82`) and `quest` (`0.86` vs `0.81`).

### APPENDIX SLIDE A2 — One-vs-Rest ROC & Precision-Recall Curves (RU & EN)
- **Title:** Backup — Threshold-Independent Ranking Quality (ROC-AUC & PR-AUC)
- **Images to Embed (Side-by-Side):**
  - Left: `results/plots/07_roc_pr_curves_ru.png` (`Macro ROC = 0.9920`, `Macro PR-AUC = 0.9309`)
  - Right: `results/plots/08_roc_pr_curves_en.png` (`Macro ROC = 0.9968`, `Macro PR-AUC = 0.9735`)
- **Key Talking Points (for Q&A):**
  - Even on RU where point-threshold Intent Macro-F1 overlaps with LinearSVC, threshold-independent **PR-AUC (`0.9309` vs `0.9113`, `+1.96 pp`)** proves superior probability ranking across rare classes.
