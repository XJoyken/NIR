# NIR — NPC Intent Router & Decision Diffuser Model

**Real-Time Bilingual Multi-Task NLU (`v5`) + Conditional Diffusion Tactical Planner (`DDM`) for Autonomous Game NPCs (Unreal Engine 5.8, FastAPI, CLI)**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20%2F%202.14-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime INT8](https://img.shields.io/badge/ONNX%20Runtime-1.31.1%20INT8-005ced.svg)](https://onnxruntime.ai/)
[![Unreal Engine 5.8](https://img.shields.io/badge/Unreal%20Engine-5.8%20Native%20C%2B%2B-313131.svg)](https://www.unrealengine.com/)

---

## 1. Overview & Motivation

Modern video games still rely on rigid, pre-scripted dialogue trees where players pick from fixed options. **NIR (NPC Intent Router)** enables free-form natural language interaction (text or live voice) with autonomous Non-Player Characters (NPCs) under strict real-time frame-time and memory budgets (< 5 ms CPU latency, ~31 MB RAM for the entire game, 100% offline):

1. **Multi-Task NLU Router (`v5`, Primary NLP Contribution):** Jointly classifies free-form **Russian (`ru`)** and **English (`en`)** utterances into **8 gameplay intents** (`farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`) and **3 sentiment tones** (`aggressive`, `friendly`, `neutral`) using compact fine-tuned Transformers (`cointegrated/rubert-tiny2` for RU; `sentence-transformers/all-MiniLM-L6-v2` for EN) trained with class-weighted **Focal Loss ($\gamma = 2.0$)** on **leak-free 70/15/15 splits** and deployed as **dynamic INT8 ONNX**.
2. **2-Tier OOD / Noise Rejection Gate:** A < 0.05 ms deterministic Tier-1 lexical pre-gate rejects keyboard gibberish and code tags, followed by a Tier-2 confidence + margin gate ($\theta_{\text{conf}} = 0.75, \theta_{\text{margin}} = 0.45$) with sentiment-aware aggression override that elevates selective accuracy above **98.1%** on both languages.
3. **Decision Diffuser Model (`DDM`, Downstream Application):** A lightweight 116K-parameter conditional 1D-CNN diffusion planner (`6`-step unrolled DDIM, `0.57 MB` INT8 ONNX, `2.96 ms` CPU) maps the 21-dimensional vector (NLU intent + sentiment + 10-d game state) to a coherent 4-step tactical NPC action trajectory (`100.0%` Action Validity Rate across 10,000 validation scenarios).
4. **Native Deployment:** Runs locally via CLI (`--explain` inspection mode), FastAPI Web Sandbox + `whisper.cpp` ASR, and a zero-HTTP native C++ Unreal Engine 5.8 plugin (`plugins/NIRDecisionEngine`).

---

## 2. Clean Held-Out Test Results (0.00% Cross-Split Leakage)

All models are trained strictly on the deduplicated **Train (70%)** split, tuned strictly on **Validation (15%)**, and evaluated **once** on the untouched **Held-Out Test (15%)** split (`n = 15,233` RU; `n = 15,484` EN) with **0 exact raw, 0 normalized, and 0 punctuation-stripped overlaps**.

### English (`EN`, Held-Out Test `n = 15,484`)

| Model | Intent Macro-F1 (95% CI) | Intent Acc | Sent Macro-F1 | Intent ROC-AUC | Intent PR-AUC | CPU p50 (ms) | Size (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Dummy (Most Frequent) | 0.1076 `[0.1071, 0.1081]` | 75.58% | 0.2826 | 0.5000 | 0.1250 | 0.001 | 0.00 |
| TF-IDF (`char 2–5`) + LogReg | 0.8378 `[0.8279, 0.8484]` | 92.65% | 0.8090 | 0.9890 | 0.9071 | 0.577 | 11.85 |
| TF-IDF (`word+char`) + LinearSVC | 0.8778 `[0.8693, 0.8865]` | 94.25% | 0.8350 | 0.9931 | 0.9350 | 4.757 | 40.14 |
| **Transformer v5 FP32 (`MiniLM-L6`)** | **0.9285** `[0.9222, 0.9345]` | **96.28%** | **0.8957** | **0.9974** | **0.9776** | 5.356 | 86.97 |
| **Transformer v5 INT8 ONNX (Prod)** | **0.9241** `[0.9176, 0.9302]` | **96.11%** | **0.8894** | **0.9968** | **0.9735** | **1.776** | **21.90** |

### Russian (`RU`, Held-Out Test `n = 15,233`)

| Model | Intent Macro-F1 (95% CI) | Intent Acc | Sent Macro-F1 | Intent ROC-AUC | Intent PR-AUC | CPU p50 (ms) | Size (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Dummy (Most Frequent) | 0.1077 `[0.1072, 0.1083]` | 75.74% | 0.2822 | 0.5000 | 0.1250 | 0.001 | 0.00 |
| TF-IDF (`char 2–5`) + LogReg | 0.8234 `[0.8135, 0.8335]` | 92.33% | 0.8044 | 0.9868 | 0.8972 | 0.577 | 14.45 |
| TF-IDF (`word+char`) + LinearSVC | 0.8546 `[0.8456, 0.8634]` | 93.34% | 0.8193 | 0.9878 | 0.9113 | 4.854 | 40.94 |
| **Transformer v5 FP32 (`rubert-tiny2`)** | **0.8570** `[0.8476, 0.8660]` | 92.75% | **0.8337** | **0.9921** | **0.9308** | 2.095 | 111.62 |
| **Transformer v5 INT8 ONNX (Prod)** | **0.8594** `[0.8501, 0.8682]` | **92.90%** | **0.8347** | **0.9920** | **0.9309** | **0.594** | **27.99** |

- **Multi-Seed Stability (3 seeds: `42, 123, 2026` on RTX 3080):**
  - **EN:** Intent Macro-F1 **`0.9285 ± 0.0029`**, Intent Acc **`96.32% ± 0.14%`**, Sentiment Macro-F1 **`0.8959 ± 0.0005`**.
  - **RU:** Intent Macro-F1 **`0.8567 ± 0.0016`**, Intent Acc **`92.79% ± 0.08%`**, Sentiment Macro-F1 **`0.8360 ± 0.0028`**.
- **Baseline Takeaway:** On **EN**, Transformer v5 decisively beats every baseline (`+4.6–5.1 pp` over LinearSVC, `+8.6–9.1 pp` over LogReg, non-overlapping 95% CIs). On **RU**, 3-layer `rubert-tiny2` INT8 beats LogReg by `+3.60 pp` and matches LinearSVC within overlapping 95% CIs on Intent Macro-F1 (`0.8594` vs `0.8546`) while winning on **Sentiment Macro-F1 (`+1.54 pp`)**, **PR-AUC (`+1.96 pp`)**, **`8.17×` faster latency (`0.59 ms` vs `4.85 ms`)**, and **`32%` smaller size (`28.0 MB` vs `40.9 MB`)**.
- **INT8 Quantization Efficiency:** `3.99×` smaller & `3.53×` faster single-utterance CPU latency on RU (`0.59 ms` p50, `99.21%` FP32-INT8 agreement); `3.97×` smaller & `3.02×` faster on EN (`1.78 ms` p50, `98.15%` agreement). *(ONNX Runtime INT8 is pinned to 1 CPU thread to match UE5 frame budgets.)*
- **Tier-2 Confidence/Margin Gate (`θ_conf = 0.75, θ_margin = 0.45`):** Raises selective Intent Accuracy to **`98.55%`** (EN, `91.99%` coverage) and **`98.16%`** (RU, `80.37%` coverage).
- **Downstream DDM (`115,984` params, `0.569 MB` INT8 ONNX):** `28.89×` denoising MSE loss reduction (`1.1615 → 0.0402`), **`100.00%` Action Validity Rate** (`0` violations / `10,000` val trajectories), **`93.35%` Condition Adherence**, **`2.96 ms` p50 CPU latency**.

![Baseline Comparison on Clean Held-Out Test](results/plots/04_baseline_comparison.png)

---

## 3. Quick Start

### Environment Setup

```bash
git clone git@github.com:XJoyken/NIR.git
cd NIR
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Download Pretrained Weights (Hugging Face)

Model binaries (`*.pt`, `*.pkl`, `*.onnx`, `*.bin`) are excluded from git and hosted on Hugging Face ([XJoyken/nir-classification-models](https://huggingface.co/XJoyken/nir-classification-models)):

```bash
python code/download_weights.py --version v5
```

### Live Demo 1 — CLI Pipeline Inspector (`--explain`)

Shows the complete live NLP transformation (**Raw Input → Normalized Text → WordPiece Tokens → `input_ids` → `attention_mask` → Top-3 Intent & Sentiment Probabilities → Margin → Tier-2 Gate → Latency**):

```bash
# Single unseen English phrase
python code/nir-classification.py en v5 --explain --phrase "Drop your weapon or you'll regret it!"

# Single unseen Russian phrase
python code/nir-classification.py ru v5 --explain --phrase "Сколько золотых ты хочешь за этот клинок?"

# Interactive REPL with live language switching (:lang en / :lang ru) and :explain on/off
python code/nir-classification.py en v5 --explain
```

### Live Demo 2 — Interactive FastAPI Web Sandbox (NLU + Pipeline Inspector + DDM + Whisper ASR)

```bash
uvicorn code.web.app:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 in your browser and expand "Pipeline Inspector"
```

---

## 4. Full Reproducibility Pipeline

Every split, trained weight, metric, and plot in this repository is 100% reproducible from source data with fixed seed `42`:

```bash
# Option A: Run the entire end-to-end training, ONNX export, evaluation & plotting pipeline
python code/run_gpu_defense_pipeline.py

# Option B: Run each stage individually
python code/prepare_defense_splits.py --config configs/nlu_v5_defense.json
python code/run_multiseed_defense.py --config configs/nlu_v5_defense.json
python code/export_nlu_onnx.py --version v5 --lang both
python code/ddm/train_diffuser.py --seed 42 --epochs 20
python code/ddm/export_onnx.py
python code/evaluate_defense.py --config configs/nlu_v5_defense.json
python code/generate_defense_plots.py
```

### Verification & Regression Tests

```bash
# Core Python unit, pre-gate, adversarial stress, DDM, and Web API suites (61/61 tests)
pytest code/test_pregate_and_audit.py code/test_adversarial_stress.py code/test_ue_plugin_sync.py code/ddm/test_constants.py code/ddm/test_diffuser_forward.py code/web/test_web_api.py -k "not asr and not transcribe"

# Optional: Local whisper.cpp ASR Web API tests (11 tests; requires local GGML Whisper model & native Metal/CPU runtime)
pytest code/web/test_web_api.py -k "asr or transcribe"

# Colloquial Russian voice diagnostic smoke cases on INT8 ONNX (21/25 strict pass; 4 safely dropped by Tier-2 gate)
python code/verify_nlu_voice_cases.py

# Unreal Engine 5.8 C++ plugin offline mock tests (344/344 tests)
clang++ -std=c++17 \
  -Iplugins/NIRDecisionEngine/Tests -Iplugins/NIRDecisionEngine/Tests/Include \
  -Iplugins/NIRDecisionEngine/Source/NIRDecisionEngine/Public \
  -Iplugins/NIRDecisionEngine/Source/NIRDecisionEngine/Private \
  -o /tmp/test_sync plugins/NIRDecisionEngine/Tests/Test_NIRPluginSync.cpp && /tmp/test_sync
```

---

## 5. Documentation & Artifacts Map

| Document / Directory | Description |
|---|---|
| [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) | Full academic report (problem statement, baselines, leakage audit, training curves, held-out test metrics, error analysis, limitations, ethics) |
| [docs/TECHNICAL_DOCS.md](docs/TECHNICAL_DOCS.md) | System architecture (Mermaid), model/tokenizer specs, configs, reproducibility, FastAPI & UE5 C++ deployment guide |
| [docs/DATASET_CARD.md](docs/DATASET_CARD.md) | Dataset provenance, licensing, 8+3 taxonomy, noise cleaning, split distributions, and 0.00% leakage proof |
| [docs/PRESENTATION_SLIDES.md](docs/PRESENTATION_SLIDES.md) | 12-slide 10-minute defense deck outline with per-slide timing, figure mapping, and speaker notes |
| [docs/SLIDES_GENERATION_BRIEF.md](docs/SLIDES_GENERATION_BRIEF.md) | Complete self-contained AI presentation generator brief (all slide content, verified tables, visual layout specs, and exact image manifest) |
| [docs/DEFENSE_QA_GUIDE.md](docs/DEFENSE_QA_GUIDE.md) | Comprehensive Q&A preparation guide mapped to exact files and line numbers |
| [configs/nlu_v5_defense.json](configs/nlu_v5_defense.json) | Canonical experiment configuration (hyperparameters, seeds, split ratios, thresholds) |
| [results/defense/](results/defense/) | Verified JSON artifacts (`splits_summary.json`, `multiseed_results.json`, `benchmark_results.json`, `error_analysis.json`, `ddm_results.json`) |
| [results/plots/](results/plots/) | All 12 publication-quality 300 DPI figures (`01_class_distribution.png` .. `12_ddm_convergence.png`) |
| [plugins/NIRDecisionEngine/](plugins/NIRDecisionEngine/) | Native C++ Unreal Engine 5.8 plugin (ONNX Runtime INT8 + WordPiece + whisper.cpp + Silero VAD + DDM) |

---

## 6. Repository Structure

```text
NIR/
├── configs/
│   └── nlu_v5_defense.json           # Canonical hyperparameters, seeds, split & eval config
├── code/
│   ├── prepare_defense_splits.py     # Leak-free 70/15/15 split builder & leakage auditor
│   ├── transformer_model_def.py      # MultiHeadTransformer (RuBERT-tiny2 / all-MiniLM-L6-v2)
│   ├── model_def.py                  # FocalLoss & legacy Bi-GRU/CNN architectures (v1-v3)
│   ├── run_transformer_v5.py         # Full-logging NLU v5 fine-tuning pipeline
│   ├── run_multiseed_defense.py      # 3-seed stability runner (42, 123, 2026)
│   ├── run_gpu_defense_pipeline.py   # One-command GPU end-to-end orchestrator
│   ├── export_nlu_onnx.py            # FP32 & dynamic INT8 ONNX export + parity verifier
│   ├── evaluate_defense.py           # 5-model held-out test benchmark + CI + error analysis
│   ├── generate_defense_plots.py     # 12 publication-quality 300 DPI plots
│   ├── nir-classification.py         # CLI & interactive REPL with --explain inspection mode
│   ├── demo_e2e_pipeline.py          # Tier-1 Pre-Gate + NLU INT8 + Tier-2 Gate + DDM + Validator
│   ├── ddm/                          # Decision Diffuser Model (train, evaluate, export ONNX)
│   ├── asr/                          # whisper.cpp local ASR engine
│   ├── web/                          # FastAPI backend & interactive HTML/JS sandbox
│   └── versions/                     # Historical evolution logs (v1 → v5)
├── data/                             # Curated adversarial & colloquial voice datasets + DDM .npz
├── docs/                             # Academic Report, Tech Docs, Dataset Card, Slides, Q&A
├── plugins/NIRDecisionEngine/        # Native C++ Unreal Engine 5.8 plugin + 344 mock tests
├── results/
│   ├── defense/                      # Verified benchmark, multi-seed, split & error JSON logs
│   └── plots/                        # 12 high-resolution defense figures
├── scripts/                          # UE5 plugin & model sync helper scripts
└── requirements.txt                  # Exact pinned Python dependencies
```
