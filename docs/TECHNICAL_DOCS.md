# Technical Documentation — NIR (`v5`) + DDM Architecture & Engineering Guide

This document specifies the end-to-end software architecture, preprocessing/tokenization pipeline, model configurations, reproducibility instructions, API contracts, and native Unreal Engine 5.8 deployment for **NIR (NPC Intent Router)**.

---

## 1. End-to-End System Pipeline & Data Flow

```mermaid
flowchart LR
    A["Player Input (Text or 16 kHz Voice)"] --> B{"Voice Input?"}
    B -- Yes --> C["whisper.cpp + Silero VAD\n(5-Stage Anti-Hallucination)"]
    B -- No --> D["Tier-1 Technical Pre-Gate\n(< 0.05 ms: Regex + Lexical Anchor)"]
    C --> D
    D -- "Junk / Gibberish" --> DROP["DROP → Safe Fallback\n+ In-Character Confusion Reply"]
    D -- "Valid Speech" --> E["Typographic Norm + WordPiece\n(max_len=64, 0% UNK on Test)"]
    E --> F["MultiHeadTransformer v5 (INT8 ONNX)\nRU: rubert-tiny2 [CLS] | EN: MiniLM-L6 [Mean]"]
    F --> G["Dual Softmax Heads\nIntent (8) + Sentiment (3)"]
    G --> H{"Tier-2 Gate\nP1 >= 0.75 & Margin >= 0.45\nor Aggressive >= 0.75"}
    H -- Fail --> DROP
    H -- Pass --> I["Condition Vector c ∈ R^21\n(8 Intent + 3 Sent + 10 GameState)"]
    I --> J["Decision Diffuser Model (DDM)\n6-Step Unrolled DDIM (INT8 ONNX, 0.57 MB)"]
    J --> K["TransitionValidator\n(SafeZone / Unarmed / Coward Masks)"]
    K --> L["4-Step Tactical Plan\n(UE 5.8 C++ Subsystem / FastAPI UI)"]
```

---

## 2. Model Specifications & Parameter Breakdown

### 2.1 Multi-Task NLU Models (`code/transformer_model_def.py`)

Both languages share the `MultiHeadTransformer` wrapper with task-specific dual MLP classification heads (`Dropout(0.2) → Linear(H, 128) → ReLU → Dropout(0.2) → Linear(128, 8)` for Intent; `Dropout(0.2) → Linear(H, 64) → ReLU → Dropout(0.2) → Linear(64, 3)` for Sentiment):

| Component / Hyperparameter | Russian (`RU`) | English (`EN`) |
|---|---|---|
| Pretrained Backbone | `cointegrated/rubert-tiny2` | `sentence-transformers/all-MiniLM-L6-v2` |
| Transformer Layers / Heads / Hidden Dim | 3 layers / 12 heads / `312` | 6 layers / 12 heads / `384` |
| Pooling Strategy | **`[CLS]` token** (matches RuBERT pretraining objective) | **Attention-masked Mean Pooling** (matches Sentence-Transformers pretraining) |
| WordPiece Vocabulary Size | `83,828` tokens | `30,522` tokens |
| Max Sequence Length | `64` tokens | `64` tokens |
| Total Parameters (`trainable` = 100%) | **`29,255,091`** | **`22,788,363`** |
| PyTorch FP32 Checkpoint Size | `111.62 MB` (`nir_model_ru.pt`) | `86.97 MB` (`nir_model_en.pt`) |
| Dynamic INT8 ONNX Size | **`27.99 MB`** (`nir_nlu_ru_int8.onnx`, `3.99×` smaller) | **`21.90 MB`** (`nir_nlu_en_int8.onnx`, `3.97×` smaller) |
| Test `[UNK]` Rate | `0.00%` (`0 / 15,233`) | `0.00%` (`0 / 15,484`) |

### 2.2 Multi-Task Loss & Optimization (`code/run_transformer_v5.py`)

- **Loss Function:** Joint class-weighted **Focal Loss** ($\gamma = 2.0$) from `code/model_def.py`:
  $$\mathcal{L} = \mathcal{L}_{\text{focal}}(\hat{y}_{\text{intent}}, y_{\text{intent}}; w_I, \gamma=2.0) + 1.0 \cdot \mathcal{L}_{\text{focal}}(\hat{y}_{\text{sent}}, y_{\text{sent}}; w_S, \gamma=2.0)$$
  where inverse-frequency class weights are smoothed via $w_c \propto (N / (K \cdot N_c))^{0.30}$, clipped (`[0.4, 2.5]` for Intent, `[0.5, 2.0]` for Sentiment), and mean-normalized to `1.0`.
- **Differential Learning Rates (`AdamW`, `weight_decay = 0.01`):**
  - Pretrained Transformer encoder: `lr = 5e-5`
  - Randomly initialized classification heads: `lr = 5e-4`
- **Schedule & Regularization:** Linear warmup (`10%` of total steps) → linear decay to `5%` of peak LR; gradient clipping `max_norm = 1.0`; CUDA FP16 mixed precision (`torch.amp.autocast` + `GradScaler`); Early Stopping (`patience = 3`).
- **Checkpoint Selection Rule:** Maximizes `0.65 * val_intent_macro_f1 + 0.35 * val_sent_macro_f1` strictly on the clean Validation split (`best_epoch = 5` for RU, `best_epoch = 6` for EN on primary seed `42`).

### 2.3 Decision Diffuser Model (`code/ddm/diffusion_model_def.py`)

- **Architecture:** `TrajectoryDiffusionNet` — conditional 1D-CNN with `3` residual temporal convolution blocks (`hidden_dim = 64`), sinusoidal timestep embeddings (`T = 100`), and `10%` condition dropout for Classifier-Free Guidance (`cfg_scale = 1.5`).
- **Input / Output:** Conditioning vector $c \in \mathbb{R}^{21}$ (`8` intent one-hot + `3` sentiment one-hot + `10` normalized game state scalars) + Gaussian noise $\tau_T \in \mathbb{R}^{4 \times 16}$ → denoised 4-step probability matrix over `16` discrete NPC actions via `6` unrolled DDIM steps (`UnrolledDDIMTrajectoryGenerator`).
- **Footprint & Speed:** `115,984` trainable parameters; `0.459 MB` PyTorch checkpoint; `0.569 MB` INT8 ONNX (`nir_diffuser_unrolled_int8.onnx`); `2.957 ms` p50 CPU latency.

---

## 3. Preprocessing & Tokenization Details

Before WordPiece tokenization (`tokenizers` Rust backend), every string passes through a deterministic typographic normalizer sequence (`TYPO_REPLACEMENTS` in `code/run_transformer_v5.py` and `code/prepare_defense_splits.py`):
- Smart ellipsis (`…` → `...`), typographic dashes (`—`, `–`, `‒` → `-`), curved quotes (`“`, `”`, `„`, `’`, `‘` → `"`, `'`), and Central European diacritics (`ß → ss`, `ł → l`, `ž → z`, `ě → e`, `ü → u`, `ö → o`, `ä → a`).
- Truncation is enabled at `max_length = 64` (covers > 99.8% of RPG utterances); dynamic batch padding uses `pad_token_id = 0` with explicit binary `attention_mask`.
- In Unreal Engine 5.8, `FNIRWordPieceTokenizer` (`plugins/NIRDecisionEngine/Source/NIRDecisionEngine/Private/NIRWordPieceTokenizer.cpp`) implements UTF-8 WordPiece matching Hugging Face token IDs bit-for-bit against `vocab_ru.txt` / `vocab_en.txt`.

---

## 4. Configuration, Environment & Reproducibility

All canonical hyperparameters are version-controlled in [configs/nlu_v5_defense.json](../configs/nlu_v5_defense.json). Deterministic seeding (`seed_everything(seed)`) fixes `random`, `numpy`, `torch`, `torch.cuda`, and `DataLoader` shuffle generators across seeds `[42, 123, 2026]`.

### Verified Hardware & Software Environments

| Environment | Hardware | OS | Python / Core Frameworks |
|---|---|---|---|
| **Training & Benchmark GPU Host** | NVIDIA GeForce RTX 3080 (10.0 GB VRAM), 16-thread x86_64 CPU | Windows 11 (`AMD64`) | Python `3.12.10`, `torch 2.6.0+cu124`, `transformers 5.18.0`, `scikit-learn 1.9.1`, `onnxruntime 1.31.1`, `numpy 2.5.3`, `pandas 3.0.6` |
| **Deployment & UE 5.8 Dev Host** | Apple Silicon (`arm64`), 16 GB Unified Memory | macOS | Python `3.12.15`, `torch 2.14.1`, `transformers 5.19.0`, `onnxruntime 1.31.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`, Unreal Engine `5.8` |

### Exact Reproduction Commands

```bash
# 1. Build leak-free 70/15/15 splits + leakage audit manifest
python code/prepare_defense_splits.py --config configs/nlu_v5_defense.json

# 2. Train NLU v5 (RU + EN) across 3 seeds (42, 123, 2026); saves seed 42 weights to v5
python code/run_multiseed_defense.py --config configs/nlu_v5_defense.json

# 3. Export FP32 ONNX (parity check max_diff <= 1e-4) + Dynamic INT8 ONNX
python code/export_nlu_onnx.py --version v5 --lang both

# 4. Train DDM (seed 42, 20 epochs) + export unrolled 6-step DDIM INT8 ONNX
python code/ddm/train_diffuser.py --seed 42 --epochs 20
python code/ddm/export_onnx.py

# 5. Run unified 5-model Held-Out Test benchmark, Bootstrap CI, Error Analysis & DDM eval
python code/evaluate_defense.py --config configs/nlu_v5_defense.json

# 6. Generate all 12 publication-quality plots (300 DPI)
python code/generate_defense_plots.py
```

---

## 5. FastAPI Web Service & Live Demo Contracts (`code/web/app.py`)

Launch locally: `uvicorn code.web.app:app --host 127.0.0.1 --port 8000`

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Interactive SPA with 5 NPC archetype presets, sliders, voice recorder, and expandable **Pipeline Inspector** |
| `/api/predict` | `POST` | Runs Tier-1 Pre-Gate → NLU INT8 ONNX → Tier-2 Gate → DDM INT8 ONNX → TransitionValidator. Returns `nlu`, `trajectory` (4 steps), `timings_ms`, and `pipeline_trace` (`raw_text`, `normalized_text`, `tokens`, `input_ids`, `attention_mask`, `seq_len`, `oov_tokens`, `nlu_latency_ms`). |
| `/api/presets` | `GET` | Returns 5 canonical NPC archetypes (`merchant`, `guard`, `boss`, `bandit`, `civilian`) |
| `/api/asr/transcribe` | `POST` | Transcribes 16 kHz mono WAV/PCM audio via local `whisper.cpp` |
| `/health` | `GET` | Confirms resident ONNX Runtime INT8 sessions are loaded |

---

## 6. Model Weights & Large Artifact Management

Binary checkpoints (`*.pt`, `*.pkl`, `*.onnx`, `*.bin`) are intentionally `.gitignore`d to keep the git history lightweight and clean:
- **Hosting:** Hugging Face Hub — `XJoyken/nir-classification-models`
- **Benchmark Threading Note:** In `code/evaluate_defense.py`, ONNX Runtime INT8 sessions are pinned to `intra_op_num_threads = 1, inter_op_num_threads = 1` to match Unreal Engine 5's real-time single-utterance CPU frame budget, whereas PyTorch FP32 CPU benchmarks use PyTorch's default multi-threading (`16` threads on the Windows host). Consequently, 1-thread ONNX INT8 achieves `3.0–3.5×` lower `batch=1` latency (`0.59–1.78 ms`) while 16-thread PyTorch achieves higher `batch=64` bulk throughput.
- **Automated Download:** `python code/download_weights.py --version v5`
- **ONNX Tensor Contract (100% shared between Python & UE 5.8 C++):**
  - NLU Inputs: `input_ids` (`int64[batch, seq_len]`), `attention_mask` (`int64[batch, seq_len]`)
  - NLU Outputs: `intent_logits` (`float32[batch, 8]`), `sent_logits` (`float32[batch, 3]`)
  - DDM Inputs: `condition` (`float32[batch, 21]`), `initial_noise` (`float32[batch, 4, 16]`)
  - DDM Outputs: `trajectory` (`float32[batch, 4, 16]`)

---

## 7. Unreal Engine 5.8 Native C++ Plugin Sync

The single source of truth for the native C++ plugin is `plugins/NIRDecisionEngine/`. It loads `libonnxruntime.1.31.1.dylib` + `whisper.cpp` + Silero VAD directly inside `UNIRBrainSubsystem` (`UGameInstanceSubsystem`, zero HTTP, ~31 MB total NLU+DDM RAM across all NPCs).

```bash
# Sync plugin C++ sources and verified v5 + DDM INT8 ONNX models into the UE 5.8 project:
./scripts/sync_plugin_to_ue.sh --copy-models
```
