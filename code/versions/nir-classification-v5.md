# NIR Dialogue Classification — Version `v5` Report (Leak-Free Defense Release)

**Date:** 2026-11-28  
**Config:** [configs/nlu_v5_defense.json](../../configs/nlu_v5_defense.json)  
**Source Metrics:** [results_v5.json](results_v5.json), [benchmark_results.json](../../results/defense/benchmark_results.json), [multiseed_results.json](../../results/defense/multiseed_results.json)  
**Full Academic Report:** [docs/PROJECT_REPORT.md](../../docs/PROJECT_REPORT.md)

---

## 1. Leak-Free 3-Way Split Summary (0.00% Cross-Split Overlap)

| Language | Raw Rows | After Exact Dedup | Unique Alnum Groups | Train (Balanced) | Validation (Clean) | Held-Out Test (Clean) | Overlap (`Tr∩Va / Tr∩Te / Va∩Te`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Russian (`RU`)** | 105,089 | 102,910 | 101,549 | 59,550 | 15,232 | 15,233 | `0 / 0 / 0` |
| **English (`EN`)** | 105,089 | 104,823 | 103,226 | 60,660 | 15,484 | 15,484 | `0 / 0 / 0` |

---

## 2. Final Held-Out Test Results (Primary Seed `42` + 3-Seed Stability)

| Language | Backbone (`Pooling`) | Params | Best Epoch | FP32 Intent F1 | INT8 ONNX Intent F1 (95% CI) | INT8 Intent Acc | INT8 Sent F1 | INT8 ROC-AUC | INT8 PR-AUC | 3-Seed Test Int F1 | INT8 p50 CPU | INT8 Size |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **RU** | `cointegrated/rubert-tiny2` (`cls`) | 29,255,091 | 5 | 0.8570 | **0.8594** `[0.8501, 0.8682]` | 92.90% | **0.8347** | 0.9920 | 0.9309 | `0.8567 ± 0.0016` | **0.594 ms** | **27.99 MB** |
| **EN** | `all-MiniLM-L6-v2` (`mean`) | 22,788,363 | 6 | 0.9285 | **0.9241** `[0.9176, 0.9302]` | 96.11% | **0.8894** | 0.9968 | 0.9735 | `0.9285 ± 0.0029` | **1.776 ms** | **21.90 MB** |

### Baseline Comparison on Identical Held-Out Test Split

- **EN Intent Macro-F1:** Dummy `0.1076` → TF-IDF (`char`) + LogReg `0.8378` → TF-IDF (`word+char`) + LinearSVC `0.8778` → **Transformer v5 FP32 `0.9285` / INT8 `0.9241`**.
- **RU Intent Macro-F1:** Dummy `0.1077` → TF-IDF (`char`) + LogReg `0.8234` → TF-IDF (`word+char`) + LinearSVC `0.8546` (`4.85 ms`, `40.94 MB`) → **Transformer v5 FP32 `0.8570` / INT8 `0.8594`** (`0.59 ms`, `27.99 MB`).

---

## 3. Per-Class Intent Performance (`INT8 ONNX`, Held-Out Test)

| Class | RU P | RU R | RU F1 | RU Support | EN P | EN R | EN F1 | EN Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `farewell` | 0.7222 | 0.8724 | 0.7902 | 721 | 0.8183 | 0.9319 | 0.8714 | 749 |
| `gratitude` | 0.9388 | 0.9571 | 0.9479 | 513 | 0.9522 | 0.9577 | 0.9549 | 520 |
| `greeting` | 0.7848 | 0.8267 | 0.8052 | 300 | 0.8800 | 0.9256 | 0.9022 | 309 |
| `lore` | 0.8333 | 0.9219 | 0.8754 | 743 | 0.9318 | 0.9526 | 0.9421 | 760 |
| `other` | 0.9735 | 0.9408 | 0.9569 | 11,538 | 0.9867 | 0.9669 | 0.9767 | 11,703 |
| `quest` | 0.8591 | 0.8672 | 0.8631 | 640 | 0.8619 | 0.9493 | 0.9035 | 651 |
| `threat` | 0.7456 | 0.8936 | 0.8129 | 423 | 0.8937 | 0.9229 | 0.9080 | 428 |
| `trade` | 0.7789 | 0.8732 | 0.8234 | 355 | 0.9156 | 0.9533 | 0.9341 | 364 |

---

## 4. Training Curves & Hardware Passport

- **Training GPU:** NVIDIA GeForce RTX 3080 (10.0 GB VRAM), `torch 2.6.0+cu124`, `transformers 5.18.0`, `onnxruntime 1.31.1`.
- **Train Time (Seed 42):** `67.4 s` (RU, peak `989.2 MB` VRAM) | `89.2 s` (EN, peak `1,233.3 MB` VRAM).
- **Test `[UNK]` Rate:** `0.00%` (RU) / `0.00%` (EN).
- **Visualizations:** See [results/plots/](../../results/plots/) (`01_class_distribution.png` through `12_ddm_convergence.png`).
