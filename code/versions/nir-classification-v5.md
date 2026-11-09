# NIR Dialogue Classification — Unified Model Report (v5)

**Date:** October 2026  
**Target Tasks:** Multi-Head Dialogue Classification: `Intent` (8 classes) & `Sentiment` (3 classes)  
**Supported Languages:** Russian (`ru`) and English (`en`)  
**Dataset Reference:** `gold-ds-v5.csv` (84,514 total rows, hard-negative rebalanced)  
**Base Architecture:** Compact Pretrained Transformers (`cointegrated/rubert-tiny2` for RU, `sentence-transformers/all-MiniLM-L6-v2` for EN) + Multi-Head MLP Classifiers + Focal Loss (`gamma=2.0`)  
**Execution Hardware:** NVIDIA GeForce RTX 3080 via `cuda`

---

## 1. Overview & Dataset Volume

- **Total Filtered Dataset Rows:** `84,514`
- **Russian Split:** Train `67,611` | Val `16,903` | Vocab `83,828` unique tokens
- **English Split:** Train `67,611` | Val `16,903` | Vocab `30,522` unique tokens
- **Shared Classification Heads:**
  - **Intent (8 classes):** `farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`
  - **Sentiment (3 classes):** `aggressive`, `friendly`, `neutral`

### Quick verdict (v5)

| Language | Intent Macro-F1 | Sentiment Macro-F1 | `threat` F1 | `aggressive` F1 | CPU latency |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **RU** | **0.8922** (+0.0104 vs v4) | **0.8595** (+0.0054 vs v4) | **0.8645** (+0.0150) | **0.8170** (+0.0141) | 2.44 ms |
| **EN** | **0.9399** (+0.0114 vs v4) | **0.9065** (+0.0042 vs v4) | **0.9327** (+0.0140) | **0.8898** (+0.0186) | 6.18 ms |

`v5` improves macro-F1 on both languages, especially on the rare/aggressive classes. Raw accuracy is slightly below `v4` on the new validation split (RU: 93.48% vs 94.36%; EN: 96.44% vs 96.55%), which is consistent with the rebalanced dataset and Focal Loss prioritizing hard/rare examples rather than the majority class.

> **Comparability caveat:** `v1` used `unl_pred.csv` (23,693 validation rows), `v2`–`v4` used `gold-ds.csv` (20,699 validation rows), and `v5` uses `gold-ds-v5.csv` (16,903 validation rows). `v5` also adds hard-negative mining, class-balanced weights and Focal Loss. Therefore `v5` vs `v4` deltas are indicative, not a strict apples-to-apples benchmark.

---

## 2. Multi-Version Benchmark (`v1` → `v5`)

Bold values in the **Best** row mark the winner for each metric. For `OOV` and `CPU latency`, lower is better.

### 2.1 Russian (`ru`)

| Version | Architecture & Tokenizer | Val rows | Intent Macro-F1 | Intent Acc | Sentiment Macro-F1 | Sentiment Acc | `threat` F1 | `aggressive` F1 | OOV | CPU Latency |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1` | FastText + Bi-LSTM (`word`, 24.5k, `unl_pred.csv`) | 23,693 | 0.8243 | 89.95% | 0.7789 | 85.74% | 0.7336 | 0.6825 | 32.1% | 0.78 ms |
| `v2` | FastText + Bi-LSTM (`word`, 22.5k, `gold-ds.csv`) | 20,699 | 0.8467 | 93.03% | 0.7898 | 87.49% | 0.7645 | 0.6809 | 33.5% | 0.85 ms |
| `v3` | FastText + Bi-LSTM + **Attention** (`bpe_16k`, balanced loss) | 20,699 | 0.8463 | 92.73% | 0.7981 | 87.12% | 0.7739 | 0.7079 | 0.0% | 0.98 ms |
| `v4` | **Transformer** (`rubert-tiny2`, WordPiece 83.8k) | 20,699 | 0.8818 | **94.36%** | 0.8541 | **90.83%** | 0.8495 | 0.8029 | 0.0% | 1.99 ms |
| **`v5`** | **Transformer + Focal Loss** (`rubert-tiny2`, hard-neg. data) | 16,903 | **0.8922** | 93.48% | **0.8595** | 90.21% | **0.8645** | **0.8170** | **0.0%** | 2.44 ms |
| **Best** | — | — | **`v5` 0.8922** | **`v4` 94.36%** | **`v5` 0.8595** | **`v4` 90.83%** | **`v5` 0.8645** | **`v5` 0.8170** | **`v3`–`v5` 0.0%** | **`v1` 0.78 ms** |

### 2.2 English (`en`)

| Version | Architecture & Tokenizer | Val rows | Intent Macro-F1 | Intent Acc | Sentiment Macro-F1 | Sentiment Acc | `threat` F1 | `aggressive` F1 | OOV | CPU Latency |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1` | FastText + Bi-LSTM (`word`, 11.1k, `unl_pred.csv`) | 23,693 | 0.8322 | 90.52% | 0.7928 | 86.84% | 0.7468 | 0.7214 | 11.5% | 0.98 ms |
| `v2` | FastText + Bi-LSTM (`word`, 10.3k, `gold-ds.csv`) | 20,699 | 0.8521 | 93.05% | 0.8126 | 88.22% | 0.8069 | 0.7318 | 12.4% | 0.98 ms |
| `v3` | FastText + Bi-LSTM + **Attention** (`word`, balanced loss) | 20,699 | 0.8449 | 92.73% | 0.8141 | 88.01% | 0.7984 | 0.7321 | 12.4% | 1.15 ms |
| `v4` | **Transformer** (`all-MiniLM-L6-v2`, WordPiece 30.5k) | 20,699 | 0.9285 | **96.55%** | 0.9023 | **93.79%** | 0.9187 | 0.8712 | 0.0% | 5.66 ms |
| **`v5`** | **Transformer + Focal Loss** (`all-MiniLM-L6-v2`, hard-neg. data) | 16,903 | **0.9399** | 96.44% | **0.9065** | 93.51% | **0.9327** | **0.8898** | **0.0%** | 6.18 ms |
| **Best** | — | — | **`v5` 0.9399** | **`v4` 96.55%** | **`v5` 0.9065** | **`v4` 93.79%** | **`v5` 0.9327** | **`v5` 0.8898** | **`v4`–`v5` 0.0%** | **`v1` 0.98 ms** |

*OOV detail:* `v4` RU is 0.0% at word level, but 6.2% of lines contain rare punctuation/symbols mapped to `[UNK]`; `v3` RU reports 0.0% (2 lines). `v5` has 0 `<unk>` lines in both languages.

### 2.3 Delta: `v5` vs `v4`

| Metric | RU `v4` | RU `v5` | Δ RU | EN `v4` | EN `v5` | Δ EN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Intent Macro-F1** | 0.8818 | 0.8922 | **+0.0104 ▲** | 0.9285 | 0.9399 | **+0.0114 ▲** |
| **Intent Accuracy** | 94.36% | 93.48% | **−0.88 pp ▼** | 96.55% | 96.44% | **−0.11 pp ▼** |
| **Sentiment Macro-F1** | 0.8541 | 0.8595 | **+0.0054 ▲** | 0.9023 | 0.9065 | **+0.0042 ▲** |
| **Sentiment Accuracy** | 90.83% | 90.21% | **−0.62 pp ▼** | 93.79% | 93.51% | **−0.28 pp ▼** |
| **`threat` F1** | 0.8495 | 0.8645 | **+0.0150 ▲** | 0.9187 | 0.9327 | **+0.0140 ▲** |
| **`aggressive` F1** | 0.8029 | 0.8170 | **+0.0141 ▲** | 0.8712 | 0.8898 | **+0.0186 ▲** |
| **CPU Latency** | 1.99 ms | 2.44 ms | **+0.45 ms ▼** | 5.66 ms | 6.18 ms | **+0.52 ms ▼** |

### 2.4 Class-by-class Intent F1: Russian (`ru`)

| Class | `v1` | `v2` | `v3` | `v4` | `v5` | Best |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `farewell` | 0.8366 | 0.8139 | 0.7972 | 0.8416 | **0.8436** | `v5` |
| `gratitude` | 0.9430 | **0.9482** | 0.9456 | 0.9437 | 0.9463 | `v2` |
| `greeting` | 0.7531 | 0.8074 | 0.8107 | 0.8223 | **0.8610** | `v5` |
| `lore` | 0.7953 | 0.8115 | 0.8046 | 0.8891 | **0.9101** | `v5` |
| `other` | 0.9406 | 0.9602 | 0.9586 | **0.9673** | 0.9589 | `v4` |
| `quest` | 0.7938 | 0.8329 | 0.8326 | 0.8688 | **0.8776** | `v5` |
| `threat` | 0.7336 | 0.7645 | 0.7739 | 0.8495 | **0.8645** | `v5` |
| `trade` | 0.7983 | 0.8347 | 0.8475 | 0.8724 | **0.8752** | `v5` |
| **Macro F1** | 0.8243 | 0.8467 | 0.8463 | 0.8818 | **0.8922** | `v5` |

### 2.5 Class-by-class Sentiment F1: Russian (`ru`)

| Class | `v1` | `v2` | `v3` | `v4` | `v5` | Best |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `aggressive` | 0.6825 | 0.6809 | 0.7079 | 0.8029 | **0.8170** | `v5` |
| `friendly` | 0.7453 | 0.7664 | 0.7673 | 0.8159 | **0.8254** | `v5` |
| `neutral` | 0.9089 | 0.9223 | 0.9191 | **0.9435** | 0.9362 | `v4` |
| **Macro F1** | 0.7789 | 0.7898 | 0.7981 | 0.8541 | **0.8595** | `v5` |

### 2.6 Class-by-class Intent F1: English (`en`)

| Class | `v1` | `v2` | `v3` | `v4` | `v5` | Best |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `farewell` | 0.8048 | 0.7691 | 0.7662 | 0.8929 | **0.9106** | `v5` |
| `gratitude` | 0.9391 | 0.9394 | 0.9357 | **0.9590** | 0.9589 | `v4` |
| `greeting` | 0.7712 | 0.7852 | 0.7811 | 0.9017 | **0.9227** | `v5` |
| `lore` | 0.8418 | 0.8536 | 0.8491 | 0.9258 | **0.9561** | `v5` |
| `other` | 0.9449 | 0.9601 | 0.9588 | **0.9801** | 0.9780 | `v4` |
| `quest` | 0.8003 | 0.8420 | 0.8346 | **0.9309** | 0.9262 | `v4` |
| `threat` | 0.7468 | 0.8069 | 0.7984 | 0.9187 | **0.9327** | `v5` |
| `trade` | 0.8088 | 0.8604 | 0.8352 | 0.9190 | **0.9341** | `v5` |
| **Macro F1** | 0.8322 | 0.8521 | 0.8449 | 0.9285 | **0.9399** | `v5` |

### 2.7 Class-by-class Sentiment F1: English (`en`)

| Class | `v1` | `v2` | `v3` | `v4` | `v5` | Best |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `aggressive` | 0.7214 | 0.7318 | 0.7321 | 0.8712 | **0.8898** | `v5` |
| `friendly` | 0.7407 | 0.7798 | 0.7862 | **0.8748** | 0.8724 | `v4` |
| `neutral` | 0.9163 | 0.9263 | 0.9240 | **0.9611** | 0.9573 | `v4` |
| **Macro F1** | 0.7928 | 0.8126 | 0.8141 | 0.9023 | **0.9065** | `v5` |

---

## 3. Russian Model Performance (`ru`, v5)

**Model Artifacts:** `model-versions/v5/nir_model_ru.pt` & `nir_meta_ru.pkl`  
**Backbone:** `cointegrated/rubert-tiny2`  
**Best Epoch:** 6 (Training time: 81.6s, CPU Latency: 2.44 ms/phrase)

### 3.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8229 | 90.33% | 0.8169 | 88.43% |
| **Transformer (`cointegrated/rubert-tiny2`)** (Best Ep 6) | **0.8922** | **93.48%** | **0.8595** | **90.21%** |

### 3.2 Architectural / Epoch Progression (RU)

| Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Epoch | Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rubert-tiny2_ep1` | TRANSFORMER_CLS | 0.8362 | 0.8146 | 1 | 14.1s |
| `rubert-tiny2_ep2` | TRANSFORMER_CLS | 0.8550 | 0.8475 | 2 | 13.5s |
| `rubert-tiny2_ep3` | TRANSFORMER_CLS | 0.8771 | 0.8541 | 3 | 13.5s |
| `rubert-tiny2_ep4` | TRANSFORMER_CLS | 0.8829 | **0.8599** | 4 | 13.5s |
| `rubert-tiny2_ep5` | TRANSFORMER_CLS | 0.8852 | 0.8524 | 5 | 13.6s |
| `rubert-tiny2_ep6` | TRANSFORMER_CLS | **0.8922** | 0.8595 | 6 | 13.5s |

### 3.3 Detailed Class-by-Class Intent Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.8197 | 0.8690 | **0.8436** | 1,015 |
| `gratitude` | 0.9470 | 0.9457 | **0.9463** | 718 |
| `greeting` | 0.8581 | 0.8638 | **0.8610** | 448 |
| `lore` | 0.8745 | 0.9488 | **0.9101** | 1,094 |
| `other` | 0.9691 | 0.9490 | **0.9589** | 11,600 |
| `quest` | 0.8836 | 0.8716 | **0.8776** | 880 |
| `threat` | 0.8272 | 0.9054 | **0.8645** | 645 |
| `trade` | 0.8460 | 0.9066 | **0.8752** | 503 |
| **Macro Average** | **0.8782** | **0.9075** | **0.8922** | **16,903** |
| **Weighted Average** | **0.9366** | **0.9348** | **0.9354** | **16,903** |
| **Accuracy** | — | — | **93.48%** | 16,903 |

### 3.4 Detailed Class-by-Class Sentiment Classification (RU)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.7964 | 0.8387 | **0.8170** | 2,845 |
| `friendly` | 0.8165 | 0.8345 | **0.8254** | 2,042 |
| `neutral` | 0.9440 | 0.9286 | **0.9362** | 12,016 |
| **Macro Average** | **0.8523** | **0.8672** | **0.8595** | **16,903** |
| **Weighted Average** | **0.9037** | **0.9021** | **0.9028** | **16,903** |
| **Accuracy** | — | — | **90.21%** | 16,903 |

### 3.5 OOV / Threshold Analysis (RU)

- **Validation OOV Rate (`<unk>`):** `0.0%` (0 lines).
- Because the validation set contains no `<unk>` lines, the generated "with `<unk>`" / "without `<unk>`" F1 placeholders are both `0.0000` and are not meaningful for this run.
- The confidence-threshold sweep was not recorded in the v5 metrics JSON, so no threshold table is shown (unlike `v3` / `v4`).

---

## 4. English Model Performance (`en`, v5)

**Model Artifacts:** `model-versions/v5/nir_model_en.pt` & `nir_meta_en.pkl`  
**Backbone:** `sentence-transformers/all-MiniLM-L6-v2`  
**Best Epoch:** 6 (Training time: 106.5s, CPU Latency: 6.18 ms/phrase)

### 4.1 Benchmark Metrics: Baseline vs Full Deep Model

| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** (char_wb 2-5) | 0.8278 | 90.46% | 0.8297 | 89.29% |
| **Transformer (`sentence-transformers/all-MiniLM-L6-v2`)** (Best Ep 6) | **0.9399** | **96.44%** | **0.9065** | **93.51%** |

### 4.2 Architectural / Epoch Progression (EN)

| Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Epoch | Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `all-MiniLM-L6-v2_ep1` | TRANSFORMER_MEAN | 0.9067 | 0.8799 | 1 | 18.0s |
| `all-MiniLM-L6-v2_ep2` | TRANSFORMER_MEAN | 0.9100 | 0.8899 | 2 | 17.6s |
| `all-MiniLM-L6-v2_ep3` | TRANSFORMER_MEAN | 0.9300 | 0.8998 | 3 | 17.8s |
| `all-MiniLM-L6-v2_ep4` | TRANSFORMER_MEAN | 0.9362 | 0.9012 | 4 | 17.7s |
| `all-MiniLM-L6-v2_ep5` | TRANSFORMER_MEAN | 0.9394 | 0.9034 | 5 | 17.7s |
| `all-MiniLM-L6-v2_ep6` | TRANSFORMER_MEAN | **0.9399** | **0.9065** | 6 | 17.7s |

### 4.3 Detailed Class-by-Class Intent Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `farewell` | 0.9031 | 0.9182 | **0.9106** | 1,015 |
| `gratitude` | 0.9434 | 0.9749 | **0.9589** | 718 |
| `greeting` | 0.9127 | 0.9330 | **0.9227** | 448 |
| `lore` | 0.9384 | 0.9744 | **0.9561** | 1,094 |
| `other` | 0.9839 | 0.9722 | **0.9780** | 11,600 |
| `quest` | 0.9184 | 0.9341 | **0.9262** | 880 |
| `threat` | 0.9201 | 0.9457 | **0.9327** | 645 |
| `trade` | 0.9241 | 0.9443 | **0.9341** | 503 |
| **Macro Average** | **0.9305** | **0.9496** | **0.9399** | **16,903** |
| **Weighted Average** | **0.9648** | **0.9644** | **0.9645** | **16,903** |
| **Accuracy** | — | — | **96.44%** | 16,903 |

### 4.4 Detailed Class-by-Class Sentiment Classification (EN)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `aggressive` | 0.8642 | 0.9170 | **0.8898** | 2,845 |
| `friendly` | 0.8520 | 0.8937 | **0.8724** | 2,042 |
| `neutral` | 0.9685 | 0.9464 | **0.9573** | 12,016 |
| **Macro Average** | **0.8949** | **0.9191** | **0.9065** | **16,903** |
| **Weighted Average** | **0.9369** | **0.9351** | **0.9357** | **16,903** |
| **Accuracy** | — | — | **93.51%** | 16,903 |

### 4.5 OOV / Threshold Analysis (EN)

- **Validation OOV Rate (`<unk>`):** `0.0%` (0 lines).
- Because the validation set contains no `<unk>` lines, the generated "with `<unk>`" / "without `<unk>`" F1 placeholders are both `0.0000` and are not meaningful for this run.
- The confidence-threshold sweep was not recorded in the v5 metrics JSON, so no threshold table is shown (unlike `v3` / `v4`).

---

## 5. Cross-Lingual Comparison Summary (v5: Russian vs English)

| Metric | Russian (`ru`) | English (`en`) | Delta (EN vs RU) |
| :--- | :---: | :---: | :---: |
| **Vocabulary Size** | 83,828 | 30,522 | −53,306 |
| **Intent Macro-F1** | 0.8922 | **0.9399** | +0.0478 |
| **Intent Accuracy** | 93.48% | **96.44%** | +2.96 pp |
| **Sentiment Macro-F1** | 0.8595 | **0.9065** | +0.0470 |
| **Sentiment Accuracy** | 90.21% | **93.51%** | +3.30 pp |
| **Validation OOV Rate** | 0.0% | 0.0% | 0.0 pp |
| **CPU Latency (1 phrase)** | **2.44 ms** | 6.18 ms | +3.74 ms |

---

## 6. Comparability Notes

1. **Different validation sets:** `v1` → `unl_pred.csv` (23,693 rows), `v2`–`v4` → `gold-ds.csv` (20,699 rows), `v5` → `gold-ds-v5.csv` (16,903 rows). Cross-version deltas should be read as directional evidence, not as a controlled ablation.
2. **Dataset changes in v5:** hard-negative mining and rebalancing target sarcastic gratitude, masked threats, typos and aggressive slang. The smaller validation set is the result of that filtering.
3. **Loss changes in v5:** Focal Loss (`gamma=2.0`) with class-balanced weights improves rare-class F1 (`threat`, `aggressive`) while slightly reducing raw accuracy versus `v4`.
4. **Latency:** CPU latency is per single phrase on the same class of hardware. It includes the transformer forward pass only and excludes ASR/NLU post-processing.
5. **OOV:** Subword tokenizers in `v4`/`v5` eliminate word-level `<unk>`; `v3` kept a word-level vocabulary for EN, hence the 12.4% OOV there.

---

## 7. Maintained Artifacts

- `code/model-versions/v5/nir_model_ru.pt`: Russian PyTorch model weights
- `code/model-versions/v5/nir_meta_ru.pkl`: Russian vocab & label mappings
- `code/model-versions/v5/nir_model_en.pt`: English PyTorch model weights
- `code/model-versions/v5/nir_meta_en.pkl`: English vocab & label mappings
- `code/versions/results_v5.json`: Unified machine-readable JSON metrics
- `code/versions/nir-classification-v5.md`: Unified documentation report
