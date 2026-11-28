# Defense Q&A Preparation Guide — All 14 Examiner Control Questions (Section 6)

> **How to use this guide during your defense:**  
> Every question below includes (1) a crisp, evidence-backed **English answer** ready to speak aloud, (2) a brief **Russian summary** for quick mental recall, and (3) the **exact file path & line numbers** to open immediately if the examiner asks *"Show me that in your code!"*.

---

## Quick Navigation Table (Examiner Question → Exact File & Lines)

| # | Examiner Topic | Open This File Immediately |
|---|---|---|
| 1 | Why this task & baselines? | `docs/PROJECT_REPORT.md` (Sec. 1–2) & `results/plots/04_baseline_comparison.png` |
| 2 | Exact dataset size, splits & class balance? | `results/defense/splits_summary.json` & `results/plots/01_class_distribution.png` |
| 3 | How did you prevent data leakage? | `code/prepare_defense_splits.py:L215-L315` |
| 4 | Exact preprocessing & tokenization steps? | `code/run_transformer_v5.py:L65-L73, L242-L255` & `code/nir-classification.py:L95-L120` |
| 5 | Architecture & parameter count? | `code/transformer_model_def.py:L19-L113` & `code/versions/results_v5.json` |
| 6 | Loss function & why Focal Loss? | `code/model_def.py` (`FocalLoss`) & `code/run_transformer_v5.py:L125-L140, L390-L396` |
| 7 | Optimizer, LR schedule & hyperparameters? | `configs/nlu_v5_defense.json` & `code/run_transformer_v5.py:L408-L430` |
| 8 | Checkpoint selection & early stopping? | `code/run_transformer_v5.py:L75, L500-L535` |
| 9 | Learning curves & overfitting check? | `results/plots/02_learning_curves_ru.png`, `03_learning_curves_en.png`, `code/versions/results_v5.json` |
| 10 | Why Macro-F1 / PR-AUC & baseline gains? | `code/evaluate_defense.py:L160-L245` & `results/defense/benchmark_results.json` |
| 11 | Multi-seed stability & confidence intervals? | `results/defense/multiseed_results.json` & `code/evaluate_defense.py:L88-L115` |
| 12 | Error analysis & failure modes? | `results/defense/error_analysis.json` & `results/plots/05_confusion_matrix_ru.png` |
| 13 | FP32 vs INT8 quantization & latency? | `code/export_nlu_onnx.py:L85-L125` & `results/plots/10_efficiency_fp32_vs_int8.png` |
| 14 | Reproducibility, unseen live input & DDM? | `code/run_gpu_defense_pipeline.py`, `code/nir-classification.py --explain`, `results/defense/ddm_results.json` |

---

## Detailed Answers to All 14 Control Questions

### Q1. Why did you choose this problem and why are your baselines appropriate?
- **English Answer:**  
  "Game NPCs need real-time (< 5 ms CPU, < 30 MB RAM, 100% offline) understanding of free-form player speech, which general LLMs cannot meet locally. We formulated this as bilingual multi-task classification (8 intents + 3 sentiments) plus OOD rejection. To prove neural transformers are genuinely justified, we benchmarked against three escalating baselines on the exact same held-out test set: (1) a `most_frequent` Dummy Classifier to expose class-imbalance inflation in Accuracy (`75.7%` Acc vs. `0.108` Macro-F1), (2) char-ngram `TF-IDF (2–5) + LogisticRegression`, and (3) a strong hybrid `word+char TF-IDF + Calibrated LinearSVC`."
- **Кратко (RU):** LLMs слишком тяжёлые и медленные для оффлайн-игры. Мы честно сравнили трансформер на одном чистом Test против Dummy, TF-IDF+LogReg и сильного TF-IDF+LinearSVC.

### Q2. What are your exact dataset size, splits, and class distribution?
- **English Answer:**  
  "We start from `105,089` merged bilingual rows (`103,494` RPG subtitles from `gold-ds.csv`, `995` curated adversarial hard cases, and `600` spoken colloquial cases). After exact deduplication and punctuation-stripped grouping, we split `70% / 15% / 15%` stratified by joint `(intent, sentiment)`. For RU: Train has `72,037` unique rows (`59,550` after Train-only rebalancing), Validation has `15,232`, and Held-Out Test has `15,233`. For EN: Train has `73,380` unique (`60,660` balanced), Validation `15,484`, and Held-Out Test `15,484`. `other` accounts for `~75.7%` of clean test rows, while `greeting` (`2.0%`), `trade` (`2.3%`), and `threat` (`2.8%`) are rare."
- **Кратко (RU):** 105K сырых → дедупликация → 70/15/15 (Val и Test по ~15.2–15.5K чистых строк). Дисбаланс сильный (`other` ~75.7%, `greeting` 2.0%).

### Q3. How did you prevent data leakage between train, validation, and test?
- **English Answer:**  
  "During our audit of an earlier prototype split, we discovered 8.18% RU and 5.86% EN train/val overlap because oversampling happened before splitting and `gold-ds.csv` contained duplicates. We fixed this in `code/prepare_defense_splits.py` using four strict guarantees: (1) exact normalized deduplication before splitting, (2) grouping by punctuation-stripped alphanumeric keys so clones like `'Пока'` and `'Пока!'` cannot cross splits, (3) applying downsampling and `×3`/`×4` oversampling strictly *inside* Train while leaving Val and Test 100% untouched, and (4) hard `assert == 0` checks on raw, normalized, and alphanumeric overlaps across all three split pairs. We also audited near-duplicates via char TF-IDF cosine ≥ 0.95 (`1.00%` RU, `0.85%` EN) and removed overlapping lines from our external holdout (`test_clean.csv`)."
- **Кратко (RU):** Нашли и убили старую утечку (8.18% RU / 5.86% EN): дедупликация + группировка по тексту без пунктуации ДО сплита, oversampling СТРОГО внутри Train, автоматические `assert == 0` по всем парам сплитов.

### Q4. Walk me through your exact preprocessing and tokenization pipeline.
- **English Answer:**  
  "First, at runtime, a deterministic Tier-1 Pre-Gate (`< 0.05 ms`) drops empty strings, pure punctuation/digits, engine tags, consonant-only gibberish, and inputs without a Levenshtein-1 lexical anchor. Next, a typographic normalizer (`TYPO_REPLACEMENTS`) standardizes ellipses, dashes, smart quotes, and diacritics. Then the Rust WordPiece tokenizer encodes text with `max_length = 64`, generating `input_ids` and binary `attention_mask` (`83,828` vocab for `rubert-tiny2`, `30,522` for `all-MiniLM-L6-v2`). Because of subword tokenization, our `[UNK]` rate on both Held-Out Test sets is `0.00%`. I can demonstrate this step-by-step live using `--explain`."
- **Кратко (RU):** Tier-1 Pre-Gate → типографская нормализация → WordPiece (`max_length=64`, `0.00%` `[UNK]` на Test) → `input_ids` и `attention_mask`.

### Q5. Explain your model architecture, pooling choices, and exact parameter counts.
- **English Answer:**  
  "`MultiHeadTransformer` (`code/transformer_model_def.py`) runs a single compact Transformer encoder followed by `Dropout(0.2)` and two parallel MLP heads: `H → 128 → ReLU → Dropout(0.2) → 8` for Intent and `H → 64 → ReLU → Dropout(0.2) → 3` for Sentiment. For Russian we use 3-layer `cointegrated/rubert-tiny2` (`H = 312`, `29,255,091` total and trainable parameters) with **`[CLS]` pooling**, matching BERT pretraining. For English we use 6-layer `sentence-transformers/all-MiniLM-L6-v2` (`H = 384`, `22,788,363` parameters) with **attention-masked mean pooling**, matching Sentence-Transformers contrastive pretraining. Sharing the encoder halves latency and memory compared to two separate classifiers."
- **Кратко (RU):** Один энкодер + 2 головы (Intent `H→128→8`, Sentiment `H→64→3`). RU: 3-слойный `rubert-tiny2` (`29.26M`, `[CLS]`); EN: 6-слойный `all-MiniLM-L6-v2` (`22.79M`, `mean` pooling).

### Q6. What loss function did you use and why?
- **English Answer:**  
  "We train jointly with class-weighted **Focal Loss ($\gamma = 2.0$)** on both heads: $\mathcal{L} = \mathcal{L}_{\text{focal}}(\text{intent}; w_I) + 1.0 \cdot \mathcal{L}_{\text{focal}}(\text{sent}; w_S)$. Standard Cross-Entropy lets easy `other` examples (75% of the corpus) dominate gradients. Focal Loss multiplies each sample's loss by $(1 - p_t)^2$, down-weighting easy confident samples, while smoothed inverse-frequency weights $w_c \propto (N / (K \cdot N_c))^{0.30}$ (clipped to `[0.4, 2.5]` for Intent) prevent rare classes like `threat` and `trade` from collapsing without exploding gradients."
- **Кратко (RU):** Сумма Focal Loss (`gamma=2.0`) по двум головам со сглаженными весами классов `power=0.30` — подавляет лёгкий `other` и вытягивает recall редких классов (`threat`, `trade`, `lore`, `quest`).

### Q7. What optimizer, learning rate schedule, and hyperparameters did you use?
- **English Answer:**  
  "All hyperparameters are pinned in `configs/nlu_v5_defense.json`. We use `AdamW` (`weight_decay = 0.01`) with differential learning rates: `5e-5` for the pretrained Transformer encoder (to avoid catastrophic forgetting) and `5e-4` for the newly initialized classification heads. We apply a 10% linear warmup followed by linear decay down to 5% of peak LR, `batch_size = 128`, `epochs = 6`, gradient norm clipping at `1.0`, and CUDA FP16 mixed precision on an RTX 3080."
- **Кратко (RU):** `AdamW`, дифференцированный LR (`5e-5` энкодер / `5e-4` головы), 10% linear warmup + linear decay, `batch_size=128`, `epochs=6`, `clip_grad_norm=1.0`, FP16 AMP.

### Q8. How did you select the best checkpoint and avoid test-set snooping?
- **English Answer:**  
  "We evaluate after each epoch strictly on the clean Validation split and select the checkpoint maximizing `0.65 * val_intent_macro_f1 + 0.35 * val_sent_macro_f1`, with early stopping (`patience = 3`). The primary seed selected Epoch 5 for RU and Epoch 6 for EN. The Held-Out Test split is never accessed during training or model selection — it is evaluated strictly once after restoring the best validation checkpoint."
- **Кратко (RU):** Отбор строго на Val по формуле `0.65 * val_intent_f1 + 0.35 * val_sent_f1` + Early Stopping (`patience=3`). Held-Out Test не трогаем до финального замера (1 раз после выбора чекпоинта).

### Q9. Do your learning curves show overfitting?
- **English Answer:**  
  "No harmful overfitting occurs. On RU (`02_learning_curves_ru.png`), validation loss drops from `0.2757` (Epoch 1) to `0.2213` (Epoch 5) and nudges up slightly to `0.2231` at Epoch 6 — our checkpoint rule correctly stops at Epoch 5, where held-out test loss (`0.2193`) closely matches validation loss (`0.2213`). On EN (`03_learning_curves_en.png`), validation Focal loss reaches its minimum at Epoch 3 (`0.1338`) and increases slightly to `0.1454` at Epoch 6 while Validation Macro-F1 steadily climbs from `0.9025` to `0.9161` and Held-Out Test loss is even lower at `0.1339` — typical Focal-loss confidence sharpening rather than decision-boundary overfitting."
- **Кратко (RU):** Переобучения нет: у RU `val_loss=0.2213` vs `test_loss=0.2193` (выбрана 5-я эпоха до разворота на 6-й); у EN `test_loss=0.1339` ниже `val_loss=0.1454`, а Macro-F1 стабильно растёт.

### Q10. How much does your model beat baselines, and why is RU closer to LinearSVC than EN?
- **English Answer:**  
  "On EN, our 6-layer `all-MiniLM-L6-v2` decisively beats every baseline with non-overlapping 95% CIs: `0.9285` FP32 / `0.9241` INT8 Intent Macro-F1 vs. `0.8378` TF-IDF+LogReg (`+9.1 pp`) and `0.8778` TF-IDF+LinearSVC (`+5.1 pp`), plus `+6.1 pp` on Sentiment F1. On RU, we intentionally chose the ultra-compact 3-layer `rubert-tiny2` to hit `< 1 ms` CPU latency. Against TF-IDF+LogReg, RU INT8 wins decisively (`+3.60 pp` Intent F1, non-overlapping CIs). Against heavy 40.9 MB calibrated LinearSVC, RU Intent Macro-F1 is statistically comparable (`0.8594 [0.8501, 0.8682]` vs `0.8546 [0.8456, 0.8634]`—overlapping CIs), and LinearSVC actually holds slightly higher RU Intent Accuracy (`93.34%` vs `92.90%`), lower ECE (`0.0272` vs `0.0673`), and higher F1 on 4 lexical classes (`greeting`, `threat`, `farewell`, `other`). Where our RU Transformer wins clearly is **Sentiment Macro-F1 (`+1.54 pp`)**, **PR-AUC (`+1.96 pp`)**, semantic classes (`lore`, `quest`), **`8.17×` faster latency (`0.59 ms` vs `4.85 ms`)**, and **`32%` less memory (`28.0 MB` vs `40.9 MB`)**."
- **Кратко (RU):** На EN отрыв огромный и статистически чистый (`+5.1 pp` над LinearSVC, `+9.1 pp` над LogReg). На RU мы честно признаём перекрытие 95% CI по Intent F1 с LinearSVC (и что LinearSVC выше по Acc/ECE на 4 лексических классах), но 3-слойный `rubert-tiny2` бьёт его по Sentiment F1 (`+1.54 pp`), PR-AUC (`+1.96 pp`), семантическим классам `lore`/`quest`, работает **в 8.2× быстрее** (`0.59 ms`) и занимает на 32% меньше RAM.

### Q11. How stable are your results across seeds and sampling uncertainty?
- **English Answer:**  
  "We verified statistical reliability two ways: (1) 3 independent training seeds (`42, 123, 2026`) on RTX 3080 yield EN Test Intent Macro-F1 `0.9285 ± 0.0029` (Sent `0.8959 ± 0.0005`) and RU Test Intent Macro-F1 `0.8567 ± 0.0016` (Sent `0.8360 ± 0.0028`); (2) 1,000-resample 95% Bootstrap Confidence Intervals on the Held-Out Test set are narrow — `[0.9176, 0.9302]` for EN INT8 and `[0.8501, 0.8682]` for RU INT8 — with zero CI overlap against TF-IDF+LogReg on both languages and against LinearSVC on EN."
- **Кратко (RU):** 3 сида (`std ≤ 0.0029`) + 1,000-sample Bootstrap 95% CI — результаты железобетонно стабильны.

### Q12. What are your main error modes and why did External Holdout drop?
- **English Answer:**  
  "In `results/defense/error_analysis.json`, our #1 intent confusion on both languages is `other → farewell` (`20.3%` RU / `23.8%` EN of errors), followed by `other → lore/threat/quest` — an intentional recall-precision trade-off from class-weighted Focal Loss. Real test errors fall into three buckets: compound multi-intent sentences (e.g., greeting + quest), idiomatic metaphors (`'Меня на это не купишь'` triggering `trade`), and the Russian homonym `'пока'`. Our Tier-2 gate (`conf ≥ 0.75, margin ≥ 0.45`) catches ambiguous cases like `'Пока ничего'` and lifts selective accuracy to `98.55%` (EN) and `98.16%` (RU). On the independent human-annotated `test_clean.csv` external holdout (`0.611` EN / `0.553` RU Macro-F1), the gap reflects **silver-to-gold annotation shift** between XLM-RoBERTa teacher labels in `gold-ds.csv` and strict human gold labels — pointing directly to active-learning human relabeling as our main future improvement."
- **Кратко (RU):** Главная путаница — `other → farewell` (цена высокого recall редких классов), составные фразы, идиомы и омоним «пока» (ловится Tier-2 DROP-гейтом → `98.2–98.6%` selective accuracy). Просадка на внешнем `test_clean.csv` честно объясняется сдвигом разметки silver (XLM-R) → ручной gold.

### Q13. Did INT8 quantization hurt accuracy, how did you verify ONNX parity, and why is batch-64 throughput lower than FP32 on Plot 10?
- **English Answer:**  
  "No accuracy degradation occurred. Before quantization, `code/export_nlu_onnx.py` asserts strict numerical parity between PyTorch FP32 and ONNX FP32 (`max_diff <= 1e-4`). Dynamic INT8 quantization then compresses both models by `4.0×` (`111.6 → 28.0 MB` RU; `87.0 → 21.9 MB` EN) and accelerates single-utterance (`batch=1`) CPU p50 latency by `3.53×` on RU (`2.10 → 0.59 ms`) and `3.02×` on EN (`5.36 → 1.78 ms`), with `99.21%` (RU) and `98.15%` (EN) FP32-to-INT8 prediction agreement. On Plot 10's middle panel (`batch=64` throughput), ONNX INT8 intentionally runs with **`intra_op_num_threads = 1`** (`code/evaluate_defense.py:L824`) to match Unreal Engine 5's single-thread frame budget, whereas PyTorch FP32 uses all `16` CPU threads by default—so 1-thread ONNX wins `3–3.5×` on real-time single-utterance latency (where PyTorch suffers thread-sync overhead) while 16-thread PyTorch gets higher bulk batch-64 throughput."
- **Кратко (RU):** Паритет FP32 ONNX проверен (`max_diff <= 1e-4`), INT8 сжимает в `4×` и ускоряет `batch=1` в `3–3.5×` при согласованности `98.2–99.2%`. На графике 10 batch-64 throughput ниже у ONNX потому, что ONNX специально залочен на `1` поток (`intra_op_num_threads=1` под бюджет UE5), а PyTorch использует все `16` потоков CPU.

### Q14. How reproducible is the project, and how does DDM connect to NLU?
- **English Answer:**  
  "Every single artifact — leak-free splits, 3-seed training, ONNX export, 5-model benchmark, error analysis, and all 12 plots — reproduces from one command (`python code/run_gpu_defense_pipeline.py`) driven by `configs/nlu_v5_defense.json` with pinned seeds and cross-platform `requirements.txt`. Downstream, the NLU probabilities concatenate with 10 normalized game-state features into a 21-d vector for our 116K-parameter conditional 1D-CNN Decision Diffuser (`0.57 MB` INT8 ONNX, `2.96 ms` CPU), which generates 4-step tactical NPC plans with `100.0%` Action Validity Rate across its `10,000`-trajectory synthetic validation set (`28.89×` MSE loss reduction) and runs natively in C++ inside Unreal Engine 5.8 (`344/344` C++ mock tests and `61/61` core non-ASR Python tests passing)."
- **Кратко (RU):** Полная воспроизводимость одной командой (`run_gpu_defense_pipeline.py`) + конфиг + сиды; DDM (`116K` параметров, `0.57 МБ`, `2.96 мс`, `100% AVR` на синтетической валидации) превращает выход NLU + 10-d состояние мира в 4-шаговый план действий NPC прямо в UE 5.8 (`344/344` C++ + `61/61` Python тестов).
