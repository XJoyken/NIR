# Dataset Card — NIR Bilingual RPG Dialogue Corpus (`v5` Leak-Free Splits)

## 1. Dataset Summary

The **NIR Dialogue Corpus** is a bilingual (Russian & English) multi-task dialogue dataset designed to train real-time Non-Player Character (NPC) intent and sentiment classifiers for interactive role-playing games (RPGs). Every sample carries two supervised labels:
- **Intent (8 classes):** `farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`
- **Sentiment (3 classes):** `aggressive`, `friendly`, `neutral`

To guarantee rigorous academic evaluation, all training, validation, and testing splits are constructed by [code/prepare_defense_splits.py](../code/prepare_defense_splits.py) under [configs/nlu_v5_defense.json](../configs/nlu_v5_defense.json) with **0.00% exact and punctuation-stripped leakage** across split boundaries.

---

## 2. Provenance, Sources & Licensing

| Source File | Raw Rows | Origin & Construction | Role |
|---|---:|---|---|
| `code/gold-ds.csv` | 103,494 | Bilingual English/Russian RPG subtitle dialogue corpus (parallel EN/RU lines extracted from RPG game scripts, silver-labeled via XLM-RoBERTa + Cleanlab/rule-based quality auditing in `fine-tuning/`). | Primary in-domain dialogue corpus (`gold_ds`). |
| `data/adversarial_hard_cases.csv` | 995 | Author-curated bilingual hard negatives: sarcastic gratitude (`"say thanks to your mom..."`), aggressive greetings, colloquial typos, mixed intent traps. | Stress & hard-negative augmentation (`adversarial`). |
| `data/voice_colloquial_cases.csv` | 600 | Author-curated short spoken ASR-style utterances: Russian `"пока"` homonym contrasts (farewell vs. temporal conjunction), pursuit/chase commands, robbery/threat commands. | Live voice / ASR robustness (`voice_colloquial`). |
| `fine-tuning/model/test_clean.csv` | 1,000 raw (`676` RU / `680` EN clean) | Independent human-audited evaluation set from `fine-tuning/` (filtered to remove `drop`/`none` labels and any text overlapping Train). | External Zero-Overlap Stress Holdout (`external_test_clean`). |

- **Usage & Licensing Note:** Source RPG dialogue lines are used strictly for **non-commercial academic research and educational evaluation**. All synthetic adversarial and colloquial voice rows (`adversarial_hard_cases.csv`, `voice_colloquial_cases.csv`) are original author creations released under the repository's educational research use. The dataset contains **no personal identifiable information (PII)** or real user recordings; all character names and places are fictional RPG entities.
- **Downstream DDM Dataset (`data/ddm/trajectories_{train,val}.npz`):** `50,000` training and `10,000` validation synthetic 4-step NPC tactical trajectories conditioned on 21-d vectors (8 intents + 3 sentiments + 10 normalized game-state features), generated deterministically by `code/ddm/generate_dataset.py`.

---

## 3. Label Taxonomy

### Intent Head (8 Classes)

| Class | Operational Definition | Typical Examples (EN / RU) |
|---|---|---|
| `greeting` | Opening salutation or hailing an NPC | *"Hello traveler!"* / *"Здравствуй, стражник"* |
| `farewell` | Closing a conversation or parting ways | *"Alright then, see you"* / *"До встречи"*, *"Ну давай пока!"* |
| `gratitude` | Expressing thanks or appreciation | *"Thank you for helping in the mine."* / *"От души спасибо"* |
| `trade` | Buying, selling, pricing, inventory inquiries | *"How much does this sword cost?"* / *"Есть зелья на продажу?"* |
| `quest` | Asking for, accepting, or reporting missions/tasks | *"Do you have any work for me?"* / *"И что делать, когда я их найду?"* |
| `lore` | World-building, rumors, factions, locations, backstory | *"Who rules this district?"* / *"Расскажи о старых руинах"* |
| `threat` | Explicit intimidation, robbery, or violent coercion | *"Hand over your gold or die!"* / *"Отдавай кошелёк!"* |
| `other` | General narrative dialogue, questions, verbal banter/insults without specific gameplay intent | *"It looks like rain today."* / *"Пока нет."* |

### Sentiment Head (3 Classes)

| Class | Operational Definition |
|---|---|
| `friendly` | Warm, polite, cooperative, or appreciative tone |
| `neutral` | Informational, matter-of-fact, or non-emotional tone |
| `aggressive` | Hostile, angry, threatening, insulting, or coercive tone |

---

## 4. Cleaning, Deduplication & Zero-Leakage Split Protocol

An initial audit of the legacy `gold-ds-v5.csv` revealed **8.18% RU** and **5.86% EN** train/val text leakage caused by (a) pre-existing duplicates in `gold-ds.csv` and (b) applying `×3`/`×4` oversampling *before* `train_test_split`. To eliminate leakage permanently, `code/prepare_defense_splits.py` executes the following strict pipeline independently per language (`seed = 42`):

1. **Rule-Based Noise Cleaning (`clean_noisy_farewell_labels`):** Fixes known Russian auto-labeling errors on the homonym `"пока"` before splitting: relabels `22` aggressive expulsion lines (`"Вали отсюда, пока..."` → `other` / `aggressive`) and `59` temporal-conjunction lines (`"А пока помогаю..."` → `other`).
2. **Exact Normalized Deduplication (Before Splitting):** Applies typographic normalization (matching the WordPiece tokenizer normalizer) and removes exact duplicates with curated source priority (`voice_colloquial > adversarial > gold_ds`), removing **`2,179` RU** and **`266` EN** exact duplicates.
3. **Punctuation-Group Canonical Splitting:** Groups rows by punctuation-stripped lowercase alphanumeric keys (`101,549` RU groups; `103,226` EN groups) so punctuation-only clones (e.g. `"Пока"` vs `"Пока!"`) **never cross split boundaries**.
4. **Stratified 70% / 15% / 15% Split:** Stratifies groups by joint `(intent_pred, sentiment_pred)` (falling back to `intent_pred` for strata with `< 20` groups) into **Train (70%)**, **Validation (15%)**, and **Held-Out Test (15%)**. Validation and Test retain strictly 1 canonical row per alphanumeric group.
5. **Train-Only Rebalancing:** Downsamples `gold_ds` `other` by `28%`, oversamples `adversarial` `×3`, and oversamples `voice_colloquial` `×4` **strictly inside Train**. Validation and Test remain 100% clean, deduplicated, and untouched.

### Leakage Audit Verification (from [splits_summary.json](../results/defense/splits_summary.json))

| Audit Check | Russian (`RU`) | English (`EN`) | Status |
|---|---:|---:|---|
| `Train ∩ Val` (exact raw / norm / alnum) | `0 / 0 / 0` | `0 / 0 / 0` | **PASS (0.00%)** |
| `Train ∩ Test` (exact raw / norm / alnum) | `0 / 0 / 0` | `0 / 0 / 0` | **PASS (0.00%)** |
| `Val ∩ Test` (exact raw / norm / alnum) | `0 / 0 / 0` | `0 / 0 / 0` | **PASS (0.00%)** |
| Near-duplicate rate (char TF-IDF cosine ≥ 0.95, 2,000-sample Test audit) | `1.000%` (`20/2000`) | `0.850%` (`17/2000`) | Audited |
| External Holdout overlap with Train (`removed` → `remaining`) | `9 removed → 0` | `6 removed → 0` | **PASS (0.00%)** |

---

## 5. Split Sizes & Class Distributions

### Russian (`RU`) Splits

| Class / Source | Train (Unique) | Train (Balanced) | Validation (Clean) | Held-Out Test (Clean) | External Holdout |
|---|---:|---:|---:|---:|---:|
| **Total Rows** | **72,037** | **59,550** | **15,232** | **15,233** | **676** |
| `other` | 54,399 (75.5%) | 40,154 (67.4%) | 11,536 (75.7%) | 11,538 (75.7%) | 516 (76.3%) |
| `lore` | 3,470 (4.8%) | 3,780 (6.3%) | 742 (4.9%) | 743 (4.9%) | 26 (3.8%) |
| `farewell` | 3,532 (4.9%) | 4,171 (7.0%) | 721 (4.7%) | 721 (4.7%) | 30 (4.4%) |
| `quest` | 2,996 (4.2%) | 3,039 (5.1%) | 641 (4.2%) | 640 (4.2%) | 34 (5.0%) |
| `gratitude` | 2,443 (3.4%) | 2,487 (4.2%) | 513 (3.4%) | 513 (3.4%) | 13 (1.9%) |
| `threat` | 2,054 (2.9%) | 2,502 (4.2%) | 424 (2.8%) | 423 (2.8%) | 27 (4.0%) |
| `trade` | 1,669 (2.3%) | 1,736 (2.9%) | 355 (2.3%) | 355 (2.3%) | 13 (1.9%) |
| `greeting` | 1,474 (2.0%) | 1,681 (2.8%) | 300 (2.0%) | 300 (2.0%) | 17 (2.5%) |
| *Sentiment: `neutral`* | 52,662 (73.1%) | 41,634 (69.9%) | 11,178 (73.4%) | 11,183 (73.4%) | 457 (67.6%) |
| *Sentiment: `aggressive`* | 11,329 (15.7%) | 10,067 (16.9%) | 2,374 (15.6%) | 2,371 (15.6%) | 133 (19.7%) |
| *Sentiment: `friendly`* | 8,046 (11.2%) | 7,849 (13.2%) | 1,680 (11.0%) | 1,679 (11.0%) | 86 (12.7%) |
| *Source: `gold_ds` / `adv` / `voice`* | 70,929 / 693 / 415 | 55,811 / 2,079 / 1,660 | 15,076 / 108 / 48 | 15,083 / 113 / 37 | 676 (`test_clean`) |

### English (`EN`) Splits

| Class / Source | Train (Unique) | Train (Balanced) | Validation (Clean) | Held-Out Test (Clean) | External Holdout |
|---|---:|---:|---:|---:|---:|
| **Total Rows** | **73,380** | **60,660** | **15,484** | **15,484** | **680** |
| `other` | 55,277 (75.3%) | 40,796 (67.3%) | 11,702 (75.6%) | 11,703 (75.6%) | 515 (75.7%) |
| `lore` | 3,555 (4.8%) | 3,861 (6.4%) | 760 (4.9%) | 760 (4.9%) | 27 (4.0%) |
| `farewell` | 3,681 (5.0%) | 4,296 (7.1%) | 749 (4.8%) | 749 (4.8%) | 32 (4.7%) |
| `quest` | 3,055 (4.2%) | 3,094 (5.1%) | 650 (4.2%) | 651 (4.2%) | 35 (5.1%) |
| `gratitude` | 2,482 (3.4%) | 2,528 (4.2%) | 522 (3.4%) | 520 (3.4%) | 13 (1.9%) |
| `threat` | 2,082 (2.8%) | 2,532 (4.2%) | 429 (2.8%) | 428 (2.8%) | 27 (4.0%) |
| `trade` | 1,712 (2.3%) | 1,787 (2.9%) | 363 (2.3%) | 364 (2.4%) | 13 (1.9%) |
| `greeting` | 1,536 (2.1%) | 1,766 (2.9%) | 309 (2.0%) | 309 (2.0%) | 18 (2.6%) |
| *Sentiment: `neutral`* | 53,729 (73.2%) | 42,623 (70.3%) | 11,390 (73.6%) | 11,395 (73.6%) | 460 (67.6%) |
| *Sentiment: `aggressive`* | 11,466 (15.6%) | 10,055 (16.6%) | 2,393 (15.5%) | 2,390 (15.4%) | 133 (19.6%) |
| *Sentiment: `friendly`* | 8,185 (11.2%) | 7,982 (13.2%) | 1,701 (11.0%) | 1,699 (11.0%) | 87 (12.8%) |
| *Source: `gold_ds` / `adv` / `voice`* | 72,266 / 699 / 415 | 56,903 / 2,097 / 1,660 | 15,334 / 112 / 38 | 15,327 / 115 / 42 | 680 (`test_clean`) |

![Class Distribution Across Leak-Free 3-Way Splits](../results/plots/01_class_distribution.png)

---

## 6. Known Biases & Limitations

1. **Severe Class Imbalance:** `other` constitutes `~75.7%` of clean test utterances while `greeting` (`2.0%`) and `trade` (`2.3%`) are ~37× rarer. Accuracy alone is therefore uninformative (`75.7%` for a trivial majority classifier); **Macro-F1** and **PR-AUC** are our primary evaluation metrics.
2. **Silver-Label Origin vs. Pure Human Gold:** Because `gold-ds.csv` was originally annotated using an XLM-RoBERTa teacher plus targeted Cleanlab/rule audits, subtle boundary cases between `other` and `lore`/`quest`/`farewell` reflect teacher-model conventions. Evaluating on the strictly human-audited `test_clean.csv` external holdout exposes this label-shift gap transparently (detailed in [PROJECT_REPORT.md](PROJECT_REPORT.md)).
3. **Single-Label Constraint:** Compound utterances combining two gameplay intents (e.g., *"Hello, show me your wares"*) carry only one ground-truth intent label.
4. **Domain Scope:** Vocabulary and idioms reflect fantasy/sci-fi RPG settings; out-of-domain modern conversation or technical jargon is mitigated by the runtime 2-tier DROP gate.
