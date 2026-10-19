# Dataset Enhancement Rules & Iteration Guide

**Repository:** `NLP/fine-tuning/`  
**Purpose:** Standard Operating Procedure (SOP) for iteratively improving the dialogue dataset, eliminating label noise, balancing minority classes, and validating version upgrades.

---

## 1. Core Philosophy: Data-Centric AI

In this project, model performance is constrained not by model architecture (`xlm-roberta-base`, `FastText`, `Bi-LSTM`), but by **label noise** (~59% error rate in suspicious initial annotations) and **extreme class imbalance** (<2% for critical gameplay mechanics like `trade` and `threat`).

Each iteration must follow the closed-loop cycle:

```
+-----------------------------------------------------------------------+
|  1. Audit (Cleanlab / LLM Judge)                                      |
|       |                                                               |
|  2. Human / Model Arbitration -> gold.csv                             |
|       |                                                               |
|  3. Programmatic Rules (common.py / prepare.py)                       |
|       |                                                               |
|  4. Active Learning (Mining high-confidence minority rows)            |
|       |                                                               |
|  5. Multi-Fold Retrain (train.py) -> New OOF Metrics                  |
|       |                                                               |
|  6. Test Set & Corpus Inference (predict.py) -> unl_pred.csv          |
|       |                                                               |
|  7. Documentation & Version Bump (dataset-quality-vX.md)              |
+-----------------------------------------------------------------------+
```

---

## 2. Intent & Sentiment Disambiguation Rules

When auditing or labeling lines, all annotators and automated judges must strictly adhere to the following definitions.

### 2.1 Intent Priority Hierarchy
If a single sentence contains multiple potential intents, apply this strict priority chain:
$$\text{FAREWELL} > \text{THREAT} > \text{QUEST} > \text{TRADE} > \text{LORE} > \text{GRATITUDE} > \text{GREETING} > \text{OTHER} > \text{DROP}$$

* **`FAREWELL` (Highest Priority):** Any mechanical exit from conversation overrides all other actions.  
  * *Example:* *"I'll take this sword, and that's all. Farewell."* $\to$ `farewell` (closing dialogue overrides trade).
* **`THREAT`:** Explicit or implicit intimidation, promise of physical harm, extortion, or blackmail.  
  * *Example:* *"Hand over the purse or you won't live to see dawn."* $\to$ `threat`.  
  * *Note:* Swear words alone without intimidation do **not** constitute a threat.
* **`QUEST`:** Inquiring about, accepting, discussing progress on, or turning in tasks/contracts/rewards.  
  * *Example:* *"I took care of the bandits at the mill. Where's my payment?"* $\to$ `quest`.
* **`TRADE`:** Intent to open the trading/inventory interface: buying, selling, inquiring about prices or available wares.  
  * *Example:* *"Show me what you've got in stock."* $\to$ `trade`.
* **`LORE`:** Asking questions about the world, history, rulers, factions, or spatial navigation (e.g., tavern location).  
  * *Example:* *"Who governs this town?"* $\to$ `lore`.
* **`GRATITUDE`:** Expressing thanks or appreciation for past assistance, gifts, or advice.  
  * *Example:* *"Thank you for your help, Henry."* $\to$ `gratitude`.
* **`GREETING`:** Starting interaction or initial address.  
  * *Note:* If the player greets and immediately asks for trade (*"Hello, show me your wares"*), `trade` wins.
* **`OTHER`:** Coherent dialogue addressed to the listener that does not trigger a game mechanic (jokes, casual opinions, small talk, meta remarks).
* **`DROP` (Rejection Filter):** Lines that must **never** enter training:
  * **NPC Speech:** Lines spoken *by* an NPC *to* the player (merchants advertising, quest givers assigning tasks). The dataset must contain **only** player-to-NPC dialogue!
  * **Stage Directions / Script Markup:** Text inside brackets `[...]`, `*...*`, `<...>` without remaining meaningful speech.
  * **Gibberish / Noise:** Random characters, screams (`"Aaaargh!"`), coughs, file paths, unresolved placeholders (`%s`, `{0}`).
  * **Ambiguous Fragments:** Single-word or vague phrases that cannot be resolved without broader context (*"Really?"*, *"Maybe."*, *"Do it."*).

### 2.2 Sentiment Rules
Intent and sentiment are evaluated **independently**:
* **`neutral`:** Default factual, business-like tone. No direct insult or warmth. Cold threats and standard trade requests are `neutral`.
* **`aggressive`:** Disrespect, insults, overt hostility, mockery, arrogance, or sarcastic belittling.
* **`friendly`:** Warmth, politeness, honorifics (*"Sir"*, *"My friend"*), gratitude, compliments, or empathy.
* **`none`:** Reserved strictly for lines classified as `intent == "drop"`.

---

## 3. Auditing Workflows

### 3.1 Wave 2 Cleanlab Audit (`audit2_intent.csv` & `audit2_sent.csv`)
1. Open `fine-tuning/model/audit2_intent.csv`.
2. Inspect each row comparing:
   * `english` & `russian` (text)
   * `intent` (current dataset label)
   * `pred_intent` (model's prediction)
   * `p_given` vs `p_pred` (confidence distribution)
3. Fill in the column `fix_intent`:
   * If the model's prediction is correct: enter the correct intent name (e.g. `trade`, `threat`, `drop`).
   * If the original dataset label was already correct: enter `ok`.
   * If the line is unclassifiable junk: enter `drop`.
4. Open `fine-tuning/model/audit2_sent.csv` (or `audit3_sent.csv`) and fill in `fix_sent` with `neutral`, `aggressive`, `friendly`, `none`, or `ok` (and optionally `fix_intent` if the row's intent also needs correction or confirmation).
5. Run `python prepare.py`: it will automatically merge verified entries into `gold.csv` and re-index `trainval_clean.csv`.

### 3.2 LLM-as-a-Judge Arbitration (`llm_judge.py`)
Use a strong local LLM (e.g. `qwen2.5:7b` via Ollama) to arbitrate disagreements:
```bash
cd fine-tuning/model
python llm_judge.py --subset all --model qwen2.5:7b --workers 4
```
* **Category A (`llm_intent == oof_intent` & `oof_intent != orig_intent`):**  
  Both the fine-tuned RoBERTa model and the LLM judge agree with each other **against** the existing dataset label.  
  *Action:* **90%+ probability of label error.** Accept suggested fixes in bulk or run a rapid 5-minute manual spot-check in `review_queue.csv`.
* **Category B / C (Split decisions):**  
  Keep existing label or manually resolve if confidence `p_oof > 0.8`.

---

## 4. Active Learning & Minority Class Expansion

Currently, `trade`, `threat`, and `quest` have low F1 scores (0.32 - 0.42) due to severe data scarcity (<150 examples in training).

### Mining Procedure from `unl_pred.csv`:
To mine new clean training instances from the 305k unlabeled corpus:
1. Load `fine-tuning/model/unl_pred.csv`.
2. Filter high-precision candidates for underrepresented classes:
   ```python
   # High-confidence target candidates
   candidates = unl_pred[
       (unl_pred["needs_review"] == False)
       & (unl_pred["p_intent"] >= 0.85)
       & (unl_pred["intent_pred"].isin(["trade", "threat", "quest", "greeting"]))
   ]
```
3. Sample 150–250 rows per minority class.
4. Run automated candidate extraction and NPC-speech filtering:
   ```bash
   python mine_minority.py --n_per_class 200 --min_p_intent 0.85
   ```
5. `prepare.py` will automatically load `mined_minority.csv`, verify split integrity against holdout test, and merge into `trainval_clean.csv`.

---

## 5. End-to-End Execution Sequence for an Iteration

Whenever new audit corrections, rules, or mined samples are ready, execute the pipeline in this exact order:

```bash
cd fine-tuning/model

# Step 0 (Optional): Mine high-confidence minority classes from unl_pred.csv
python mine_minority.py --n_per_class 200

# Step 1: Update gold dataset, apply deterministic rules, rebuild clean splits
python prepare.py

# Step 2: Retrain 5-fold ensemble with xlm-roberta-base and log OOF metrics
python train.py --epochs 5 --bs 32 --lr 2e-5 --tag xlmr

# Step 3: Run Cleanlab on new OOF predictions to generate the next audit wave
python audit.py --tag xlmr --wave 4 --n_int 300 --n_sent 200

# Step 4: Run ensemble inference on holdout test set and full 305k corpus
python predict.py --tag xlmr --thr 0.6
```

---

## 6. Versioning Protocol & Documentation

When an enhancement cycle is completed, create a new tracking document in `fine-tuning/versions/`:

* **Naming Convention:** `dataset-quality-v{N}.md` (e.g., `dataset-quality-v2.md`).
* **Mandatory Sections in each Version Report:**
  1. **Delta Metrics Table:** Comparison of Macro-F1 (Intent & Sentiment) vs previous version.
  2. **Class Breakdown:** Precision, Recall, and F1 for all 9 intents and 3 sentiments.
  3. **Volume Metrics:** Exact count of active training rows, gold verified rows, and `needs_review` percentage in `unl_pred.csv`.
  4. **Summary of Interventions:** List of specific actions performed (e.g. *"Resolved 300 rows in Wave 2 audit; mined 200 high-confidence `trade` samples"*).
  5. **Next Target Thresholds:** Explicit goals for version $N+1$.

