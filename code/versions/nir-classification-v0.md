# NIR Dialogue Classification — Initial Baseline Report (v0)

**Status:** Preliminary Baseline Run / Exploratory Experiment  
**Purpose:** Documenting the initial training attempt on the full raw dataset with the inclusion of technical/noise rows marked as `drop`. This run exists in isolation and is not included in the final comparative evaluation (v1 / v2), serving strictly to record the baseline starting point of the research.  
**Architecture:** FastText Pretrained Embeddings + Bi-LSTM (`MultiHeadTextModel`)  
**Validation Split Volume:** 61,190 dialogue utterances (full raw, unfiltered array)  
**Intent Classes (9 classes):** `drop`, `farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`  
**Sentiment Classes (3 classes):** `aggressive`, `friendly`, `neutral`  

---

## 1. Training & Validation Output Screenshot

![Training and Validation Screen v0](v0.png)

---

## 2. Epoch-by-Epoch Training Dynamics

Training was executed across 10 epochs. Below are the recorded metrics for total multi-task loss and macro-averaged F1 scores across both prediction heads:

| Epoch | Total Loss | Intent Macro-F1 | Sentiment Macro-F1 | Model Behavior / Diagnostics |
| :---: | :---: | :---: | :---: | :--- |
| **1** | 1.597 | 0.626 | 0.675 | Initial weight convergence |
| **2** | 1.178 | 0.663 | 0.717 | Rapid sentiment representation gain |
| **3** | 0.991 | 0.667 | **0.718** | Stabilization of validation metric |
| **4** | 0.846 | **0.670** | 0.717 | **Peak Overall Performance (Best Epoch)** |
| **5** | 0.730 | 0.669 | 0.708 | Onset of sentiment metric degradation |
| **6** | 0.641 | 0.663 | 0.707 | Gradual overfitting on training distribution |
| **7** | 0.573 | 0.665 | 0.704 | Loss of generalization capacity |
| **8** | 0.520 | 0.661 | 0.702 | Overfitting on dominant classes |
| **9** | 0.476 | 0.662 | 0.705 | Variance fluctuations on training noise |
| **10** | **0.439** | 0.661 | 0.698 | Lowest loss, but validation F1 below peak |

### Dynamics Breakdown:
* **Optimal Checkpoint:** The network reached its peak generalization balance at **Epoch 4** (Intent Macro-F1: `0.670`, Sentiment Macro-F1: `0.717`) with a loss of `0.846`.
* **Overfitting Phenomenon:** Starting from Epoch 5, the loss continued to drop sharply (reaching `0.439` by Epoch 10). However, the validation F1 scores plateaued and began degrading (sentiment F1 dropped from 0.718 to 0.698). This is a textbook sign of memorizing noise patterns in raw training data.

---

## 3. Detailed Intent Classification Report

Validation was evaluated on the complete raw sample of **61,190 utterances**, encompassing both legitimate gameplay dialogues and technical noise (`drop`):

| Intent Class | Precision | Recall | F1-Score | Support (Utterances) |
| :--- | :---: | :---: | :---: | :---: |
| **`drop`** | 0.772 | 0.722 | **0.746** | 17,140 |
| **`farewell`** | 0.693 | 0.626 | **0.658** | 2,972 |
| **`gratitude`** | 0.860 | 0.841 | **0.850** | 1,068 |
| **`greeting`** | 0.711 | 0.506 | **0.591** | 1,175 |
| **`lore`** | 0.634 | 0.615 | **0.625** | 2,339 |
| **`other`** | 0.770 | 0.846 | **0.806** | 29,658 |
| **`quest`** | 0.644 | 0.541 | **0.588** | 3,368 |
| **`threat`** | 0.616 | 0.483 | **0.542** | 2,318 |
| **`trade`** | 0.655 | 0.603 | **0.628** | 1,152 |
| **Macro Average** | **0.706** | **0.643** | **0.670** | **61,190** |
| **Overall Accuracy** | — | — | **0.750 (75.0%)** | **61,190** |

---

## 4. Confidence Thresholding Analysis

Evaluating model confidence (maximum Softmax probability) demonstrates how filtering by confidence score impacts prediction coverage and accuracy:

| Confidence Threshold | Utterance Coverage (%) | Accuracy on Subset | Operational Trade-off |
| :---: | :---: | :---: | :--- |
| **$\ge 0.0$** | **100.0%** | **0.750 (75.0%)** | Accepting all inferences yields an error rate of 25%. |
| **$\ge 0.5$** | **93.8%** | **0.773 (77.3%)** | Prunes 6.2% of low-confidence predictions; slight accuracy gain (+2.3%). |
| **$\ge 0.7$** | **74.3%** | **0.832 (83.2%)** | Rejects 25.7% of utterances; pushes accuracy to 83.2%. |
| **$\ge 0.9$** | **47.4%** | **0.909 (90.9%)** | Achieving >90% precision requires rejecting over half (52.6%) of all input phrases. |

---

## 5. Diagnostic Findings from the Baseline Run (v0)

1. **Distortion from the Technical `drop` Class:**
   * Retaining the technical class `drop` introduced a secondary majority class (17,140 rows, accounting for 28.0% of the entire validation split).
   * Combined, `other` (29,658) and `drop` (17,140) comprised **76.5% of the total dataset** (46,798 out of 61,190 utterances). Consequently, the neural network expended significant parameter capacity merely attempting to separate technical noise from conversational dialogue.

2. **Severe Recall Degradation on Core Gameplay Classes:**
   * **`threat` (Recall 0.483, F1 0.542):** The model missed over half (51.7%) of actual threat utterances, misattributing them to conversational noise or collapsing them into `other`/`drop`.
   * **`greeting` (Recall 0.506, F1 0.591):** Exactly one out of every two greetings was ignored or misclassified.
   * **`quest` (Recall 0.541, F1 0.588):** Nearly half of quest inquiries were lost.

3. **Core Architectural Takeaway:**
   * This baseline attempt verified that directly training a neural classifier on raw, unfiltered game subtitles containing discarded/drop labels imposes an artificial performance ceiling around **Macro-F1 ~ 0.67**.
   * Run v0 established the clear necessity of dataset hygiene (pruning `drop` strings and questionable labels) prior to training downstream production models.