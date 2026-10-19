import argparse
import os

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from sklearn.metrics import f1_score

from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="xlmr")
ap.add_argument("--n_int", type=int, default=300)
ap.add_argument("--n_sent", type=int, default=200)
ap.add_argument("--wave", type=int, default=4)
args = ap.parse_args()

tv = encode(clean_text(read(Path(__file__).parent / "trainval_clean.csv")))
Pi, Ps = np.load(Path(__file__).parent / f"oof_{args.tag}_int.npy"), np.load(Path(__file__).parent / f"oof_{args.tag}_sent.npy")
m = ~tv.rule_drop.values
is_mined = tv.is_mined.values.astype(bool) if "is_mined" in tv.columns else np.zeros(len(tv), bool)
m_orig = m & ~is_mined
yi, ys = tv.intent_id.values, tv.sent_id.values
pred, conf = Pi.argmax(1), Pi.max(1)

true = tv.intent[m_orig]
pr = pd.Series([INTENTS[i] for i in pred[m_orig]], index=tv.index[m_orig], name="pred")
print("Строки — ваша метка, столбцы — предсказание модели (Original TrainVal):")
print(pd.crosstab(true, pr))

print("\nПорог | не-drop предсказаний | precision не-drop | macro-F1 (All) | macro-F1 (Orig)")
for thr in [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    safe = np.where((pred != 0) & (conf < thr), 0, pred)
    nd = (safe != 0) & m
    nd_orig = (safe != 0) & m_orig
    prec = (safe[nd_orig] == yi[nd_orig]).mean() if nd_orig.any() else float("nan")
    f1_all = f1_score(yi[m], safe[m], average="macro")
    f1_orig = f1_score(yi[m_orig], safe[m_orig], average="macro")
    print(f"{thr:4.1f}  | {nd.sum():5d}               | {prec:.3f}             | {f1_all:.3f}          | {f1_orig:.3f}")

gold_path = Path(__file__).parent / "gold.csv"
if os.path.exists(gold_path):
    g_df = read(gold_path)
    seen_int = set(g_df[g_df.gold_intent != ""].sub_id)
    seen_sent = set(g_df[g_df.gold_sent != ""].sub_id)
else:
    seen_int, seen_sent = set(), set()
COLS = ["sub_id", "english", "russian", "intent", "sentiment"]

int_out = f"audit{args.wave}_intent.csv"
sent_out = f"audit{args.wave}_sent.csv"

# Аудит запускается строго на исходных (human-annotated) строках датасета,
# чтобы находить и исправлять реальные ошибки разметки в gold.csv
idx = np.where(m_orig)[0]
iss = find_label_issues(labels=yi[idx], pred_probs=Pi[idx], return_indices_ranked_by="self_confidence", n_jobs=1)
iss = [idx[i] for i in iss if tv.sub_id.iloc[idx[i]] not in seen_int][:args.n_int]
a = tv.iloc[iss][COLS].copy()
a["pred_intent"] = [INTENTS[i] for i in pred[iss]]
a["p_given"] = Pi[iss, yi[iss]].round(3)
a["p_pred"] = conf[iss].round(3)
a["fix_intent"], a["fix_sent"] = "", ""
a.to_csv(Path(__file__).parent / int_out, sep=SEP, index=False)

idx_s = np.where(m_orig & (ys >= 0))[0]
iss_s = find_label_issues(labels=ys[idx_s], pred_probs=Ps[idx_s], return_indices_ranked_by="self_confidence", n_jobs=1)
iss_s = [idx_s[i] for i in iss_s if tv.sub_id.iloc[idx_s[i]] not in seen_sent][:args.n_sent]
b = tv.iloc[iss_s][COLS].copy()
b["pred_sent"] = [SENTS[i] for i in Ps[iss_s].argmax(1)]
b["p_given"] = Ps[iss_s, ys[iss_s]].round(3)
b["p_pred"] = Ps[iss_s].max(1).round(3)
b["fix_intent"], b["fix_sent"] = "", ""
b.to_csv(Path(__file__).parent / sent_out, sep=SEP, index=False)
print(f"\nсохранено: {int_out} ({len(a)}), {sent_out} ({len(b)})")