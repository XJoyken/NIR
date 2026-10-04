import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from transformers import AutoTokenizer

from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="xlmr")
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--thr", type=float, default=0.6)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
pad = tok.pad_token_id
test = encode(clean_text(read(Path(__file__).parent / "test_clean.csv")))
unl = add_rules(clean_text(read(Path(__file__).parent.parent.parent / 'subs' / "subs_clean_copy.csv")))
print(f"unlabeled: {len(unl)} | rule_drop: {unl.rule_drop.sum()} | {unl.rule_reason[unl.rule_drop].value_counts().to_dict()}")

ids_t, ids_u = tokenize(tok, test), tokenize(tok, unl)
folds = [int(x) for x in args.folds.split(",")]
Ti = np.zeros((len(test), len(INTENTS)), np.float32)
Ts = np.zeros((len(test), len(SENTS)), np.float32)
Ui = np.zeros((len(unl), len(INTENTS)), np.float32)
Us = np.zeros((len(unl), len(SENTS)), np.float32)

for f in folds:
    model = MT(pretrained=False).to("cuda")
    model.load_state_dict(torch.load(Path(__file__).parent / f"models/{args.tag}_fold{f}.pt"))
    a, b = predict(model, ids_t, pad)
    Ti += a / len(folds)
    Ts += b / len(folds)
    a, b = predict(model, ids_u, pad)
    Ui += a / len(folds)
    Us += b / len(folds)
    print(f"fold {f} готов")
    del model
    torch.cuda.empty_cache()


def finalize(df, Pi, Ps, thr):
    out = df.copy()
    out["intent_pred"] = [INTENTS[i] for i in Pi.argmax(1)]
    out["p_intent"] = Pi.max(1).round(4)
    out["sentiment_pred"] = [SENTS[i] for i in Ps.argmax(1)]
    out["p_sent"] = Ps.max(1).round(4)
    r = out.rule_drop.values
    out.loc[r, "intent_pred"], out.loc[r, "p_intent"] = "drop", 1.0
    d = (out.intent_pred == "drop").values
    out.loc[d, "sentiment_pred"], out.loc[d, "p_sent"] = "none", 1.0
    out["needs_review"] = (~r) & ((out.p_intent < thr) | (~d & (out.p_sent < thr)))
    return out


T = finalize(test, Ti, Ts, args.thr)
y, p = test.intent_id.values, T.intent_pred.map(I2ID).values
print("\n=== HOLDOUT (метки теста не аудировались, это нижняя оценка) ===")
print(f"intent macro-F1: {f1_score(y, p, average='macro'):.3f}")
rng, vals = np.random.default_rng(0), []
for _ in range(300):
    i = rng.integers(0, len(y), len(y))
    vals.append(f1_score(y[i], p[i], average="macro"))
print(f"95% интервал (bootstrap): {np.percentile(vals, 2.5):.3f} – {np.percentile(vals, 97.5):.3f}")
print(classification_report(y, p, target_names=INTENTS, digits=3))
ms = test.sent_id.values >= 0
print(f"sentiment macro-F1 (на не-drop): {f1_score(test.sent_id.values[ms], Ts[ms].argmax(1), average='macro'):.3f}")

U = finalize(unl, Ui, Us, args.thr)
cols = ["sub_id", "english", "russian", "sentiment_pred", "intent_pred", "p_intent", "p_sent", "needs_review", "rule_reason"]
U[cols].to_csv(Path(__file__).parent / "unl_pred.csv", sep=SEP, index=False)
np.save(Path(__file__).parent / "unl_probs_int.npy", Ui)
np.save(Path(__file__).parent / "unl_probs_sent.npy", Us)

print("\nРаспределение intent в 300к vs в размеченных (ожидаем похожее):")
print(pd.concat([U.intent_pred.value_counts(normalize=True).rename("pred_300k"),
                 test.intent.value_counts(normalize=True).rename("labeled")], axis=1).round(3))
print(f"needs_review: {U.needs_review.sum()} ({U.needs_review.mean():.1%})")
print("сохранено: unl_pred.csv")