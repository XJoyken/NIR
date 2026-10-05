import os
from pathlib import Path
import pandas as pd

from common import *
print(Path(__file__).parent.parent / 'notebooks' / 'audit_intent.csv')
tv = clean_text(read(Path(__file__).parent.parent / 'notebooks' / "trainval.csv"))
test = clean_text(read(Path(__file__).parent.parent / 'notebooks' / "test_holdout.csv"))
unl = clean_text(read(Path().cwd() / 'subs' / 'subs_clean_copy.csv'))

assert tv.sub_id.is_unique, "sub_id в trainval не уникален"

tv["orig_intent"] = tv["intent"]
tv["orig_sentiment"] = tv["sentiment"]

gold = {}
if os.path.exists(Path(__file__).parent.parent / 'notebooks' / "audit_intent.csv"):
    for r in read(Path(__file__).parent.parent / 'notebooks' / "audit_intent.csv").itertuples():
        v, s = str(r.fix_intent).strip(), str(r.fix_sent).strip()
        d = gold.setdefault(r.sub_id, {})
        if v == "ok":
            d["gold_intent"] = r.intent
        elif v in INTENTS:
            d["gold_intent"] = v
        if s in SENTS or s == "none":
            d["gold_sent"] = s
if os.path.exists(Path(__file__).parent.parent / 'notebooks' / "audit_sent.csv"):
    for r in read(Path(__file__).parent.parent / 'notebooks' / "audit_sent.csv").itertuples():
        s = str(r.fix_sent).strip()
        d = gold.setdefault(r.sub_id, {})
        if s == "ok":
            d["gold_sent"] = r.sentiment
        elif s in SENTS:
            d["gold_sent"] = s

g = pd.DataFrame([{"sub_id": k, **v} for k, v in gold.items() if v])
if len(g):
    g = g[g.sub_id.isin(tv.sub_id)]
    for c in ("gold_intent", "gold_sent"):
        if c not in g:
            g[c] = ""
        g[c] = g[c].fillna("")
    g.loc[g.gold_intent == "drop", "gold_sent"] = "none"
    g = g.merge(tv[["sub_id", "english", "russian", "orig_intent", "orig_sentiment"]], on="sub_id")
    g.to_csv(Path(__file__).parent / "gold.csv", sep=SEP, index=False)
    print(f"gold: {len(g)} строк | intent: {(g.gold_intent != '').sum()} | sentiment: {(g.gold_sent != '').sum()}")

    gi = tv.sub_id.map(g.set_index("sub_id").gold_intent).fillna("")
    gs = tv.sub_id.map(g.set_index("sub_id").gold_sent).fillna("")
    n_i, n_s = ((gi != "") & (gi != tv.intent)).sum(), ((gs != "") & (gs != tv.sentiment)).sum()
    tv.loc[gi != "", "intent"] = gi[gi != ""]
    tv.loc[gs != "", "sentiment"] = gs[gs != ""]
    print(f"исправлено меток: intent {n_i}, sentiment {n_s}")

tv.loc[tv.intent == "drop", "sentiment"] = "none"
tv.loc[(tv.intent != "drop") & (tv.sentiment == "none"), "sentiment"] = ""

# правила
for name, df in (("trainval", tv), ("test", test), ("unlabeled", unl)):
    add_rules(df)
    print(f"\n[{name}] rule_drop: {df.rule_drop.sum()} из {len(df)}")
    print(df.rule_reason[df.rule_drop].value_counts().to_dict())

print("\nПравила vs ваши метки (trainval):")
print(pd.crosstab(tv.rule_reason, tv.intent))

exc = tv[tv.rule_drop & (tv.intent != "drop")]
exc[["sub_id", "english", "russian", "intent", "rule_reason", "lang_en"]].to_csv(
    Path(__file__).parent / "rule_exceptions.csv", sep=SEP, index=False)
print(f"\nИсключения (правило сказало drop, метка не drop): {len(exc)} -> rule_exceptions.csv")

fr = tv[tv.rule_reason == "foreign"]
rev = pd.concat([fr[fr.intent != "drop"], fr[fr.intent == "drop"].head(30)])
rev[["english", "russian", "lang_en", "intent"]].to_csv(Path(__file__).parent / "foreign_review.csv", sep=SEP, index=False)
print(f"foreign_review.csv: {len(rev)} строк — просмотрите, нет ли настоящего английского")

# сохранение
encode(tv)
encode(test)
tv.to_csv(Path(__file__).parent / "trainval_clean.csv", sep=SEP, index=False)
test.to_csv(Path(__file__).parent / "test_clean.csv", sep=SEP, index=False)
print("\nсохранено: trainval_clean.csv, test_clean.csv")
print("rule_drop строки исключаются из обучения (см. 02_train_cv.py).")