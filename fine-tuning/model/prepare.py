import os
import re
from pathlib import Path
import pandas as pd

from common import *

BASE_DIR = Path(__file__).parent
NB_DIR = BASE_DIR.parent / 'notebooks'
ROOT_DIR = BASE_DIR.parent.parent

tv = clean_text(read(NB_DIR / "trainval.csv"))
test = clean_text(read(NB_DIR / "test_holdout.csv"))
unl = clean_text(read(ROOT_DIR / 'subs' / 'subs_clean_copy.csv'))

assert tv.sub_id.is_unique, "sub_id в trainval не уникален"

tv["orig_intent"] = tv["intent"]
tv["orig_sentiment"] = tv["sentiment"]
tv["is_mined"] = False

mined_path = BASE_DIR / "mined_minority.csv"
if mined_path.exists():
    mined_df = clean_text(read(mined_path))
    assert not mined_df.sub_id.isin(tv.sub_id).any(), "sub_id из mined_minority пересекается с trainval"
    assert not mined_df.sub_id.isin(test.sub_id).any(), "sub_id из mined_minority пересекается с test"
    mined_df["is_mined"] = True
    for c in ("orig_intent", "orig_sentiment"):
        if c not in mined_df.columns:
            mined_df[c] = mined_df["intent"] if c == "orig_intent" else mined_df["sentiment"]
    tv = pd.concat([tv, mined_df], ignore_index=True)
    print(f"Добавлено {len(mined_df)} строк из {mined_path.name}. Итого trainval: {len(tv)}")

gold = {}
gold_path = BASE_DIR / "gold.csv"
if gold_path.exists():
    for r in read(gold_path).itertuples():
        d = gold.setdefault(r.sub_id, {})
        gi = str(getattr(r, "gold_intent", "")).strip()
        gs = str(getattr(r, "gold_sent", "")).strip()
        if gi in INTENTS:
            d["gold_intent"] = gi
        if gs in SENTS or gs == "none":
            d["gold_sent"] = gs


def _wave_key(p: Path):
    m = re.search(r"audit(\d+)_", p.name)
    wave = int(m.group(1)) if m else 1
    is_sent = 1 if p.name.endswith("_sent.csv") else 0
    return (wave, is_sent, str(p))


audit_files = sorted(
    list(NB_DIR.glob("audit*_intent.csv"))
    + list(NB_DIR.glob("audit*_sent.csv"))
    + list(BASE_DIR.glob("audit*_intent.csv"))
    + list(BASE_DIR.glob("audit*_sent.csv")),
    key=_wave_key,
)

for p in audit_files:
    df_a = read(p)
    has_int = "fix_intent" in df_a.columns
    overwrite = p.parent == BASE_DIR
    for r in df_a.itertuples():
        v = str(r.fix_intent).strip() if has_int else ""
        s = str(r.fix_sent).strip()
        if not v and not s:
            continue
        d = gold.setdefault(r.sub_id, {})
        if overwrite or "gold_intent" not in d:
            if v == "ok" and r.intent in INTENTS:
                d["gold_intent"] = r.intent
            elif v in INTENTS:
                d["gold_intent"] = v
        if d.get("gold_intent") == "drop":
            d["gold_sent"] = "none"
        elif overwrite or "gold_sent" not in d:
            if s == "ok" and (r.sentiment in SENTS or r.sentiment == "none"):
                d["gold_sent"] = r.sentiment
            elif s in SENTS or s == "none":
                d["gold_sent"] = s

g = pd.DataFrame([{"sub_id": k, **v} for k, v in gold.items() if v])
if len(g):
    g = g[g.sub_id.isin(tv.sub_id)]
    for c in ("gold_intent", "gold_sent"):
        if c not in g:
            g[c] = ""
        g[c] = g[c].fillna("")
    g.loc[g.gold_intent == "drop", "gold_sent"] = "none"
    g.loc[(g.gold_intent != "") & (g.gold_intent != "drop") & (g.gold_sent == "none"), "gold_sent"] = ""
    g = g.merge(tv[["sub_id", "english", "russian", "orig_intent", "orig_sentiment"]], on="sub_id")
    g.to_csv(gold_path, sep=SEP, index=False)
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