import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from common import *
# replace with prompt.md in further versions
SYSTEM = """You label lines from video-game dialogue (Skyrim, Cyberpunk 2077, Kingdom Come Deliverance).
Each line comes as an English text and a Russian translation (the translation may be imperfect; use both).
The dataset must contain ONLY lines that the PLAYER character says to an NPC. Everything else is dropped.

STEP 1. DROP the line (intent "drop") if it is one of:
- gibberish: random characters, noises without words (coughs, "hmmm", "ughhh"), heavy filler that corrupts the sentence, empty or punctuation-only text.
- code: markup, variables, file paths, IDs, unresolved placeholders (%s, {0}, <name>, $var$) replacing essential meaning.
- stage_direction: developer remarks / action or sound descriptions: [Merchant sighs], (laughs), *sighs*. EXCEPTION: if meaningful speech remains outside the brackets, e.g. "[Step away] See ya", ignore the brackets and classify the speech.
- narration: third-person narrative, as a narrator would tell it.
- npc_speech: lines clearly spoken BY an NPC TO the player: a merchant advertising wares, a quest giver assigning a task, an NPC telling lore, an NPC thanking the player for a job. An NPC offering a trade is NOT trade; an NPC giving a quest is NOT quest; an NPC thanking is NOT gratitude; an NPC telling lore is NOT lore.
- third_party_dialogue: conversation between other people (addressing a named third character, answering an unseen statement).
- ambiguous: too short / vague / context-dependent to classify without guessing ("Really?", "Do it.", "Maybe.", "Here."). Better to drop than to guess.
- no_category: fictional language, incantations, chants, battle cries, pure interjections.
- foreign: text that is not English/Russian.

STEP 2. Otherwise choose the intent of the PLAYER's line:
- trade: player wants to buy, sell, barter, asks about goods or prices.
- threat: player threatens, intimidates, warns of violence.
- greeting: player greets.
- farewell: player says goodbye or ends the conversation.
- gratitude: player thanks.
- quest: player asks about, accepts, reports on or discusses a task, job, mission.
- lore: player asks about the world, history, people, rumors.
- other: any other normal player line (opinions, questions, answers, banter, emotions).
If unsure between a specific intent and "other", choose "other". If unsure between keeping and dropping, choose drop.

STEP 3. Sentiment of a kept line: friendly / aggressive / neutral. For dropped lines sentiment is "none".

Examples:
"Take a look at my wares, stranger." -> {"reason":"npc_speech","intent":"drop","sentiment":"none"}
"What do you have for sale?" -> {"reason":"keep","intent":"trade","sentiment":"neutral"}
"[Step away] See ya, Judy." -> {"reason":"keep","intent":"farewell","sentiment":"friendly"}
"[Merchant sighs and crosses his arms]" -> {"reason":"stage_direction","intent":"drop","sentiment":"none"}
"Get out of my way or I'll cut you down." -> {"reason":"keep","intent":"threat","sentiment":"aggressive"}

Answer with ONE JSON object and nothing else:
{"reason": "<drop reason or keep>", "intent": "<drop|trade|threat|greeting|farewell|gratitude|quest|lore|other>", "sentiment": "<friendly|aggressive|neutral|none>"}"""

ap = argparse.ArgumentParser()
ap.add_argument("--subset", choices=["gold", "all"], default="gold")
ap.add_argument("--url", default="http://localhost:11434/v1")
ap.add_argument("--model", default="qwen2.5:7b")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--tag", default="q7")
ap.add_argument("--oof_tag", default="xlmr")
args = ap.parse_args()

tv = clean_text(read("trainval_clean.csv"))
gold = read("gold.csv") if os.path.exists("gold.csv") else pd.DataFrame()
df = tv[tv.sub_id.isin(gold.sub_id)] if args.subset == "gold" else tv[~tv.rule_drop]

cache = f"judge_{args.tag}.jsonl"
res = {}
if os.path.exists(cache):
    for line in open(cache, encoding="utf-8"):
        d = json.loads(line)
        res[d["sub_id"]] = d
todo = df[~df.sub_id.isin(res)]
print(f"к обработке: {len(todo)} (уже в кэше: {len(res)})")


def parse(txt):
    m = re.search(r"\{.*?\}", txt, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    it, se = str(d.get("intent", "")).lower().strip(), str(d.get("sentiment", "")).lower().strip()
    if it not in INTENTS:
        return None
    se = "none" if it == "drop" else (se if se in SENTS else "")
    return {"reason": str(d.get("reason", "")), "intent": it, "sentiment": se}


lock, sess = threading.Lock(), requests.Session()


def judge(row):
    body = {"model": args.model, "temperature": 0, "max_tokens": 80,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"English: {row.english}\nRussian: {row.russian}"}]}
    for _ in range(2):
        try:
            r = sess.post(f"{args.url}/chat/completions", json=body, timeout=180)
            out = parse(r.json()["choices"][0]["message"]["content"])
            if out:
                out["sub_id"] = row.sub_id
                with lock, open(cache, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
                return out
        except Exception as e:
            err = e
    return None


with ThreadPoolExecutor(args.workers) as ex:
    outs = list(ex.map(judge, todo.itertuples()))
print(f"не удалось распарсить: {sum(o is None for o in outs)}")

res = {}
for line in open(cache, encoding="utf-8"):
    d = json.loads(line)
    res[d["sub_id"]] = d
J = pd.DataFrame(list(res.values())).rename(columns={"intent": "llm_intent", "sentiment": "llm_sent", "reason": "llm_reason"})

if len(gold):
    G = gold.merge(J, on="sub_id")
    gi = G[G.gold_intent != ""]
    if len(gi):
        ok = gi.orig_intent == gi.gold_intent
        print("\n=== INTENT: совпадение с вашим вердиктом ===")
        print(f"LLM   : {(gi.llm_intent == gi.gold_intent).mean():.1%}  (n={len(gi)})")
        print(f"старая метка: {ok.mean():.1%}")
        print(f"LLM на строках, где старая метка верна : {(gi.llm_intent == gi.gold_intent)[ok].mean():.1%} (n={ok.sum()})")
        print(f"LLM на строках, где старая метка неверна: {(gi.llm_intent == gi.gold_intent)[~ok].mean():.1%} (n={(~ok).sum()})")
    gs = G[G.gold_sent != ""]
    if len(gs):
        print("\n=== SENTIMENT ===")
        print(f"LLM: {(gs.llm_sent == gs.gold_sent).mean():.1%} | старая метка: {(gs.orig_sentiment == gs.gold_sent).mean():.1%} (n={len(gs)})")
    print("\nКритерий: LLM заметно выше старой метки и ≥ ~80% на строках, где старая метка верна -> можно доверять.")

oof_path = f"oof_{args.oof_tag}_int.npy"
if args.subset == "all" and os.path.exists(oof_path):
    Pi = np.load(oof_path)
    t = tv.copy()
    t["oof_intent"] = [INTENTS[i] for i in Pi.argmax(1)]
    t["p_oof"] = Pi.max(1).round(3)
    q = t[~t.rule_drop].merge(J, on="sub_id")
    A = (q.llm_intent == q.oof_intent) & (q.oof_intent != q.intent)
    B = (q.llm_intent != q.intent) & (q.oof_intent == q.intent)
    C = (q.oof_intent != q.intent) & (q.llm_intent == q.intent) & (q.p_oof > 0.7)
    q["cat"] = np.select([A, B, C], ["A", "B", "C"], "")
    q = q[q.cat != ""].sort_values(["cat", "p_oof"], ascending=[True, False])
    q["suggested"] = np.where(q.cat == "A", q.llm_intent, "")
    q["fix_intent"] = ""
    cols = ["sub_id", "english", "russian", "intent", "sentiment", "llm_intent", "oof_intent",
            "p_oof", "llm_sent", "llm_reason", "cat", "suggested", "fix_intent"]
    q[cols].to_csv("review_queue.csv", sep=SEP, index=False)
    print("\nreview_queue.csv:", q.cat.value_counts().to_dict())
    print("A = LLM и fine-tuned модель согласны друг с другом против метки (самые вероятные ошибки разметки)")
    print("B = только LLM против метки; C = только модель против метки (уверенно)")
    print(pd.crosstab(q[q.cat == "A"].intent, q[q.cat == "A"].llm_intent))