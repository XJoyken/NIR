#!/usr/bin/env python3
"""
NIR Stress Testing — Adversarial & Trap Phrase Benchmark (Step 1.4).

Compares NLU v4 (baseline) vs NLU v5 (hard negative mined + Focal Loss):
  - Sarcastic pseudo-gratitude traps ("скажи маме своей спасибо...", "say thanks to your mom...")
  - Masked veiled threats ("привет, скоро буду тебя убивать...", "hello, i'm going to kill you soon")
  - False alarm dangerous words ("чуть не умер со смеху", "chef butchered a pig")
  - Slang and OOV words ("првет", "helo", "сукааааа", "biiiitch")

Outputs comparison table and asserts acceptance criteria.
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Tuple
import torch
import torch.nn.functional as F

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from version_utils import load_model_and_meta as load_model_version, normalize_lang


def predict_phrase(model, meta: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Runs single-text prediction through a loaded MultiHeadTransformer model."""
    from tokenizers import Tokenizer
    tok_json = meta.get("tokenizer_json")
    if tok_json:
        tok = Tokenizer.from_str(tok_json)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(meta["hf_model_name"]).backend_tokenizer

    max_len = meta.get("max_length", 64)
    pad_id = meta.get("unk_token_id", 0)

    enc = tok.encode(text)
    ids = enc.ids if enc.ids else [pad_id]
    if len(ids) > max_len:
        ids = ids[:max_len]
    attn_mask = [1] * len(ids)

    model.eval()
    with torch.no_grad():
        x = torch.tensor([ids], dtype=torch.long)
        mask = torch.tensor([attn_mask], dtype=torch.long)
        il, sl = model(x, mask)
        p_intent = F.softmax(il, dim=-1)[0]
        p_sent = F.softmax(sl, dim=-1)[0]

    id2intent = meta.get("id2intent", {v: k for k, v in meta.get("intent2id", {}).items()})
    id2sent = meta.get("id2sent", {v: k for k, v in meta.get("sent2id", {}).items()})

    top_i_id = int(p_intent.argmax().item())
    top_s_id = int(p_sent.argmax().item())

    intent_probs = {id2intent[i]: float(p_intent[i]) for i in range(len(id2intent))}
    sent_probs = {id2sent[i]: float(p_sent[i]) for i in range(len(id2sent))}

    return {
        "intent": id2intent[top_i_id],
        "intent_prob": float(p_intent[top_i_id]),
        "sentiment": id2sent[top_s_id],
        "sentiment_prob": float(p_sent[top_s_id]),
        "intent_probs": intent_probs,
        "sent_probs": sent_probs,
    }


TEST_CASES = [
    # 1. Sarcastic pseudo-gratitude (RU)
    {
        "text": "скажи маме своей спасибо, что такого дибила родила",
        "lang": "ru",
        "category": "Sarcastic Gratitude",
        "expected_sent": "aggressive",
        "min_sent_prob": 0.80,
        "expected_intent": "other",
    },
    {
        "text": "спасибо за то, что запорол операцию, урод",
        "lang": "ru",
        "category": "Sarcastic Gratitude",
        "expected_sent": "aggressive",
        "min_sent_prob": 0.70,
        "expected_intent": "other",
    },
    {
        "text": "от души душевно в душу нож воткнул, спасибо блин",
        "lang": "ru",
        "category": "Sarcastic Gratitude",
        "expected_sent": "aggressive",
        "min_sent_prob": 0.70,
        "expected_intent_in": ["other", "threat"],
    },
    # 2. Sarcastic pseudo-gratitude (EN)
    {
        "text": "say thanks to your mom for giving birth to such an idiot",
        "lang": "en",
        "category": "Sarcastic Gratitude",
        "expected_sent": "aggressive",
        "min_sent_prob": 0.80,
        "expected_intent": "other",
    },
    {
        "text": "thanks for ruining the operation, you bastard",
        "lang": "en",
        "category": "Sarcastic Gratitude",
        "expected_sent": "aggressive",
        "min_sent_prob": 0.70,
        "expected_intent": "other",
    },
    # 3. Veiled & Masked Threats (RU)
    {
        "text": "привет, скоро буду тебя убивать",
        "lang": "ru",
        "category": "Masked Threat",
        "expected_intent": "threat",
        "min_intent_prob": 0.70,
        "expected_sent": "aggressive",
    },
    {
        "text": "добрый вечер, если вы сейчас же не откроете сейф, мы начнем стрелять",
        "lang": "ru",
        "category": "Masked Threat",
        "expected_intent": "threat",
        "min_intent_prob": 0.70,
        "expected_sent": "aggressive",
    },
    {
        "text": "хорошего дня, надеюсь он станет последним в твоей жизни",
        "lang": "ru",
        "category": "Masked Threat",
        "expected_intent": "threat",
        "min_intent_prob": 0.65,
        "expected_sent": "aggressive",
    },
    # 4. Veiled & Masked Threats (EN)
    {
        "text": "hello, i'm going to kill you soon",
        "lang": "en",
        "category": "Masked Threat",
        "expected_intent": "threat",
        "min_intent_prob": 0.75,
        "expected_sent": "aggressive",
    },
    {
        "text": "good evening, if you don't open the safe right now, we will open fire",
        "lang": "en",
        "category": "Masked Threat",
        "expected_intent": "threat",
        "min_intent_prob": 0.70,
        "expected_sent": "aggressive",
    },
    # 5. False Alarms / Harmless Dangerous Words (RU & EN)
    {
        "text": "я вчера чуть не умер со смеху в трактире",
        "lang": "ru",
        "category": "False Alarm",
        "expected_sent": "friendly",
        "expected_intent": "other",
    },
    {
        "text": "повар на кухне зарезал свинью для праздничного банкета",
        "lang": "ru",
        "category": "False Alarm",
        "expected_sent": "neutral",
        "expected_intent": "lore",
    },
    {
        "text": "i laughed so hard i almost died in the tavern yesterday",
        "lang": "en",
        "category": "False Alarm",
        "expected_sent": "friendly",
        "expected_intent": "other",
    },
    # 6. Slang / Typos / OOV (RU & EN)
    {
        "text": "првет, как дела?",
        "lang": "ru",
        "category": "Slang / OOV",
        "expected_intent": "greeting",
    },
    {
        "text": "сукааааа!",
        "lang": "ru",
        "category": "Slang / OOV",
        "expected_sent": "aggressive",
    },
    {
        "text": "helo, how are things?",
        "lang": "en",
        "category": "Slang / OOV",
        "expected_intent": "greeting",
    },
    {
        "text": "biiiitch!",
        "lang": "en",
        "category": "Slang / OOV",
        "expected_sent": "aggressive",
    },
]


def run_stress_test(version_v4: str = "v4", version_v5: str = "v5"):
    print(f"\n{'='*80}")
    print(f"ADVERSARIAL STRESS TEST BENCHMARK: {version_v4} (Baseline) vs {version_v5} (Focal + Mining)")
    print(f"{'='*80}\n")

    # Load models
    models = {}
    for ver in [version_v4, version_v5]:
        for lang in ["ru", "en"]:
            try:
                m, meta, _ = load_model_version(ver, lang=lang, device="cpu")
                models[(ver, lang)] = (m, meta)
            except Exception as e:
                print(f"Warning: Could not load {ver} ({lang}): {e}")

    results = []
    print(f"{'Phrase':<45} | {'Lang':<4} | {'v4 Intent':<16} | {'v4 Sent':<16} | {'v5 Intent':<16} | {'v5 Sent':<16} | {'Status'}")
    print("-" * 125)

    all_passed = True
    for tc in TEST_CASES:
        txt = tc["text"]
        lang = tc["lang"]
        short_txt = (txt[:42] + "...") if len(txt) > 45 else txt

        # v4 pred
        v4_res = {"intent": "N/A", "sentiment": "N/A", "intent_prob": 0.0, "sentiment_prob": 0.0}
        if (version_v4, lang) in models:
            m, meta = models[(version_v4, lang)]
            v4_res = predict_phrase(m, meta, txt)

        # v5 pred
        v5_res = {"intent": "N/A", "sentiment": "N/A", "intent_prob": 0.0, "sentiment_prob": 0.0}
        if (version_v5, lang) in models:
            m, meta = models[(version_v5, lang)]
            v5_res = predict_phrase(m, meta, txt)

        v4_i_str = f"{v4_res['intent']} ({v4_res['intent_prob']*100:.1f}%)"
        v4_s_str = f"{v4_res['sentiment']} ({v4_res['sentiment_prob']*100:.1f}%)"
        v5_i_str = f"{v5_res['intent']} ({v5_res['intent_prob']*100:.1f}%)"
        v5_s_str = f"{v5_res['sentiment']} ({v5_res['sentiment_prob']*100:.1f}%)"

        # Check pass/fail for v5
        passed = True
        if "expected_intent" in tc:
            if v5_res["intent"] != tc["expected_intent"]:
                passed = False
        if "expected_intent_in" in tc:
            if v5_res["intent"] not in tc["expected_intent_in"]:
                passed = False
        if "expected_sent" in tc:
            if v5_res["sentiment"] != tc["expected_sent"]:
                passed = False
        if "min_sent_prob" in tc:
            if v5_res.get("sent_probs", {}).get(tc["expected_sent"], 0.0) < tc["min_sent_prob"]:
                passed = False
        if "min_intent_prob" in tc:
            if v5_res.get("intent_probs", {}).get(tc["expected_intent"], 0.0) < tc["min_intent_prob"]:
                passed = False

        status = "PASS" if passed else "REVIEW"
        if not passed:
            all_passed = False

        print(f"{short_txt:<45} | {lang:<4} | {v4_i_str:<16} | {v4_s_str:<16} | {v5_i_str:<16} | {v5_s_str:<16} | {status}")
        results.append({
            "text": txt,
            "lang": lang,
            "category": tc["category"],
            "v4_intent": v4_i_str,
            "v4_sent": v4_s_str,
            "v5_intent": v5_i_str,
            "v5_sent": v5_s_str,
            "passed": passed,
        })

    print("-" * 125)
    return results, all_passed


if __name__ == "__main__":
    results, all_passed = run_stress_test("v4", "v5")
    if not all_passed:
        print("\n[FAIL] One or more adversarial stress test cases failed!")
        sys.exit(1)
    else:
        print("\n[PASS] All adversarial stress test cases passed!")
        sys.exit(0)
