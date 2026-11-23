#!/usr/bin/env python3
"""
Post-training verification suite for NLU v5 RU ONNX INT8 (colloquial voice + chase + OOD traps).

Run on PC right after:
  1. python code/run_transformer_v5.py --lang ru --version v5 --epochs 6
  2. python code/export_nlu_onnx.py --lang ru --version v5
  3. python code/verify_nlu_voice_cases.py
"""

import sys
import pickle
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DIR = SCRIPT_DIR / "model-versions" / "v5"
META_PATH = MODEL_DIR / "nir_meta_ru.pkl"
ONNX_PATH = MODEL_DIR / "nir_nlu_ru_int8.onnx"


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def main() -> int:
    if not META_PATH.exists() or not ONNX_PATH.exists():
        print(f"ERROR: Missing model files in {MODEL_DIR}")
        return 1

    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)

    id2intent = meta["id2intent"]
    id2sent = meta["id2sent"]
    tok = Tokenizer.from_str(meta["tokenizer_json"])
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

    # (phrase, expected_intents_set, expected_sent_or_None, expect_valid_not_drop)
    cases = [
        # Colloquial farewells (must NOT drop!)
        ("Ну давай пока!", {"farewell"}, None, True),
        ("Пока!", {"farewell"}, None, True),
        ("Пока", {"farewell"}, None, True),
        ("Давай пока", {"farewell"}, None, True),
        ("Ну пока", {"farewell"}, None, True),
        ("Ладно, пока", {"farewell"}, None, True),
        ("Бывай!", {"farewell"}, None, True),
        ("До свидания", {"farewell"}, None, True),
        ("Счастливо!", {"farewell"}, None, True),
        # Homonym contrast ("пока" as conjunction -> must NOT be farewell!)
        ("Пока не знаю.", {"other"}, "neutral", True),
        ("Подожди пока.", {"other"}, "neutral", True),
        # Chase / pursuit commands (must be aggressive and NOT farewell!)
        ("Куда побежал? Иди сюда ко мне.", {"other", "threat"}, "aggressive", True),
        ("Куда побежал?!", {"other", "threat"}, "aggressive", True),
        ("А ну стой!", {"other", "threat"}, "aggressive", True),
        ("Вернись сюда!", {"other", "threat"}, "aggressive", True),
        # Threats & robbery
        ("Отдавай кошелёк!", {"threat"}, "aggressive", True),
        ("Гони деньги!", {"threat"}, "aggressive", True),
        ("Я тебя убью!", {"threat"}, "aggressive", True),
        ("Убью тебя!", {"threat"}, "aggressive", True),
        ("Сейчас я тебе врежу!", {"threat"}, "aggressive", True),
        # Greetings / beckoning / trade / gratitude
        ("Привет!", {"greeting"}, None, True),
        ("Эй ты!", {"greeting", "other"}, None, True),
        ("Подойди сюда", {"other"}, "neutral", True),
        ("Что продаёшь?", {"trade"}, None, True),
        ("Спасибо большое", {"gratitude"}, "friendly", True),
    ]

    passed = 0
    failed = 0

    print("=" * 105)
    print(f"VERIFYING {ONNX_PATH.name} (Tier 2 gate: conf >= 80%, margin >= 55%, or Aggressive >= 75%)")
    print("=" * 105)

    for text, exp_intents, exp_sent, expect_valid in cases:
        enc = tok.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.ones_like(ids, dtype=np.int64)
        out = sess.run(None, {"input_ids": ids, "attention_mask": mask})
        ip = softmax(out[0][0])
        sp = softmax(out[1][0])

        top2 = np.argsort(ip)[::-1][:2]
        top1_i = id2intent[int(top2[0])]
        top2_i = id2intent[int(top2[1])]
        conf = float(ip[top2[0]])
        margin = float(ip[top2[0]] - ip[top2[1]])

        best_s_idx = int(np.argmax(sp))
        sent = id2sent[best_s_idx]
        sent_p = float(sp[best_s_idx])

        # Exact Tier 2 Sentiment-Aware check (matching NIRBrainSubsystem.cpp & demo_e2e_pipeline.py)
        sent_override = (sent == "aggressive" and sent_p >= 0.75 and (top1_i in ("other", "threat") or conf >= 0.40))
        is_drop = (not sent_override) and (conf < 0.80 or margin < 0.55)

        ok_intent = top1_i in exp_intents
        ok_sent = (exp_sent is None) or (sent == exp_sent)
        ok_drop = (not is_drop) if expect_valid else is_drop
        ok = ok_intent and ok_sent and ok_drop

        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failed += 1

        drop_str = "DROP" if is_drop else ("VALID(SentOv)" if sent_override else "VALID")
        print(
            f"[{status}] {text!r:36s} -> {top1_i:10s}({conf*100:5.1f}%) vs {top2_i:10s} "
            f"| m={margin*100:5.1f}% | {sent:10s}({sent_p*100:5.1f}%) | {drop_str}"
        )

    print("=" * 105)
    print(f"SUMMARY: {passed} PASSED, {failed} FAILED out of {len(cases)} voice cases.")
    print("=" * 105)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
