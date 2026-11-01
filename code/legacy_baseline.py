#!/usr/bin/env python3
"""
Legacy regression baseline for model versions v1 and v2.

The baseline JSON (code/test_data/legacy_baseline_v1_v2.json) was captured with the
ORIGINAL code (commit 55c1ebb) before any v3/v4 changes. It stores:
  - md5 of every v1/v2 artifact (.pt / .pkl),
  - full intent/sentiment probability vectors for a fixed set of phrases (CPU),
  - exact stdout of single-phrase CLI calls.

Usage:
  python code/legacy_baseline.py --capture   # only ever run on the pristine code
  python code/legacy_baseline.py --check     # verify current code reproduces it
"""

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from version_utils import get_model_versions_dir, load_model_and_meta  # noqa: E402

BASELINE_PATH = SCRIPT_DIR / "test_data" / "legacy_baseline_v1_v2.json"
LEGACY_VERSIONS = ["v1", "v2"]
LANGS = ["ru", "en"]
ARTIFACTS = ["nir_model_ru.pt", "nir_model_en.pt", "nir_meta_ru.pkl", "nir_meta_en.pkl"]

PHRASES = {
    "ru": [
        "Привет, путник! Как дела?",
        "Куда делся верховный лорд?",
        "Сколько стоит этот заколдованный меч?",
        "Отдай кошелек или я перережу тебе глотку!",
        "Спасибо за помощь в шахте, ты спас нас.",
        "Тебе нужно ограбить ювелирку в городе.",
        "тебе нужно ограбить магазин",
        "привет, скоро я тебе горло перережу, как желаешь, быстро или медленно?",
        "скажи маме своей спасибо, что такого дибила родила",
        "привет, скоро я буду тебя убивать, так что готовься",
        "ну ладно, прощай. надеюсь больше никогда тебя не увижу",
        "првет",
        "сукааааа",
        "",
        "???",
        "12345 67890",
    ],
    "en": [
        "Hello traveler! How are you doing?",
        "How much does this enchanted sword cost?",
        "Give me your purse or I'll slit your throat!",
        "Thank you for helping in the mine, you saved us.",
        "You need to rob the jewelry store in the city.",
        "hello, i'm going to kill you soon, so get ready",
        "say thanks to your mom for giving birth to such an idiot",
        "hello, soon i'll slit your throat, how do you want it, fast or slow?",
        "helo",
        "biiiitch",
        "",
        "!!! ... ???",
        "12345 67890",
    ],
}

CLI_CASES = [
    ["1", "Привет, путник!"],
    ["2", "тебе нужно ограбить магазин"],
    ["en", "1", "How much does this sword cost?"],
    ["en", "2", "hello, i'm going to kill you soon, so get ready"],
]


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def collect_md5() -> Dict[str, str]:
    vdir = get_model_versions_dir()
    return {f"{v}/{a}": md5_of(vdir / v / a) for v in LEGACY_VERSIONS for a in ARTIFACTS}


def collect_predictions() -> Dict[str, Any]:
    import torch
    nc = importlib.import_module("nir-classification")
    torch.set_num_threads(1)
    out: Dict[str, Any] = {}
    for ver in LEGACY_VERSIONS:
        for lang in LANGS:
            model, meta, _ = load_model_and_meta(ver, lang=lang, device="cpu")
            id2i = {i: n for n, i in meta["intent2id"].items()}
            id2s = {i: n for n, i in meta["sent2id"].items()}
            rows = []
            for phrase in PHRASES[lang]:
                res = nc.predict_phrase(phrase, model, meta["vocab"], id2i, id2s, "cpu",
                                        top_k=max(len(id2i), len(id2s)))
                rows.append({
                    "phrase": phrase,
                    "intent": res["intent"],
                    "sentiment": res["sentiment"],
                    "intent_probs": {n: p for n, p in res["top_intents"]},
                    "sent_probs": {n: p for n, p in res["top_sentiments"]},
                    "oov_tokens": res["oov_tokens"],
                })
            out[f"{ver}_{lang}"] = rows
    return out


def collect_cli() -> List[Dict[str, Any]]:
    rows = []
    for args in CLI_CASES:
        cmd = [sys.executable, str(SCRIPT_DIR / "nir-classification.py"), *args, "--device", "cpu"]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        rows.append({"args": args, "returncode": res.returncode, "stdout": res.stdout})
    return rows


def capture() -> None:
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {"md5": collect_md5(), "predictions": collect_predictions(), "cli": collect_cli()}
    BASELINE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Baseline written to {BASELINE_PATH}")


def check(atol: float = 1e-6) -> List[str]:
    """Returns a list of human-readable mismatches (empty list == identical)."""
    base = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    problems: List[str] = []

    for key, digest in collect_md5().items():
        if base["md5"].get(key) != digest:
            problems.append(f"md5 changed: {key}")

    current = collect_predictions()
    for key, rows in base["predictions"].items():
        for old, new in zip(rows, current[key]):
            tag = f"{key} '{old['phrase']}'"
            if old["intent"] != new["intent"] or old["sentiment"] != new["sentiment"]:
                problems.append(f"label changed: {tag}")
            if old["oov_tokens"] != new["oov_tokens"]:
                problems.append(f"oov changed: {tag}")
            for field in ("intent_probs", "sent_probs"):
                for cls, p in old[field].items():
                    if abs(new[field][cls] - p) > atol:
                        problems.append(f"{field}[{cls}] {p:.8f} -> {new[field][cls]:.8f}: {tag}")

    for old, new in zip(base["cli"], collect_cli()):
        if old["returncode"] != new["returncode"] or old["stdout"] != new["stdout"]:
            problems.append(f"CLI output changed for args {old['args']}")
    return problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture", action="store_true")
    group.add_argument("--check", action="store_true")
    cli_args = parser.parse_args()
    if cli_args.capture:
        if BASELINE_PATH.exists():
            sys.exit(f"Refusing to overwrite existing baseline {BASELINE_PATH}")
        capture()
    else:
        issues = check()
        for issue in issues:
            print("[MISMATCH]", issue)
        print("Legacy baseline OK" if not issues else f"{len(issues)} mismatches")
        sys.exit(1 if issues else 0)

