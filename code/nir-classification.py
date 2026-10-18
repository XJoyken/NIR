#!/usr/bin/env python3
"""
NIR Dialogue Classification — Interactive and CLI Inference Tool.

Supports loading model checkpoints by version (--version 1, --version 2, etc.),
defaulting to the latest available version in code/model-versions/.

Usage:
  # Interactive mode with latest model version (default):
  python nir-classification.py

  # Interactive mode with a specific version:
  python nir-classification.py --version 1
  python nir-classification.py --version 2

  # Single phrase classification (non-interactive):
  python nir-classification.py --phrase "Куда делся лорд?"
  python nir-classification.py --phrase "Сколько стоит этот меч?" --version 1

  # List all available model versions:
  python nir-classification.py --list-versions

  # Run built-in demo phrases:
  python nir-classification.py --demo
"""

import sys
import re
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import torch
import torch.nn.functional as F

# Ensure safe UTF-8 / replacement stream handling on Windows
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
if hasattr(sys.stdin, "reconfigure"):
    try:
        sys.stdin.reconfigure(errors="replace")
    except Exception:
        pass

# Ensure current script directory is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_def import MultiHeadTextModel
from version_utils import (
    list_available_versions,
    get_latest_version,
    resolve_model_paths,
    load_model_and_meta,
)


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase word tokens."""
    return re.findall(r"\w+", str(text).lower())


def predict_phrase(
    phrase: str,
    model: MultiHeadTextModel,
    vocab: Dict[str, int],
    id2intent: Dict[int, str],
    id2sent: Dict[int, str],
    device: str,
    top_k: int = 3,
) -> Dict[str, Any]:
    """
    Predicts intent and sentiment for a single phrase.

    Returns a dictionary containing:
        phrase, tokens, oov_tokens,
        intent, intent_prob, top_intents,
        sentiment, sent_prob, top_sentiments
    """
    tokens = tokenize(phrase)
    if not tokens:
        tokens = ["<unk>"]

    oov_tokens = [w for w in tokens if w not in vocab]
    token_ids = [vocab.get(w, 1) for w in tokens]  # 1 is <unk>

    x = torch.tensor([token_ids], dtype=torch.long)
    lengths = torch.tensor([len(token_ids)], dtype=torch.long)

    # Pad to length 4 if shorter (matches training collation requirement for CNN/LSTM safety)
    if x.size(1) < 4:
        x = F.pad(x, (0, 4 - x.size(1)), value=0)

    x = x.to(device)
    model.eval()

    with torch.no_grad():
        intent_logits, sent_logits = model(x, lengths)
        intent_probs = F.softmax(intent_logits, dim=-1)[0].cpu()
        sent_probs = F.softmax(sent_logits, dim=-1)[0].cpu()

    # Top predictions
    k_intent = min(top_k, len(intent_probs))
    top_i_vals, top_i_idx = intent_probs.topk(k_intent)
    top_intents = [
        (id2intent[idx.item()], top_i_vals[i].item())
        for i, idx in enumerate(top_i_idx)
    ]

    k_sent = min(top_k, len(sent_probs))
    top_s_vals, top_s_idx = sent_probs.topk(k_sent)
    top_sentiments = [
        (id2sent[idx.item()], top_s_vals[i].item())
        for i, idx in enumerate(top_s_idx)
    ]

    return {
        "phrase": phrase,
        "tokens": tokens,
        "oov_tokens": oov_tokens,
        "intent": top_intents[0][0],
        "intent_prob": top_intents[0][1],
        "top_intents": top_intents,
        "sentiment": top_sentiments[0][0],
        "sentiment_prob": top_sentiments[0][1],
        "top_sentiments": top_sentiments,
    }


def format_prediction_result(result: Dict[str, Any]) -> str:
    """Formats prediction output into human-readable string."""
    lines = [
        f"Phrase: \"{result['phrase']}\"",
        f"  Intent    : {result['intent']:<12s} ({result['intent_prob']*100:5.1f}%)",
        f"  Sentiment : {result['sentiment']:<12s} ({result['sentiment_prob']*100:5.1f}%)",
        "  Top Intents    : " + " | ".join(f"{name} ({p*100:.1f}%)" for name, p in result["top_intents"]),
        "  Top Sentiments : " + " | ".join(f"{name} ({p*100:.1f}%)" for name, p in result["top_sentiments"]),
    ]
    if result["oov_tokens"]:
        lines.append(f"  OOV Tokens (<unk>): {result['oov_tokens']}")
    return "\n".join(lines)


def run_interactive_repl(
    model: MultiHeadTextModel,
    meta: Dict[str, Any],
    version_name: str,
    device: str,
    top_k: int = 3,
):
    """Runs interactive console loop for testing phrases with in-REPL version switching."""
    vocab = meta["vocab"]
    intent2id = meta["intent2id"]
    sent2id = meta["sent2id"]
    id2intent = {i: n for n, i in intent2id.items()}
    id2sent = {i: n for n, i in sent2id.items()}

    print("\n" + "=" * 65)
    print("NIR Dialogue Classification - Interactive Testing Console")
    print("=" * 65)
    print(f"  Active Version  : {version_name}")
    print(f"  Vocabulary Size : {len(vocab):,} tokens")
    print(f"  Intent Classes  : {len(intent2id)} ({', '.join(sorted(intent2id.keys()))})")
    print(f"  Sentiment Head  : {len(sent2id)} ({', '.join(sorted(sent2id.keys()))})")
    print(f"  Inference Device: {device}")
    print("-" * 65)
    print("Commands:")
    print("  Type any Russian dialogue phrase and press Enter to classify.")
    print("  :v <num>     - Switch model version (e.g. ':v 1', ':v 2')")
    print("  :list        - Show installed model versions")
    print("  :info        - Show active model details")
    print("  'q' or 'exit'- Exit console")
    print("=" * 65 + "\n")

    while True:
        try:
            phrase = input("Phrase > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not phrase:
            continue

        if phrase.lower() in ("q", "quit", "exit", "exit()", "stop", ":q", "выход", "конец"):
            print("Exiting.")
            break

        # In-REPL command: switch version
        if phrase.startswith(":v ") or phrase.startswith(":version "):
            target = phrase.split(maxsplit=1)[1].strip()
            try:
                new_model, new_meta, new_ver = load_model_and_meta(target, device=device)
                model, meta, version_name = new_model, new_meta, new_ver
                vocab = meta["vocab"]
                intent2id = meta["intent2id"]
                sent2id = meta["sent2id"]
                id2intent = {i: n for n, i in intent2id.items()}
                id2sent = {i: n for n, i in sent2id.items()}
                print(f"[SWITCH] Switched active model to version: {version_name} (Vocab: {len(vocab):,})\n")
            except Exception as err:
                print(f"[ERROR] Could not switch version: {err}\n")
            continue

        # In-REPL command: list versions
        if phrase.lower() in (":list", ":versions", ":ls"):
            versions = list_available_versions(only_valid=True)
            latest = get_latest_version() if versions else "none"
            print("\nAvailable model versions:")
            for v in versions:
                current = "  <-- [ACTIVE]" if f"v{v}" == version_name else ""
                marker = " (latest)" if f"v{v}" == latest else ""
                print(f"  - v{v}{marker}{current}")
            print()
            continue

        # In-REPL command: info
        if phrase.lower() in (":info", ":status"):
            print(f"\nModel Information:")
            print(f"  Version: {version_name} | Vocab: {len(vocab):,} | Device: {device}")
            print(f"  Intents: {list(intent2id.keys())}")
            print(f"  Sentiments: {list(sent2id.keys())}\n")
            continue

        if phrase.lower() in (":help", ":h", "?"):
            print("\nInteractive Commands:")
            print("  :v <num>     - Switch active model version (e.g. :v 1, :v 2)")
            print("  :list        - Show all installed model versions")
            print("  :info        - Show info about current active model")
            print("  q / exit     - Exit console\n")
            continue

        try:
            res = predict_phrase(phrase, model, vocab, id2intent, id2sent, device, top_k)
            print("-" * 50)
            print(format_prediction_result(res))
            print("-" * 50 + "\n")
        except Exception as e:
            print(f"[ERROR] Inference failed: {e}\n")


def run_demo(
    model: MultiHeadTextModel,
    meta: Dict[str, Any],
    version_name: str,
    device: str,
    top_k: int = 3,
):
    """Runs prediction on representative demo phrases."""
    vocab = meta["vocab"]
    id2intent = {i: n for n, i in meta["intent2id"].items()}
    id2sent = {i: n for n, i in meta["sent2id"].items()}

    demo_phrases = [
        "Привет, путник! Как дела?",
        "Куда делся верховный лорд?",
        "Сколько стоит этот заколдованный меч?",
        "Отдай кошелек или я перережу тебе глотку!",
        "Спасибо за помощь в шахте, ты спас нас.",
        "Мне нужно найти пропавший свиток.",
        "До встречи в трактире завтра утром.",
        "Кажется, сегодня собирается дождь.",
        "Тебе нужно ограбить ювелирку в городе.",
    ]

    print("\n" + "=" * 65)
    print(f"Running NIR Dialogue Classification Demo (Version: {version_name})")
    print("=" * 65 + "\n")

    for p in demo_phrases:
        res = predict_phrase(p, model, vocab, id2intent, id2sent, device, top_k)
        print(format_prediction_result(res))
        print("-" * 50)


def main():
    parser = argparse.ArgumentParser(
        description="NIR Dialogue Classification Testing & REPL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "pos_args",
        nargs="*",
        default=[],
        help="Optional positional version (e.g. 1, 2, v2, latest) and/or phrase to classify.",
    )
    parser.add_argument(
        "-v", "--version",
        dest="version",
        default=None,
        help="Model version to load (e.g. 1, 2, v1, v2, latest). Defaults to latest version.",
    )
    parser.add_argument(
        "-p", "--phrase", "--text",
        dest="phrase",
        default=None,
        help="Single phrase to classify (non-interactive mode).",
    )
    parser.add_argument(
        "-k", "--top",
        dest="top_k",
        type=int,
        default=3,
        help="Number of top classes to display.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run predefined test phrases.",
    )
    parser.add_argument(
        "--list-versions",
        action="store_true",
        help="List all available model versions and exit.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device ('cpu', 'cuda', etc.). Defaults to cuda if available.",
    )

    args = parser.parse_args()

    if args.list_versions:
        versions = list_available_versions(only_valid=True)
        latest = get_latest_version() if versions else "none"
        print("Available model versions:")
        if not versions:
            print("  (none found)")
        for v in versions:
            marker = " (latest)" if f"v{v}" == latest else ""
            print(f"  - v{v}{marker}")
        return

    # Handle positional arguments intelligently:
    # E.g. `nir-classification.py 1 "Привет"`, `nir-classification.py v2`, `nir-classification.py "Привет"`
    phrase = args.phrase
    version = args.version

    if args.pos_args:
        first = args.pos_args[0].strip()
        is_version_token = bool(
            re.match(r"^(?:version\s*|v)?\d+$", first, re.IGNORECASE)
            or first.lower() in ("latest", "default")
            or (first.lower().startswith("v") and re.match(r"^v\d+$", first, re.IGNORECASE))
        )
        if is_version_token:
            if version is None:
                version = first
            remaining = args.pos_args[1:]
            if remaining and phrase is None:
                phrase = " ".join(remaining)
        else:
            if phrase is None:
                phrase = " ".join(args.pos_args)

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        model, meta, ver_name = load_model_and_meta(version, device=device)
    except FileNotFoundError as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Loaded model version: {ver_name} on {device}")

    if args.demo:
        run_demo(model, meta, ver_name, device, top_k=args.top_k)
    elif phrase is not None:
        id2intent = {i: n for n, i in meta["intent2id"].items()}
        id2sent = {i: n for n, i in meta["sent2id"].items()}
        res = predict_phrase(
            phrase, model, meta["vocab"], id2intent, id2sent, device, top_k=args.top_k
        )
        print(format_prediction_result(res))
    else:
        run_interactive_repl(model, meta, ver_name, device, top_k=args.top_k)


if __name__ == "__main__":
    main()
