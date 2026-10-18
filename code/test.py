#!/usr/bin/env python3
"""
Test script for NIR Dialogue Classification.
Verifies dataset integrity and model loading with version support (--version 1, 2, latest).
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F

# Ensure UTF-8 I/O encoding on Windows
for stream in (sys.stdin, sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from version_utils import load_model_and_meta, list_available_versions, get_latest_version


def test_dataset(dataset_path: Path):
    print(f"\n--- 1. Testing Dataset: {dataset_path} ---")
    if not dataset_path.exists():
        fallback = dataset_path.parent.parent / "fine-tuning" / "model" / "unl_pred.csv"
        if fallback.exists():
            dataset_path = fallback
        else:
            raise FileNotFoundError(f"Dataset not found at {dataset_path} or {fallback}")

    dataset = pd.read_csv(dataset_path, sep="|", low_memory=False)
    print(f"Loaded {len(dataset):,} rows from {dataset_path.name}")
    print(f"Columns: {list(dataset.columns)}")
    print(dataset.head(2)[["russian", "intent_pred", "sentiment_pred"]])
    return dataset


def test_model(version: str = None, device: str = None):
    print(f"\n--- 2. Testing Model Loading (Version: {version or 'latest (default)'}) ---")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model, meta, ver_name = load_model_and_meta(version, device=device)
    vocab = meta["vocab"]
    intent2id = meta["intent2id"]
    sent2id = meta["sent2id"]
    id2intent = {i: n for n, i in intent2id.items()}
    id2sent = {i: n for n, i in sent2id.items()}

    print(f"Successfully loaded version: {ver_name}")
    print(f"Vocabulary size: {len(vocab):,}")
    print(f"Intent classes ({len(intent2id)}): {list(intent2id.keys())}")
    print(f"Sentiment classes ({len(sent2id)}): {list(sent2id.keys())}")

    # Sanity forward pass
    test_phrase = "Привет, путник! Есть ли для меня задания?"
    tokens = [w.lower() for w in test_phrase.replace("?", " ").replace("!", " ").replace(",", " ").split() if w]
    ids = [vocab.get(w, 1) for w in tokens]
    x = torch.tensor([ids], dtype=torch.long)
    lengths = torch.tensor([len(ids)], dtype=torch.long)
    if x.size(1) < 4:
        x = F.pad(x, (0, 4 - x.size(1)), value=0)

    with torch.no_grad():
        il, sl = model(x.to(device), lengths)
        pi = F.softmax(il, dim=-1)[0].cpu()
        ps = F.softmax(sl, dim=-1)[0].cpu()

    pred_intent = id2intent[pi.argmax().item()]
    pred_sent = id2sent[ps.argmax().item()]
    print(f"\n--- 3. Sanity Forward Pass ---")
    print(f"Phrase: '{test_phrase}'")
    print(f"Predicted Intent    : {pred_intent} ({pi.max().item()*100:.1f}%)")
    print(f"Predicted Sentiment : {pred_sent} ({ps.max().item()*100:.1f}%)")
    print("[SUCCESS] Model forward pass and decoding verified.")


def main():
    parser = argparse.ArgumentParser(description="Test NIR classification dataset and models")
    parser.add_argument(
        "pos_version",
        nargs="?",
        default=None,
        help="Model version to test (positional: 1, 2, v1, v2). Overridden by -v/--version if provided.",
    )
    parser.add_argument(
        "-v", "--version",
        default=None,
        help="Model version to test (1, 2, v1, v2, latest). Defaults to latest.",
    )
    parser.add_argument(
        "--dataset-only",
        action="store_true",
        help="Only test dataset loading without loading model.",
    )
    args = parser.parse_args()

    version = args.version or args.pos_version
    dataset_path = SCRIPT_DIR / "gold-ds.csv"
    test_dataset(dataset_path)

    if not args.dataset_only:
        test_model(version)


if __name__ == "__main__":
    main()