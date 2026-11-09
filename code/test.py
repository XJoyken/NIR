#!/usr/bin/env python3
"""
Test script for NIR Dialogue Classification.
Verifies dataset integrity and model loading with language and version support (--lang ru|en, --version 1, 2, latest).
"""

import sys
import re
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

from version_utils import load_model_and_meta, list_available_versions, get_latest_version, normalize_lang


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
    print(dataset.head(2)[["english", "russian", "intent_pred", "sentiment_pred"]])
    return dataset


def test_model(version: str = None, lang: str = "ru", device: str = None):
    lang = normalize_lang(lang)
    print(f"\n--- 2. Testing Model Loading (Version: {version or 'latest (default)'}, Language: {lang.upper()}) ---")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"

    model, meta, ver_name = load_model_and_meta(version, lang=lang, device=device)
    vocab = meta["vocab"]
    intent2id = meta["intent2id"]
    sent2id = meta["sent2id"]
    id2intent = {i: n for n, i in intent2id.items()}
    id2sent = {i: n for n, i in sent2id.items()}

    print(f"Successfully loaded version: {ver_name} ({lang.upper()})")
    print(f"Vocabulary size: {len(vocab):,}")
    print(f"Intent classes ({len(intent2id)}): {list(intent2id.keys())}")
    print(f"Sentiment classes ({len(sent2id)}): {list(sent2id.keys())}")

    # Sanity forward pass
    if lang == "en":
        test_phrase = "Hello, traveler! Are there any quests for me?"
    else:
        test_phrase = "Привет, путник! Есть ли для меня задания?"

    tok_type = getattr(model, "_tokenizer_type", "word")
    tok_obj = getattr(model, "_tokenizer_obj", None)
    if tok_type == "transformer" and tok_obj is not None:
        enc = tok_obj.encode(test_phrase)
        t_ids = enc.ids if enc.ids else [getattr(model, "_unk_token_id", 100)]
        a_mask = enc.attention_mask if enc.attention_mask else [1] * len(t_ids)
        x = torch.tensor([t_ids], dtype=torch.long, device=device)
        m_tensor = torch.tensor([a_mask], dtype=torch.long, device=device)
        with torch.no_grad():
            il, sl = model(x, m_tensor)
            pi = F.softmax(il, dim=-1)[0].cpu()
            ps = F.softmax(sl, dim=-1)[0].cpu()
    elif tok_type == "bpe" and tok_obj is not None:
        clean_text = " ".join(re.findall(r"\w+", test_phrase.lower()))
        enc = tok_obj.encode(clean_text) if clean_text else None
        ids = (enc.ids if enc and enc.ids else None) or [1]
        x = torch.tensor([ids], dtype=torch.long)
        lengths = torch.tensor([len(ids)], dtype=torch.long)
        if x.size(1) < 4:
            x = F.pad(x, (0, 4 - x.size(1)), value=0)
        with torch.no_grad():
            il, sl = model(x.to(device), lengths)
            pi = F.softmax(il, dim=-1)[0].cpu()
            ps = F.softmax(sl, dim=-1)[0].cpu()
    else:
        tokens = [w.lower() for w in re.findall(r"\w+", test_phrase) if w] or ["<unk>"]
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
    print(f"\n--- 3. Sanity Forward Pass ({lang.upper()}) ---")
    print(f"Phrase: '{test_phrase}'")
    print(f"Predicted Intent    : {pred_intent} ({pi.max().item()*100:.1f}%)")
    print(f"Predicted Sentiment : {pred_sent} ({ps.max().item()*100:.1f}%)")
    print("[SUCCESS] Model forward pass and decoding verified.")



def main():
    parser = argparse.ArgumentParser(description="Test NIR classification dataset and models")
    parser.add_argument(
        "pos_args",
        nargs="*",
        default=[],
        help="Optional positional language ('ru', 'en') and/or model version (1, 2, v1, v2).",
    )
    parser.add_argument(
        "-l", "--lang",
        default=None,
        choices=["ru", "en", "russian", "english", "rus", "eng"],
        help="Model language to test ('ru' or 'en'). Default: 'ru'.",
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

    lang = args.lang
    version = args.version

    if args.pos_args:
        for token in args.pos_args:
            t = token.strip().lower()
            if t in ("ru", "en", "russian", "english", "rus", "eng"):
                if args.lang is None:
                    lang = normalize_lang(t)
            elif version is None and (
                re.match(r"^(?:version\s*|v)?\d+$", t, re.IGNORECASE)
                or t in ("latest", "default")
            ):
                version = token

    if lang is None:
        lang = "ru"
    lang = normalize_lang(lang)

    dataset_path = SCRIPT_DIR / "gold-ds.csv"
    test_dataset(dataset_path)

    if not args.dataset_only:
        test_model(version, lang=lang)


if __name__ == "__main__":
    main()