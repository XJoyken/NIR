#!/usr/bin/env python3
"""
NIR Dialogue Classification — Compact Transformer Training Pipeline (v5, RU + EN).

Upgrades over v4:
  - Dataset: Trained on rebalanced dataset with Hard Negative Mining (code/gold-ds-v5.csv)
  - Loss: Focal Loss with gamma=2.0 and balanced class weights
  - Backbones:
      * Russian (ru): cointegrated/rubert-tiny2 (29M params, 312d)
      * English (en): sentence-transformers/all-MiniLM-L6-v2 (22M params, 384d)

Saves:
  - Model weights: code/model-versions/v5/nir_model_ru.pt, nir_model_en.pt
  - Metadata:      code/model-versions/v5/nir_meta_ru.pkl, nir_meta_en.pkl
  - Metrics JSON:  code/versions/results_v5.json
  - Report MD:     code/versions/nir-classification-v5.md
"""

import os
import sys
import copy
import time
import json
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_def import FocalLoss
from transformer_model_def import MultiHeadTransformer, get_hf_cache_dir
from version_utils import (
    save_model_version,
    normalize_lang,
)

TRANSFORMER_BACKBONES = {
    "ru": "cointegrated/rubert-tiny2",
    "en": "sentence-transformers/all-MiniLM-L6-v2",
}


def compute_class_weights(
    labels: List[int],
    n_classes: int,
    power: float = 0.35,
    min_w: float = 0.4,
    max_w: float = 3.0,
) -> torch.Tensor:
    """Computes smoothed inverse class frequency weights."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    total = float(len(labels))
    raw_w = total / (n_classes * counts)
    smooth_w = np.power(raw_w, power)
    clipped_w = np.clip(smooth_w, min_w, max_w)
    clipped_w = clipped_w / np.mean(clipped_w)
    return torch.tensor(clipped_w, dtype=torch.float32)


def make_transformer_loader(
    texts: List[str],
    y_intents: List[int],
    y_sents: List[int],
    backend_tok: Any,
    pad_id: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Batch-encodes texts with fast Rust tokenizer and returns a DataLoader."""
    encodings = backend_tok.encode_batch([str(t) for t in texts])
    items = []
    for enc, yi, ys in zip(encodings, y_intents, y_sents):
        ids = enc.ids if enc.ids else [pad_id]
        items.append((torch.tensor(ids, dtype=torch.long), yi, ys))

    def collate_fn(batch):
        seqs, yi_b, ys_b = zip(*batch)
        x = pad_sequence(seqs, batch_first=True, padding_value=pad_id)
        attn_mask = (x != pad_id).long()
        return (
            x,
            attn_mask,
            torch.tensor(yi_b, dtype=torch.long),
            torch.tensor(ys_b, dtype=torch.long),
        )

    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)


def evaluate_transformer(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> Tuple[float, float, float]:
    """Computes Macro-F1 for intent and sentiment heads plus intent accuracy."""
    model.eval()
    pred_i, pred_s, true_i, true_s = [], [], [], []
    with torch.no_grad():
        for x, mask, y_i, y_s in loader:
            il, sl = model(x.to(device), mask.to(device))
            pred_i.extend(il.argmax(dim=1).cpu().tolist())
            pred_s.extend(sl.argmax(dim=1).cpu().tolist())
            true_i.extend(y_i.tolist())
            true_s.extend(y_s.tolist())

    if not true_i:
        return 0.0, 0.0, 0.0

    f1_i = float(f1_score(true_i, pred_i, average="macro", zero_division=0))
    f1_s = float(f1_score(true_s, pred_s, average="macro", zero_division=0))
    acc_i = float(np.mean(np.array(true_i) == np.array(pred_i)))
    return f1_i, f1_s, acc_i


def train_transformer_language(
    lang: str,
    df: pd.DataFrame,
    version: str = "v5",
    epochs: int = 6,
    batch_size: int = 128,
    max_length: int = 64,
    subset: Optional[int] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Fine-tunes compact transformer for a single language (ru or en) with Focal Loss (gamma=2.0)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"

    lang = normalize_lang(lang)
    text_col = "russian" if lang == "ru" else "english"
    model_name = TRANSFORMER_BACKBONES[lang]
    cache_dir = get_hf_cache_dir()

    print(f"\n{'='*70}")
    print(f"[{lang.upper()}] Transformer Pipeline v5 (Backbone: '{model_name}') on {device}")
    print(f"{'='*70}")

    data = df.dropna(subset=[text_col, "intent_pred", "sentiment_pred"]).copy().reset_index(drop=True)
    if subset is not None and subset < len(data):
        print(f"[{lang.upper()}] Subsetting to {subset:,} rows")
        data = data.sample(subset, random_state=42).reset_index(drop=True)

    intent2id = {name: idx for idx, name in enumerate(sorted(data["intent_pred"].unique()))}
    sent2id = {name: idx for idx, name in enumerate(sorted(data["sentiment_pred"].unique()))}
    id2intent = {idx: name for name, idx in intent2id.items()}
    id2sent = {idx: name for name, idx in sent2id.items()}

    strat = data["intent_pred"] if data["intent_pred"].value_counts().min() >= 2 else None
    train_df, val_df = train_test_split(data, test_size=0.2, random_state=42, stratify=strat)
    print(f"[{lang.upper()}] Split sizes -> Train: {len(train_df):,} | Val: {len(val_df):,}")

    # Load tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)

    backend_tok = tokenizer.backend_tokenizer
    from tokenizers import normalizers as tok_normalizers
    typo_replacements = [
        ("\u2026", "..."), ("\u2014", "-"), ("\u2013", "-"), ("\u2012", "-"),
        ("\u201c", '"'), ("\u201d", '"'), ("\u201e", '"'), ("\u2019", "'"), ("\u2018", "'"),
        ("\u00df", "ss"), ("\u1e9e", "SS"), ("\u0142", "l"), ("\u0141", "L"),
        ("\u017e", "z"), ("\u017d", "Z"), ("\u011b", "e"), ("\u011a", "E"),
        ("\u00fc", "u"), ("\u00dc", "U"), ("\u00f6", "o"), ("\u00d6", "O"),
        ("\u00e4", "a"), ("\u00c4", "A"), ("\u0151", "o"), ("\u0171", "u"),
    ]
    norm_steps = [tok_normalizers.Replace(a, b) for a, b in typo_replacements]
    if backend_tok.normalizer is not None:
        norm_steps.append(backend_tok.normalizer)
    backend_tok.normalizer = tok_normalizers.Sequence(norm_steps)
    backend_tok.no_padding()
    backend_tok.enable_truncation(max_length=max_length)
    pad_id = int(tokenizer.pad_token_id or 0)
    unk_id = int(tokenizer.unk_token_id or 100)
    vocab = tokenizer.get_vocab()

    print(f"[{lang.upper()}] Subword vocab size: {len(vocab):,} | max_length: {max_length}")

    # TF-IDF Baseline for reference
    print(f"[{lang.upper()}] Computing TF-IDF + Logistic Regression reference...")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    x_train_vec = vec.fit_transform(train_df[text_col])
    x_val_vec = vec.transform(val_df[text_col])
    tfidf_results = {}
    for col in ["intent_pred", "sentiment_pred"]:
        clf = LogisticRegression(max_iter=2000).fit(x_train_vec, train_df[col])
        preds = clf.predict(x_val_vec)
        f1 = float(f1_score(val_df[col], preds, average="macro", zero_division=0))
        acc = float((val_df[col] == preds).mean())
        tfidf_results[col] = {"macro_f1": round(f1, 4), "accuracy": round(acc, 4)}

    # Build DataLoaders
    tr_y_i = [intent2id[v] for v in train_df["intent_pred"]]
    tr_y_s = [sent2id[v] for v in train_df["sentiment_pred"]]
    va_y_i = [intent2id[v] for v in val_df["intent_pred"]]
    va_y_s = [sent2id[v] for v in val_df["sentiment_pred"]]

    t_tok0 = time.time()
    tr_loader = make_transformer_loader(
        train_df[text_col].tolist(), tr_y_i, tr_y_s, backend_tok, pad_id, batch_size, shuffle=True
    )
    va_loader = make_transformer_loader(
        val_df[text_col].tolist(), va_y_i, va_y_s, backend_tok, pad_id, batch_size * 2, shuffle=False
    )
    print(f"[{lang.upper()}] Tokenized splits in {time.time() - t_tok0:.2f}s")

    # Smoothed class weights + Focal Loss (gamma=2.0)
    w_intent = compute_class_weights(tr_y_i, len(intent2id), power=0.30, min_w=0.4, max_w=2.5).to(device)
    w_sent = compute_class_weights(tr_y_s, len(sent2id), power=0.30, min_w=0.5, max_w=2.0).to(device)

    criterion_intent = FocalLoss(weight=w_intent, gamma=2.0)
    criterion_sent = FocalLoss(weight=w_sent, gamma=2.0)

    torch.manual_seed(42)
    np.random.seed(42)

    pooling = "mean" if "MiniLM" in model_name else "cls"
    dropout = 0.2
    model = MultiHeadTransformer(
        model_name=model_name,
        n_intent=len(intent2id),
        n_sent=len(sent2id),
        dropout=dropout,
        pooling=pooling,
        from_pretrained=True,
        cache_dir=cache_dir,
    ).to(device)

    encoder_params = list(model.encoder.parameters())
    head_params = list(model.intent_head.parameters()) + list(model.sent_head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": 5e-5, "weight_decay": 0.01},
            {"params": head_params, "lr": 5e-4, "weight_decay": 0.01},
        ]
    )

    total_steps = max(1, len(tr_loader) * epochs)
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = (device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = {"score": -1.0}
    grid_rows = []
    t_train0 = time.time()

    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        total_loss = 0.0
        for x, mask, y_i, y_s in tr_loader:
            x = x.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y_i = y_i.to(device, non_blocking=True)
            y_s = y_s.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                il, sl = model(x, mask)
                loss = criterion_intent(il, y_i) + 1.0 * criterion_sent(sl, y_s)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        f_i, f_s, acc_i = evaluate_transformer(model, va_loader, device)
        score = f_i + acc_i + 0.5 * f_s
        dt_ep = time.time() - t_ep
        avg_loss = total_loss / max(1, len(tr_loader))
        print(
            f"[{lang.upper()}] Epoch {ep+1:2d}/{epochs:2d} | loss: {avg_loss:.4f} | "
            f"intent F1: {f_i:.4f} | sent F1: {f_s:.4f} | intent Acc: {acc_i*100:.2f}% | {dt_ep:.1f}s"
        )
        grid_rows.append({
            "variant": f"{model_name.split('/')[-1]}_ep{ep+1}",
            "encoder": f"transformer_{pooling}",
            "intent_f1": round(f_i, 4),
            "sent_f1": round(f_s, 4),
            "intent_acc": round(acc_i, 4),
            "epoch": ep + 1,
            "time_sec": round(dt_ep, 1),
        })

        if score > best["score"]:
            best = {
                "score": score,
                "intent_f1": f_i,
                "sent_f1": f_s,
                "intent_acc": acc_i,
                "epoch": ep + 1,
                "state": copy.deepcopy(model.state_dict()),
            }

    full_train_time = time.time() - t_train0
    model.load_state_dict(best["state"])
    model.eval()
    print(f"[{lang.upper()}] Fine-tuning finished in {full_train_time:.1f}s | Best epoch: {best['epoch']}")

    # Detailed evaluation
    pred_i, pred_s, true_i, true_s = [], [], [], []
    conf_i, conf_s = [], []
    with torch.no_grad():
        for x, mask, y_i, y_s in va_loader:
            il, sl = model(x.to(device), mask.to(device))
            prob_i = il.softmax(dim=1)
            prob_s = sl.softmax(dim=1)
            pred_i.extend(prob_i.argmax(dim=1).cpu().tolist())
            pred_s.extend(prob_s.argmax(dim=1).cpu().tolist())
            conf_i.extend(prob_i.max(dim=1).values.cpu().tolist())
            conf_s.extend(prob_s.max(dim=1).values.cpu().tolist())
            true_i.extend(y_i.tolist())
            true_s.extend(y_s.tolist())

    intent_report = classification_report(
        true_i, pred_i,
        labels=list(range(len(id2intent))),
        target_names=[id2intent[i] for i in range(len(id2intent))],
        digits=4, output_dict=True, zero_division=0,
    )
    sent_report = classification_report(
        true_s, pred_s,
        labels=list(range(len(id2sent))),
        target_names=[id2sent[i] for i in range(len(id2sent))],
        digits=4, output_dict=True, zero_division=0,
    )

    print(f"\n[{lang.upper()}] --- INTENT CLASSIFICATION REPORT ---")
    print(classification_report(
        true_i, pred_i,
        labels=list(range(len(id2intent))),
        target_names=[id2intent[i] for i in range(len(id2intent))],
        digits=4, zero_division=0,
    ))

    print(f"\n[{lang.upper()}] --- SENTIMENT CLASSIFICATION REPORT ---")
    print(classification_report(
        true_s, pred_s,
        labels=list(range(len(id2sent))),
        target_names=[id2sent[i] for i in range(len(id2sent))],
        digits=4, zero_division=0,
    ))

    # OOV / UNK analysis
    val_texts = val_df[text_col].tolist()
    val_encs = backend_tok.encode_batch([str(t) for t in val_texts])
    has_unk = [unk_id in enc.ids for enc in val_encs]
    mask_unk = np.array(has_unk)
    unk_pct = float(mask_unk.mean() * 100)
    print(f"[{lang.upper()}] Validation lines containing [UNK]: {unk_pct:.2f}% ({mask_unk.sum():,} / {len(val_texts):,})")

    # Latency benchmarking on CPU
    model_cpu = copy.deepcopy(model).cpu().eval()
    sample_phrases = val_texts[:100]
    for sp in sample_phrases[:5]:
        enc = backend_tok.encode(sp)
        with torch.no_grad():
            model_cpu(torch.tensor([enc.ids], dtype=torch.long), torch.tensor([enc.attention_mask], dtype=torch.long))
    t_lat0 = time.perf_counter()
    for sp in sample_phrases:
        enc = backend_tok.encode(sp)
        with torch.no_grad():
            model_cpu(torch.tensor([enc.ids], dtype=torch.long), torch.tensor([enc.attention_mask], dtype=torch.long))
    cpu_latency_ms = ((time.perf_counter() - t_lat0) / max(1, len(sample_phrases))) * 1000.0
    print(f"[{lang.upper()}] Average single-phrase CPU inference latency: {cpu_latency_ms:.2f} ms")

    # Save v5 artifacts
    meta_dict = {
        "vocab": vocab,
        "intent2id": intent2id,
        "sent2id": sent2id,
        "id2intent": id2intent,
        "id2sent": id2sent,
        "arch": "transformer",
        "tokenizer_type": "transformer",
        "hf_model_name": model_name,
        "hf_config": model.encoder.config.to_dict(),
        "tokenizer_json": backend_tok.to_str(),
        "unk_token_id": unk_id,
        "max_length": max_length,
        "pooling": pooling,
        "dropout": dropout,
    }
    saved_ver, model_save_path, meta_save_path = save_model_version(
        model, meta_dict, version=version, lang=lang, keep_root_alias=False
    )
    print(f"[{lang.upper()}] Saved transformer weights to {model_save_path}")
    print(f"[{lang.upper()}] Saved transformer metadata to {meta_save_path}")

    return {
        "text_column": text_col,
        "backbone": model_name,
        "arch": "transformer",
        "pooling": pooling,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "vocab_size": len(vocab),
        "tfidf": tfidf_results,
        "grid": grid_rows,
        "best_epoch": best["epoch"],
        "train_time_sec": round(full_train_time, 1),
        "cpu_latency_ms": round(cpu_latency_ms, 2),
        "intent_report": intent_report,
        "sent_report": sent_report,
        "oov": {"unk_pct": round(unk_pct, 2)},
    }


def main(
    version: str = "v5",
    csv_path: Optional[Any] = None,
    epochs: int = 5,
    batch_size: int = 128,
    max_length: int = 64,
    subset: Optional[int] = None,
    lang: str = "both",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    from run_experiment import generate_markdown_report

    if csv_path is None:
        csv_path = SCRIPT_DIR / "gold-ds-v5.csv"
        if not csv_path.exists():
            csv_path = SCRIPT_DIR / "gold-ds.csv"
    else:
        csv_path = Path(csv_path)

    print(f"Loading dataset for training v5 from: {csv_path}")
    df = pd.read_csv(csv_path, sep="|", low_memory=False)

    lang_choice = str(lang).strip().lower()
    if lang_choice in ("both", "all"):
        target_langs = ["ru", "en"]
    elif lang_choice in ("ru", "russian", "rus"):
        target_langs = ["ru"]
    elif lang_choice in ("en", "english", "eng"):
        target_langs = ["en"]
    else:
        raise ValueError(f"Invalid lang choice '{lang}'")

    versions_dir = SCRIPT_DIR / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    out_json = versions_dir / f"results_{version}.json"

    existing_results: Dict[str, Any] = {}
    if out_json.exists():
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                existing_results = json.load(f)
        except Exception:
            existing_results = {}

    results: Dict[str, Any] = {
        "version": version,
        "arch": "transformer_focal_v5",
        "dataset_path": csv_path.name,
        "total_rows": len(df),
        "ru": existing_results.get("ru", {}),
        "en": existing_results.get("en", {}),
    }

    for l in target_langs:
        lang_res = train_transformer_language(
            lang=l,
            df=df,
            version=version,
            epochs=epochs,
            batch_size=batch_size,
            max_length=max_length,
            subset=subset,
            device=device,
        )
        results[l] = lang_res

    primary_lang = "ru" if "ru" in results and results["ru"] else "en"
    if primary_lang in results and results[primary_lang]:
        for k in ["vocab_size", "train_rows", "val_rows", "tfidf", "grid", "best_epoch", "train_time_sec", "intent_report", "sent_report", "oov"]:
            if k in results[primary_lang]:
                results[k] = results[primary_lang][k]

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved v5 results JSON to {out_json}")

    out_md = versions_dir / f"nir-classification-{version}.md"
    try:
        generate_markdown_report(version, results, out_md)
    except Exception as e:
        print(f"Note: generate_markdown_report finished with: {e}")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune NLU v5 with Focal Loss (RuBERT-tiny2 / MiniLM)")
    parser.add_argument("-v", "--version", default="v5", help="Target model version (default: v5).")
    parser.add_argument("-l", "--lang", default="both", choices=["ru", "en", "both", "all"], help="Language(s) to train.")
    parser.add_argument("--csv", default=None, help="Dataset CSV path (default: gold-ds-v5.csv).")
    parser.add_argument("--epochs", type=int, default=5, help="Number of fine-tuning epochs (default: 5).")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128).")
    parser.add_argument("--max-length", type=int, default=64, help="Max token sequence length (default: 64).")
    parser.add_argument("--subset", type=int, default=None, help="Optional subset size for testing.")
    parser.add_argument("--device", default=None, help="Torch device ('cuda', 'mps' or 'cpu').")
    args = parser.parse_args()

    main(
        version=args.version,
        csv_path=args.csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        subset=args.subset,
        lang=args.lang,
        device=args.device,
    )

