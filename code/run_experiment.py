#!/usr/bin/env python3
"""
NIR Dialogue Classification — Unified Multilingual Training Pipeline (RU + EN).

Trains and evaluates MultiHeadTextModel (Bi-LSTM + FastText) for both Russian and English
gameplay dialogue datasets within a unified pipeline.

Saves:
  - Model weights: model-versions/v{N}/nir_model_ru.pt, nir_model_en.pt
  - Metadata:      model-versions/v{N}/nir_meta_ru.pkl, nir_meta_en.pkl
  - Metrics JSON:  versions/results_v{N}.json (unified ru + en metrics)
  - Report MD:     versions/nir-classification-v{N}.md (unified ru + en report)
"""

import os
import re
import copy
import time
import json
import pickle
import sys
import urllib.request
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import compress_fasttext
from gensim.models import FastText

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_def import MultiHeadTextModel
from version_utils import (
    get_next_version,
    normalize_version,
    save_model_version,
    get_model_versions_dir,
    get_code_dir,
    normalize_lang,
)

# FastText asset URLs
FT_URLS = {
    "ru": {
        "filename": "geowac_small.bin",
        "url": "https://github.com/avidale/compress-fasttext/releases/download/gensim-4-draft/geowac_tokens_sg_300_5_2020-100K-20K-100.bin",
    },
    "en": {
        "filename": "english_ft.bin",
        "url": "https://github.com/avidale/compress-fasttext/releases/download/v0.0.4/cc.en.300.compressed.bin",
    },
}


def ensure_fasttext_model(lang: str) -> Path:
    """Ensures the compressed FastText vectors file exists for the given language."""
    norm_l = normalize_lang(lang)
    info = FT_URLS.get(norm_l)
    if not info:
        raise ValueError(f"Unsupported language '{lang}' for FastText embedding.")

    local_path = SCRIPT_DIR / info["filename"]
    if not local_path.exists():
        fallback = Path(info["filename"])
        if fallback.exists():
            return fallback

        print(f"[{lang.upper()}] Downloading FastText vectors from {info['url']} -> {local_path}...")
        urllib.request.urlretrieve(info["url"], str(local_path))
        print(f"[{lang.upper()}] Download completed successfully.")

    return local_path


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase word tokens."""
    return re.findall(r"\w+", str(text).lower())


def build_vocab(texts: List[str], min_freq: int = 2) -> Dict[str, int]:
    """Builds token vocabulary with padding (0) and unknown (1)."""
    from collections import Counter
    cnt = Counter(w for t in texts for w in tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, c in cnt.items():
        if c >= min_freq:
            vocab[w] = len(vocab)
    return vocab


def build_fasttext_matrix(vocab: Dict[str, int], keyed_vectors: Any) -> torch.Tensor:
    """Builds dense embedding matrix from KeyedVectors."""
    matrix = np.zeros((len(vocab), keyed_vectors.vector_size), dtype="float32")
    for w, idx in vocab.items():
        if idx > 1:
            matrix[idx] = keyed_vectors[w]
    return torch.tensor(matrix)


def make_data_loader(df: pd.DataFrame, text_col: str, vocab: Dict[str, int],
                     intent2id: Dict[str, int], sent2id: Dict[str, int],
                     batch_size: int, shuffle: bool) -> DataLoader:
    """Creates a DataLoader with collation and padding."""
    items = []
    for text, intent, sent in zip(df[text_col], df["intent_pred"], df["sentiment_pred"]):
        tokens = tokenize(text)
        ids = [vocab.get(w, 1) for w in tokens] or [1]
        items.append((torch.tensor(ids, dtype=torch.long), intent2id[intent], sent2id[sent]))

    def collate_fn(batch):
        seqs, y_intent, y_sent = zip(*batch)
        lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        x = pad_sequence(seqs, batch_first=True, padding_value=0)
        if x.size(1) < 4:
            x = F.pad(x, (0, 4 - x.size(1)), value=0)
        return x, lengths, torch.tensor(y_intent, dtype=torch.long), torch.tensor(y_sent, dtype=torch.long)

    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)


def evaluate_model(model: nn.Module, loader: DataLoader, device: str) -> Tuple[float, float]:
    """Computes Macro-F1 for intent and sentiment heads."""
    model.eval()
    pred_i, pred_s, true_i, true_s = [], [], [], []
    with torch.no_grad():
        for x, lengths, y_i, y_s in loader:
            intent_logits, sent_logits = model(x.to(device), lengths)
            pred_i.extend(intent_logits.argmax(dim=1).cpu().tolist())
            pred_s.extend(sent_logits.argmax(dim=1).cpu().tolist())
            true_i.extend(y_i.tolist())
            true_s.extend(y_s.tolist())

    if not true_i:
        return 0.0, 0.0

    f1_i = f1_score(true_i, pred_i, average="macro", zero_division=0)
    f1_s = f1_score(true_s, pred_s, average="macro", zero_division=0)
    return float(f1_i), float(f1_s)


def train_single_language(
    lang: str,
    df: pd.DataFrame,
    version: str,
    epochs: int = 10,
    subset: Optional[int] = None,
    skip_grid: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes training and evaluation for a single language (ru or en).
    Saves nir_model_{lang}.pt and nir_meta_{lang}.pkl to model-versions/v{version}/.
    Returns the complete metrics dictionary for this language.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    lang = normalize_lang(lang)
    text_col = "russian" if lang == "ru" else "english"
    print(f"\n{'='*70}")
    print(f"[{lang.upper()}] Starting Classification Pipeline (Version: {version}, Col: '{text_col}') on {device}")
    print(f"{'='*70}")

    # Clean missing values
    data = df.dropna(subset=[text_col, "intent_pred", "sentiment_pred"]).copy().reset_index(drop=True)
    if subset is not None and subset < len(data):
        print(f"[{lang.upper()}] Subsetting to {subset:,} rows for fast verification")
        data = data.sample(subset, random_state=42).reset_index(drop=True)

    intent2id = {name: idx for idx, name in enumerate(sorted(data["intent_pred"].unique()))}
    sent2id = {name: idx for idx, name in enumerate(sorted(data["sentiment_pred"].unique()))}
    id2intent = {idx: name for name, idx in intent2id.items()}
    id2sent = {idx: name for name, idx in sent2id.items()}

    print(f"[{lang.upper()}] Total rows: {len(data):,}")
    print(f"[{lang.upper()}] Intent classes ({len(intent2id)}): {list(intent2id.keys())}")
    print(f"[{lang.upper()}] Sentiment classes ({len(sent2id)}): {list(sent2id.keys())}")

    strat = data["intent_pred"] if data["intent_pred"].value_counts().min() >= 2 else None
    train_df, val_df = train_test_split(data, test_size=0.2, random_state=42, stratify=strat)
    print(f"[{lang.upper()}] Split sizes -> Train: {len(train_df):,} | Val: {len(val_df):,}")

    # FastText KeyedVectors
    ft_path = ensure_fasttext_model(lang)
    print(f"[{lang.upper()}] Loading FastText vectors from {ft_path}...")
    wv = compress_fasttext.models.CompressedFastTextKeyedVectors.load(str(ft_path))
    emb_dim = wv.vector_size

    # Vocab
    vocab = build_vocab(train_df[text_col].tolist(), min_freq=2)
    print(f"[{lang.upper()}] Vocab size (min_freq=2): {len(vocab):,} tokens")

    t0 = time.time()
    ready_matrix = build_fasttext_matrix(vocab, wv)
    print(f"[{lang.upper()}] Built Pretrained FastText matrix in {time.time() - t0:.2f}s")

    # Own FastText on corpus sentences
    t0 = time.time()
    sentences = [tokenize(s) for s in data[text_col]]
    own_ft = FastText(
        sentences=sentences,
        vector_size=emb_dim,
        window=5,
        min_count=1,
        min_n=3,
        max_n=6,
        epochs=10,
        workers=4,
        seed=0,
    )
    own_matrix = build_fasttext_matrix(vocab, own_ft.wv)
    print(f"[{lang.upper()}] Trained Own FastText in {time.time() - t0:.2f}s")

    pre_matrices = {
        "random": None,
        "ready_frozen": ready_matrix,
        "ready_ft": ready_matrix,
        "own_frozen": own_matrix,
        "own_ft": own_matrix,
    }

    # TF-IDF Baseline
    print(f"\n[{lang.upper()}] Running TF-IDF + Logistic Regression Baseline...")
    t0 = time.time()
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
        print(f"[{lang.upper()}] TF-IDF baseline | {col:15s} macro-F1: {f1:.4f} | accuracy: {acc*100:.2f}%")
    print(f"[{lang.upper()}] TF-IDF baseline completed in {time.time() - t0:.2f}s")

    # Training helper
    ce_intent = nn.CrossEntropyLoss()
    ce_sent = nn.CrossEntropyLoss()

    def run_training_loop(variant, encoder, seed=0, num_epochs=10, batch_size=256,
                          sub_tr=None, sub_va=None, verbose=True):
        sub_tr = train_df if sub_tr is None else sub_tr
        sub_va = val_df if sub_va is None else sub_va
        torch.manual_seed(seed)
        np.random.seed(seed)

        tr_loader = make_data_loader(sub_tr, text_col, vocab, intent2id, sent2id, batch_size, shuffle=True)
        va_loader = make_data_loader(sub_va, text_col, vocab, intent2id, sent2id, batch_size, shuffle=False)

        pre = pre_matrices[variant]
        model = MultiHeadTextModel(
            vocab_size=len(vocab),
            n_intent=len(intent2id),
            n_sent=len(sent2id),
            emb_dim=emb_dim,
            encoder=encoder,
            pretrained=pre,
        ).to(device)

        if variant.endswith("_frozen"):
            model.embedding.weight.requires_grad = False

        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        best = {"score": -1.0}

        for ep in range(num_epochs):
            t_ep = time.time()
            model.train()
            total_loss = 0.0
            for x, lengths, y_i, y_s in tr_loader:
                intent_logits, sent_logits = model(x.to(device), lengths)
                loss = ce_intent(intent_logits, y_i.to(device)) + ce_sent(sent_logits, y_s.to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            f_i, f_s = evaluate_model(model, va_loader, device)
            score = f_i + f_s
            if verbose:
                avg_loss = total_loss / max(1, len(tr_loader))
                print(f"[{lang.upper()}] Epoch {ep+1:2d}/{num_epochs:2d} loss: {avg_loss:.4f} | intent F1: {f_i:.4f} | sent F1: {f_s:.4f} | {time.time()-t_ep:.1f}s")

            if score > best["score"]:
                best = {
                    "score": score,
                    "intent_f1": f_i,
                    "sent_f1": f_s,
                    "epoch": ep + 1,
                    "state": copy.deepcopy(model.state_dict()),
                }

        model.load_state_dict(best["state"])
        best.pop("state")
        best.update(model=model, vocab=vocab)
        return best

    # Architectural Grid Search
    grid_rows = []
    if not skip_grid:
        print(f"\n[{lang.upper()}] === Running Architectural Variants Grid (50k train / 20k val, 8 epochs) ===")
        sub_train = train_df.sample(min(50_000, len(train_df)), random_state=0)
        sub_val = val_df.sample(min(20_000, len(val_df)), random_state=0)
        for variant in ["random", "ready_frozen", "ready_ft", "own_frozen", "own_ft"]:
            for encoder in ["lstm", "cnn"]:
                t_grid0 = time.time()
                r = run_training_loop(variant, encoder, seed=0, num_epochs=8, batch_size=256,
                                      sub_tr=sub_train, sub_va=sub_val, verbose=False)
                dt = time.time() - t_grid0
                grid_rows.append({
                    "variant": variant,
                    "encoder": encoder,
                    "intent_f1": round(r["intent_f1"], 4),
                    "sent_f1": round(r["sent_f1"], 4),
                    "epoch": r["epoch"],
                    "time_sec": round(dt, 1),
                })
                print(f"[{lang.upper()}] {variant:13s} {encoder:4s} | intent F1: {r['intent_f1']:.4f} | sent F1: {r['sent_f1']:.4f} | best epoch: {r['epoch']} | {dt:.1f}s")
    else:
        print(f"\n[{lang.upper()}] === Skipping Architectural Grid Search (--skip-grid) ===")

    # Full Model Training
    print(f"\n[{lang.upper()}] === Training Full Model (ready_ft + Bi-LSTM, {epochs} epochs, Full Data) ===")
    t_full0 = time.time()
    full_result = run_training_loop("ready_ft", "lstm", seed=0, num_epochs=epochs, batch_size=256, verbose=True)
    full_train_time = time.time() - t_full0
    print(f"[{lang.upper()}] Full training finished in {full_train_time:.1f}s | Best epoch: {full_result['epoch']}")

    # Detailed Evaluation
    print(f"\n[{lang.upper()}] === Evaluating Full Model on Full Validation Set ===")
    val_loader = make_data_loader(val_df, text_col, full_result["vocab"], intent2id, sent2id, batch_size=256, shuffle=False)
    m = full_result["model"]
    m.eval()
    pred_i, pred_s, true_i, true_s = [], [], [], []
    conf_i, conf_s = [], []

    with torch.no_grad():
        for x, lengths, y_i, y_s in val_loader:
            il, sl = m(x.to(device), lengths)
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

    # Threshold analysis
    ti_arr = np.array(true_i)
    pi_arr = np.array(pred_i)
    conf_i_arr = np.array(conf_i)
    thresh_rows = []
    print(f"\n[{lang.upper()}] --- INTENT ACCURACY AT CONFIDENCE THRESHOLDS ---")
    for th in (0.0, 0.5, 0.7, 0.9):
        mask = conf_i_arr >= th
        coverage = float(mask.mean() * 100)
        acc = float(np.mean(ti_arr[mask] == pi_arr[mask])) if mask.sum() > 0 else 0.0
        thresh_rows.append({"threshold": th, "coverage_pct": round(coverage, 2), "accuracy": round(acc, 4)})
        print(f"[{lang.upper()}] Confidence >= {th:.1f} | Coverage: {coverage:5.1f}% | Accuracy: {acc:.4f}")

    # OOV Analysis
    mask_unk = val_df[text_col].map(lambda t: any(w not in full_result["vocab"] for w in tokenize(t)))
    unk_pct = float(mask_unk.mean() * 100)
    unk_loader = make_data_loader(val_df[mask_unk], text_col, full_result["vocab"], intent2id, sent2id, 256, False)
    nounk_loader = make_data_loader(val_df[~mask_unk], text_col, full_result["vocab"], intent2id, sent2id, 256, False)
    f_i_unk, f_s_unk = evaluate_model(m, unk_loader, device)
    f_i_nounk, f_s_nounk = evaluate_model(m, nounk_loader, device)

    print(f"\n[{lang.upper()}] --- OOV (<unk>) Analysis ---")
    print(f"[{lang.upper()}] Val rows with <unk>: {int(mask_unk.sum())} ({unk_pct:.1f}%)")
    print(f"[{lang.upper()}] With <unk>    -> Intent F1: {f_i_unk:.4f} | Sent F1: {f_s_unk:.4f}")
    print(f"[{lang.upper()}] Without <unk> -> Intent F1: {f_i_nounk:.4f} | Sent F1: {f_s_nounk:.4f}")

    # Save model artifacts
    meta_dict = {"vocab": full_result["vocab"], "intent2id": intent2id, "sent2id": sent2id}
    saved_ver, model_save_path, meta_save_path = save_model_version(
        full_result["model"], meta_dict, version=version, lang=lang, keep_root_alias=False
    )
    print(f"[{lang.upper()}] Saved model weights to {model_save_path}")
    print(f"[{lang.upper()}] Saved metadata to {meta_save_path}")

    return {
        "text_column": text_col,
        "fasttext_file": ft_path.name,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "vocab_size": len(full_result["vocab"]),
        "tfidf": tfidf_results,
        "grid": grid_rows,
        "best_epoch": full_result["epoch"],
        "train_time_sec": round(full_train_time, 1),
        "intent_report": intent_report,
        "sent_report": sent_report,
        "thresholds": thresh_rows,
        "oov": {
            "unk_pct": round(unk_pct, 2),
            "unk_count": int(mask_unk.sum()),
            "nounk_count": int((~mask_unk).sum()),
            "unk_intent_f1": round(f_i_unk, 4),
            "unk_sent_f1": round(f_s_unk, 4),
            "nounk_intent_f1": round(f_i_nounk, 4),
            "nounk_sent_f1": round(f_s_nounk, 4),
        },
    }


def format_classification_markdown_table(report: Dict[str, Any]) -> str:
    """Formats an sklearn classification_report dict into clean GitHub Markdown table."""
    lines = [
        "| Class | Precision | Recall | F1-Score | Support |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    # Specific class rows
    special_keys = {"accuracy", "macro avg", "weighted avg"}
    class_keys = [k for k in report.keys() if k not in special_keys]
    for k in class_keys:
        v = report[k]
        lines.append(f"| `{k}` | {v['precision']:.4f} | {v['recall']:.4f} | **{v['f1-score']:.4f}** | {int(v['support']):,} |")

    # Averages
    if "macro avg" in report:
        ma = report["macro avg"]
        lines.append(f"| **Macro Average** | **{ma['precision']:.4f}** | **{ma['recall']:.4f}** | **{ma['f1-score']:.4f}** | **{int(ma['support']):,}** |")
    if "weighted avg" in report:
        wa = report["weighted avg"]
        lines.append(f"| **Weighted Average** | **{wa['precision']:.4f}** | **{wa['recall']:.4f}** | **{wa['f1-score']:.4f}** | **{int(wa['support']):,}** |")
    if "accuracy" in report:
        acc = report["accuracy"]
        lines.append(f"| **Accuracy** | — | — | **{acc*100:.2f}%** | {int(report['macro avg']['support']):,} |")

    return "\n".join(lines)


def generate_markdown_report(version: str, results: Dict[str, Any], output_path: Path):
    """Generates the unified NIR classification report markdown with clearly separated sections for RU and EN."""
    total_rows = results.get("total_rows", 0)
    ds_path = results.get("dataset_path", "")

    ru = results.get("ru", {})
    en = results.get("en", {})

    lines = [
        f"# NIR Dialogue Classification — Unified Model Report ({version})",
        "",
        "**Date:** October 2026  ",
        f"**Target Tasks:** Multi-Head Dialogue Classification: `Intent` (8 classes) & `Sentiment` (3 classes)  ",
        "**Supported Languages:** Russian (`ru`) and English (`en`)  ",
        f"**Dataset Reference:** `{ds_path}` ({total_rows:,} total rows)  ",
        "**Base Architecture:** FastText Pretrained Embeddings (`geowac_small.bin` for RU, `english_ft.bin` for EN, 300d) + Bi-LSTM Encoder (`hidden=128`, bidirectional, 256 feat dim)  ",
        "**Execution Hardware:** NVIDIA GeForce RTX 3080 via `cuda`  ",
        "",
        "---",
        "",
        "## 1. Overview & Dataset Volume",
        "",
        f"- **Total Filtered Dataset Rows:** `{total_rows:,}`",
        f"- **Russian Split:** Train `{ru.get('train_rows', 0):,}` | Val `{ru.get('val_rows', 0):,}` | Vocab `{ru.get('vocab_size', 0):,}` unique tokens",
        f"- **English Split:** Train `{en.get('train_rows', 0):,}` | Val `{en.get('val_rows', 0):,}` | Vocab `{en.get('vocab_size', 0):,}` unique tokens",
        "- **Shared Classification Heads:**",
        "  - **Intent (8 classes):** `farewell`, `gratitude`, `greeting`, `lore`, `other`, `quest`, `threat`, `trade`",
        "  - **Sentiment (3 classes):** `aggressive`, `friendly`, `neutral`",
        "",
        "---",
        "",
    ]

    # Section 2: Russian Model Performance
    if ru:
        ru_tf_i = ru.get("tfidf", {}).get("intent_pred", {})
        ru_tf_s = ru.get("tfidf", {}).get("sentiment_pred", {})
        ru_ir = ru.get("intent_report", {})
        ru_sr = ru.get("sent_report", {})
        ru_i_macro = ru_ir.get("macro avg", {}).get("f1-score", 0.0)
        ru_i_acc = ru_ir.get("accuracy", 0.0)
        ru_s_macro = ru_sr.get("macro avg", {}).get("f1-score", 0.0)
        ru_s_acc = ru_sr.get("accuracy", 0.0)

        lines.extend([
            "## 2. Russian Model Performance (`ru`)",
            "",
            f"**Model Artifacts:** `model-versions/{version}/nir_model_ru.pt` & `nir_meta_ru.pkl`  ",
            f"**Embedding Backbone:** FastText `geowac_small.bin` (300d)  ",
            f"**Best Epoch:** {ru.get('best_epoch', 'N/A')} (Training time: {ru.get('train_time_sec', 'N/A')}s)  ",
            "",
            "### 2.1 Benchmark Metrics: Baseline vs Full Deep Model",
            "",
            "| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| **TF-IDF + Logistic Regression** (char_wb 2-5) | {ru_tf_i.get('macro_f1', 0.0):.4f} | {ru_tf_i.get('accuracy', 0.0)*100:.2f}% | {ru_tf_s.get('macro_f1', 0.0):.4f} | {ru_tf_s.get('accuracy', 0.0)*100:.2f}% |",
            f"| **FastText (`ready_ft`) + Bi-LSTM** (Best Ep {ru.get('best_epoch', '')}) | **{ru_i_macro:.4f}** | **{ru_i_acc*100:.2f}%** | **{ru_s_macro:.4f}** | **{ru_s_acc*100:.2f}%** |",
            "",
        ])

        if ru.get("grid"):
            lines.extend([
                "### 2.2 Architectural Grid Search (RU)",
                "",
                "| Embedding Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Best Epoch | Train Time |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            for g in ru["grid"]:
                lines.append(f"| `{g['variant']}` | {g['encoder'].upper()} | {g['intent_f1']:.4f} | {g['sent_f1']:.4f} | {g['epoch']} | {g['time_sec']}s |")
            lines.append("")

        lines.extend([
            "### 2.3 Detailed Class-by-Class Intent Classification (RU)",
            "",
            format_classification_markdown_table(ru_ir),
            "",
            "### 2.4 Detailed Class-by-Class Sentiment Classification (RU)",
            "",
            format_classification_markdown_table(ru_sr),
            "",
            "### 2.5 Confidence Thresholding & OOV Analysis (RU)",
            "",
            "| Confidence Threshold | Coverage (%) | Intent Accuracy |",
            "| :---: | :---: | :---: |",
        ])
        for t in ru.get("thresholds", []):
            lines.append(f"| $\\ge {t['threshold']:.1f}$ | {t['coverage_pct']:.1f}% | {t['accuracy']*100:.2f}% |")

        ru_oov = ru.get("oov", {})
        lines.extend([
            "",
            f"- **Validation OOV Rate (`<unk>`):** {ru_oov.get('unk_pct', 0.0):.1f}% ({ru_oov.get('unk_count', 0):,} lines)",
            f"- **Performance with `<unk>`:** Intent Macro-F1: `{ru_oov.get('unk_intent_f1', 0.0):.4f}` | Sentiment Macro-F1: `{ru_oov.get('unk_sent_f1', 0.0):.4f}`",
            f"- **Performance without `<unk>`:** Intent Macro-F1: `{ru_oov.get('nounk_intent_f1', 0.0):.4f}` | Sentiment Macro-F1: `{ru_oov.get('nounk_sent_f1', 0.0):.4f}`",
            "",
            "---",
            "",
        ])

    # Section 3: English Model Performance
    if en:
        en_tf_i = en.get("tfidf", {}).get("intent_pred", {})
        en_tf_s = en.get("tfidf", {}).get("sentiment_pred", {})
        en_ir = en.get("intent_report", {})
        en_sr = en.get("sent_report", {})
        en_i_macro = en_ir.get("macro avg", {}).get("f1-score", 0.0)
        en_i_acc = en_ir.get("accuracy", 0.0)
        en_s_macro = en_sr.get("macro avg", {}).get("f1-score", 0.0)
        en_s_acc = en_sr.get("accuracy", 0.0)

        lines.extend([
            "## 3. English Model Performance (`en`)",
            "",
            f"**Model Artifacts:** `model-versions/{version}/nir_model_en.pt` & `nir_meta_en.pkl`  ",
            f"**Embedding Backbone:** FastText `english_ft.bin` (300d)  ",
            f"**Best Epoch:** {en.get('best_epoch', 'N/A')} (Training time: {en.get('train_time_sec', 'N/A')}s)  ",
            "",
            "### 3.1 Benchmark Metrics: Baseline vs Full Deep Model",
            "",
            "| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| **TF-IDF + Logistic Regression** (char_wb 2-5) | {en_tf_i.get('macro_f1', 0.0):.4f} | {en_tf_i.get('accuracy', 0.0)*100:.2f}% | {en_tf_s.get('macro_f1', 0.0):.4f} | {en_tf_s.get('accuracy', 0.0)*100:.2f}% |",
            f"| **FastText (`ready_ft`) + Bi-LSTM** (Best Ep {en.get('best_epoch', '')}) | **{en_i_macro:.4f}** | **{en_i_acc*100:.2f}%** | **{en_s_macro:.4f}** | **{en_s_acc*100:.2f}%** |",
            "",
        ])

        if en.get("grid"):
            lines.extend([
                "### 3.2 Architectural Grid Search (EN)",
                "",
                "| Embedding Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Best Epoch | Train Time |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            for g in en["grid"]:
                lines.append(f"| `{g['variant']}` | {g['encoder'].upper()} | {g['intent_f1']:.4f} | {g['sent_f1']:.4f} | {g['epoch']} | {g['time_sec']}s |")
            lines.append("")

        lines.extend([
            "### 3.3 Detailed Class-by-Class Intent Classification (EN)",
            "",
            format_classification_markdown_table(en_ir),
            "",
            "### 3.4 Detailed Class-by-Class Sentiment Classification (EN)",
            "",
            format_classification_markdown_table(en_sr),
            "",
            "### 3.5 Confidence Thresholding & OOV Analysis (EN)",
            "",
            "| Confidence Threshold | Coverage (%) | Intent Accuracy |",
            "| :---: | :---: | :---: |",
        ])
        for t in en.get("thresholds", []):
            lines.append(f"| $\\ge {t['threshold']:.1f}$ | {t['coverage_pct']:.1f}% | {t['accuracy']*100:.2f}% |")

        en_oov = en.get("oov", {})
        lines.extend([
            "",
            f"- **Validation OOV Rate (`<unk>`):** {en_oov.get('unk_pct', 0.0):.1f}% ({en_oov.get('unk_count', 0):,} lines)",
            f"- **Performance with `<unk>`:** Intent Macro-F1: `{en_oov.get('unk_intent_f1', 0.0):.4f}` | Sentiment Macro-F1: `{en_oov.get('unk_sent_f1', 0.0):.4f}`",
            f"- **Performance without `<unk>`:** Intent Macro-F1: `{en_oov.get('nounk_intent_f1', 0.0):.4f}` | Sentiment Macro-F1: `{en_oov.get('nounk_sent_f1', 0.0):.4f}`",
            "",
            "---",
            "",
        ])

    # Section 4: Cross-Lingual Comparison Summary
    if ru and en:
        lines.extend([
            "## 4. Cross-Lingual Comparison Summary (Russian vs English)",
            "",
            "| Metric | Russian (`ru`) | English (`en`) | Delta (EN vs RU) |",
            "| :--- | :---: | :---: | :---: |",
            f"| **Vocabulary Size** | {ru.get('vocab_size', 0):,} | {en.get('vocab_size', 0):,} | {en.get('vocab_size', 0) - ru.get('vocab_size', 0):+,} |",
            f"| **Intent Macro-F1** | {ru_i_macro:.4f} | {en_i_macro:.4f} | {en_i_macro - ru_i_macro:+.4f} |",
            f"| **Intent Accuracy** | {ru_i_acc*100:.2f}% | {en_i_acc*100:.2f}% | {(en_i_acc - ru_i_acc)*100:+.2f}% |",
            f"| **Sentiment Macro-F1** | {ru_s_macro:.4f} | {en_s_macro:.4f} | {en_s_macro - ru_s_macro:+.4f} |",
            f"| **Sentiment Accuracy** | {ru_s_acc*100:.2f}% | {en_s_acc*100:.2f}% | {(en_s_acc - ru_s_acc)*100:+.2f}% |",
            f"| **Validation OOV Rate** | {ru.get('oov', {}).get('unk_pct', 0.0):.1f}% | {en.get('oov', {}).get('unk_pct', 0.0):.1f}% | {en.get('oov', {}).get('unk_pct', 0.0) - ru.get('oov', {}).get('unk_pct', 0.0):+.1f}% |",
            "",
            "---",
            "",
        ])

    # Section 5: Maintained Artifacts
    lines.extend([
        "## 5. Maintained Artifacts",
        "",
        f"- `code/model-versions/{version}/nir_model_ru.pt`: Russian PyTorch model weights",
        f"- `code/model-versions/{version}/nir_meta_ru.pkl`: Russian vocab & label mappings",
        f"- `code/model-versions/{version}/nir_model_en.pt`: English PyTorch model weights",
        f"- `code/model-versions/{version}/nir_meta_en.pkl`: English vocab & label mappings",
        f"- `code/versions/results_{version}.json`: Unified machine-readable JSON metrics",
        f"- `code/versions/nir-classification-{version}.md`: Unified documentation report",
        "",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Generated unified report: {output_path}")


def main(
    version: str = "auto",
    csv_path: Optional[Any] = None,
    epochs: int = 10,
    subset: Optional[int] = None,
    skip_grid: bool = False,
    lang: str = "both",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unified training pipeline for RU and/or EN dialogue classification.
    """
    if version is None or str(version).strip().lower() in ("auto", "next", ""):
        version = get_next_version()
    else:
        version = normalize_version(version)

    if csv_path is None:
        csv_path = SCRIPT_DIR / "gold-ds.csv"
    else:
        csv_path = Path(csv_path)
        if not csv_path.exists() and (SCRIPT_DIR / csv_path.name).exists():
            csv_path = SCRIPT_DIR / csv_path.name

    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path, sep="|", low_memory=False)

    # Filter out drop & needs_review if raw predictions CSV
    if "needs_review" in df.columns:
        init_len = len(df)
        df = df[(df["needs_review"] == False) & (df["intent_pred"] != "drop")].copy().reset_index(drop=True)
        if len(df) != init_len:
            print(f"Filtered raw predictions: kept {len(df):,} / {init_len:,} valid rows")

    lang_choice = str(lang).strip().lower()
    if lang_choice in ("both", "all"):
        target_langs = ["ru", "en"]
    elif lang_choice in ("ru", "russian", "rus"):
        target_langs = ["ru"]
    elif lang_choice in ("en", "english", "eng"):
        target_langs = ["en"]
    else:
        raise ValueError(f"Invalid lang choice '{lang}'. Choose 'ru', 'en', or 'both'.")

    # Load existing results if present to merge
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

    results = {
        "version": version,
        "dataset_path": str(csv_path),
        "total_rows": len(df),
        "ru": existing_results.get("ru", {}),
        "en": existing_results.get("en", {}),
    }

    for l in target_langs:
        lang_res = train_single_language(
            lang=l,
            df=df,
            version=version,
            epochs=epochs,
            subset=subset,
            skip_grid=skip_grid,
            device=device,
        )
        results[l] = lang_res

    # Top-level backward compatibility aliases from default ru (or en if ru not run)
    primary_lang = "ru" if "ru" in results and results["ru"] else "en"
    if primary_lang in results and results[primary_lang]:
        for k in ["vocab_size", "train_rows", "val_rows", "tfidf", "grid",
                  "best_epoch", "train_time_sec", "intent_report", "sent_report",
                  "thresholds", "oov"]:
            if k in results[primary_lang]:
                results[k] = results[primary_lang][k]

    # Save unified JSON
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved unified results JSON to {out_json}")

    # Save unified markdown report
    out_md = versions_dir / f"nir-classification-{version}.md"
    generate_markdown_report(version, results, out_md)

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Unified Multilingual NIR Dialogue Classification Training Pipeline")
    parser.add_argument(
        "pos_version",
        nargs="?",
        default=None,
        help="Target version to save (e.g. 1, 2, v1, v2, auto). Overridden by -v/--version if provided.",
    )
    parser.add_argument(
        "pos_csv",
        nargs="?",
        default=None,
        help="Path to training dataset CSV. Overridden by --csv if provided.",
    )
    parser.add_argument(
        "-v", "--version",
        default=None,
        help="Target version to save (e.g. 'auto', 1, 2, v1, v2). Default: 'auto'.",
    )
    parser.add_argument(
        "-l", "--lang",
        default="both",
        choices=["ru", "en", "russian", "english", "rus", "eng", "both", "all"],
        help="Language model to train ('ru', 'en', or 'both'). Default: 'both'.",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to dataset CSV (e.g. code/unl_pred.csv or code/gold-ds.csv).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of epochs for full Bi-LSTM training (default: 10).",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Subsample dataset to N rows for fast verification run.",
    )
    parser.add_argument(
        "--skip-grid",
        action="store_true",
        help="Skip the architectural grid search and proceed directly to full model training.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device ('cpu', 'cuda', etc.). Defaults to cuda if available.",
    )

    args = parser.parse_args()
    ver = args.version or args.pos_version or "auto"
    dataset = args.csv or args.pos_csv

    main(
        version=ver,
        csv_path=dataset,
        epochs=args.epochs,
        subset=args.subset,
        skip_grid=args.skip_grid,
        lang=args.lang,
        device=args.device,
    )
