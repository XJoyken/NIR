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

from model_def import MultiHeadTextModel, FocalLoss
from version_utils import (
    get_next_version,
    normalize_version,
    save_model_version,
    get_model_versions_dir,
    get_code_dir,
    normalize_lang,
)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass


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
            clean_w = w.replace("</w>", "").replace("##", "").strip() or w
            matrix[idx] = keyed_vectors[clean_w]
    return torch.tensor(matrix)


def build_bpe_tokenizer_and_matrix(
    train_texts: List[str],
    keyed_vectors: Any,
    vocab_size: int = 16000,
) -> Tuple[Any, Dict[str, int], torch.Tensor]:
    """
    Trains a BPE subword tokenizer (vocab_size=16,000) on corpus texts
    and initializes subword embeddings using FastText character n-grams.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    bpe_tok = Tokenizer(models.BPE(unk_token="<unk>"))
    bpe_tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        show_progress=False,
    )
    clean_corpus = [" ".join(tokenize(t)) for t in train_texts]
    bpe_tok.train_from_iterator(clean_corpus, trainer=trainer)
    bpe_vocab = bpe_tok.get_vocab()
    bpe_matrix = build_fasttext_matrix(bpe_vocab, keyed_vectors)
    return bpe_tok, bpe_vocab, bpe_matrix


def compute_class_weights(
    labels: List[int],
    n_classes: int,
    power: float = 1.0,
    max_ratio: Optional[float] = None,
) -> torch.Tensor:
    """
    Computes inverse class frequency weights:
        w_c = (N_total / (K * N_c)) ** power
    When power=1.0, returns exact w_c = N_total / (K * N_c).
    """
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    total = float(len(labels))
    w = total / (n_classes * counts)
    if power != 1.0:
        w = np.power(w, power)
    if max_ratio is not None:
        min_w = np.min(w)
        w = np.minimum(w, min_w * max_ratio)
    return torch.tensor(w, dtype=torch.float32)


def make_data_loader(df: pd.DataFrame, text_col: str, vocab: Dict[str, int],
                     intent2id: Dict[str, int], sent2id: Dict[str, int],
                     batch_size: int, shuffle: bool,
                     bpe_tok: Optional[Any] = None) -> DataLoader:
    """Creates a DataLoader with collation and padding (supports word or BPE tokenization)."""
    items = []
    if bpe_tok is not None:
        clean_texts = [" ".join(tokenize(t)) for t in df[text_col]]
        encodings = bpe_tok.encode_batch(clean_texts)
        for enc, intent, sent in zip(encodings, df["intent_pred"], df["sentiment_pred"]):
            ids = enc.ids if enc.ids else [1]
            items.append((torch.tensor(ids, dtype=torch.long), intent2id[intent], sent2id[sent]))
    else:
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
    For v3+, enables AdditiveAttention over Bi-LSTM, evaluates class-balanced losses
    and BPE-16k vs Word-vocab ablation, and saves nir_model_{lang}.pt and nir_meta_{lang}.pkl.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"

    lang = normalize_lang(lang)
    text_col = "russian" if lang == "ru" else "english"
    use_attention = version.lower() not in ("v1", "v2")
    arch_name = "bilstm_attn" if use_attention else "bilstm"

    print(f"\n{'='*70}")
    print(f"[{lang.upper()}] Starting Classification Pipeline (Version: {version}, Arch: {arch_name}, Col: '{text_col}') on {device}")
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

    # Compute class weights from training split
    tr_intent_labels = [intent2id[v] for v in train_df["intent_pred"]]
    tr_sent_labels = [sent2id[v] for v in train_df["sentiment_pred"]]

    raw_w_intent = compute_class_weights(tr_intent_labels, len(intent2id), power=1.0).to(device)
    raw_w_sent = compute_class_weights(tr_sent_labels, len(sent2id), power=1.0).to(device)
    smooth_w_intent = compute_class_weights(tr_intent_labels, len(intent2id), power=0.22, max_ratio=3.5).to(device)
    smooth_w_sent = compute_class_weights(tr_sent_labels, len(sent2id), power=0.22, max_ratio=2.5).to(device)

    print(f"[{lang.upper()}] Raw Intent Class Weights w_c = N/(K*N_c): " +
          ", ".join(f"{id2intent[i]}={raw_w_intent[i].item():.2f}" for i in range(len(id2intent))))
    print(f"[{lang.upper()}] Smoothed Intent Class Weights (power=0.22): " +
          ", ".join(f"{id2intent[i]}={smooth_w_intent[i].item():.2f}" for i in range(len(id2intent))))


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

    # Own FastText on corpus sentences (only needed if running grid search or small subset)
    own_matrix = None
    if not skip_grid:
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

    def run_training_loop(
        variant: str,
        encoder: str,
        seed: int = 0,
        num_epochs: int = 10,
        batch_size: int = 256,
        sub_tr: Optional[pd.DataFrame] = None,
        sub_va: Optional[pd.DataFrame] = None,
        verbose: bool = True,
        loss_mode: str = "unweighted",
        use_attn: bool = False,
        custom_vocab: Optional[Dict[str, int]] = None,
        custom_pre: Optional[torch.Tensor] = None,
        bpe_tok: Optional[Any] = None,
        sent_loss_weight: float = 1.2,
    ) -> Dict[str, Any]:
        sub_tr = train_df if sub_tr is None else sub_tr
        sub_va = val_df if sub_va is None else sub_va
        active_vocab = vocab if custom_vocab is None else custom_vocab
        torch.manual_seed(seed)
        np.random.seed(seed)

        tr_loader = make_data_loader(sub_tr, text_col, active_vocab, intent2id, sent2id, batch_size, shuffle=True, bpe_tok=bpe_tok)
        va_loader = make_data_loader(sub_va, text_col, active_vocab, intent2id, sent2id, batch_size, shuffle=False, bpe_tok=bpe_tok)

        pre = custom_pre if custom_pre is not None else pre_matrices.get(variant)
        model = MultiHeadTextModel(
            vocab_size=len(active_vocab),
            n_intent=len(intent2id),
            n_sent=len(sent2id),
            emb_dim=emb_dim,
            encoder=encoder,
            pretrained=pre,
            use_attention=use_attn,
        ).to(device)

        if variant.endswith("_frozen"):
            model.embedding.weight.requires_grad = False

        if loss_mode == "raw_weighted_ce":
            crit_i = nn.CrossEntropyLoss(weight=raw_w_intent)
            crit_s = nn.CrossEntropyLoss(weight=raw_w_sent)
        elif loss_mode == "smooth_weighted_ce":
            crit_i = nn.CrossEntropyLoss(weight=smooth_w_intent)
            crit_s = nn.CrossEntropyLoss(weight=smooth_w_sent)
        elif loss_mode == "focal_balanced":
            crit_i = FocalLoss(weight=smooth_w_intent, gamma=1.5)
            crit_s = FocalLoss(weight=smooth_w_sent, gamma=1.5)
        else:
            crit_i = nn.CrossEntropyLoss()
            crit_s = nn.CrossEntropyLoss()

        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        best = {"score": -1.0}

        for ep in range(num_epochs):
            t_ep = time.time()
            model.train()
            total_loss = 0.0
            for x, lengths, y_i, y_s in tr_loader:
                intent_logits, sent_logits = model(x.to(device), lengths)
                s_mult = sent_loss_weight if loss_mode != "unweighted" else 1.0
                loss = crit_i(intent_logits, y_i.to(device)) + s_mult * crit_s(sent_logits, y_s.to(device))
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
        best.update(
            model=model,
            vocab=active_vocab,
            bpe_tok=bpe_tok,
            tokenizer_type="bpe" if bpe_tok is not None else "word",
            loss_mode=loss_mode,
        )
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
                                      sub_tr=sub_train, sub_va=sub_val, verbose=False, use_attn=use_attention)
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

    ablation_rows = []
    if use_attention and subset is None:
        print(f"\n[{lang.upper()}] === Running v3 Ablations: Loss Balancing & BPE-16k vs Word Tokenization ===")
        candidates = []

        ablation_epochs = min(5, epochs)
        # 1. Word + FastText + Bi-LSTM + Attention + Raw Inverse Class Weights w_c = N/(K*N_c)
        print(f"\n[{lang.upper()}] --- Ablation 1 ({ablation_epochs} ep): Word + FastText + Bi-LSTM + Attention + Raw Class Weights ---")
        t_c0 = time.time()
        c_raw = run_training_loop(
            "ready_ft", "lstm", seed=0, num_epochs=ablation_epochs, batch_size=256,
            verbose=True, loss_mode="raw_weighted_ce", use_attn=True,
        )
        dt_c0 = time.time() - t_c0
        ablation_rows.append({
            "name": "Word + FastText + Bi-LSTM + Attn (Raw Class Weights w_c=N/KN_c)",
            "tokenizer": "word",
            "loss": "raw_weighted_ce",
            "intent_f1": round(c_raw["intent_f1"], 4),
            "sent_f1": round(c_raw["sent_f1"], 4),
            "combined_f1": round(c_raw["score"], 4),
            "best_epoch": c_raw["epoch"],
            "time_sec": round(dt_c0, 1),
        })
        candidates.append(("word_raw_weighted_ce", c_raw, dt_c0))

        # 2. Word + FastText + Bi-LSTM + Attention + Balanced Focal Loss (gamma=1.5)
        print(f"\n[{lang.upper()}] --- Ablation 2 ({ablation_epochs} ep): Word + FastText + Bi-LSTM + Attention + Balanced Focal Loss ---")
        t_c2 = time.time()
        c_focal = run_training_loop(
            "ready_ft", "lstm", seed=0, num_epochs=ablation_epochs, batch_size=256,
            verbose=True, loss_mode="focal_balanced", use_attn=True,
        )
        dt_c2 = time.time() - t_c2
        ablation_rows.append({
            "name": "Word + FastText + Bi-LSTM + Attn (Focal Loss gamma=1.5)",
            "tokenizer": "word",
            "loss": "focal_balanced",
            "intent_f1": round(c_focal["intent_f1"], 4),
            "sent_f1": round(c_focal["sent_f1"], 4),
            "combined_f1": round(c_focal["score"], 4),
            "best_epoch": c_focal["epoch"],
            "time_sec": round(dt_c2, 1),
        })
        candidates.append(("word_focal_balanced", c_focal, dt_c2))

        # 3. BPE-16k + FastText + Bi-LSTM + Attention + Smoothed Class Weights (Step A1 Ablation)
        print(f"\n[{lang.upper()}] --- Ablation 3 (Step A1, {ablation_epochs} ep): BPE-16k + FastText + Bi-LSTM + Attention ---")
        t_bpe0 = time.time()
        bpe_tok, bpe_vocab, bpe_matrix = build_bpe_tokenizer_and_matrix(
            train_df[text_col].tolist(), wv, vocab_size=16000
        )
        c_bpe = run_training_loop(
            "ready_ft", "lstm", seed=0, num_epochs=ablation_epochs, batch_size=256,
            verbose=True, loss_mode="smooth_weighted_ce", use_attn=True,
            custom_vocab=bpe_vocab, custom_pre=bpe_matrix, bpe_tok=bpe_tok,
        )
        dt_bpe = time.time() - t_bpe0
        ablation_rows.append({
            "name": "BPE-16k + FastText + Bi-LSTM + Attn (Smoothed Class Weights)",
            "tokenizer": "bpe_16k",
            "loss": "smooth_weighted_ce",
            "intent_f1": round(c_bpe["intent_f1"], 4),
            "sent_f1": round(c_bpe["sent_f1"], 4),
            "combined_f1": round(c_bpe["score"], 4),
            "best_epoch": c_bpe["epoch"],
            "time_sec": round(dt_bpe, 1),
        })

        # 4. Full 10-epoch training: Word + FastText + Bi-LSTM + Attention + Smoothed Class Weights (power=0.45)
        print(f"\n[{lang.upper()}] --- Full Model ({epochs} ep): Word + FastText + Bi-LSTM + Attention + Smoothed Class Weights ---")
        t_c1 = time.time()
        c_smooth = run_training_loop(
            "ready_ft", "lstm", seed=0, num_epochs=epochs, batch_size=256,
            verbose=True, loss_mode="smooth_weighted_ce", use_attn=True,
        )
        dt_c1 = time.time() - t_c1
        ablation_rows.append({
            "name": "Word + FastText + Bi-LSTM + Attn (Smoothed Class Weights)",
            "tokenizer": "word",
            "loss": "smooth_weighted_ce",
            "intent_f1": round(c_smooth["intent_f1"], 4),
            "sent_f1": round(c_smooth["sent_f1"], 4),
            "combined_f1": round(c_smooth["score"], 4),
            "best_epoch": c_smooth["epoch"],
            "time_sec": round(dt_c1, 1),
        })
        candidates.append(("word_smooth_weighted_ce", c_smooth, dt_c1))


        # Select best word candidate vs BPE candidate per requirement:
        # "keep BPE only if metrics are not worse than word-vocab + FastText; otherwise keep words."
        best_word_name, best_word_res, best_word_time = max(candidates, key=lambda item: item[1]["score"])
        if c_bpe["score"] >= best_word_res["score"]:
            print(f"\n[{lang.upper()}] [ABLATION DECISION] BPE-16k score ({c_bpe['score']:.4f}) >= Word ({best_word_res['score']:.4f}). Keeping BPE-16k!")
            full_result = c_bpe
            full_train_time = dt_bpe
        else:
            print(
                f"\n[{lang.upper()}] [ABLATION DECISION] Word-vocab + FastText ({best_word_name}: {best_word_res['score']:.4f}, "
                f"Intent F1={best_word_res['intent_f1']:.4f}, Sent F1={best_word_res['sent_f1']:.4f}) "
                f"outperformed BPE-16k ({c_bpe['score']:.4f}, Intent F1={c_bpe['intent_f1']:.4f}, Sent F1={c_bpe['sent_f1']:.4f}). "
                f"Keeping Word-vocab + FastText ({best_word_name})!"
            )
            full_result = best_word_res
            full_train_time = best_word_time

        if not grid_rows:
            for row in ablation_rows:
                grid_rows.append({
                    "variant": f"{row['tokenizer']}_{row['loss']}",
                    "encoder": "lstm_attn",
                    "intent_f1": row["intent_f1"],
                    "sent_f1": row["sent_f1"],
                    "epoch": row["best_epoch"],
                    "time_sec": row["time_sec"],
                })
    else:
        loss_mode_default = "smooth_weighted_ce" if use_attention else "unweighted"
        print(f"\n[{lang.upper()}] === Training Full Model (ready_ft + {arch_name}, loss={loss_mode_default}, {epochs} epochs) ===")
        t_full0 = time.time()
        full_result = run_training_loop(
            "ready_ft", "lstm", seed=0, num_epochs=epochs, batch_size=256,
            verbose=True, loss_mode=loss_mode_default, use_attn=use_attention,
        )
        full_train_time = time.time() - t_full0
        print(f"[{lang.upper()}] Full training finished in {full_train_time:.1f}s | Best epoch: {full_result['epoch']}")

    # Detailed Evaluation
    print(f"\n[{lang.upper()}] === Evaluating Full Model on Full Validation Set ===")
    active_bpe = full_result.get("bpe_tok", None)
    val_loader = make_data_loader(
        val_df, text_col, full_result["vocab"], intent2id, sent2id,
        batch_size=256, shuffle=False, bpe_tok=active_bpe,
    )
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
    if active_bpe is not None:
        val_encs = active_bpe.encode_batch([" ".join(tokenize(t)) for t in val_df[text_col]])
        mask_unk = pd.Series([1 in enc.ids for enc in val_encs], index=val_df.index)
    else:
        mask_unk = val_df[text_col].map(lambda t: any(w not in full_result["vocab"] for w in tokenize(t)))
    unk_pct = float(mask_unk.mean() * 100)
    unk_loader = make_data_loader(val_df[mask_unk], text_col, full_result["vocab"], intent2id, sent2id, 256, False, bpe_tok=active_bpe)
    nounk_loader = make_data_loader(val_df[~mask_unk], text_col, full_result["vocab"], intent2id, sent2id, 256, False, bpe_tok=active_bpe)
    f_i_unk, f_s_unk = evaluate_model(m, unk_loader, device)
    f_i_nounk, f_s_nounk = evaluate_model(m, nounk_loader, device)

    print(f"\n[{lang.upper()}] --- OOV (<unk>) Analysis ---")
    print(f"[{lang.upper()}] Val rows with <unk>: {int(mask_unk.sum())} ({unk_pct:.1f}%)")
    print(f"[{lang.upper()}] With <unk>    -> Intent F1: {f_i_unk:.4f} | Sent F1: {f_s_unk:.4f}")
    print(f"[{lang.upper()}] Without <unk> -> Intent F1: {f_i_nounk:.4f} | Sent F1: {f_s_nounk:.4f}")

    # Measure single-phrase CPU inference latency
    m_cpu = copy.deepcopy(m).to("cpu").eval()
    sample_phrases = val_df[text_col].head(50).astype(str).tolist()

    def _encode_single(sp: str) -> List[int]:
        if active_bpe is not None:
            clean_txt = " ".join(tokenize(sp))
            if not clean_txt:
                return [1]
            enc = active_bpe.encode(clean_txt)
            return enc.ids if enc.ids else [1]
        toks = tokenize(sp) or ["<unk>"]
        return [full_result["vocab"].get(w, 1) for w in toks]

    for sp in sample_phrases[:5]:
        ids = _encode_single(sp)
        x_s = torch.tensor([ids], dtype=torch.long)
        l_s = torch.tensor([len(ids)], dtype=torch.long)
        if x_s.size(1) < 4:
            x_s = F.pad(x_s, (0, 4 - x_s.size(1)), value=0)
        with torch.no_grad():
            m_cpu(x_s, l_s)
    t_lat0 = time.perf_counter()
    for sp in sample_phrases:
        ids = _encode_single(sp)
        x_s = torch.tensor([ids], dtype=torch.long)
        l_s = torch.tensor([len(ids)], dtype=torch.long)
        if x_s.size(1) < 4:
            x_s = F.pad(x_s, (0, 4 - x_s.size(1)), value=0)
        with torch.no_grad():
            m_cpu(x_s, l_s)
    cpu_latency_ms = ((time.perf_counter() - t_lat0) / max(1, len(sample_phrases))) * 1000.0
    print(f"[{lang.upper()}] Average single-phrase CPU inference latency: {cpu_latency_ms:.2f} ms")

    # Save model artifacts
    meta_dict: Dict[str, Any] = {
        "vocab": full_result["vocab"],
        "intent2id": intent2id,
        "sent2id": sent2id,
    }
    if use_attention:
        meta_dict["arch"] = "bilstm_attn"
        meta_dict["use_attention"] = True
        meta_dict["attn_dim"] = 64
        meta_dict["tokenizer_type"] = full_result.get("tokenizer_type", "word")
        meta_dict["loss_mode"] = full_result.get("loss_mode", "smooth_weighted_ce")
        if active_bpe is not None:
            meta_dict["tokenizer_json"] = active_bpe.to_str()

    saved_ver, model_save_path, meta_save_path = save_model_version(
        full_result["model"], meta_dict, version=version, lang=lang, keep_root_alias=False
    )
    print(f"[{lang.upper()}] Saved model weights to {model_save_path}")
    print(f"[{lang.upper()}] Saved metadata to {meta_save_path}")

    return {
        "text_column": text_col,
        "fasttext_file": ft_path.name,
        "arch": arch_name,
        "use_attention": use_attention,
        "tokenizer_type": full_result.get("tokenizer_type", "word"),
        "loss_mode": full_result.get("loss_mode", "unweighted"),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "vocab_size": len(full_result["vocab"]),
        "tfidf": tfidf_results,
        "grid": grid_rows,
        "ablations": ablation_rows,
        "best_epoch": full_result["epoch"],
        "train_time_sec": round(full_train_time, 1),
        "cpu_latency_ms": round(cpu_latency_ms, 2),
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
    ds_path = Path(str(results.get("dataset_path", "gold-ds.csv"))).name

    ru = results.get("ru", {})
    en = results.get("en", {})

    is_transformer = results.get("arch") == "transformer" or ru.get("arch") == "transformer"
    use_attn = ru.get("use_attention", False) or en.get("use_attention", False)

    if is_transformer:
        arch_desc = (
            f"Compact Pretrained Transformers (`{ru.get('backbone', 'cointegrated/rubert-tiny2')}` for RU, "
            f"`{en.get('backbone', 'sentence-transformers/all-MiniLM-L6-v2')}` for EN) + Multi-Head MLP Classifiers"
        )
        ru_model_label = f"Transformer (`{ru.get('backbone', 'rubert-tiny2')}`)"
        en_model_label = f"Transformer (`{en.get('backbone', 'all-MiniLM-L6-v2')}`)"
    elif use_attn:
        arch_desc = (
            "FastText Pretrained Embeddings (`geowac_small.bin` for RU, `english_ft.bin` for EN, 300d) + "
            "Bi-LSTM (`hidden=128`, 256d) + Additive Self-Attention (`attn_dim=64`) + Class-Balanced Loss"
        )
        ru_model_label = f"FastText + Bi-LSTM + Attention ({ru.get('tokenizer_type', 'word')}, {ru.get('loss_mode', 'balanced')})"
        en_model_label = f"FastText + Bi-LSTM + Attention ({en.get('tokenizer_type', 'word')}, {en.get('loss_mode', 'balanced')})"
    else:
        arch_desc = (
            "FastText Pretrained Embeddings (`geowac_small.bin` for RU, `english_ft.bin` for EN, 300d) + "
            "Bi-LSTM Encoder (`hidden=128`, bidirectional, 256 feat dim)"
        )
        ru_model_label = "FastText (`ready_ft`) + Bi-LSTM"
        en_model_label = "FastText (`ready_ft`) + Bi-LSTM"

    lines = [
        f"# NIR Dialogue Classification — Unified Model Report ({version})",
        "",
        "**Date:** October 2026  ",
        f"**Target Tasks:** Multi-Head Dialogue Classification: `Intent` (8 classes) & `Sentiment` (3 classes)  ",
        "**Supported Languages:** Russian (`ru`) and English (`en`)  ",
        f"**Dataset Reference:** `{ds_path}` ({total_rows:,} total rows)  ",
        f"**Base Architecture:** {arch_desc}  ",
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
        ru_backbone = ru.get("backbone", f"FastText `{ru.get('fasttext_file', 'geowac_small.bin')}` (300d)")

        lines.extend([
            "## 2. Russian Model Performance (`ru`)",
            "",
            f"**Model Artifacts:** `model-versions/{version}/nir_model_ru.pt` & `nir_meta_ru.pkl`  ",
            f"**Backbone:** {ru_backbone}  ",
            f"**Best Epoch:** {ru.get('best_epoch', 'N/A')} (Training time: {ru.get('train_time_sec', 'N/A')}s, CPU Latency: {ru.get('cpu_latency_ms', 'N/A')} ms/phrase)  ",
            "",
            "### 2.1 Benchmark Metrics: Baseline vs Full Deep Model",
            "",
            "| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| **TF-IDF + Logistic Regression** (char_wb 2-5) | {ru_tf_i.get('macro_f1', 0.0):.4f} | {ru_tf_i.get('accuracy', 0.0)*100:.2f}% | {ru_tf_s.get('macro_f1', 0.0):.4f} | {ru_tf_s.get('accuracy', 0.0)*100:.2f}% |",
            f"| **{ru_model_label}** (Best Ep {ru.get('best_epoch', '')}) | **{ru_i_macro:.4f}** | **{ru_i_acc*100:.2f}%** | **{ru_s_macro:.4f}** | **{ru_s_acc*100:.2f}%** |",
            "",
        ])

        if ru.get("ablations"):
            lines.extend([
                "### 2.2 Ablation Study: Loss Balancing & BPE-16k vs Word Tokenization (RU)",
                "",
                "| Configuration | Tokenizer | Loss Mode | Intent Macro-F1 | Sentiment Macro-F1 | Combined F1 | Best Epoch | Time |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for ab in ru["ablations"]:
                lines.append(
                    f"| {ab['name']} | `{ab['tokenizer']}` | `{ab['loss']}` | {ab['intent_f1']:.4f} | "
                    f"{ab['sent_f1']:.4f} | **{ab['combined_f1']:.4f}** | {ab['best_epoch']} | {ab['time_sec']}s |"
                )
            lines.append("")
        elif ru.get("grid"):
            lines.extend([
                "### 2.2 Architectural / Epoch Progression (RU)",
                "",
                "| Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Epoch | Time |",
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
        en_backbone = en.get("backbone", f"FastText `{en.get('fasttext_file', 'english_ft.bin')}` (300d)")

        lines.extend([
            "## 3. English Model Performance (`en`)",
            "",
            f"**Model Artifacts:** `model-versions/{version}/nir_model_en.pt` & `nir_meta_en.pkl`  ",
            f"**Backbone:** {en_backbone}  ",
            f"**Best Epoch:** {en.get('best_epoch', 'N/A')} (Training time: {en.get('train_time_sec', 'N/A')}s, CPU Latency: {en.get('cpu_latency_ms', 'N/A')} ms/phrase)  ",
            "",
            "### 3.1 Benchmark Metrics: Baseline vs Full Deep Model",
            "",
            "| Model / Approach | Intent Macro-F1 | Intent Accuracy | Sentiment Macro-F1 | Sentiment Accuracy |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| **TF-IDF + Logistic Regression** (char_wb 2-5) | {en_tf_i.get('macro_f1', 0.0):.4f} | {en_tf_i.get('accuracy', 0.0)*100:.2f}% | {en_tf_s.get('macro_f1', 0.0):.4f} | {en_tf_s.get('accuracy', 0.0)*100:.2f}% |",
            f"| **{en_model_label}** (Best Ep {en.get('best_epoch', '')}) | **{en_i_macro:.4f}** | **{en_i_acc*100:.2f}%** | **{en_s_macro:.4f}** | **{en_s_acc*100:.2f}%** |",
            "",
        ])

        if en.get("ablations"):
            lines.extend([
                "### 3.2 Ablation Study: Loss Balancing & BPE-16k vs Word Tokenization (EN)",
                "",
                "| Configuration | Tokenizer | Loss Mode | Intent Macro-F1 | Sentiment Macro-F1 | Combined F1 | Best Epoch | Time |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for ab in en["ablations"]:
                lines.append(
                    f"| {ab['name']} | `{ab['tokenizer']}` | `{ab['loss']}` | {ab['intent_f1']:.4f} | "
                    f"{ab['sent_f1']:.4f} | **{ab['combined_f1']:.4f}** | {ab['best_epoch']} | {ab['time_sec']}s |"
                )
            lines.append("")
        elif en.get("grid"):
            lines.extend([
                "### 3.2 Architectural / Epoch Progression (EN)",
                "",
                "| Variant | Encoder | Intent Macro-F1 | Sentiment Macro-F1 | Epoch | Time |",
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
            f"| **CPU Latency (1 phrase)** | {ru.get('cpu_latency_ms', 0.0):.2f} ms | {en.get('cpu_latency_ms', 0.0):.2f} ms | {en.get('cpu_latency_ms', 0.0) - ru.get('cpu_latency_ms', 0.0):+.2f} ms |",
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


    extra_tail = ""
    if output_path.exists():
        try:
            existing_md = output_path.read_text(encoding="utf-8")
            marker = "\n---\n\n## 6. "
            if marker in existing_md:
                extra_tail = existing_md[existing_md.index(marker):]
        except Exception:
            extra_tail = ""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + extra_tail)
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
        help="Torch device ('cpu', 'cuda', 'mps', etc.). Defaults to cuda/mps if available.",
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
