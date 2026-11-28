#!/usr/bin/env python3
"""
NIR Dialogue Classification — Compact Transformer Training Pipeline (v5, RU + EN).

Upgrades for Academic Defense (100% backward-compatible with legacy CLI & ONNX/UE5):
  - Canonical Leak-Free 3-Way Splits via `--splits-dir data/splits`:
      * Train (70% unique, rebalanced strictly inside Train)
      * Val   (15% clean deduplicated — strictly for checkpoint selection & early stopping)
      * Test  (15% clean held-out — evaluated ONCE after restoring best checkpoint)
  - Full per-epoch & per-step loss/metric logging:
      * train_loss, train_intent_loss, train_sent_loss
      * val_loss, val_intent_loss, val_sent_loss
      * val_intent_macro_f1, val_sent_macro_f1, val_intent_acc, val_sent_acc
      * lr_encoder, lr_head, epoch_time_sec, peak_memory_mb
  - Explicit checkpoint selection rule:
      * score = 0.65 * val_intent_macro_f1 + 0.35 * val_sent_macro_f1 + Early Stopping
  - Full reproducibility passport:
      * deterministic seeding (--seed), hardware info, framework versions,
        total/trainable params, checkpoint size (MB), and leakage audit.

Backbones:
  - Russian (ru): cointegrated/rubert-tiny2 (~29M params, 312d, [CLS] pooling)
  - English (en): sentence-transformers/all-MiniLM-L6-v2 (~22M params, 384d, mean pooling)
"""

import os
import sys
import copy
import time
import json
import random
import platform
try:
    import resource
except ImportError:
    resource = None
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
import sklearn
import transformers
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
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

TYPO_REPLACEMENTS = [
    ("\u2026", "..."), ("\u2014", "-"), ("\u2013", "-"), ("\u2012", "-"),
    ("\u201c", '"'), ("\u201d", '"'), ("\u201e", '"'), ("\u2019", "'"), ("\u2018", "'"),
    ("\u00df", "ss"), ("\u1e9e", "SS"), ("\u0142", "l"), ("\u0141", "L"),
    ("\u017e", "z"), ("\u017d", "Z"), ("\u011b", "e"), ("\u011a", "E"),
    ("\u00fc", "u"), ("\u00dc", "U"), ("\u00f6", "o"), ("\u00d6", "O"),
    ("\u00e4", "a"), ("\u00c4", "A"), ("\u0151", "o"), ("\u0171", "u"),
]

CHECKPOINT_SELECTION_RULE = "0.65 * val_intent_macro_f1 + 0.35 * val_sent_macro_f1"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_peak_memory_mb(device: str) -> float:
    if device == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    try:
        import psutil
        return round(float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    if resource is not None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux reports in kilobytes
        if sys.platform == "darwin":
            return round(float(rss) / (1024.0 * 1024.0), 2)
        return round(float(rss) / 1024.0, 2)
    return 0.0


def get_hardware_and_versions(device: str) -> Tuple[Dict[str, Any], Dict[str, str]]:
    gpu_name = None
    gpu_vram_gb = None
    if device == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        gpu_vram_gb = round(props.total_memory / (1024.0 ** 3), 2)
    hardware = {
        "device": device,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import onnxruntime as ort
        ort_ver = ort.__version__
    except Exception:
        ort_ver = "unavailable"
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "onnxruntime": ort_ver,
    }
    return hardware, versions


def _norm_for_audit(text: Any) -> str:
    s = str(text) if text is not None else ""
    for a, b in TYPO_REPLACEMENTS:
        s = s.replace(a, b)
    return " ".join(s.strip().lower().split())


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
    seed: int = 42,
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

    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)

    return DataLoader(
        items,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        generator=generator,
    )


def evaluate_transformer(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    criterion_intent: Optional[nn.Module] = None,
    criterion_sent: Optional[nn.Module] = None,
    sent_loss_weight: float = 1.0,
) -> Dict[str, Any]:
    """Computes loss components, Macro-F1, and Accuracy for both heads."""
    model.eval()
    pred_i, pred_s, true_i, true_s = [], [], [], []
    total_loss = 0.0
    total_i_loss = 0.0
    total_s_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for x, mask, y_i, y_s in loader:
            x_d = x.to(device)
            m_d = mask.to(device)
            yi_d = y_i.to(device)
            ys_d = y_s.to(device)
            il, sl = model(x_d, m_d)
            if criterion_intent is not None and criterion_sent is not None:
                li = criterion_intent(il, yi_d)
                ls = criterion_sent(sl, ys_d)
                lt = li + sent_loss_weight * ls
                total_i_loss += float(li.item())
                total_s_loss += float(ls.item())
                total_loss += float(lt.item())
                n_batches += 1
            pred_i.extend(il.argmax(dim=1).cpu().tolist())
            pred_s.extend(sl.argmax(dim=1).cpu().tolist())
            true_i.extend(y_i.tolist())
            true_s.extend(y_s.tolist())

    if not true_i:
        return {
            "loss": 0.0,
            "intent_loss": 0.0,
            "sent_loss": 0.0,
            "intent_f1": 0.0,
            "sent_f1": 0.0,
            "intent_acc": 0.0,
            "sent_acc": 0.0,
            "pred_i": [],
            "pred_s": [],
            "true_i": [],
            "true_s": [],
        }

    f1_i = float(f1_score(true_i, pred_i, average="macro", zero_division=0))
    f1_s = float(f1_score(true_s, pred_s, average="macro", zero_division=0))
    acc_i = float(np.mean(np.array(true_i) == np.array(pred_i)))
    acc_s = float(np.mean(np.array(true_s) == np.array(pred_s)))
    denom = max(1, n_batches)

    return {
        "loss": total_loss / denom if n_batches else 0.0,
        "intent_loss": total_i_loss / denom if n_batches else 0.0,
        "sent_loss": total_s_loss / denom if n_batches else 0.0,
        "intent_f1": f1_i,
        "sent_f1": f1_s,
        "intent_acc": acc_i,
        "sent_acc": acc_s,
        "pred_i": pred_i,
        "pred_s": pred_s,
        "true_i": true_i,
        "true_s": true_s,
    }


def _build_tokenizer(model_name: str, cache_dir: str, max_length: int):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)

    backend_tok = tokenizer.backend_tokenizer
    from tokenizers import normalizers as tok_normalizers

    norm_steps = [tok_normalizers.Replace(a, b) for a, b in TYPO_REPLACEMENTS]
    if backend_tok.normalizer is not None:
        norm_steps.append(backend_tok.normalizer)
    backend_tok.normalizer = tok_normalizers.Sequence(norm_steps)
    backend_tok.no_padding()
    backend_tok.enable_truncation(max_length=max_length)
    return tokenizer, backend_tok


def _load_splits(
    lang: str,
    text_col: str,
    df: Optional[pd.DataFrame],
    splits_dir: Optional[Path],
    subset: Optional[int],
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    if splits_dir is not None:
        tr_p = splits_dir / f"nlu_{lang}_train.csv"
        va_p = splits_dir / f"nlu_{lang}_val.csv"
        te_p = splits_dir / f"nlu_{lang}_test.csv"
        for p in (tr_p, va_p, te_p):
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing split file {p}. Run `python code/prepare_defense_splits.py` first."
                )
        train_df = pd.read_csv(tr_p, sep="|", low_memory=False).dropna(
            subset=[text_col, "intent_pred", "sentiment_pred"]
        ).reset_index(drop=True)
        val_df = pd.read_csv(va_p, sep="|", low_memory=False).dropna(
            subset=[text_col, "intent_pred", "sentiment_pred"]
        ).reset_index(drop=True)
        test_df = pd.read_csv(te_p, sep="|", low_memory=False).dropna(
            subset=[text_col, "intent_pred", "sentiment_pred"]
        ).reset_index(drop=True)

        if subset is not None:
            train_df = train_df.sample(min(subset, len(train_df)), random_state=seed).reset_index(drop=True)
            val_df = val_df.sample(min(max(200, subset // 4), len(val_df)), random_state=seed).reset_index(drop=True)
            test_df = test_df.sample(min(max(200, subset // 4), len(test_df)), random_state=seed).reset_index(drop=True)

        tr_norm = set(train_df[text_col].map(_norm_for_audit))
        va_norm = set(val_df[text_col].map(_norm_for_audit))
        te_norm = set(test_df[text_col].map(_norm_for_audit))
        leakage_audit = {
            "split_mode": "canonical_3way_leak_free",
            "train_val_norm_overlap": len(tr_norm & va_norm),
            "train_test_norm_overlap": len(tr_norm & te_norm),
            "val_test_norm_overlap": len(va_norm & te_norm),
        }
        assert leakage_audit["train_val_norm_overlap"] == 0, "Leakage detected between train and val!"
        assert leakage_audit["train_test_norm_overlap"] == 0, "Leakage detected between train and test!"
        assert leakage_audit["val_test_norm_overlap"] == 0, "Leakage detected between val and test!"
        return train_df, val_df, test_df, leakage_audit

    if df is None:
        raise ValueError("Either df or splits_dir must be provided.")
    data = df.dropna(subset=[text_col, "intent_pred", "sentiment_pred"]).copy().reset_index(drop=True)
    if subset is not None and subset < len(data):
        data = data.sample(subset, random_state=seed).reset_index(drop=True)
    strat = data["intent_pred"] if data["intent_pred"].value_counts().min() >= 2 else None
    train_df, val_df = train_test_split(data, test_size=0.2, random_state=seed, stratify=strat)
    tr_norm = set(train_df[text_col].map(_norm_for_audit))
    va_norm = set(val_df[text_col].map(_norm_for_audit))
    leakage_audit = {
        "split_mode": "legacy_80_20",
        "train_val_norm_overlap": len(tr_norm & va_norm),
    }
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), None, leakage_audit


def train_transformer_language(
    lang: str,
    df: Optional[pd.DataFrame] = None,
    version: str = "v5",
    epochs: int = 6,
    batch_size: int = 128,
    max_length: int = 64,
    subset: Optional[int] = None,
    device: Optional[str] = None,
    splits_dir: Optional[Path] = None,
    seed: int = 42,
    patience: int = 3,
    step_log_interval: int = 50,
    save_weights: bool = True,
    lr_encoder: float = 5e-5,
    lr_head: float = 5e-4,
    weight_decay: float = 0.01,
    focal_gamma: float = 2.0,
    dropout: float = 0.2,
    sent_loss_weight: float = 1.0,
) -> Dict[str, Any]:
    """Fine-tunes compact transformer for a single language (ru or en) with Focal Loss."""
    if device is None:
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
            else "cpu"
        )

    seed_everything(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    lang = normalize_lang(lang)
    text_col = "russian" if lang == "ru" else "english"
    model_name = TRANSFORMER_BACKBONES[lang]
    cache_dir = get_hf_cache_dir()
    hardware, framework_versions = get_hardware_and_versions(device)

    print(f"\n{'='*76}")
    print(f"[{lang.upper()}] Transformer Pipeline {version} | Backbone: '{model_name}' | Device: {device} | Seed: {seed}")
    print(f"{'='*76}")

    train_df, val_df, test_df, leakage_audit = _load_splits(
        lang=lang, text_col=text_col, df=df, splits_dir=splits_dir, subset=subset, seed=seed
    )
    if test_df is not None:
        print(
            f"[{lang.upper()}] Canonical 3-Way Splits -> Train: {len(train_df):,} | "
            f"Val: {len(val_df):,} | Held-out Test: {len(test_df):,} (0.00% leakage verified)"
        )
    else:
        print(f"[{lang.upper()}] Legacy 80/20 Splits -> Train: {len(train_df):,} | Val: {len(val_df):,}")

    # Deterministic sorted label maps across all splits
    all_intents = sorted(set(train_df["intent_pred"].unique()) | set(val_df["intent_pred"].unique()))
    all_sents = sorted(set(train_df["sentiment_pred"].unique()) | set(val_df["sentiment_pred"].unique()))
    intent2id = {name: idx for idx, name in enumerate(all_intents)}
    sent2id = {name: idx for idx, name in enumerate(all_sents)}
    id2intent = {idx: name for name, idx in intent2id.items()}
    id2sent = {idx: name for name, idx in sent2id.items()}

    # Tokenizer
    tokenizer, backend_tok = _build_tokenizer(model_name, cache_dir, max_length)
    pad_id = int(tokenizer.pad_token_id or 0)
    unk_id = int(tokenizer.unk_token_id or 100)
    vocab = tokenizer.get_vocab()
    print(f"[{lang.upper()}] Subword vocab size: {len(vocab):,} | max_length: {max_length}")

    # Quick TF-IDF + LogReg reference on primary evaluation split
    eval_ref_df = test_df if test_df is not None else val_df
    eval_ref_name = "test" if test_df is not None else "val"
    print(f"[{lang.upper()}] Computing TF-IDF + Logistic Regression reference on {eval_ref_name}...")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    x_train_vec = vec.fit_transform(train_df[text_col])
    x_eval_vec = vec.transform(eval_ref_df[text_col])
    tfidf_results = {}
    for col in ["intent_pred", "sentiment_pred"]:
        clf = LogisticRegression(max_iter=2000, random_state=seed).fit(x_train_vec, train_df[col])
        preds = clf.predict(x_eval_vec)
        f1 = float(f1_score(eval_ref_df[col], preds, average="macro", zero_division=0))
        acc = float((eval_ref_df[col] == preds).mean())
        tfidf_results[col] = {"macro_f1": round(f1, 4), "accuracy": round(acc, 4)}

    # Build DataLoaders
    tr_y_i = [intent2id[v] for v in train_df["intent_pred"]]
    tr_y_s = [sent2id[v] for v in train_df["sentiment_pred"]]
    va_y_i = [intent2id[v] for v in val_df["intent_pred"]]
    va_y_s = [sent2id[v] for v in val_df["sentiment_pred"]]

    t_tok0 = time.time()
    tr_loader = make_transformer_loader(
        train_df[text_col].tolist(), tr_y_i, tr_y_s, backend_tok, pad_id, batch_size, shuffle=True, seed=seed
    )
    va_loader = make_transformer_loader(
        val_df[text_col].tolist(), va_y_i, va_y_s, backend_tok, pad_id, batch_size * 2, shuffle=False, seed=seed
    )
    te_loader = None
    if test_df is not None:
        te_y_i = [intent2id[v] for v in test_df["intent_pred"]]
        te_y_s = [sent2id[v] for v in test_df["sentiment_pred"]]
        te_loader = make_transformer_loader(
            test_df[text_col].tolist(), te_y_i, te_y_s, backend_tok, pad_id, batch_size * 2, shuffle=False, seed=seed
        )
    print(f"[{lang.upper()}] Tokenized splits in {time.time() - t_tok0:.2f}s")

    # Smoothed class weights + Focal Loss
    w_intent = compute_class_weights(tr_y_i, len(intent2id), power=0.30, min_w=0.4, max_w=2.5).to(device)
    w_sent = compute_class_weights(tr_y_s, len(sent2id), power=0.30, min_w=0.5, max_w=2.0).to(device)
    criterion_intent = FocalLoss(weight=w_intent, gamma=focal_gamma)
    criterion_sent = FocalLoss(weight=w_sent, gamma=focal_gamma)

    seed_everything(seed)
    pooling = "mean" if "MiniLM" in model_name else "cls"
    model = MultiHeadTransformer(
        model_name=model_name,
        n_intent=len(intent2id),
        n_sent=len(sent2id),
        dropout=dropout,
        pooling=pooling,
        from_pretrained=True,
        cache_dir=cache_dir,
    ).to(device)

    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(f"[{lang.upper()}] Parameters -> Total: {total_params:,} | Trainable: {trainable_params:,}")

    encoder_params = list(model.encoder.parameters())
    head_params = list(model.intent_head.parameters()) + list(model.sent_head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": lr_encoder, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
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

    best: Dict[str, Any] = {"score": -1.0}
    grid_rows: List[Dict[str, Any]] = []
    step_history: List[Dict[str, Any]] = []
    global_step = 0
    epochs_no_improve = 0
    early_stopped_epoch = None
    t_train0 = time.time()

    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        total_loss = 0.0
        total_i_loss = 0.0
        total_s_loss = 0.0
        win_loss, win_i_loss, win_s_loss, win_n = 0.0, 0.0, 0.0, 0

        for x, mask, y_i, y_s in tr_loader:
            x = x.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            y_i = y_i.to(device, non_blocking=True)
            y_s = y_s.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                il, sl = model(x, mask)
                li = criterion_intent(il, y_i)
                ls = criterion_sent(sl, y_s)
                loss = li + sent_loss_weight * ls

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            l_val = float(loss.item())
            li_val = float(li.item())
            ls_val = float(ls.item())
            total_loss += l_val
            total_i_loss += li_val
            total_s_loss += ls_val
            win_loss += l_val
            win_i_loss += li_val
            win_s_loss += ls_val
            win_n += 1
            global_step += 1

            if step_log_interval > 0 and (global_step % step_log_interval == 0):
                step_history.append({
                    "step": global_step,
                    "epoch": round(ep + (win_n / max(1, len(tr_loader))), 3),
                    "train_loss": round(win_loss / win_n, 5),
                    "train_intent_loss": round(win_i_loss / win_n, 5),
                    "train_sent_loss": round(win_s_loss / win_n, 5),
                    "lr_encoder": round(float(optimizer.param_groups[0]["lr"]), 8),
                    "lr_head": round(float(optimizer.param_groups[1]["lr"]), 8),
                })
                win_loss, win_i_loss, win_s_loss, win_n = 0.0, 0.0, 0.0, 0

        val_metrics = evaluate_transformer(
            model, va_loader, device, criterion_intent, criterion_sent, sent_loss_weight
        )
        f_i = val_metrics["intent_f1"]
        f_s = val_metrics["sent_f1"]
        acc_i = val_metrics["intent_acc"]
        acc_s = val_metrics["sent_acc"]
        val_selection_score = 0.65 * f_i + 0.35 * f_s

        dt_ep = time.time() - t_ep
        n_tr_batches = max(1, len(tr_loader))
        avg_tr_loss = total_loss / n_tr_batches
        avg_tr_i = total_i_loss / n_tr_batches
        avg_tr_s = total_s_loss / n_tr_batches
        peak_mem = get_peak_memory_mb(device)
        lr_enc_now = float(optimizer.param_groups[0]["lr"])
        lr_head_now = float(optimizer.param_groups[1]["lr"])

        print(
            f"[{lang.upper()}] Epoch {ep+1:2d}/{epochs:2d} | "
            f"tr_loss: {avg_tr_loss:.4f} | val_loss: {val_metrics['loss']:.4f} | "
            f"val_int_F1: {f_i:.4f} | val_sent_F1: {f_s:.4f} | "
            f"val_int_Acc: {acc_i*100:.2f}% | sel: {val_selection_score:.4f} | {dt_ep:.1f}s"
        )

        grid_rows.append({
            "variant": f"{model_name.split('/')[-1]}_ep{ep+1}",
            "encoder": f"transformer_{pooling}",
            "epoch": ep + 1,
            "train_loss": round(avg_tr_loss, 5),
            "train_intent_loss": round(avg_tr_i, 5),
            "train_sent_loss": round(avg_tr_s, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_intent_loss": round(val_metrics["intent_loss"], 5),
            "val_sent_loss": round(val_metrics["sent_loss"], 5),
            "intent_f1": round(f_i, 4),
            "sent_f1": round(f_s, 4),
            "intent_acc": round(acc_i, 4),
            "sent_acc": round(acc_s, 4),
            "val_selection_score": round(val_selection_score, 4),
            "lr_encoder": round(lr_enc_now, 8),
            "lr_head": round(lr_head_now, 8),
            "time_sec": round(dt_ep, 2),
            "peak_memory_mb": peak_mem,
        })

        if val_selection_score > best["score"]:
            best = {
                "score": val_selection_score,
                "intent_f1": f_i,
                "sent_f1": f_s,
                "intent_acc": acc_i,
                "sent_acc": acc_s,
                "val_loss": val_metrics["loss"],
                "epoch": ep + 1,
                "state": copy.deepcopy(model.state_dict()),
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                early_stopped_epoch = ep + 1
                print(
                    f"[{lang.upper()}] Early stopping triggered at epoch {ep+1} "
                    f"(no improvement for {patience} consecutive epochs)."
                )
                break

    full_train_time = time.time() - t_train0
    model.load_state_dict(best["state"])
    model.eval()
    print(
        f"[{lang.upper()}] Fine-tuning finished in {full_train_time:.1f}s | "
        f"Best epoch: {best['epoch']} (val_selection_score={best['score']:.4f})"
    )

    def _build_reports(loader: DataLoader, split_label: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        ev = evaluate_transformer(model, loader, device, criterion_intent, criterion_sent, sent_loss_weight)
        i_rep = classification_report(
            ev["true_i"], ev["pred_i"],
            labels=list(range(len(id2intent))),
            target_names=[id2intent[i] for i in range(len(id2intent))],
            digits=4, output_dict=True, zero_division=0,
        )
        s_rep = classification_report(
            ev["true_s"], ev["pred_s"],
            labels=list(range(len(id2sent))),
            target_names=[id2sent[i] for i in range(len(id2sent))],
            digits=4, output_dict=True, zero_division=0,
        )
        summary = {
            "split": split_label,
            "loss": round(ev["loss"], 5),
            "intent_loss": round(ev["intent_loss"], 5),
            "sent_loss": round(ev["sent_loss"], 5),
            "intent_macro_f1": round(ev["intent_f1"], 4),
            "sent_macro_f1": round(ev["sent_f1"], 4),
            "intent_acc": round(ev["intent_acc"], 4),
            "sent_acc": round(ev["sent_acc"], 4),
        }
        return i_rep, s_rep, summary

    val_intent_report, val_sent_report, val_summary = _build_reports(va_loader, "val")

    test_intent_report = None
    test_sent_report = None
    test_summary = None
    if te_loader is not None:
        print(f"\n[{lang.upper()}] Evaluating best checkpoint ONCE on untouched Held-out Test split...")
        test_intent_report, test_sent_report, test_summary = _build_reports(te_loader, "test")
        print(
            f"[{lang.upper()}] HELD-OUT TEST -> Intent Macro-F1: {test_summary['intent_macro_f1']:.4f} | "
            f"Intent Acc: {test_summary['intent_acc']*100:.2f}% | "
            f"Sent Macro-F1: {test_summary['sent_macro_f1']:.4f} | "
            f"Sent Acc: {test_summary['sent_acc']*100:.2f}% | Test Loss: {test_summary['loss']:.4f}"
        )

    primary_intent_report = test_intent_report if test_intent_report is not None else val_intent_report
    primary_sent_report = test_sent_report if test_sent_report is not None else val_sent_report

    # OOV / UNK analysis on primary eval split
    eval_texts = eval_ref_df[text_col].tolist()
    eval_encs = backend_tok.encode_batch([str(t) for t in eval_texts])
    mask_unk = np.array([unk_id in enc.ids for enc in eval_encs])
    unk_pct = float(mask_unk.mean() * 100.0)
    print(f"[{lang.upper()}] {eval_ref_name.upper()} lines containing [UNK]: {unk_pct:.2f}% ({mask_unk.sum():,} / {len(eval_texts):,})")

    # CPU latency benchmark
    model_cpu = copy.deepcopy(model).cpu().eval()
    sample_phrases = eval_texts[:100]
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
    print(f"[{lang.upper()}] Average single-phrase PyTorch FP32 CPU latency: {cpu_latency_ms:.2f} ms")

    checkpoint_size_mb = None
    model_save_path_str = None
    if save_weights:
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
            "seed": seed,
            "split_mode": leakage_audit.get("split_mode"),
        }
        _, model_save_path, meta_save_path = save_model_version(
            model, meta_dict, version=version, lang=lang, keep_root_alias=False
        )
        checkpoint_size_mb = round(Path(model_save_path).stat().st_size / (1024.0 * 1024.0), 2)
        model_save_path_str = str(Path(model_save_path).relative_to(PROJECT_ROOT))
        print(f"[{lang.upper()}] Saved transformer weights ({checkpoint_size_mb:.2f} MB) to {model_save_path}")
        print(f"[{lang.upper()}] Saved transformer metadata to {meta_save_path}")

    return {
        "text_column": text_col,
        "backbone": model_name,
        "arch": "transformer",
        "pooling": pooling,
        "seed": seed,
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "max_length": max_length,
            "lr_encoder": lr_encoder,
            "lr_head": lr_head,
            "weight_decay": weight_decay,
            "focal_gamma": focal_gamma,
            "dropout": dropout,
            "sent_loss_weight": sent_loss_weight,
            "patience": patience,
            "checkpoint_selection_rule": CHECKPOINT_SELECTION_RULE,
        },
        "total_params": total_params,
        "trainable_params": trainable_params,
        "checkpoint_size_mb": checkpoint_size_mb,
        "checkpoint_path": model_save_path_str,
        "hardware": hardware,
        "framework_versions": framework_versions,
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)) if test_df is not None else 0,
        },
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)) if test_df is not None else 0,
        "leakage_audit": leakage_audit,
        "vocab_size": len(vocab),
        "primary_eval_split": eval_ref_name,
        "tfidf": tfidf_results,
        "grid": grid_rows,
        "step_history": step_history,
        "best_epoch": best["epoch"],
        "early_stopped_epoch": early_stopped_epoch,
        "train_time_sec": round(full_train_time, 1),
        "peak_memory_mb": get_peak_memory_mb(device),
        "cpu_latency_ms": round(cpu_latency_ms, 2),
        "val_summary": val_summary,
        "val_intent_report": val_intent_report,
        "val_sent_report": val_sent_report,
        "test_summary": test_summary,
        "test_intent_report": test_intent_report,
        "test_sent_report": test_sent_report,
        "intent_report": primary_intent_report,
        "sent_report": primary_sent_report,
        "oov": {"unk_pct": round(unk_pct, 2), "split": eval_ref_name},
    }


def main(
    version: str = "v5",
    csv_path: Optional[Any] = None,
    splits_dir: Optional[Any] = None,
    epochs: int = 6,
    batch_size: int = 128,
    max_length: int = 64,
    subset: Optional[int] = None,
    lang: str = "both",
    device: Optional[str] = None,
    seed: int = 42,
    patience: int = 3,
    step_log_interval: int = 50,
    save_weights: bool = True,
    results_out: Optional[Any] = None,
) -> Dict[str, Any]:
    from run_experiment import generate_markdown_report

    resolved_splits_dir: Optional[Path] = None
    df: Optional[pd.DataFrame] = None
    dataset_label: str = ""

    if splits_dir is not None:
        resolved_splits_dir = Path(splits_dir)
        if not resolved_splits_dir.is_absolute():
            resolved_splits_dir = PROJECT_ROOT / resolved_splits_dir
        dataset_label = str(resolved_splits_dir.relative_to(PROJECT_ROOT))
        print(f"Using canonical leak-free 3-way splits from: {resolved_splits_dir}")
    else:
        if csv_path is None:
            csv_path = SCRIPT_DIR / "gold-ds-v5.csv"
            if not csv_path.exists():
                csv_path = SCRIPT_DIR / "gold-ds.csv"
        else:
            csv_path = Path(csv_path)
        dataset_label = csv_path.name
        print(f"Loading dataset for training {version} from: {csv_path}")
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
    out_json = Path(results_out) if results_out is not None else (versions_dir / f"results_{version}.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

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
        "dataset_path": dataset_label,
        "seed": seed,
        "checkpoint_selection_rule": CHECKPOINT_SELECTION_RULE,
        "total_rows": len(df) if df is not None else 0,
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
            splits_dir=resolved_splits_dir,
            seed=seed,
            patience=patience,
            step_log_interval=step_log_interval,
            save_weights=save_weights,
        )
        results[l] = lang_res

    primary_lang = "ru" if "ru" in results and results["ru"] else "en"
    if primary_lang in results and results[primary_lang]:
        if results["total_rows"] == 0:
            ss = results[primary_lang].get("split_sizes", {})
            results["total_rows"] = int(ss.get("train", 0) + ss.get("val", 0) + ss.get("test", 0))
        for k in [
            "vocab_size", "train_rows", "val_rows", "test_rows", "tfidf", "grid",
            "best_epoch", "train_time_sec", "intent_report", "sent_report", "oov",
        ]:
            if k in results[primary_lang]:
                results[k] = results[primary_lang][k]

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {version} results JSON to {out_json}")

    if results_out is None:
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
    parser.add_argument("--config", default=None, help="Optional JSON config path (e.g. configs/nlu_v5_defense.json).")
    parser.add_argument("--splits-dir", default=None, help="Canonical 3-way splits directory (e.g. data/splits).")
    parser.add_argument("--csv", default=None, help="Legacy dataset CSV path (ignored if --splits-dir is set).")
    parser.add_argument("--epochs", type=int, default=6, help="Number of fine-tuning epochs (default: 6).")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128).")
    parser.add_argument("--max-length", type=int, default=64, help="Max token sequence length (default: 64).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience (0 disables; default: 3).")
    parser.add_argument("--step-log-interval", type=int, default=50, help="Log train step metrics every N steps.")
    parser.add_argument("--no-save-weights", action="store_true", help="Do not overwrite model weights on disk.")
    parser.add_argument("--results-out", default=None, help="Optional custom output JSON path.")
    parser.add_argument("--subset", type=int, default=None, help="Optional subset size for testing.")
    parser.add_argument("--device", default=None, help="Torch device ('cuda', 'mps' or 'cpu').")
    args = parser.parse_args()

    # Apply defaults from --config if provided
    epochs = args.epochs
    batch_size = args.batch_size
    max_length = args.max_length
    splits_dir = args.splits_dir
    patience = args.patience
    step_log_interval = args.step_log_interval
    if args.config:
        cfg_p = Path(args.config)
        if not cfg_p.is_absolute():
            cfg_p = PROJECT_ROOT / cfg_p
        with open(cfg_p, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if splits_dir is None:
            splits_dir = cfg.get("data", {}).get("splits_dir")
        tr_cfg = cfg.get("training", {})
        if "--epochs" not in sys.argv:
            epochs = int(tr_cfg.get("epochs", epochs))
        if "--batch-size" not in sys.argv:
            batch_size = int(tr_cfg.get("batch_size", batch_size))
        if "--patience" not in sys.argv:
            patience = int(tr_cfg.get("early_stopping_patience", patience))
        if "--step-log-interval" not in sys.argv:
            step_log_interval = int(tr_cfg.get("step_log_interval", step_log_interval))
        if "--max-length" not in sys.argv:
            max_length = int(cfg.get("model", {}).get("max_length", max_length))

    main(
        version=args.version,
        csv_path=args.csv,
        splits_dir=splits_dir,
        epochs=epochs,
        batch_size=batch_size,
        max_length=max_length,
        subset=args.subset,
        lang=args.lang,
        device=args.device,
        seed=args.seed,
        patience=patience,
        step_log_interval=step_log_interval,
        save_weights=not args.no_save_weights,
        results_out=args.results_out,
    )
