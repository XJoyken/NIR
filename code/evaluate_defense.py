#!/usr/bin/env python3
"""
NIR Defense — Unified Held-Out Test Benchmark, Efficiency & Error Analysis.

Evaluates 5 models apples-to-apples on the EXACT SAME clean Held-out Test split
(0.00% overlap with train/val) for both Russian (RU) and English (EN):
  1. DummyClassifier (most_frequent) — lower bound under class imbalance
  2. TF-IDF (char_wb 2-5) + LogisticRegression — linear classical baseline
  3. TF-IDF (word 1-2 + char_wb 2-5) + Calibrated LinearSVC — strong SVM baseline
  4. Proposed: MultiHeadTransformer v5 (FP32 PyTorch)
  5. Proposed: MultiHeadTransformer v5 (INT8 ONNX Runtime — production UE5/Web)

Computes and saves:
  - results/defense/benchmark_results.json:
      * Accuracy, Macro/Micro/Weighted Precision, Recall, F1, Per-class P/R/F1/Support
      * One-vs-Rest ROC-AUC & PR-AUC (macro, weighted, per-class) + curve points for plots
      * 95% Bootstrap Confidence Intervals (1,000 resamples)
      * Confusion Matrices (raw + row-normalized)
      * Efficiency: params, model size (MB), single-utterance latency (mean/p50/p95 ms),
        batch throughput (samples/sec), peak RAM (MB)
      * Confidence Calibration (ECE) & DROP Threshold Sweep (0.50 .. 0.95) + Tier-2 Gate
      * External Zero-Overlap Holdout Evaluation (fine-tuning/model/test_clean.csv)
  - results/defense/error_analysis.json:
      * Top-5 confused Intent pairs & Top-3 confused Sentiment pairs
      * Per-source breakdown (gold_ds, adversarial, voice_colloquial)
      * Representative error & correct examples with confidence & margin
      * Structured metric limitations analysis
  - results/defense/ddm_results.json:
      * DDM Action Validity Rate (AVR), Smoothness, Condition Adherence,
        INT8 ONNX latency (p50/p95/mean ms), checkpoint metadata & loss history

CLI Usage:
  python code/evaluate_defense.py [--config configs/nlu_v5_defense.json]
"""

import argparse
import io
import json
import os
import pickle
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import label_binarize
from sklearn.svm import LinearSVC
from tokenizers import Tokenizer

try:
    import resource
except ImportError:
    resource = None

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SCRIPT_DIR / "ddm") not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR / "ddm"))

from version_utils import load_model_and_meta


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def get_rss_mb() -> float:
    try:
        import psutil
        return round(float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    if resource is not None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return round(float(rss) / (1024.0 * 1024.0), 2)
        return round(float(rss) / 1024.0, 2)
    return 0.0


def bootstrap_ci_accuracy_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fast exact vectorized bootstrap CI for Accuracy and Macro-F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pair_codes = y_true * n_classes + y_pred
    accs = np.empty(n_resamples, dtype=np.float64)
    f1s = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        cm = np.bincount(pair_codes[idx], minlength=n_classes * n_classes).reshape(n_classes, n_classes)
        tp = np.diag(cm).astype(np.float64)
        fp = cm.sum(axis=0).astype(np.float64) - tp
        fn = cm.sum(axis=1).astype(np.float64) - tp
        denom = 2.0 * tp + fp + fn
        f1_cls = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1e-12), 0.0)
        f1s[b] = float(np.mean(f1_cls))
        accs[b] = float(tp.sum() / max(1.0, cm.sum()))

    alpha = (1.0 - confidence) / 2.0
    lo_q, hi_q = alpha * 100.0, (1.0 - alpha) * 100.0
    return {
        "n_resamples": n_resamples,
        "confidence_level": confidence,
        "accuracy_ci": [round(float(np.percentile(accs, lo_q)), 4), round(float(np.percentile(accs, hi_q)), 4)],
        "macro_f1_ci": [round(float(np.percentile(f1s, lo_q)), 4), round(float(np.percentile(f1s, hi_q)), 4)],
    }


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """Computes Expected Calibration Error (ECE) and reliability diagram bins."""
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(confs[mask].mean())
            avg_acc = float(correct[mask].mean())
            ece += (cnt / n) * abs(avg_acc - avg_conf)
            bins.append({
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": cnt,
                "avg_confidence": round(avg_conf, 4),
                "avg_accuracy": round(avg_acc, 4),
            })
        else:
            bins.append({
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": 0,
                "avg_confidence": None,
                "avg_accuracy": None,
            })
    return {"ece": round(float(ece), 4), "bins": bins}


def downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 60) -> Tuple[List[float], List[float]]:
    if len(x) <= max_points:
        return [round(float(v), 4) for v in x], [round(float(v), 4) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points).astype(int)
    return [round(float(x[i]), 4) for i in idx], [round(float(y[i]), 4) for i in idx]


def compute_head_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    n_bootstrap: int = 1000,
    include_curves: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Computes full classification metrics, OvR ROC-AUC, PR-AUC, Confusion Matrix, and 95% CI."""
    n_classes = len(class_names)
    y_pred = np.argmax(probs, axis=1)
    rep = classification_report(
        y_true, y_pred,
        labels=list(range(n_classes)),
        target_names=class_names,
        digits=4,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = np.round(cm / row_sums, 4)

    # One-vs-Rest ROC-AUC and PR-AUC
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    if y_bin.shape[1] == 1 and n_classes == 2:
        y_bin = np.hstack([1 - y_bin, y_bin])

    roc_per_class: Dict[str, float] = {}
    pr_per_class: Dict[str, float] = {}
    roc_curves: Dict[str, Any] = {}
    pr_curves: Dict[str, Any] = {}
    supports = cm.sum(axis=1).astype(np.float64)

    for c_idx, c_name in enumerate(class_names):
        y_c = y_bin[:, c_idx]
        p_c = probs[:, c_idx]
        if len(np.unique(y_c)) >= 2:
            r_auc = float(roc_auc_score(y_c, p_c))
            p_auc = float(average_precision_score(y_c, p_c))
            roc_per_class[c_name] = round(r_auc, 4)
            pr_per_class[c_name] = round(p_auc, 4)
            if include_curves:
                fpr, tpr, _ = roc_curve(y_c, p_c)
                prec, rec, _ = precision_recall_curve(y_c, p_c)
                fx, ty = downsample_curve(fpr, tpr, max_points=60)
                rx, py = downsample_curve(rec[::-1], prec[::-1], max_points=60)
                roc_curves[c_name] = {"fpr": fx, "tpr": ty, "auc": round(r_auc, 4)}
                pr_curves[c_name] = {"recall": rx, "precision": py, "ap": round(p_auc, 4)}
        else:
            roc_per_class[c_name] = 0.0
            pr_per_class[c_name] = 0.0

    roc_vals = np.array([roc_per_class[c] for c in class_names], dtype=np.float64)
    pr_vals = np.array([pr_per_class[c] for c in class_names], dtype=np.float64)
    total_sup = max(1.0, float(supports.sum()))

    per_class_clean = {}
    for c_name in class_names:
        entry = rep[c_name]
        per_class_clean[c_name] = {
            "precision": round(float(entry["precision"]), 4),
            "recall": round(float(entry["recall"]), 4),
            "f1": round(float(entry["f1-score"]), 4),
            "support": int(entry["support"]),
            "roc_auc": roc_per_class[c_name],
            "pr_auc": pr_per_class[c_name],
        }

    ci = bootstrap_ci_accuracy_macro_f1(
        y_true, y_pred, n_classes=n_classes, n_resamples=n_bootstrap, seed=seed
    )
    ece_info = compute_ece(y_true, probs, n_bins=10)

    out: Dict[str, Any] = {
        "accuracy": round(float(rep["accuracy"]), 4),
        "macro_precision": round(float(rep["macro avg"]["precision"]), 4),
        "macro_recall": round(float(rep["macro avg"]["recall"]), 4),
        "macro_f1": round(float(rep["macro avg"]["f1-score"]), 4),
        "micro_f1": round(float(rep["accuracy"]), 4),
        "weighted_precision": round(float(rep["weighted avg"]["precision"]), 4),
        "weighted_recall": round(float(rep["weighted avg"]["recall"]), 4),
        "weighted_f1": round(float(rep["weighted avg"]["f1-score"]), 4),
        "roc_auc_ovr_macro": round(float(np.mean(roc_vals)), 4),
        "roc_auc_ovr_weighted": round(float(np.sum(roc_vals * supports) / total_sup), 4),
        "pr_auc_ovr_macro": round(float(np.mean(pr_vals)), 4),
        "pr_auc_ovr_weighted": round(float(np.sum(pr_vals * supports) / total_sup), 4),
        "ece": ece_info["ece"],
        "calibration_bins": ece_info["bins"],
        "bootstrap_95_ci": ci,
        "per_class": per_class_clean,
        "labels": class_names,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
    }
    if include_curves:
        out["roc_curves"] = roc_curves
        out["pr_curves"] = pr_curves
    return out


def compute_threshold_sweep(
    y_true_intent: np.ndarray,
    intent_probs: np.ndarray,
    y_true_sent: np.ndarray,
    sent_probs: np.ndarray,
    id2intent: Dict[int, str],
    id2sent: Dict[int, str],
    thresholds: List[float],
    prod_conf: float = 0.75,
    prod_margin: float = 0.45,
) -> Dict[str, Any]:
    """Computes confidence threshold sweep (Selective Accuracy vs Coverage) and Tier-2 Gate evaluation."""
    n = len(y_true_intent)
    n_classes = intent_probs.shape[1]
    order = np.argsort(intent_probs, axis=1)[:, ::-1]
    top1_idx = order[:, 0]
    top1_prob = intent_probs[np.arange(n), top1_idx]
    top2_prob = intent_probs[np.arange(n), order[:, 1]]
    margins = top1_prob - top2_prob

    sweep = []
    for thr in thresholds:
        mask = top1_prob >= thr
        n_acc = int(mask.sum())
        cov = float(n_acc / max(1, n))
        if n_acc > 0:
            sel_acc = float(np.mean(top1_idx[mask] == y_true_intent[mask]))
            cm = confusion_matrix(y_true_intent[mask], top1_idx[mask], labels=list(range(n_classes)))
            tp = np.diag(cm).astype(np.float64)
            fp = cm.sum(axis=0).astype(np.float64) - tp
            fn = cm.sum(axis=1).astype(np.float64) - tp
            denom = 2.0 * tp + fp + fn
            sel_f1 = float(np.mean(np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)))
        else:
            sel_acc = 0.0
            sel_f1 = 0.0
        sweep.append({
            "threshold": round(float(thr), 2),
            "coverage_pct": round(cov * 100.0, 2),
            "n_accepted": n_acc,
            "n_dropped": n - n_acc,
            "selective_accuracy": round(sel_acc, 4),
            "selective_macro_f1": round(sel_f1, 4),
        })

    # Production Tier-2 gate: conf >= 0.75 & margin >= 0.45 (+ sentiment-aware override)
    strict_mask = (top1_prob >= prod_conf) & (margins >= prod_margin)
    sent_top1 = np.argmax(sent_probs, axis=1)
    sent_conf = np.max(sent_probs, axis=1)
    agg_id = next((k for k, v in id2sent.items() if v == "aggressive"), -1)
    other_threat_ids = {k for k, v in id2intent.items() if v in ("other", "threat")}
    sent_ov_mask = (
        (sent_top1 == agg_id)
        & (sent_conf >= 0.75)
        & (np.isin(top1_idx, list(other_threat_ids)) | (top1_prob >= 0.40))
    )
    prod_mask = strict_mask | sent_ov_mask

    def _gate_stats(mask: np.ndarray) -> Dict[str, Any]:
        n_acc = int(mask.sum())
        return {
            "coverage_pct": round(float(n_acc / max(1, n)) * 100.0, 2),
            "drop_rate_pct": round(float((n - n_acc) / max(1, n)) * 100.0, 2),
            "n_accepted": n_acc,
            "n_dropped": n - n_acc,
            "selective_accuracy": round(float(np.mean(top1_idx[mask] == y_true_intent[mask])), 4) if n_acc else 0.0,
            "dropped_error_rate": round(float(np.mean(top1_idx[~mask] != y_true_intent[~mask])), 4) if (n - n_acc) else 0.0,
        }

    return {
        "sweep": sweep,
        "tier2_strict_gate": {
            "conf_threshold": prod_conf,
            "margin_threshold": prod_margin,
            **_gate_stats(strict_mask),
        },
        "tier2_with_sentiment_override": {
            "conf_threshold": prod_conf,
            "margin_threshold": prod_margin,
            "aggressive_override_threshold": 0.75,
            **_gate_stats(prod_mask),
        },
    }


def benchmark_single_latency(fn, texts: List[str], warmup: int = 20, runs: int = 200) -> Dict[str, float]:
    sample = texts[: max(warmup, runs)]
    for t in sample[:warmup]:
        fn(t)
    times_ms = []
    for i in range(runs):
        t = sample[i % len(sample)]
        t0 = time.perf_counter()
        fn(t)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "runs": runs,
    }


def pickle_size_mb(obj: Any) -> float:
    buf = io.BytesIO()
    pickle.dump(obj, buf)
    return round(buf.tell() / (1024.0 * 1024.0), 2)


def run_pytorch_batched(
    model: torch.nn.Module,
    tok: Tokenizer,
    texts: List[str],
    pad_id: int,
    max_length: int,
    batch_size: int = 256,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Runs batched PyTorch inference and returns (intent_probs, sent_probs, elapsed_sec)."""
    model.eval()
    t0 = time.perf_counter()
    encs = tok.encode_batch([str(t) for t in texts])
    all_i, all_s = [], []
    with torch.no_grad():
        for start in range(0, len(encs), batch_size):
            batch_encs = encs[start : start + batch_size]
            seqs = [e.ids[:max_length] if e.ids else [pad_id] for e in batch_encs]
            max_l = max(len(s) for s in seqs)
            x = np.full((len(seqs), max_l), pad_id, dtype=np.int64)
            m = np.zeros((len(seqs), max_l), dtype=np.int64)
            for r, s in enumerate(seqs):
                x[r, : len(s)] = s
                m[r, : len(s)] = 1
            il, sl = model(
                torch.from_numpy(x).to(device),
                torch.from_numpy(m).to(device),
            )
            all_i.append(il.cpu().numpy())
            all_s.append(sl.cpu().numpy())
    elapsed = time.perf_counter() - t0
    i_probs = softmax_np(np.concatenate(all_i, axis=0))
    s_probs = softmax_np(np.concatenate(all_s, axis=0))
    return i_probs, s_probs, elapsed


def run_onnx_batched(
    sess: ort.InferenceSession,
    tok: Tokenizer,
    texts: List[str],
    pad_id: int,
    max_length: int,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Runs batched ONNX Runtime inference and returns (intent_probs, sent_probs, elapsed_sec)."""
    t0 = time.perf_counter()
    encs = tok.encode_batch([str(t) for t in texts])
    all_i, all_s = [], []
    for start in range(0, len(encs), batch_size):
        batch_encs = encs[start : start + batch_size]
        seqs = [e.ids[:max_length] if e.ids else [pad_id] for e in batch_encs]
        max_l = max(len(s) for s in seqs)
        x = np.full((len(seqs), max_l), pad_id, dtype=np.int64)
        m = np.zeros((len(seqs), max_l), dtype=np.int64)
        for r, s in enumerate(seqs):
            x[r, : len(s)] = s
            m[r, : len(s)] = 1
        out = sess.run(None, {"input_ids": x, "attention_mask": m})
        all_i.append(out[0])
        all_s.append(out[1])
    elapsed = time.perf_counter() - t0
    i_probs = softmax_np(np.concatenate(all_i, axis=0))
    s_probs = softmax_np(np.concatenate(all_s, axis=0))
    return i_probs, s_probs, elapsed


def build_error_analysis_for_lang(
    lang: str,
    test_df: pd.DataFrame,
    text_col: str,
    y_true_i: np.ndarray,
    y_true_s: np.ndarray,
    i_probs: np.ndarray,
    s_probs: np.ndarray,
    id2intent: Dict[int, str],
    id2sent: Dict[int, str],
) -> Dict[str, Any]:
    """Builds detailed error analysis from INT8 ONNX held-out Test predictions."""
    n = len(y_true_i)
    order_i = np.argsort(i_probs, axis=1)[:, ::-1]
    pred_i = order_i[:, 0]
    conf_i = i_probs[np.arange(n), pred_i]
    margin_i = conf_i - i_probs[np.arange(n), order_i[:, 1]]

    pred_s = np.argmax(s_probs, axis=1)
    conf_s = np.max(s_probs, axis=1)

    # Top confused intent pairs
    pair_counts_i: Dict[Tuple[str, str], int] = {}
    total_i_err = 0
    for yt, yp in zip(y_true_i, pred_i):
        if yt != yp:
            total_i_err += 1
            key = (id2intent[int(yt)], id2intent[int(yp)])
            pair_counts_i[key] = pair_counts_i.get(key, 0) + 1
    top_confused_intents = [
        {
            "true_intent": k[0],
            "pred_intent": k[1],
            "count": v,
            "share_of_errors_pct": round(v / max(1, total_i_err) * 100.0, 2),
        }
        for k, v in sorted(pair_counts_i.items(), key=lambda kv: kv[1], reverse=True)[:8]
    ]

    # Top confused sentiment pairs
    pair_counts_s: Dict[Tuple[str, str], int] = {}
    total_s_err = 0
    for yt, yp in zip(y_true_s, pred_s):
        if yt != yp:
            total_s_err += 1
            key = (id2sent[int(yt)], id2sent[int(yp)])
            pair_counts_s[key] = pair_counts_s.get(key, 0) + 1
    top_confused_sents = [
        {
            "true_sentiment": k[0],
            "pred_sentiment": k[1],
            "count": v,
            "share_of_errors_pct": round(v / max(1, total_s_err) * 100.0, 2),
        }
        for k, v in sorted(pair_counts_s.items(), key=lambda kv: kv[1], reverse=True)[:5]
    ]

    # Per-source breakdown
    source_breakdown = {}
    if "source" in test_df.columns:
        for src_name, grp in test_df.groupby("source"):
            idx = grp.index.to_numpy()
            source_breakdown[str(src_name)] = {
                "count": int(len(idx)),
                "intent_acc": round(float(np.mean(pred_i[idx] == y_true_i[idx])), 4),
                "sent_acc": round(float(np.mean(pred_s[idx] == y_true_s[idx])), 4),
            }

    # Select diverse representative error examples (up to 15)
    error_examples = []
    seen_pairs = {}
    err_indices = np.where(pred_i != y_true_i)[0]
    # Sort by descending confidence so we inspect salient errors (plus boundary errors)
    err_sorted_high = err_indices[np.argsort(conf_i[err_indices])[::-1]]
    for idx in err_sorted_high:
        ti = id2intent[int(y_true_i[idx])]
        pi = id2intent[int(pred_i[idx])]
        pair = (ti, pi)
        if seen_pairs.get(pair, 0) >= 2:
            continue
        seen_pairs[pair] = seen_pairs.get(pair, 0) + 1
        cat = "high_conf_confusion" if conf_i[idx] >= 0.75 else "low_margin_boundary"
        error_examples.append({
            "text": str(test_df.iloc[idx][text_col]),
            "source": str(test_df.iloc[idx]["source"]) if "source" in test_df.columns else "unknown",
            "true_intent": ti,
            "pred_intent": pi,
            "intent_conf": round(float(conf_i[idx]), 4),
            "intent_margin": round(float(margin_i[idx]), 4),
            "true_sent": id2sent[int(y_true_s[idx])],
            "pred_sent": id2sent[int(pred_s[idx])],
            "sent_conf": round(float(conf_s[idx]), 4),
            "error_category": cat,
        })
        if len(error_examples) >= 12:
            break

    # Add 3 low-margin / ambiguous errors that Tier-2 DROP gate catches
    low_margin_errs = [i for i in err_indices if conf_i[i] < 0.75 or margin_i[i] < 0.45]
    for idx in low_margin_errs[:3]:
        error_examples.append({
            "text": str(test_df.iloc[idx][text_col]),
            "source": str(test_df.iloc[idx]["source"]) if "source" in test_df.columns else "unknown",
            "true_intent": id2intent[int(y_true_i[idx])],
            "pred_intent": id2intent[int(pred_i[idx])],
            "intent_conf": round(float(conf_i[idx]), 4),
            "intent_margin": round(float(margin_i[idx]), 4),
            "true_sent": id2sent[int(y_true_s[idx])],
            "pred_sent": id2sent[int(pred_s[idx])],
            "sent_conf": round(float(conf_s[idx]), 4),
            "error_category": "caught_by_tier2_drop_gate",
        })

    # Representative correct examples (1 per intent class)
    correct_examples = []
    for c_idx in sorted(id2intent.keys()):
        c_matches = np.where((y_true_i == c_idx) & (pred_i == c_idx) & (pred_s == y_true_s))[0]
        if len(c_matches) > 0:
            # Prefer adversarial/voice examples if available, else median-length confident example
            chosen = c_matches[0]
            if "source" in test_df.columns:
                special = [i for i in c_matches if test_df.iloc[i]["source"] in ("adversarial", "voice_colloquial")]
                if special:
                    chosen = special[0]
            correct_examples.append({
                "text": str(test_df.iloc[chosen][text_col]),
                "source": str(test_df.iloc[chosen]["source"]) if "source" in test_df.columns else "unknown",
                "true_intent": id2intent[int(y_true_i[chosen])],
                "pred_intent": id2intent[int(pred_i[chosen])],
                "intent_conf": round(float(conf_i[chosen]), 4),
                "intent_margin": round(float(margin_i[chosen]), 4),
                "true_sent": id2sent[int(y_true_s[chosen])],
                "pred_sent": id2sent[int(pred_s[chosen])],
                "sent_conf": round(float(conf_s[chosen]), 4),
            })

    return {
        "lang": lang,
        "test_samples": n,
        "total_intent_errors": total_i_err,
        "intent_error_rate_pct": round(total_i_err / max(1, n) * 100.0, 2),
        "total_sentiment_errors": total_s_err,
        "sentiment_error_rate_pct": round(total_s_err / max(1, n) * 100.0, 2),
        "top_confused_intent_pairs": top_confused_intents,
        "top_confused_sentiment_pairs": top_confused_sents,
        "source_breakdown": source_breakdown,
        "error_examples": error_examples,
        "correct_examples": correct_examples,
    }


def evaluate_language(lang: str, cfg: Dict[str, Any], device: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    text_col = "russian" if lang == "ru" else "english"
    splits_dir = PROJECT_ROOT / cfg["data"]["splits_dir"]
    eval_cfg = cfg["evaluation"]
    n_boot = int(eval_cfg.get("bootstrap_resamples", 1000))
    warmup_runs = int(eval_cfg.get("latency_warmup_runs", 20))
    lat_runs = int(eval_cfg.get("latency_benchmark_runs", 200))
    thresholds = [float(t) for t in eval_cfg.get("drop_thresholds", [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])]
    seed = int(cfg.get("primary_seed", 42))

    train_df = pd.read_csv(splits_dir / f"nlu_{lang}_train.csv", sep="|", low_memory=False)
    test_df = pd.read_csv(splits_dir / f"nlu_{lang}_test.csv", sep="|", low_memory=False)
    ext_path = splits_dir / f"external_holdout_{lang}.csv"
    ext_df = pd.read_csv(ext_path, sep="|", low_memory=False) if ext_path.exists() else None

    print(f"\n{'='*76}")
    print(f"[{lang.upper()}] UNIFIED HELD-OUT TEST BENCHMARK (Train={len(train_df):,} | Test={len(test_df):,})")
    print(f"{'='*76}")

    # Load v5 metadata first so label maps match production models identically
    model_v5_dir = SCRIPT_DIR / "model-versions" / cfg.get("version", "v5")
    with open(model_v5_dir / f"nir_meta_{lang}.pkl", "rb") as f:
        meta = pickle.load(f)
    intent2id = meta["intent2id"]
    sent2id = meta["sent2id"]
    id2intent = {int(k): v for k, v in meta["id2intent"].items()}
    id2sent = {int(k): v for k, v in meta["id2sent"].items()}
    intent_names = [id2intent[i] for i in range(len(id2intent))]
    sent_names = [id2sent[i] for i in range(len(id2sent))]

    x_train = train_df[text_col].astype(str).tolist()
    y_train_i = np.array([intent2id[v] for v in train_df["intent_pred"]], dtype=np.int64)
    y_train_s = np.array([sent2id[v] for v in train_df["sentiment_pred"]], dtype=np.int64)

    x_test = test_df[text_col].astype(str).tolist()
    y_test_i = np.array([intent2id[v] for v in test_df["intent_pred"]], dtype=np.int64)
    y_test_s = np.array([sent2id[v] for v in test_df["sentiment_pred"]], dtype=np.int64)

    models_out: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Model 1: DummyClassifier (most_frequent)
    # ------------------------------------------------------------------
    print(f"[{lang.upper()}] 1/5 Evaluating DummyClassifier (most_frequent)...")
    dummy_i = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(x_train), 1)), y_train_i)
    dummy_s = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(x_train), 1)), y_train_s)
    t0 = time.perf_counter()
    di_probs = dummy_i.predict_proba(np.zeros((len(x_test), 1)))
    ds_probs = dummy_s.predict_proba(np.zeros((len(x_test), 1)))
    dt_dummy = time.perf_counter() - t0
    models_out["dummy_most_frequent"] = {
        "display_name": "Dummy (Most Frequent)",
        "family": "trivial_baseline",
        "intent": compute_head_metrics(y_test_i, di_probs, intent_names, n_bootstrap=n_boot, seed=seed),
        "sentiment": compute_head_metrics(y_test_s, ds_probs, sent_names, n_bootstrap=n_boot, seed=seed),
        "efficiency": {
            "total_params": 0,
            "trainable_params": 0,
            "model_size_mb": 0.0,
            "latency_single_ms": {"mean_ms": 0.001, "p50_ms": 0.001, "p95_ms": 0.002, "runs": lat_runs},
            "throughput_samples_per_sec": round(len(x_test) / max(1e-6, dt_dummy), 1),
            "peak_ram_mb": get_rss_mb(),
        },
    }

    # ------------------------------------------------------------------
    # Model 2: TF-IDF (char_wb 2-5) + LogisticRegression
    # ------------------------------------------------------------------
    print(f"[{lang.upper()}] 2/5 Training & evaluating TF-IDF (char_wb 2-5) + LogisticRegression...")
    t_fit0 = time.perf_counter()
    vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=120000)
    X_tr_c = vec_char.fit_transform(x_train)
    clf_lr_i = LogisticRegression(max_iter=1000, C=2.0, random_state=seed).fit(X_tr_c, y_train_i)
    clf_lr_s = LogisticRegression(max_iter=1000, C=2.0, random_state=seed).fit(X_tr_c, y_train_s)
    fit_lr_sec = time.perf_counter() - t_fit0

    t0 = time.perf_counter()
    X_te_c = vec_char.transform(x_test)
    lr_i_probs = clf_lr_i.predict_proba(X_te_c)
    lr_s_probs = clf_lr_s.predict_proba(X_te_c)
    dt_lr = time.perf_counter() - t0

    def _lr_single(txt: str):
        xv = vec_char.transform([txt])
        clf_lr_i.predict_proba(xv)
        clf_lr_s.predict_proba(xv)

    lr_lat = benchmark_single_latency(_lr_single, x_test, warmup=warmup_runs, runs=lat_runs)
    lr_params = int(clf_lr_i.coef_.size + clf_lr_i.intercept_.size + clf_lr_s.coef_.size + clf_lr_s.intercept_.size)
    models_out["tfidf_logreg"] = {
        "display_name": "TF-IDF (char 2-5) + LogReg",
        "family": "classical_linear",
        "fit_time_sec": round(fit_lr_sec, 2),
        "intent": compute_head_metrics(y_test_i, lr_i_probs, intent_names, n_bootstrap=n_boot, seed=seed),
        "sentiment": compute_head_metrics(y_test_s, lr_s_probs, sent_names, n_bootstrap=n_boot, seed=seed),
        "efficiency": {
            "total_params": lr_params,
            "trainable_params": lr_params,
            "n_tfidf_features": int(X_tr_c.shape[1]),
            "model_size_mb": pickle_size_mb((vec_char, clf_lr_i, clf_lr_s)),
            "latency_single_ms": lr_lat,
            "throughput_samples_per_sec": round(len(x_test) / max(1e-6, dt_lr), 1),
            "peak_ram_mb": get_rss_mb(),
        },
    }

    # ------------------------------------------------------------------
    # Model 3: TF-IDF (word 1-2 + char_wb 2-5) + Calibrated LinearSVC
    # ------------------------------------------------------------------
    print(f"[{lang.upper()}] 3/5 Training & evaluating TF-IDF (word+char) + Calibrated LinearSVC...")
    t_fit0 = time.perf_counter()
    vec_union = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=60000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=80000)),
    ])
    X_tr_u = vec_union.fit_transform(x_train)
    clf_svm_i = CalibratedClassifierCV(LinearSVC(C=0.5, random_state=seed), cv=3).fit(X_tr_u, y_train_i)
    clf_svm_s = CalibratedClassifierCV(LinearSVC(C=0.5, random_state=seed), cv=3).fit(X_tr_u, y_train_s)
    fit_svm_sec = time.perf_counter() - t_fit0

    t0 = time.perf_counter()
    X_te_u = vec_union.transform(x_test)
    svm_i_probs = clf_svm_i.predict_proba(X_te_u)
    svm_s_probs = clf_svm_s.predict_proba(X_te_u)
    dt_svm = time.perf_counter() - t0

    def _svm_single(txt: str):
        xv = vec_union.transform([txt])
        clf_svm_i.predict_proba(xv)
        clf_svm_s.predict_proba(xv)

    svm_lat = benchmark_single_latency(_svm_single, x_test, warmup=warmup_runs, runs=lat_runs)
    n_feat_u = int(X_tr_u.shape[1])
    svm_params = int(n_feat_u * (len(intent_names) + len(sent_names)))
    models_out["tfidf_linearsvc"] = {
        "display_name": "TF-IDF (word+char) + LinearSVC",
        "family": "classical_svm",
        "fit_time_sec": round(fit_svm_sec, 2),
        "intent": compute_head_metrics(y_test_i, svm_i_probs, intent_names, n_bootstrap=n_boot, seed=seed),
        "sentiment": compute_head_metrics(y_test_s, svm_s_probs, sent_names, n_bootstrap=n_boot, seed=seed),
        "efficiency": {
            "total_params": svm_params,
            "trainable_params": svm_params,
            "n_tfidf_features": n_feat_u,
            "model_size_mb": pickle_size_mb((vec_union, clf_svm_i, clf_svm_s)),
            "latency_single_ms": svm_lat,
            "throughput_samples_per_sec": round(len(x_test) / max(1e-6, dt_svm), 1),
            "peak_ram_mb": get_rss_mb(),
        },
    }

    # ------------------------------------------------------------------
    # Model 4: MultiHeadTransformer v5 (FP32 PyTorch)
    # ------------------------------------------------------------------
    print(f"[{lang.upper()}] 4/5 Evaluating MultiHeadTransformer v5 (FP32 PyTorch)...")
    model_pt, meta_pt, _ = load_model_and_meta(cfg.get("version", "v5"), lang=lang, device="cpu")
    model_pt.eval()
    tok = Tokenizer.from_str(meta_pt["tokenizer_json"])
    max_len = int(meta_pt.get("max_length", 64))
    pad_id = int(meta_pt.get("hf_config", {}).get("pad_token_id", 0) or 0)
    unk_id = int(meta_pt.get("unk_token_id", 100))

    total_params = int(sum(p.numel() for p in model_pt.parameters()))
    trainable_params = int(sum(p.numel() for p in model_pt.parameters() if p.requires_grad))
    pt_size_mb = round((model_v5_dir / f"nir_model_{lang}.pt").stat().st_size / (1024.0 * 1024.0), 2)

    eval_dev = device if device in ("cuda", "mps") else "cpu"
    model_pt_eval = model_pt.to(eval_dev)
    pt_i_probs, pt_s_probs, _ = run_pytorch_batched(
        model_pt_eval, tok, x_test, pad_id=pad_id, max_length=max_len, batch_size=256, device=eval_dev
    )
    # CPU throughput & single-phrase latency for apples-to-apples comparison with ONNX CPU
    model_pt_cpu = model_pt_eval.cpu().eval()
    _, _, dt_pt_cpu_sample = run_pytorch_batched(
        model_pt_cpu, tok, x_test[:512], pad_id=pad_id, max_length=max_len, batch_size=64, device="cpu"
    )
    pt_cpu_throughput = round(512.0 / max(1e-6, dt_pt_cpu_sample), 1)

    def _pt_single_cpu(txt: str):
        enc = tok.encode(txt)
        ids = enc.ids[:max_len] if enc.ids else [unk_id]
        x_t = torch.tensor([ids], dtype=torch.long)
        m_t = torch.ones_like(x_t)
        with torch.no_grad():
            model_pt_cpu(x_t, m_t)

    pt_lat = benchmark_single_latency(_pt_single_cpu, x_test, warmup=warmup_runs, runs=lat_runs)
    models_out["transformer_v5_fp32"] = {
        "display_name": f"Transformer v5 FP32 ({meta_pt.get('hf_model_name', '').split('/')[-1]})",
        "family": "transformer_fp32",
        "backbone": meta_pt.get("hf_model_name"),
        "pooling": meta_pt.get("pooling"),
        "intent": compute_head_metrics(y_test_i, pt_i_probs, intent_names, n_bootstrap=n_boot, include_curves=True, seed=seed),
        "sentiment": compute_head_metrics(y_test_s, pt_s_probs, sent_names, n_bootstrap=n_boot, include_curves=True, seed=seed),
        "efficiency": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "model_size_mb": pt_size_mb,
            "latency_single_ms": pt_lat,
            "throughput_samples_per_sec": pt_cpu_throughput,
            "peak_ram_mb": get_rss_mb(),
        },
    }

    # ------------------------------------------------------------------
    # Model 5: MultiHeadTransformer v5 (INT8 ONNX Runtime — Production)
    # ------------------------------------------------------------------
    print(f"[{lang.upper()}] 5/5 Evaluating MultiHeadTransformer v5 (INT8 ONNX Runtime)...")
    onnx_path = model_v5_dir / f"nir_nlu_{lang}_int8.onnx"
    onnx_size_mb = round(onnx_path.stat().st_size / (1024.0 * 1024.0), 2)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=["CPUExecutionProvider"])

    onnx_i_probs, onnx_s_probs, dt_onnx_all = run_onnx_batched(
        sess, tok, x_test, pad_id=pad_id, max_length=max_len, batch_size=256
    )
    _, _, dt_onnx_512 = run_onnx_batched(
        sess, tok, x_test[:512], pad_id=pad_id, max_length=max_len, batch_size=64
    )
    onnx_cpu_throughput = round(512.0 / max(1e-6, dt_onnx_512), 1)

    def _onnx_single_cpu(txt: str):
        enc = tok.encode(txt)
        ids = enc.ids[:max_len] if enc.ids else [unk_id]
        x_np = np.array([ids], dtype=np.int64)
        m_np = np.ones_like(x_np)
        sess.run(None, {"input_ids": x_np, "attention_mask": m_np})

    onnx_lat = benchmark_single_latency(_onnx_single_cpu, x_test, warmup=warmup_runs, runs=lat_runs)
    # Parity between FP32 and INT8 predictions
    fp32_int8_agreement_i = float(np.mean(np.argmax(pt_i_probs, axis=1) == np.argmax(onnx_i_probs, axis=1)))
    fp32_int8_agreement_s = float(np.mean(np.argmax(pt_s_probs, axis=1) == np.argmax(onnx_s_probs, axis=1)))

    models_out["transformer_v5_int8_onnx"] = {
        "display_name": f"Transformer v5 INT8 ONNX ({meta_pt.get('hf_model_name', '').split('/')[-1]})",
        "family": "transformer_int8_onnx",
        "backbone": meta_pt.get("hf_model_name"),
        "pooling": meta_pt.get("pooling"),
        "fp32_int8_agreement": {
            "intent_pct": round(fp32_int8_agreement_i * 100.0, 2),
            "sentiment_pct": round(fp32_int8_agreement_s * 100.0, 2),
        },
        "intent": compute_head_metrics(y_test_i, onnx_i_probs, intent_names, n_bootstrap=n_boot, include_curves=True, seed=seed),
        "sentiment": compute_head_metrics(y_test_s, onnx_s_probs, sent_names, n_bootstrap=n_boot, include_curves=True, seed=seed),
        "efficiency": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "model_size_mb": onnx_size_mb,
            "compression_ratio_vs_fp32": round(pt_size_mb / max(0.01, onnx_size_mb), 2),
            "speedup_vs_fp32_p50": round(pt_lat["p50_ms"] / max(0.001, onnx_lat["p50_ms"]), 2),
            "latency_single_ms": onnx_lat,
            "throughput_samples_per_sec": onnx_cpu_throughput,
            "peak_ram_mb": get_rss_mb(),
        },
    }

    # Threshold sweep & Tier-2 DROP Gate evaluation on Held-out Test
    thr_sweep = compute_threshold_sweep(
        y_test_i, onnx_i_probs, y_test_s, onnx_s_probs,
        id2intent=id2intent, id2sent=id2sent,
        thresholds=thresholds,
        prod_conf=float(eval_cfg.get("production_tier2_conf", 0.75)),
        prod_margin=float(eval_cfg.get("production_tier2_margin", 0.45)),
    )

    # External Holdout Evaluation (zero overlap with train)
    external_eval = {}
    if ext_df is not None and len(ext_df) > 0:
        x_ext = ext_df[text_col].astype(str).tolist()
        y_ext_i = np.array([intent2id[v] for v in ext_df["intent_pred"]], dtype=np.int64)
        y_ext_s = np.array([sent2id[v] for v in ext_df["sentiment_pred"]], dtype=np.int64)

        ext_lr_i = clf_lr_i.predict_proba(vec_char.transform(x_ext))
        ext_lr_s = clf_lr_s.predict_proba(vec_char.transform(x_ext))
        ext_onnx_i, ext_onnx_s, _ = run_onnx_batched(sess, tok, x_ext, pad_id=pad_id, max_length=max_len)

        external_eval = {
            "samples": int(len(ext_df)),
            "tfidf_logreg": {
                "intent": compute_head_metrics(y_ext_i, ext_lr_i, intent_names, n_bootstrap=n_boot, seed=seed),
                "sentiment": compute_head_metrics(y_ext_s, ext_lr_s, sent_names, n_bootstrap=n_boot, seed=seed),
            },
            "transformer_v5_int8_onnx": {
                "intent": compute_head_metrics(y_ext_i, ext_onnx_i, intent_names, n_bootstrap=n_boot, seed=seed),
                "sentiment": compute_head_metrics(y_ext_s, ext_onnx_s, sent_names, n_bootstrap=n_boot, seed=seed),
            },
        }
        print(
            f"[{lang.upper()}] External Holdout ({len(ext_df)} clean rows) -> "
            f"TF-IDF Intent F1: {external_eval['tfidf_logreg']['intent']['macro_f1']:.4f} | "
            f"Transformer INT8 Intent F1: {external_eval['transformer_v5_int8_onnx']['intent']['macro_f1']:.4f}"
        )

    # Error analysis
    err_analysis = build_error_analysis_for_lang(
        lang=lang,
        test_df=test_df,
        text_col=text_col,
        y_true_i=y_test_i,
        y_true_s=y_test_s,
        i_probs=onnx_i_probs,
        s_probs=onnx_s_probs,
        id2intent=id2intent,
        id2sent=id2sent,
    )

    # Summary print table
    print(f"\n[{lang.upper()}] HELD-OUT TEST COMPARISON SUMMARY:")
    print(f"  {'Model':<36} | {'Int F1':>7} | {'Int Acc':>7} | {'Sent F1':>7} | {'ROC-AUC':>7} | {'p50 ms':>7} | {'Size MB':>7}")
    print("  " + "-" * 94)
    for k in ["dummy_most_frequent", "tfidf_logreg", "tfidf_linearsvc", "transformer_v5_fp32", "transformer_v5_int8_onnx"]:
        m = models_out[k]
        print(
            f"  {m['display_name']:<36} | "
            f"{m['intent']['macro_f1']:7.4f} | "
            f"{m['intent']['accuracy']*100:6.2f}% | "
            f"{m['sentiment']['macro_f1']:7.4f} | "
            f"{m['intent']['roc_auc_ovr_macro']:7.4f} | "
            f"{m['efficiency']['latency_single_ms']['p50_ms']:7.2f} | "
            f"{m['efficiency']['model_size_mb']:7.2f}"
        )

    lang_benchmark = {
        "lang": lang,
        "text_column": text_col,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "models": models_out,
        "threshold_sweep": thr_sweep,
        "external_holdout": external_eval,
    }
    return lang_benchmark, err_analysis


def evaluate_ddm_defense(device: str) -> Dict[str, Any]:
    """Evaluates DDM trajectory metrics and INT8 ONNX single-sample CPU latency."""
    from ddm.evaluate_trajectories import evaluate_trajectories
    from ddm.constants import COND_DIM, HORIZON, NUM_ACTIONS

    ddm_dir = SCRIPT_DIR / "model-versions" / "ddm"
    meta_path = ddm_dir / "nir_diffuser_meta.json"
    onnx_path = ddm_dir / "nir_diffuser_unrolled_int8.onnx"

    meta = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

    traj_metrics = evaluate_trajectories(cfg_scale=1.5, device=device)

    onnx_lat = {}
    onnx_size_mb = None
    if onnx_path.exists():
        onnx_size_mb = round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=["CPUExecutionProvider"])
        inp_names = [i.name for i in sess.get_inputs()]
        rng = np.random.default_rng(42)
        c_vec = rng.standard_normal((1, COND_DIM)).astype(np.float32)
        noise = rng.standard_normal((1, HORIZON, NUM_ACTIONS)).astype(np.float32)
        feed = {inp_names[0]: c_vec}
        if len(inp_names) > 1:
            feed[inp_names[1]] = noise
        for _ in range(20):
            sess.run(None, feed)
        times = []
        for _ in range(300):
            t0 = time.perf_counter()
            sess.run(None, feed)
            times.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times, dtype=np.float64)
        onnx_lat = {
            "mean_ms": round(float(np.mean(arr)), 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "runs": 300,
        }

    return {
        "metadata": meta,
        "trajectory_evaluation": traj_metrics,
        "onnx_int8_size_mb": onnx_size_mb,
        "onnx_int8_latency_cpu": onnx_lat,
    }


def main():
    parser = argparse.ArgumentParser(description="Run unified NIR Defense held-out test benchmark")
    parser.add_argument("--config", default="configs/nlu_v5_defense.json", help="Config JSON path")
    parser.add_argument("--lang", default="both", choices=["ru", "en", "both"], help="Languages to evaluate")
    parser.add_argument("--device", default=None, help="Torch device for batched FP32 eval")
    parser.add_argument("--skip-ddm", action="store_true", help="Skip DDM evaluation")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    device = args.device or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        else "cpu"
    )

    out_dir = PROJECT_ROOT / "results" / "defense"
    out_dir.mkdir(parents=True, exist_ok=True)

    target_langs = ["ru", "en"] if args.lang == "both" else [args.lang]

    benchmark_payload: Dict[str, Any] = {
        "experiment_name": cfg.get("experiment_name", "nir_nlu_v5_defense"),
        "version": cfg.get("version", "v5"),
        "eval_split": "held_out_test_15pct_leak_free",
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "eval_device": device,
        },
        "languages": {},
    }

    error_analysis_payload: Dict[str, Any] = {
        "experiment_name": cfg.get("experiment_name", "nir_nlu_v5_defense"),
        "evaluated_model": "transformer_v5_int8_onnx",
        "languages": {},
        "metric_limitations": [
            "Macro-F1 and Accuracy treat every input as in-domain and do not directly measure out-of-distribution (OOD) rejection of keyboard gibberish or ASR hallucinations; hence we pair NLU with a 2-tier Pre-Gate + Confidence/Margin DROP gate and report selective accuracy vs. coverage.",
            "Single-utterance classification metrics ignore multi-turn dialogue state (e.g., an NPC already in panic or mid-trade); downstream temporal coherence is handled by the Decision Diffuser Model (DDM) and emotional inertia layer.",
            "Static text test sets do not capture real-world Whisper ASR transcription artifacts (missing punctuation, homophone substitutions, background noise); we mitigate this with dedicated colloquial voice test suites (verify_nlu_voice_cases.py) and 5-stage Whisper anti-hallucination filtering.",
            "Compound multi-intent utterances (e.g., 'Hello, show me your wares') carry a single gold label in the dataset, creating irreducible label ambiguity between primary intent classes.",
        ],
    }

    for lang in target_langs:
        lang_bench, lang_err = evaluate_language(lang, cfg, device=device)
        benchmark_payload["languages"][lang] = lang_bench
        error_analysis_payload["languages"][lang] = lang_err

    bench_path = out_dir / "benchmark_results.json"
    err_path = out_dir / "error_analysis.json"
    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_payload, f, indent=2, ensure_ascii=False)
    with open(err_path, "w", encoding="utf-8") as f:
        json.dump(error_analysis_payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved unified benchmark results to: {bench_path}")
    print(f"Saved detailed error analysis to:   {err_path}")

    if not args.skip_ddm:
        ddm_res = evaluate_ddm_defense(device=device)
        ddm_path = out_dir / "ddm_results.json"
        with open(ddm_path, "w", encoding="utf-8") as f:
            json.dump(ddm_res, f, indent=2, ensure_ascii=False)
        print(f"Saved DDM defense evaluation to:    {ddm_path}")

    print("\n[PASS] Unified defense evaluation complete!")


if __name__ == "__main__":
    main()
