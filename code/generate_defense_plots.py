#!/usr/bin/env python3
"""
NIR Defense — Publication-Quality Plot Generator (300 DPI, English Labels).

Reads verified JSON artifacts from:
  - results/defense/splits_summary.json
  - code/versions/results_v5.json
  - results/defense/benchmark_results.json
  - results/defense/ddm_results.json
  - code/model-versions/ddm/nir_diffuser_meta.json

Generates up to 12 figures in results/plots/:
  01_class_distribution.png
  02_learning_curves_ru.png
  03_learning_curves_en.png
  04_baseline_comparison.png
  05_confusion_matrix_ru.png
  06_confusion_matrix_en.png
  07_roc_pr_curves_ru.png
  08_roc_pr_curves_en.png
  09_per_class_f1_comparison.png
  10_efficiency_fp32_vs_int8.png
  11_confidence_threshold_sweep.png
  12_ddm_convergence.png

CLI Usage:
  python code/generate_defense_plots.py
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# Clean academic styling
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#cccccc",
})

PALETTE = ["#2b5c8f", "#e07a5f", "#3d9970", "#7b5ea7", "#d9a036", "#c0392b", "#16a085", "#5d6d7e"]


def load_json_optional(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_01_class_distribution(splits: Dict[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    langs = [("ru", "Russian (RU)"), ("en", "English (EN)")]
    split_keys = [
        ("train_balanced", "Train (Balanced)"),
        ("val", "Validation (Clean)"),
        ("test", "Held-Out Test (Clean)"),
    ]

    for row_idx, (lang, lang_title) in enumerate(langs):
        ld = splits["languages"][lang]

        # Intent panel
        ax_i = axes[row_idx, 0]
        intents = sorted(ld["test"]["intent"].keys(), key=lambda c: ld["test"]["intent"][c], reverse=True)
        x = np.arange(len(intents))
        width = 0.26
        for s_idx, (sk, s_label) in enumerate(split_keys):
            total = max(1, ld[sk]["rows"])
            pcts = [ld[sk]["intent"].get(c, 0) / total * 100.0 for c in intents]
            bars = ax_i.bar(x + (s_idx - 1) * width, pcts, width, label=f"{s_label} (n={total:,})", color=PALETTE[s_idx])
            if s_idx == 2:
                for bar, val in zip(bars, pcts):
                    ax_i.text(
                        bar.get_x() + bar.get_width() / 2.0, val + 0.8,
                        f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#333333"
                    )
        ax_i.set_title(f"{lang_title} — Intent Class Distribution (8 Classes)")
        ax_i.set_ylabel("Share of Split (%)")
        ax_i.set_xticks(x)
        ax_i.set_xticklabels(intents, rotation=25, ha="right")
        ax_i.set_ylim(0, max(78, ax_i.get_ylim()[1] + 6))
        ax_i.legend(loc="upper right", fontsize=8.5)

        # Sentiment panel
        ax_s = axes[row_idx, 1]
        sents = ["neutral", "friendly", "aggressive"]
        x_s = np.arange(len(sents))
        for s_idx, (sk, s_label) in enumerate(split_keys):
            total = max(1, ld[sk]["rows"])
            pcts = [ld[sk]["sentiment"].get(c, 0) / total * 100.0 for c in sents]
            bars = ax_s.bar(x_s + (s_idx - 1) * width, pcts, width, label=f"{s_label} (n={total:,})", color=PALETTE[s_idx])
            for bar, val in zip(bars, pcts):
                ax_s.text(
                    bar.get_x() + bar.get_width() / 2.0, val + 0.9,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=8, color="#333333"
                )
        ax_s.set_title(f"{lang_title} — Sentiment Class Distribution (3 Classes)")
        ax_s.set_ylabel("Share of Split (%)")
        ax_s.set_xticks(x_s)
        ax_s.set_xticklabels(sents)
        ax_s.set_ylim(0, 88)
        ax_s.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "NIR v5 Leak-Free 3-Way Dataset Splits (70% / 15% / 15% — 0.00% Cross-Split Overlap)",
        fontsize=14, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    out_path = out_dir / "01_class_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_learning_curves(results_v5: Dict[str, Any], lang: str, out_dir: Path) -> Optional[Path]:
    ld = results_v5.get(lang)
    if not ld or not ld.get("grid") or "val_loss" not in ld["grid"][0]:
        return None

    grid = ld["grid"]
    epochs = [r["epoch"] for r in grid]
    tr_loss = [r["train_loss"] for r in grid]
    va_loss = [r["val_loss"] for r in grid]
    tr_i_loss = [r.get("train_intent_loss") for r in grid]
    va_i_loss = [r.get("val_intent_loss") for r in grid]
    int_f1 = [r["intent_f1"] for r in grid]
    sent_f1 = [r["sent_f1"] for r in grid]
    int_acc = [r["intent_acc"] for r in grid]
    sel_score = [r.get("val_selection_score", 0.65 * r["intent_f1"] + 0.35 * r["sent_f1"]) for r in grid]
    best_ep = ld.get("best_epoch", epochs[int(np.argmax(sel_score))])
    backbone = ld.get("backbone", "")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: Loss curves
    ax1.plot(epochs, tr_loss, marker="o", linewidth=2.2, color=PALETTE[0], label="Train Total Focal Loss")
    ax1.plot(epochs, va_loss, marker="s", linewidth=2.2, color=PALETTE[1], label="Val Total Focal Loss")
    if all(v is not None for v in tr_i_loss):
        ax1.plot(epochs, tr_i_loss, linestyle="--", linewidth=1.4, color=PALETTE[0], alpha=0.65, label="Train Intent Loss")
        ax1.plot(epochs, va_i_loss, linestyle="--", linewidth=1.4, color=PALETTE[1], alpha=0.65, label="Val Intent Loss")
    ax1.axvline(best_ep, color="#2ecc71", linestyle=":", linewidth=2.0, label=f"Selected Checkpoint (Epoch {best_ep})")
    ax1.set_title(f"{lang.upper()} ({backbone}) — Training vs. Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Multi-Task Focal Loss")
    ax1.set_xticks(epochs)
    ax1.legend(loc="upper right", fontsize=9)

    # Right: Validation metrics
    ax2.plot(epochs, int_f1, marker="o", linewidth=2.2, color=PALETTE[0], label="Val Intent Macro-F1")
    ax2.plot(epochs, sent_f1, marker="^", linewidth=2.2, color=PALETTE[2], label="Val Sentiment Macro-F1")
    ax2.plot(epochs, int_acc, marker="s", linewidth=1.8, linestyle="--", color=PALETTE[3], label="Val Intent Accuracy")
    ax2.plot(epochs, sel_score, marker="D", linewidth=2.0, color=PALETTE[4], label="Selection Score (0.65·Int + 0.35·Sent)")
    ax2.axvline(best_ep, color="#2ecc71", linestyle=":", linewidth=2.0, label=f"Best Epoch ({best_ep})")
    ax2.set_title(f"{lang.upper()} ({backbone}) — Validation Metrics Across Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_xticks(epochs)
    y_min = max(0.0, min(int_f1 + sent_f1) - 0.05)
    ax2.set_ylim(y_min, 1.0)
    ax2.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    fname = "02_learning_curves_ru.png" if lang == "ru" else "03_learning_curves_en.png"
    out_path = out_dir / fname
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_04_baseline_comparison(bench: Dict[str, Any], out_dir: Path) -> Optional[Path]:
    langs = [l for l in ("ru", "en") if l in bench.get("languages", {})]
    if not langs:
        return None

    model_order = [
        ("dummy_most_frequent", "Dummy\n(Majority)"),
        ("tfidf_logreg", "TF-IDF (char)\n+ LogReg"),
        ("tfidf_linearsvc", "TF-IDF (w+c)\n+ LinearSVC"),
        ("transformer_v5_fp32", "Transformer v5\n(FP32 PyTorch)"),
        ("transformer_v5_int8_onnx", "Transformer v5\n(INT8 ONNX)"),
    ]

    fig, axes = plt.subplots(1, len(langs), figsize=(7.5 * len(langs), 5.6), sharey=True)
    if len(langs) == 1:
        axes = [axes]

    for ax, lang in zip(axes, langs):
        m_dict = bench["languages"][lang]["models"]
        labels = [disp for k, disp in model_order if k in m_dict]
        keys = [k for k, _ in model_order if k in m_dict]
        x = np.arange(len(keys))
        w = 0.36

        int_f1 = [m_dict[k]["intent"]["macro_f1"] for k in keys]
        int_err_lo = [max(0.0, m_dict[k]["intent"]["macro_f1"] - m_dict[k]["intent"]["bootstrap_95_ci"]["macro_f1_ci"][0]) for k in keys]
        int_err_hi = [max(0.0, m_dict[k]["intent"]["bootstrap_95_ci"]["macro_f1_ci"][1] - m_dict[k]["intent"]["macro_f1"]) for k in keys]

        sent_f1 = [m_dict[k]["sentiment"]["macro_f1"] for k in keys]
        sent_err_lo = [max(0.0, m_dict[k]["sentiment"]["macro_f1"] - m_dict[k]["sentiment"]["bootstrap_95_ci"]["macro_f1_ci"][0]) for k in keys]
        sent_err_hi = [max(0.0, m_dict[k]["sentiment"]["bootstrap_95_ci"]["macro_f1_ci"][1] - m_dict[k]["sentiment"]["macro_f1"]) for k in keys]

        b1 = ax.bar(x - w / 2, int_f1, w, yerr=[int_err_lo, int_err_hi], capsize=3, color=PALETTE[0], label="Intent Macro-F1 (8 classes)")
        b2 = ax.bar(x + w / 2, sent_f1, w, yerr=[sent_err_lo, sent_err_hi], capsize=3, color=PALETTE[2], label="Sentiment Macro-F1 (3 classes)")

        for bar, val in zip(b1, int_f1):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        for bar, val in zip(b2, sent_f1):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5)

        n_test = bench["languages"][lang]["test_rows"]
        ax.set_title(f"{lang.upper()} Held-Out Test Benchmark (n={n_test:,}, 95% Bootstrap CI)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("Macro-F1 Score (Held-Out Test)")

    plt.tight_layout()
    out_path = out_dir / "04_baseline_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_confusion_matrix_for_lang(bench: Dict[str, Any], lang: str, out_dir: Path) -> Optional[Path]:
    ld = bench.get("languages", {}).get(lang)
    if not ld or "transformer_v5_int8_onnx" not in ld["models"]:
        return None

    m = ld["models"]["transformer_v5_int8_onnx"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.8, 1.0]})

    for ax, head_key, title in [
        (ax1, "intent", f"{lang.upper()} Intent Confusion Matrix (8 Classes, Row-Normalized)"),
        (ax2, "sentiment", f"{lang.upper()} Sentiment Confusion Matrix (3 Classes)"),
    ]:
        hd = m[head_key]
        labels = hd["labels"]
        cm_raw = np.array(hd["confusion_matrix"])
        cm_norm = np.array(hd["confusion_matrix_normalized"])
        annot = np.empty_like(cm_raw, dtype=object)
        for i in range(cm_raw.shape[0]):
            for j in range(cm_raw.shape[1]):
                annot[i, j] = f"{cm_norm[i, j]*100:.1f}%\n({cm_raw[i, j]})"
        sns.heatmap(
            cm_norm * 100.0,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={"label": "Recall (%)"},
            ax=ax,
            annot_kws={"size": 8.5 if head_key == "intent" else 10},
        )
        ax.set_title(title)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.tight_layout()
    fname = "05_confusion_matrix_ru.png" if lang == "ru" else "06_confusion_matrix_en.png"
    out_path = out_dir / fname
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_roc_pr_for_lang(bench: Dict[str, Any], lang: str, out_dir: Path) -> Optional[Path]:
    ld = bench.get("languages", {}).get(lang)
    if not ld or "transformer_v5_int8_onnx" not in ld["models"]:
        return None
    hd = ld["models"]["transformer_v5_int8_onnx"]["intent"]
    if "roc_curves" not in hd or "pr_curves" not in hd:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    labels = hd["labels"]

    for idx, cls_name in enumerate(labels):
        c = PALETTE[idx % len(PALETTE)]
        rc = hd["roc_curves"].get(cls_name)
        if rc:
            ax1.plot(rc["fpr"], rc["tpr"], linewidth=1.9, color=c, label=f"{cls_name} (AUC = {rc['auc']:.4f})")
        pc = hd["pr_curves"].get(cls_name)
        if pc:
            ax2.plot(pc["recall"], pc["precision"], linewidth=1.9, color=c, label=f"{cls_name} (AP = {pc['ap']:.4f})")

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.45, linewidth=1.2, label="Random (AUC = 0.50)")
    ax1.set_title(f"{lang.upper()} One-vs-Rest ROC Curves (Macro AUC = {hd['roc_auc_ovr_macro']:.4f})")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.set_title(f"{lang.upper()} One-vs-Rest Precision-Recall Curves (Macro AP = {hd['pr_auc_ovr_macro']:.4f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_xlim(0, 1.02)
    ax2.set_ylim(0, 1.04)
    ax2.legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    fname = "07_roc_pr_curves_ru.png" if lang == "ru" else "08_roc_pr_curves_en.png"
    out_path = out_dir / fname
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_09_per_class_f1(bench: Dict[str, Any], out_dir: Path) -> Optional[Path]:
    langs = [l for l in ("ru", "en") if l in bench.get("languages", {})]
    if not langs:
        return None

    fig, axes = plt.subplots(1, len(langs), figsize=(7.6 * len(langs), 5.6), sharey=True)
    if len(langs) == 1:
        axes = [axes]

    comp_models = [
        ("tfidf_logreg", "TF-IDF + LogReg", PALETTE[1]),
        ("tfidf_linearsvc", "TF-IDF + LinearSVC", PALETTE[4]),
        ("transformer_v5_int8_onnx", "Transformer v5 (INT8 ONNX)", PALETTE[0]),
    ]

    for ax, lang in zip(axes, langs):
        m_dict = bench["languages"][lang]["models"]
        classes = m_dict["transformer_v5_int8_onnx"]["intent"]["labels"]
        # Order classes from rarest to most frequent to highlight rare-class gains
        classes = sorted(classes, key=lambda c: m_dict["transformer_v5_int8_onnx"]["intent"]["per_class"][c]["support"])
        x = np.arange(len(classes))
        w = 0.26

        for i, (mk, mlabel, color) in enumerate(comp_models):
            if mk not in m_dict:
                continue
            vals = [m_dict[mk]["intent"]["per_class"][c]["f1"] for c in classes]
            bars = ax.bar(x + (i - 1) * w, vals, w, label=mlabel, color=color)
            if mk == "transformer_v5_int8_onnx":
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

        sups = [m_dict["transformer_v5_int8_onnx"]["intent"]["per_class"][c]["support"] for c in classes]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n(n={s})" for c, s in zip(classes, sups)], fontsize=8.5, rotation=20, ha="right")
        ax.set_title(f"{lang.upper()} Per-Class Intent F1 (Ordered Rarest → Most Frequent)")
        ax.set_ylim(0, 1.06)
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("Per-Class F1 Score (Held-Out Test)")

    plt.tight_layout()
    out_path = out_dir / "09_per_class_f1_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_10_efficiency_fp32_vs_int8(bench: Dict[str, Any], out_dir: Path) -> Optional[Path]:
    langs = [l for l in ("ru", "en") if l in bench.get("languages", {})]
    if not langs:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    x = np.arange(len(langs))
    w = 0.34
    lang_labels = [l.upper() for l in langs]

    fp32_p50 = [bench["languages"][l]["models"]["transformer_v5_fp32"]["efficiency"]["latency_single_ms"]["p50_ms"] for l in langs]
    int8_p50 = [bench["languages"][l]["models"]["transformer_v5_int8_onnx"]["efficiency"]["latency_single_ms"]["p50_ms"] for l in langs]
    fp32_thr = [bench["languages"][l]["models"]["transformer_v5_fp32"]["efficiency"]["throughput_samples_per_sec"] for l in langs]
    int8_thr = [bench["languages"][l]["models"]["transformer_v5_int8_onnx"]["efficiency"]["throughput_samples_per_sec"] for l in langs]
    fp32_mb = [bench["languages"][l]["models"]["transformer_v5_fp32"]["efficiency"]["model_size_mb"] for l in langs]
    int8_mb = [bench["languages"][l]["models"]["transformer_v5_int8_onnx"]["efficiency"]["model_size_mb"] for l in langs]

    panels = [
        (axes[0], fp32_p50, int8_p50, "Single-Utterance CPU Latency (p50, ms)", "Latency (ms) — Lower is Better", ".2f", "PyTorch FP32 (multi-thr)", "ONNX INT8 (1 thread)"),
        (axes[1], fp32_thr, int8_thr, "Batch-64 Throughput (16-thr PT vs 1-thr ORT)", "Samples / sec — Higher is Better", ".0f", "PyTorch FP32 (16 threads)", "ONNX INT8 (1 thread, UE5)"),
        (axes[2], fp32_mb, int8_mb, "Model Artifact Size (MB)", "Size (MB) — Lower is Better", ".1f", "PyTorch FP32", "ONNX Runtime INT8"),
    ]

    for ax, v_fp32, v_int8, title, ylabel, fmt, lbl_fp32, lbl_int8 in panels:
        b1 = ax.bar(x - w / 2, v_fp32, w, color=PALETTE[1], label=lbl_fp32)
        b2 = ax.bar(x + w / 2, v_int8, w, color=PALETTE[2], label=lbl_int8)
        for bar, v in zip(b1, v_fp32):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.02, format(v, fmt), ha="center", va="bottom", fontsize=9)
        for bar, v in zip(b2, v_int8):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.02, format(v, fmt), ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(lang_labels)
        ax.set_ylim(0, max(v_fp32 + v_int8) * 1.24)
        ax.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(
        "Production Deployment Efficiency: PyTorch FP32 vs. Dynamic INT8 ONNX\n"
        "(Note: ONNX INT8 pinned to 1 CPU thread to match UE5 frame-budget; PyTorch uses default 16 CPU threads)",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    plt.tight_layout()
    out_path = out_dir / "10_efficiency_fp32_vs_int8.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_11_threshold_sweep(bench: Dict[str, Any], out_dir: Path) -> Optional[Path]:
    langs = [l for l in ("ru", "en") if l in bench.get("languages", {})]
    if not langs:
        return None

    fig, axes = plt.subplots(1, len(langs), figsize=(7.2 * len(langs), 5.0))
    if len(langs) == 1:
        axes = [axes]

    for ax, lang in zip(axes, langs):
        sweep = bench["languages"][lang]["threshold_sweep"]["sweep"]
        thrs = [s["threshold"] for s in sweep]
        cov = [s["coverage_pct"] for s in sweep]
        acc = [s["selective_accuracy"] * 100.0 for s in sweep]
        f1 = [s["selective_macro_f1"] * 100.0 for s in sweep]

        l1 = ax.plot(thrs, acc, marker="o", linewidth=2.2, color=PALETTE[0], label="Selective Intent Accuracy (%)")
        l2 = ax.plot(thrs, f1, marker="^", linewidth=2.0, linestyle="--", color=PALETTE[2], label="Selective Intent Macro-F1 (%)")
        ax.set_xlabel("Confidence Threshold (θ_conf)")
        ax.set_ylabel("Selective Quality (%)", color=PALETTE[0])
        ax.set_ylim(max(60, min(f1) - 5), 100.5)

        ax_r = ax.twinx()
        l3 = ax_r.plot(thrs, cov, marker="s", linewidth=2.0, color=PALETTE[1], label="Coverage / Accepted Share (%)")
        ax_r.set_ylabel("Coverage (%)", color=PALETTE[1])
        ax_r.set_ylim(0, 105)
        ax_r.grid(False)

        ax.axvline(0.75, color="#555555", linestyle=":", linewidth=1.8)
        ax.text(0.755, ax.get_ylim()[0] + 1.5, "Tier-2 Gate\n(0.75)", fontsize=8.5, color="#333333")
        ax.axvline(0.85, color="#c0392b", linestyle=":", linewidth=1.6)
        ax.text(0.855, ax.get_ylim()[0] + 1.5, "UE5 Panic\n(0.85)", fontsize=8.5, color="#c0392b")

        lines = l1 + l2 + l3
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc="lower left", fontsize=8.5)
        ax.set_title(f"{lang.upper()} Selective Accuracy vs. Coverage (DROP Gate Calibration)")

    plt.tight_layout()
    out_path = out_dir / "11_confidence_threshold_sweep.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_12_ddm_convergence(ddm_res: Optional[Dict[str, Any]], ddm_meta: Optional[Dict[str, Any]], out_dir: Path) -> Optional[Path]:
    meta = (ddm_res or {}).get("metadata") or ddm_meta or {}
    history = meta.get("history")
    traj = (ddm_res or {}).get("trajectory_evaluation")
    if not history and not traj:
        return None

    fig, axes = plt.subplots(1, 2 if (history and traj) else 1, figsize=(13.5 if (history and traj) else 7, 5.0))
    if not isinstance(axes, np.ndarray):
        axes = [axes]

    idx = 0
    if history:
        ax = axes[idx]
        idx += 1
        ep = [h["epoch"] for h in history]
        tr_l = [h["train_loss"] for h in history]
        va_l = [h["val_loss"] for h in history]
        best_ep = meta.get("best_epoch", ep[int(np.argmin(va_l))])
        ax.plot(ep, tr_l, marker="o", linewidth=2.2, color=PALETTE[0], label="Train Denoising MSE Loss")
        ax.plot(ep, va_l, marker="s", linewidth=2.2, color=PALETTE[1], label="Val Denoising MSE Loss")
        ax.axvline(best_ep, color="#2ecc71", linestyle=":", linewidth=1.8, label=f"Best Epoch ({best_ep}, val={min(va_l):.4f})")
        ax.set_title(f"Decision Diffuser (DDM) Convergence ({meta.get('loss_reduction', '?')}× Loss Reduction)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Denoising MSE Loss")
        ax.legend(loc="upper right", fontsize=9)

    if traj:
        ax = axes[idx]
        metrics_names = ["Action Validity\nRate (AVR)", "Condition\nAdherence", "Trajectory\nSmoothness"]
        metrics_vals = [
            traj["avr"],
            traj["condition_adherence"] * 100.0,
            traj["smoothness"] * 100.0,
        ]
        bars = ax.bar(metrics_names, metrics_vals, width=0.5, color=[PALETTE[2], PALETTE[0], PALETTE[3]])
        for bar, v in zip(bars, metrics_vals):
            # Place Condition Adherence label slightly below bar top so it never collides with the 98% AVR target line
            if 90.0 <= v < 98.0:
                ax.text(bar.get_x() + bar.get_width() / 2.0, v - 3.5, f"{v:.2f}%", ha="center", va="top", fontsize=10, fontweight="bold", color="white")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.0, f"{v:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.axhline(98.0, color="#c0392b", linestyle="--", linewidth=1.3, label="AVR Target (>= 98%)")
        ax.set_ylim(0, 113)
        ax.set_ylabel("Score (%)")
        lat_p50 = (ddm_res or {}).get("onnx_int8_latency_cpu", {}).get("p50_ms")
        lat_txt = f" | ONNX INT8 p50: {lat_p50:.2f} ms" if lat_p50 is not None else ""
        ax.set_title(f"DDM 6-Step DDIM Evaluation (10,000 Val Trajectories){lat_txt}")
        ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    out_path = out_dir / "12_ddm_convergence.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Generate all 12 NIR Defense plots (300 DPI)")
    parser.add_argument("--out-dir", default="results/plots", help="Output directory for PNG plots")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_json_optional(PROJECT_ROOT / "results" / "defense" / "splits_summary.json")
    results_v5 = load_json_optional(PROJECT_ROOT / "code" / "versions" / "results_v5.json")
    bench = load_json_optional(PROJECT_ROOT / "results" / "defense" / "benchmark_results.json")
    ddm_res = load_json_optional(PROJECT_ROOT / "results" / "defense" / "ddm_results.json")
    ddm_meta = load_json_optional(PROJECT_ROOT / "code" / "model-versions" / "ddm" / "nir_diffuser_meta.json")

    generated: List[str] = []
    skipped: List[str] = []

    def _record(name: str, path: Optional[Path]):
        if path is not None:
            generated.append(str(path.relative_to(PROJECT_ROOT)))
            print(f"  [OK]   {path.relative_to(PROJECT_ROOT)}")
        else:
            skipped.append(name)
            print(f"  [SKIP] {name} (waiting for corresponding JSON artifact)")

    print("=" * 72)
    print("NIR DEFENSE — GENERATING PUBLICATION-QUALITY PLOTS (300 DPI)")
    print("=" * 72)

    _record("01_class_distribution.png", plot_01_class_distribution(splits, out_dir) if splits else None)
    _record("02_learning_curves_ru.png", plot_learning_curves(results_v5, "ru", out_dir) if results_v5 else None)
    _record("03_learning_curves_en.png", plot_learning_curves(results_v5, "en", out_dir) if results_v5 else None)
    _record("04_baseline_comparison.png", plot_04_baseline_comparison(bench, out_dir) if bench else None)
    _record("05_confusion_matrix_ru.png", plot_confusion_matrix_for_lang(bench, "ru", out_dir) if bench else None)
    _record("06_confusion_matrix_en.png", plot_confusion_matrix_for_lang(bench, "en", out_dir) if bench else None)
    _record("07_roc_pr_curves_ru.png", plot_roc_pr_for_lang(bench, "ru", out_dir) if bench else None)
    _record("08_roc_pr_curves_en.png", plot_roc_pr_for_lang(bench, "en", out_dir) if bench else None)
    _record("09_per_class_f1_comparison.png", plot_09_per_class_f1(bench, out_dir) if bench else None)
    _record("10_efficiency_fp32_vs_int8.png", plot_10_efficiency_fp32_vs_int8(bench, out_dir) if bench else None)
    _record("11_confidence_threshold_sweep.png", plot_11_threshold_sweep(bench, out_dir) if bench else None)
    _record("12_ddm_convergence.png", plot_12_ddm_convergence(ddm_res, ddm_meta, out_dir))

    print("=" * 72)
    print(f"Summary: {len(generated)} generated, {len(skipped)} skipped.")
    print("=" * 72)


if __name__ == "__main__":
    main()
