#!/usr/bin/env python3
"""
NIR Defense — Multi-Seed Training & Stability Runner (NLU v5, RU + EN).

Runs canonical leak-free 3-way training across multiple random seeds (default: 42, 123, 2026):
  - Primary seed (42) saves final production weights to code/model-versions/v5/
    and updates code/versions/results_v5.json (including full epoch & step learning curves).
  - Secondary seeds (123, 2026) run with save_weights=False to measure variance (mean +/- std)
    on the untouched held-out Test split.

Outputs:
  - code/model-versions/v5/nir_model_{ru,en}.pt & nir_meta_{ru,en}.pkl (from primary seed)
  - code/versions/results_v5.json (primary seed full training + test report)
  - results/defense/multiseed_results.json (per-seed runs + mean +/- std summary)

CLI Usage:
  python code/run_multiseed_defense.py --config configs/nlu_v5_defense.json
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_transformer_v5 import (
    CHECKPOINT_SELECTION_RULE,
    train_transformer_language,
)


def summarize_metric(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Run multi-seed leak-free NLU v5 training")
    parser.add_argument("--config", default="configs/nlu_v5_defense.json", help="Config JSON path")
    parser.add_argument("--lang", default="both", choices=["ru", "en", "both"], help="Languages to run")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds override (e.g. '42,123,2026')")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--subset", type=int, default=None, help="Optional subset for smoke tests")
    parser.add_argument("--device", default=None, help="Torch device ('cuda', 'mps', 'cpu')")
    parser.add_argument("--no-save-weights", action="store_true", help="Do not save model weights even for primary seed")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    version = cfg.get("version", "v5")
    primary_seed = int(cfg.get("primary_seed", 42))
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = [int(s) for s in cfg.get("seeds", [42, 123, 2026])]
    if primary_seed not in seeds:
        primary_seed = seeds[0]

    splits_dir = PROJECT_ROOT / cfg["data"]["splits_dir"]
    tr_cfg = cfg["training"]
    m_cfg = cfg["model"]

    epochs = int(args.epochs if args.epochs is not None else tr_cfg.get("epochs", 6))
    batch_size = int(args.batch_size if args.batch_size is not None else tr_cfg.get("batch_size", 128))
    max_length = int(m_cfg.get("max_length", 64))
    patience = int(tr_cfg.get("early_stopping_patience", 3))
    step_log_interval = int(tr_cfg.get("step_log_interval", 50))
    lr_encoder = float(tr_cfg.get("lr_encoder", 5e-5))
    lr_head = float(tr_cfg.get("lr_head", 5e-4))
    weight_decay = float(tr_cfg.get("weight_decay", 0.01))
    focal_gamma = float(tr_cfg.get("focal_gamma", 2.0))
    dropout = float(m_cfg.get("dropout", 0.2))
    sent_loss_weight = float(tr_cfg.get("sent_loss_weight", 1.0))

    target_langs = ["ru", "en"] if args.lang == "both" else [args.lang]

    results_dir = PROJECT_ROOT / "results" / "defense"
    results_dir.mkdir(parents=True, exist_ok=True)
    multiseed_out = results_dir / "multiseed_results.json"
    v5_json_out = SCRIPT_DIR / "versions" / f"results_{version}.json"

    existing_v5: Dict[str, Any] = {}
    if v5_json_out.exists():
        try:
            with open(v5_json_out, "r", encoding="utf-8") as f:
                existing_v5 = json.load(f)
        except Exception:
            existing_v5 = {}

    v5_primary_results: Dict[str, Any] = {
        "version": version,
        "arch": "transformer_focal_v5",
        "dataset_path": str(splits_dir.relative_to(PROJECT_ROOT)),
        "seed": primary_seed,
        "checkpoint_selection_rule": CHECKPOINT_SELECTION_RULE,
        "ru": existing_v5.get("ru", {}),
        "en": existing_v5.get("en", {}),
    }

    existing_ms: Dict[str, Any] = {}
    if multiseed_out.exists():
        try:
            with open(multiseed_out, "r", encoding="utf-8") as f:
                existing_ms = json.load(f)
        except Exception:
            existing_ms = {}

    multiseed_payload: Dict[str, Any] = {
        "experiment_name": cfg.get("experiment_name", "nir_nlu_v5_defense"),
        "version": version,
        "seeds": seeds,
        "primary_seed": primary_seed,
        "checkpoint_selection_rule": CHECKPOINT_SELECTION_RULE,
        "languages": existing_ms.get("languages", {}),
    }

    t_all = time.time()
    for lang in target_langs:
        runs_compact: List[Dict[str, Any]] = []
        for seed in seeds:
            is_primary = (seed == primary_seed)
            res = train_transformer_language(
                lang=lang,
                df=None,
                version=version,
                epochs=epochs,
                batch_size=batch_size,
                max_length=max_length,
                subset=args.subset,
                device=args.device,
                splits_dir=splits_dir,
                seed=seed,
                patience=patience,
                step_log_interval=step_log_interval,
                save_weights=(is_primary and not args.no_save_weights),
                lr_encoder=lr_encoder,
                lr_head=lr_head,
                weight_decay=weight_decay,
                focal_gamma=focal_gamma,
                dropout=dropout,
                sent_loss_weight=sent_loss_weight,
            )

            ts = res["test_summary"]
            vs = res["val_summary"]
            runs_compact.append({
                "seed": seed,
                "is_primary": is_primary,
                "best_epoch": res["best_epoch"],
                "early_stopped_epoch": res["early_stopped_epoch"],
                "train_time_sec": res["train_time_sec"],
                "peak_memory_mb": res["peak_memory_mb"],
                "val_intent_macro_f1": vs["intent_macro_f1"],
                "val_sent_macro_f1": vs["sent_macro_f1"],
                "val_intent_acc": vs["intent_acc"],
                "val_sent_acc": vs["sent_acc"],
                "val_loss": vs["loss"],
                "test_intent_macro_f1": ts["intent_macro_f1"],
                "test_sent_macro_f1": ts["sent_macro_f1"],
                "test_intent_acc": ts["intent_acc"],
                "test_sent_acc": ts["sent_acc"],
                "test_loss": ts["loss"],
            })

            if is_primary:
                v5_primary_results[lang] = res

        agg = {
            "test_intent_macro_f1": summarize_metric([r["test_intent_macro_f1"] for r in runs_compact]),
            "test_sent_macro_f1": summarize_metric([r["test_sent_macro_f1"] for r in runs_compact]),
            "test_intent_acc": summarize_metric([r["test_intent_acc"] for r in runs_compact]),
            "test_sent_acc": summarize_metric([r["test_sent_acc"] for r in runs_compact]),
            "val_intent_macro_f1": summarize_metric([r["val_intent_macro_f1"] for r in runs_compact]),
            "val_sent_macro_f1": summarize_metric([r["val_sent_macro_f1"] for r in runs_compact]),
            "train_time_sec": summarize_metric([r["train_time_sec"] for r in runs_compact]),
        }

        multiseed_payload["languages"][lang] = {
            "backbone": v5_primary_results[lang].get("backbone"),
            "runs": runs_compact,
            "aggregate": agg,
        }

        print(f"\n[{lang.upper()}] Multi-Seed Summary ({len(seeds)} seeds: {seeds}):")
        print(
            f"  Held-out Test Intent Macro-F1: {agg['test_intent_macro_f1']['mean']:.4f} "
            f"+/- {agg['test_intent_macro_f1']['std']:.4f}"
        )
        print(
            f"  Held-out Test Intent Acc:      {agg['test_intent_acc']['mean']*100:.2f}% "
            f"+/- {agg['test_intent_acc']['std']*100:.2f}%"
        )
        print(
            f"  Held-out Test Sent Macro-F1:   {agg['test_sent_macro_f1']['mean']:.4f} "
            f"+/- {agg['test_sent_macro_f1']['std']:.4f}"
        )

    # Mirror primary language top-level keys for backward compatibility
    primary_lang = "ru" if v5_primary_results.get("ru") else "en"
    if primary_lang in v5_primary_results and v5_primary_results[primary_lang]:
        ss = v5_primary_results[primary_lang].get("split_sizes", {})
        v5_primary_results["total_rows"] = int(ss.get("train", 0) + ss.get("val", 0) + ss.get("test", 0))
        for k in [
            "vocab_size", "train_rows", "val_rows", "test_rows", "tfidf", "grid",
            "best_epoch", "train_time_sec", "intent_report", "sent_report", "oov",
        ]:
            if k in v5_primary_results[primary_lang]:
                v5_primary_results[k] = v5_primary_results[primary_lang][k]

    if not args.no_save_weights:
        with open(v5_json_out, "w", encoding="utf-8") as f:
            json.dump(v5_primary_results, f, indent=2, ensure_ascii=False)
        print(f"\nSaved primary seed results to: {v5_json_out}")

    multiseed_payload["total_wall_time_sec"] = round(time.time() - t_all, 1)
    with open(multiseed_out, "w", encoding="utf-8") as f:
        json.dump(multiseed_payload, f, indent=2, ensure_ascii=False)
    print(f"Saved multi-seed summary to:   {multiseed_out}")


if __name__ == "__main__":
    main()
