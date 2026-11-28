#!/usr/bin/env python3
"""
NIR Defense — One-Command End-to-End GPU Pipeline (RTX 3080 / CUDA or MPS/CPU).

Executes the complete reproducible defense training, ONNX export, DDM logging,
and held-out test evaluation pipeline in one command:
  Step 1: Backup existing code/model-versions/v5 -> v5_backup_pre_defense (once)
  Step 2: Build leak-free 3-way splits (70/15/15) + Leakage Audit
  Step 3: Train NLU v5 (RU + EN) across 3 seeds (42, 123, 2026); save seed 42 to v5
  Step 4: Export NLU v5 FP32 & INT8 ONNX with parity verification (max_diff <= 1e-4)
  Step 5: Verify colloquial RU voice cases (verify_nlu_voice_cases.py)
  Step 6: Retrain DDM (seed=42) with full loss history + export DDM ONNX + eval trajectories
  Step 7: Run full held-out Test benchmark (Dummy, TF-IDF LogReg, TF-IDF LinearSVC,
          Transformer FP32, Transformer INT8 ONNX, Bootstrap 95% CI, ROC/PR,
          Confusion Matrices, Threshold Sweep, External Holdout, Error Analysis)
  Step 8: Generate all 12 defense plots (if matplotlib/seaborn installed)

CLI Usage (on RTX 3080 PC):
  python code/run_gpu_defense_pipeline.py
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


def run_step(title: str, cmd: list, allow_nonzero: bool = False) -> int:
    print("\n" + "#" * 80)
    print(f"# {title}")
    print(f"# CMD: {' '.join(str(c) for c in cmd)}")
    print("#" * 80)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    dt = time.time() - t0
    print(f"[Step finished in {dt:.1f}s | exit_code={proc.returncode}]")
    if proc.returncode != 0 and not allow_nonzero:
        raise RuntimeError(f"Step failed ({title}) with exit code {proc.returncode}")
    return proc.returncode


def backup_v5_weights():
    src = PROJECT_ROOT / "code" / "model-versions" / "v5"
    dst = PROJECT_ROOT / "code" / "model-versions" / "v5_backup_pre_defense"
    if not src.exists():
        print("[Backup] No existing code/model-versions/v5 directory found, skipping backup.")
        return
    if dst.exists():
        print(f"[Backup] Backup already exists at {dst}, preserving original backup.")
        return
    print(f"[Backup] Backing up existing v5 weights to {dst}...")
    shutil.copytree(src, dst)
    print("[Backup] Backup complete.")


def main():
    parser = argparse.ArgumentParser(description="Run full NIR Defense GPU pipeline")
    parser.add_argument("--config", default="configs/nlu_v5_defense.json", help="Config JSON path")
    parser.add_argument("--device", default=None, help="Torch device override (default: auto-detect cuda)")
    parser.add_argument("--skip-ddm", action="store_true", help="Skip DDM retraining/export")
    parser.add_argument("--skip-plots", action="store_true", help="Skip plot generation")
    parser.add_argument("--seeds", default=None, help="Optional comma-separated seeds override")
    args = parser.parse_args()

    py = sys.executable
    t_total = time.time()

    # 1. Backup existing v5 weights before touching anything
    backup_v5_weights()

    # 2. Leak-free 3-way splits
    run_step(
        "STEP 1/7 — Prepare Leak-Free 3-Way Splits (70/15/15)",
        [py, "code/prepare_defense_splits.py", "--config", args.config],
    )

    # 3. Multi-seed NLU v5 training (RU + EN)
    ms_cmd = [py, "code/run_multiseed_defense.py", "--config", args.config]
    if args.device:
        ms_cmd += ["--device", args.device]
    if args.seeds:
        ms_cmd += ["--seeds", args.seeds]
    run_step("STEP 2/7 — Multi-Seed NLU v5 Training (RU + EN, 3 Seeds)", ms_cmd)

    # 4. Export NLU v5 ONNX (FP32 + INT8)
    run_step(
        "STEP 3/7 — Export NLU v5 to FP32 & INT8 ONNX (RU + EN)",
        [py, "code/export_nlu_onnx.py", "--version", "v5", "--lang", "both"],
    )

    # 5. Live voice case verification
    vc_rc = run_step(
        "STEP 4/7 — Verify Colloquial RU Voice Cases (ONNX INT8)",
        [py, "code/verify_nlu_voice_cases.py"],
        allow_nonzero=True,
    )
    if vc_rc != 0:
        print("[WARN] Some voice cases did not pass; review log above before syncing to UE5!")

    # 6. DDM training + ONNX export (logs per-epoch convergence curve)
    if not args.skip_ddm:
        ddm_cmd = [py, "code/ddm/train_diffuser.py", "--seed", "42", "--epochs", "20"]
        if args.device:
            ddm_cmd += ["--device", args.device]
        run_step("STEP 5/7 — Train Decision Diffuser (DDM) with Loss History", ddm_cmd)
        run_step(
            "STEP 5b/7 — Export DDM Unrolled INT8 ONNX",
            [py, "code/ddm/export_onnx.py"],
        )

    # 7. Unified Held-out Test Benchmark & Error Analysis
    eval_cmd = [py, "code/evaluate_defense.py", "--config", args.config]
    if args.device:
        eval_cmd += ["--device", args.device]
    run_step("STEP 6/7 — Unified Held-Out Test Benchmark & Error Analysis", eval_cmd)

    # 8. Plot generation (optional if matplotlib/seaborn installed)
    if not args.skip_plots:
        run_step(
            "STEP 7/7 — Generate All 12 Defense Plots (300 DPI)",
            [py, "code/generate_defense_plots.py"],
            allow_nonzero=True,
        )

    total_min = (time.time() - t_total) / 60.0
    print("\n" + "=" * 80)
    print(f"[ALL DONE] Full Defense Pipeline completed in {total_min:.1f} minutes!")
    print("Artifacts to copy back to Mac (if trained on remote RTX 3080 PC):")
    print("  1. code/model-versions/v5/          (nir_model_*.pt, nir_meta_*.pkl, nir_nlu_*_int8.onnx)")
    print("  2. code/model-versions/ddm/         (nir_diffuser_v1.pt, nir_diffuser_meta.json, nir_diffuser_unrolled_int8.onnx)")
    print("  3. code/versions/results_v5.json")
    print("  4. results/defense/                 (splits_summary.json, multiseed_results.json, benchmark_results.json, error_analysis.json, ddm_results.json)")
    print("  5. results/plots/                   (if generated on GPU PC; otherwise run `venv/bin/python code/generate_defense_plots.py` on Mac)")
    print("=" * 80)


if __name__ == "__main__":
    main()
