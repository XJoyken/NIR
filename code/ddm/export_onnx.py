#!/usr/bin/env python3
"""
NIR Decision Diffuser Model (DDM) — ONNX Export & INT8 Quantization (Step 2.7).

Exports UnrolledDDIMTrajectoryGenerator into a single static ONNX graph:
  1. Exports FP32 ONNX graph: code/model-versions/ddm/nir_diffuser_unrolled.onnx
  2. Dynamic axes: batch dimension for (condition, initial_noise, trajectory)
  3. Quantizes to INT8: code/model-versions/ddm/nir_diffuser_unrolled_int8.onnx (target < 4 MB)
  4. Verifies numerical parity: max|PyTorch - ONNX| <= 1e-4

CLI Usage:
  python code/ddm/export_onnx.py [--cfg-scale 1.5] [--opset 17]
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import torch
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
MODEL_VERSIONS_DIR = SCRIPT_DIR.parent / "model-versions" / "ddm"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from constants import NUM_ACTIONS, HORIZON, COND_DIM
from diffusion_model_def import (
    TrajectoryDiffusionNet,
    UnrolledDDIMTrajectoryGenerator,
)


def export_ddm_onnx(
    checkpoint_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    cfg_scale: float = 1.5,
    num_ddim_steps: int = 6,
    opset: int = 17,
) -> Dict[str, Any]:
    if checkpoint_path is None:
        checkpoint_path = MODEL_VERSIONS_DIR / "nir_diffuser_v1.pt"
    if output_dir is None:
        output_dir = MODEL_VERSIONS_DIR

    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx_path = output_dir / "nir_diffuser_unrolled.onnx"
    int8_onnx_path = output_dir / "nir_diffuser_unrolled_int8.onnx"

    print(f"\n{'='*75}")
    print(f"EXPORTING DECISION DIFFUSER (DDM) TO ONNX (Opset: {opset} | CFG: {cfg_scale})")
    print(f"{'='*75}")

    # Load PyTorch model
    net = TrajectoryDiffusionNet(
        action_dim=NUM_ACTIONS,
        horizon=HORIZON,
        cond_dim=COND_DIM,
        hidden_dim=64,
        n_blocks=3,
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    net.load_state_dict(state_dict, strict=False)
    net.eval()

    # Wrap into unrolled DDIM module
    generator = UnrolledDDIMTrajectoryGenerator(
        net=net,
        cfg_scale=cfg_scale,
        num_ddim_steps=num_ddim_steps,
        total_steps=100,
    )
    generator.eval()

    dummy_condition = torch.randn(2, COND_DIM, dtype=torch.float32)
    dummy_noise = torch.randn(2, HORIZON, NUM_ACTIONS, dtype=torch.float32)

    # Export to ONNX
    print(f"Exporting unrolled DDIM graph to: {fp32_onnx_path}")
    torch.onnx.export(
        generator,
        (dummy_condition, dummy_noise),
        str(fp32_onnx_path),
        input_names=["condition", "initial_noise"],
        output_names=["trajectory"],
        dynamic_axes={
            "condition": {0: "batch"},
            "initial_noise": {0: "batch"},
            "trajectory": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )

    fp32_size_mb = fp32_onnx_path.stat().st_size / (1024 * 1024)
    print(f"FP32 ONNX size: {fp32_size_mb:.2f} MB")

    # Verify ONNX model structure
    onnx_proto = onnx.load(str(fp32_onnx_path))
    onnx.checker.check_model(onnx_proto)
    print("ONNX model structure checked and verified.")

    # Numerical Parity Check (PyTorch vs ONNX FP32)
    ort_session = ort.InferenceSession(str(fp32_onnx_path), providers=["CPUExecutionProvider"])
    
    test_cond = torch.randn(4, COND_DIM, dtype=torch.float32)
    # Ensure some samples are unarmed for action masking check
    test_cond[0, 15] = 0.0
    test_cond[1, 15] = 1.0
    test_noise = torch.randn(4, HORIZON, NUM_ACTIONS, dtype=torch.float32)

    with torch.no_grad():
        pt_tau = generator(test_cond, initial_noise=test_noise).numpy()

    ort_inputs = {
        "condition": test_cond.numpy(),
        "initial_noise": test_noise.numpy(),
    }
    ort_outputs = ort_session.run(None, ort_inputs)
    ort_tau = ort_outputs[0]

    max_diff = float(np.max(np.abs(pt_tau - ort_tau)))
    print(f"\nNumerical Parity Check (PyTorch vs ONNX Runtime FP32):")
    print(f"  Max Absolute Difference: {max_diff:.6e} (Target: <= 1e-4)")
    assert max_diff <= 1e-4, f"Parity check failed: max_diff={max_diff:.6e} > 1e-4"
    print("  -> Numerical equivalence PASSED!")

    # Dynamic Quantization to INT8
    print(f"\nQuantizing to INT8: {int8_onnx_path}")
    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        weight_type=QuantType.QInt8,
        extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
    )
    int8_size_mb = int8_onnx_path.stat().st_size / (1024 * 1024)
    print(f"INT8 ONNX size: {int8_size_mb:.2f} MB (Target: < 4.0 MB)")
    assert int8_size_mb < 4.0, f"INT8 model size {int8_size_mb:.2f} MB exceeds 4.0 MB threshold!"

    # Verify INT8 inference execution
    ort_int8_session = ort.InferenceSession(str(int8_onnx_path), providers=["CPUExecutionProvider"])
    int8_outputs = ort_int8_session.run(None, ort_inputs)
    int8_tau = int8_outputs[0]
    assert int8_tau.shape == (4, HORIZON, NUM_ACTIONS)
    assert not np.isnan(int8_tau).any()
    print("INT8 ONNX Runtime inference test passed successfully!")

    print(f"\n{'='*75}\n[PASS] DDM ONNX export and INT8 quantization verified!\n{'='*75}")

    return {
        "fp32_path": str(fp32_onnx_path),
        "int8_path": str(int8_onnx_path),
        "fp32_size_mb": round(fp32_size_mb, 2),
        "int8_size_mb": round(int8_size_mb, 2),
        "max_diff": max_diff,
    }


def main():
    parser = argparse.ArgumentParser(description="Export DDM to ONNX and INT8")
    parser.add_argument("--cfg-scale", type=float, default=1.5, help="CFG scale (default: 1.5)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset (default: 17)")
    args = parser.parse_args()

    export_ddm_onnx(cfg_scale=args.cfg_scale, opset=args.opset)


if __name__ == "__main__":
    main()
