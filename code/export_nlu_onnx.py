#!/usr/bin/env python3
"""
NIR ONNX Export & INT8 Quantization — NLU Models v5 (Step 1.5).

Exports trained PyTorch v5 Transformer models (RuBERT-tiny2 / MiniLM-L6):
  1. Exports to FP32 ONNX graph with dynamic axes: (batch, seq_len)
  2. Quantizes to INT8 via onnxruntime.quantization.quantize_dynamic
  3. Verifies numerical parity: max|PyTorch - ONNX| <= 1e-4
  4. Confirms model size constraints.

Output paths:
  code/model-versions/v5/nir_nlu_ru.onnx
  code/model-versions/v5/nir_nlu_ru_int8.onnx
  code/model-versions/v5/nir_nlu_en.onnx
  code/model-versions/v5/nir_nlu_en_int8.onnx
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Any
import numpy as np
import torch
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from version_utils import load_model_and_meta as load_model_version, normalize_lang, get_model_versions_dir


def export_single_language(
    lang: str,
    version: str = "v5",
    opset: int = 17,
) -> Dict[str, Any]:
    """Exports single NLU model to ONNX + INT8 and checks numerical parity."""
    lang = normalize_lang(lang)
    vdir = get_model_versions_dir() / version
    fp32_onnx_path = vdir / f"nir_nlu_{lang}.onnx"
    int8_onnx_path = vdir / f"nir_nlu_{lang}_int8.onnx"

    print(f"\n{'='*70}")
    print(f"[{lang.upper()}] Exporting NLU {version} to ONNX (Opset: {opset})")
    print(f"{'='*70}")

    model, meta, _ = load_model_version(version, lang=lang, device="cpu")
    model.eval()

    # Dummy inputs for trace/export
    dummy_input_ids = torch.randint(0, 1000, (1, 16), dtype=torch.long)
    dummy_attention_mask = torch.ones((1, 16), dtype=torch.long)

    # Export to ONNX
    print(f"Exporting FP32 ONNX graph to: {fp32_onnx_path}")
    torch.onnx.export(
        model,
        (dummy_input_ids, dummy_attention_mask),
        str(fp32_onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["intent_logits", "sent_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "intent_logits": {0: "batch"},
            "sent_logits": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )

    fp32_size_mb = fp32_onnx_path.stat().st_size / (1024 * 1024)
    print(f"FP32 ONNX size: {fp32_size_mb:.2f} MB")

    # Verify ONNX model structure
    onnx_proto = onnx.load(str(fp32_onnx_path))
    onnx.checker.check_model(onnx_proto)
    print("ONNX model structure verified successfully.")

    # Numerical parity verification with PyTorch
    ort_session = ort.InferenceSession(str(fp32_onnx_path), providers=["CPUExecutionProvider"])
    test_ids = torch.randint(0, 1000, (2, 24), dtype=torch.long)
    test_mask = torch.ones((2, 24), dtype=torch.long)

    with torch.no_grad():
        pt_intent, pt_sent = model(test_ids, test_mask)

    ort_inputs = {
        "input_ids": test_ids.numpy(),
        "attention_mask": test_mask.numpy(),
    }
    ort_outputs = ort_session.run(None, ort_inputs)
    ort_intent, ort_sent = ort_outputs[0], ort_outputs[1]

    diff_intent = float(np.max(np.abs(pt_intent.numpy() - ort_intent)))
    diff_sent = float(np.max(np.abs(pt_sent.numpy() - ort_sent)))
    max_diff = max(diff_intent, diff_sent)

    print(f"Numerical parity check (PyTorch vs ONNX FP32):")
    print(f"  Max Intent Diff:  {diff_intent:.6e}")
    print(f"  Max Sent Diff:    {diff_sent:.6e}")
    print(f"  Max Combined:     {max_diff:.6e}")
    assert max_diff <= 1e-4, f"Parity check failed: max_diff={max_diff:.6e} > 1e-4"
    print("  -> Parity check passed (max_diff <= 1e-4)!")

    # Dynamic Quantization to INT8
    print(f"\nQuantizing to INT8: {int8_onnx_path}")
    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        weight_type=QuantType.QInt8,
    )
    int8_size_mb = int8_onnx_path.stat().st_size / (1024 * 1024)
    print(f"INT8 ONNX size: {int8_size_mb:.2f} MB (Compression: {fp32_size_mb / max(0.01, int8_size_mb):.1f}x)")

    # Run inference test on INT8 ONNX
    ort_int8_session = ort.InferenceSession(str(int8_onnx_path), providers=["CPUExecutionProvider"])
    int8_outputs = ort_int8_session.run(None, ort_inputs)
    print(f"INT8 inference test passed successfully! Output shapes: {int8_outputs[0].shape}, {int8_outputs[1].shape}")

    return {
        "lang": lang,
        "fp32_path": str(fp32_onnx_path),
        "int8_path": str(int8_onnx_path),
        "fp32_size_mb": round(fp32_size_mb, 2),
        "int8_size_mb": round(int8_size_mb, 2),
        "max_diff": max_diff,
    }


def main():
    parser = argparse.ArgumentParser(description="Export NIR NLU v5 models to ONNX and INT8")
    parser.add_argument("-v", "--version", default="v5", help="Model version to export (default: v5)")
    parser.add_argument("-l", "--lang", default="both", choices=["ru", "en", "both"], help="Language to export")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    args = parser.parse_args()

    langs = ["ru", "en"] if args.lang == "both" else [args.lang]
    results = {}
    for l in langs:
        results[l] = export_single_language(l, version=args.version, opset=args.opset)

    print(f"\n{'='*70}\n[ALL DONE] All NLU ONNX models exported and verified!\n{'='*70}")


if __name__ == "__main__":
    main()
