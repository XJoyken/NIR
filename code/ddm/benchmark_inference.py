#!/usr/bin/env python3
"""
NIR Decision Diffuser Model (DDM) — CPU Latency & Memory Benchmark (Step 2.8).

Benchmarks ONNX INT8 model (nir_diffuser_unrolled_int8.onnx) on CPU:
  - Runs 1,000 iterations of full 6-step DDIM trajectory generation
  - Computes P50, P95, P99, Mean, and Min/Max latency
  - Measures RAM consumption using psutil
  - Asserts Acceptance Criteria: P95 <= 12.0 ms, RAM <= 25 MB

CLI Usage:
  python code/ddm/benchmark_inference.py [--iterations 1000] [--threads 1]
"""

import sys
import os
import argparse
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import psutil
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
MODEL_VERSIONS_DIR = SCRIPT_DIR.parent / "model-versions" / "ddm"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from constants import NUM_ACTIONS, HORIZON, COND_DIM


def benchmark_ddm_cpu(
    onnx_path: Optional[Path] = None,
    num_iterations: int = 1000,
    warmup: int = 50,
    num_threads: int = 1,
) -> Dict[str, Any]:
    if onnx_path is None:
        onnx_path = MODEL_VERSIONS_DIR / "nir_diffuser_unrolled_int8.onnx"

    print(f"\n{'='*75}")
    print(f"BENCHMARKING DDM ONNX RUNTIME INFERENCE ON CPU")
    print(f"Model: {onnx_path.name} | Iterations: {num_iterations} | Intra-threads: {num_threads}")
    print(f"{'='*75}")

    assert onnx_path.exists(), f"Model file not found: {onnx_path}"

    process = psutil.Process(os.getpid())
    mem_before_mb = process.memory_info().rss / (1024 * 1024)

    # Configure CPU session options
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    mem_after_mb = process.memory_info().rss / (1024 * 1024)
    model_ram_mb = max(0.1, mem_after_mb - mem_before_mb)
    file_size_mb = onnx_path.stat().st_size / (1024 * 1024)

    # Generate dummy input arrays
    dummy_cond = np.random.randn(1, COND_DIM).astype(np.float32)
    dummy_noise = np.random.randn(1, HORIZON, NUM_ACTIONS).astype(np.float32)
    feed_dict = {"condition": dummy_cond, "initial_noise": dummy_noise}

    # Warmup
    print(f"Warming up ({warmup} runs)...")
    for _ in range(warmup):
        _ = session.run(None, feed_dict)

    # Timed benchmark loop
    print(f"Running {num_iterations:,} benchmark iterations...")
    latencies = []
    t_start_total = time.perf_counter()

    for _ in range(num_iterations):
        t0 = time.perf_counter()
        _ = session.run(None, feed_dict)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)  # ms

    total_time_sec = time.perf_counter() - t_start_total
    lat_arr = np.array(latencies)

    mean_lat = float(np.mean(lat_arr))
    p50_lat = float(np.percentile(lat_arr, 50))
    p95_lat = float(np.percentile(lat_arr, 95))
    p99_lat = float(np.percentile(lat_arr, 99))
    min_lat = float(np.min(lat_arr))
    max_lat = float(np.max(lat_arr))
    throughput_qps = num_iterations / total_time_sec

    print(f"\n{'Metric':<28} | {'Value'}")
    print("-" * 50)
    print(f"{'Mean Latency':<28} | {mean_lat:.2f} ms")
    print(f"{'P50 Latency (Median)':<28} | {p50_lat:.2f} ms")
    print(f"{'P95 Latency':<28} | {p95_lat:.2f} ms (Target: <= 12.0 ms)")
    print(f"{'P99 Latency':<28} | {p99_lat:.2f} ms")
    print(f"{'Min Latency':<28} | {min_lat:.2f} ms")
    print(f"{'Max Latency':<28} | {max_lat:.2f} ms")
    print(f"{'Throughput':<28} | {throughput_qps:.1f} decisions / sec")
    print(f"{'Model Binary Size':<28} | {file_size_mb:.2f} MB (Target: < 4.0 MB)")
    print(f"{'RAM Consumption':<28} | {model_ram_mb:.2f} MB (Target: <= 25.0 MB)")
    print("-" * 50)

    # Acceptance criteria assertions
    assert p95_lat <= 12.0, f"P95 latency {p95_lat:.2f} ms exceeded threshold 12.0 ms!"
    assert file_size_mb <= 4.0, f"Binary size {file_size_mb:.2f} MB exceeded threshold 4.0 MB!"
    assert model_ram_mb <= 25.0, f"RAM usage {model_ram_mb:.2f} MB exceeded threshold 25.0 MB!"
    print(f"\n[PASS] All performance & resource targets successfully met!")

    return {
        "mean_ms": round(mean_lat, 2),
        "p50_ms": round(p50_lat, 2),
        "p95_ms": round(p95_lat, 2),
        "p99_ms": round(p99_lat, 2),
        "throughput_qps": round(throughput_qps, 1),
        "file_size_mb": round(file_size_mb, 2),
        "ram_mb": round(model_ram_mb, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark DDM CPU Latency and Memory")
    parser.add_argument("--iterations", type=int, default=1000, help="Benchmark iterations (default: 1000)")
    parser.add_argument("--warmup", type=int, default=50, help="Warmup iterations (default: 50)")
    parser.add_argument("--threads", type=int, default=1, help="Intra-op threads for CPU (default: 1)")
    args = parser.parse_args()

    benchmark_ddm_cpu(
        num_iterations=args.iterations,
        warmup=args.warmup,
        num_threads=args.threads,
    )


if __name__ == "__main__":
    main()

