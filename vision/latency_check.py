"""ONNX model latency benchmark on CPU.

Usage:
    python latency_check.py --model ../results/vision/vision.onnx
    python latency_check.py --model ../results/vision/vision_int8.onnx

Measures mean and p95 latency for a single inference on CPU (no GPU).
This is a proxy for Pi Zero 2 W performance (arm64 CPU-only).
The Pi will likely be 5–20× slower; this script lets you compare int8 vs fp32
on your laptop before shipping to hardware.

Output: a JSON lines record to stdout AND a CSV row appended to latency_log.csv
in the same folder as the model.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np


N_WARMUP = 5
N_RUNS   = 100
INPUT_SHAPE = (1, 3, 224, 224)


def benchmark(model_path: str) -> dict:
    try:
        import onnxruntime as ort
    except ImportError:
        raise RuntimeError("onnxruntime not installed. Run: pip install onnxruntime")

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    dummy = np.random.randn(*INPUT_SHAPE).astype(np.float32)

    # Warm-up
    for _ in range(N_WARMUP):
        sess.run(None, {inp_name: dummy})

    # Timed runs
    latencies_ms = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000)

    arr = np.array(latencies_ms)
    result = {
        "model": str(Path(model_path).resolve()),
        "n_runs": N_RUNS,
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
    }
    return result


def main():
    ap = argparse.ArgumentParser(description="CPU latency benchmark for the vision ONNX model.")
    ap.add_argument("--model", required=True, help="Path to .onnx file")
    ap.add_argument("--runs", type=int, default=N_RUNS, help=f"Number of timed runs (default {N_RUNS})")
    a = ap.parse_args()

    result = benchmark(a.model)
    print(json.dumps(result, indent=2))

    # Append to a persistent CSV in the model's folder
    log_path = Path(a.model).parent / "latency_log.csv"
    import csv, datetime
    write_header = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["timestamp", "model", "n_runs", "mean_ms", "median_ms", "p95_ms", "min_ms", "max_ms"])
        w.writerow([
            datetime.datetime.now().isoformat(),
            result["model"], result["n_runs"],
            result["mean_ms"], result["median_ms"], result["p95_ms"],
            result["min_ms"], result["max_ms"],
        ])
    print(f"\nAppended to {log_path}")


if __name__ == "__main__":
    main()
