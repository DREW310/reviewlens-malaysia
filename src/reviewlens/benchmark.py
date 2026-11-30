"""Measure local model loading and inference latency."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

from .inference import InferenceEngine

SINGLE_REPETITIONS = 100
BATCH_REPETITIONS = 30
LOAD_REPETITIONS = 10
SAMPLE_REVIEWS = [
    "Payment failed and support has not replied.",
    "The transfer completed quickly and the receipt was clear.",
    "The app works, but the account screen could be easier to understand.",
    "Login keeps looping after I enter the verification code.",
]


def _latency_summary(samples: list[float]) -> dict[str, float]:
    return {
        "median_ms": round(median(samples) * 1_000, 4),
        "p95_ms": round(float(np.percentile(samples, 95)) * 1_000, 4),
    }


def run_benchmark(model_path: Path, metadata_path: Path) -> dict[str, object]:
    """Return repeatable local latency and artifact measurements."""
    load_samples = []
    for _ in range(LOAD_REPETITIONS):
        started = time.perf_counter()
        engine = InferenceEngine(model_path, metadata_path)
        load_samples.append(time.perf_counter() - started)

    engine.predict_review(SAMPLE_REVIEWS[0])
    single_samples = []
    for index in range(SINGLE_REPETITIONS):
        started = time.perf_counter()
        engine.predict_review(SAMPLE_REVIEWS[index % len(SAMPLE_REVIEWS)])
        single_samples.append(time.perf_counter() - started)

    batch = (SAMPLE_REVIEWS * 25)[:100]
    batch_samples = []
    for _ in range(BATCH_REPETITIONS):
        started = time.perf_counter()
        engine.predict_batch(batch)
        batch_samples.append(time.perf_counter() - started)

    return {
        "python_version": sys.version.split()[0],
        "model_version": engine.metadata["model_version"],
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "not reported",
        },
        "repetitions": {
            "model_load": LOAD_REPETITIONS,
            "single_review": SINGLE_REPETITIONS,
            "batch_100_reviews": BATCH_REPETITIONS,
        },
        "model_loading": _latency_summary(load_samples),
        "single_review_inference": _latency_summary(single_samples),
        "batch_100_review_inference": _latency_summary(batch_samples),
        "artifact_size_bytes": model_path.stat().st_size,
    }


def parse_args() -> argparse.Namespace:
    """Parse benchmark arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/model_metadata.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/benchmark.json"))
    return parser.parse_args()


def main() -> None:
    """Run the local benchmark and save aggregate timing evidence."""
    args = parse_args()
    results = run_benchmark(args.model, args.metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
