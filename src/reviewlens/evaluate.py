"""Evaluate the fitted pipeline once on the untouched grouped test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from . import RANDOM_SEED, SUPPORTED_LABELS
from .split import split_summary, validate_grouped_splits

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def grouped_bootstrap_macro_f1(
    frame: pd.DataFrame,
    predicted: np.ndarray,
    *,
    repetitions: int = 2_000,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Bootstrap review groups so repeated sentences remain dependent."""
    evaluated = frame.reset_index(drop=True).copy()
    evaluated["predicted"] = predicted
    group_names = evaluated["review_group"].unique()
    group_indices = {
        group: evaluated.index[evaluated["review_group"] == group].to_numpy() for group in group_names
    }
    random = np.random.default_rng(seed)
    scores = []
    for _ in range(repetitions):
        sampled_groups = random.choice(group_names, size=len(group_names), replace=True)
        sampled_indices = np.concatenate([group_indices[group] for group in sampled_groups])
        sample = evaluated.iloc[sampled_indices]
        scores.append(
            f1_score(
                sample["label"],
                sample["predicted"],
                labels=SUPPORTED_LABELS,
                average="macro",
                zero_division=0,
            )
        )
    lower, upper = np.percentile(scores, [2.5, 97.5])
    return float(lower), float(upper)


def evaluate_model(
    split_path: Path,
    model_path: Path,
    metadata_path: Path,
    training_report_path: Path,
    metrics_path: Path,
    confusion_figure_path: Path,
) -> dict[str, Any]:
    """Predict the final test partition and persist aggregate evidence only."""
    frame = pd.read_csv(split_path)
    validate_grouped_splits(frame)
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    pipeline = joblib.load(model_path)
    predicted = np.asarray(pipeline.predict(test["text"]))
    macro_f1 = float(f1_score(test["label"], predicted, labels=SUPPORTED_LABELS, average="macro"))
    accuracy = float(accuracy_score(test["label"], predicted))
    report = classification_report(
        test["label"],
        predicted,
        labels=SUPPORTED_LABELS,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(test["label"], predicted, labels=SUPPORTED_LABELS)
    confidence_interval = grouped_bootstrap_macro_f1(test, predicted)
    training_report = json.loads(training_report_path.read_text(encoding="utf-8"))

    metrics = {
        "model_name": training_report["selected_model"],
        "test_macro_f1": macro_f1,
        "test_macro_f1_95_ci": {
            "lower": confidence_interval[0],
            "upper": confidence_interval[1],
            "method": "2,000-repetition review-group bootstrap",
        },
        "test_accuracy": accuracy,
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in SUPPORTED_LABELS
        },
        "confusion_matrix_labels": list(SUPPORTED_LABELS),
        "confusion_matrix": matrix.tolist(),
        "test_rows": int(len(test)),
        "test_review_groups": int(test["review_group"].nunique()),
        "artifact_size_bytes": model_path.stat().st_size,
        "split_summary": split_summary(frame),
        "validation_comparison": {
            name: {
                "macro_f1": values["validation_macro_f1"],
                "accuracy": values["validation_accuracy"],
            }
            for name, values in training_report["candidates"].items()
        },
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    display = ConfusionMatrixDisplay(matrix, display_labels=SUPPORTED_LABELS)
    display.plot(cmap="Blues", colorbar=False)
    display.ax_.set_title("Grouped test confusion matrix")
    display.figure_.tight_layout()
    confusion_figure_path.parent.mkdir(parents=True, exist_ok=True)
    display.figure_.savefig(confusion_figure_path, dpi=180)
    plt.close(display.figure_)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["test_macro_f1"] = macro_f1
    metadata["test_macro_f1_95_ci"] = [confidence_interval[0], confidence_interval[1]]
    metadata["artifact_size_bytes"] = model_path.stat().st_size
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    """Parse final-evaluation arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=Path("data/private/training_splits.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/model_metadata.json"))
    parser.add_argument("--training-report", type=Path, default=Path("reports/training.json"))
    parser.add_argument("--metrics", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--figure", type=Path, default=Path("reports/figures/confusion_matrix.png"))
    return parser.parse_args()


def main() -> None:
    """Run the single final test evaluation."""
    args = parse_args()
    metrics = evaluate_model(
        args.splits,
        args.model,
        args.metadata,
        args.training_report,
        args.metrics,
        args.figure,
    )
    interval = metrics["test_macro_f1_95_ci"]
    print(
        f"Test macro-F1 {metrics['test_macro_f1']:.4f} "
        f"(95% CI {interval['lower']:.4f}-{interval['upper']:.4f})."
    )


if __name__ == "__main__":
    main()
