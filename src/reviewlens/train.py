"""Select a compact sentiment model and fit it on development data."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import MODEL_VERSION, RANDOM_SEED, SUPPORTED_LABELS
from .data import validate_training_table
from .preprocessing import normalise_text
from .split import create_grouped_splits, grouped_holdout, split_summary

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

LOGISTIC_MODEL_NAME = "tfidf_logistic_regression"
SVM_MODEL_NAME = "tfidf_linear_svm"
CALIBRATED_SVM_MODEL_NAME = "tfidf_calibrated_linear_svm"
DUMMY_MODEL_NAME = "dummy_most_frequent"
MAX_VALIDATION_GAP = 0.02


def make_pipeline(model_name: str) -> Pipeline:
    """Build one of the three deliberately small model candidates."""
    vectorizer = TfidfVectorizer(
        preprocessor=normalise_text,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        max_features=10_000,
        sublinear_tf=True,
    )
    estimators = {
        DUMMY_MODEL_NAME: DummyClassifier(strategy="most_frequent"),
        LOGISTIC_MODEL_NAME: LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2_000,
            random_state=RANDOM_SEED,
        ),
        SVM_MODEL_NAME: LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_SEED),
    }
    if model_name not in estimators:
        raise ValueError(f"Unknown model candidate: {model_name}")
    return Pipeline([("tfidf", vectorizer), ("model", estimators[model_name])])


def evaluate_candidate(
    pipeline: Pipeline,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    *,
    fit: bool = True,
) -> dict[str, Any]:
    """Fit on training rows and report validation-only model-selection metrics."""
    if fit:
        pipeline.fit(train_frame["text"], train_frame["label"])
    predicted = pipeline.predict(validation_frame["text"])
    return {
        "validation_macro_f1": float(
            f1_score(validation_frame["label"], predicted, labels=SUPPORTED_LABELS, average="macro")
        ),
        "validation_accuracy": float(accuracy_score(validation_frame["label"], predicted)),
        "validation_report": classification_report(
            validation_frame["label"],
            predicted,
            labels=SUPPORTED_LABELS,
            output_dict=True,
            zero_division=0,
        ),
        "validation_confusion_matrix": confusion_matrix(
            validation_frame["label"], predicted, labels=SUPPORTED_LABELS
        ).tolist(),
        "supports_probabilities": hasattr(pipeline, "predict_proba"),
    }


def fit_calibrated_svm(frame: pd.DataFrame, *, seed: int) -> Pipeline:
    """Fit Linear SVM and sigmoid calibration on disjoint review groups."""
    base_frame, calibration_frame = grouped_holdout(frame, n_splits=5, seed=seed)
    base_pipeline = make_pipeline(SVM_MODEL_NAME)
    base_pipeline.fit(base_frame["text"], base_frame["label"])
    calibrated = CalibratedClassifierCV(FrozenEstimator(base_pipeline), method="sigmoid")
    calibrated.fit(calibration_frame["text"], calibration_frame["label"])
    return Pipeline([("model", calibrated)])


def select_deployment_model(results: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """Prefer calibrated probabilities when Logistic Regression is competitive."""
    deployable = (LOGISTIC_MODEL_NAME, CALIBRATED_SVM_MODEL_NAME)
    best_name = max(deployable, key=lambda name: results[name]["validation_macro_f1"])
    best_score = float(results[best_name]["validation_macro_f1"])
    logistic_score = float(results[LOGISTIC_MODEL_NAME]["validation_macro_f1"])
    gap = best_score - logistic_score
    if gap <= MAX_VALIDATION_GAP:
        reason = (
            f"Selected Logistic Regression because its validation macro-F1 was within {gap:.4f} "
            "of the calibrated SVM and it is simpler to deploy."
        )
        return LOGISTIC_MODEL_NAME, reason
    reason = (
        f"Selected Linear SVM because its calibrated validation macro-F1 exceeded Logistic Regression "
        f"by {gap:.4f}; sigmoid calibration used a group-disjoint subset of training data."
    )
    return CALIBRATED_SVM_MODEL_NAME, reason


def _training_data_hash(frame: pd.DataFrame) -> str:
    ordered = frame[["review_group", "text", "label"]].sort_values(["review_group", "text", "label"])
    payload = ordered.to_csv(index=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _package_versions() -> dict[str, str]:
    packages = ("joblib", "numpy", "pandas", "scikit-learn")
    return {name: importlib.metadata.version(name) for name in packages}


def _save_comparison_figure(results: dict[str, dict[str, Any]], output_path: Path) -> None:
    labels = list(results)
    scores = [results[name]["validation_macro_f1"] for name in labels]
    display_names = {
        DUMMY_MODEL_NAME: "Dummy Most Frequent",
        LOGISTIC_MODEL_NAME: "Logistic Regression",
        CALIBRATED_SVM_MODEL_NAME: "Calibrated Linear SVM",
    }
    display_labels = [display_names[name] for name in labels]
    figure, axis = plt.subplots(figsize=(8, 4.8))
    bars = axis.bar(display_labels, scores, color=["#94a3b8", "#2563eb", "#0f766e"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Validation macro-F1")
    axis.set_title("Grouped validation model comparison")
    axis.grid(axis="y", alpha=0.2)
    axis.bar_label(bars, labels=[f"{score:.3f}" for score in scores], padding=3)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def train_model(
    data_path: Path,
    split_path: Path,
    model_path: Path,
    metadata_path: Path,
    training_report_path: Path,
    comparison_figure_path: Path,
) -> dict[str, Any]:
    """Run group-aware selection, then fit the chosen model on development rows."""
    frame = pd.read_csv(data_path)
    validate_training_table(frame)
    split_frame = create_grouped_splits(frame)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_frame.to_csv(split_path, index=False)

    train_frame = split_frame[split_frame["split"] == "train"]
    validation_frame = split_frame[split_frame["split"] == "validation"]
    results = {
        name: evaluate_candidate(make_pipeline(name), train_frame, validation_frame)
        for name in (DUMMY_MODEL_NAME, LOGISTIC_MODEL_NAME)
    }
    calibrated_svm = fit_calibrated_svm(train_frame, seed=RANDOM_SEED + 2)
    results[CALIBRATED_SVM_MODEL_NAME] = evaluate_candidate(
        calibrated_svm, train_frame, validation_frame, fit=False
    )
    selected_name, selection_reason = select_deployment_model(results)

    development = split_frame[split_frame["split"].isin(("train", "validation"))]
    if selected_name == CALIBRATED_SVM_MODEL_NAME:
        pipeline = fit_calibrated_svm(development, seed=RANDOM_SEED + 3)
        model_type = "TF-IDF with calibrated Linear SVM"
    else:
        pipeline = make_pipeline(selected_name)
        pipeline.fit(development["text"], development["label"])
        model_type = "TF-IDF with Logistic Regression"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    created_at = datetime.now(UTC)
    metadata = {
        "model_name": selected_name,
        "model_type": model_type,
        "model_version": MODEL_VERSION,
        "artifact_version": 1,
        "training_data_sha256": _training_data_hash(frame),
        "split_seed": RANDOM_SEED,
        "supported_labels": list(SUPPORTED_LABELS),
        "training_date": created_at.date().isoformat(),
        "creation_timestamp": created_at.isoformat(),
        "artifact_size_bytes": model_path.stat().st_size,
        "package_versions": _package_versions(),
        "selection_reason": selection_reason,
        "test_macro_f1": None,
        "test_macro_f1_95_ci": None,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report = {
        "random_seed": RANDOM_SEED,
        "selection_metric": "grouped validation macro-F1",
        "split_summary": split_summary(split_frame),
        "candidates": results,
        "selected_model": selected_name,
        "selection_reason": selection_reason,
    }
    training_report_path.parent.mkdir(parents=True, exist_ok=True)
    training_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_comparison_figure(results, comparison_figure_path)
    return report


def parse_args() -> argparse.Namespace:
    """Parse model-training arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/private/training.csv"))
    parser.add_argument("--splits", type=Path, default=Path("data/private/training_splits.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/model_metadata.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/training.json"))
    parser.add_argument("--figure", type=Path, default=Path("reports/figures/model_comparison.png"))
    return parser.parse_args()


def main() -> None:
    """Train the selected deployable model."""
    args = parse_args()
    report = train_model(args.data, args.splits, args.model, args.metadata, args.report, args.figure)
    selected = report["selected_model"]
    score = report["candidates"][selected]["validation_macro_f1"]
    print(f"Selected {selected} with grouped validation macro-F1 {score:.4f}.")


if __name__ == "__main__":
    main()
