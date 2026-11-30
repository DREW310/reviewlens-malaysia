"""Shared lightweight model fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest

from reviewlens.train import LOGISTIC_MODEL_NAME, make_pipeline

TRAINING_ROWS = [
    ("Payment failed and the transaction is missing.", "negative"),
    ("Login failed and the account is locked.", "negative"),
    ("The app is slow and keeps crashing.", "negative"),
    ("Support did not reply to my complaint.", "negative"),
    ("Transfer failed with an error message.", "negative"),
    ("The update is terrible and freezes often.", "negative"),
    ("The app works for basic balance checks.", "neutral"),
    ("The service is okay for occasional use.", "neutral"),
    ("Payment works but the screen is ordinary.", "neutral"),
    ("The transfer is pending without more information.", "neutral"),
    ("Login works although verification takes time.", "neutral"),
    ("The interface is acceptable and simple.", "neutral"),
    ("Payment was quick and worked perfectly.", "positive"),
    ("Login is easy and the app is reliable.", "positive"),
    ("The transfer completed quickly and smoothly.", "positive"),
    ("Support replied quickly and solved the issue.", "positive"),
    ("The app is fast and easy to use.", "positive"),
    ("The update is excellent and navigation is clear.", "positive"),
]


@pytest.fixture
def artifact_paths(tmp_path: Path) -> tuple[Path, Path]:
    """Create a tiny fitted pipeline without training the production model."""
    pipeline = make_pipeline(LOGISTIC_MODEL_NAME)
    texts, labels = zip(*TRAINING_ROWS, strict=True)
    pipeline.fit(list(texts), list(labels))
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "model_metadata.json"
    joblib.dump(pipeline, model_path)
    metadata_path.write_text(
        json.dumps(
            {
                "model_name": LOGISTIC_MODEL_NAME,
                "model_type": "TF-IDF with Logistic Regression",
                "model_version": "test",
                "artifact_version": 1,
                "supported_labels": ["negative", "neutral", "positive"],
                "training_date": "2026-11-30",
                "test_macro_f1": 0.5,
            }
        ),
        encoding="utf-8",
    )
    return model_path, metadata_path
