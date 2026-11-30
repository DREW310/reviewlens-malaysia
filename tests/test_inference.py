"""Tests for saved-model inference."""

from pathlib import Path

from reviewlens.inference import InferenceEngine


def test_saved_model_loads_and_predicts(artifact_paths: tuple[Path, Path]) -> None:
    engine = InferenceEngine(*artifact_paths)
    result = engine.predict_review("Payment failed and the app crashed.")
    assert result["label"] in {"negative", "neutral", "positive"}
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-9


def test_batch_and_sentence_aggregation(artifact_paths: tuple[Path, Path]) -> None:
    engine = InferenceEngine(*artifact_paths)
    results = engine.predict_batch(
        [
            "Payment failed. The transfer is missing.",
            "The transfer completed quickly.",
        ]
    )
    assert len(results) == 2
    assert results[0]["sentence_count"] == 2
    assert results[0]["most_negative_sentence"] in {
        "Payment failed.",
        "The transfer is missing.",
    }
