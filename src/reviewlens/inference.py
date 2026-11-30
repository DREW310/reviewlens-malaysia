"""Load the saved pipeline and run sentence-aware review inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .preprocessing import split_sentences


class InferenceEngine:
    """Small stateful wrapper around the fitted scikit-learn pipeline."""

    def __init__(self, model_path: Path, metadata_path: Path) -> None:
        self.pipeline = joblib.load(model_path)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        model = self.pipeline.named_steps["model"]
        self.classes = [str(label) for label in model.classes_]
        if not hasattr(self.pipeline, "predict_proba"):
            raise TypeError("The deployed pipeline must provide predict_proba().")

    def predict_review(self, text: str) -> dict[str, Any]:
        """Average sentence probabilities and retain the most negative sentence."""
        return self.predict_batch([text])[0]

    def _aggregate_review(
        self,
        sentences: list[str],
        sentence_probabilities: np.ndarray,
    ) -> dict[str, Any]:
        """Aggregate sentence probabilities into one document result."""
        review_probabilities = sentence_probabilities.mean(axis=0)
        predicted_index = int(review_probabilities.argmax())
        negative_index = self.classes.index("negative")
        most_negative_index = int(sentence_probabilities[:, negative_index].argmax())
        return {
            "label": self.classes[predicted_index],
            "confidence": float(review_probabilities[predicted_index]),
            "probabilities": {
                label: float(review_probabilities[index]) for index, label in enumerate(self.classes)
            },
            "most_negative_sentence": sentences[most_negative_index],
            "sentence_count": len(sentences),
        }

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Predict full reviews with one vectorised pipeline call."""
        sentence_lists = [split_sentences(text) for text in texts]
        if any(not sentences for sentences in sentence_lists):
            raise ValueError("Review text must not be empty.")
        flattened = [sentence for sentences in sentence_lists for sentence in sentences]
        all_probabilities = np.asarray(self.pipeline.predict_proba(flattened), dtype=float)
        results = []
        offset = 0
        for sentences in sentence_lists:
            end = offset + len(sentences)
            results.append(self._aggregate_review(sentences, all_probabilities[offset:end]))
            offset = end
        return results

    def safe_model_info(self) -> dict[str, Any]:
        """Expose model metadata without paths or private training details."""
        return {
            "model_name": self.metadata["model_name"],
            "model_type": self.metadata["model_type"],
            "model_version": self.metadata["model_version"],
            "artifact_version": self.metadata["artifact_version"],
            "supported_labels": self.metadata["supported_labels"],
            "training_date": self.metadata["training_date"],
            "benchmark_macro_f1": self.metadata.get("test_macro_f1"),
        }
