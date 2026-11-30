"""Tests for complaint, priority, and service output behaviour."""

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from reviewlens.complaints import classify_complaint
from reviewlens.inference import InferenceEngine
from reviewlens.priority import priority_score
from reviewlens.service import ReviewLensService


def test_complaint_rules_are_readable_and_focused() -> None:
    assert classify_complaint("Payment failed and the refund is missing") == "payment_or_transaction"
    assert classify_complaint("The app keeps crashing while loading") == "app_performance"
    assert classify_complaint("A vague complaint") == "other"


def test_priority_falls_back_to_negative_probability() -> None:
    assert priority_score(0.73) == 0.73


def test_priority_uses_available_optional_signals() -> None:
    score = priority_score(
        0.8,
        thumbs_up_count=50,
        review_date="2026-11-29",
        now=datetime(2026, 11, 30, tzinfo=UTC),
    )
    assert 0.8 < score <= 1.0


def test_service_returns_batch_summary(artifact_paths: tuple[Path, Path]) -> None:
    service = ReviewLensService(InferenceEngine(*artifact_paths))
    frame = pd.DataFrame(
        {
            "text": ["Payment failed badly.", "The transfer completed quickly."],
            "thumbs_up_count": [5, 0],
        }
    )
    analysis = service.analyse_frame(frame)
    assert analysis.sentiment_summary.total_reviews == 2
    assert sum(analysis.sentiment_summary.counts.values()) == 2
    assert len(analysis.results) == 2
