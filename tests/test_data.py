"""Tests for private-data preparation and validation."""

from pathlib import Path

import pandas as pd
import pytest

from reviewlens.data import prepare_private_training_data, validate_training_table


def test_prepare_data_removes_direct_identifiers(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    output = tmp_path / "private.csv"
    pd.DataFrame(
        {
            "review_id": ["source-1", "source-2", "source-3"],
            "user_name": ["person-a", "person-b", "person-c"],
            "assigned_auditor": ["auditor", "auditor", "auditor"],
            "raw_text": ["Bad payment experience", "It is acceptable", "Very useful app"],
            "label": ["negative", "neutral", "positive"],
        }
    ).to_csv(source, index=False)

    prepared = prepare_private_training_data(source, output)

    assert list(prepared.columns) == ["review_group", "text", "label"]
    assert "source-1" not in prepared.to_csv(index=False)
    assert prepared["review_group"].str.fullmatch(r"[0-9a-f]{64}").all()


def test_prepare_data_requires_source_columns(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    pd.DataFrame({"raw_text": ["Missing a group"], "label": ["neutral"]}).to_csv(source, index=False)
    with pytest.raises(ValueError, match="review_id"):
        prepare_private_training_data(source, tmp_path / "output.csv")


def test_prepare_data_rejects_blank_review_id(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    pd.DataFrame(
        {
            "review_id": ["  "],
            "raw_text": ["A valid review"],
            "label": ["neutral"],
        }
    ).to_csv(source, index=False)
    with pytest.raises(ValueError, match="missing review_id"):
        prepare_private_training_data(source, tmp_path / "output.csv")


def test_training_validation_rejects_invalid_label() -> None:
    frame = pd.DataFrame({"review_group": ["a"], "text": ["Example"], "label": ["mixed"]})
    with pytest.raises(ValueError, match="invalid labels"):
        validate_training_table(frame)


def test_training_validation_identifies_duplicate_normalised_text() -> None:
    frame = pd.DataFrame(
        {
            "review_group": ["a", "b"],
            "text": ["Payment FAILED!!!", "payment failed"],
            "label": ["negative", "negative"],
        }
    )
    with pytest.raises(ValueError, match="duplicate normalised"):
        validate_training_table(frame)
