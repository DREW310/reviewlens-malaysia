"""Tests for group-aware data splitting."""

import pandas as pd

from reviewlens.split import create_grouped_splits, shared_group_counts, split_summary


def grouped_fixture() -> pd.DataFrame:
    rows = []
    labels = ("negative", "neutral", "positive")
    for label in labels:
        for group_index in range(15):
            group = f"{label}-{group_index}"
            rows.append({"review_group": group, "text": f"{label} example {group_index}", "label": label})
            if group_index < 3:
                rows.append(
                    {"review_group": group, "text": f"second {label} sentence {group_index}", "label": label}
                )
    return pd.DataFrame(rows)


def test_grouped_split_has_no_review_overlap() -> None:
    split_frame = create_grouped_splits(grouped_fixture())
    assert shared_group_counts(split_frame) == {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0,
    }


def test_grouped_split_records_rows_groups_and_classes() -> None:
    summary = split_summary(create_grouped_splits(grouped_fixture()))
    assert sum(summary[name]["rows"] for name in ("train", "validation", "test")) == 54
    for split_name in ("train", "validation", "test"):
        assert summary[split_name]["review_groups"] > 0
        assert set(summary[split_name]["class_counts"]) == {"negative", "neutral", "positive"}
