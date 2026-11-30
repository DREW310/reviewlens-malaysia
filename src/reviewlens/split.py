"""Group-aware train, validation, and test splitting."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import RANDOM_SEED, SUPPORTED_LABELS

SPLIT_NAMES = ("train", "validation", "test")


def _fold_score(labels: pd.Series, validation_indices: np.ndarray, target_fraction: float) -> float:
    overall = labels.value_counts(normalize=True)
    selected = labels.iloc[validation_indices].value_counts(normalize=True)
    class_error = sum(
        abs(float(selected.get(label, 0)) - float(overall.get(label, 0))) for label in SUPPORTED_LABELS
    )
    size_error = abs((len(validation_indices) / len(labels)) - target_fraction)
    return class_error + size_error


def _best_group_fold(
    frame: pd.DataFrame,
    *,
    n_splits: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(frame["text"], frame["label"], groups=frame["review_group"]))
    target_fraction = 1 / n_splits
    return min(folds, key=lambda pair: _fold_score(frame["label"], pair[1], target_fraction))


def create_grouped_splits(frame: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Assign approximately 64/16/20 percent splits without group overlap."""
    output = frame.copy().reset_index(drop=True)
    output["split"] = ""

    development_indices, test_indices = _best_group_fold(output, n_splits=5, seed=seed)
    development = output.iloc[development_indices].reset_index(names="source_index")
    train_local, validation_local = _best_group_fold(development, n_splits=5, seed=seed + 1)

    train_indices = development.iloc[train_local]["source_index"].to_numpy()
    validation_indices = development.iloc[validation_local]["source_index"].to_numpy()
    output.loc[train_indices, "split"] = "train"
    output.loc[validation_indices, "split"] = "validation"
    output.loc[test_indices, "split"] = "test"
    validate_grouped_splits(output)
    return output


def grouped_holdout(
    frame: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return group-disjoint fit and holdout partitions."""
    fit_indices, holdout_indices = _best_group_fold(
        frame.reset_index(drop=True), n_splits=n_splits, seed=seed
    )
    reset = frame.reset_index(drop=True)
    return reset.iloc[fit_indices].copy(), reset.iloc[holdout_indices].copy()


def validate_grouped_splits(frame: pd.DataFrame) -> None:
    """Reject missing splits or review groups shared across partitions."""
    if set(frame["split"]) != set(SPLIT_NAMES):
        raise ValueError(f"Expected splits {SPLIT_NAMES}, found {sorted(set(frame['split']))}")
    groups = {
        split_name: set(frame.loc[frame["split"] == split_name, "review_group"]) for split_name in SPLIT_NAMES
    }
    overlaps = {
        f"{left}_{right}": len(groups[left].intersection(groups[right]))
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
    }
    if any(overlaps.values()):
        raise ValueError(f"Review groups cross splits: {overlaps}")


def split_summary(frame: pd.DataFrame) -> dict[str, object]:
    """Return row, group, and class counts for each split."""
    summary: dict[str, object] = {}
    for split_name in SPLIT_NAMES:
        part = frame[frame["split"] == split_name]
        summary[split_name] = {
            "rows": int(len(part)),
            "review_groups": int(part["review_group"].nunique()),
            "class_counts": {label: int((part["label"] == label).sum()) for label in SUPPORTED_LABELS},
        }
    summary["shared_review_groups"] = shared_group_counts(frame)
    return summary


def shared_group_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Count pairwise group intersections for reporting and tests."""
    groups: dict[str, set[str]] = {
        name: set(frame.loc[frame["split"] == name, "review_group"].astype(str)) for name in SPLIT_NAMES
    }
    pairs: Iterable[tuple[str, str]] = (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    )
    return {f"{left}_{right}": len(groups[left] & groups[right]) for left, right in pairs}
