"""Prepare and validate the private modelling table."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from . import SUPPORTED_LABELS
from .preprocessing import normalise_text

PRIVATE_COLUMNS = ("review_group", "text", "label")
SOURCE_COLUMNS = {"review_id", "raw_text", "label"}
DIRECT_IDENTIFIER_COLUMNS = {
    "review_id",
    "user_name",
    "assigned_auditor",
    "audited_by",
    "audit_notes",
    "package_id",
    "original_review_text",
}


def anonymise_review_group(review_id: str) -> str:
    """Create a one-way group key without retaining the source identifier."""
    value = f"reviewlens-group-v1:{review_id}".encode()
    return hashlib.sha256(value).hexdigest()


def validate_training_table(frame: pd.DataFrame) -> None:
    """Validate the fields that are genuinely required for modelling."""
    missing = set(PRIVATE_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Training data is missing required columns: {sorted(missing)}")
    present_identifiers = DIRECT_IDENTIFIER_COLUMNS.intersection(frame.columns)
    if present_identifiers:
        raise ValueError(f"Direct identifier columns remain: {sorted(present_identifiers)}")
    if frame[list(PRIVATE_COLUMNS)].isna().any().any():
        raise ValueError("Training data contains missing required values.")
    if frame["text"].astype(str).str.strip().eq("").any():
        raise ValueError("Training data contains empty text.")
    labels = set(frame["label"].astype(str))
    if not labels.issubset(SUPPORTED_LABELS):
        raise ValueError(f"Training data contains invalid labels: {sorted(labels)}")
    if frame["review_group"].astype(str).str.strip().eq("").any():
        raise ValueError("Every row must have an anonymised review group.")
    normalised = frame["text"].astype(str).map(normalise_text)
    duplicate_count = int(normalised.duplicated().sum())
    if duplicate_count:
        raise ValueError(f"Training data contains {duplicate_count} duplicate normalised texts.")


def prepare_private_training_data(source_path: Path, output_path: Path) -> pd.DataFrame:
    """Reduce the audited source CSV to an identifier-free private table."""
    source = pd.read_csv(source_path)
    missing = SOURCE_COLUMNS.difference(source.columns)
    if missing:
        raise ValueError(f"Source data is missing required columns: {sorted(missing)}")
    review_ids = source["review_id"]
    if review_ids.isna().any() or review_ids.astype(str).str.strip().eq("").any():
        raise ValueError("Source data contains a missing review_id.")
    if source[["raw_text", "label"]].isna().any().any():
        raise ValueError("Source data contains missing required values.")
    output = pd.DataFrame(
        {
            "review_group": source["review_id"].astype(str).map(anonymise_review_group),
            "text": source["raw_text"].astype(str).str.strip(),
            "label": source["label"].astype(str).str.strip().str.lower(),
        }
    )
    validate_training_table(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output


def parse_args() -> argparse.Namespace:
    """Parse the private-data preparation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Private audited source CSV.")
    parser.add_argument("--output", type=Path, default=Path("data/private/training.csv"))
    return parser.parse_args()


def main() -> None:
    """Prepare the local private training CSV."""
    args = parse_args()
    output = prepare_private_training_data(args.source, args.output)
    print(f"Prepared {len(output)} private rows with {output['review_group'].nunique()} review groups.")


if __name__ == "__main__":
    main()
