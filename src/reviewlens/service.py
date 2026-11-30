"""Application service layer for predictions and batch summaries."""

from __future__ import annotations

from collections import Counter
from datetime import date

import pandas as pd

from . import SUPPORTED_LABELS
from .complaints import classify_complaint
from .inference import InferenceEngine
from .priority import priority_score
from .schemas import (
    MAX_BATCH_ROWS,
    MAX_TEXT_LENGTH,
    AnalyseResponse,
    PredictionResult,
    ReviewInput,
    SentimentSummary,
)

OPTIONAL_INPUT_COLUMNS = ("app_name", "review_date", "thumbs_up_count")


def _optional_value(value: object) -> object | None:
    return None if pd.isna(value) or str(value).strip() == "" else value


class ReviewLensService:
    """Coordinate model inference with product-facing review analysis."""

    def __init__(self, engine: InferenceEngine) -> None:
        self.engine = engine

    def predict_reviews(self, reviews: list[ReviewInput]) -> list[PredictionResult]:
        """Predict reviews and add transparent complaint and priority fields."""
        predictions = self.engine.predict_batch([review.text for review in reviews])
        results = []
        for row_number, (review, prediction) in enumerate(zip(reviews, predictions, strict=True), start=1):
            negative_probability = prediction["probabilities"]["negative"]
            complaint_area = classify_complaint(review.text) if prediction["label"] == "negative" else None
            results.append(
                PredictionResult(
                    row_number=row_number,
                    text=review.text,
                    app_name=review.app_name,
                    review_date=review.review_date,
                    thumbs_up_count=review.thumbs_up_count,
                    label=prediction["label"],
                    confidence=prediction["confidence"],
                    probabilities=prediction["probabilities"],
                    negative_probability=negative_probability,
                    most_negative_sentence=prediction["most_negative_sentence"],
                    sentence_count=prediction["sentence_count"],
                    complaint_area=complaint_area,
                    priority_score=priority_score(
                        negative_probability,
                        thumbs_up_count=review.thumbs_up_count,
                        review_date=review.review_date,
                    ),
                )
            )
        return results

    def analyse_frame(self, frame: pd.DataFrame) -> AnalyseResponse:
        """Validate an uploaded table and return predictions plus summaries."""
        reviews = frame_to_reviews(frame)
        results = self.predict_reviews(reviews)
        counts = Counter(result.label for result in results)
        total = len(results)
        summary = SentimentSummary(
            total_reviews=total,
            counts={label: counts.get(label, 0) for label in SUPPORTED_LABELS},
            percentages={label: round(counts.get(label, 0) / total, 6) for label in SUPPORTED_LABELS},
        )
        negatives = sorted(
            (result for result in results if result.label == "negative"),
            key=lambda result: result.priority_score,
            reverse=True,
        )
        complaint_counts = Counter(result.complaint_area for result in negatives if result.complaint_area)
        return AnalyseResponse(
            results=results,
            sentiment_summary=summary,
            prioritised_negative_reviews=negatives,
            complaint_areas=dict(sorted(complaint_counts.items(), key=lambda item: (-item[1], item[0]))),
        )


def frame_to_reviews(frame: pd.DataFrame) -> list[ReviewInput]:
    """Convert the documented CSV schema into validated request objects."""
    if "text" not in frame.columns:
        raise ValueError("CSV must contain the required 'text' column.")
    if frame.empty:
        raise ValueError("CSV must contain at least one review.")
    if len(frame) > MAX_BATCH_ROWS:
        raise ValueError(f"CSV exceeds the {MAX_BATCH_ROWS}-row limit.")
    reviews = []
    for row_index, row in frame.iterrows():
        text = str(row["text"]).strip() if not pd.isna(row["text"]) else ""
        if not text:
            raise ValueError(f"CSV row {row_index + 2} has empty review text.")
        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError(f"CSV row {row_index + 2} exceeds {MAX_TEXT_LENGTH} characters.")
        optional = {column: _optional_value(row.get(column)) for column in OPTIONAL_INPUT_COLUMNS}
        if optional["thumbs_up_count"] is not None:
            try:
                helpfulness = float(optional["thumbs_up_count"])
                if not helpfulness.is_integer():
                    raise ValueError
                optional["thumbs_up_count"] = int(helpfulness)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV row {row_index + 2} has an invalid thumbs_up_count.") from exc
        if optional["review_date"] is not None:
            try:
                optional["review_date"] = date.fromisoformat(str(optional["review_date"]))
            except ValueError as exc:
                raise ValueError(f"CSV row {row_index + 2} has an invalid review_date.") from exc
        reviews.append(ReviewInput(text=text, **optional))
    return reviews
