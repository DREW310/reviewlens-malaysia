"""Pydantic request and response schemas for the API."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_BATCH_ROWS = 1_000
MAX_JSON_BATCH_ROWS = 100
MAX_TEXT_LENGTH = 5_000


class ReviewInput(BaseModel):
    """One review accepted by the JSON prediction endpoint."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)
    app_name: str | None = Field(default=None, max_length=100)
    review_date: date | None = None
    thumbs_up_count: int | None = Field(default=None, ge=0, le=10_000_000)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        """Reject whitespace-only input."""
        if not value.strip():
            raise ValueError("text must not be blank")
        return value.strip()


class BatchPredictRequest(BaseModel):
    """A small JSON review batch."""

    model_config = ConfigDict(extra="forbid")
    reviews: list[ReviewInput] = Field(min_length=1, max_length=MAX_JSON_BATCH_ROWS)


class PredictionResult(BaseModel):
    """One review prediction with document-level evidence."""

    row_number: int
    text: str
    app_name: str | None
    review_date: date | None
    thumbs_up_count: int | None
    label: str
    confidence: float
    probabilities: dict[str, float]
    negative_probability: float
    most_negative_sentence: str
    sentence_count: int
    complaint_area: str | None
    priority_score: float


class PredictResponse(BaseModel):
    """Response envelope shared by single and batch prediction."""

    results: list[PredictionResult]


class SentimentSummary(BaseModel):
    """Aggregate class counts and percentages."""

    total_reviews: int
    counts: dict[str, int]
    percentages: dict[str, float]


class AnalyseResponse(BaseModel):
    """Batch review analysis returned for a CSV upload."""

    results: list[PredictionResult]
    sentiment_summary: SentimentSummary
    prioritised_negative_reviews: list[PredictionResult]
    complaint_areas: dict[str, int]


class HealthResponse(BaseModel):
    """Application readiness response."""

    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Safe public model metadata."""

    model_name: str
    model_type: str
    model_version: str
    artifact_version: int
    supported_labels: list[str]
    training_date: str
    benchmark_macro_f1: float | None
