"""Transparent prioritisation for reviews predicted as negative."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime


def _recency_value(review_date: str | date | datetime, now: datetime) -> float:
    if isinstance(review_date, datetime):
        parsed = review_date
    elif isinstance(review_date, date):
        parsed = datetime.combine(review_date, datetime.min.time(), tzinfo=UTC)
    else:
        parsed = datetime.fromisoformat(str(review_date).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    age_days = max((now - parsed.astimezone(UTC)).total_seconds() / 86_400, 0.0)
    return math.exp(-age_days / 180.0)


def priority_score(
    negative_probability: float,
    *,
    thumbs_up_count: int | None = None,
    review_date: str | date | datetime | None = None,
    now: datetime | None = None,
) -> float:
    """Combine model confidence with optional helpfulness and recency signals."""
    probability = min(max(float(negative_probability), 0.0), 1.0)
    weighted_values = [(probability, 0.8)]
    if thumbs_up_count is not None:
        helpfulness = min(math.log1p(max(int(thumbs_up_count), 0)) / math.log1p(100), 1.0)
        weighted_values.append((helpfulness, 0.1))
    if review_date is not None:
        current_time = now or datetime.now(UTC)
        weighted_values.append((_recency_value(review_date, current_time), 0.1))
    total_weight = sum(weight for _, weight in weighted_values)
    return round(sum(value * weight for value, weight in weighted_values) / total_weight, 6)
