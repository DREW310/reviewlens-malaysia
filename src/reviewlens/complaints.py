"""Readable rule-based complaint categories for negative feedback."""

from __future__ import annotations

from .preprocessing import normalise_text

COMPLAINT_KEYWORDS = {
    "payment_or_transaction": (
        "payment",
        "paid",
        "transaction",
        "refund",
        "charge",
        "wallet",
        "reload",
        "money",
    ),
    "login_or_account": (
        "login",
        "log in",
        "account",
        "password",
        "verification",
        "verify",
        "otp",
        "pin",
    ),
    "transfer": ("transfer", "recipient", "beneficiary", "banking"),
    "app_performance": (
        "slow",
        "lag",
        "crash",
        "freeze",
        "frozen",
        "loading",
        "stuck",
        "bug",
        "error",
    ),
    "customer_support": (
        "support",
        "customer service",
        "help desk",
        "agent",
        "reply",
        "respond",
        "response",
    ),
}


def classify_complaint(text: str) -> str:
    """Return the strongest matching complaint category or ``other``."""
    normalised = normalise_text(text)
    tokens = set(normalised.split())
    scores: dict[str, int] = {}
    for category, keywords in COMPLAINT_KEYWORDS.items():
        scores[category] = sum(
            1 for keyword in keywords if (keyword in normalised if " " in keyword else keyword in tokens)
        )
    best_category, best_score = max(scores.items(), key=lambda item: item[1])
    return best_category if best_score else "other"
