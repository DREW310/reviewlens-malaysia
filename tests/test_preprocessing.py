"""Tests for text preprocessing."""

from reviewlens.preprocessing import normalise_text, split_sentences


def test_normalise_text_preserves_sentiment_tokens() -> None:
    value = normalise_text("I CAN'T pay!!! 😡 See https://example.test and me@example.test")
    assert value == "i can not pay negative_emoji see url_token and email_token"


def test_split_sentences_handles_full_review() -> None:
    assert split_sentences("Payment failed. Support replied later; It is fixed now!") == [
        "Payment failed.",
        "Support replied later",
        "It is fixed now!",
    ]
