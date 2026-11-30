"""Text normalisation and sentence splitting shared by training and inference."""

from __future__ import annotations

import html
import re

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")
REPEATED_CHARACTER_PATTERN = re.compile(r"(.)\1{2,}")
NON_WORD_PATTERN = re.compile(r"[^a-z0-9_\s]+")
WHITESPACE_PATTERN = re.compile(r"\s+")
SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+|\s*[;•]\s*")

EMOJI_REPLACEMENTS = {
    "😀": " positive_emoji ",
    "😁": " positive_emoji ",
    "😂": " positive_emoji ",
    "🙂": " positive_emoji ",
    "😊": " positive_emoji ",
    "😍": " positive_emoji ",
    "👍": " positive_emoji ",
    "❤️": " positive_emoji ",
    "❤": " positive_emoji ",
    "😐": " neutral_emoji ",
    "😑": " neutral_emoji ",
    "😕": " negative_emoji ",
    "😞": " negative_emoji ",
    "😡": " negative_emoji ",
    "😠": " negative_emoji ",
    "👎": " negative_emoji ",
}

CONTRACTIONS = (
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"\bain't\b"), "is not"),
    (re.compile(r"\b([a-z]+)n't\b"), r"\1 not"),
)


def normalise_text(text: str) -> str:
    """Return a stable, lightweight representation for TF-IDF."""
    value = html.unescape(str(text or "")).replace("’", "'").replace("`", "'")
    value = URL_PATTERN.sub(" url_token ", value)
    value = EMAIL_PATTERN.sub(" email_token ", value)
    for symbol, replacement in EMOJI_REPLACEMENTS.items():
        value = value.replace(symbol, replacement)
    value = value.lower()
    for pattern, replacement in CONTRACTIONS:
        value = pattern.sub(replacement, value)
    value = REPEATED_CHARACTER_PATTERN.sub(r"\1\1", value)
    value = NON_WORD_PATTERN.sub(" ", value)
    return WHITESPACE_PATTERN.sub(" ", value).strip()


def split_sentences(text: str) -> list[str]:
    """Split a review into non-empty sentences for document inference."""
    compact = WHITESPACE_PATTERN.sub(" ", str(text or "")).strip()
    if not compact:
        return []
    sentences = [part.strip(" \"'") for part in SENTENCE_BOUNDARY_PATTERN.split(compact)]
    return [sentence for sentence in sentences if sentence] or [compact]
