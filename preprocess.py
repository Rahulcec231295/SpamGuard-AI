"""
Shared text preprocessing for training and inference.

The same cleaning steps must run before TF-IDF in both train_model.py
and predict.py so the vectorizer sees a consistent text format.
"""

from __future__ import annotations

import re


# Compiled once for speed when scoring many messages.
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_NON_LETTERS_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize a message for TF-IDF.

    Steps:
    1. Coerce to string and lowercase.
    2. Strip URLs and email addresses.
    3. Keep letters and spaces only.
    4. Collapse extra whitespace.
    """
    if text is None:
        return ""

    cleaned = str(text).lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _NON_LETTERS_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned
