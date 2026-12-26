"""Tokenization shared by the lexical stubs and the conflict scope guard."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
_SENTENCE_END = re.compile(r"(?<=[.!?\u0964])[\"')\]\u2019\u201d]*\s+(?=[^\s])|\n+")
_ABBREVIATION = re.compile(r"\b(?:Rs|No|Dr|Mr|Ms|Mrs|vs|etc|Ltd|Inc|Sec|Art|e\.g|i\.e)\.$")
NAME = re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b")  # two-word names; used by the stubs
_YEAR = re.compile(r"\b(?:FY\s?)?((?:19|20)\d{2})\b", re.IGNORECASE)

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "much",
        "many",
    ]
)


def tokens(text: str) -> list[str]:
    return [t.replace(",", "") for t in _TOKEN.findall(text.lower())]


def content_tokens(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in STOPWORDS}


def is_number(token: str) -> bool:
    return token[0].isdigit()


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation and newlines, keeping decimals and abbreviations whole."""
    sentences: list[str] = []
    for part in (p.strip() for p in _SENTENCE_END.split(text)):
        if not part:
            continue
        if sentences and _ABBREVIATION.search(sentences[-1]):
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    return sentences


def years(text: str) -> set[str]:
    return set(_YEAR.findall(text))


def overlap(needle: set[str], haystack: set[str]) -> float:
    """Share of ``needle`` found in ``haystack``."""
    return len(needle & haystack) / len(needle) if needle else 0.0
