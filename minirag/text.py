"""Tiny text utilities shared by keyword search, embeddings and evaluation."""
from __future__ import annotations

import re

STOPWORDS = frozenset("""
a an and are as at be but by can do does for from has have how i if in into is it its me my
not of on or our so than that the their them then there these they this to was we were what when
where which who why will with you your
""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[+'][a-z0-9]+)*")


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    return tokens if keep_stopwords else [t for t in tokens if t not in STOPWORDS]


def stem(token: str) -> str:
    """A deliberately crude suffix stripper: 'notebooks' -> 'notebook', 'syncing' -> 'sync'."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def terms(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text)]
