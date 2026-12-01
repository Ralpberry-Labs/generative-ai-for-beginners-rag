"""Lesson 9: measuring retrieval and answers."""
from __future__ import annotations


def hit_at_k(retrieved_sources: list[str], relevant: str, k: int) -> float:
    """1.0 if the relevant source appears in the top k results, else 0.0."""
    return 1.0 if relevant in retrieved_sources[:k] else 0.0


def recall_at_k(retrieved_sources: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant sources found in the top k."""
    if not relevant:
        return 0.0
    return len(relevant & set(retrieved_sources[:k])) / len(relevant)


def mrr(retrieved_sources: list[str], relevant: str) -> float:
    """Reciprocal rank of the first relevant result (0 if not found)."""
    for i, s in enumerate(retrieved_sources, start=1):
        if s == relevant:
            return 1.0 / i
    return 0.0


def contains_all(answer: str, expected: list[str]) -> bool:
    a = answer.lower()
    return all(e.lower() in a for e in expected)


def has_citation(answer: str) -> bool:
    import re
    return bool(re.search(r"\[\d+\]", answer))
