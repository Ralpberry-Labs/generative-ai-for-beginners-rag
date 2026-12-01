"""All the lessons together: load -> chunk -> index -> retrieve -> rerank -> prompt -> answer."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .bm25 import BM25Index
from .chunking import chunk_markdown
from .documents import Chunk, load_folder
from .embeddings import HashingEmbedder
from .hybrid import reciprocal_rank_fusion
from .llm import extractive_answer
from .prompting import build_prompt
from .rerank import overlap_rerank
from .vectorstore import VectorStore


@dataclass
class Answer:
    text: str
    sources: list[Chunk]
    prompt: tuple[str, str]


class RAG:
    def __init__(self, folder: str | Path, embedder=None, llm=None, mode: str = "hybrid"):
        if mode not in {"bm25", "vector", "hybrid"}:
            raise ValueError("mode must be bm25, vector or hybrid")
        self.mode, self.llm = mode, llm
        self.docs = load_folder(folder)
        self.chunks = [c for d in self.docs for c in chunk_markdown(d)]
        self.bm25 = BM25Index(self.chunks)
        self.vectors = VectorStore(embedder or HashingEmbedder())
        self.vectors.add(self.chunks)

    def retrieve(self, question: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if self.mode == "bm25":
            return self.bm25.search(question, k)
        if self.mode == "vector":
            return self.vectors.search(question, k)
        fused = reciprocal_rank_fusion(self.bm25.search(question, 10), self.vectors.search(question, 10), top=10)
        return overlap_rerank(question, fused, top=k)

    def ask(self, question: str, k: int = 4) -> Answer:
        hits = [c for c, _ in self.retrieve(question, k)]
        system, user, used = build_prompt(question, hits)
        text = self.llm.chat(system, user) if self.llm else extractive_answer(question, used)
        return Answer(text, used, (system, user))
