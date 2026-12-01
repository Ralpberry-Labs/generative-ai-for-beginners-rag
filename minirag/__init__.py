"""minirag: a tiny, dependency-free retrieval-augmented generation toolkit for learning."""
from .documents import Chunk, Document, load_folder
from .chunking import chunk_by_words, chunk_by_sentences, chunk_markdown
from .text import tokenize
from .bm25 import BM25Index
from .embeddings import HashingEmbedder, OpenAICompatibleEmbedder
from .vectorstore import VectorStore
from .hybrid import reciprocal_rank_fusion
from .rerank import overlap_rerank
from .prompting import build_prompt
from .llm import ChatClient, extractive_answer
from .evaluate import hit_at_k, mrr, recall_at_k
from .pipeline import RAG

__all__ = ["Chunk", "Document", "load_folder", "chunk_by_words", "chunk_by_sentences", "chunk_markdown",
           "tokenize", "BM25Index", "HashingEmbedder", "OpenAICompatibleEmbedder", "VectorStore",
           "reciprocal_rank_fusion", "overlap_rerank", "build_prompt", "ChatClient", "extractive_answer",
           "hit_at_k", "mrr", "recall_at_k", "RAG"]
