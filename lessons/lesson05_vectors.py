"""Lesson 5: embeddings and vector search.

By default this uses the offline HashingEmbedder. To use a real embedding model
served by Ollama, run:  ollama pull nomic-embed-text  and then
    EMBED_MODEL=nomic-embed-text python lessons/lesson05_vectors.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "data" / "docs"

import os  # noqa: E402

from minirag import HashingEmbedder, OpenAICompatibleEmbedder, VectorStore, chunk_markdown, load_folder  # noqa: E402
from minirag.vectorstore import dot  # noqa: E402

model = os.environ.get("EMBED_MODEL")
embedder = (OpenAICompatibleEmbedder(os.environ.get("EMBED_BASE_URL", "http://localhost:11434/v1"), model)
            if model else HashingEmbedder())
print("embedder:", model or "HashingEmbedder (offline stand-in)")

a, b, c = embedder.embed(["sync my notes across devices", "syncing notes between devices", "refund policy"])
print(f"similar texts:   {dot(a, b):.2f}")
print(f"unrelated texts: {dot(a, c):.2f}")

store = VectorStore(embedder)
store.add([c for d in load_folder(DOCS) for c in chunk_markdown(d)])
for q in ["two factor login codes", "money back"]:
    print(f"\nquery: {q}")
    for chunk, score in store.search(q, k=3):
        print(f"  {score:.2f}  {chunk.id:28} {chunk.metadata['section']}")
print("\nNotice 'money back' finds nothing useful with the hashing embedder: it only matches words.")
print("A real embedding model links 'money back' to 'refund'. Try it with EMBED_MODEL set.")
