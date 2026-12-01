"""Lesson 4: keyword search with BM25."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "data" / "docs"

from minirag import BM25Index, chunk_markdown, load_folder  # noqa: E402
from minirag.text import terms  # noqa: E402

chunks = [c for d in load_folder(DOCS) for c in chunk_markdown(d)]
index = BM25Index(chunks)
query = "refund for annual plan"
print("query terms after tokenizing, stopword removal and stemming:", terms(query))
for chunk, score in index.search(query, k=3):
    print(f"{score:6.2f}  {chunk.id:28} {chunk.metadata['section']}")
print("\nRare words get high IDF (more informative):")
for t in ("refund", "note", "plan"):
    print(f"  idf({t}) = {index.idf.get(t, 0):.2f}")
