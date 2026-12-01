"""Lesson 6: hybrid search (BM25 + vectors with RRF) and reranking."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "data" / "docs"

from minirag import (BM25Index, HashingEmbedder, VectorStore, chunk_markdown, load_folder,  # noqa: E402
                     overlap_rerank, reciprocal_rank_fusion)

chunks = [c for d in load_folder(DOCS) for c in chunk_markdown(d)]
bm25 = BM25Index(chunks)
store = VectorStore(HashingEmbedder())
store.add(chunks)

query = "what happens to attachments over the size limit when syncing"
kw = bm25.search(query, 5)
vec = store.search(query, 5)
fused = reciprocal_rank_fusion(kw, vec, top=5)
for name, results in [("BM25", kw), ("Vector", vec), ("RRF fused", fused),
                      ("Reranked", overlap_rerank(query, fused, top=3))]:
    print(f"\n{name}:")
    for chunk, score in results:
        print(f"  {score:7.3f}  {chunk.id:28} {chunk.metadata['section']}")
