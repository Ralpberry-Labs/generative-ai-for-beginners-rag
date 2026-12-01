"""Lesson 7: build a grounded prompt with numbered, citable sources."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "data" / "docs"

from minirag import RAG, build_prompt  # noqa: E402

rag = RAG(DOCS)
question = "Can I share a notebook with my team on the free plan?"
hits = [c for c, _ in rag.retrieve(question, k=3)]
system, user, used = build_prompt(question, hits, max_chars=1500)
print("SYSTEM PROMPT\n" + system)
print("\nUSER PROMPT\n" + user)
print(f"\n{len(used)} of {len(hits)} chunks fit in the 1500-character budget")
