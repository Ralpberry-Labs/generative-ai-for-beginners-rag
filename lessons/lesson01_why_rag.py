"""Lesson 1: why retrieval? Compare answering with and without the right context."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "data" / "docs"

from minirag import RAG, build_prompt  # noqa: E402

question = "How long do deleted notes stay in the trash?"
rag = RAG(DOCS)

print("WITHOUT retrieval, a model only has its training data. It has never seen")
print("this product's help center, so it can only guess (or hallucinate).\n")

hits = [c for c, _ in rag.retrieve(question, k=2)]
system, user, _ = build_prompt(question, hits)
print("WITH retrieval, the prompt we would send contains the relevant help article:\n")
print(user)
print("\nOffline answer from the retrieved text:", rag.ask(question).text)
