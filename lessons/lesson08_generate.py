"""Lesson 8: generate an answer with a real LLM, or the offline extractive fallback.

Local model with Ollama:   ollama pull llama3.2   then   python lessons/lesson08_generate.py --llm
Hosted, OpenAI-compatible: RAG_BASE_URL=https://.../v1 RAG_MODEL=<model> RAG_API_KEY=<key> python lessons/lesson08_generate.py --llm
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "data" / "docs"

from minirag import RAG, ChatClient  # noqa: E402

use_llm = "--llm" in sys.argv
rag = RAG(DOCS, llm=ChatClient() if use_llm else None)
for q in ["What does Pro cost?", "Is there a discount for students?", "Does Lumen have a dark mode?"]:
    ans = rag.ask(q)
    print(f"Q: {q}\nA: {ans.text}")
    print("   sources:", ", ".join(f"[{i}] {c.metadata['source']}" for i, c in enumerate(ans.sources, 1)), "\n")
print("The last question is not covered by the docs: a good RAG system says it does not know.")
