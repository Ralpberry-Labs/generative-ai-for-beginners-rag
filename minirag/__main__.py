"""Command line: python -m minirag ask "question"   |   python -m minirag eval [--mode hybrid]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluate import contains_all, has_citation, hit_at_k, mrr
from .llm import ChatClient
from .pipeline import RAG

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="minirag")
    p.add_argument("command", choices=["ask", "eval"])
    p.add_argument("question", nargs="?")
    p.add_argument("--docs", default=str(ROOT / "data" / "docs"))
    p.add_argument("--questions", default=str(ROOT / "data" / "questions.jsonl"))
    p.add_argument("--mode", choices=["bm25", "vector", "hybrid"], default="hybrid")
    p.add_argument("--llm", action="store_true", help="use an OpenAI-compatible chat model (see RAG_BASE_URL, RAG_MODEL)")
    p.add_argument("-k", type=int, default=4)
    a = p.parse_args(argv)
    rag = RAG(a.docs, mode=a.mode, llm=ChatClient() if a.llm else None)

    if a.command == "ask":
        if not a.question:
            p.error("ask needs a question")
        ans = rag.ask(a.question, a.k)
        print(ans.text)
        print("\nSources:")
        for i, c in enumerate(ans.sources, start=1):
            print(f"  [{i}] {c.metadata.get('source')} - {c.metadata.get('section', '')}")
        return 0

    rows = [json.loads(line) for line in Path(a.questions).read_text().splitlines() if line.strip()]
    hits1 = hits3 = rr = correct = cited = 0.0
    for row in rows:
        sources = [c.metadata["source"] for c, _ in rag.retrieve(row["question"], k=5)]
        hits1 += hit_at_k(sources, row["source"], 1)
        hits3 += hit_at_k(sources, row["source"], 3)
        rr += mrr(sources, row["source"])
        ans = rag.ask(row["question"], a.k)
        correct += contains_all(ans.text, row["answer_contains"])
        cited += has_citation(ans.text)
    n = len(rows)
    print(f"mode={a.mode} questions={n}")
    print(f"hit@1={hits1 / n:.2f} hit@3={hits3 / n:.2f} MRR={rr / n:.2f} "
          f"answer_contains={correct / n:.2f} cited={cited / n:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
