"""Lesson 3: compare chunking strategies on the same document."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "data" / "docs"

from minirag import chunk_by_sentences, chunk_by_words, chunk_markdown, load_folder  # noqa: E402

doc = next(d for d in load_folder(DOCS) if d.id == "03-pricing.md")
for name, chunks in [("words(40, overlap 10)", chunk_by_words(doc, 40, 10)),
                     ("sentences(max 40 words)", chunk_by_sentences(doc, 40)),
                     ("markdown sections", chunk_markdown(doc))]:
    print(f"\n=== {name}: {len(chunks)} chunks ===")
    for c in chunks:
        print(f"- {c.id}: {c.text[:90].replace(chr(10), ' | ')}...")
