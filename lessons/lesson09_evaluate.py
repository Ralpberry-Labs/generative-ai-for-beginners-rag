"""Lesson 9: evaluate retrieval and answers on a small labelled question set."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "data" / "docs"

from minirag.__main__ import main  # noqa: E402

for mode in ("bm25", "vector", "hybrid"):
    main(["eval", "--mode", mode])
    print()
