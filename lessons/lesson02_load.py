"""Lesson 2: load and clean documents, keeping metadata."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "data" / "docs"

from minirag import load_folder  # noqa: E402
from minirag.documents import clean_text  # noqa: E402

docs = load_folder(DOCS)
for d in docs:
    print(f"{d.id:28} {len(d.text.split()):4} words  title={d.metadata['title']!r}")

messy = "Line one\r\n\r\n\r\n\r\nLine two\x07 with a bell character   \n"
print("\nBefore cleaning:", repr(messy))
print("After cleaning: ", repr(clean_text(messy)))
