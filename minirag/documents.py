"""Lesson 2: loading documents and keeping track of where text came from."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    id: str            # stable identifier, here the file name
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    id: str            # e.g. "03-pricing.md#2"
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def clean_text(text: str) -> str:
    """Normalize Unicode, unify line endings, drop control characters, collapse runs of blank lines."""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def title_of(text: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+)$", text, re.M)
    return m.group(1).strip() if m else fallback


def load_folder(folder: str | Path, patterns: tuple[str, ...] = ("*.md", "*.txt")) -> list[Document]:
    folder = Path(folder)
    docs = []
    for pattern in patterns:
        for path in sorted(folder.glob(pattern)):
            text = clean_text(path.read_text(encoding="utf-8", errors="replace"))
            if text:
                docs.append(Document(id=path.name, text=text,
                                     metadata={"source": path.name, "title": title_of(text, path.stem)}))
    return docs
