"""Reading the pinned data: SQuAD's questions and the full articles.

Nothing here downloads or stores text in the repository. Files are fetched by
the scripts in ``experiments/squad`` and checked against ``pins.json``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_pin(path, expected: str) -> None:
    found = sha256(path)
    if found != expected:
        raise ValueError(f"{path} is not the pinned file: sha256 {found}, expected {expected}")


@dataclass(frozen=True)
class Question:
    id: str
    title: str          # the article the question was written about, as SQuAD names it
    question: str
    references: tuple   # the reference answers; used for rating only


@dataclass(frozen=True)
class Article:
    title: str          # SQuAD's title
    id: str             # the title in the Wikipedia dump
    paragraphs: tuple   # paragraph texts, in order


def load_questions(squad_file) -> list[Question]:
    """The questions of a SQuAD 1.1 file, in file order."""
    data = json.loads(Path(squad_file).read_text(encoding="utf-8"))["data"]
    out = []
    for article in data:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                refs = tuple(dict.fromkeys(a["text"] for a in qa["answers"]))
                out.append(Question(qa["id"], article["title"], qa["question"], refs))
    return out


def load_articles(jsonl_file) -> list[Article]:
    """The extracted articles, in file order. The first block of a text is its title and is left out."""
    out = []
    with open(jsonl_file, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            blocks = [b.strip() for b in row["text"].split("\n\n")]
            out.append(Article(row["squad_title"], row["id"], tuple(b for b in blocks[1:] if b)))
    return out


def stride_sample(items: list, count: int) -> list:
    """`count` items taken at a fixed stride from the start. No random numbers."""
    if count >= len(items):
        return list(items)
    return [items[(i * len(items)) // count] for i in range(count)]
