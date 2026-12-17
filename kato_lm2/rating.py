"""Rating responses against SQuAD's reference answers.

Questions and answers are used here and nowhere else: nothing in this module
is ever learned.

Measures, each for the first response and for the first five:

- ``right_article``: the response comes from the article the question was written about.
- ``answer_in_response``: the response text contains a reference answer, after the official normalisation.
- ``exact`` and ``f1``: as SQuAD's official evaluation script computes them, on the response text.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCTUATION = frozenset(string.punctuation)


def normalize_answer(s: str) -> str:
    """Lower-case, remove punctuation, then articles, then extra whitespace: the official script's rule."""
    s = "".join(ch for ch in s.lower() if ch not in _PUNCTUATION)
    return " ".join(_ARTICLES.sub(" ", s).split())


def exact(reference: str, response: str) -> int:
    return int(normalize_answer(reference) == normalize_answer(response))


def f1(reference: str, response: str) -> float:
    gold, pred = normalize_answer(reference).split(), normalize_answer(response).split()
    if not gold or not pred:
        return float(gold == pred)
    same = sum((Counter(gold) & Counter(pred)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(gold)
    return (2 * precision * recall) / (precision + recall)


def _references(references) -> list[str]:
    kept = [r for r in references if normalize_answer(r)]
    return kept or [""]


def contains_answer(references, response: str) -> bool:
    """Whether a reference answer occurs in the response, word for word after normalisation."""
    padded = " " + normalize_answer(response) + " "
    return any((" " + normalize_answer(r) + " ") in padded for r in references if normalize_answer(r))


@dataclass(frozen=True)
class Response:
    text: str
    article: str | None = None


@dataclass(frozen=True)
class Rating:
    right_article: bool
    answer_in_response: bool
    exact: int
    f1: float


def rate_one(references, article: str, response: Response) -> Rating:
    refs = _references(references)
    return Rating(
        right_article=response.article == article,
        answer_in_response=contains_answer(references, response.text),
        exact=max(exact(r, response.text) for r in refs),
        f1=max(f1(r, response.text) for r in refs),
    )


def rate(references, article: str, responses: list[Response], first: int = 5) -> dict:
    """Ratings of one question: for its first response, and the best among its first `first`."""
    blank = Rating(False, False, 0, 0.0)
    rated = [rate_one(references, article, r) for r in responses[:first]]
    top = rated[0] if rated else blank
    fields = ("right_article", "answer_in_response", "exact", "f1")
    out = {f"{name}@1": getattr(top, name) for name in fields}
    out.update({f"{name}@{first}": max((getattr(r, name) for r in rated), default=getattr(blank, name)) for name in fields})
    out["responses"] = len(responses)
    return out


def summarise(rows: list[dict]) -> dict:
    """Means over questions, as percentages, with the count. Keys are sorted, sums are exact."""
    import math

    if not rows:
        return {"questions": 0}
    keys = sorted(k for k in rows[0] if k != "responses")
    out = {"questions": len(rows), "answered": sum(1 for r in rows if r["responses"])}
    for key in keys:
        out[key] = 100.0 * math.fsum(float(r[key]) for r in rows) / len(rows)
    return out
