"""The spans of one paragraph that are learned, at every level, with where each came from.

Levels, shortest first:

- ``segment``: a sentence cut by the cut rule.
- ``merged``: adjacent segments joined. ``pairs`` joins neighbours two by two,
  then pairs of pairs, up to the two halves of the sentence. ``runs`` takes
  every contiguous run of two or more segments short of the whole sentence.
- ``sentence``: the whole sentence.
- ``group2``, ``group3``: two and three neighbouring sentences.
- ``paragraph``: the whole paragraph.

A range of tokens is given once per paragraph, however many levels make it,
and it carries all of them: a sentence of one segment is both a ``segment``
and a ``sentence``. Spans shorter than ``min_symbols`` are left out. The order
of the result is fixed: it is the order in which the spans are learned.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import text as _text
from .cuts import segments as _segments

LEVELS = ("segment", "merged", "sentence", "group2", "group3", "paragraph")
MERGES = ("pairs", "runs")


@dataclass(frozen=True)
class Span:
    levels: tuple     # every level that makes this range, shortest first
    start: int        # index of the first token in the paragraph
    end: int          # one past the last token
    char_start: int   # offsets into the paragraph's text
    char_end: int

    @property
    def level(self) -> str:
        """The first level that makes the range."""
        return self.levels[0]

    @property
    def label(self) -> str:
        return "+".join(self.levels)


@dataclass(frozen=True)
class Paragraph:
    """A paragraph as tokens, with the token range of each sentence."""

    text: str
    tokens: tuple
    sentence_ranges: tuple

    @classmethod
    def of(cls, text: str) -> "Paragraph":
        toks, ranges = [], []
        for a, b in _text.sentences(text):
            sent = _text.tokens(text, a, b)
            if sent:
                ranges.append((len(toks), len(toks) + len(sent)))
                toks.extend(sent)
        return cls(text, tuple(toks), tuple(ranges))

    def words(self, start: int, end: int) -> list[str]:
        return [t.text for t in self.tokens[start:end]]

    def symbols(self, start: int, end: int) -> list[str]:
        return [_text.symbol(t.text) for t in self.tokens[start:end]]

    def characters(self, span: Span) -> str:
        return self.text[span.char_start:span.char_end]


def _merged(segs: list[tuple[int, int]], merge: str) -> list[tuple[int, int]]:
    if merge == "runs":
        n = len(segs)
        return [(segs[i][0], segs[i + k - 1][1]) for k in range(2, n) for i in range(n - k + 1)]
    out, cur, single = [], segs, set(segs)
    while len(cur) > 2:
        cur = [(cur[i][0], cur[min(i + 1, len(cur) - 1)][1]) for i in range(0, len(cur), 2)]
        if len(cur) > 1:
            # An odd segment left over is carried up alone. It is still one segment, not a merged span.
            out.extend(r for r in cur if r not in single)
    return out


def paragraph_spans(paragraph: Paragraph, cut_rule, *, merge: str = "pairs", levels=LEVELS,
                    min_symbols: int = 2, after_sentence=None) -> list[Span]:
    """Every span of `paragraph` that is learned, in learning order.

    `after_sentence(words)` is called once a sentence has been cut. A single
    pass that cuts by entropy passes ``rule.counts.observe`` here, so that each
    sentence is cut with what was read before it.
    """
    if merge not in MERGES:
        raise ValueError(f"merge must be one of {MERGES}, not {merge!r}")
    unknown = [level for level in levels if level not in LEVELS]
    if unknown:
        raise ValueError(f"unknown levels {unknown}; known: {LEVELS}")
    made: dict[tuple[int, int], list[str]] = {}     # insertion order is the learning order
    toks = paragraph.tokens

    def give(level: str, start: int, end: int) -> None:
        if level not in levels or end - start < min_symbols:
            return
        names = made.setdefault((start, end), [])
        if level not in names:
            names.append(level)

    for a, b in paragraph.sentence_ranges:
        sentence_words = paragraph.words(a, b)
        segs = [(a + i, a + j) for i, j in _segments(b - a, cut_rule.cuts(sentence_words))]
        if after_sentence is not None:
            after_sentence(sentence_words)
        for i, j in segs:
            give("segment", i, j)
        for i, j in _merged(segs, merge):
            give("merged", i, j)
        give("sentence", a, b)
    ranges = paragraph.sentence_ranges
    for size, level in ((2, "group2"), (3, "group3")):
        for i in range(len(ranges) - size + 1):
            give(level, ranges[i][0], ranges[i + size - 1][1])
    if ranges:
        give("paragraph", ranges[0][0], ranges[-1][1])
    return [Span(tuple(names), start, end, toks[start].start, toks[end - 1].end) for (start, end), names in made.items()]
