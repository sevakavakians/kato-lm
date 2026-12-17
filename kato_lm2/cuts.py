"""Where a sentence is cut into segments. Every rule is an option.

A cut is named by the index of the word before it: cut ``i`` falls between
``words[i]`` and ``words[i + 1]``. A rule returns its cuts in ascending order.

Rules:

- ``FixedLength``: every n words (kato-lm as it was).
- ``WordList``: after punctuation that closes a clause and before a listed
  function word. English only.
- ``Entropy``: where the neighbour is uncertain, from counts of what has
  followed and preceded each word. ``forward`` looks at what follows the word
  before the gap, ``backward`` at what precedes the word after it, ``both``
  needs the two to be uncertain. Needs no word list and works on any symbols.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

DEFAULT_WORDS = frozenset(
    """that which who whom whose where when while because although though if unless until since after before
    and but or nor so yet in on at by for with from to into onto over under between among through during against
    about as than including such""".split()
)
CUT_AFTER = frozenset(",;:)")
CUT_BEFORE = frozenset("(")


@dataclass(frozen=True)
class FixedLength:
    n: int = 5

    def cuts(self, words: list[str]) -> list[int]:
        return [i for i in range(len(words) - 1) if (i + 1) % self.n == 0]


@dataclass(frozen=True)
class WordList:
    words: frozenset = DEFAULT_WORDS
    after: frozenset = CUT_AFTER
    before: frozenset = CUT_BEFORE

    def cuts(self, words: list[str]) -> list[int]:
        return [
            i for i in range(len(words) - 1)
            if words[i] in self.after or words[i + 1] in self.before or words[i + 1].lower() in self.words
        ]


class Counts:
    """What has followed and what has preceded each word, inside sentences.

    Entropies are in bits. Each is summed over the counts in sorted order with
    an exact sum, so the value does not depend on the order in which the
    counts arrived or on dictionary order.
    """

    def __init__(self) -> None:
        self._after: dict[str, dict[str, int]] = {}
        self._before: dict[str, dict[str, int]] = {}
        self._forward: dict[str, float] = {}
        self._backward: dict[str, float] = {}
        self.pairs = 0

    def observe(self, words: list[str]) -> None:
        for a, b in zip(words, words[1:]):
            after = self._after.setdefault(a, {})
            after[b] = after.get(b, 0) + 1
            before = self._before.setdefault(b, {})
            before[a] = before.get(a, 0) + 1
            self._forward.pop(a, None)
            self._backward.pop(b, None)
            self.pairs += 1

    @staticmethod
    def _entropy(counts: dict[str, int] | None) -> float:
        if not counts:
            return 0.0
        total = sum(counts.values())
        return -math.fsum((c / total) * math.log2(c / total) for c in sorted(counts.values())) + 0.0

    def forward(self, word: str) -> float:
        """Entropy of what has followed `word`. 0 for a word never seen."""
        value = self._forward.get(word)
        if value is None:
            value = self._forward[word] = self._entropy(self._after.get(word))
        return value

    def backward(self, word: str) -> float:
        """Entropy of what has preceded `word`. 0 for a word never seen."""
        value = self._backward.get(word)
        if value is None:
            value = self._backward[word] = self._entropy(self._before.get(word))
        return value


DIRECTIONS = ("forward", "backward", "both")


@dataclass
class Entropy:
    """Cut where the entropy reaches `threshold` bits.

    The caller decides what the counts hold when a sentence is cut: everything
    read so far (a single pass: observe each sentence after cutting it) or the
    whole text (a counting pass first).
    """

    direction: str = "backward"
    threshold: float = 10.0
    counts: Counts = field(default_factory=Counts)

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}, not {self.direction!r}")

    def score(self, words: list[str], i: int) -> float:
        if self.direction == "forward":
            return self.counts.forward(words[i])
        if self.direction == "backward":
            return self.counts.backward(words[i + 1])
        return min(self.counts.forward(words[i]), self.counts.backward(words[i + 1]))

    def cuts(self, words: list[str]) -> list[int]:
        return [i for i in range(len(words) - 1) if self.score(words, i) >= self.threshold]


def threshold_for_rate(rule: Entropy, sentences: list[list[str]], rate: float) -> float:
    """The threshold at which `rule` cuts the share `rate` of all gaps of `sentences`, with its present counts."""
    scores = sorted(rule.score(words, i) for words in sentences for i in range(len(words) - 1))
    if not scores:
        return math.inf
    return scores[min(len(scores) - 1, int((1 - rate) * len(scores)))]


def segments(n_words: int, cuts: list[int]) -> list[tuple[int, int]]:
    """Word ranges [start, end) of the segments that `cuts` make of a sentence of `n_words`."""
    out, start = [], 0
    for cut in cuts:
        out.append((start, cut + 1))
        start = cut + 1
    if start < n_words:
        out.append((start, n_words))
    return out
