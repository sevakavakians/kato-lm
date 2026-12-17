"""Text into symbols: tokens with character offsets, sentences, and KATO symbol names.

A token is a word or one punctuation mark, case kept (the word-and-punctuation
rule). Offsets are kept so that any span of tokens can be given back as the
exact characters it came from.
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass

_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_PLAIN = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.+-")
# A sentence ends at . ! or ? (and any closing quote or bracket) when a capital
# letter or a digit follows. Simple on purpose: it needs no model and no data.
_SENTENCE_GAP = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])")


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


def tokens(text: str, start: int = 0, end: int | None = None) -> list[Token]:
    """The tokens of text[start:end], with offsets into `text`."""
    end = len(text) if end is None else end
    return [Token(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(text, start, end)]


def words(text: str) -> list[str]:
    return _TOKEN.findall(text)


def symbol(token: str) -> str:
    """The KATO symbol for one token.

    Letters, digits and ``_ . + -`` are kept; any other character becomes %XX of
    its UTF-8 bytes. The mapping is one to one (the rule of KATO's ranking
    benchmark), so no token can trip a quoting rule between client and stores.
    """
    out = []
    for character in token:
        if character in _PLAIN:
            out.append(character)
        else:
            out.extend(f"%{byte:02X}" for byte in character.encode("utf-8"))
    return "".join(out)


def unsymbol(name: str) -> str:
    """The token a symbol stands for."""
    return urllib.parse.unquote(name, encoding="utf-8", errors="strict")


def sentences(text: str) -> list[tuple[int, int]]:
    """Character ranges of the sentences of `text`, without surrounding whitespace."""
    ranges, start = [], 0
    for gap in _SENTENCE_GAP.finditer(text):
        ranges.append((start, gap.start()))
        start = gap.end()
    ranges.append((start, len(text)))
    out = []
    for a, b in ranges:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            out.append((a, b))
    return out
