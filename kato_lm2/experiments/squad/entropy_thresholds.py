"""Entropy thresholds for a slice of articles: for each direction, the threshold that cuts as often as the
punctuation and function-word rule does on the same sentences.

    python -m kato_lm2.experiments.squad.entropy_thresholds --articles train.jsonl --n-articles 8

The entropy of what follows or precedes a word grows with the amount of text counted, so a threshold in bits
that suits one corpus size cuts too rarely or too often at another. Matching the cut rate of one fixed rule
makes the cut rules comparable on a slice: they then differ in where they cut, not in how often. The counts
are those of the whole slice (the counting pass). Prints JSON; holds no text.
"""

from __future__ import annotations

import argparse
import json
import sys

from kato_lm2 import cuts, data
from kato_lm2.spans import Paragraph


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--articles", required=True)
    parser.add_argument("--n-articles", type=int, required=True)
    args = parser.parse_args(argv)
    sentences = []
    for article in data.load_articles(args.articles)[:args.n_articles]:
        for block in article.paragraphs:
            paragraph = Paragraph.of(block)
            sentences.extend(paragraph.words(a, b) for a, b in paragraph.sentence_ranges)
    counts = cuts.Counts()
    for words in sentences:
        counts.observe(words)
    gaps = sum(max(len(words) - 1, 0) for words in sentences)
    rule = cuts.WordList()
    rate = sum(len(rule.cuts(words)) for words in sentences) / gaps
    out = {"articles": args.n_articles, "sentences": len(sentences), "gaps": gaps, "word_list_cut_rate": round(rate, 4),
           "fixed_5_cut_rate": round(sum(len(cuts.FixedLength(5).cuts(words)) for words in sentences) / gaps, 4)}
    for direction in ("forward", "backward", "both"):
        entropy = cuts.Entropy(direction, 0.0, counts)
        threshold = cuts.threshold_for_rate(entropy, sentences, rate)
        achieved = sum(len(cuts.Entropy(direction, threshold, counts).cuts(words)) for words in sentences) / gaps
        out[f"entropy_{direction}"] = {"threshold_bits": round(threshold, 4), "cut_rate": round(achieved, 4)}
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
