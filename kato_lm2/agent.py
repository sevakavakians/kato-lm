"""The agent: learn articles as overloaded spans, then answer a question from what was learned.

Learning is one pass over the articles in the order given. Each span is learned
as its own pattern in one node and carries where it came from. A question is
observed whole, and the response is the exact text of the chosen pattern's
span, with its source.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from . import text as _text
from .config import Config
from .cuts import Counts
from .data import Article
from .spans import Paragraph, paragraph_spans

TRACE_KEY = "at"
METRICS = ("potential", "similarity", "evidence", "confidence", "snr", "good_odds", "bayesian_posterior",
           "predictive_information", "tfidf_score", "frequency")


def trace(title: str, paragraph: int, char_start: int, char_end: int, level: str) -> str:
    """Where a span came from, as one string. Tabs separate the parts, since a title can hold any other mark."""
    return "\t".join((title, str(paragraph), str(char_start), str(char_end), level))


def read_trace(value: str) -> tuple[str, int, int, int, str]:
    title, paragraph, char_start, char_end, level = value.split("\t")
    return title, int(paragraph), int(char_start), int(char_end), level


@dataclass(frozen=True)
class Answer:
    text: str            # the exact characters of the span
    article: str         # the article it came from (SQuAD's title)
    paragraph: int
    char_start: int
    char_end: int
    level: str           # every level that makes the span, joined by +
    pattern: str         # the KATO pattern name
    places: int          # in how many places this pattern was learned
    metrics: dict


@dataclass
class Agent:
    node: object
    config: Config = field(default_factory=Config)
    counts: Counts = field(default_factory=Counts)
    articles: dict = field(default_factory=dict)       # title -> Article, the source that responses cite
    learned: Counter = field(default_factory=Counter)  # spans learned, by level
    places: dict = field(default_factory=dict)         # pattern name -> where it was learned, kept as KATO returns the names

    def __post_init__(self) -> None:
        self._rule = self.config.cut_rule(self.counts)

    # ------------------------------------------------------------------ learning

    def count_first(self, articles: list[Article]) -> None:
        """The counting pass, for ``entropy_counts = counting_pass``: read every sentence before any is cut."""
        for article in articles:
            for block in article.paragraphs:
                paragraph = Paragraph.of(block)
                for a, b in paragraph.sentence_ranges:
                    self.counts.observe(paragraph.words(a, b))

    def learn(self, article: Article) -> Counter:
        """Learn one article. Returns the number of spans learned at each level."""
        if article.title in self.articles:
            raise ValueError(f"{article.title} was already learned")
        self.articles[article.title] = article
        single_pass = self.config.cut.startswith("entropy") and self.config.entropy_counts == "so_far"
        learned = Counter()
        items, places = [], []
        for index, block in enumerate(article.paragraphs):
            paragraph = Paragraph.of(block)
            spans = paragraph_spans(
                paragraph, self._rule, merge=self.config.merge, levels=self.config.levels,
                min_symbols=self.config.min_symbols,
                after_sentence=self.counts.observe if single_pass else None)
            for span in spans:
                where = trace(article.title, index, span.char_start, span.char_end, span.label)
                items.append((paragraph.symbols(span.start, span.end), {TRACE_KEY: where}))
                places.append(where)
                learned[span.level] += 1
        # The spans are cut here, in reading order. A node that can take many at once is given them all.
        if hasattr(self.node, "learn_many"):
            names = self.node.learn_many(items)
        else:
            names = [self.node.learn(symbols, metadata) for symbols, metadata in items]
        for name, where in zip(names, places):
            if name is None:
                raise RuntimeError(f"KATO learned nothing for the span at {where!r}")
            known = self.places.setdefault(name, [])
            if where not in known:
                known.append(where)
        self.learned.update(learned)
        return learned

    # ------------------------------------------------------------------ answering

    def ask(self, question: str) -> tuple[list[Answer], dict]:
        """The responses to a question, best first, and the figures KATO gives for the whole ensemble."""
        response = self.node.predict([_text.symbol(w) for w in _text.words(question)])
        predictions = response.get("predictions", [])
        ensemble = {key: response.get(key) for key in ("chance_posterior", "ends_here")}
        ensemble["predictions"] = len(predictions)
        config = self.config
        if config.response == "shortest_leading":
            leading = predictions[:config.leading]
            order = sorted(range(len(leading)), key=lambda i: (sum(len(e) for e in leading[i]["sequence"]), i))
            chosen = [leading[i] for i in order]
        else:
            chosen = predictions
        answers = []
        for prediction in chosen:
            answer = self._answer(prediction)
            if config.response == "first_at_level" and config.response_level not in answer.level.split("+"):
                continue
            answers.append(answer)
            if len(answers) == config.responses:
                break
        if not answers and config.response == "first_at_level":
            answers = [self._answer(p) for p in predictions[:config.responses]]
        return answers, ensemble

    def where(self, name: str) -> list[str]:
        """The places a pattern was learned at, in a fixed order.

        The agent keeps them as it learns. For a node it did not teach in this run it reads them from
        the pattern's metadata in KATO, which holds the same strings.
        """
        name = name if name.startswith("PTRN|") else "PTRN|" + name
        known = self.places.get(name)
        if known is None:
            known = self.places[name] = list(self.node.pattern(name).get("metadata", {}).get(TRACE_KEY, []))
        return sorted(known, key=read_trace)

    def _answer(self, prediction: dict) -> Answer:
        places = self.where(prediction["name"])
        title, paragraph, char_start, char_end, level = read_trace(places[0])
        return Answer(
            text=self.articles[title].paragraphs[paragraph][char_start:char_end],
            article=title, paragraph=paragraph, char_start=char_start, char_end=char_end, level=level,
            pattern=prediction["name"], places=len(places),
            metrics={key: prediction.get(key) for key in METRICS})
