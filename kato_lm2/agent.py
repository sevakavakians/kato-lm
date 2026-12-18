"""The agent: learn articles as overloaded spans, then answer a question from what was learned.

Learning is one pass over the articles in the order given. Each span is learned
as its own pattern and carries where it came from. The spans are kept in one
node, or in a node for each level (``Config.layout``). A question is observed
whole, and a response is the exact text of a learned span, with its source.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace

from . import text as _text
from .config import Config
from .cuts import Counts
from .data import Article
from .node import pattern_name
from .spans import Paragraph, paragraph_spans

TRACE_KEY = "at"
SENTENCE_OR_LONGER = frozenset(("sentence", "group2", "group3", "paragraph"))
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
    pattern: str         # the KATO pattern name of the span
    places: int          # in how many places this pattern was learned
    metrics: dict        # KATO's figures for the prediction that led here
    node: str = ""       # layout node_per_level: the level whose node gave the prediction
    via: str = ""        # response enclosing_sentence: the pattern KATO matched, when the span is its sentence
    via_level: str = ""


@dataclass
class Agent:
    node: object = None                                # the one node (layout one_node)
    config: Config = field(default_factory=Config)
    counts: Counts = field(default_factory=Counts)
    articles: dict = field(default_factory=dict)       # title -> Article, the source that responses cite
    learned: Counter = field(default_factory=Counter)  # spans cut, by their first level
    places: dict = field(default_factory=dict)         # (node, pattern name) -> where it was learned
    nodes: dict = field(default_factory=dict)          # level -> node (layout node_per_level)

    def __post_init__(self) -> None:
        self._rule = self.config.cut_rule(self.counts)
        self._paragraphs = {}
        if self.config.layout == "one_node":
            if self.node is None:
                raise ValueError("the one_node layout needs `node`")
            self._targets = (("", self.node),)
        else:
            missing = [level for level in self.config.levels if level not in self.nodes]
            if missing:
                raise ValueError(f"the node_per_level layout needs a node for each level; missing: {missing}")
            self._targets = tuple((level, self.nodes[level]) for level in self.config.levels)

    # ------------------------------------------------------------------ learning

    def count_first(self, articles: list[Article]) -> None:
        """The counting pass, for ``entropy_counts = counting_pass``: read every sentence before any is cut."""
        for article in articles:
            for block in article.paragraphs:
                paragraph = Paragraph.of(block)
                for a, b in paragraph.sentence_ranges:
                    self.counts.observe(paragraph.words(a, b))

    def learn(self, article: Article) -> Counter:
        """Learn one article. Returns the number of spans cut at each level (a span counts at its first level)."""
        if article.title in self.articles:
            raise ValueError(f"{article.title} was already learned")
        self.articles[article.title] = article
        single_pass = self.config.cut.startswith("entropy") and self.config.entropy_counts == "so_far"
        learned = Counter()
        items = []
        for index, block in enumerate(article.paragraphs):
            paragraph = Paragraph.of(block)
            spans = paragraph_spans(
                paragraph, self._rule, merge=self.config.merge, levels=self.config.levels,
                min_symbols=self.config.min_symbols,
                after_sentence=self.counts.observe if single_pass else None)
            for span in spans:
                where = trace(article.title, index, span.char_start, span.char_end, span.label)
                items.append((paragraph.symbols(span.start, span.end), where, span.levels))
                learned[span.level] += 1
        # The spans are cut here, in reading order. A node that can take many at once is given them all.
        for key, node in self._targets:
            chosen = [item for item in items if not key or key in item[2]]
            payload = [(symbols, {TRACE_KEY: where}) for symbols, where, _ in chosen]
            if hasattr(node, "learn_many"):
                names = node.learn_many(payload)
            else:
                names = [node.learn(symbols, metadata) for symbols, metadata in payload]
            for name, (_, where, _) in zip(names, chosen):
                if name is None:
                    raise RuntimeError(f"KATO learned nothing for the span at {where!r}")
                known = self.places.setdefault((key, name), [])
                if where not in known:
                    known.append(where)
        self.learned.update(learned)
        return learned

    # ------------------------------------------------------------------ answering

    def ask(self, question: str) -> tuple[list[Answer], dict]:
        """The responses to a question, best first, and the figures KATO gives for the whole ensemble."""
        ranked, ensemble = self.rank(question)
        return self.respond(ranked), ensemble

    def rank(self, question: str) -> tuple[list[tuple[str, dict]], dict]:
        """The predictions for a question in one order, each with the node it came from, and the ensemble figures."""
        return self.order(self.gather(question))

    def gather(self, question: str) -> list[tuple[str, dict]]:
        """KATO's whole answer to the question from each node, as (node, answer), in the order of the nodes."""
        symbols = [_text.symbol(w) for w in _text.words(question)]
        return [(key, node.predict(symbols)) for key, node in self._targets]

    def order(self, gathered: list[tuple[str, dict]], config: Config | None = None) -> tuple[list[tuple[str, dict]], dict]:
        """One order for what the nodes gave.

        One node gives KATO's order as it is. With a node for each level, ``pooled`` orders the union as KATO
        orders one ensemble, by the ranking key and then the name, highest first; the same pattern from two
        nodes keeps the order of ``levels``. ``interleaved`` takes the first of each level, then the second.
        """
        config = config or self.config
        figures = ("chance_posterior", "ends_here")
        if config.layout == "one_node":
            response = gathered[0][1]
            predictions = response.get("predictions", [])
            ensemble = {key: response.get(key) for key in figures}
            ensemble["predictions"] = len(predictions)
            return [("", p) for p in predictions], ensemble
        parts, levels = [], {}
        for key, response in gathered:
            predictions = response.get("predictions", [])
            levels[key] = {**{k: response.get(k) for k in figures}, "predictions": len(predictions)}
            parts.append([(position, key, p) for position, p in enumerate(predictions)])
        if config.level_pool == "interleaved":
            index = {key: i for i, (key, _) in enumerate(gathered)}
            flat = sorted((item for part in parts for item in part), key=lambda item: (item[0], index[item[1]]))
        else:
            metric = config.rank_sort_algo

            def rank_key(item):
                value = item[2][metric]
                return (False, 0.0, item[2]["name"]) if value is None else (True, value, item[2]["name"])

            # A stable sort, so equal keys (one pattern in two nodes) keep the order of `levels`.
            flat = sorted((item for part in parts for item in part), key=rank_key, reverse=True)
        return [(key, p) for _, key, p in flat], {"predictions": len(flat), "levels": levels}

    def respond(self, ranked: list[tuple[str, dict]], config: Config | None = None) -> list[Answer]:
        """The responses that the response rule of `config` takes from ranked predictions. No span is given twice."""
        config = config or self.config
        if config.response == "shortest_leading":
            leading = ranked[:config.leading]
            order = sorted(range(len(leading)), key=lambda i: (sum(len(e) for e in leading[i][1]["sequence"]), i))
            chosen = [leading[i] for i in order]
        else:
            chosen = ranked
        answers = self._take(chosen, config)
        if not answers and config.response == "first_at_level":
            answers = self._take(ranked, dataclass_replace(config, response="first"))
        return answers

    def _take(self, chosen, config: Config) -> list[Answer]:
        answers, seen = [], set()
        for key, prediction in chosen:
            answer = self._answer(key, prediction)
            if config.response == "first_at_level" and config.response_level not in answer.level.split("+"):
                continue
            if config.response == "enclosing_sentence":
                answer = self._enclosing(answer)
            elif config.response == "sentence":
                levels = set(answer.level.split("+"))
                if "sentence" not in levels:
                    if levels & SENTENCE_OR_LONGER:
                        continue                      # two sentences or more
                    answer = self._enclosing(answer)
            place = (answer.article, answer.paragraph, answer.char_start, answer.char_end)
            if place in seen:
                continue
            seen.add(place)
            answers.append(answer)
            if len(answers) == config.responses:
                break
        return answers

    def where(self, name: str, key: str = "") -> list[str]:
        """The places a pattern was learned at in the node `key`, in a fixed order.

        The agent keeps them as it learns. For a node it did not teach in this run it reads them from
        the pattern's metadata in KATO, which holds the same strings.
        """
        name = name if name.startswith("PTRN|") else "PTRN|" + name
        known = self.places.get((key, name))
        if known is None:
            node = self.nodes[key] if key else self.node
            known = self.places[(key, name)] = list(node.pattern(name).get("metadata", {}).get(TRACE_KEY, []))
        return sorted(known, key=read_trace)

    def _answer(self, key: str, prediction: dict) -> Answer:
        places = self.where(prediction["name"], key)
        title, paragraph, char_start, char_end, level = read_trace(places[0])
        return Answer(
            text=self.articles[title].paragraphs[paragraph][char_start:char_end],
            article=title, paragraph=paragraph, char_start=char_start, char_end=char_end, level=level,
            pattern=prediction["name"], places=len(places),
            metrics={name: prediction.get(name) for name in METRICS}, node=key)

    def _enclosing(self, answer: Answer) -> Answer:
        """The sentence that a span shorter than a sentence lies in. It is itself a learned pattern: its name
        is worked out from its symbols and read back from the node that holds sentences, so the response is
        traced like any other. A span that is a sentence or longer is returned as it is."""
        if SENTENCE_OR_LONGER.intersection(answer.level.split("+")):
            return answer
        at = (answer.article, answer.paragraph)
        paragraph = self._paragraphs.get(at)
        if paragraph is None:
            paragraph = self._paragraphs[at] = Paragraph.of(self.articles[answer.article].paragraphs[answer.paragraph])
        for a, b in paragraph.sentence_ranges:
            start, end = paragraph.tokens[a].start, paragraph.tokens[b - 1].end
            if start <= answer.char_start and answer.char_end <= end:
                name = pattern_name(paragraph.symbols(a, b))
                key = "sentence" if self.config.layout == "node_per_level" else ""
                return Answer(
                    text=paragraph.text[start:end], article=answer.article, paragraph=answer.paragraph,
                    char_start=start, char_end=end, level="sentence", pattern=name,
                    places=len(self.where(name, key)), metrics=answer.metrics, node=key,
                    via=answer.pattern, via_level=answer.level)
        raise RuntimeError(f"no sentence encloses the span at {at} {answer.char_start}-{answer.char_end}")
