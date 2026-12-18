"""Every choice that data can settle is a setting here, with its starting value."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from . import cuts, spans

CUT_RULES = ("fixed", "word_list", "entropy_forward", "entropy_backward", "entropy_both")
COUNT_MODES = ("so_far", "counting_pass")
RESPONSES = ("first", "first_at_level", "shortest_leading", "enclosing_sentence", "sentence")
LAYOUTS = ("one_node", "node_per_level")
LEVEL_POOLS = ("pooled", "interleaved")

# Mean span length in symbols at each level, over the 489 articles with the starting cut rule
# (experiments/squad/results/size_estimate.txt), and the mean question length of SQuAD's training set.
MEAN_LENGTHS = (("segment", 4.8), ("merged", 11.3), ("sentence", 27.0), ("group2", 53.0), ("group3", 78.0),
                ("paragraph", 155.5))
MEAN_QUESTION_LENGTH = 11.5


def thresholds_for(matches: float, lengths=MEAN_LENGTHS, question_length: float = MEAN_QUESTION_LENGTH) -> tuple:
    """A recall threshold for each level: the similarity of a span of the level's mean length that shares
    `matches` symbols with a question of mean length. KATO's similarity is 2 x matches / (span + question).

    ``matches = 1.5`` puts the threshold between one shared symbol and two, so that at the mean lengths two
    shared symbols pass and one does not. Longer spans and longer questions need more.
    """
    return tuple((level, round(2.0 * matches / (length + question_length), 4)) for level, length in lengths)


@dataclass(frozen=True)
class Config:
    # what is learned
    cut: str = "word_list"
    fixed_length: int = 5
    entropy_threshold: float = 10.0          # bits
    entropy_counts: str = "so_far"           # single pass by default
    merge: str = "pairs"
    levels: tuple = spans.LEVELS
    min_symbols: int = 2
    # how a question is matched (KATO session settings)
    recall_threshold: float = 0.1
    max_predictions: int = 100
    rank_sort_algo: str = "potential"
    # No filter stage by default: KATO then keeps every pattern that can reach recall_threshold (its
    # lossless recall bound). KATO's Jaccard stage at its own default of 0.3 drops a sentence that a
    # short question shares only a few words with, so its settings are options here too.
    filter_pipeline: tuple = ()
    jaccard_threshold: float = 0.05
    jaccard_min_overlap: int = 1
    # where the spans are kept
    #   one_node        every span in one node, matched with recall_threshold (the starting value)
    #   node_per_level  a node for each level, each matched with its own threshold from level_thresholds.
    #                   A span that several levels make is learned in the node of each.
    layout: str = "one_node"
    level_thresholds: tuple = thresholds_for(1.5)
    # node_per_level: how the ensembles of the level nodes become one order.
    #   pooled       KATO's own order, by the ranking key and then the name, over all of them together
    #   interleaved  the first of each level in the order of `levels`, then the second of each, and so on
    level_pool: str = "pooled"
    # what is given back
    #   first               the leading predictions, in order
    #   first_at_level      the leading predictions whose span is a `response_level`
    #   shortest_leading    the shortest of the `leading` predictions first
    #   enclosing_sentence  for a prediction shorter than a sentence, the sentence it lies in
    #   sentence            always one sentence: a sentence as it is, a shorter span by the sentence it lies
    #                       in, and a longer span passed over. Every response then has the same kind of length,
    #                       so two ways of asking can be compared without one gaining by longer responses.
    response: str = "first"
    response_level: str = "sentence"         # for first_at_level
    leading: int = 5                         # for shortest_leading
    responses: int = 5

    def __post_init__(self) -> None:
        for name, value, allowed in (
            ("cut", self.cut, CUT_RULES), ("entropy_counts", self.entropy_counts, COUNT_MODES),
            ("merge", self.merge, spans.MERGES), ("response", self.response, RESPONSES),
            ("response_level", self.response_level, spans.LEVELS), ("layout", self.layout, LAYOUTS),
            ("level_pool", self.level_pool, LEVEL_POOLS),
        ):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, not {value!r}")
        unknown = [level for level in self.levels if level not in spans.LEVELS]
        if unknown:
            raise ValueError(f"unknown levels {unknown}")
        object.__setattr__(self, "level_thresholds", tuple((str(k), float(v)) for k, v in (
            self.level_thresholds.items() if isinstance(self.level_thresholds, dict) else self.level_thresholds)))
        unknown = [level for level, _ in self.level_thresholds if level not in spans.LEVELS]
        if unknown:
            raise ValueError(f"level_thresholds names unknown levels {unknown}")
        if self.response in ("enclosing_sentence", "sentence") and "sentence" not in self.levels:
            raise ValueError(f"the {self.response} response needs the sentence level to be learned")

    def threshold(self, level: str | None = None) -> float:
        """The recall threshold of a level's node; of the one node when no level is given or none is set for it."""
        return dict(self.level_thresholds).get(level, self.recall_threshold) if level else self.recall_threshold

    def cut_rule(self, counts: cuts.Counts | None = None):
        if self.cut == "fixed":
            return cuts.FixedLength(self.fixed_length)
        if self.cut == "word_list":
            return cuts.WordList()
        direction = self.cut.split("_", 1)[1]
        return cuts.Entropy(direction, self.entropy_threshold, counts if counts is not None else cuts.Counts())

    def session(self, level: str | None = None) -> dict:
        """The KATO session settings this configuration asks for; with `level`, those of that level's node."""
        filters = {}
        if "jaccard" in self.filter_pipeline:
            filters = {"jaccard_threshold": self.jaccard_threshold, "jaccard_min_overlap": self.jaccard_min_overlap}
        return {
            **filters,
            "recall_threshold": self.threshold(level),
            "max_predictions": self.max_predictions,
            "rank_sort_algo": self.rank_sort_algo,
            "filter_pipeline": list(self.filter_pipeline),
            "max_pattern_length": 0,
            "stm_mode": "CLEAR",
            "process_predictions": False,
            "use_token_matching": True,
            "sort_symbols": True,
        }

    def as_dict(self) -> dict:
        return asdict(self)
