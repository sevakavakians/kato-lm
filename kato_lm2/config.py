"""Every choice that data can settle is a setting here, with its starting value."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from . import cuts, spans

CUT_RULES = ("fixed", "word_list", "entropy_forward", "entropy_backward", "entropy_both")
COUNT_MODES = ("so_far", "counting_pass")
RESPONSES = ("first", "first_at_level", "shortest_leading")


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
    filter_pipeline: tuple = ("jaccard",)
    # what is given back
    response: str = "first"
    response_level: str = "sentence"         # for first_at_level
    leading: int = 5                         # for shortest_leading
    responses: int = 5

    def __post_init__(self) -> None:
        for name, value, allowed in (
            ("cut", self.cut, CUT_RULES), ("entropy_counts", self.entropy_counts, COUNT_MODES),
            ("merge", self.merge, spans.MERGES), ("response", self.response, RESPONSES),
            ("response_level", self.response_level, spans.LEVELS),
        ):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, not {value!r}")
        unknown = [level for level in self.levels if level not in spans.LEVELS]
        if unknown:
            raise ValueError(f"unknown levels {unknown}")

    def cut_rule(self, counts: cuts.Counts | None = None):
        if self.cut == "fixed":
            return cuts.FixedLength(self.fixed_length)
        if self.cut == "word_list":
            return cuts.WordList()
        direction = self.cut.split("_", 1)[1]
        return cuts.Entropy(direction, self.entropy_threshold, counts if counts is not None else cuts.Counts())

    def session(self) -> dict:
        """The KATO session settings this configuration asks for."""
        return {
            "recall_threshold": self.recall_threshold,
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
