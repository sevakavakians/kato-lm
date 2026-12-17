"""The agent's own logic, with a stand-in node that keeps patterns in a dict.

The stand-in is not KATO's matching: it returns every pattern that shares a symbol with the question,
most shared symbols first. It is here to exercise learning order, traces and the choice of response.
KATO itself is exercised in test_live.py.
"""

import dataclasses
import hashlib

import pytest

from kato_lm2 import agent as agent_module
from kato_lm2.agent import Agent, read_trace, trace
from kato_lm2.config import Config
from kato_lm2.data import Article


class StandInNode:
    def __init__(self):
        self.patterns = {}      # name -> (symbols, places)
        self.learn_order = []

    def learn(self, symbols, metadata=None):
        if len(symbols) < 2:
            return None
        name = "PTRN|" + hashlib.sha1(" ".join(symbols).encode()).hexdigest()
        stored = self.patterns.setdefault(name, (list(symbols), []))
        place = (metadata or {}).get("at")
        if place and place not in stored[1]:
            stored[1].append(place)
        self.learn_order.append(name)
        return name

    def predict(self, symbols):
        asked = set(symbols)
        hits = [(len(asked & set(p)), name) for name, (p, _) in self.patterns.items() if asked & set(p)]
        hits.sort(key=lambda h: (-h[0], h[1]))
        return {"predictions": [{"name": n[5:], "sequence": [[s] for s in self.patterns[n][0]], "potential": float(k)}
                                for k, n in hits], "chance_posterior": 0.5, "ends_here": 0.0}

    def pattern(self, name):
        name = name if name.startswith("PTRN|") else "PTRN|" + name
        symbols, places = self.patterns[name]
        return {"name": name, "pattern_data": [[s] for s in symbols], "metadata": {"at": list(places)}}


ARTICLE = Article("Rome_(city)", "Rome (city)", (
    "Rome is old (very old). It has seven hills, they say.",
    "The Tiber runs through Rome and it is slow in summer.",
))


def test_trace_round_trip_survives_any_title():
    value = trace("A|B, C (d)", 3, 10, 25, "merged")
    assert read_trace(value) == ("A|B, C (d)", 3, 10, 25, "merged")


def test_learning_gives_every_span_with_its_place_and_counts_levels():
    node = StandInNode()
    agent = Agent(node)
    learned = agent.learn(ARTICLE)
    assert sum(learned.values()) == len(node.learn_order) and learned == agent.learned
    for name, (symbols, places) in node.patterns.items():
        for place in places:
            title, paragraph, a, b, level = read_trace(place)
            assert title == "Rome_(city)" and level.split("+")[0] in learned
            assert ARTICLE.paragraphs[paragraph][a:b].split()[0].startswith(symbols[0].split("%")[0])
    with pytest.raises(ValueError):
        agent.learn(ARTICLE)


def test_a_response_is_the_exact_text_of_its_span_with_its_source():
    agent = Agent(StandInNode())
    agent.learn(ARTICLE)
    answers, ensemble = agent.ask("How many hills does Rome have, they say?")
    assert answers and ensemble["predictions"] >= len(answers) and ensemble["chance_posterior"] == 0.5
    for answer in answers:
        assert answer.text == ARTICLE.paragraphs[answer.paragraph][answer.char_start:answer.char_end]
        assert answer.article == "Rome_(city)" and answer.places >= 1
    assert len(answers) <= agent.config.responses


def test_response_rules_choose_differently():
    def first_levels(**changes):
        agent = Agent(StandInNode(), dataclasses.replace(Config(), **changes))
        agent.learn(ARTICLE)
        return [a.level for a in agent.ask("It has seven hills in Rome")[0]]

    sentences = first_levels(response="first_at_level", response_level="sentence")
    assert sentences and all("sentence" in level.split("+") for level in sentences)
    # both paragraphs share words with the question; one is two sentences, the other a single sentence
    assert first_levels(response="first_at_level", response_level="paragraph") == ["group2+paragraph", "sentence+paragraph"]
    # shortest_leading: the leading four candidates, shortest pattern first
    node = StandInNode()
    agent = Agent(node, dataclasses.replace(Config(), response="shortest_leading", leading=4))
    agent.learn(ARTICLE)
    answers = agent.ask("It has seven hills in Rome")[0]
    sizes = [len(node.patterns["PTRN|" + a.pattern][0]) for a in answers]
    leading = [p["name"] for p in node.predict(["It", "has", "seven", "hills", "in", "Rome"])["predictions"][:4]]
    assert len(answers) == 4 and sizes == sorted(sizes) and sorted(a.pattern for a in answers) == sorted(leading)


def test_a_question_that_matches_nothing_gets_no_response():
    agent = Agent(StandInNode())
    agent.learn(ARTICLE)
    answers, ensemble = agent.ask("zzz qqq")
    assert answers == [] and ensemble["predictions"] == 0


def test_the_counting_pass_reads_everything_before_cutting():
    config = dataclasses.replace(Config(), cut="entropy_backward", entropy_threshold=0.9, entropy_counts="counting_pass")
    agent = Agent(StandInNode(), config)
    agent.count_first([ARTICLE])
    pairs = agent.counts.pairs
    agent.learn(ARTICLE)
    assert pairs > 0 and agent.counts.pairs == pairs            # learning adds no counts in this mode
    single = Agent(StandInNode(), dataclasses.replace(config, entropy_counts="so_far"))
    single.learn(ARTICLE)
    assert single.counts.pairs == pairs                          # a single pass ends with the same counts


def test_config_refuses_unknown_values_and_names_its_session_settings():
    with pytest.raises(ValueError):
        Config(cut="clauses")
    with pytest.raises(ValueError):
        Config(levels=("segment", "clause"))
    session = Config().session()
    assert session["filter_pipeline"] == [] and "jaccard_threshold" not in session
    assert Config(filter_pipeline=("jaccard",)).session()["jaccard_threshold"] == 0.05
    assert agent_module.TRACE_KEY == "at"
