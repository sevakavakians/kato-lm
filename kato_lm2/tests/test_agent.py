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
from kato_lm2.config import Config, thresholds_for
from kato_lm2.data import Article
from kato_lm2.node import pattern_name
from kato_lm2.spans import LEVELS, Paragraph, paragraph_spans


class StandInNode:
    def __init__(self):
        self.patterns = {}      # name -> (symbols, places)
        self.learn_order = []

    def learn(self, symbols, metadata=None):
        if len(symbols) < 2:
            return None
        name = "PTRN|" + pattern_name(symbols)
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


# ---------------------------------------------------------------- a node for each level


def level_agent(**changes):
    config = dataclasses.replace(Config(), layout="node_per_level", **changes)
    return Agent(nodes={level: StandInNode() for level in config.levels}, config=config)


def test_layout_needs_its_nodes():
    with pytest.raises(ValueError, match="needs `node`"):
        Agent()
    with pytest.raises(ValueError, match="missing: \\['paragraph'\\]"):
        Agent(nodes={level: StandInNode() for level in LEVELS[:-1]}, config=Config(layout="node_per_level"))


def test_each_level_node_holds_the_spans_of_its_level_and_no_other():
    agent = level_agent()
    agent.learn(ARTICLE)
    expected = {level: set() for level in LEVELS}
    for block in ARTICLE.paragraphs:
        paragraph = Paragraph.of(block)
        for span in paragraph_spans(paragraph, Config().cut_rule()):
            for level in span.levels:
                expected[level].add("PTRN|" + pattern_name(paragraph.symbols(span.start, span.end)))
    for level in LEVELS:
        assert set(agent.nodes[level].patterns) == expected[level], level
    # The second paragraph is one sentence: that span is learned in the sentence node and in the paragraph node.
    assert expected["sentence"] & expected["paragraph"]
    # Every place a level node holds names that level.
    for level in LEVELS:
        for _, places in agent.nodes[level].patterns.values():
            assert all(level in read_trace(place)[4].split("+") for place in places)


def scripted(agent, lists):
    """Give each level node a fixed ensemble of spans it has learned, in the order given, with the scores given."""
    for level, picks in lists.items():
        node = agent.nodes[level]
        names = sorted(node.patterns)
        predictions = [{"name": names[i][5:], "sequence": [[s] for s in node.patterns[names[i]][0]], "potential": score}
                       for i, score in picks]
        node.predict = lambda symbols, predictions=predictions: {
            "predictions": predictions, "chance_posterior": 0.25, "ends_here": 0.0}


def test_pooled_order_is_katos_order_over_all_level_nodes():
    agent = level_agent(responses=10)
    agent.learn(ARTICLE)
    scripted(agent, {"segment": [(0, 3.0), (1, 1.0)], "sentence": [(0, 2.0), (1, 1.0)], "paragraph": [(0, 2.5)]})
    ranked, ensemble = agent.rank("anything")
    scores = [p["potential"] for _, p in ranked]
    assert scores == sorted(scores, reverse=True) == [3.0, 2.5, 2.0, 1.0, 1.0]
    tied = [(key, p["name"]) for key, p in ranked if p["potential"] == 1.0]
    assert [name for _, name in tied] == sorted((name for _, name in tied), reverse=True)   # by name, highest first
    assert ensemble["predictions"] == 5 and ensemble["levels"]["segment"] == {
        "chance_posterior": 0.25, "ends_here": 0.0, "predictions": 2}
    assert ensemble["levels"]["merged"]["predictions"] == 0


def test_interleaved_order_takes_the_first_of_each_level_then_the_second():
    agent = level_agent(level_pool="interleaved", responses=10)
    agent.learn(ARTICLE)
    scripted(agent, {"segment": [(0, 3.0), (1, 1.0)], "sentence": [(0, 2.0), (1, 1.0)], "paragraph": [(0, 2.5)]})
    ranked, _ = agent.rank("anything")
    assert [(key, p["potential"]) for key, p in ranked] == [
        ("segment", 3.0), ("sentence", 2.0), ("paragraph", 2.5), ("segment", 1.0), ("sentence", 1.0)]


def test_a_span_that_two_level_nodes_return_is_given_once():
    agent = level_agent(responses=10)
    agent.learn(ARTICLE)
    shared = sorted(set(agent.nodes["sentence"].patterns) & set(agent.nodes["paragraph"].patterns))[0]
    for level in ("sentence", "paragraph"):
        node = agent.nodes[level]
        node.predict = lambda symbols, node=node: {"predictions": [
            {"name": shared[5:], "sequence": [[s] for s in node.patterns[shared][0]], "potential": 1.0}]}
    answers, ensemble = agent.ask("anything")
    assert ensemble["predictions"] == 2 and len(answers) == 1
    assert answers[0].node == "sentence" and answers[0].level == "sentence+paragraph"


# ---------------------------------------------------------------- the enclosing sentence


def test_enclosing_sentence_gives_the_learned_sentence_of_a_shorter_match():
    node = StandInNode()
    agent = Agent(node, dataclasses.replace(Config(), response="enclosing_sentence"))
    agent.learn(ARTICLE)
    plain = Agent(node, Config(), articles=agent.articles, places=agent.places)
    question = "seven hills"
    first = plain.ask(question)[0][0]
    assert first.text == "It has seven hills," and first.level == "segment"      # shorter than its sentence
    answers, _ = agent.ask(question)
    answer = answers[0]
    assert answer.text == "It has seven hills, they say." and answer.level == "sentence"
    assert answer.via == first.pattern and answer.via_level == "segment" and answer.metrics == first.metrics
    # The sentence is a learned pattern, and its name is the one KATO gives its symbols.
    paragraph = Paragraph.of(ARTICLE.paragraphs[0])
    stored = node.pattern(answer.pattern)
    assert [e[0] for e in stored["pattern_data"]] == paragraph.symbols(*paragraph.sentence_ranges[1])
    assert answer.places == 1
    # No sentence is given twice, though several of the leading spans lie in it.
    assert len({(a.paragraph, a.char_start, a.char_end) for a in answers}) == len(answers)
    for a in answers:
        assert a.text == ARTICLE.paragraphs[a.paragraph][a.char_start:a.char_end]
        assert set(a.level.split("+")) & {"sentence", "group2", "group3", "paragraph"}


def test_enclosing_sentence_leaves_a_sentence_or_longer_as_it_is():
    node = StandInNode()
    agent = Agent(node, dataclasses.replace(Config(), response="enclosing_sentence", levels=("sentence", "paragraph")))
    agent.learn(ARTICLE)
    answers, _ = agent.ask("The Tiber runs through Rome and it is slow in summer .")
    assert answers[0].via == "" and answers[0].level == "sentence+paragraph"


def test_enclosing_sentence_with_a_node_for_each_level_reads_the_sentence_node():
    agent = level_agent(response="enclosing_sentence")
    agent.learn(ARTICLE)
    answers, _ = agent.ask("seven hills")
    assert answers[0].text == "It has seven hills, they say." and answers[0].node == "sentence"
    assert "PTRN|" + answers[0].pattern in agent.nodes["sentence"].patterns


def test_settings_are_checked():
    with pytest.raises(ValueError, match="sentence level"):
        Config(response="enclosing_sentence", levels=("segment", "merged"))
    with pytest.raises(ValueError, match="layout"):
        Config(layout="two_nodes")
    with pytest.raises(ValueError, match="unknown levels"):
        Config(level_thresholds={"clause": 0.2})
    config = Config(layout="node_per_level", level_thresholds={"sentence": 0.2})
    assert config.session("sentence")["recall_threshold"] == 0.2
    assert config.session("segment")["recall_threshold"] == config.recall_threshold == config.session()["recall_threshold"]
    assert dict(Config().level_thresholds) == dict(thresholds_for(1.5)) and set(dict(Config().level_thresholds)) == set(LEVELS)
    assert dict(thresholds_for(2, lengths=(("sentence", 28.0),), question_length=12.0)) == {"sentence": 0.1}


def test_sentence_response_is_always_one_sentence():
    node = StandInNode()
    agent = Agent(node, dataclasses.replace(Config(), response="sentence", responses=50))
    agent.learn(ARTICLE)
    answers, _ = agent.ask("Rome is old and the Tiber is slow , they say .")
    sentences = set()
    for block in ARTICLE.paragraphs:
        paragraph = Paragraph.of(block)
        for a, b in paragraph.sentence_ranges:
            sentences.add(block[paragraph.tokens[a].start:paragraph.tokens[b - 1].end])
    assert {a.text for a in answers} == sentences and len(answers) == len(sentences) == 3
    assert all("sentence" in a.level.split("+") for a in answers)
    with pytest.raises(ValueError, match="sentence level"):
        Config(response="sentence", levels=("segment", "paragraph"))
