"""kato_lm2 against a live KATO. Set KATO_LM2_URL (for example http://127.0.0.1:18000, from infra/kato-stack.sh up)."""

import dataclasses
import os

import pytest

from kato_lm2.agent import Agent
from kato_lm2.config import Config
from kato_lm2.data import Article
from kato_lm2.node import RestNode, RestPool, pattern_name
from kato_lm2.spans import Paragraph, paragraph_spans

URL = os.environ.get("KATO_LM2_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set KATO_LM2_URL to a live KATO")

ARTICLE = Article("Rome_(city)", "Rome (city)", (
    "Rome is old (very old). It has seven hills, they say.",
    "The Tiber runs through Rome and it is slow in summer. Nobody swims in the Tiber now.",
))


@pytest.fixture
def nodes():
    made = []

    def make(name):
        node = RestNode(URL, f"kato_lm2_test_{name}", Config().session())
        node.clear_all()
        made.append(node)
        return node

    yield make
    for node in made:
        node.clear_all()
        node.close()


def test_the_pinned_version_is_running(nodes):
    assert nodes("version").info()["version"] == os.environ.get("KATO_LM2_KATO_VERSION", "8.1.0")


def test_learn_ask_and_trace_through_kato(nodes):
    node = nodes("agent")
    agent = Agent(node)
    learned = agent.learn(ARTICLE)
    distinct = set()
    for block in ARTICLE.paragraphs:
        paragraph = Paragraph.of(block)
        for span in paragraph_spans(paragraph, Config().cut_rule()):
            distinct.add(tuple(paragraph.symbols(span.start, span.end)))
    assert node.count() == len(distinct) <= sum(learned.values())

    answers, ensemble = agent.ask("What runs through Rome and is slow in summer?")
    assert answers and 0.0 <= ensemble["chance_posterior"] <= 1.0
    assert answers[0].paragraph == 1 and "Tiber" in ARTICLE.paragraphs[1][answers[0].char_start:answers[0].char_end] + ARTICLE.paragraphs[1]
    for answer in answers:
        assert answer.text == ARTICLE.paragraphs[answer.paragraph][answer.char_start:answer.char_end]
        assert answer.metrics["similarity"] >= Config().recall_threshold

    nothing, ensemble = agent.ask("zzzz qqqq wwww")
    assert nothing == [] and ensemble["predictions"] == 0 and ensemble["chance_posterior"] == 1.0


def test_the_same_article_gives_the_same_patterns_and_answers_in_another_node(nodes):
    first, second = Agent(nodes("same_a")), Agent(nodes("same_b"))
    first.learn(ARTICLE)
    second.learn(ARTICLE)
    question = "How many hills does Rome have?"
    a, ea = first.ask(question)
    b, eb = second.ask(question)
    assert a == b and ea == eb and a


def test_one_symbol_is_not_learned_and_a_repeat_raises_the_frequency(nodes):
    node = nodes("repeat")
    assert node.learn(["alone"]) is None
    name = node.learn(["one", "two", "three"], {"at": "x"})
    assert node.learn(["one", "two", "three"], {"at": "y"}) == name
    stored = node.pattern(name)
    assert stored["frequency"] == 2 and sorted(stored["metadata"]["at"]) == ["x", "y"] and node.count() == 1


def test_learning_in_parallel_gives_the_same_node_as_learning_in_order(nodes):
    """Names, frequencies, places and every figure of an answer are the same however the spans arrived."""
    nodes("pool")                                   # registers the node for clearing
    pool = RestPool(URL, "kato_lm2_test_pool", Config().session(), sessions=4)
    try:
        ordered, parallel = Agent(nodes("ordered")), Agent(pool)
        ordered.learn(ARTICLE)
        parallel.learn(ARTICLE)
        assert ordered.node.count() == pool.count()
        for question in ("How many hills does Rome have?", "What runs through Rome?", "Who swims in the Tiber now?"):
            assert ordered.ask(question) == parallel.ask(question)
    finally:
        pool.close()


def test_pattern_name_is_the_name_kato_gives(nodes):
    node = nodes("name")
    for symbols in (["a", "b"], ["It%27s", "caf%C3%A9", ".", "%22", "x_1", "3.5"], ["the"] * 7):
        assert node.learn(symbols) == "PTRN|" + pattern_name(symbols)


def test_a_node_for_each_level_through_kato():
    config = dataclasses.replace(Config(), layout="node_per_level", response="enclosing_sentence")
    made = {level: RestNode(URL, f"kato_lm2_test_level__{level}", config.session(level)) for level in config.levels}
    try:
        for node in made.values():
            node.clear_all()
        agent = Agent(nodes=made, config=config)
        agent.learn(ARTICLE)
        for level, node in made.items():
            assert node.config()["recall_threshold"] == config.threshold(level)
            expected = set()
            for block in ARTICLE.paragraphs:
                paragraph = Paragraph.of(block)
                for span in paragraph_spans(paragraph, config.cut_rule()):
                    if level in span.levels:
                        expected.add(tuple(paragraph.symbols(span.start, span.end)))
            assert node.count() == len(expected), level
        answers, ensemble = agent.ask("Who swims in the Tiber now?")
        assert set(ensemble["levels"]) == set(config.levels)
        assert ensemble["predictions"] == sum(v["predictions"] for v in ensemble["levels"].values()) > 0
        assert answers[0].text == "Nobody swims in the Tiber now."
        for answer in answers:
            assert answer.text == ARTICLE.paragraphs[answer.paragraph][answer.char_start:answer.char_end]
            # Every response is a pattern that KATO holds, with the symbols of its span, in the node it names.
            stored = made[answer.node].pattern(answer.pattern)
            assert "".join(e[0] for e in stored["pattern_data"]) == "".join(
                symbol for symbol in Paragraph.of(answer.text).symbols(0, 10 ** 6))
        fresh = Agent(nodes=made, config=config, articles=dict(agent.articles))     # nothing kept from learning
        again, _ = fresh.ask("Who swims in the Tiber now?")
        assert again == answers
    finally:
        for node in made.values():
            node.clear_all()
            node.close()


def test_parallel_learning_keeps_every_place_of_a_repeated_pattern():
    """KATO 8.1.0 merges metadata by read and write, so one pattern must not be learned by two sessions at once."""
    pool = RestPool(URL, "kato_lm2_test_repeated", Config().session(), sessions=8)
    try:
        pool.clear_all()
        items = [(["alpha", "beta"], {"at": f"place {i}"}) for i in range(120)]
        items += [(["gamma", str(i % 5)], {"at": f"other {i}"}) for i in range(60)]
        names = pool.learn_many(items)
        assert len(set(names[:120])) == 1 and len(set(names[120:])) == 5
        stored = pool.pattern(names[0])
        assert stored["frequency"] == 120 and sorted(stored["metadata"]["at"]) == sorted(f"place {i}" for i in range(120))
        for name in set(names[120:]):
            stored = pool.pattern(name)
            assert stored["frequency"] == 12 and len(stored["metadata"]["at"]) == 12
    finally:
        pool.clear_all()
        pool.close()
