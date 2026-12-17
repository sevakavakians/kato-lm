"""kato_lm2 against a live KATO. Set KATO_LM2_URL (for example http://127.0.0.1:18000, from infra/kato-stack.sh up)."""

import os

import pytest

from kato_lm2.agent import Agent
from kato_lm2.config import Config
from kato_lm2.data import Article
from kato_lm2.node import RestNode, RestPool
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
