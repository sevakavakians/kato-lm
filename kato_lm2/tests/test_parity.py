"""The in-process node against a live KATO: the same spans, the same questions, the same answers.

Needs both: KATO_LM2_URL for a live KATO, and the optional packages of kato_lm2/inprocess.py. The gate on real
articles is experiments/squad/parity_gate.py; this is its small, fixed form.
"""

import dataclasses
import json
import os

import pytest

from kato_lm2.agent import Agent
from kato_lm2.config import Config
from kato_lm2.data import Article
from kato_lm2.node import RestNode

URL = os.environ.get("KATO_LM2_URL")
try:
    from kato_lm2.inprocess import InProcessNode, _load
    _load()
    HAVE = True
except ImportError:
    HAVE = False
pytestmark = pytest.mark.skipif(not (URL and HAVE), reason="needs KATO_LM2_URL and the in-process packages")

ARTICLES = (
    Article("Rome_(city)", "Rome (city)", (
        "Rome is old (very old). It has seven hills, they say.",
        "The Tiber runs through Rome and it is slow in summer. Nobody swims in the Tiber now.",
    )),
    Article("Tiber", "Tiber", (
        "The Tiber is a river. It runs through Rome and it reaches the sea at Ostia. In summer the Tiber is slow.",
        "Nobody swims in the Tiber now. The Tiber was once the border of Rome, they say.",
    )),
)
QUESTIONS = ("What runs through Rome?", "Who swims in the Tiber now?", "How many hills does Rome have?",
             "Where does the Tiber reach the sea?", "zzzz qqqq", "the", "Is the Tiber slow in summer, they say?")
SERVER_ONLY = ("count", "processor_id", "session_id", "time", "unique_id")


def same(local: dict, remote: dict) -> bool:
    remote = {k: v for k, v in remote.items() if k not in SERVER_ONLY}
    return json.dumps(local, sort_keys=True) == json.dumps(remote, sort_keys=True)


@pytest.mark.parametrize("changes", [
    {},
    {"rank_sort_algo": "snr", "recall_threshold": 0.05, "max_predictions": 7},
    {"rank_sort_algo": "good_odds", "response": "enclosing_sentence", "merge": "runs"},
    {"rank_sort_algo": "tfidf_score", "recall_threshold": 0.3},
    {"layout": "node_per_level", "response": "enclosing_sentence"},
    {"layout": "node_per_level", "level_pool": "interleaved", "rank_sort_algo": "similarity"},
])
def test_in_process_and_live_kato_agree(changes):
    config = dataclasses.replace(Config(), **changes)
    keys = config.levels if config.layout == "node_per_level" else (None,)
    local = {key: InProcessNode(f"parity__{key}", config.session(key)) for key in keys}
    remote = {key: RestNode(URL, f"kato_lm2_test_parity__{key}", config.session(key)) for key in keys}
    try:
        for node in remote.values():
            node.clear_all()
        if config.layout == "node_per_level":
            agents = [Agent(nodes=local, config=config), Agent(nodes=remote, config=config)]
        else:
            agents = [Agent(local[None], config), Agent(remote[None], config)]
        for article in ARTICLES:
            assert agents[0].learn(article) == agents[1].learn(article)
        assert agents[0].places == agents[1].places
        for key in keys:
            assert local[key].count() == remote[key].count()
            for _, name in (k for k in agents[0].places if k[0] == (key or "")):
                a, b = local[key].pattern(name), remote[key].pattern(name)
                assert all(a[field] == b[field] for field in ("name", "pattern_data", "length", "frequency")), name
                assert sorted(a["metadata"]["at"]) == sorted(b["metadata"]["at"])
        for question in QUESTIONS:
            symbols = [w for w in question.replace("?", " ?").replace(",", " ,").split()]
            for key in keys:
                assert same(local[key].predict(symbols), remote[key].predict(symbols)), (question, key)
            assert agents[0].ask(question) == agents[1].ask(question), question
    finally:
        for node in remote.values():
            node.clear_all()
            node.close()
