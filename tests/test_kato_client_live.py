"""Live check: tools/kato_client.py works with KATO 9.0 the way kato-lm uses it.

Each test opens clients with the arguments kato-lm's code and notebooks pass
(tools/hierarchical_learning.py, tools/hierarchical_builder.py,
generation.ipynb, test_prediction.ipynb) and makes the calls they make.

It talks to a real KATO and writes to nodes named test_katolm_<hex>, which it
clears afterwards. It runs only against the KATO named by KATO_BASE_URL and
refuses localhost:8000, so it never reaches a KATO in use:

    KATO_BASE_URL=http://127.0.0.1:18000 python -m pytest tests/test_kato_client_live.py

A failure that shows the client does not work with 9.0 is tagged [BUG-KATOLM-9].
"""

import importlib.util
import os
import uuid
from pathlib import Path
from urllib.parse import urlparse

import pytest
import requests

BASE_URL = os.environ.get("KATO_BASE_URL", "")
CLIENT_PATH = Path(__file__).resolve().parents[1] / "tools" / "kato_client.py"

_url = urlparse(BASE_URL)
if not BASE_URL or (_url.hostname in ("localhost", "127.0.0.1", "::1") and _url.port in (None, 8000)):
    pytest.skip("set KATO_BASE_URL to a KATO for tests (never localhost:8000)", allow_module_level=True)


def _client_class():
    spec = importlib.util.spec_from_file_location("katolm_kato_client", CLIENT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KATOClient


def expect_fixed(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(f"[BUG-KATOLM-9] {message}")


@pytest.fixture
def open_client():
    """Open clients like kato-lm does; clear and close them afterwards."""
    opened = []

    def _open(**kwargs):
        kwargs.setdefault("base_url", BASE_URL)
        kwargs.setdefault("node_id", f"test_katolm_{uuid.uuid4().hex[:12]}")
        try:
            client = _client_class()(**kwargs)
        except Exception as error:  # noqa: BLE001 - reported by the test
            expect_fixed(False, f"KATOClient({kwargs}) raised {type(error).__name__}: {str(error)[:300]}")
        opened.append(client)
        return client

    yield _open
    for client in opened:
        try:
            client.clear_all()
        finally:
            client.close()


def _learn_tokens(client, tokens):
    """One token per event, learned at the end, as kato-lm's node0 does."""
    result = client.observe_sequence([{"strings": [t]} for t in tokens], learn_at_end=True)
    assert result["observations_processed"] == len(tokens), result
    return result


def test_a_training_node_opens_learns_and_reports(open_client):
    # tools/hierarchical_learning.py
    node = open_client(max_pattern_length=0, stm_mode="CLEAR", process_predictions=False)
    _learn_tokens(node, ["The", "cat", "sat", "on", "the", "mat"])
    assert node.get_pattern_count()["pattern_count"] == 1
    stats = node.get_stats(minutes=10)
    assert "time_series" in stats, stats


def test_a_generation_node_takes_the_notebook_config_and_predicts(open_client):
    # tools/hierarchical_builder.py, then generation.ipynb / test_prediction.ipynb
    node = open_client(max_pattern_length=0, recall_threshold=0.1, max_predictions=10,
                       stm_mode="CLEAR", process_predictions=False, timeout=1200)
    node.update_session_config({
        "use_token_matching": True,
        "filter_pipeline": ["jaccard"],
        "jaccard_threshold": 0.3,
        "jaccard_min_overlap": 2,
        "rank_sort_algo": "tfidf_score",
        "recall_threshold": 0.3,
        "max_predictions": 10,
        "max_candidates_per_stage": 1000,
    })
    config = node.get_session_config()
    assert (config["recall_threshold"], config["max_predictions"], config["filter_pipeline"]) == (0.3, 10, ["jaccard"])

    _learn_tokens(node, ["Among", "the", "most", "common", "in"])
    node.clear_stm()
    for token in ["Among", "the", "most"]:
        node.observe(strings=[token])
    predictions = node.get_predictions()["predictions"]
    assert predictions, "the learned chunk is predicted"
    best = predictions[0]
    assert best["present"] == [["Among"], ["the"], ["most"]] and best["future"] == [["common"], ["in"]], best
    pattern = node.get_pattern(best["name"])["pattern"]["pattern"]
    assert pattern["pattern_data"] == [["Among"], ["the"], ["most"], ["common"], ["in"]]
    info = node.get_session_info()
    assert info["session_id"] and node.check_session_exists()["exists"] is True


def test_rank_sort_algo_is_taken_by_the_constructor(open_client):
    # generation.ipynb, node1-node3
    node = open_client(max_pattern_length=0, recall_threshold=0.1, max_predictions=10,
                       rank_sort_algo="tfidf_score", process_predictions=False)
    assert node.get_session_config()["rank_sort_algo"] == "tfidf_score"


def test_training_finalizes(open_client):
    # training.ipynb
    node = open_client(max_pattern_length=0)
    _learn_tokens(node, ["a", "b", "c"])
    assert node.finalize_training()["patterns_processed"] == 1


def test_session_data_is_read_from_the_session(open_client):
    node = open_client()
    node.observe(strings=["x"])
    session = node._session_id
    try:
        percept = node.get_percept_data()
    except requests.HTTPError as error:
        percept = f"{type(error).__name__}: {str(error)[:200]}"
    expect_fixed(isinstance(percept, dict) and node._session_id == session,
                 f"get_percept_data() answered {str(percept)[:200]} and the session went "
                 f"{session} -> {node._session_id}")
    node.get_cognition_data()


def test_an_unknown_pattern_keeps_the_session(open_client):
    node = open_client()
    node.observe(strings=["kept"])
    session = node._session_id
    with pytest.raises(requests.HTTPError) as raised:
        node.get_pattern("0" * 40)
    assert raised.value.response.status_code == 404
    expect_fixed(node._session_id == session and node.get_stm()["stm"] == [["kept"]],
                 f"a pattern 404 replaced the session ({session} -> {node._session_id}) "
                 f"and its STM is {node.get_stm()['stm']}")


def test_character_level_order_is_a_node_setting(open_client):
    # A node that keeps the observed order within an event, as character-level
    # matching needs, sets the node's sort_symbols (a session config refuses it).
    node = open_client()
    expect_fixed(hasattr(node, "update_node_config"), "the client cannot set node configuration")
    node.update_node_config({"sort_symbols": False})
    node.observe(strings=["b", "a"])
    assert node.get_stm()["stm"] == [["b", "a"]]
