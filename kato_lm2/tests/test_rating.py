import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kato_lm2 import data, rating
from kato_lm2.rating import Response

# The official script is not kept in this repository. Point this at a checkout of
# rajpurkar/SQuAD-explorer (commit eee5fdb) to run the gate.
SQUAD_DIR = os.environ.get("KATO_LM2_SQUAD_DIR")
OFFICIAL_SHA256 = "710840ce2c2c61716334c056777032f24660b83eb9869a451036e6a24d8103c4"


def test_normalisation_is_the_official_rule():
    assert rating.normalize_answer("The  Broncos' 24–10 win, a rout!") == "broncos 24–10 win rout"
    assert rating.normalize_answer("An apple a day") == "apple day"
    assert rating.normalize_answer("the") == ""


def test_exact_and_f1():
    assert rating.exact("Denver Broncos", "the denver broncos.") == 1
    assert rating.exact("Denver Broncos", "Broncos") == 0
    assert rating.f1("Denver Broncos", "Broncos") == pytest.approx(2 / 3)
    assert rating.f1("Denver Broncos", "Carolina Panthers") == 0.0
    # "a" and the comma go, six words stay: precision 1/6, recall 1
    assert rating.f1("1978", "It began in 1978 , after a vote") == pytest.approx(2 / 7)
    assert rating.f1("the", "a") == 1.0 and rating.f1("the", "cat") == 0.0     # a reference that normalises to nothing


def test_an_answer_is_found_only_as_whole_words():
    assert rating.contains_answer(["1978"], "The league switched in 1978, they say.")
    assert not rating.contains_answer(["art"], "The party was over.")
    assert rating.contains_answer(["wrong", "Santa Clara, California"], "at Levi's Stadium in Santa Clara California")
    assert not rating.contains_answer(["the"], "the the the")                  # an empty reference finds nothing


def test_rate_reports_the_first_response_and_the_best_of_the_first_five():
    refs = ["Denver Broncos", "Broncos"]
    responses = [Response("Carolina Panthers lost", "Other"), Response("The Denver Broncos won", "Super_Bowl_50"),
                 Response("Denver Broncos", "Super_Bowl_50")] + [Response("filler", "X")] * 3 + [Response("Broncos", "Super_Bowl_50")]
    row = rating.rate(refs, "Super_Bowl_50", responses)
    assert (row["right_article@1"], row["answer_in_response@1"], row["exact@1"], row["f1@1"]) == (False, False, 0, 0.0)
    assert (row["right_article@5"], row["answer_in_response@5"], row["exact@5"], row["f1@5"]) == (True, True, 1, 1.0)
    assert row["responses"] == 7
    none = rating.rate(refs, "Super_Bowl_50", [])
    assert none["responses"] == 0 and none["f1@5"] == 0.0 and none["right_article@1"] is False


def test_summarise_gives_percentages():
    rows = [rating.rate(["x y"], "A", [Response("x y", "A")]), rating.rate(["x y"], "A", [Response("x", "B")]), rating.rate(["x y"], "A", [])]
    out = rating.summarise(rows)
    assert out["questions"] == 3 and out["answered"] == 2
    assert out["exact@1"] == pytest.approx(100 / 3) and out["right_article@1"] == pytest.approx(100 / 3)
    assert out["f1@1"] == pytest.approx(100 * (1 + 2 / 3) / 3)
    assert list(out)[2:] == sorted(list(out)[2:])


@pytest.mark.skipif(not SQUAD_DIR, reason="set KATO_LM2_SQUAD_DIR to a checkout of rajpurkar/SQuAD-explorer")
def test_gate_exact_and_f1_agree_with_the_official_script(tmp_path):
    """The gate of the plan: on 10,570 varied predictions the two give the same exact match and F1."""
    script = Path(SQUAD_DIR) / "evaluate-v2.0.py"
    dev = Path(SQUAD_DIR) / "dataset" / "dev-v1.1.json"
    data.check_pin(script, OFFICIAL_SHA256)
    questions = data.load_questions(dev)
    predictions = {}
    for i, q in enumerate(questions):
        first, last = q.references[0], q.references[-1]
        predictions[q.id] = [first, f"the {first} of it", "nothing of the kind", last.upper() + "!", "", f"{last} {first}"][i % 6]
    (tmp_path / "pred.json").write_text(json.dumps(predictions))
    official = json.loads(subprocess.run(
        [sys.executable, str(script), str(dev), str(tmp_path / "pred.json")],
        check=True, capture_output=True, text=True).stdout)
    rows = [rating.rate(q.references, q.title, [Response(predictions[q.id])]) for q in questions]
    ours = rating.summarise(rows)
    assert official["total"] == ours["questions"] == 10570
    assert ours["exact@1"] == pytest.approx(official["exact"], abs=1e-9)
    assert ours["f1@1"] == pytest.approx(official["f1"], abs=1e-9)
