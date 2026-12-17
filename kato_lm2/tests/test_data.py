import json

import pytest

from kato_lm2 import data


def test_stride_sample_is_fixed_and_spread():
    items = list(range(100))
    assert data.stride_sample(items, 10) == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert data.stride_sample(items, 3) == [0, 33, 66]
    assert data.stride_sample(items, 500) == items
    assert data.stride_sample(items, 7) == data.stride_sample(items, 7)


def test_questions_keep_file_order_and_distinct_references(tmp_path):
    squad = {"data": [{"title": "A_B", "paragraphs": [{"context": "x", "qas": [
        {"id": "q1", "question": "Who?", "answers": [{"text": "Ann", "answer_start": 0}, {"text": "Ann", "answer_start": 0}, {"text": "Ann B", "answer_start": 0}]},
        {"id": "q2", "question": "When?", "answers": [{"text": "1978", "answer_start": 0}]}]}]}]}
    path = tmp_path / "s.json"
    path.write_text(json.dumps(squad))
    qs = data.load_questions(path)
    assert [(q.id, q.title, q.question, q.references) for q in qs] == [("q1", "A_B", "Who?", ("Ann", "Ann B")), ("q2", "A_B", "When?", ("1978",))]


def test_articles_drop_the_title_block_and_empty_blocks(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps({"squad_title": "A_B", "id": "A B", "text": "A B\n\nFirst paragraph.\n\n\n\n Second one. \n\n"}) + "\n")
    (article,) = data.load_articles(path)
    assert (article.title, article.id, article.paragraphs) == ("A_B", "A B", ("First paragraph.", "Second one."))


def test_a_file_that_is_not_the_pinned_one_is_refused(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    data.check_pin(path, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    with pytest.raises(ValueError):
        data.check_pin(path, "00")
