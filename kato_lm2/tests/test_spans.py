import pytest

from kato_lm2 import cuts, spans

EXAMPLE = "Here is a sentence that is very long and can be parsed in multiple lengths."


def texts(paragraph, result, level=None):
    return [paragraph.characters(s) for s in result if level is None or s.level == level]


def test_the_example_sentence_becomes_the_seven_patterns_of_the_brief():
    p = spans.Paragraph.of(EXAMPLE)
    result = spans.paragraph_spans(p, cuts.WordList(), levels=("segment", "merged", "sentence"))
    assert texts(p, result) == [
        "Here is a sentence", "that is very long", "and can be parsed", "in multiple lengths.",
        "Here is a sentence that is very long", "and can be parsed in multiple lengths.",
        EXAMPLE,
    ]
    assert [s.level for s in result] == ["segment"] * 4 + ["merged"] * 2 + ["sentence"]


def test_every_span_gives_back_its_exact_characters_and_symbols():
    text = "Rome  is old (very old). It has   seven hills, they say."
    p = spans.Paragraph.of(text)
    for s in spans.paragraph_spans(p, cuts.WordList()):
        assert p.characters(s) == text[s.char_start:s.char_end]
        assert p.words(s.start, s.end) == [t.text for t in p.tokens[s.start:s.end]]
        assert len(p.symbols(s.start, s.end)) == s.end - s.start >= 2


def test_a_range_is_given_once_at_the_first_level_that_makes_it():
    p = spans.Paragraph.of("Short one. Another short one.")
    result = spans.paragraph_spans(p, cuts.WordList())
    ranges = [(s.start, s.end) for s in result]
    assert len(ranges) == len(set(ranges))
    # each sentence is one segment, and the two together are the paragraph: every level is kept
    assert [s.label for s in result] == ["segment+sentence", "segment+sentence", "group2+paragraph"]
    assert [s.level for s in result] == ["segment", "segment", "group2"]


def test_groups_and_paragraph():
    p = spans.Paragraph.of("One is here. Two is here. Three is here. Four is here.")
    result = spans.paragraph_spans(p, cuts.FixedLength(99))
    assert texts(p, result, "group2") == ["One is here. Two is here.", "Two is here. Three is here.", "Three is here. Four is here."]
    assert texts(p, result, "group3") == ["One is here. Two is here. Three is here.", "Two is here. Three is here. Four is here."]
    assert texts(p, result, "paragraph") == [p.text]


def test_levels_can_be_left_out_and_short_spans_are():
    p = spans.Paragraph.of("Yes. Here is a sentence that is long.")
    only = spans.paragraph_spans(p, cuts.WordList(), levels=("sentence",))
    assert texts(p, only) == ["Yes.", "Here is a sentence that is long."]
    assert texts(p, spans.paragraph_spans(p, cuts.WordList(), levels=("sentence",), min_symbols=3)) == ["Here is a sentence that is long."]


def test_merging_by_runs_takes_every_run_short_of_the_sentence():
    p = spans.Paragraph.of(EXAMPLE)
    result = spans.paragraph_spans(p, cuts.WordList(), merge="runs", levels=("merged",))
    assert texts(p, result) == [
        "Here is a sentence that is very long", "that is very long and can be parsed", "and can be parsed in multiple lengths.",
        "Here is a sentence that is very long and can be parsed", "that is very long and can be parsed in multiple lengths.",
    ]


def test_an_odd_number_of_segments_merges_without_repeating_a_span():
    p = spans.Paragraph.of("Rome, the capital (of Italy) is old and grand and rich")
    result = spans.paragraph_spans(p, cuts.WordList(), levels=("segment", "merged", "sentence"))
    ranges = [(s.start, s.end) for s in result]
    assert len(ranges) == len(set(ranges))
    assert texts(p, result)[-1] == p.text


def test_a_single_pass_cuts_each_sentence_with_what_was_read_before_it():
    rule = cuts.Entropy("backward", 0.9)
    p = spans.Paragraph.of("We sat in parks. They ran in woods. He hid in barns. She sang in halls.")
    result = spans.paragraph_spans(p, rule, levels=("segment",), after_sentence=rule.counts.observe)
    # Nothing is known when the first two sentences are cut. By the third, "in" has had two different words
    # before it and so has the full stop: both are cut off, and a full stop alone is too short to be a span.
    assert texts(p, result) == ["We sat in parks.", "They ran in woods.", "He hid", "in barns", "She sang", "in halls"]


def test_the_same_input_gives_the_same_spans():
    text = "Rome is old (very old). It has seven hills, they say. Nobody counted them twice."
    a = spans.paragraph_spans(spans.Paragraph.of(text), cuts.WordList())
    b = spans.paragraph_spans(spans.Paragraph.of(text), cuts.WordList())
    assert a == b


def test_unknown_options_are_refused():
    p = spans.Paragraph.of(EXAMPLE)
    with pytest.raises(ValueError):
        spans.paragraph_spans(p, cuts.WordList(), merge="triples")
    with pytest.raises(ValueError):
        spans.paragraph_spans(p, cuts.WordList(), levels=("clause",))


def test_a_merged_span_joins_at_least_two_segments():
    """With an odd number of segments the last is carried up alone; it stays a segment and is not also `merged`."""
    paragraph = spans.Paragraph.of("one two three four five six seven eight nine ten.")
    made = spans.paragraph_spans(paragraph, cuts.FixedLength(2), min_symbols=1)     # six segments: five of 2 symbols and "."
    by_range = {(s.start, s.end): s.levels for s in made}
    segments = [r for r, levels in by_range.items() if "segment" in levels]
    for r, levels in by_range.items():
        if "merged" in levels:
            assert sum(1 for a, b in segments if r[0] <= a and b <= r[1]) >= 2, (r, levels)
            assert "segment" not in levels
    assert len(segments) == 6 and any("merged" in levels for levels in by_range.values())
