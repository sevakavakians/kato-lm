import math

import pytest

from kato_lm2 import cuts, text

EXAMPLE = "Here is a sentence that is very long and can be parsed in multiple lengths."


def pieces(words, cut_list):
    return [" ".join(words[a:b]) for a, b in cuts.segments(len(words), cut_list)]


def test_fixed_length_cuts_every_n_words():
    words = text.words(EXAMPLE)
    assert pieces(words, cuts.FixedLength(5).cuts(words)) == [
        "Here is a sentence that", "is very long and can", "be parsed in multiple lengths", "."]


def test_word_list_gives_the_example_segments():
    words = text.words(EXAMPLE)
    assert pieces(words, cuts.WordList().cuts(words)) == [
        "Here is a sentence", "that is very long", "and can be parsed", "in multiple lengths ."]


def test_word_list_cuts_after_closing_punctuation_and_before_an_opening_bracket():
    words = text.words("Rome, the capital (of Italy) is old")
    assert pieces(words, cuts.WordList().cuts(words)) == ["Rome ,", "the capital", "( of Italy )", "is old"]


def test_entropy_is_zero_for_the_unseen_and_for_a_fixed_neighbour():
    counts = cuts.Counts()
    for _ in range(4):
        counts.observe(["United", "States"])
    assert counts.forward("United") == 0.0 and counts.backward("States") == 0.0
    assert counts.forward("never") == 0.0 and counts.backward("never") == 0.0


def test_entropy_counts_the_spread_of_neighbours_in_bits():
    counts = cuts.Counts()
    for nxt in ("a", "b", "c", "d"):
        counts.observe(["in", nxt])
    assert counts.forward("in") == pytest.approx(2.0)
    counts.observe(["in", "a"])                      # the cached value is dropped when counts change
    assert counts.forward("in") == pytest.approx(-(2 / 5) * math.log2(2 / 5) - 3 * (1 / 5) * math.log2(1 / 5))


def test_entropy_does_not_depend_on_the_order_in_which_counts_arrived():
    sentences = [text.words(s) for s in (
        "the cat sat on the mat .", "a dog sat on a log .", "the dog ran in the park .",
        "a cat ran on the road .", "in the park a cat sat .")]
    one, two = cuts.Counts(), cuts.Counts()
    for s in sentences:
        one.observe(s)
    for s in reversed(sentences):
        two.observe(s)
    for word in sorted({w for s in sentences for w in s}):
        assert one.forward(word).hex() == two.forward(word).hex()
        assert one.backward(word).hex() == two.backward(word).hex()


def test_direction_decides_which_side_of_a_function_word_is_cut():
    counts = cuts.Counts()
    for noun in ("park", "road", "house", "garden", "city", "river", "field", "wood"):
        for verb in ("walked", "ran", "slept", "sang"):
            counts.observe(["she", verb, "in", "the", noun])
    words = ["she", "walked", "in", "the", "park"]
    forward = cuts.Entropy("forward", 2.5, counts).cuts(words)
    backward = cuts.Entropy("backward", 1.5, counts).cuts(words)
    assert pieces(words, forward) == ["she walked in the", "park"]      # after "the": anything may follow it
    assert pieces(words, backward) == ["she walked", "in the park"]     # before "in": anything may precede it
    # "both" needs the two sides uncertain: here "walked" is always followed by "in", so nothing is cut
    assert cuts.Entropy("both", 1.5, counts).cuts(words) == []


def test_an_unknown_direction_is_refused():
    with pytest.raises(ValueError):
        cuts.Entropy("sideways")


def test_threshold_for_rate_cuts_about_that_share_of_gaps():
    sentences = [text.words(s) for s in (
        "the cat sat on the mat .", "a dog sat on a log .", "the dog ran in the park .",
        "a cat ran on the road .", "in the park a cat sat .")]
    rule = cuts.Entropy("backward")
    for s in sentences:
        rule.counts.observe(s)
    gaps = sum(len(s) - 1 for s in sentences)
    rule.threshold = cuts.threshold_for_rate(rule, sentences, 0.25)
    assert sum(len(rule.cuts(s)) for s in sentences) / gaps >= 0.25      # ties at the threshold are all cut
    rule.threshold = math.nextafter(rule.threshold, math.inf)
    assert sum(len(rule.cuts(s)) for s in sentences) / gaps < 0.25
    assert cuts.threshold_for_rate(rule, [], 0.25) == math.inf
