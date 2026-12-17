from kato_lm2 import text


def test_tokens_are_words_and_single_punctuation_marks_with_offsets():
    s = "The cat's tail was long."
    toks = text.tokens(s)
    assert [t.text for t in toks] == ["The", "cat", "'", "s", "tail", "was", "long", "."]
    assert all(s[t.start:t.end] == t.text for t in toks)


def test_tokens_of_a_range_keep_offsets_into_the_whole_text():
    s = "One two. Three four."
    toks = text.tokens(s, 9, len(s))
    assert [t.text for t in toks] == ["Three", "four", "."]
    assert s[toks[0].start:toks[-1].end] == "Three four."


def test_symbol_is_one_to_one_and_reversible():
    samples = ["E5", "a b", "<unk>", "%", "é", "a,b", "a%2Cb", "'", '"', "\\", "|", "Beyoncé", "–", "日本", "_.+-"]
    names = [text.symbol(t) for t in samples]
    assert len(set(names)) == len(samples)
    assert [text.unsymbol(n) for n in names] == samples
    assert text.symbol("E5") == "E5" and text.symbol("a b") == "a%20b" and text.symbol("é") == "%C3%A9"
    assert all(set(n) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.+-%") for n in names)


def test_sentences_are_character_ranges():
    s = "  First one. Second one? \"Third,\" he said! 4 is next.  "
    assert [s[a:b] for a, b in text.sentences(s)] == ["First one.", "Second one?", "\"Third,\" he said!", "4 is next."]
    assert text.sentences("   ") == []
    assert [s2 for s2 in (lambda t: [t[a:b] for a, b in text.sentences(t)])("No end mark")] == ["No end mark"]
