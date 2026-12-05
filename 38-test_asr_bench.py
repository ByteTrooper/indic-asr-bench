from asr_bench import cer, edit_distance, normalise, read_tsv, score, wer


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], ["a"]) == 1


def test_wer_basic():
    assert wer("a b c d", "a b c d") == 0
    assert wer("a b c d", "a x c") == 0.5  # 1 substitution + 1 deletion over 4


def test_normalise_ignores_case_and_punctuation():
    assert normalise("Hello,  World!") == "hello world"


def test_hindi_matras_survive_normalisation():
    assert normalise("बुकिंग, चाहिए।") == "बुकिंग चाहिए"
    assert cer("चाहिए", "चाहिए") == 0


def test_telugu_deletion_counts():
    assert wer("నాకు రేపు ఉదయం", "నాకు రేపు") == 1 / 3


def test_score_over_example_files():
    rows, s = score(read_tsv("refs.tsv"), read_tsv("hyps_example.tsv"))
    assert s["n"] == 4 and 0 < s["wer"] < 1
    assert dict((r[0], r[1]) for r in rows)["hi1"] == 0
