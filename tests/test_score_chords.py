import pytest

from lyricvideo.models import ChordEvent as E
from scripts.score_chords import Score, passes, score


def test_wrong_and_blank_seconds_are_counted_apart():
    answer = [E(0, 5, "Em"), E(5, 10, "G")]
    heard = [E(0, 4, "Em7"), E(4, 6, "C"), E(6, 7, "N"), E(7, 10, "G/B")]
    assert score(heard, answer) == Score(pytest.approx(2), pytest.approx(1), pytest.approx(10))


@pytest.mark.parametrize("heard,answer,right", [
    ("Em", "E", False), ("E5", "Em", True), ("Dsus4", "D", True), ("D", "Dsus4", True), ("Bdim", "Bm", True), ("Bbm", "A#m", True),
    ("Fm", "F5", True), ("G", "Gm7", False)])
def test_what_counts_as_right(heard, answer, right):
    assert (score([E(0, 1, heard)], [E(0, 1, answer)]).wrong_seconds == 0) is right


def test_time_with_no_answer_is_not_scored_and_missing_time_is_blank():
    assert score([E(0, 4, "C")], [E(1, 2, "G"), E(3, 6, "C")]) == Score(pytest.approx(1), pytest.approx(2), pytest.approx(4))


def test_the_gate():
    today = {"a": Score(20, 5, 100), "b": Score(10, 0, 100)}
    assert passes(today, {"a": Score(10, 1, 100), "b": Score(5, 1, 100)}) == []
    assert any("half" in r for r in passes(today, {"a": Score(12, 0, 100), "b": Score(5, 0, 100)}))
    assert any("without a chord" in r for r in passes(today, {"a": Score(1, 6, 100), "b": Score(1, 0, 100)}))
    assert any(r.startswith("b ") for r in passes(today, {"a": Score(0, 0, 100), "b": Score(11.5, 0, 100)}))
