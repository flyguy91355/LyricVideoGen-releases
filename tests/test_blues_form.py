"""The twelve-bar blues (Red House, 2026-12-29)."""
from lyricvideo.blues_form import blues_choruses, in_blues_form
from lyricvideo.chord_decide import Decided
from lyricvideo.models import ChordEvent

CHORUS = ["B", "E", "B", "B", "E", "E", "B", "B", "F#", "E", "B", "B"]
BAR = 3.6


def _song(bars, start=0.0, bar=BAR):
    return [ChordEvent(start + bar * i, start + bar * (i + 1), c) for i, c in enumerate(bars)]


def _decided(events, support=0.8):
    return [Decided(e.start, e.end, e.label, support, "published") for e in events]


def test_a_blues_is_found_bar_by_bar():
    played = _song(CHORUS * 3, start=1.3)
    bars = blues_choruses({"a": played, "b": played}, 135)
    assert [b.number for b in bars][:36] == list(range(12)) * 3 and len(bars) <= 37
    assert all(abs(b.start - e.start) <= 0.6 for b, e in zip(bars, played))
    assert [b.root for b in bars][:9] == [11, 4, 11, 11, 4, 4, 11, 11, 6]


def test_other_songs_are_not_one():
    three_chords = _song(["G", "C", "D", "C"] * 12)
    pop = _song(["G", "D", "Em", "C"] * 12)
    assert blues_choruses({"a": three_chords}, 180) == [] and blues_choruses({"a": pop}, 180) == []
    assert blues_choruses({"a": _song(CHORUS)}, 44) == []                 # once round could be chance
    assert blues_choruses({}, 100) == []


def test_chords_that_do_not_belong_are_replaced_by_the_bars_own():
    played = _song(CHORUS * 3)
    bars = blues_choruses({"a": played, "b": played}, 3 * 12 * BAR)
    wrong = [e.label for e in played]
    wrong[7], wrong[13], wrong[20] = "A#m", "B5", "F"
    named = [w + "7" if w in ("B", "E", "F#") and i % 3 else w for i, w in enumerate(wrong)]
    out = in_blues_form(_decided(_song(named)), bars)
    assert {d.label for d in out} == {"B7", "E7", "F#7"}
    assert out[0].start == 0 and all(abs(a.end - b.start) < 1e-6 for a, b in zip(out, out[1:]))


def test_an_opening_played_alone_still_begins_at_bar_one():
    played = _song(CHORUS * 3, start=1.0)
    heard = played[2:]
    bars = blues_choruses({"a": heard, "b": heard}, 132)
    assert bars[0].number == 0 and abs(bars[0].start - 1.0) < 0.6
    out = in_blues_form(_decided([ChordEvent(0, 8.2, "B5"), *heard]), bars)
    assert [d.label for d in out][:3] == ["B", "E", "B"] and out[0].start == 0


def test_a_minor_blues_stays_minor_and_a_song_without_the_form_is_left_alone():
    minor = [{"B": "Bm", "E": "Em"}.get(c, c) for c in CHORUS]
    played = _song(minor * 3)
    out = in_blues_form(_decided(played), blues_choruses({"a": played}, 130))
    assert {d.label for d in out} == {"Bm", "Em", "F#"}
    kept = _decided(_song(["G", "D"]))
    assert in_blues_form(kept, []) is kept
