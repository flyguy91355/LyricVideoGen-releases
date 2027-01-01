import pytest

from lyricvideo.beat_grid import BeatGrid
from lyricvideo.chord_decide import Decided, decide, settle_repeats, song_confidence
from lyricvideo.chord_fit import FittedSection
from lyricvideo.chord_listen import LISTEN_NAMES
from lyricvideo.models import ChordEvent

GRID = BeatGrid([i * 0.5 for i in range(100)], [i * 2.0 for i in range(25)])


def listens(*labels, end=4.0):
    return {name: [ChordEvent(0.0, end, label)] for name, label in zip(LISTEN_NAMES, labels)}


def chart(*names, start=0.0, end=4.0):
    """One website's chart per name, each with that one chord."""
    return [[FittedSection(start, end, [ChordEvent(start, end, name)], 0, 0.2)] for name in names]


def only(decided):
    assert len(decided) == 1, decided
    return decided[0].label, decided[0].source


def test_everything_agrees():
    [d] = decide(listens("G", "G", "G", "G"), chart("G"), GRID, 4.0)
    assert (d.start, d.end, d.label, d.support, d.source) == (0.0, 4.0, "G", 1.0, "published")


def test_three_listens_overrule_the_chart_for_a_beat_or_more():
    assert only(decide(listens("Em", "Em", "Em", "G"), chart("G"), GRID, 4.0)) == ("Em", "recording")
    # the same three for half a beat only: the chart stays
    short = {name: [ChordEvent(0, 2, "G"), ChordEvent(2, 2.25, "Em"), ChordEvent(2.25, 4, "G")] for name in LISTEN_NAMES[:3]}
    short["crema_stem"] = [ChordEvent(0, 4, "G")]
    assert only(decide(short, chart("G"), None, 4.0, min_chord_seconds=0.1)) == ("G", "published")


def test_two_listens_do_not_overrule_the_chart():
    assert only(decide(listens("Em", "Em", "G", "G"), chart("G"), GRID, 4.0)) == ("G", "published")


def test_the_chart_supplies_the_name_when_the_root_agrees():
    assert only(decide(listens("D", "D", "D", "D"), chart("D/F#"), GRID, 4.0)) == ("D/F#", "published")


@pytest.mark.parametrize("heard,label", [
    (("G", "G", "Em", "Em"), "G"), (("Em", "G", "G", "G"), "G"), (("C", "G", "Em", "D"), "C"),
    (("Dsus4", "D", "D", "D"), "D"), (("Dsus4", "Dsus4", "D", "D"), "Dsus4"), (("D", "D/F#", "D", "D"), "D"),
    (("D/F#", "D", "D/F#", "D"), "D/F#"), (("N", "G", "N", "N"), "G"), (("N", "N", "N", "N"), "N"),
    (("G7", "G", "Gm", "Gm"), "G"), (("Am7", "Am", "Am7", "A"), "Am7"), (("N", "Em", "Em", "G"), "Em"),
    (("D/B", "D/B", "D/B", "D/B"), "D/B")])
def test_vote_without_a_chart(heard, label):
    assert only(decide(listens(*heard), [], GRID, 4.0)) == (label, "vote")


def test_a_slash_name_with_no_fingering_loses_its_bass():
    assert only(decide(listens("Am7/G", "Am7/G", "Am7/G", "Am7"), [], GRID, 4.0)) == ("Am7", "vote")


def test_a_lone_power_chord_takes_the_songs_own_third():
    heard = {"lv_mix": [ChordEvent(0, 4, "E5"), ChordEvent(4, 12, "Em")], "crema_mix": [ChordEvent(0, 4, "N"), ChordEvent(4, 12, "Em")]}
    assert only(decide(heard, [], GRID, 12.0))[0] == "Em"


def test_an_n_listen_does_not_disagree_with_the_chart():
    assert only(decide(listens("N", "N", "N", "Em"), chart("G"), GRID, 4.0)) == ("G", "published")


def test_changes_are_cut_snapped_and_short_pieces_absorbed():
    heard = {name: [ChordEvent(0, 2.1, "C"), ChordEvent(2.1, 4, "G")] for name in LISTEN_NAMES}
    heard["crema_stem"] = [ChordEvent(0, 1.75, "C"), ChordEvent(1.75, 4, "G")]
    out = decide(heard, [], GRID, 4.0)
    assert [(d.start, d.end, d.label) for d in out] == [(0, 2.0, "C"), (2.0, 4.0, "G")]


def test_no_piece_is_missing_or_overlapping():
    heard = {"lv_mix": [ChordEvent(0.4, 3, "C"), ChordEvent(3, 9, "G")], "crema_mix": [ChordEvent(0, 5, "C"), ChordEvent(5, 8, "F")]}
    out = decide(heard, chart("Am", start=6, end=7), GRID, 10.0)
    assert out[0].start == 0 and out[-1].end == 10.0
    assert all(a.end == b.start for a, b in zip(out, out[1:]))


# --- repeats ---------------------------------------------------------------------------------------------------------

def chorus(at, odd=None, support=0.5):
    names = ["C", "G", "Am", "F"]
    if odd:
        names[2] = odd
    return [Decided(at + i * 2, at + i * 2 + 2, n, support if n == odd else 0.9, "vote") for i, n in enumerate(names)]


SPANS = [[(0.0, 8.0), (10.0, 18.0), (20.0, 28.0)]]


def labels(decided):
    return [d.label for d in decided]


def test_the_odd_chorus_is_settled_by_the_other_two():
    out = settle_repeats(chorus(0) + chorus(10, "A") + chorus(20), SPANS)
    assert labels(out) == ["C", "G", "Am", "F"] * 3


def test_a_better_supported_odd_chord_stays():
    song = chorus(0) + chorus(10, "A", support=1.0) + chorus(20)
    assert labels(settle_repeats(song, SPANS)) == labels(song)


def test_two_choruses_or_unlike_lengths_prove_nothing():
    song = chorus(0) + chorus(10, "A") + chorus(20)
    assert labels(settle_repeats(song, [SPANS[0][:2]])) == labels(song)
    assert labels(settle_repeats(song, [[(0.0, 8.0), (10.0, 18.0), (20.0, 24.0)]])) == labels(song)


def test_confidence_weighs_chords_by_time_and_ignores_no_chord():
    assert song_confidence([Decided(0, 3, "C", 1.0, "vote"), Decided(3, 4, "G", 0.2, "vote"), Decided(4, 50, "N", 1.0, "vote")]) == pytest.approx(0.8)
    assert song_confidence([Decided(0, 5, "N", 1.0, "vote")]) == 0.0


def test_the_listens_overrule_the_chart_only_when_the_music_is_with_them():
    """2026-12-27, Smells Like Teen Spirit: listens that miss a quick change must not outvote a right chart."""
    heard = listens("Em", "Em", "Em", "Em")
    for nearer, expected in (("Em", ("Em", "recording")), ("G", ("G", "published"))):
        out = decide(heard, chart("G"), GRID, 4.0, closeness=lambda a, b, label: (b - a) * (label == nearer))
        assert only(out) == expected


# --- several websites (owner, 2026-12-27: one site's mistake must not win) ---------------------------------------------

@pytest.mark.parametrize("heard,sites,expected", [
    (("Am", "Am", "Am", "Am"), ("A",), "Am"),                                   # Something: one site's major, all hear minor
    (("Am", "Am", "Am", "Am"), ("A", "A", "Am"), "Am"),
    (("A", "Am", "A", "Am"), ("Am", "Am", "A"), "Am"),
    (("A", "Am", "A", "A"), ("Am", "Am", "Am", "Am"), "Am"),
    (("G", "G", "Em", "Em"), ("Em", "Em", "C"), "Em"),
    (("G", "G", "G", "G"), ("Em", "G", "G"), "G"),
    (("D", "D", "D", "D"), ("D/F#", "D/F#", "D"), "D/F#"),
    (("D", "D", "D", "D"), ("D/F#", "D", "D"), "D"),
    (("E", "Em", "E", "N"), ("E5", "E5", "E"), "E5"),
    (("C", "C", "G", "G"), ("G", "Am", "F"), "G")])
def test_websites_and_listens_vote(heard, sites, expected):
    assert only(decide(listens(*heard), chart(*sites), GRID, 4.0))[0] == expected


def test_agreeing_websites_hold_against_listens_that_all_miss_a_change():
    near_em = lambda a, b, label: (b - a) * (label == "Em")
    assert only(decide(listens("Em", "Em", "Em", "Em"), chart("G", "G", "G", "G", "G"), GRID, 4.0, closeness=near_em)) == ("G", "published")
    assert only(decide(listens("Em", "Em", "Em", "Em"), chart("G", "G"), GRID, 4.0, closeness=near_em)) == ("Em", "recording")


def test_copies_of_one_chart_are_one_vote():
    sites = chart("C", "C", "C", "Am", "Am")
    heard = listens("N", "N", "N", "N")
    assert only(decide(heard, sites, GRID, 4.0))[0] == "C"
    assert only(decide(heard, sites, GRID, 4.0, copies=[0, 0, 0, 1, 2]))[0] == "Am"
    assert only(decide(heard, chart("Am", "C", "C"), GRID, 4.0, copies=[0, 1, 1]))[0] == "C"      # a tie: more sites print it


def test_disagreeing_websites_lower_the_support():
    agree = decide(listens("C", "C", "C", "C"), chart("C", "C", "C"), GRID, 4.0)[0].support
    split = decide(listens("C", "C", "C", "C"), chart("C", "Am", "F"), GRID, 4.0)[0].support
    assert agree == 1.0 and split == pytest.approx(5 / 7)
