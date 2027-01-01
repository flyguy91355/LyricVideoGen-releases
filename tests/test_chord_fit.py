import numpy as np
import pytest

from lyricvideo.beat_grid import BeatGrid
from lyricvideo.chord_fit import MIN_MARGIN, chord_closeness, copy_groups, fit_sections, one_key
from lyricvideo.chord_theory import QUALITY_INTERVALS, parse_chord_label
from lyricvideo.models import ChordEvent
from lyricvideo.published_chords import PublishedSection

FPS = 10.0
GRID = BeatGrid([i * 0.5 for i in range(400)], [i * 2.0 for i in range(100)])


def chroma(*chords_and_seconds, noise=0.15):
    """12 x frames, as if the listed chords were played one after the other."""
    rng = np.random.default_rng(7)
    columns = []
    for label, seconds in chords_and_seconds:
        root, quality = parse_chord_label(label)
        column = np.full(12, 0.1)
        for i, interval in enumerate(QUALITY_INTERVALS[quality]):
            column[(root + interval) % 12] = (1.0, 0.6, 0.8, 0.5)[i]
        columns += [column + rng.uniform(0, noise, 12) for _ in range(round(seconds * FPS))]
    return np.array(columns).T


VERSE = [("Em", 4), ("C", 2), ("G", 2), ("D", 4)] * 2          # 24 s


def lines(*spans):
    return [(float(a), float(b)) for a, b in spans]


def labels(fitted):
    return [e.label for e in fitted.events]


def test_right_progression_is_timed():
    [fitted] = fit_sections(chroma(*VERSE), FPS, [PublishedSection(0, 1, ["Em", "C", "G", "D"], True)],
                            lines((0, 11), (12, 23)), GRID)
    assert fitted.shift == 0 and fitted.margin >= MIN_MARGIN
    assert labels(fitted) == ["Em", "C", "G", "D"] * 2
    assert [e.start for e in fitted.events] == pytest.approx([0, 4, 6, 8, 12, 16, 18, 20], abs=0.2)


def test_wrong_key_chart_is_shifted():
    [fitted] = fit_sections(chroma(*VERSE), FPS, [PublishedSection(0, 1, ["Fm", "C#", "G#", "D#/G"], True)],
                            lines((0, 11), (12, 23)), GRID)
    assert fitted.shift == 11
    assert labels(fitted)[:4] == ["Em", "C", "G", "D/F#"]


def test_ambiguous_section_is_refused():
    assert fit_sections(np.ones((12, 240)), FPS, [PublishedSection(0, 0, ["Em", "C"], True)], lines((0, 23)), GRID) == []


def test_sections_must_share_one_shift():
    four = [("Em", 4), ("C", 4), ("G", 4), ("D", 4)]
    song = chroma(*four * 4)
    spans = lines((0, 15), (16, 31), (32, 47), (48, 63))
    right, wrong = ["Em", "C", "G", "D"], ["Dm", "A#", "F", "C"]
    fitted = fit_sections(song, FPS, [PublishedSection(i, i, c, True) for i, c in enumerate([right, right, wrong, right])], spans, GRID)
    assert [f.start for f in fitted] == pytest.approx([0, 16, 48]) and {f.shift for f in fitted} == {0}
    assert fit_sections(song, FPS, [PublishedSection(i, i, c, True) for i, c in enumerate([right, wrong, wrong, right])], spans, GRID) == []


def test_non_looping_section_plays_once():
    song = chroma(("C", 4), ("G", 4), ("Am", 4), ("C", 4))
    [fitted] = fit_sections(song, FPS, [PublishedSection(0, 0, ["C", "G", "Am", "C"], False)], lines((0, 15)), GRID)
    assert labels(fitted) == ["C", "G", "Am", "C"]


def test_a_list_too_long_for_its_section_is_refused():
    assert fit_sections(chroma(("C", 4)), FPS, [PublishedSection(0, 0, ["C", "G", "Am", "F"] * 6, False)], lines((0, 4)), GRID) == []


def test_an_instrumental_section_fills_the_gap_and_does_not_overlap_the_verse():
    song = chroma(("Am", 4), ("F", 4), *VERSE, ("Am", 4), ("F", 4), ("Am", 4), ("F", 4))
    sections = [PublishedSection(0, -1, ["Am", "F"], True), PublishedSection(0, 1, ["Em", "C", "G", "D"], True),
                PublishedSection(2, 1, ["Am", "F"], True)]
    fitted = fit_sections(song, FPS, sections, lines((8, 19), (20, 31)), GRID)
    assert [(f.start, f.end) for f in fitted] == [(0, 8), (8, 32), (32, 48)]


def test_works_without_a_beat_grid_and_with_unsung_lines():
    spans = [(0.0, 11.0), (None, None), (12.0, 23.0)]
    [fitted] = fit_sections(chroma(*VERSE), FPS, [PublishedSection(0, 2, ["Em", "C", "G", "D"], True)], spans, None)
    assert labels(fitted) == ["Em", "C", "G", "D"] * 2
    assert fit_sections(chroma(*VERSE), FPS, [PublishedSection(1, 1, ["Em"], True)], spans, None) == []


def test_a_flat_section_is_kept_once_the_chart_has_proved_its_key():
    """2026-12-27, Ain't Talkin' 'Bout Love: three of four sections of a right chart were refused for a thin margin."""
    verse = [("Em", 4), ("C", 4), ("G", 4), ("D", 4)]
    drone = chroma(("E5", 16), noise=0.0)
    drone[(4 + 5) % 12] = drone[4] * 0.66                  # A is strong too: which key fits best is a close call
    song = np.concatenate([chroma(*verse * 2), drone, chroma(*verse)], axis=1)
    spans = lines((0, 15), (16, 31), (32, 47), (48, 63))
    chart = [["Em", "C", "G", "D"]] * 2 + [["E5"]] + [["Em", "C", "G", "D"]]
    fitted = fit_sections(song, FPS, [PublishedSection(i, i, c, True) for i, c in enumerate(chart)], spans, GRID)
    assert [round(f.start) for f in fitted] == [0, 16, 32, 48]
    assert min(f.margin for f in fitted) < MIN_MARGIN
    alone = fit_sections(drone, FPS, [PublishedSection(0, 0, ["E5"], True)], lines((0, 15)), GRID)
    assert alone == []


def test_closeness_says_which_chord_the_music_is_nearer():
    close = chord_closeness(chroma(("Em", 4), ("C", 4)), FPS)
    assert close(0, 4, "Em") > close(0, 4, "C") and close(4, 8, "C") > close(4, 8, "Em")
    assert close(0, 4, "N") == 0 and close(9, 12, "C") == 0


def test_a_recording_between_two_keys_keeps_the_charts_names():
    """2026-12-27, Paint It Black: the record runs 60 cents sharp, so its harmony reads as Fm where every chart says Em."""
    song = chroma(*[("Fm", 4), ("C#", 2), ("G#", 2), ("D#", 4)] * 2)
    section, spans = [PublishedSection(0, 1, ["Em", "C", "G", "D"], True)], lines((0, 11), (12, 23))
    assert labels(fit_sections(song, FPS, section, spans, GRID)[0])[:4] == ["Fm", "C#", "G#", "D#"]
    assert labels(fit_sections(song, FPS, section, spans, GRID, tuning=-0.4)[0])[:4] == ["Em", "C", "G", "D"]
    assert labels(fit_sections(song, FPS, section, spans, GRID, tuning=0.4)[0])[:4] == ["Fm", "C#", "G#", "D#"]


def test_copied_charts_are_recognised():
    verse, chorus = ["Am", "F5", "G5"], ["Am", "G", "Am", "G5"]
    original = [PublishedSection(0, 3, verse, True), PublishedSection(4, 8, chorus, False)]
    copy = [PublishedSection(0, 4, verse * 4, False), PublishedSection(5, 8, chorus, True)]
    half_step_down = [PublishedSection(0, 3, ["G#m", "E5", "F#5"], True), PublishedSection(4, 8, ["G#m", "F#", "G#m", "F#5"], False)]
    other = [PublishedSection(0, 3, ["Am", "G", "C", "G"], True), PublishedSection(4, 8, ["C", "G", "Am", "G"], True)]
    assert copy_groups([original, other, copy, half_step_down]) == [0, 1, 0, 0]


# Red House (2026-12-29) lies between B flat and B: half the websites print it in one, half in the other, and mixing them made
# chords nobody plays (A#m, F).
def _printed(names, kept=0, step=2.0):
    from lyricvideo.chord_fit import FittedSection
    return [FittedSection(0, step * len(names), [ChordEvent(step * i, step * (i + 1), n) for i, n in enumerate(names)], 0, 0.2, kept)]


def _heard(names, step=2.0):
    return [ChordEvent(step * i, step * (i + 1), n) for i, n in enumerate(names)]


def test_a_record_between_two_keys_is_named_in_the_one_most_websites_print():
    in_b, in_bb = _printed(["B", "E", "F#", "B"]), _printed(["A#7", "D#7", "F7", "A#7"], kept=1)
    charts, listens = one_key([in_b, _printed(["B7", "E7", "F#7", "B7"]), in_bb], [0, 1, 2],
                              {"a": _heard(["A#", "D#", "F", "A#"]), "b": _heard(["B", "E", "F#", "B"])}, tuning=-0.45)
    assert [labels(c[0])[:4] for c in charts] == [["B", "E", "F#", "B"], ["B7", "E7", "F#7", "B7"], ["B7", "E7", "F#7", "B7"]]
    assert [e.label for e in listens["a"]] == [e.label for e in listens["b"]] == ["B", "E", "F#", "B"]


def test_copies_are_one_website_there_too():
    in_b, in_bb = _printed(["B", "E", "F#", "B"]), _printed(["A#7", "D#7", "F7", "A#7"], kept=1)
    charts, _l = one_key([in_b, in_b, in_bb, _printed(["A#", "D#", "F", "A#"], kept=1)], [0, 0, 1, 2], {}, tuning=-0.45)
    assert labels(charts[0][0])[:4] == ["A#", "D#", "F", "A#"]


def test_a_record_in_tune_is_left_as_it_was():
    in_b, listens = _printed(["B", "E", "F#", "B"]), {"a": _heard(["A#", "D#", "F", "A#"])}
    assert one_key([in_b], [0], listens, tuning=-0.1) == ([in_b], listens)
