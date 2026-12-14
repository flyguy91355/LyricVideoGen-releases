"""Chord names over the lyric words (owner, 2026-12-13): where each chord goes, and how it is drawn."""
import pytest

from lyricvideo.layout import ChordMark, build_scene, lyric_chord_marks, song_chord_marks
from lyricvideo.models import ChordEvent, ChordTrack, LyricLine, Word


def _line(*words):
    ws = [Word(word=w, start_time=a, end_time=b) for w, a, b in words]
    timed = [w for w in ws if w.start_time is not None]
    return LyricLine(words=ws, start_time=timed[0].start_time, end_time=timed[-1].end_time)


def _track(*events):
    return ChordTrack(events=[ChordEvent(a, b, label) for a, b, label in events])


# Wonderful Tonight, line 1 and its chords, as saved.
_LATE = _line(("It's", 21.42, 21.70), ("late", 21.72, 22.20), ("in", 22.22, 22.32), ("the", 22.34, 23.0),
              ("evening", 23.06, 26.44))
_WT = _track((20.43, 22.94, "G"), (22.94, 25.45, "D"), (25.45, 27.96, "C"))


def test_a_line_starts_with_the_chord_playing_as_it_begins():
    line = _line(("It's", 21.42, 21.70), ("late", 21.72, 22.20))

    assert lyric_chord_marks(line, _track((20.43, 30.0, "G"))) == [ChordMark(0, 0.0, "G")]


def test_a_change_near_a_word_start_sits_on_that_word_and_one_in_a_held_word_partway_along():
    marks = lyric_chord_marks(_LATE, _WT)

    assert [(m.word_index, m.label) for m in marks] == [(0, "G"), (4, "D"), (4, "C")]
    assert marks[1].fraction == 0.0
    assert marks[2].fraction == pytest.approx((25.45 - 23.06) / (26.44 - 23.06))


def test_a_change_right_at_the_first_word_replaces_the_line_start_chord():
    marks = lyric_chord_marks(_LATE, _track((20.0, 21.5, "G"), (21.5, 30.0, "D")))   # 0.08 s into "It's"

    assert marks == [ChordMark(0, 0.0, "D")]


def test_no_chord_is_printed_for_n_c():
    marks = lyric_chord_marks(_LATE, _track((0.0, 22.3, "N"), (22.3, 30.0, "C")))

    assert marks == [ChordMark(3, 0.0, "C")]


def test_the_same_chord_twice_in_a_row_is_printed_once():
    marks = lyric_chord_marks(_LATE, _track((20.0, 22.3, "G"), (22.3, 30.0, "G")))

    assert marks == [ChordMark(0, 0.0, "G")]


def test_untimed_words_are_skipped_but_indexes_still_match():
    line = _line(("one", 10.0, 10.4), ("two", None, None), ("three", 11.0, 11.4), ("four", 12.0, 12.6))

    marks = lyric_chord_marks(line, _track((9.0, 11.9, "A"), (11.9, 14.0, "E")))

    assert marks == [ChordMark(0, 0.0, "A"), ChordMark(3, 0.0, "E")]


def test_build_scene_attaches_marks_only_when_asked():
    second = _line(("She's", 26.44, 26.70), ("wondering", 26.76, 27.3))

    plain = build_scene([_LATE, second], 22.0, chord_track=_WT)
    marked = build_scene([_LATE, second], 22.0, chord_track=_WT, lyric_chords=True)

    assert all(sl.chords == [] for sl in plain.lines)
    assert [m.label for m in marked.lines[0].chords] == ["G", "D", "C"]
    assert marked.lines[1].chords == []           # still C from the line before: no name (owner, 12-14)


def test_a_line_starting_on_the_chord_the_last_line_ended_on_gets_no_name():
    """Owner (12-14): a chord name shows only where the chord changes -- reading back to the last name above the words
    always tells you what's playing. "Coffee and the radio low" started with Em though the line before ended on Em."""
    first = _line(("Six", 10.0, 10.4), ("hours", 10.5, 11.0))
    second = _line(("Coffee", 12.0, 12.5), ("and", 12.6, 12.8), ("radio", 13.5, 14.0))
    track = _track((9.0, 13.4, "Em"), (13.4, 16.0, "A"))

    assert song_chord_marks([first, second], track) == [[ChordMark(0, 0.0, "Em")], [ChordMark(2, 0.0, "A")]]


def test_a_chord_that_changed_between_lines_is_named_at_the_next_line_start():
    first = _line(("Six", 10.0, 10.4), ("hours", 10.5, 11.0))
    second = _line(("Coffee", 13.0, 13.5), ("and", 13.6, 13.8))
    track = _track((9.0, 11.5, "Em"), (11.5, 16.0, "A"))

    assert song_chord_marks([first, second], track) == [[ChordMark(0, 0.0, "Em")], [ChordMark(0, 0.0, "A")]]


def test_a_chord_that_left_and_came_back_between_lines_is_not_named_again():
    """Em, then D only in the gap, then Em again as the next line starts: the last name shown is still right."""
    first = _line(("Six", 10.0, 10.4), ("hours", 10.5, 11.0))
    second = _line(("Coffee", 13.0, 13.5), ("and", 13.6, 13.8))
    track = _track((9.0, 11.5, "Em"), (11.5, 12.5, "D"), (12.5, 16.0, "Em"))

    assert song_chord_marks([first, second], track) == [[ChordMark(0, 0.0, "Em")], []]


def test_a_change_back_at_the_first_word_to_the_last_chord_shown_is_not_named():
    first = _line(("Six", 10.0, 10.4), ("hours", 10.5, 11.0))
    second = _line(("Coffee", 13.0, 13.5), ("and", 13.6, 13.8))
    track = _track((9.0, 11.5, "Em"), (11.5, 13.2, "D"), (13.2, 16.0, "Em"))  # D just touches the first word

    assert song_chord_marks([first, second], track) == [[ChordMark(0, 0.0, "Em")], []]


def test_no_chord_between_two_lines_does_not_bring_the_same_chord_back():
    first = _line(("Six", 10.0, 10.4), ("hours", 10.5, 11.0))
    second = _line(("Coffee", 13.0, 13.5), ("and", 13.6, 13.8))
    track = _track((9.0, 11.5, "Em"), (11.5, 12.5, "N"), (12.5, 16.0, "Em"))

    assert song_chord_marks([first, second], track) == [[ChordMark(0, 0.0, "Em")], []]


def test_a_hidden_line_gets_no_marks():
    intro = build_scene([_LATE], 5.0, chord_track=_WT, lyric_chords=True)    # long before the singing: no words shown

    assert all(sl.words == [] and sl.chords == [] for sl in intro.lines)


# ---- drawing them ----

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from lyricvideo.layout import Scene, SceneLine, SceneWord  # noqa: E402
from lyricvideo.render import LYRIC_CHORD_COLOR, draw_scene, load_font  # noqa: E402

HD = (1920, 1080)


def _scene(*lines):
    """lines: (words, marks) per line, the first current."""
    return Scene(lines=[SceneLine(words=[SceneWord(text=w) for w in words], is_current=i == 0, distance_from_current=i,
                                  chords=list(marks)) for i, (words, marks) in enumerate(lines)],
                 image_key="k", ken_burns_progress=0.0)


def _draw(scene, font_path, on=True):
    return np.asarray(draw_scene(scene, Image.new("RGB", HD), font_path, font_size=48, frame_size=HD,
                                 lyric_chords=on)).astype(int)


def _mask(a, colour, tol=40):
    return (np.abs(a - np.array(colour)).max(axis=2) <= tol)


def _rows(mask):
    return set(np.nonzero(mask.any(axis=1))[0].tolist())


def test_without_lyric_chords_the_frame_is_unchanged(test_font_path):
    marked = _scene((["one", "two", "three"], [ChordMark(1, 0.0, "D")]))
    plain = _scene((["one", "two", "three"], []))

    assert np.array_equal(_draw(marked, test_font_path, on=False),
                          np.asarray(draw_scene(plain, Image.new("RGB", HD), test_font_path, font_size=48,
                                                frame_size=HD)).astype(int))


def test_chord_names_are_yellow_and_sit_above_their_word(test_font_path):
    a = _draw(_scene((["one", "two", "three"], [ChordMark(1, 0.0, "D")])), test_font_path)

    yellow, white = _mask(a, LYRIC_CHORD_COLOR), _mask(a, (255, 255, 255), tol=10)
    assert yellow.sum() > 50
    assert max(_rows(yellow)) < min(_rows(white))                     # the chord row is above the words
    font = load_font(test_font_path, 48)
    from PIL import ImageDraw
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    widths = [d.textlength(w, font=font) for w in ("one", "two", "three")]
    space = d.textlength(" ", font=font)
    two_left = (1920 - (sum(widths) + 2 * space)) / 2 + widths[0] + space
    assert abs(np.nonzero(yellow.any(axis=0))[0].min() - two_left) <= 6


def test_two_changes_in_one_word_do_not_overlap(test_font_path):
    a = _draw(_scene((["evening"], [ChordMark(0, 0.0, "G"), ChordMark(0, 0.05, "Em")])), test_font_path)

    cols = np.nonzero(_mask(a, LYRIC_CHORD_COLOR).any(axis=0))[0]
    assert np.diff(cols).max() >= 7                                   # a clear gap between "G" and "Em"


def test_every_line_keeps_its_chord_row_so_nothing_jumps(test_font_path):
    without = _draw(_scene((["one", "two"], [ChordMark(0, 0.0, "G")]), (["three", "four"], [])), test_font_path)
    with_marks = _draw(_scene((["one", "two"], [ChordMark(0, 0.0, "G")]), (["three", "four"], [ChordMark(1, 0.0, "C")])),
                       test_font_path)

    assert _rows(_mask(without, (255, 255, 255), tol=10)) == _rows(_mask(with_marks, (255, 255, 255), tol=10))


def test_a_mark_on_a_wrapped_lines_second_row_is_drawn_above_that_row(test_font_path):
    words = ["wonderful"] * 16                                        # far wider than 92% of the frame: wraps
    a = _draw(_scene((words, [ChordMark(15, 0.0, "A")])), test_font_path)     # the last word: on the last row

    white_rows = sorted(_rows(_mask(a, (255, 255, 255), tol=10)))
    gaps = [(b, c) for b, c in zip(white_rows, white_rows[1:]) if c - b > 1]
    above_last_row = gaps[-1]                                                 # between the last two text rows
    yellow_rows = _rows(_mask(a, LYRIC_CHORD_COLOR))
    assert len(gaps) >= 1 and yellow_rows
    assert all(above_last_row[0] < r < above_last_row[1] for r in yellow_rows)
