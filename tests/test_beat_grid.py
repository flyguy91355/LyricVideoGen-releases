import pytest

from lyricvideo import beat_grid
from lyricvideo.beat_grid import BeatGrid, find_beats, snap
from lyricvideo.models import ChordEvent

grid120 = BeatGrid([i * 0.5 for i in range(41)], [i * 2.0 for i in range(11)])


def times(events):
    return [(e.start, e.end) for e in events]


def test_snap_moves_only_near_changes():
    out = snap([ChordEvent(0, 2.1, "C"), ChordEvent(2.1, 3.25, "G"), ChordEvent(3.25, 5, "Am")], grid120)
    assert times(out) == [(0, 2.0), (2.0, 3.25), (3.25, 5)]


def test_the_songs_own_start_and_end_never_move():
    out = snap([ChordEvent(0.1, 2.0, "C"), ChordEvent(2.0, 5.1, "G")], grid120)
    assert times(out) == [(0.1, 2.0), (2.0, 5.1)]


def test_two_changes_on_one_beat_drop_the_short_chord():
    out = snap([ChordEvent(0, 1.9, "C"), ChordEvent(1.9, 2.1, "F"), ChordEvent(2.1, 4, "G")], grid120)
    assert [(e.start, e.end, e.label) for e in out] == [(0, 2.0, "C"), (2.0, 4, "G")]


def test_no_grid_or_an_unsteady_one_changes_nothing():
    events = [ChordEvent(0, 2.1, "C"), ChordEvent(2.1, 4, "G")]
    wild = BeatGrid([0, 0.5, 1.3, 1.6, 2.0, 2.9, 3.2, 4.0], [])
    assert not wild.steady
    assert times(snap(events, None)) == times(snap(events, wild)) == [(0, 2.1), (2.1, 4)]


def test_a_change_before_the_first_beat_or_after_the_last_stays():
    grid = BeatGrid([10, 10.5, 11, 11.5, 12], [10])
    assert times(snap([ChordEvent(0, 3, "C"), ChordEvent(3, 20, "G"), ChordEvent(20, 30, "C")], grid)) == [(0, 3), (3, 20), (20, 30)]


def test_bpm_and_steadiness():
    assert grid120.bpm == pytest.approx(120)
    assert grid120.steady
    assert not BeatGrid([], []).steady and BeatGrid([], []).bpm == 0.0
    mostly = [0.0]
    for i in range(20):
        mostly.append(mostly[-1] + (0.7 if i % 6 == 0 else 0.5))      # 4 of 20 gaps are off: 20%, still steady
    assert BeatGrid(mostly, []).steady


def test_json_round_trip():
    assert BeatGrid.from_json(grid120.to_json()) == grid120


def test_find_beats_without_the_model_is_none(monkeypatch, tmp_path):
    monkeypatch.setattr(beat_grid, "raw_beats", lambda mix: None)
    assert find_beats(tmp_path / "x.mp3") is None
    monkeypatch.setattr(beat_grid, "raw_beats", lambda mix: {"beats": [0, 1, 2], "downbeats": [0]})
    assert find_beats(tmp_path / "x.mp3") == BeatGrid([0, 1, 2], [0])


def test_a_hole_in_the_beats_does_not_stretch_the_snap():
    """A third of a beat is a third of the USUAL beat: across an 8 s hole a change moved 2.5 s and swallowed a chord."""
    beats = [i * 0.5 for i in range(41)] + [28 + i * 0.5 for i in range(41)]
    events = [ChordEvent(0, 22.5, "C"), ChordEvent(22.5, 25.5, "G"), ChordEvent(25.5, 48, "Am")]
    assert times(snap(events, BeatGrid(beats, []))) == times(events)
