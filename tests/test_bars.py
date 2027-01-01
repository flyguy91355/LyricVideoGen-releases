import random

from lyricvideo.bars import Bars, find_bars
from lyricvideo.beat_grid import BeatGrid


def _grid(n, lines):
    return BeatGrid([i * 0.5 for i in range(n)], [i * 0.5 for i in lines])


def test_steady_counts_are_found_and_clear():
    for per_bar in (3, 4, 6):
        bars = find_bars(_grid(96, range(0, 96, per_bar)))
        assert (bars.per_bar, bars.clear) == (per_bar, True)
        assert bars.starts == [i * 0.5 for i in range(0, 96, per_bar)]
        assert [p for _t, p in bars.beats[:per_bar]] == list(range(1, per_bar + 1))


def test_a_song_that_starts_with_pickup_beats():
    bars = find_bars(_grid(98, range(2, 98, 4)))
    assert bars.starts[0] == 1.0 and [p for _t, p in bars.beats[:3]] == [3, 4, 1]


def test_half_bars_heard_as_bar_lines_do_not_split_a_bar_of_four():
    lines = sorted({*range(0, 96, 4), *range(32, 64, 2)})
    bars = find_bars(_grid(96, lines))
    assert bars.per_bar == 4 and bars.clear and bars.starts == [i * 0.5 for i in range(0, 96, 4)]


def test_missed_bar_lines_are_still_drawn():
    bars = find_bars(_grid(96, [i for i in range(0, 96, 4) if i not in (40, 60)]))
    assert 20.0 in bars.starts and 30.0 in bars.starts


def test_a_dropped_beat_restarts_the_count_and_leaves_the_rest_alone():
    lines = [*range(0, 44, 4), *range(42, 98, 4)]           # one bar of two
    bars = find_bars(_grid(98, lines))
    assert bars.per_bar == 4 and bars.clear
    assert bars.starts == [i * 0.5 for i in sorted(lines)]


def test_bar_lines_at_random_are_not_clear():
    rng = random.Random(1)
    assert not find_bars(_grid(200, sorted(rng.sample(range(200), 50)))).clear


def test_too_few_beats():
    assert find_bars(None) is None and find_bars(_grid(7, [0, 4])) is None


def test_json_round_trip():
    bars = find_bars(_grid(40, range(0, 40, 4)))
    assert Bars.from_json(bars.to_json()) == bars


def test_half_beats_counted_as_beats_in_the_opening_do_not_hide_the_bars():
    from lyricvideo.bars import without_half_beats

    whole = [0.5 * i for i in range(80)]
    beats = sorted(whole + [t + 0.25 for t in whole[:9]] + [t + 0.25 for t in whole[13:22]])     # two stretches at twice the pace
    downs = whole[0::4]
    assert without_half_beats(beats, downs) == whole
    bars = find_bars(BeatGrid(beats, downs))
    assert bars.clear and bars.per_bar == 4 and bars.starts == downs


def test_steady_beats_are_left_alone():
    from lyricvideo.bars import without_half_beats

    steady = [0.5 * i + (0.03 if i % 3 else 0.0) for i in range(40)]
    assert without_half_beats(steady, steady[0::4]) == steady


def test_the_tempo_shown_is_the_one_the_beats_keep():
    from lyricvideo.bars import Bars, true_tempo

    bars = Bars([(10 + i * 60 / 122.6, i % 4 + 1) for i in range(200)], 4, 1.0)
    assert true_tempo(125, bars) == 122.6 and true_tempo(61, bars) == 61 and true_tempo(125, None) == 125 and true_tempo(0, bars) == 0
