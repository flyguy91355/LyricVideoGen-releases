"""The strum pattern: strums heard, folded bar by bar into the pattern the guitar repeats (spec 2026-12-25, part 4)."""
import random

from lyricvideo.bars import Bars
from lyricvideo.guitar_part import GuitarPart
from lyricvideo.strum_pattern import find_strumming


def _bars(n, per_bar=4, beat=0.5):
    return Bars([(i * beat, i % per_bar + 1) for i in range(n * per_bar + 1)], per_bar, 1.0)


def _strums(pattern, first, last, beat=0.5, per_beat=4, per_bar=4):
    slots = [i for i, c in enumerate(pattern.replace(" ", "")) if c == "x"]
    return [(b * per_bar + s / per_beat) * beat for b in range(first, last) for s in slots]


def _part(strums, end):
    return GuitarPart([], sorted(strums), [(0.0, end)])


def _shown(plan, bar, beat=0.5, per_bar=4):
    a = bar * per_bar * beat
    return [(round((s.time - a) / beat, 2), "D" if s.down else "U") for s in plan.strokes if a - .01 <= s.time < a + per_bar * beat - .01]


def test_eighths_go_down_on_the_beat_and_up_between():
    plan = find_strumming(_part(_strums("x... x.x. ..x. x.x.", 0, 12), 24), _bars(12))
    assert _shown(plan, 5) == [(0, "D"), (1, "D"), (1.5, "U"), (2.5, "U"), (3, "D"), (3.5, "U")]


def test_sixteenths_keep_the_hand_moving_twice_as_fast():
    plan = find_strumming(_part(_strums("x..x .xx. .x.. x..x", 0, 12), 24), _bars(12))
    assert _shown(plan, 5) == [(0, "D"), (.75, "U"), (1.25, "U"), (1.5, "D"), (2.25, "U"), (3, "D"), (3.75, "U")]


def test_missed_and_extra_strums_do_not_change_the_pattern():
    rng = random.Random(4)
    clean = _strums("x... x.x. ..x. x.x.", 0, 24)
    heard = [t + rng.uniform(-.02, .02) for t in clean if rng.random() > .15] + [rng.uniform(0, 48) for _ in range(10)]
    plan = find_strumming(_part(heard, 48), _bars(24))
    for bar in range(24):
        assert [b for b, _d in _shown(plan, bar)] == [0, 1, 1.5, 2.5, 3, 3.5]


def test_a_new_section_has_its_own_pattern():
    heard = _strums("x... x... x... x...", 0, 8) + _strums("x.x. x.x. x.x. x.x.", 8, 16)
    plan = find_strumming(_part(heard, 32), _bars(16))
    assert len(_shown(plan, 6)) == 4 and len(_shown(plan, 9)) == 8


def test_a_stop_shows_only_the_strum_that_is_there():
    heard = _strums("x.x. x.x. x.x. x.x.", 0, 6) + [12.0] + _strums("x.x. x.x. x.x. x.x.", 7, 14)
    plan = find_strumming(_part(heard, 28), _bars(14))
    assert _shown(plan, 6) == [(0, "D")] and len(_shown(plan, 7)) == 8


def test_swung_eighths_land_late_and_go_up():
    heard = _strums("x.x x.x x.x x.x", 0, 12, per_beat=3)
    plan = find_strumming(_part(heard, 24), _bars(12))
    assert _shown(plan, 3)[:2] == [(0, "D"), (.67, "U")]


def test_three_four():
    heard = _strums("x... x.x. x.x.", 0, 12, per_bar=3)
    plan = find_strumming(_part(heard, 18), _bars(12, 3))
    assert _shown(plan, 3, per_bar=3) == [(0, "D"), (1, "D"), (1.5, "U"), (2, "D"), (2.5, "U")]


def test_no_pattern_without_bars_or_a_repeating_rhythm():
    assert find_strumming(_part(_strums("x.x. x.x. x.x. x.x.", 0, 12), 24), None) is None
    assert find_strumming(None, _bars(12)) is None and find_strumming(GuitarPart([], []), _bars(12)) is None
    rng = random.Random(1)
    assert find_strumming(_part([rng.uniform(0, 60) for _ in range(200)], 60), _bars(30)) is None


def test_picked_parts_have_no_strokes():
    part = GuitarPart([], _strums("x.x. x.x. x.x. x.x.", 8, 16), [(16.0, 32.0)])
    plan = find_strumming(part, _bars(16))
    assert plan.strokes[0].time >= 15.9 and all(a >= 15.9 for a, _b in plan.covered)


def test_a_short_stretch_takes_the_pattern_it_shares_with_the_song():
    heard = _strums("x... x.x. ..x. x.x.", 0, 10) + _strums("x... x.x. ..x. x.x.", 14, 16)
    part = GuitarPart([], heard, [(0.0, 20.0), (28.0, 32.0)])
    plan = find_strumming(part, _bars(20))
    assert _shown(plan, 15) == _shown(plan, 5) and not _shown(plan, 12)


def test_the_guitar_row_strums_where_the_arrows_are():
    from lyricvideo.strum_pattern import with_pattern

    heard = [t + .02 for t in _strums("x... x.x. x.x. x.x.", 0, 12)] + [30.0]
    part = _part(heard, 32)
    plan = find_strumming(part, _bars(12))
    strums = with_pattern(part, plan).strums
    assert strums == [s.time for s in plan.strokes] + [30.0]


def test_a_song_whose_strums_stray_too_much_has_no_row():
    """A teacher that is wrong every fourth strum is worse than none (Hungry Heart 79%, String in My Hands 74%)."""
    rng = random.Random(2)
    clean = _strums("x... x.x. ..x. x.x.", 0, 24)
    stray = lambda n: _part(clean + [rng.randrange(24 * 16) / 8 for _ in range(n)], 48)      # noqa: E731
    assert find_strumming(stray(12), _bars(24)).match > .85
    assert find_strumming(stray(90), _bars(24)) is None
