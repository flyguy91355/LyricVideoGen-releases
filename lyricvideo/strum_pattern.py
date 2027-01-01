"""The strum pattern (spec 2026-12-25, part 4; owner: "I also want a time signature and also strum pattern").

A guitarist repeats one pattern for a whole section. The strums heard (guitar_part.py) are placed on the song's beats and each
section's pattern is what most of its bars have in common, so a strum missed or misheard in one bar changes nothing.

Up or down can't be heard reliably. The arrows follow how a strumming hand moves: steadily, down on the count and up between,
twice as fast in a song strummed in sixteenths. No bars to count by, or no rhythm that repeats: no pattern."""
from __future__ import annotations

import bisect
from dataclasses import dataclass

from .bars import Bars

SHORTEST_SLOT = 0.09        # seconds: nobody strums faster than this between two neighbours
SECTION_COST = 6.0          # strums a new section must explain better: less, and one odd bar becomes its own pattern
FEWEST_BARS = 4             # a pattern is something that repeats
FEWEST_BARS_IN_SONG = 8     # fewer: not a strummed song, no strum row
MIN_MATCH = 0.7             # of a section's strums heard and shown that agree; below, no pattern is claimed
MIN_SONG_MATCH = 0.8        # of all the strums heard in those sections: below, the song gets no strum row
STOP_SHARE = 0.34           # a bar with no more of its pattern than this is a stop: only what was heard is shown
MIN_LOCK = 0.35             # how tightly the strums sit on the finest grid (0..1)
SIXTEENTHS_SHARE = 0.2      # of the patterns' bars that need sixteenths before the hand moves in them


@dataclass(frozen=True)
class Stroke:
    time: float
    down: bool


@dataclass(frozen=True)
class Strumming:
    strokes: list[Stroke]                       # sorted
    covered: list[tuple[float, float]]          # where the pattern is known; elsewhere the strums stay as heard
    match: float                                # share of the strums heard there that the pattern has
    heard: float                                # share of the pattern's strums that were heard


def _per_beat(phases, beat: float) -> int | None:
    """Slots a beat: 4 (sixteenths), 2 where a sixteenth is too fast, 3 for swung or triplet strumming."""
    import numpy as np

    def lock(n):
        return float(abs(np.mean(np.exp(2j * np.pi * phases * n))))

    even = 4 if beat / 4 >= SHORTEST_SLOT else 2
    if max(lock(2), lock(even)) >= lock(3):
        return even if max(lock(2), lock(even)) >= MIN_LOCK else None
    return 3 if lock(3) >= MIN_LOCK else None


def _sections(struck) -> list[tuple[int, int]]:
    """Splits consecutive bars (bars x slots, 0/1) where another pattern explains the strums better."""
    import numpy as np

    n = len(struck)
    total = np.vstack([np.zeros(struck.shape[1]), np.cumsum(struck, axis=0)])
    best, cut = [0.0] + [np.inf] * n, [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(0, j):
            if j - i < FEWEST_BARS and (i or j < n or n >= FEWEST_BARS):
                continue
            k = total[j] - total[i]
            cost = best[i] + float(np.minimum(k, j - i - k).sum()) + SECTION_COST
            if cost < best[j]:
                best[j], cut[j] = cost, i
    out, j = [], n
    while j > 0:
        out.append((cut[j], j))
        j = cut[j]
    return out[::-1]


def find_strumming(part, bars: Bars | None) -> Strumming | None:
    """The song's strumming by section, or None. `part`: guitar_part.GuitarPart."""
    import numpy as np

    if part is None or bars is None or not part.strums or len(bars.beats) < 2:
        return None
    beats = np.array([t for t, _p in bars.beats])
    strums = np.array([t for t in part.strums if beats[0] - .1 <= t < beats[-1] + .1])
    if len(strums) < 2 * FEWEST_BARS:
        return None
    beat = float(np.median(np.diff(beats)))
    i = np.clip(np.searchsorted(beats, strums, "right") - 1, 0, len(beats) - 2)
    phases = (strums - beats[i]) / (beats[i + 1] - beats[i])
    per_beat = _per_beat(phases, beat)
    if per_beat is None:
        return None
    # guitar and beat finder may differ by the same few milliseconds all song long
    late = float(np.angle(np.mean(np.exp(2j * np.pi * phases * per_beat)))) / (2 * np.pi * per_beat)
    slots = per_beat * bars.per_bar
    first_beats = [k for k, (_t, place) in enumerate(bars.beats) if place == 1 and k + bars.per_bar < len(beats)
                   and bars.beats[k + bars.per_bar][1] == 1]
    index = {k + b: (row, b) for row, k in enumerate(first_beats) for b in range(bars.per_bar)}
    struck = np.zeros((len(first_beats), slots))
    for k, ph in zip(i, phases):
        slot = int(round((ph - late) * per_beat))
        k, slot = int(k) + slot // per_beat, slot % per_beat
        if k in index:
            row, b = index[k]
            struck[row, b * per_beat + slot] = 1

    rests = np.zeros((len(first_beats), slots), dtype=bool)     # not in the pattern there, whatever the section does
    for t in part.rests:
        k = int(np.searchsorted(beats, t + 1e-3, "right")) - 1
        if 0 <= k < len(beats) - 1:
            place = (t - beats[k]) / (beats[k + 1] - beats[k]) * per_beat
            if k in index and abs(place - round(place)) < .1 and round(place) < per_beat:
                row, b = index[k]
                rests[row, b * per_beat + round(place)] = True

    def is_strummed(row):
        a, b = beats[first_beats[row]], beats[first_beats[row] + bars.per_bar]
        return any(x <= (a + b) / 2 < y for x, y in part.strummed)

    runs: list[list[int]] = []
    for row in range(len(first_beats)):
        if is_strummed(row):
            if runs and runs[-1][-1] == row - 1 and first_beats[row] - first_beats[row - 1] == bars.per_bar:
                runs[-1].append(row)
            else:
                runs.append([row])

    def fits(rows, pattern):                                    # how well bars and pattern agree both ways, stops left out
        going = [r for r in rows if struck[r][pattern].mean() > STOP_SHARE]
        both = struck[going][:, pattern].sum()
        return 2 * both / (struck[going].sum() + len(going) * pattern.sum()) if going else 0.0

    kept, unsure = [], []                                       # (rows, pattern)
    for run in runs:
        for a, b in _sections(struck[run[0]:run[-1] + 1]):
            rows = list(range(run[0] + a, run[0] + b))
            playing = [r for r in rows if struck[r].any()]
            if len(playing) < FEWEST_BARS:
                unsure.append(rows)
                continue
            pattern = struck[playing].mean(axis=0) >= .5
            going = [r for r in playing if pattern.any() and struck[r][pattern].mean() > STOP_SHARE]
            pattern = struck[going].mean(axis=0) >= .5 if len(going) >= FEWEST_BARS else pattern
            if len(going) < FEWEST_BARS or pattern.sum() < 2 or fits(rows, pattern) < MIN_MATCH:
                unsure.append(rows)
                continue
            kept.append((rows, pattern))
    if sum(len(rows) for rows, _p in kept) < FEWEST_BARS_IN_SONG:
        return None
    known = [p for _rows, p in kept]
    for rows in unsure:                                         # a short stretch: a pattern the song has elsewhere, if it fits
        best = max(known, key=lambda p: fits(rows, p))
        if fits(rows, best) >= MIN_MATCH:
            kept.append((rows, best))
    kept.sort(key=lambda k: k[0][0])

    def is_down(slot, fast):
        place = slot % per_beat
        return place == 0 if per_beat < 4 or not fast else place % 2 == 0

    odd = np.arange(slots) % 2 == 1
    fast = per_beat == 4 and sum(len(r) for r, p in kept if p[odd].any()) >= SIXTEENTHS_SHARE * sum(len(r) for r, _p in kept)
    strokes, covered, right, shown, heard = [], [], 0, 0, 0
    for rows, pattern in kept:
        if per_beat == 3 and pattern[1::3].any():
            continue                                            # full triplets: hands differ, so no arrows are claimed
        for r in rows:
            a = first_beats[r]
            here = pattern & ~rests[r]
            stop = not here.any() or struck[r][here].mean() <= STOP_SHARE
            for slot in np.flatnonzero(struck[r] if stop else here):
                k, place = a + slot // per_beat, slot % per_beat
                strokes.append(Stroke(float(beats[k] + (beats[k + 1] - beats[k]) * place / per_beat), bool(is_down(slot, fast))))
            if not stop:
                right, shown, heard = right + struck[r][here].sum(), shown + here.sum(), heard + struck[r].sum()
            start, end = float(beats[a]), float(beats[a + bars.per_bar])
            if covered and abs(covered[-1][1] - start) < 1e-6:
                covered[-1] = (covered[-1][0], end)
            else:
                covered.append((start, end))
    if not heard or right / heard < MIN_SONG_MATCH:
        return None
    return Strumming(strokes, covered, float(right / heard), float(right / shown))


def with_pattern(part, strumming: Strumming):
    """`part` with the pattern's strums in place of those heard where the pattern is known, so both rows agree."""
    from .guitar_part import GuitarPart

    known = lambda t: any(a - .06 <= t < b - .06 for a, b in strumming.covered)     # noqa: E731
    return GuitarPart(part.notes, sorted([t for t in part.strums if not known(t)] + [s.time for s in strumming.strokes]), part.strummed, part.rests, part.rhythm)
