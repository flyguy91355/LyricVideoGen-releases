"""Bars from beats: which beat is each bar's first (the new screen's bar lines and numbers, and the time signature).

The beat finder also reports where it hears bar lines, but in many songs it hears some half bars as whole ones, or misses a
few. Songs keep one count nearly all the way through, so the count that explains the most of what was heard wins, and a
bar line is drawn where that count says it is. A dropped or extra beat may restart the count, at a price."""

from __future__ import annotations

from dataclasses import dataclass

from .beat_grid import BeatGrid

METERS = (4, 3, 6)
CLEAR_FIT = 0.75            # clear songs measured 0.8 to 1.0 on their true count, every wrong count was below 0 (2026-12-27)
_MIN_BEATS = 8
_HEARD_ON_ONE, _HEARD_ELSEWHERE, _NOT_HEARD, _RESTART = 1.0, -1.0, -0.5, 2.0


@dataclass(frozen=True)
class Bars:
    beats: list[tuple[float, int]]      # (time, place in its bar from 1)
    per_bar: int
    fit: float                          # 1.0: every bar line was heard where the count puts it

    @property
    def clear(self) -> bool:
        return self.fit >= CLEAR_FIT

    @property
    def starts(self) -> list[float]:
        return [t for t, place in self.beats if place == 1]

    def to_json(self) -> dict:
        return {"beats": self.beats, "per_bar": self.per_bar, "fit": round(self.fit, 3)}

    @classmethod
    def from_json(cls, data: dict) -> "Bars":
        return cls([(float(t), int(p)) for t, p in data["beats"]], int(data["per_bar"]), float(data["fit"]))


def without_half_beats(beats: list[float], downbeats: list[float]) -> list[float]:
    """`beats` without the half beats counted as beats in part of a song (Don't Stop Believin': over its piano opening, so its bars
    were never found). Each stretch at twice the song's usual pace keeps every other beat: the ones its bar lines are heard on."""
    if len(beats) < _MIN_BEATS:
        return beats
    gaps = [b - a for a, b in zip(beats, beats[1:])]
    usual = sorted(gaps)[len(gaps) // 2]
    near = lambda a, b: abs(a - b) < usual / 5      # noqa: E731
    out, i = [], 0
    while i < len(beats):
        j = i
        while j < len(gaps) and gaps[j] < 0.7 * usual:
            j += 1
        run = beats[i:j + 1]
        if len(run) > 2:
            def worth(kept):
                joins = (bool(out) and near(kept[0] - out[-1], usual)) + (j + 1 < len(beats) and near(beats[j + 1] - kept[-1], usual))
                return sum(near(b, d) for b in kept for d in downbeats) + joins
            run = max((run[0::2], run[1::2]), key=worth)
        out += run
        i = j + 1
    return out


def _count(n: int, heard: set[int], per_bar: int) -> tuple[float, list[int]]:
    """(fit per bar, each beat's place in its bar from 0) of the best way to count `n` beats in `per_bar`."""
    half = per_bar // 2 if per_bar % 2 == 0 else None
    half_worth = 0.0 if per_bar == 4 else _HEARD_ELSEWHERE / 2      # six with its middle always heard is two bars of three

    def worth(i: int, place: int) -> float:
        if i in heard:
            return _HEARD_ON_ONE if place == 0 else half_worth if place == half else _HEARD_ELSEWHERE
        return _NOT_HEARD if place == 0 else 0.0

    score, back = [worth(0, p) for p in range(per_bar)], []
    for i in range(1, n):
        best = max(range(per_bar), key=score.__getitem__)
        came, now = [], []
        for place in range(per_bar):
            before = (place - 1) % per_bar
            if score[before] < score[best] - _RESTART:
                before, total = best, score[best] - _RESTART
            else:
                total = score[before]
            came.append(before)
            now.append(total + worth(i, place))
        back.append(came)
        score = now
    place = max(range(per_bar), key=score.__getitem__)
    fit, places = score[place] / (n / per_bar), [place]
    for came in reversed(back):
        place = came[place]
        places.append(place)
    return fit, places[::-1]


def find_bars(grid: BeatGrid | None, meters: tuple[int, ...] = METERS) -> Bars | None:
    """The song's bars under its best count of `meters`; check `.clear` before showing them. None without enough beats."""
    if grid is None or len(grid.beats) < _MIN_BEATS:
        return None
    beats = without_half_beats(grid.beats, grid.downbeats)
    heard = {min(range(len(beats)), key=lambda i: abs(beats[i] - d)) for d in grid.downbeats}
    fit, places, per_bar = max(((*_count(len(beats), heard, m), m) for m in meters), key=lambda c: c[0])
    return Bars([(t, p + 1) for t, p in zip(beats, places)], per_bar, fit)


def true_tempo(bpm: float, bars: Bars | None) -> float:
    """The song's tempo by its own beats, when the chord finder's rough one is near it (Livin' on a Prayer, 2027-01-01: "125 BPM" on beats
    122.6 to the minute). A half or double count is left as it was."""
    times = [t for t, _place in bars.beats] if bars is not None else []
    if not bpm or len(times) < 9:
        return bpm
    found = 60 * (len(times) - 1) / (times[-1] - times[0])
    return round(found, 1) if abs(found / bpm - 1) <= 0.08 else bpm
