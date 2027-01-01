"""A song's beats and bar lines (beat-this, run by chord_listen.raw_beats), and moving chord changes onto them.

A chord change heard within a third of a beat of a beat is that beat's; one further away is left where it was heard, so a
real off-beat change survives. A song without a steady beat (a free intro, a loose live take) is never pulled onto a grid."""

from __future__ import annotations

import bisect
import statistics
from dataclasses import dataclass
from pathlib import Path

from .chord_listen import raw_beats
from .models import ChordEvent

SNAP_FRACTION = 1 / 3
_GAP_TOLERANCE = 0.15       # a gap this far from the usual one is off the beat...
_MAX_UNEVEN = 0.20          # ...and more than this share of them means there is no steady beat


@dataclass
class BeatGrid:
    beats: list[float]
    downbeats: list[float]

    def _gaps(self) -> list[float]:
        return [b - a for a, b in zip(self.beats, self.beats[1:])]

    @property
    def bpm(self) -> float:
        gaps = self._gaps()
        return 60.0 / statistics.median(gaps) if gaps else 0.0

    @property
    def steady(self) -> bool:
        gaps = self._gaps()
        if len(gaps) < 4:
            return False
        usual = statistics.median(gaps)
        return sum(abs(g - usual) > _GAP_TOLERANCE * usual for g in gaps) <= _MAX_UNEVEN * len(gaps)

    def nearest(self, t: float) -> float:
        """The beat within a third of a beat of `t`, or `t` itself."""
        i = bisect.bisect_left(self.beats, t)
        around = self.beats[max(0, i - 1):i + 1]
        if len(around) < 2:
            return t
        beat = min(around, key=lambda b: abs(b - t))
        return beat if abs(beat - t) <= SNAP_FRACTION * min(around[1] - around[0], 60.0 / self.bpm) else t

    def to_json(self) -> dict:
        return {"beats": self.beats, "downbeats": self.downbeats}

    @classmethod
    def from_json(cls, data: dict) -> "BeatGrid":
        return cls([float(t) for t in data["beats"]], [float(t) for t in data["downbeats"]])


def find_beats(mix: Path) -> BeatGrid | None:
    raw = raw_beats(mix)
    return BeatGrid.from_json(raw) if raw else None


def snap(events: list[ChordEvent], grid: BeatGrid | None) -> list[ChordEvent]:
    """Copies of `events` with each change moved onto its near beat; a chord left with no time is dropped. The first
    start and the last end never move."""
    if grid is None or not grid.steady or not events:
        return [ChordEvent(e.start, e.end, e.label) for e in events]
    out = []
    for i, e in enumerate(events):
        start = e.start if i == 0 else grid.nearest(e.start)
        end = e.end if i == len(events) - 1 else grid.nearest(e.end)
        if end > start:
            out.append(ChordEvent(start, end, e.label))
    return out
