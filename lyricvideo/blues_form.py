"""The twelve-bar blues (owner, 2026-12-29: "show the accurate chords of course", Red House).

Of a song that goes round the same twelve bars, every chorus says what the others should be: four bars home, two on the fourth
and two home, then the fifth, the fourth and home. One slipped listen or one website's crammed line then stands out as a chord
that does not belong. `blues_choruses` finds the form in what the listens heard, or nothing: it must hold for two choruses at
least and explain nearly all that was heard. `in_blues_form` writes the song's chords by it."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .chord_decide import Decided
from .chord_theory import NOTES_SHARP, parse_chord_label
from .models import ChordEvent

STEP = 0.2                      # seconds
BAR_SECONDS = (1.5, 5.5)
STRETCH = 0.12                  # a bar may be this much longer or shorter than the usual one
FITS = 0.85                     # of what was heard inside the form
FEWEST_CHORUSES = 2
_WORTH = 0.6                    # a stretch explained less than this is not part of the form
_MINOR = ("min", "min7")


@dataclass
class Bar:
    start: float
    end: float
    number: int                 # 0-11
    root: int


def _forms(home: int):
    """The ways round: the second bar may already go to the fourth, the tenth may stay on the fifth."""
    fourth, fifth = (home + 5) % 12, (home + 7) % 12
    for second in (fourth, home):
        for tenth in (fourth, fifth):
            yield [home, second, home, home, fourth, fourth, home, home, fifth, tenth, home, home]


def _heard(listens: dict[str, list[ChordEvent]], seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """(share of the listens on each root at every step, whether any heard a chord)."""
    votes = np.zeros((int(seconds / STEP) + 1, 12))
    for events in listens.values():
        for e in events:
            parsed = parse_chord_label(e.label)
            if parsed:
                votes[round(e.start / STEP):round(e.end / STEP), parsed[0]] += 1
    total = votes.sum(axis=1, keepdims=True)
    return np.divide(votes, total, out=np.zeros_like(votes), where=total > 0), total[:, 0] > 0


def blues_choruses(listens: dict[str, list[ChordEvent]], seconds: float) -> list[Bar]:
    """The song's bars, when it is a twelve-bar blues; else []."""
    share, any_heard = _heard(listens, seconds)
    if len(share) < 24 * BAR_SECONDS[0] / STEP or not any_heard.any():
        return []
    time = share.sum(axis=0)
    # the home chord sounds longest, or nearly; nearly all the rest is its fourth and fifth (most songs stop here, at once)
    homes = [h for h in np.argsort(-time)[:2] if time[[h, (h + 5) % 12, (h + 7) % 12]].sum() >= 0.8 * time.sum()]
    n = len(share)
    best: tuple[float, list[Bar]] = (0.0, [])
    for home in map(int, homes):
        for form in _forms(home):
            gain = share[:, form] - _WORTH                           # step x bar number
            gain[:, 11] = np.maximum(gain[:, 11], share[:, form[8]] - _WORTH)      # the turnaround may go to the fifth
            gain[~any_heard] = 0.0
            total = np.vstack([np.zeros(12), np.cumsum(gain, axis=0)])
            for usual in np.geomspace(*BAR_SECONDS, 12) / STEP:
                lengths = np.arange(round(usual * (1 - STRETCH)), round(usual * (1 + STRETCH)) + 1)
                strain = 0.08 * np.abs(lengths - usual)
                # score[t][bar]: the best form that ends a bar of that number at step t
                score, came = np.full((n + 1, 12), -np.inf), np.zeros((n + 1, 12, 2), dtype=int)
                for t in range(int(lengths[0]), n + 1):
                    use = lengths[lengths <= t]
                    starts = t - use
                    before = np.maximum(np.roll(score[starts], 1, axis=1), 0.0)      # after the bar before, or the form's first
                    value = before + total[t] - total[starts] - strain[:len(use), None]
                    pick = value.argmax(axis=0)
                    score[t] = value[pick, range(12)]
                    came[t, :, 0] = starts[pick]
                    came[t, :, 1] = before[pick, range(12)] > 0
                t, bar = np.unravel_index(int(score.argmax()), score.shape)
                if score[t, bar] <= best[0]:
                    continue
                bars, reached = [], float(score[t, bar])
                while True:
                    start, more = came[t, bar]
                    bars.append(Bar(start * STEP, t * STEP, int(bar), form[bar]))
                    if not more:
                        break
                    t, bar = start, (bar - 1) % 12
                best = (reached, bars[::-1])
    bars = best[1]
    if len(bars) < 12 * FEWEST_CHORUSES:
        return []
    fifth = bars[0].root if bars[0].number == 8 else next(b.root for b in bars if b.number == 8)
    explained = heard = fifths = ninths = 0.0
    for b in bars:
        part, there = share[round(b.start / STEP):round(b.end / STEP)], any_heard[round(b.start / STEP):round(b.end / STEP)]
        at = part[:, b.root] if b.number != 11 else np.maximum(part[:, b.root], part[:, fifth])
        explained, heard = explained + at.sum(), heard + there.sum()
        if b.number == 8:
            fifths, ninths = fifths + (at.mean() > 0.5), ninths + 1
    if not heard or explained / heard < FITS or fifths < 0.75 * ninths:
        return []
    # A first chorus whose opening bars were played alone, too thin to hear a chord in (Red House): it began at bar one.
    bar, first = (bars[-1].end - bars[0].start) / len(bars), bars[0]
    form = {b.number: b.root for b in bars}
    if 0 < first.number <= 3 and first.start - first.number * bar > -0.3 * bar:
        for number in reversed(range(first.number)):
            bars.insert(0, Bar(max(0.0, bars[0].start - bar), bars[0].start, number, form[number]))
    return bars


def in_blues_form(decided: list[Decided], bars: list[Bar]) -> list[Decided]:
    """`decided` with every bar's own chord, each named as the song mostly names it: a seventh when a fifth of its time has one.
    Before and after the form, and a turnaround to the fifth in the last bar, stay as they were heard."""
    if not bars:
        return decided
    names, fifth = {}, next(b.root for b in bars if b.number == 8)
    for root in {b.root for b in bars}:
        time: Counter = Counter()
        for d in decided:
            parsed = parse_chord_label(d.label)
            if parsed and parsed[0] == root:
                time[parsed[1]] += d.end - d.start
        minor = sum(time[q] for q in _MINOR) > time["maj"] + time["7"] + time["maj7"]
        seventh = time["min7" if minor else "7"] >= 0.2 * (sum(time.values()) or 1)
        names[root] = NOTES_SHARP[root] + ("m" if minor else "") + ("7" if seventh else "")
    def root_of(d):
        parsed = parse_chord_label(d.label)
        return parsed[0] if parsed else None

    first, last = bars[0].start, bars[-1].end
    out = [Decided(d.start, min(d.end, first), names.get(root_of(d), d.label), d.support, d.source) for d in decided if d.start < first]
    for b in bars:
        pieces = [(b.start, b.end, b.root)]
        if b.number == 11:
            turn = [d for d in decided if d.end > b.start and d.start < b.end and (p := parse_chord_label(d.label)) and p[0] == fifth
                    and min(d.end, b.end) - max(d.start, b.start) >= 0.2 * (b.end - b.start)]
            if turn:
                a, z = max(b.start, turn[0].start), min(b.end, turn[-1].end)
                pieces = [(b.start, a, b.root), (a, z, fifth), (z, b.end, b.root)]
        for a, z, root in pieces:
            if z - a < 0.3:
                continue
            if out and out[-1].label != names[root]:                 # the change where it was heard, not where the bar was measured
                heard = [d.start for d in decided if root_of(d) == root and abs(d.start - a) <= 0.6 and d.start > out[-1].start]
                if heard:
                    out[-1].end = min(heard, key=lambda t: abs(t - a))
            within = [d for d in decided if min(d.end, z) > max(d.start, a)]
            same = sum((min(d.end, z) - max(d.start, a)) * d.support for d in within
                       if (p := parse_chord_label(d.label)) and p[0] == root)
            support = max(same / (z - a), 0.5)
            if out and out[-1].label == names[root]:
                out[-1].support = (out[-1].support * (out[-1].end - out[-1].start) + support * (z - a)) / (z - out[-1].start)
                out[-1].end = z
            else:
                out.append(Decided(out[-1].end if out else a, z, names[root], support, "blues"))
    for d in decided:
        if d.end > last:
            label = names.get(root_of(d), d.label)
            if out[-1].label == label:
                out[-1].end = d.end
            else:
                out.append(Decided(max(d.start, last), d.end, label, d.support, d.source))
    return out
