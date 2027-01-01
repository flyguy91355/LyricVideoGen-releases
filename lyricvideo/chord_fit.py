"""Lines a song's published chords up to its recording: when each chord of a section really starts.

The chords are known (published_chords.py); only their timing is not. So each section's list is laid over the recording's
own harmony (raw chroma, no chord detector involved) in the best-fitting order-keeping way. All 12 keys are tried: a chart
for a capo or another tuning is off by one constant shift, which is accepted and worked in, while a chart that fits the
recording no better than some other key is a chart of something else and is refused."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .beat_grid import BeatGrid, snap
from .chord_theory import QUALITY_INTERVALS, parse_chord_label, transpose_chord_label
from .models import ChordEvent
from .published_chords import PublishedSection

MIN_MARGIN = 0.05
OFF_PITCH = 0.3             # of a semitone: such a recording is about as near to the key next door
TAIL_SECONDS = 4.0          # a section's last chord rings on at most this long past its last word
_MIN_CHORD_SECONDS = 0.55
_SHARPNESS = 3.0
_SR = 22050
_HOP = 2048


@dataclass
class FittedSection:
    start: float
    end: float
    events: list[ChordEvent]
    shift: int              # semitones the chart had to move up
    margin: float           # how much better this key fits than the next best
    kept: int = 0           # semitones it should have moved up, had its own names not been kept (a record between two keys)


def music_chroma(stem: Path) -> tuple[np.ndarray, float]:
    """(12 x frames chroma of the music without vocals, frames per second)."""
    import librosa
    from .audio_decode import decode_audio
    harmonic = librosa.effects.harmonic(decode_audio(stem, _SR), margin=2)
    return librosa.feature.chroma_cqt(y=harmonic, sr=_SR, hop_length=_HOP), _SR / _HOP


def recording_tuning(stem: Path) -> float:
    """How far the recording is from concert pitch, -0.5 to 0.5 of a semitone."""
    import librosa
    from .audio_decode import decode_audio
    return float(librosa.estimate_tuning(y=decode_audio(stem, _SR), sr=_SR))


def _once_through(chords: list[str]) -> tuple:
    """A chord list without its repeats, as steps from its first root, so that a chart in another key reads the same."""
    parsed = [parse_chord_label(c)[:2] for c in chords]
    n = len(parsed)
    cycle = next(p for p in range(1, n + 1) if all(parsed[i] == parsed[i % p] for i in range(n)))
    return tuple(((root - parsed[0][0]) % 12, quality) for root, quality in parsed[:cycle])


def copy_groups(charts: list[list[PublishedSection]]) -> list[int]:
    """A group number for each chart: websites copy each other, and charts that print the same chords are one opinion."""
    prints = [{_once_through(s.chords) for s in chart} for chart in charts]
    groups: list[int] = []
    for i, mine in enumerate(prints):
        same = next((j for j in range(i) if len(mine & prints[j]) >= 0.75 * len(mine | prints[j])), None)
        groups.append(i if same is None else groups[same])
    names = {g: n for n, g in enumerate(dict.fromkeys(groups))}
    return [names[g] for g in groups]


def _templates(chords: list[str], shift: int) -> np.ndarray:
    rows = np.zeros((len(chords), 12))
    for i, label in enumerate(chords):
        root, quality = parse_chord_label(label)
        for interval in QUALITY_INTERVALS[quality]:
            rows[i, (root + interval + shift) % 12] = 1.0 if interval == 0 else 0.8 if interval == 7 else 0.6
    rows -= rows.mean(axis=1, keepdims=True)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def chord_closeness(chroma: np.ndarray, frames_per_second: float) -> Callable[[float, float, str], float]:
    """closeness(start, end, label): how near the music there is to that chord, times the seconds; 0 for N or no music."""
    centred = chroma - chroma.mean(axis=0)
    centred = centred / (np.linalg.norm(centred, axis=0) + 1e-9)

    def closeness(start: float, end: float, label: str) -> float:
        part = centred[:, round(start * frames_per_second):max(round(end * frames_per_second), round(start * frames_per_second) + 1)]
        if part.shape[1] == 0 or parse_chord_label(label) is None:
            return 0.0
        return float((_templates([label], 0) @ part).mean()) * (end - start)

    return closeness


def _align_all_keys(chroma: np.ndarray, chords: list[str], loops: bool, hold: int) -> list[tuple[float, int, list[int]]]:
    """[(mean fit -1..1, shift, which chord sounds in each frame)] for all 12 shifts, best first; [] when it cannot fit.
    Every chord lasts at least `hold` frames, in the listed order: round and round when the list loops (starting anywhere
    in it), else exactly once from first to last."""
    centred = chroma - chroma.mean(axis=0)
    centred = centred / (np.linalg.norm(centred, axis=0) + 1e-9)
    score = np.stack([np.repeat(_templates(chords, shift) @ centred * _SHARPNESS, hold, axis=0) for shift in range(12)])
    keys, states, frames = score.shape
    if not loops and frames < states or frames < 1:
        return []
    here = np.arange(states)
    may_stay = here % hold == hold - 1
    before = (here - 1) % states
    best = score[:, :, 0].copy()
    if not loops:
        best[:, 1:] = -1e9
    came_from = np.zeros((frames, keys, states), dtype=np.int32)
    for t in range(1, frames):
        step = best[:, before]
        if not loops:
            step[:, 0] = -1e9
        stay = np.where(may_stay, best, -1e10)
        staying = stay >= step
        came_from[t] = np.where(staying, here, before)
        best = np.where(staying, stay, step) + score[:, :, t]
    found = []
    for shift in range(keys):
        state = int(np.argmax(best[shift])) if loops else states - 1
        path = [state]
        for t in range(frames - 1, 0, -1):
            state = int(came_from[t, shift, state])
            path.append(state)
        path.reverse()
        fit = float(score[shift, path, np.arange(frames)].mean()) / _SHARPNESS
        found.append((fit, shift, [s // hold for s in path]))
    return sorted(found, key=lambda f: -f[0])


def _section_span(section: PublishedSection, line_times, song_end: float, breaks: set[int], grid: BeatGrid | None):
    """(start, end) seconds of a section, or None when its lines have no times. `breaks`: line numbers that have an
    instrumental section just before them."""
    def begins(i: int) -> float | None:
        return next((a for a, _b in line_times[i:] if a is not None), None)

    def instrumental_from(i: int) -> float:
        """Where the music takes over after the words before line i: the next bar line, if one is near."""
        done = next((b for _a, b in reversed(line_times[:i]) if b is not None), None)
        if done is None:
            return 0.0
        bars = [d for d in (grid.downbeats if grid and grid.steady else []) if done <= d <= done + TAIL_SECONDS]
        return bars[0] if bars else done

    if section.first_line > section.last_line:
        start, end = instrumental_from(section.first_line), begins(section.first_line)
        return start, song_end if end is None else end
    sung = [t for t in line_times[section.first_line:section.last_line + 1] if t[0] is not None and t[1] is not None]
    if not sung:
        return None
    end = min(sung[-1][1] + TAIL_SECONDS, song_end)
    after = begins(section.last_line + 1)
    if after is not None:
        end = min(end, after)
    if section.last_line + 1 in breaks:
        end = min(end, instrumental_from(section.last_line + 1))
    return sung[0][0], end


def fit_sections(
    chroma: np.ndarray, frames_per_second: float, sections: list[PublishedSection],
    line_times: list[tuple[float | None, float | None]], grid: BeatGrid | None, tuning: float = 0.0,
) -> list[FittedSection]:
    """The sections that fit the recording clearly, all moved by the one shift most of them need; [] when there is no one
    shift. `line_times`: each lyric line's first word's start and last word's end (None, None when unsung). `tuning`:
    recording_tuning; a record cut between two keys keeps the chart's own chord names, the ones people play it with."""
    hold_seconds = min(_MIN_CHORD_SECONDS, 60.0 / grid.bpm) if grid and grid.steady else _MIN_CHORD_SECONDS
    hold = max(1, round(hold_seconds * frames_per_second))
    song_end = chroma.shape[1] / frames_per_second
    breaks = {s.first_line for s in sections if s.first_line > s.last_line}
    fitted: list[FittedSection] = []
    for section in sections:
        span = _section_span(section, line_times, song_end, breaks, grid)
        if span is None:
            continue
        first, last = round(span[0] * frames_per_second), round(span[1] * frames_per_second)
        if last - first < 2 * hold:
            continue
        part = chroma[:, first:last]
        tries = _align_all_keys(part, section.chords, section.loops, hold)
        if not tries:
            continue
        fit, shift, path = tries[0]
        events: list[ChordEvent] = []
        for i, which in enumerate(path):
            label = transpose_chord_label(section.chords[which], -shift)
            a, b = (first + i) / frames_per_second, (first + i + 1) / frames_per_second
            if events and events[-1].label == label:
                events[-1].end = b
            else:
                events.append(ChordEvent(a, b, label))
        events[0].start, events[-1].end = span
        fitted.append(FittedSection(span[0], span[1], snap(events, grid), shift, fit - tries[1][0]))
    # Only sections that clearly prefer one key say how the chart must move; a flat one (a one-chord riff, a drone) that
    # fits best in that same key then counts too.
    votes = Counter(f.shift for f in fitted if f.margin >= MIN_MARGIN).most_common(2)
    if not votes or len(votes) == 2 and votes[0][1] == votes[1][1]:
        return []
    shift = votes[0][0]
    chosen = [f for f in fitted if f.shift == shift]
    if shift == 1 and tuning <= -OFF_PITCH or shift == 11 and tuning >= OFF_PITCH:
        for f in chosen:
            f.events = [ChordEvent(e.start, e.end, transpose_chord_label(e.label, shift)) for e in f.events]
            f.shift, f.kept = 0, shift
    return chosen


def one_key(charts: list[list[FittedSection]], copies: list[int], listens: dict, tuning: float):
    """(charts, listens) all named in one key. Of a record cut between two keys (Red House: B flat and B) websites print either,
    and so does each listen; mixed, their votes make chords nobody plays. The key most websites print is taken, and a listen is
    moved to the key next door when that is where it plainly agrees with them."""
    if abs(tuning) < OFF_PITCH or not charts:
        return charts, listens
    sides: dict[int, set[int]] = {}
    for chart, group in zip(charts, copies):
        sides.setdefault(chart[0].kept, set()).add(group)
    key = max(sides, key=lambda k: (len(sides[k]), k == 0))

    def moved(events, down):
        return events if not down % 12 else [ChordEvent(e.start, e.end, transpose_chord_label(e.label, down % 12)) for e in events]

    charts = [[replace(s, events=moved(s.events, key - s.kept), kept=key) for s in chart] for chart in charts]
    printed = [e for chart in charts for s in chart for e in s.events]

    def agreement(events):
        return sum(max(0.0, min(a.end, b.end) - max(a.start, b.start)) for a in events for b in printed
                   if a.start < b.end and b.start < a.end and (x := parse_chord_label(a.label)) and (y := parse_chord_label(b.label))
                   and x[0] == y[0])

    def nearest(events):
        same, best = agreement(events), max((moved(events, d) for d in (1, -1)), key=agreement)
        return best if agreement(best) > 1.5 * same else events

    return charts, {name: nearest(events) for name, events in listens.items()}
