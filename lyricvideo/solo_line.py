"""A guitar solo as one player plays it (owner, 2026-12-28: "Clean up the solos").

Basic Pitch hears every note in a break: the solo, chord tones under it, overtones above it, and a held note's vibrato as
several notes. Taking the stronger of two overlapping notes let those in, and the frets jumped after them. Here the solo is
the best CONNECTED line through what was heard; a repeat nobody picked is the same note going on; and a note reached
without a pick stroke is a slide, a bend or a hammer-on/pull-off, drawn as such. Measured on solos with known notes:
docs/CLAUDE_HISTORY.md, 2026-12-28.

Pure logic; numpy is imported by whoever makes a video, never by the GUI's start."""
from __future__ import annotations

import statistics
from dataclasses import dataclass, replace

from .melody_tab import MAX_FRET, STRINGS, Note

HEARD_ENOUGH = 0.45                # a note this strong is as likely the solo's as not
LONGER_IS_SURER, HIGHER_IS_SURER = 0.15, 0.005
EASY_LEAP, LEAP_COST = 5, 0.05     # semitones; a farther leap costs, less and less after a pause
PAUSE_SECONDS = 2.0
CLOSEST_STARTS = 0.08
PICKED = 1.12                      # how much louder the guitar gets at a pick stroke
UNPICKED = 1.15                    # at most, where a different note is slid, bent or hammered to
SAME_BREATH = 0.06                 # seconds between two notes that belong together
SLIDE_SECONDS, BEND_SECONDS = 0.023, 0.058      # how long the pitch takes on its way


@dataclass
class SoloFrames:
    """The separated guitar moment by moment."""
    times: "object"                # seconds
    fine: "object"                 # frames x 264: Basic Pitch's finer strengths, three bins a note from A0
    loudness: "object"             # RMS


def best_line(notes: list[Note]) -> list[Note]:
    """The one connected line with the most behind it: strong, long, high notes and few far leaps (the best path through
    the notes heard, not note by note)."""
    notes = sorted(notes, key=lambda n: (n.start, n.midi))
    if not notes:
        return []
    middle = statistics.median(n.midi for n in notes)
    worth = [n.strength - HEARD_ENOUGH + LONGER_IS_SURER * min(n.end - n.start, 0.5) + HIGHER_IS_SURER * (n.midi - middle)
             for n in notes]
    best, back = [], []
    for i, n in enumerate(notes):
        most, before = 0.0, -1
        for j in range(i - 1, max(-1, i - 40), -1):
            p = notes[j]
            if n.start - p.start < CLOSEST_STARTS:
                continue
            cut_short = max(0.0, p.end - n.start) / (p.end - p.start)
            pause = max(0.0, n.start - p.end)
            leap = LEAP_COST * max(0, abs(n.midi - p.midi) - EASY_LEAP) * max(0.0, 1 - pause / PAUSE_SECONDS)
            so_far = best[j] - leap - 0.5 * max(0.0, worth[j]) * cut_short
            if so_far > most:
                most, before = so_far, j
        best.append(most + worth[i])
        back.append(before)
    i = max(range(len(notes)), key=best.__getitem__)
    line = []
    while i >= 0:
        line.append(notes[i])
        i = back[i]
    line.reverse()
    return [replace(n, end=min(n.end, after.start)) if after else n for n, after in zip(line, line[1:] + [None])]


def _pick(frames: SoloFrames, t: float) -> float:
    """How many times louder the guitar gets at t."""
    import numpy as np

    i, loud = int(np.searchsorted(frames.times, t)), frames.loudness
    around, before = loud[max(0, i - 1):i + 6], loud[max(0, i - 6):i + 2]
    return float(around.max() / (before.min() + 1e-9)) if len(around) and len(before) else 1.0


def join_repeats(line: list[Note], frames: SoloFrames) -> list[Note]:
    """A note 'again' without a pick stroke is the same note still sounding (vibrato, a swell)."""
    out: list[Note] = []
    for n in line:
        p = out[-1] if out else None
        if p and p.midi == n.midi and n.start - p.end < SAME_BREATH and _pick(frames, n.start) < PICKED:
            out[-1] = replace(p, end=n.end, strength=max(p.strength, n.strength))
        else:
            out.append(n)
    return out


def _pitch(frames: SoloFrames, low: int, high: int, start: float, end: float):
    """(times, pitch in MIDI) from start to end, looked for between two notes."""
    import numpy as np

    i, j = np.searchsorted(frames.times, [start, end])
    first = (low - 21) * 3 - 1
    x = frames.fine[i:j, max(0, first):(high - 21) * 3 + 4]
    if not x.size:
        return frames.times[i:j], np.zeros(0)
    k = x.argmax(axis=1)
    beside = np.take_along_axis(np.pad(x, ((0, 0), (1, 1))), np.stack([k, k + 1, k + 2], 1), 1)
    part = (beside * np.array([-1, 0, 1])).sum(axis=1) / (beside.sum(axis=1) + 1e-9)
    return frames.times[i:j], 21 + (max(0, first) + k + part) / 3


def _offset(line: list[Note], frames: SoloFrames) -> float:
    """How far the record's notes lie from their own numbers here (its tuning, and where the finer bins start)."""
    import numpy as np

    off = [float(np.median(p)) - n.midi for n in line if n.end - n.start > 0.15
           for p in [_pitch(frames, n.midi - 1, n.midi + 1, n.start + 0.05, n.end)[1]] if len(p)]
    return float(np.median(off)) if off else 0.0


def _way_there(p: Note, n: Note, frames: SoloFrames, offset: float) -> float:
    """Seconds the pitch takes from p to n; 0 when it is simply there."""
    import numpy as np

    times, pitch = _pitch(frames, min(p.midi, n.midi), max(p.midi, n.midi),
                          max(p.start, n.start - 0.25), min(n.end, n.start + 0.2))
    share = (pitch - offset - p.midi) / (n.midi - p.midi)
    there = np.flatnonzero(share > 0.8)
    if len(share) < 4 or not len(there):
        return 0.0
    still = np.flatnonzero(share[:there[0]] < 0.2)
    return float(times[there[0]] - times[still[-1]]) if len(still) else 0.0


def mark_joined(line: list[Note], frames: SoloFrames) -> list[Note]:
    """Each note with how it was reached (Note.how): "" picked, "slide", "bend" (up one or two frets), "legato"."""
    offset, out = _offset(line, frames), line[:1]
    for p, n in zip(line, line[1:]):
        how = ""
        if 1 <= abs(n.midi - p.midi) <= 4 and n.start - p.end < SAME_BREATH and _pick(frames, n.start) < UNPICKED:
            took = _way_there(p, n, frames, offset)
            # a bend starts from a fretted note that was not itself bent
            if took >= BEND_SECONDS and 1 <= n.midi - p.midi <= 2 and out[-1].how != "bend":
                how = "bend"
            else:
                how = "slide" if took >= SLIDE_SECONDS else "legato"
        out.append(replace(n, how=how))
    return out


def follow_solo(notes: list[Note], frames: SoloFrames | None) -> list[Note]:
    """The solo in the notes heard in a break. Without `frames`, only its line."""
    line = best_line(notes)
    return mark_joined(join_repeats(line, frames), frames) if frames is not None and line else line


REACH = 3                          # frets past the first finger without moving the hand
SHIFT_COST, STRING_COST = 1.0, 0.15
OPEN_COST = 1.5                    # an open string in the middle of a solo
HIGH_COST = 0.06


def place_solo(line: list[Note], capo: int = 0) -> list[tuple[int, int]]:
    """(string, fret from the capo) for each note, from where the hand is: four frets lie under it, and it moves only when
    the line leaves them. Notes slid, bent or hammered to stay on their string. The cheapest way through the whole solo."""
    open_strings = [s + capo for s in STRINGS]
    states, costs, backs = [], [], []
    before = None
    for n in line:
        midi = n.midi
        while midi < open_strings[-1]:
            midi += 12
        while midi > open_strings[0] + MAX_FRET:
            midi -= 12
        here = [(s, midi - o, hand) for s, o in enumerate(open_strings) if 0 <= midi - o <= MAX_FRET
                for hand in range(1, MAX_FRET - REACH + 1) if midi == o or 0 <= midi - o - hand <= REACH]
        own = [(OPEN_COST if fret == 0 else 0.0) + HIGH_COST * hand for _s, fret, hand in here]
        if before is None:
            states.append(here)
            costs.append(own)
            backs.append([-1] * len(here))
        else:
            rest = max(0.0, n.start - before.end)
            cost, back = [], []
            for (s, fret, hand), extra in zip(here, own):
                options = []
                for (ps, pfret, phand), so_far in zip(states[-1], costs[-1]):
                    move = abs(hand - phand)
                    c = so_far + SHIFT_COST * (move + (1.0 if move else 0.0)) / (1 + 2 * rest) + STRING_COST * abs(s - ps)
                    if n.how and (s != ps or n.how == "bend" and pfret == 0):
                        c += 20.0
                    options.append(c)
                k = min(range(len(options)), key=options.__getitem__)
                cost.append(options[k] + extra)
                back.append(k)
            states.append(here)
            costs.append(cost)
            backs.append(back)
        before = n
    path, k = [], None
    for here, cost, back in zip(reversed(states), reversed(costs), reversed(backs)):
        k = min(range(len(cost)), key=cost.__getitem__) if k is None else k
        path.append(here[k][:2])
        k = back[k]
    return path[::-1]


def hear_solo(guitar_wav) -> SoloFrames:
    """The separated guitar for follow_solo: Basic Pitch's finer strengths, and loudness at the same moments."""
    import librosa
    import numpy as np

    from .melody_tab import basic_pitch_frames

    times, _strong, fine = basic_pitch_frames(guitar_wav)
    y, sr = librosa.load(str(guitar_wav), sr=22050, mono=True)
    loud = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    return SoloFrames(times, fine, loud[np.clip(np.round(np.asarray(times) * sr / 256).astype(int), 0, len(loud) - 1)])
