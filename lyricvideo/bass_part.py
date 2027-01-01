"""The bass line through the whole song, for the play-along screen's Bass row (spec 2026-12-25, part 3; owner: "I think we
should add a bass scrolling tabs as well").

Heard by our own finder (owner, 2026-12-28: "design one yourself"), not from an instrument splitter's bass stem, which lost the
bass of whole songs: the music without the voice, drum hits taken out, and then its LOWEST line. A bass plays one note at a
time, so the line is the best path through two hearings: how strongly each note and its overtones sound, and pYIN's pitch of
the low end. A note pYIN does not confirm is only `faint`: it is written where nothing else is and the chord has that note.
The same note plucked again is written again.

Pure logic but for the listening at the end; nothing heavy is imported at module level."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

LOWEST, HIGHEST = 23, 60            # MIDI B0 (a five-string's lowest) .. C4
MAX_FRET = 15
PITCH_WEIGHT = 1.0                  # pYIN's pitch beside Basic Pitch's strength (0..1)
CHANGE_COST, LEAP_COST = 1.2, 0.05
QUIET_SHARE = 0.08                  # of the loud playing's level: below it no bass sounds
MIN_NOTE_SECONDS = 0.07
AGREE_SHARE = 0.5                   # of a note's moments in which pYIN hears that very note
PLUCK_HEIGHT, PLUCK_GAP = 0.3, 0.11 # a new pluck of the note already sounding
ATTACK = 1.3                        # ... which must also be heard as a rise in loudness
MIN_NOTES_A_MINUTE = 10             # fewer are crumbs of other instruments, not a bass
GUITARS_LOWEST, MIN_DEEP_SHARE = 40, 0.15   # E2: a song whose lowest line hardly goes below it has no bass (Landslide)
MAX_RAISED_SHARE = 0.12             # this few notes under the E string: heard an octave too low. More: a bass tuned down
SLIDE_SECONDS = 0.17                # a shorter note a half step from its neighbour is the finger sliding there
MIN_CHORD_SHARE, FEWEST_CHORDS = 0.5, 12    # chord changes at which the bass plays a note of the chord: more than half. Chance is a fifth
                                    # (15 songs, 12-29); a walking blues bass 56%, others 67-100%
PHANTOM_DB = -28                    # two notes together sound like one an octave under them that nobody plays: nothing is there
                                    # at its own pitch (Red House -33..-42; the median real bass note -4..3)
LOW_STRING_DB = -18                 # notes under the E string whose own pitch is this weak, even in the clearest quarter, were heard an
                                    # octave too low (12-29: Who'll Stop the Rain, Bad Moon Rising, Fortunate Son -20..-24; six songs
                                    # really tuned down -6..-16)
STANDARD = (("G", 43), ("D", 38), ("A", 33), ("E", 28))


@dataclass
class BassFrames:
    """The low end of the music moment by moment, evenly spaced."""
    times: "object"                 # seconds
    strength: "object"              # frames x 88 from A0: how strongly each note is the lowest line, 0..1
    onset: "object"                 # frames x 88: how strongly each note starts
    pitch: "object"                 # MIDI, tuning taken out; NaN where no pitch is heard
    loudness: "object"              # RMS
    own: "object" = None            # frames x 88: a note's own pitch against its next three overtones, in dB


@dataclass(frozen=True)
class BassNote:
    start: float
    end: float
    midi: int
    place: tuple[int, int] | None = None        # where the published tab has it: string (0 = highest), fret


@dataclass
class BassPart:
    """What was heard, before the song's chords have their say (bass_line)."""
    notes: list[BassNote]
    faint: list[BassNote] = field(default_factory=list)     # heard by one method only

    def to_json(self) -> dict:
        return {k: [[round(n.start, 3), round(n.end, 3), n.midi, *([list(n.place)] if n.place else [])] for n in getattr(self, k)]
                for k in ("notes", "faint")}

    @classmethod
    def from_json(cls, data: dict) -> "BassPart":
        return cls(*([BassNote(float(a), float(b), int(m), tuple(more[0]) if more else None) for a, b, m, *more in data[k]] for k in ("notes", "faint")))


def _path(evidence):
    import numpy as np

    n = evidence.shape[1]
    far = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
    cost = np.where(far == 0, 0.0, CHANGE_COST + LEAP_COST * np.minimum(far, 12))
    score, back = evidence[0].copy(), []
    for row in evidence[1:]:
        options = score[None] - cost
        best = options.argmax(1)
        back.append(best)
        score = row + options[np.arange(n), best]
    path = [int(score.argmax())]
    for best in reversed(back):
        path.append(int(best[path[-1]]))
    return np.array(path[::-1])


def follow_bass(f: BassFrames) -> BassPart:
    import numpy as np
    from scipy.signal import find_peaks

    t = f.times
    if len(t) < 5 or not len(f.loudness) or f.loudness.max() <= 0:
        return BassPart([])
    step = float(t[-1] - t[0]) / (len(t) - 1)
    notes = np.arange(LOWEST, HIGHEST + 1)
    evidence = np.array(f.strength[:, LOWEST - 21:HIGHEST - 20], dtype=float)
    heard = ~np.isnan(f.pitch)
    evidence[heard] += PITCH_WEIGHT * np.exp(-0.5 * ((f.pitch[heard][:, None] - notes[None]) / 0.5) ** 2)
    sounding = (f.loudness > QUIET_SHARE * np.percentile(f.loudness, 95)) & (evidence.max(1) > 0.3)
    path = _path(evidence) + LOWEST

    # a pluck: the note, or its overtone, starts again
    near = max(1, round(0.03 / step))
    start = np.maximum(f.onset[np.arange(len(t)), path - 21], f.onset[np.arange(len(t)), np.minimum(path + 12, 108) - 21])
    plucks, _ = find_peaks(np.concatenate([[0], start, [0]]), height=PLUCK_HEIGHT, distance=max(1, round(PLUCK_GAP / step)), prominence=0.15)
    plucked = np.zeros(len(t), bool)
    for i in np.clip(plucks - 1, 0, len(t) - 1):
        before, after = f.loudness[max(0, i - 2 * near):i + 1], f.loudness[i:i + 2 * near + 1]
        plucked[i] = after.max() >= ATTACK * before.min()

    runs, open_run = [], False
    for i in range(len(t)):
        if not sounding[i]:
            open_run = False
        elif open_run and path[i] == runs[-1][2] and not (plucked[i] and i - runs[-1][0] > 2 * near):
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1, int(path[i])])
            open_run = True
    out = BassPart([])
    for a, b, midi in runs:
        if (b - a) * step < MIN_NOTE_SECONDS:
            continue
        agree = np.abs(f.pitch[a:b] - midi) < 0.75                       # NaN compares false
        note = BassNote(float(t[a]), float(t[b - 1]) + step, midi)
        (out.notes if agree.mean() >= AGREE_SHARE else out.faint).append(note)
    return out


def find_bass(f: BassFrames) -> BassPart:
    """The line, or an empty part for a song without a bass. A note nobody played (PHANTOM_DB) goes up to the one played."""
    part, seconds = follow_bass(f), float(f.times[-1]) if len(f.times) else 0.0
    if len(part.notes) < max(1, MIN_NOTES_A_MINUTE * seconds / 60):
        return BassPart([])
    if sum(n.midi < GUITARS_LOWEST for n in part.notes) < MIN_DEEP_SHARE * len(part.notes):
        return BassPart([])
    part = BassPart(*([_played(n, f) for n in notes] for notes in (part.notes, part.faint)))
    under = [_own_level(n, f) for n in part.notes if n.midi < 28] if f.own is not None else []
    if not under or _quarter(under) >= LOW_STRING_DB:
        return part
    return BassPart(*([BassNote(n.start, n.end, n.midi + 12) if n.midi < 28 else n for n in notes] for notes in (part.notes, part.faint)))


def _own_level(n: BassNote, f: BassFrames) -> float:
    import numpy as np

    a, b = np.searchsorted(f.times, [n.start, n.end])
    return float(np.median(f.own[a:max(b, a + 1), n.midi - 21])) if a < len(f.own) else 0.0


def _quarter(levels: list[float]) -> float:
    import numpy as np

    return float(np.percentile(levels, 75))


def _played(n: BassNote, f: BassFrames) -> BassNote:
    if f.own is None or n.midi + 12 > HIGHEST:
        return n
    return BassNote(n.start, n.end, n.midi + 12) if _own_level(n, f) < PHANTOM_DB else n


def _chord_notes(label: str) -> set[int]:
    from .chord_theory import QUALITY_INTERVALS, chord_bass, parse_chord_label

    chord = parse_chord_label(label)
    if chord is None:
        return set()
    bass = chord_bass(label)
    return {(chord[0] + i) % 12 for i in QUALITY_INTERVALS[chord[1]]} | ({bass} if bass is not None else set())


def bass_line(part: BassPart, chord_track, capo: int = 0) -> list[BassNote]:
    """The notes to write: gaps filled with faint notes the chord has, a few notes no bass can play put up an octave, slides
    joined to the note they slide to or from. [] when the line does not go with the chords, judged on the notes really heard."""
    if not part.notes:
        return []
    if all(n.place for n in part.notes):                                # a published tab checked against the record: as it is
        return list(part.notes)
    fits = {k: chord_share([BassNote(n.start, n.end, n.midi + k) for n in part.notes], chord_track, capo) for k in (0, -1, 1)}
    if fits[0] is None:                                                 # too few chords to tell
        move = 0
    else:
        # a record between two keys (Paint It Black): its chords are named in one, its bass was heard in the other
        move = max(fits, key=lambda k: fits[k] or 0.0)
        if fits[move] <= MIN_CHORD_SHARE:
            return []
    moved = lambda notes: [BassNote(n.start, n.end, n.midi + move) for n in notes]          # noqa: E731
    sure = moved(part.notes)
    notes = list(sure)
    for n in moved(part.faint):
        chord = next((e for e in chord_track.events if e.start - 0.08 <= n.start < e.end - 0.08), None)
        if chord is not None and n.end - n.start > 0.15 and (n.midi - capo) % 12 in _chord_notes(chord.label) and all(
                n.end <= m.start + 0.02 or n.start >= m.end - 0.02 for m in sure):
            notes.append(n)
    notes.sort(key=lambda n: n.start)
    if sum(n.midi < 28 for n in notes) < MAX_RAISED_SHARE * len(notes):
        notes = [BassNote(n.start, n.end, n.midi + 12) if n.midi < 28 else n for n in notes]
    out: list[BassNote] = []
    for i, n in enumerate(notes):
        after, long = notes[i + 1] if i + 1 < len(notes) else None, n.end - n.start
        if long < SLIDE_SECONDS:
            if after and after.start - n.end < 0.05 and abs(after.midi - n.midi) == 1 and after.end - after.start > long:
                notes[i + 1] = BassNote(n.start, after.end, after.midi)
                continue
            if out and n.start - out[-1].end < 0.05 and abs(out[-1].midi - n.midi) == 1:
                out[-1] = BassNote(out[-1].start, n.end, out[-1].midi)
                continue
        out.append(n)
    return out


def chord_share(notes: list[BassNote], chord_track, capo: int = 0) -> float | None:
    """How often the bass plays a note of the chord at a chord change; None with too few changes to tell. `capo`: the
    chords are an EASY version's shapes, which sound that much higher."""
    fits = seen = 0
    for e in chord_track.events:
        own = _chord_notes(e.label)
        first = next((n for n in notes if e.start - 0.08 <= n.start < e.start + 0.25), None)
        if own and first is not None:
            seen += 1
            fits += (first.midi - capo) % 12 in own
    return fits / seen if seen >= FEWEST_CHORDS else None


# ---- on the neck

def bass_strings(notes: list[BassNote]) -> list[tuple[str, int]]:
    """(name, open note) of each string, top line first: standard, or tuned as low as the song really goes."""
    enough = max(3, 0.02 * len(notes))
    low = next((m for m in range(LOWEST, 28) if sum(n.midi <= m for n in notes) >= enough), 28)
    if low <= 24:
        return [*STANDARD, ("B", 23)]
    if low == 26:
        return [*STANDARD[:3], ("D", 26)]
    if low == 28:
        return list(STANDARD)
    down = [("Gb", 42), ("Db", 37), ("Ab", 32), ("Eb", 27)]
    return down if low == 27 else [*down[:3], ("Db", 25)]


def place_bass(notes: list[BassNote], strings) -> list[tuple[BassNote, int, int]]:
    """(note, string, fret): low on the neck, the hand moving as little as it can."""
    chosen, back, cost, spots = [], [], [], []
    lowest = min(o for _name, o in strings)
    for n in notes:
        midi = n.midi + 12 if n.midi < lowest else n.midi               # heard an octave too low: no such string
        here = [(s, midi - o) for s, (_name, o) in enumerate(strings) if 0 <= midi - o <= MAX_FRET]
        if n.place and n.place[0] < len(strings) and strings[n.place[0]][1] + n.place[1] == n.midi:
            here = [n.place]
        if not here:
            continue
        own = [0.15 * f for _s, f in here]
        if chosen:
            steps = [[cost[p] + (0.0 if not f or not q else 0.6 * max(0, abs(f - q) - 3)) for p, (_r, q) in enumerate(spots)]
                     for _s, f in here]
            came = [min(range(len(x)), key=x.__getitem__) for x in steps]
            cost = [x[k] + o for x, k, o in zip(steps, came, own)]
        else:
            came, cost = [-1] * len(here), own
        spots = here
        chosen.append((n, here))
        back.append(came)
    if not chosen:
        return []
    k, out = min(range(len(cost)), key=cost.__getitem__), []
    for (n, here), came in zip(reversed(chosen), reversed(back)):
        out.append((n, *here[k]))
        k = came[k]
    return out[::-1]


RATE, HOP, WINDOW = 11025, 256, 4096


def build_bass_frames(music: Path) -> BassFrames:
    """Listens to the music without the voice (separate.py's no_vocals.wav), about a minute a song on the CPU."""
    import librosa
    import numpy as np
    import soundfile

    y, sr = soundfile.read(str(music), always_2d=True, dtype="float32")
    y = librosa.resample(y.mean(axis=1), orig_sr=sr, target_sr=RATE)
    if len(y) < RATE or not np.abs(y).max() > 1e-4:
        return BassFrames(np.zeros(0), np.zeros((0, 88)), np.zeros((0, 88)), np.zeros(0), np.zeros(0))
    spectrum = librosa.stft(y, n_fft=WINDOW, hop_length=HOP)
    held, _hits = librosa.decompose.hpss(spectrum, kernel_size=(31, 31), margin=(1.0, 1.0))
    held_y = librosa.istft(held, hop_length=HOP, length=len(y))
    tuning = float(librosa.estimate_tuning(y=held_y, sr=RATE))              # the record's own, -0.5..0.5 of a half step

    octave = 36                                                             # bins: three to a note
    level = np.abs(librosa.vqt(held_y, sr=RATE, hop_length=HOP, fmin=librosa.midi_to_hz(LOWEST - 1 / 3 + tuning),
                               n_bins=octave * 6, bins_per_octave=octave, gamma=8, filter_scale=0.8))
    level = np.log1p(60 * level / (np.percentile(level.max(0), 95) + 1e-9))
    at = lambda k: level[k:k + 3].max(0) if 0 <= k and k + 3 <= len(level) else 0.0         # noqa: E731
    n = HIGHEST - LOWEST + 1
    lowest = np.zeros((n, level.shape[1]))
    for i in range(n):
        k = 3 * i
        lowest[i] = at(k) + 0.6 * at(k + octave) + 0.4 * at(k + round(octave * np.log2(3))) + 0.25 * at(k + 2 * octave)
        lowest[i] -= 0.7 * at(k - octave) + 0.035 * k * level.max(0) / 9    # something as strong an octave lower; high up
    lowest = np.clip(lowest, 0, None)
    rise = np.clip(np.diff(level, axis=1, prepend=0.0), 0, None)
    first = LOWEST - 21
    strength, onset = np.zeros((level.shape[1], 88)), np.zeros((level.shape[1], 88))
    strength[:, first:first + n] = (lowest / (lowest.max(0) + 1e-9)).T
    onset[:, first:first + n] = np.stack([rise[3 * i:3 * i + 3].max(0) for i in range(n)], axis=1)
    onset /= np.percentile(onset.max(1), 97) + 1e-9

    heard, own = np.abs(spectrum), np.zeros((level.shape[1], 88))
    for midi in range(LOWEST, HIGHEST + 1):
        bins = [round(k * librosa.midi_to_hz(midi + tuning) * WINDOW / RATE) for k in (1, 2, 3, 4)]
        mine, *over = (heard[k - 1:k + 2].max(0) for k in bins)
        own[:, midi - 21] = 20 * np.log10((mine + 1e-9) / (np.max(over, axis=0) + 1e-9))

    freqs = librosa.fft_frequencies(sr=RATE, n_fft=WINDOW)
    low = librosa.istft(held * (freqs < 230)[:, None], hop_length=HOP, length=len(y))
    f0, voiced, _prob = librosa.pyin(low, fmin=30, fmax=300, sr=RATE, frame_length=1024, hop_length=HOP, resolution=0.2)
    pitch = np.where(voiced & ~np.isnan(f0), librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)), np.nan) - tuning
    loudness = librosa.feature.rms(y=low, frame_length=1024, hop_length=HOP)[0]
    count = min(len(pitch), len(strength), len(loudness))
    return BassFrames(np.arange(count) * HOP / RATE, strength[:count], onset[:count], pitch[:count], loudness[:count],
                      own[:count])


def listen_to_bass(music: Path) -> BassPart:
    """The bass line of a song, from its music without the voice."""
    return find_bass(build_bass_frames(music))
