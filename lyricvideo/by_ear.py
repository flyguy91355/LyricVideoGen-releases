"""The guitar, bass and chords of the channel's own AI songs, which have no published tab (owner, 2027-01-01: "as close as possible").

One hearing of a guitar note proves little (4% and 44% right against real songs' printed tabs), but a riff comes back: a bar's notes are
shown when the bars that go like it have them too, other bars show every strum heard (a row of bare chords: "doesnt have any lead guitar
and barly shows rythem"). The bass is right 85% and 45% of the time, 92% and 50% once bars that go alike vote on each other. A chord's third (A or Am) that the recording leaves open is the same all through the song.

Pure logic but for settle_by_ear, thirds_heard and the listening."""
from __future__ import annotations

import bisect
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from .bass_part import BassNote, BassPart, bass_line
from .guitar_part import GuitarPart
from .melody_tab import Note

ALIKE, FEWEST_ALIKE = 0.3, 4        # bars that vote together: this share of their notes the same, this many of them
KEEP_SHARE, ADD_SHARE = 0.3, 0.6    # of those bars that must have a note for it to stay / to be written where it was missed
GUITAR_ALIKE, GUITAR_KEEP = 0.5, 0.4   # the guitar has more stray notes than the bass: bars must go more alike, notes come back oftener
FEWEST_PICKED = 4                   # different moments in a bar that make it a picked one
FILL_LOWEST, FILL_STRENGTH = 62, 0.5
PICKED_CHORD, WITH_LOW = 0.7, 0.5   # of a bar's notes in its chord (with low notes among them): the chord picked, not a lead
FIGURE_LOWEST = 59                  # a repeating lead figure lies from here up
CLEAR_THIRD = 1.5                   # one third this many times the other ...
LONG_ENOUGH = 1.5                   # seconds: a shorter chord is not judged by itself, its neighbours sound in it
HEARD_THIRD = 0.25                  # ... and this loud beside the loudest note: the recording says which
CHECKED_WITH = "its own repeats"


def _chord_at(track):
    events = [e for e in track.events if e.end > e.start]
    starts = [e.start for e in events]

    def at(t):
        i = bisect.bisect_right(starts, t + 0.06) - 1
        return events[i].label if i >= 0 and events[i].end > t else "N"
    return at


def vote_bass(part: BassPart, track, bars) -> BassPart:
    """`part` with the notes most bars of a kind have: a stray one dropped, a missed one written."""
    line = bass_line(part, track)
    if bars is None or len(bars.beats) < 2 or not line:
        return part
    beats, chord = bars.beats, _chord_at(track)
    grid = [t + (after - t) * k / 4 for (t, _), (after, _) in zip(beats, beats[1:]) for k in range(4)]
    step = (grid[-1] - grid[0]) / (len(grid) - 1)
    slots: dict[int, dict[int, BassNote]] = {}
    out = []
    for n in line:
        i = bisect.bisect_left(grid, n.start)
        i = min((k for k in (i - 1, i) if 0 <= k < len(grid)), key=lambda k: abs(grid[k] - n.start))
        if abs(grid[i] - n.start) > step * 0.6 or n.midi in slots.get(i, {}):
            out.append(n)
        else:
            slots.setdefault(i, {})[n.midi] = n
    size, whole = 4 * bars.per_bar, {}
    first = [i for i, (_t, place) in enumerate(beats[:-1]) if place == 1]
    for a, b in zip(first, [*first[1:], len(beats) - 1]):
        if b - a == bars.per_bar:
            whole[4 * a] = (tuple(chord(grid[4 * a + k] + 0.02) for k in range(0, size, 4)),
                            {(k, m) for k in range(size) for m in slots.get(4 * a + k, {})})
    for a, (chords, own) in whole.items():
        kin = [notes for others, notes in whole.values() if others == chords and own and 2 * len(own & notes) >= ALIKE * (len(own) + len(notes))]
        if len(own) < 2 or len(kin) < FEWEST_ALIKE:
            out += [n for k in range(size) for n in slots.get(a + k, {}).values()]
            continue
        for (k, midi), votes in Counter(z for notes in kin for z in notes).items():
            have = slots.get(a + k, {}).get(midi)
            if have is not None and votes >= KEEP_SHARE * len(kin):
                out.append(have)
            elif have is None and votes >= ADD_SHARE * len(kin):
                out.append(BassNote(grid[a + k], grid[a + k] + step * 1.5, midi))
    covered = {a + k for a in whole for k in range(size)}
    out += [n for i, notes in slots.items() if i not in covered for n in notes.values()]
    out.sort(key=lambda n: (n.start, n.midi))
    line = [replace(n, end=min(n.end, after.start)) for n, after in zip(out, out[1:])] + out[-1:]     # one note at a time
    return BassPart([n for n in line if n.end > n.start])


def _in_sixteenths(bars):
    """(the time of every sixteenth, [first sixteenth of each whole bar], sixteenths in a bar)"""
    beats = bars.beats
    grid = [t + (after - t) * k / 4 for (t, _), (after, _) in zip(beats, beats[1:]) for k in range(4)] + [beats[-1][0]]
    first = [i for i, (_t, place) in enumerate(beats[:-1]) if place == 1]
    return grid, [4 * a for a, b in zip(first, [*first[1:], len(beats) - 1]) if b - a == bars.per_bar], 4 * bars.per_bar


def _nearest(grid, t: float, step: float):
    i = bisect.bisect_left(grid, t)
    i = min((k for k in (i - 1, i) if 0 <= k < len(grid)), key=lambda k: abs(grid[k] - t))
    return i if abs(grid[i] - t) <= step * 0.6 else None


def _agreed(own: set, all_bars: list[set]) -> set | None:
    """What the bars that go like `own` mostly have; None when too few do."""
    kin = [o for o in all_bars if o and 2 * len(own & o) >= GUITAR_ALIKE * (len(own) + len(o))]
    if len(own) < 2 or len(kin) < FEWEST_ALIKE:
        return None
    votes = Counter(z for o in kin for z in o)
    return {z for z, n in votes.items() if n >= (GUITAR_KEEP if z in own else ADD_SHARE) * len(kin)}


def _in_chord(notes, chord) -> int:
    from .bass_part import _chord_notes
    return sum(n.midi % 12 in {m % 12 for m in _chord_notes(chord(n.start))} for n in notes)


def riff_and_strums(part: GuitarPart, band: GuitarPart, track, bars, sure=()) -> GuitarPart:
    """The guitar row of a song no tab can check. `part`: the guitar heard by itself; `band`: guitar, keys and the rest together, since
    the splitting moves the guitar between them. A bar whose notes come back in other bars is written out note by note, from whichever
    of the two has it; a clear high note both heard is the lead's fill. Every other bar is its chord, struck where strikes were heard
    and bars alike agree, and at each change. `sure`: notes a second listener has too (a Suno song's): a bar with enough of them
    is written out from them alone, whether it comes back or not."""
    events = [e for e in track.events if e.end > e.start and e.label != "N"]
    if not events:
        return GuitarPart([], [], [])
    end, chord = max(e.end for e in events), _chord_at(track)
    if bars is None or len(bars.beats) < 2:
        return GuitarPart([], sorted({*part.strums, *(e.start for e in events)}), [(0.0, end)])
    grid, whole, size = _in_sixteenths(bars)
    step = (grid[-1] - grid[0]) / (len(grid) - 1)

    def by_slot(notes):
        out: dict[int, dict[int, Note]] = {}
        for n in notes:
            i = _nearest(grid, n.start, step)
            if i is not None and (n.midi not in out.get(i, {}) or out[i][n.midi].strength < n.strength):
                out.setdefault(i, {})[n.midi] = n
        return out

    heard, sure = [by_slot(part.notes), by_slot(band.notes)], by_slot(sure)
    in_bar = lambda slots, a: {(k, m) for k in range(size) for m in slots.get(a + k, {})}                # noqa: E731
    sets = [[in_bar(slots, a) for a in whole] for slots in heard]
    struck = {i for t in band.strums if (i := _nearest(grid, t, step)) is not None}
    hits = [{k for k in range(size) if a + k in struck} for a in whole]
    notes, strums, strummed, covered = [], [], [], set()
    for b, a in enumerate(whole):
        covered |= set(range(a, a + size))
        known = in_bar(sure, a)
        if len({k for k, _m in known}) >= FEWEST_PICKED:
            notes += [sure[a + k][m] for k, m in sorted(known)]
            continue
        picked = None
        for slots, own in zip(heard, sets):
            agreed = _agreed(own[b], own)
            if agreed and len({k for k, _m in agreed}) >= FEWEST_PICKED and len(agreed & own[b]) * 2 >= len(agreed):
                picked = slots, agreed
                break
        if picked is None:                                       # a lead figure that goes on while the chords under it change
            high = [{z for z in own if z[1] >= FIGURE_LOWEST} for own in sets[1]]
            agreed = _agreed(high[b], high)
            if agreed and len({k for k, _m in agreed}) >= FEWEST_PICKED and len(agreed & high[b]) * 2 >= len(agreed):
                picked = heard[1], agreed
        if picked is not None:
            slots, agreed = picked
            both = {(k, m) for k, m in sets[0][b] & sets[1][b] if m >= FILL_LOWEST and heard[0][a + k][m].strength >= FILL_STRENGTH}
            for k, m in sorted(agreed | both):
                n = slots.get(a + k, {}).get(m) or heard[0].get(a + k, {}).get(m)
                notes.append(n if n is not None else Note(grid[a + k], grid[a + k] + step * 1.5, m, 0.5, "lead"))
            continue
        start, stop = grid[a], grid[a + size]
        if strummed and abs(strummed[-1][1] - start) < 1e-6:
            strummed[-1] = (strummed[-1][0], stop)
        else:
            strummed.append((start, stop))
        agreed = _agreed(hits[b], hits)
        if agreed is None or 2 * len(agreed & hits[b]) < len(agreed):       # the band stops here: nothing is filled in
            agreed = hits[b]
        strums += [grid[a + k] for k in sorted(agreed)]
    strums += [grid[i] for i in struck - covered]
    picking = []
    for a in whole:
        start, stop = grid[a] - step * 0.6, grid[a + size] - step * 0.6                              # a note a hair early is its bar's
        own = [n for n in notes if start <= n.start < stop]
        if own and _in_chord(own, chord) >= (WITH_LOW if min(n.midi for n in own) < FIGURE_LOWEST else PICKED_CHORD) * len(own):
            picking.append((start, stop))
    edge = [0.0, *(t for a in whole for t in (grid[a], grid[a + size])), end]
    strummed += [(x, y) for x, y in zip(edge[::2], edge[1::2]) if y - x > 0.05]                      # outside the whole bars
    inside = lambda t: any(x - 0.02 <= t < y - 0.02 for x, y in strummed)       # noqa: E731
    for t in sorted({*(e.start for e in events), *bars.starts}):
        if inside(t) and not any(abs(s - t) < 0.2 for s in strums):
            strums.append(t)
    return GuitarPart(sorted(notes, key=lambda n: (n.start, n.midi)), sorted(t for t in strums if chord(t) != "N"), sorted(strummed),
                      picking=picking)


def steady_thirds(track, thirds, key: str = ""):
    """`track` with each major or minor chord's third as the recording has it; left open there, as the same root has it over the whole
    song; open there too, as `key` ("E minor") has it. `thirds`: (minor, major) loudness beside the loudest note, for each event."""
    from .chord_theory import QUALITY_SUFFIX, diatonic_chords, parse_chord_label
    from .key_research import parse_key

    def says(minor, major):
        if max(minor, major) < HEARD_THIRD or max(minor, major) < CLEAR_THIRD * min(minor, major):
            return None
        return "min" if minor > major else "maj"

    chords = [parse_chord_label(e.label) for e in track.events]
    open_to = lambda c: c is not None and c[1] in ("maj", "min", "7", "min7")       # noqa: E731
    parsed = parse_key(key) if key else None
    in_key = dict(sorted(c for c in diatonic_chords(*parsed) if c[1] in ("maj", "min"))) if parsed else {}     # Bm, not B, in E minor
    whole = {}
    for root in {c[0] for c in chords if open_to(c)}:
        mine = [(e.duration, t) for e, c, t in zip(track.events, chords, thirds) if open_to(c) and c[0] == root]
        mine = [x for x in mine if x[0] >= LONG_ENOUGH] or mine
        seconds = sum(d for d, _t in mine) or 1.0
        whole[root] = says(*(sum(d * t[i] for d, t in mine) / seconds for i in (0, 1))) or in_key.get(root)
    events = []
    for e, c, t in zip(track.events, chords, thirds):
        want = (e.duration >= LONG_ENOUGH and says(*t) or whole[c[0]]) if open_to(c) else None
        have = None if c is None else "min" if c[1].startswith("min") else "maj"
        if want in ("maj", "min") and want != have and "/" not in e.label:
            suffix = QUALITY_SUFFIX[c[1]]
            e = replace(e, label=e.label[:len(e.label) - len(suffix)] + QUALITY_SUFFIX[want])
        if events and events[-1].label == e.label and abs(events[-1].end - e.start) < 0.05:
            events[-1] = replace(events[-1], end=e.end)
        else:
            events.append(e)
    return replace(track, events=events)


def thirds_played(track, notes):
    """`track` with a chord's third as the notes written down by Suno have it: played twice or more, the other third never. Bbm where
    the guitar picked Bb, D and F came from the sound alone (Memorizing You, 0:42)."""
    from .chord_theory import QUALITY_SUFFIX, parse_chord_label

    events = []
    for e in track.events:
        c = parse_chord_label(e.label)
        if c is not None and c[1] in ("maj", "min", "7", "min7") and "/" not in e.label:
            minor, major = (sum((midi - c[0]) % 12 == k and e.start - 0.06 <= start < e.end - 0.1 for start, _end, midi in notes) for k in (3, 4))
            want = "min" if minor >= 2 and not major else "maj" if major >= 2 and not minor else None
            if want and want != ("min" if c[1].startswith("min") else "maj"):
                e = replace(e, label=e.label[:len(e.label) - len(QUALITY_SUFFIX[c[1]])] + QUALITY_SUFFIX[want])
        if events and events[-1].label == e.label and abs(events[-1].end - e.start) < 0.05:
            e = replace(events.pop(), end=e.end)
        events.append(e)
    return replace(track, events=events)


def thirds_heard(track, stem: Path) -> list[tuple[float, float]]:
    """(minor third, major third) beside the loudest note of each chord, in the music without the voice."""
    import librosa
    import numpy as np

    from .chord_theory import parse_chord_label

    y, sr = librosa.load(str(stem), sr=22050)
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y), sr=sr, fmin=librosa.note_to_hz("C2"), n_octaves=5)
    times = librosa.times_like(chroma, sr=sr)
    out = []
    for e in track.events:
        chord, own = parse_chord_label(e.label), chroma[:, (times >= e.start + 0.1) & (times < e.end - 0.1)]
        mean = own.mean(1) if own.shape[1] else np.zeros(12)
        loudest = float(mean.max())
        out.append((0.0, 0.0) if chord is None or loudest <= 0 else
                   tuple(float(mean[(chord[0] + k) % 12]) / loudest for k in (3, 4)))
    return out


def listen_to_all(audio: Path) -> tuple[GuitarPart, GuitarPart, GuitarPart]:
    """(the guitar by itself, the guitar with the keys and everything else that is neither voice, bass nor drums, every note the
    first listening had before its faint ones and overtones were dropped: only for holding against a second listener's)."""
    import tempfile

    from .band_parts import split_song
    from .guitar_part import listen_to_guitar

    with tempfile.TemporaryDirectory(prefix=".guitar_part_", dir=audio.parent) as tmp:
        stems = split_song(audio, Path(tmp))
        return listen_to_guitar(stems), _listen_together(stems), _listen_together(stems, ("guitar",), every=True)


def _listen_together(stems: Path, names=("guitar", "other", "piano"), every: bool = False) -> GuitarPart:
    import tempfile

    import numpy as np
    import soundfile
    from basic_pitch.note_creation import model_frames_to_time

    from .guitar_part import HIGHEST, LOWEST, MIN_STRENGTH, find_strikes, join_repeats, without_overtones
    from .in_tune import cents_off, in_tune
    from .melody_tab import _basic_pitch_model

    waves = [soundfile.read(str(stems / f"{name}.wav"), always_2d=True) for name in names]
    model, predict = _basic_pitch_model()
    with tempfile.TemporaryDirectory(prefix=".together_", dir=stems) as tmp:
        mixed = Path(tmp) / "mixed.wav"
        soundfile.write(str(mixed), sum(wave for wave, _rate in waves), waves[0][1])
        tuned = in_tune(mixed, Path(tmp) / "tuned.wav", cents_off(mixed))
        heard, _midi, events = predict(str(tuned.wav), model, onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=90,
                                       minimum_frequency=75, maximum_frequency=1400, melodia_trick=True)
    onsets = np.asarray(heard["onset"], dtype=float)
    notes = [tuned.back(Note(float(s), float(e), int(p), float(a), "lead")) for s, e, p, a, _bends in events]
    if every:
        return GuitarPart(sorted((n for n in notes if LOWEST <= n.midi <= HIGHEST), key=lambda n: (n.start, n.midi)), [])
    return GuitarPart([n for n in join_repeats(without_overtones(notes)) if n.strength >= MIN_STRENGTH and LOWEST <= n.midi <= HIGHEST],
                      [t * tuned.slower for t, _like in find_strikes(model_frames_to_time(len(onsets)), onsets[:, LOWEST - 21:HIGHEST - 20])])


def bass_of_both(part: BassPart, theirs, track) -> BassPart:
    """The bass line two listeners agree on (the octave aside). A note only one of them has stays when it is in the chord and the
    other has nothing there."""
    from .bass_part import _chord_notes
    from .suno_song import heard_by_both

    def alone(notes):
        return [n for n in notes if n.midi % 12 in {m % 12 for m in _chord_notes(chord(n.start))} and
                not any(s.start < n.end - 0.05 and n.start < s.end - 0.05 for s in line)]

    chord, line = _chord_at(track), heard_by_both(part.notes, theirs, same=lambda a, b: a % 12 == b % 12)
    line += alone([n for n in part.notes if n not in line])
    line += alone([BassNote(s, e, m) for s, e, m in theirs])
    return BassPart(sorted(line, key=lambda n: (n.start, n.midi)))


def settle_by_ear(work_dir: Path, audio_name: str, client=None) -> None:
    """Writes the song's guitar and bass files as its videos show them; what was heard stays in them as "heard"."""
    from .band_parts import BASS_FILE, GUITAR_FILE, VERSION, build_bass
    from . import suno_song
    from .models import atomic_write_text, load_song
    from .time_signature import song_time_for_render

    work_dir = Path(work_dir)
    audio = work_dir / audio_name
    st = audio.stat()
    made_from = [VERSION, st.st_size, st.st_mtime_ns]
    track = load_song(work_dir / "lyrics_timed.json").chord_track
    bars = song_time_for_render(work_dir, audio_name, client).bars

    def saved(file, kind, *names):
        try:
            data = json.loads((work_dir / file).read_text(encoding="utf-8"))
            return [kind.from_json(data[name]) for name in names] if data["made_from"] == made_from else None
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def write(file, settled, **heard):
        atomic_write_text(work_dir / file, json.dumps({"made_from": made_from, "checked_with": CHECKED_WITH, "part": settled.to_json(),
                                                       **{name: part.to_json() for name, part in heard.items()}}))

    theirs = {i: suno_song.notes(work_dir, i) for i in ("guitar", "bass")}
    names = ("heard", "together", "every") if theirs["guitar"] else ("heard", "together")
    alone, together, *every = saved(GUITAR_FILE, GuitarPart, *names) or listen_to_all(audio)
    sure = suno_song.heard_by_both(every[0].notes, theirs["guitar"], their_time=True) if theirs["guitar"] else []
    if sure:
        print(f"Guitar: {len(sure)} of the {len(theirs['guitar'])} notes Suno has were heard in the recording too; only those are written out.")
    write(GUITAR_FILE, riff_and_strums(alone, together, track, bars, sure), heard=alone, together=together,
          **({"every": every[0]} if sure else {}))
    bass = (saved(BASS_FILE, BassPart, "heard") or [None])[0] or build_bass(audio)
    write(BASS_FILE, vote_bass(bass_of_both(bass, theirs["bass"], track) if theirs["bass"] else bass, track, bars), heard=bass)
