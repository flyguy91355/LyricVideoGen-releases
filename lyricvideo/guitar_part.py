"""What the guitar plays through the whole song (owner, 2026-12-27: "there are parts of the lead guitar, when theres
singing, that is left out.. the lead guitar plays the whole song").

Until then the play-along screen's guitar row held checked solos only, though the guitar sounds in about nine tenths of
the singing. The guitar is split out of the whole recording (Demucs' 6-stem model) and heard with Basic Pitch:

- where one strike sounds like the next it is STRUMMED: every strum heard is shown with the fingering of the chord being played
  (the song's own checked chords), because the single notes inside a fast strum can't be told apart reliably;
- elsewhere it is PICKED: a riff, a run, an arpeggio -- the notes themselves, placed where the hand already is.

A solo that passed melody_tab.py's lead check keeps the notes found there. All guitars of a recording share one stem, so two
playing at once are shown as one part. Nothing heavy is imported at module level."""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path

from .melody_tab import MAX_FRET, STRINGS, Note

LOWEST, HIGHEST = 40, 84                # MIDI E2..C6
LAST_FRET = 24                          # how high a note checked against published tabs may be written; one only heard stops at MAX_FRET
TOGETHER_SECONDS = 0.05                 # notes starting this close are one strike
STRIKE_HEIGHT = 0.5                     # summed note starts that make a strike
STRIKE_GAP = 0.08
STRIKE_RISE = 0.15                      # a strike stands out by this share of the loudest strikes within LOCAL_SECONDS: with
LOCAL_SECONDS = 3.0                     # less, noise between strums counted too (8 a second, off the beat; now 2-4, on it)
STRUM_SAMENESS = 0.865                  # how alike neighbouring strikes are (0..1): strumming hits the same notes again
                                        # (0.9 on Pinball Wizard), a riff or arpeggio moves on (0.7 My Girl, 0.845 Landslide)
SAMENESS_WINDOW = 6.0                   # seconds either side
MIN_STRETCH = 4.0                       # strummed or picked for less than this follows its surroundings
QUIET_SHARE = 0.08                      # of the guitar's loud level: below it no guitar is playing
MIN_GUITAR_SHARE = 0.5                  # of the loudest of piano/other: below it the stem holds that instrument's leak
OVERTONES = (12, 19, 24, 28, 31, 36)
MIN_STRENGTH = 0.4
LEAD_STRENGTH, LEAD_LOWEST = 0.5, 55    # a lead line over strumming: strong notes from G3 up ...
LEAD_NOTES, LEAD_PITCHES, LEAD_PAUSE = 4, 3, 1.0        # ... at least this many, this varied, this close together ...
LEAD_OWN_SHARE = 0.5                    # ... and mostly not the notes the strummed chord itself has
BASS_ON_GUITAR = 0.8                    # of a bass line's notes above a guitar's low E: a guitar played it
FEWEST_STRIKES = 20                     # fewer in a whole song are crumbs, not a guitar


@dataclass
class GuitarPart:
    notes: list[Note]                                   # every note heard, those inside strums too
    strums: list[float]                                 # when a strum is heard
    strummed: list[tuple[float, float]] = field(default_factory=list)
    rests: list[float] = field(default_factory=list)    # where no published version strums (published_tab.py)
    rhythm: list[tuple[float, float]] = field(default_factory=list)     # where the notes are the rhythm guitar's tab (song_tabs.py)
    picking: list[tuple[float, float]] = field(default_factory=list)    # where the notes are the chords picked, not a lead (by_ear.py)

    def picks(self, t: float) -> bool:
        return any(a - 1e-3 <= t < b - 1e-3 for a, b in self.picking)

    def to_json(self) -> dict:
        return {"notes": [[round(n.start, 3), round(n.end, 3), n.midi, round(n.strength, 3), *([list(n.place), *([n.how] if n.how else [])] if n.place else [])]
                          for n in self.notes],
                "strums": [round(s, 3) for s in self.strums],
                "strummed": [[round(a, 3), round(b, 3)] for a, b in self.strummed],
                **({"rests": [round(t, 3) for t in self.rests]} if self.rests else {}),
                **({"rhythm": [[round(a, 3), round(b, 3)] for a, b in self.rhythm]} if self.rhythm else {}),
                **({"picking": [[round(a, 3), round(b, 3)] for a, b in self.picking]} if self.picking else {})}

    @classmethod
    def from_json(cls, d: dict) -> "GuitarPart":
        return cls([Note(float(a), float(b), int(m), float(s), "lead", how=more[1] if len(more) > 1 else "",
                         place=tuple(more[0]) if more else None) for a, b, m, s, *more in d["notes"]],
                   [float(s) for s in d["strums"]], [(float(a), float(b)) for a, b in d["strummed"]],
                   [float(t) for t in d.get("rests", [])], [(float(a), float(b)) for a, b in d.get("rhythm", [])],
                   [(float(a), float(b)) for a, b in d.get("picking", [])])


def without_overtones(notes: list[Note]) -> list[Note]:
    """Drops a note that is a weaker overtone (an octave, a twelfth ...) of one struck with it."""
    kept = []
    for n in notes:
        under = [o for o in notes if o is not n and abs(o.start - n.start) <= TOGETHER_SECONDS and n.midi - o.midi in OVERTONES]
        if not any(o.strength > n.strength for o in under):
            kept.append(n)
    return kept


def join_repeats(notes: list[Note]) -> list[Note]:
    """A note heard as two pieces (the first shorter than any real one) is one note."""
    out: list[Note] = []
    last: dict[int, int] = {}
    for n in sorted(notes, key=lambda n: n.start):
        i = last.get(n.midi)
        if i is not None and n.start - out[i].end < 0.04 and out[i].end - out[i].start < 0.13:
            p = out[i]
            out[i] = Note(p.start, max(n.end, p.end), p.midi, max(p.strength, n.strength), p.part)
            continue
        last[n.midi] = len(out)
        out.append(n)
    return out


def find_strikes(times, onsets):
    """(when, how like the strike before it: 0..1) of every strike in Basic Pitch's note starts (frames x pitches)."""
    import numpy as np
    from scipy.signal import find_peaks

    if len(times) < 5:
        return []
    step = float(times[-1] - times[0]) / (len(times) - 1)
    total = np.convolve(onsets.sum(axis=1), np.ones(3) / 3, "same")
    near, every = round(LOCAL_SECONDS / step), max(1, round(0.5 / step))
    at = np.arange(0, len(total), every)
    loudest = np.interp(np.arange(len(total)), at, [np.percentile(total[max(0, i - near):i + near], 98) for i in at])
    peaks, found = find_peaks(total, height=STRIKE_HEIGHT, distance=max(1, round(STRIKE_GAP / step)), prominence=0)
    peaks = peaks[found["prominences"] > STRIKE_RISE * loudest[peaks]]
    if not len(peaks):
        return []
    struck = np.array([onsets[max(0, p - 3):p + 4].max(axis=0) for p in peaks])
    struck /= np.linalg.norm(struck, axis=1, keepdims=True)
    like = (struck[1:] * struck[:-1]).sum(axis=1)
    return [(float(times[p]), float(k)) for p, k in zip(peaks, [like[0] if len(like) else 0.0, *like])]


def strummed_stretches(strikes, end: float) -> list[tuple[float, float]]:
    """Where the guitar is strummed: around each moment the strikes sound alike."""
    import numpy as np

    if not strikes:
        return []
    at = np.array([s for s, _n in strikes])
    like = np.array([k for _s, k in strikes], float)
    grid = np.arange(0, max(end, at[-1]) + 0.5, 0.5)
    flags = []
    for t in grid:
        near = like[(at >= t - SAMENESS_WINDOW) & (at < t + SAMENESS_WINDOW)]
        flags.append(bool(len(near) >= 3 and np.median(near) >= STRUM_SAMENESS))
    runs = []
    for t, f in zip(grid, flags):
        if runs and runs[-1][2] == f:
            runs[-1][1] = t + 0.5
        else:
            runs.append([float(t), float(t) + 0.5, f])
    i = 0
    while len(runs) > 1 and i < len(runs):                       # a blink follows its surroundings
        if runs[i][1] - runs[i][0] < MIN_STRETCH:
            a = max(0, i - 1)
            b = min(len(runs), i + 2)
            runs[a:b] = [[runs[a][0], runs[b - 1][1], not runs[i][2]]]
            i = 0
        else:
            i += 1
    return [(a, b) for a, b, f in runs if f]


def find_part(notes: list[Note], strikes, playing, end: float) -> GuitarPart:
    """`playing(t)`: whether a guitar is really sounding there."""
    strummed = strummed_stretches([s for s in strikes if playing(s[0])], end)
    inside = lambda t: any(a <= t < b for a, b in strummed)     # noqa: E731
    heard = [n for n in join_repeats(without_overtones(notes))
             if n.strength >= MIN_STRENGTH and LOWEST <= n.midi <= HIGHEST and playing(n.start)]
    strums = [t for t, _n in strikes if inside(t) and playing(t)]
    if len(heard) + len(strums) < FEWEST_STRIKES:
        return GuitarPart([], [])
    return GuitarPart(heard, strums, strummed)


PICKED_STRENGTH = 0.5                   # in a stretch named as picked: a fainter note is the strumming under the picked line


def with_picked(part: GuitarPart, stretches) -> GuitarPart:
    """`part` with these stretches picked, whatever was heard: their clear notes stand instead of strums."""
    picked = lambda t: any(a <= t < b for a, b in stretches)    # noqa: E731
    strummed = list(part.strummed)
    for a, b in stretches:
        strummed = [(s, e) for x, y in strummed for s, e in ((x, min(y, a)), (max(x, b), y)) if e > s]
    return GuitarPart([n for n in part.notes if n.strength >= PICKED_STRENGTH or not picked(n.start)],
                      [t for t in part.strums if not picked(t)], strummed, part.rests)


# ---- on the neck

def _hands(midis: tuple[int, ...], open_strings: list[int]) -> list[tuple[tuple[int, int], ...]]:
    """Every way to hold these notes at once: one string each, within four frets."""
    top = MAX_FRET if max(midis) <= open_strings[0] + MAX_FRET else LAST_FRET
    places = [[(s, m - o) for s, o in enumerate(open_strings) if 0 <= m - o <= top] for m in midis]
    ways = []
    for way in product(*places):
        frets = [f for _s, f in way if f]
        if len({s for s, _f in way}) == len(way) and (not frets or max(frets) - min(frets) <= 4):
            ways.append(way)
    return ways


def place_picked(notes: list[Note], shape_at, capo: int = 0) -> list[tuple[Note, int, int]]:
    """(note, string, fret from the capo). `shape_at(t)`: the {(string, fret)} of the chord held then -- a picked chord
    note sits in its shape. Notes struck together get a string each; the hand moves as little as it can."""
    open_strings = [s + capo for s in STRINGS]
    strikes: list[list[Note]] = []
    for n in sorted(notes, key=lambda n: (n.start, n.midi)):
        if not open_strings[-1] <= n.midi <= open_strings[0] + (LAST_FRET if n.strength >= 1 else MAX_FRET):
            continue
        if strikes and n.start - strikes[-1][0].start <= TOGETHER_SECONDS:
            if all(o.midi != n.midi for o in strikes[-1]):
                strikes[-1].append(n)
        else:
            strikes.append([n])
    chosen: list[tuple[list[Note], list, list, list]] = []       # notes, ways, cost, back
    for group in strikes:
        sure = sum(n.strength >= 1 for n in group)               # checked against a published tab: the whole chord, not its four strongest
        group = sorted(group, key=lambda n: -n.strength)[:max(4, sure)]
        given = tuple((n.place[0], n.midi - n.place[2] - open_strings[n.place[0]]) if n.place else (-1, -1) for n in group)
        if min(f for _s, f in given) >= 0 and len({s for s, _f in given}) == len(group):
            ways = [given]                                       # where the published tabs have them
        else:
            ways = _hands(tuple(n.midi for n in group), open_strings)
        while not ways:                                          # can't be held: the weakest was another guitar's
            group = group[:-1]
            ways = _hands(tuple(n.midi for n in group), open_strings)
        shape = shape_at(group[0].start)
        own = [sum(0.12 * f + (0.0 if (s, f) in shape else 1.2) for s, f in way) for way in ways]
        hand = [min((f for _s, f in way if f), default=None) for way in ways]
        if not chosen:
            chosen.append((group, ways, own, [-1] * len(ways)))
            hands = hand
            continue
        before, cost, back = chosen[-1][2], [], []
        for w in range(len(ways)):
            steps = [before[p] + (0.0 if hand[w] is None or hands[p] is None else 0.7 * max(0, abs(hand[w] - hands[p]) - 2))
                     for p in range(len(before))]
            best = min(range(len(steps)), key=steps.__getitem__)
            cost.append(steps[best] + own[w])
            back.append(best)
        chosen.append((group, ways, cost, back))
        hands = hand
    out, k = [], None
    for group, ways, cost, back in reversed(chosen):
        k = min(range(len(cost)), key=cost.__getitem__) if k is None else k
        out += [(n, s, f) for n, (s, f) in zip(group, ways[k])]
        k = back[k]
    return sorted(out, key=lambda p: (p[0].start, p[1]))


def without_bass_line(part: GuitarPart, line) -> GuitarPart:
    """`part` without the bass player's notes, in a song whose bass line is played up in the guitar's own range (Red House:
    on the low strings of a guitar), so that both ended up in the guitar's stem. `line`: bass_part.BassNotes."""
    if not line or sum(b.midi >= LOWEST for b in line) < BASS_ON_GUITAR * len(line):
        return part
    starts = [b.start for b in line]

    def is_bass(n):
        near = line[max(0, bisect.bisect_right(starts, n.start + 0.12) - 3):bisect.bisect_right(starts, n.start + 0.12)]
        return any(b.midi == n.midi and n.start < b.end for b in near)

    return replace(part, notes=[n for n in part.notes if not is_bass(n)])


def lead_over_strums(notes: list[Note], strummed, chord_pitches) -> list[list[Note]]:
    """The runs of a lead guitar while another strums. `chord_pitches(t)`: the notes of the chord fingered then. Measured
    2026-12-29: Red House's solo against its published tab 12% -> 22%; none claimed in Pinball Wizard's or Wonderwall's strumming."""
    from .solo_line import best_line

    runs: list[list[Note]] = []
    for a, b in strummed:
        near = [n for n in notes if a <= n.start < b]
        in_chord = lambda n: n.midi in chord_pitches(n.start) and sum(          # noqa: E731
            abs(o.start - n.start) <= TOGETHER_SECONDS for o in near) >= 3      # struck with the rest of the chord
        for n in best_line([n for n in near if n.strength >= LEAD_STRENGTH and n.midi >= LEAD_LOWEST and not in_chord(n)]):
            if runs and a <= runs[-1][-1].start and n.start - runs[-1][-1].end < LEAD_PAUSE:
                runs[-1].append(n)
            else:
                runs.append([n])
    return [r for r in runs if len(r) >= LEAD_NOTES and len({n.midi for n in r}) >= LEAD_PITCHES
            and sum(n.midi not in chord_pitches(n.start) for n in r) >= LEAD_OWN_SHARE * len(r)]


# ---- as the play-along screen draws it

STACK_EVERY = 2.0                       # with no bars to go by, the strummed chord's frets are written out this often


@dataclass(frozen=True)
class Strum:
    start: float
    end: float                          # it is lit until then
    frets: tuple[tuple[int, int], ...]  # (string, fret), written out; () for a repeat, drawn as a tick
    span: tuple[int, int]               # its first and last string


def _rhythm_as_strums(part: GuitarPart) -> GuitarPart:
    """The rhythm guitar's tabbed chords as strums, so that an EASY version shows them in its capo's shapes; its single notes stay."""
    in_rhythm = lambda t: any(a - 1e-3 <= t < b - 1e-3 for a, b in part.rhythm)     # noqa: E731
    at: dict[float, int] = {}
    for n in part.notes:
        if in_rhythm(n.start):
            at[n.start] = at.get(n.start, 0) + 1
    chords = {t for t, count in at.items() if count >= 2}
    return replace(part, notes=[n for n in part.notes if n.start not in chords], strums=sorted({*part.strums, *chords}), rhythm=[])


def lay_out_guitar(part: GuitarPart, chord_track, bar_starts=(), capo: int = 0, solos=(), solo_notes=(), lead_capo: int | None = None):
    """(picked TabNotes, Strums) with frets counted from `capo`; `lead_capo`: where the picked notes' frets count from when that is not it
    (owner, 2027-01-01: on an EASY version "only the capo and chords shapes would change"); picked chords are the capo guitar's. `solos`: the breaks whose checked `solo_notes` (TabNotes)
    stand there instead. A strummed chord's frets are written at its first strum and at each bar; its other strums are
    ticks, so a fast rhythm stays readable. A lead line over the strumming is shown instead of it. Strummed with no known chord: the notes heard."""
    from .chord_theory import parse_chord_label
    from .play_screen import chord_spots
    from .tab_strip import TabNote

    lead_capo = capo if lead_capo is None else lead_capo
    if lead_capo != capo and part.rhythm:
        part = _rhythm_as_strums(part)
    events = [e for e in chord_track.events if e.end > e.start]
    starts = [e.start for e in events]

    def chord_at(t):
        i = bisect.bisect_right(starts, t + 0.06) - 1            # a strum a hair early belongs to the chord it starts
        return (i, events[i].label) if i >= 0 and events[i].end > t else (-1, "N")

    def spots(label):
        return tuple((s, f) for s, f in chord_spots(label) if f >= 0)

    def sure(n):                                                 # a faint note outside the chord is another instrument's
        if n.strength >= 0.5:
            return True
        label = chord_at(n.start)[1]
        return parse_chord_label(label) is not None and any((STRINGS[s] + f + capo - n.midi) % 12 == 0 for s, f in spots(label))

    in_solo = lambda t: any(a <= t < b for a, b in solos)        # noqa: E731
    in_strum = lambda t: any(a <= t < b for a, b in part.strummed) and bool(spots(chord_at(t)[1]))   # noqa: E731
    picked = [n for n in part.notes if not in_solo(n.start) and not in_strum(n.start) and sure(n)]
    lead = lead_over_strums(part.notes, part.strummed,
                            lambda t: {STRINGS[s] + f + capo for s, f in spots(chord_at(t)[1])})
    picked += [n for run in lead for n in run if not in_solo(n.start) and in_strum(n.start)]
    in_lead = lambda t: any(run[0].start - 0.05 <= t < run[-1].end for run in lead)      # noqa: E731
    notes, before = [], {}                                       # before: string -> when its last note started
    placed = []
    for own, group in ((capo, [n for n in picked if part.picks(n.start)]), (lead_capo, [n for n in picked if not part.picks(n.start)])):
        in_hand = lambda t, own=own: {(s, f + capo - own) for s, f in spots(chord_at(t)[1])}       # noqa: E731
        placed += [(n, s, f, own) for n, s, f in place_picked(group, in_hand, own)]
    for n, s, f, own in sorted(placed, key=lambda p: (p[0].start, p[1])):
        joined = n.how in ("slide", "legato") and s in before
        notes.append(TabNote(n.start, n.end, s, f, "lead", n.how, before[s]) if joined else TabNote(n.start, n.end, s, f, "lead"))
        before[s] = n.start
        bend = n.midi - STRINGS[s] - own - f                    # a bent note: the fret, then the curve up from it
        if bend > 0:
            top = n.start + min(0.2, (n.end - n.start) / 2)
            notes[-1] = replace(notes[-1], end=top)
            notes.append(TabNote(top, n.end, s, f, "lead", "bend", n.start, bend))
    notes += [n for n in solo_notes if in_solo(n.start)]

    strums, last = [], None
    at = [t for t in part.strums if not in_solo(t) and not in_lead(t) and spots(chord_at(t)[1])]
    for t, after in zip(at, at[1:] + [float("inf")]):
        i, label = chord_at(t)
        bar = bisect.bisect_right(bar_starts, t + 0.06) if len(bar_starts) else None
        held = spots(label)
        fresh = last is None or i != last[0] or (bar != last[1] if bar is not None else t - last[2] >= STACK_EVERY)
        if last is not None and i == last[0] and i >= 0 and (events[i].end - t < 0.35 or t - last[2] < 0.5):
            fresh = False                                        # just written, or the next chord is about to be: not both
            last = (i, bar, last[2])                             # nor on this bar's second strum, off its line
        span = (min(s for s, _f in held), max(s for s, _f in held))
        strums.append(Strum(t, min(after, t + 0.3), held if fresh else (), span))
        if fresh:
            last = (i, bar, t)
    return sorted(notes, key=lambda n: n.start), strums


# ---- listening

def listen_to_guitar(stems: Path) -> GuitarPart:
    """The guitar part from Demucs' 6-stem split in `stems`."""
    import tempfile

    import numpy as np
    import soundfile

    from .in_tune import cents_off, in_tune
    from .melody_tab import _basic_pitch_model

    def loudness(name):
        levels = []
        with soundfile.SoundFile(str(stems / f"{name}.wav")) as f:
            for block in f.blocks(f.samplerate // 4, always_2d=True):
                levels.append(float(np.sqrt((block.mean(axis=1) ** 2).mean())))
        return np.array(levels)

    guitar = loudness("guitar")
    if not len(guitar):
        return GuitarPart([], [])
    others = np.maximum(loudness("other"), loudness("piano"))
    model, predict = _basic_pitch_model()
    with tempfile.TemporaryDirectory(prefix=".in_tune_", dir=stems) as tmp:
        tuned = in_tune(stems / "guitar.wav", Path(tmp) / "guitar.wav", cents_off(stems / "guitar.wav"))
        heard, _midi, events = predict(str(tuned.wav), model, onset_threshold=0.5, frame_threshold=0.3,
                                       minimum_note_length=90, minimum_frequency=75, maximum_frequency=1400, melodia_trick=True)
    from basic_pitch.note_creation import model_frames_to_time

    loud = float(np.percentile(guitar, 95))

    def playing(t):
        i = min(int(t * 4), len(guitar) - 1)
        near = slice(max(0, i - 2), i + 3)
        level = guitar[near].mean()
        return bool(loud > 0 and level > QUIET_SHARE * loud and level > MIN_GUITAR_SHARE * others[near].mean())

    onsets = np.asarray(heard["onset"], dtype=float)
    strikes = [(t * tuned.slower, like) for t, like in
               find_strikes(model_frames_to_time(len(onsets)), onsets[:, LOWEST - 21:HIGHEST - 20])]
    notes = [tuned.back(Note(float(s), float(e), int(p), float(a), "lead")) for s, e, p, a, _bends in events]
    return find_part(notes, strikes, playing, len(guitar) / 4)
