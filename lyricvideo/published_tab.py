"""Published tabs -- several, never one -- checked note by note against the record (owner, 2026-12-29: "isnt that what your suppose
to do???", "1 published tab isnt enough and you know that").

Listening without help missed most of a part that is plainly on the record: Who'll Stop the Rain showed 9% of its lead guitar and a
third of its bass. Listening FOR each published note, at its own time and pitch, finds them: 84-100% of the lead's note starts are
there. Tabs are wrong too (that bass plays G and D where the tab says G and E), so where the two disagree the record decides.

So every version that can be found is laid on the song's own bars (`lay_on_bars`: tabs differ in length and lead-in) and they vote on
each note; one tab alone had every other bar of the riff backwards, four others and the record had it right.

A song's `published_tab.json`: {"tabs": [{"source": url, "guitar": [track, ...], "bass": track, "short": {bar: beats}}, ...]}, the lead guitar's track first; a track
is a list of bars, a bar "0:55 2:59 4:40,55": sixteenths from its start, then MIDI notes.
`python -m lyricvideo.published_tab <work folder>` checks them and rewrites guitar_part.json and bass_part.json; the notes it settles are
kept until the audio changes."""
from __future__ import annotations

import bisect
import functools
import json
from dataclasses import dataclass
from pathlib import Path

from .bass_part import BassNote, BassPart
from .guitar_part import GuitarPart
from .melody_tab import Note

TAB_FILE = "published_tab.json"
NOTE_START = 0.3                    # Basic Pitch's note start at the published time and pitch: published notes 0.6 (median), the
                                    # pitches a step away 0.18
SURE_BAR, POOR_BAR = 0.7, 0.5       # of a bar's notes heard: its few unheard ones are kept too; under it the bar is not on the record
REPEATS = 3                         # a bass figure comes this often before the record may correct it ...
CLEARLY, CLEAR_RISE = 5, 8          # ... with a note this much stronger (dB over the pitch and its overtones) that also starts there
FEWEST_TABS = 3                     # published versions with a part before it may be settled
CHORD, STRUMMING = 3, 5             # notes that make a strike a chord; chord strikes that make a bar strumming, not a lead part
LET_RING = 0.45                     # seconds a guitar note is drawn when nothing follows it


@dataclass(frozen=True)
class TabNote:
    time: float
    midi: int
    bar: int


def read_bars(bars: list[str], beats: list[tuple[float, int]], first: int = 0) -> list[TabNote]:
    """The published notes in the song's own time. `beats`: (time, place in its bar from 1)."""
    starts = [i for i, (_t, place) in enumerate(beats) if place == 1]
    out = []
    for n, bar in enumerate(bars):
        if not 0 <= n + first < len(starts):
            continue
        at = starts[n + first]
        for strike in bar.split():
            offset, notes = strike.split(":")
            beat = at + float(offset) / 4
            i = int(beat)
            if i + 1 >= len(beats):
                break
            t = beats[i][0] + (beats[i + 1][0] - beats[i][0]) * (beat - i)
            out += [TabNote(t, int(m), n) for m in notes.split(",")]
    return out


def lay_on_bars(bars: list[str], beats, hear) -> tuple[list[int | None], float]:
    """(which of the song's bars each bar of a published bass track is, how well it fits: 0.1-0.25 for a real one). In order; a bar
    of either side may be left out."""
    songs = sum(place == 1 for _t, place in beats)
    memo: dict[float, dict[int, float]] = {}

    def fit(bar, n):
        got = []
        for note in read_bars([bar], beats, n):
            level = memo.setdefault(round(note.time, 3), hear(note.time)[0])
            got.append((max(level.get(note.midi, 0), level.get(note.midi + 12, 0)) - sum(level.values()) / len(level)) / 25 - 0.3)
        return sum(got) / len(got) if got else 0.0

    best = [[0.0] * (songs + 1)] + [[-1e9] * (songs + 1) for _ in bars]
    way: dict[tuple[int, int], tuple[int, int, int | None]] = {}
    for i, bar in enumerate(bars, 1):
        for j in range(songs + 1):
            ways = [(best[i - 1][j] - 0.35, (i - 1, j, None))]
            if j:
                ways += [(best[i - 1][j - 1] + fit(bar, j - 1), (i - 1, j - 1, j - 1)),
                         (best[i][j - 1] - (0.35 if i < len(bars) else 0), (i, j - 1, None))]
            best[i][j], way[i, j] = max(ways, key=lambda w: w[0])
    i, j, out = len(bars), songs, [None] * len(bars)
    while i:
        before, j_before, at = way[i, j]
        if at is not None:
            out[i - 1] = at
        i, j = before, j_before
    return out, best[len(bars)][songs] / max(1, len(bars))


def move_short_bars(beats: list[tuple[float, int]], tabs: list[tuple[dict[int, int], list[int | None]]]) -> list[tuple[float, int]]:
    """`beats` with the song's short bars (a 2/4 in a 4/4 song) where the published versions have them. `tabs`: (its short bars {bar: beats},
    lay_on_bars' answer). As it was unless FEWEST_TABS versions, and more than half, agree on all of them and the beats still add up."""
    lengths: list[int] = []
    for _t, place in beats:
        if place == 1 or not lengths:
            lengths.append(0)
        lengths[-1] += 1
    if len(lengths) < 2:
        return beats
    usual, said = max(set(lengths), key=lengths.count), []
    for short, at in tabs:
        first = next(((i, b) for i, b in enumerate(at) if b is not None), None)
        if first is not None:
            said.append(tuple(sorted((i - first[0] + first[1], n) for i, n in short.items() if i >= first[0])))
    if len(said) < FEWEST_TABS:
        return beats
    agreed = max(said, key=said.count)
    new = [usual] * (len(lengths) - 1) + [lengths[-1]]              # the last one is cut off by the song's end
    if said.count(agreed) <= len(said) / 2 or any(not 0 <= b < len(new) - 1 for b, _n in agreed):
        return beats
    for b, n in agreed:
        new[b] = n
    if sum(new) != len(beats) or beats[0][1] != 1:
        return beats
    return [(t, place + 1) for (t, _p), place in zip(beats, (p for n in new for p in range(n)))]


def _strikes(bar: str) -> dict[int, tuple[int, ...]]:
    return {round(float(o)): tuple(sorted(int(m) for m in notes.split(","))) for o, notes in (s.split(":") for s in bar.split())}


def _on_song(track: list[str], at: list[int | None]) -> dict[int, dict[int, tuple[int, ...]]]:
    return {b: _strikes(bar) for bar, b in zip(track, at) if b is not None}


def _bar(strikes: dict[int, tuple[int, ...]]) -> str:
    return " ".join(f"{o}:{','.join(map(str, notes))}" for o, notes in sorted(strikes.items()))


def agreed_guitar(tabs: list[tuple[list[list[str]], list[int | None]]], songs: int, starts_at) -> list[str]:
    """The lead part the published versions agree on, by the song's bars. `tabs`: (tracks, lay_on_bars' answer); `starts_at(bar,
    sixteenth, midi)`: how strongly the record starts that note there, which settles a tie the bars before don't. Strumming is left to what is heard."""
    laid = [[_on_song(track, at) for track in tracks] for tracks, at in tabs]
    out, lone = [""] * songs, {}

    def sound(b, o, notes):
        return sum(starts_at(b, o, m) for m in notes) / len(notes)

    for b in range(songs):
        lead = [t[0][b] for t in laid if t and t[0].get(b) and sum(len(n) >= CHORD for n in t[0][b].values()) < STRUMMING]
        every = [[track.get(b, {}) for track in t] for t in laid]
        if len(lead) == 1:
            single = {o: n for o, n in lead[0].items() if len(n) < CHORD}
            chord = {m for t in every for track in t for n in track.values() if len(n) >= CHORD for m in n}
            heard = {(o, m): starts_at(b, o, m) >= NOTE_START for o, n in single.items() for m in n}
            if not heard or sum(heard.values()) < SURE_BAR * len(heard):
                continue
            own = [there for (_o, m), there in heard.items() if m not in chord]
            if own and all(own):                                # notes the strumming can't be mistaken for
                out[b] = _bar(single)
            else:
                lone[b] = single
            continue
        chosen = {}
        for o in {o for x in lead for o in x}:
            given = [x[o] for x in lead if o in x]
            if len(given) < len(lead) / 2:
                continue
            votes = {n: sum(any(track.get(o) == n for track in t) for t in every) for n in given}
            before = [_strikes(out[k]).get(o) for k in range(max(0, b - 4), b)]        # a tie: as the riff has gone so far
            n = max(votes, key=lambda n: (votes[n], before.count(n) >= 2, sound(b, o, n)))
            if votes[n] > len(lead) / 2 or sound(b, o, n) >= NOTE_START:
                chosen[o] = n
        if chosen:                                              # the other guitar's few chord hits around the lead's answer
            hits = []
            for tracks in every:
                rhythm = [{o: n for o, n in bar.items() if _is_strummed(n)} for bar in tracks]
                hits.append(max(rhythm, key=len) if rhythm else {})
            if all(len(x) <= STRUMMING for x in hits):
                for o in {o for x in hits for o in x} - set(chosen):
                    given = [x[o] for x in hits if o in x]
                    if len(given) > len(hits) / 2:
                        chosen[o] = max(given, key=lambda n: (given.count(n), -len(n)))
        out[b] = _bar(chosen)
    for b, single in sorted(lone.items()):                      # the figure of the bars before goes on (a fade-out only one wrote down)
        near = [_strikes(out[k]) for k in range(max(0, b - 4), b) if out[k]]
        if any(sum(x.get(o) == n for o, n in single.items()) >= SURE_BAR * len(single) for x in near):
            out[b] = _bar(single)
    return out


def _is_strummed(notes: tuple[int, ...]) -> bool:
    """A chord, or a power chord: a root and its fifth, either way up."""
    return len(notes) >= CHORD or (len(notes) == 2 and abs(notes[1] - notes[0]) in (5, 7))


def agreed_strums(tabs: list[tuple[list[list[str]], list[int | None]]], songs: int, heard) -> tuple[list[set[int] | None], set[tuple[int, int]]]:
    """(the sixteenths strummed in each of the song's bars, the (bar, sixteenth)s where no version strums); a bar is None where fewer than FEWEST_TABS versions have the bar. `heard(bar,
    sixteenth)`: the record has a strum there. More than half of the versions: a strum. Two or more, but no more than half: the record says."""
    laid = []
    for tracks, at in tabs:
        rhythm = max(tracks, key=lambda track: sum(_is_strummed(n) for bar in track for n in _strikes(bar).values()))
        laid.append(_on_song(rhythm, at))
    out: list[set[int] | None] = []
    rests: set[tuple[int, int]] = set()
    for b in range(songs):
        here = [{o for o, n in t[b].items() if _is_strummed(n)} for t in laid if b in t]
        if len(here) < FEWEST_TABS:
            out.append(None)
            continue
        votes = {o: sum(o in x for x in here) for x in here for o in x}
        out.append({o for o, v in votes.items() if v > len(here) / 2 or (v >= 2 and heard(b, o))})
        if votes:
            rests |= {(b, o) for o in range(16) if o not in votes}
    return out, rests


def strum_places(strums: list[float], beats) -> dict[tuple[int, int], float]:
    """(bar, sixteenth) -> when, for each strum heard."""
    downs = [i for i, (_t, place) in enumerate(beats) if place == 1]
    out = {}
    for t in strums:
        i = bisect.bisect_right(beats, (t + 1e-6, 99)) - 1
        if not 0 <= i < len(beats) - 1:
            continue
        slot = round((t - beats[i][0]) / (beats[i + 1][0] - beats[i][0]) * 4)
        i, slot = i + slot // 4, slot % 4
        b = bisect.bisect_right(downs, i) - 1
        if b >= 0:
            out[b, (i - downs[b]) * 4 + slot] = t
    return out


def checked_strums(part: GuitarPart, agreed: list[set[int] | None], rests: set[tuple[int, int]], beats) -> GuitarPart:
    """`part` with the agreed strums instead of the heard ones in every bar that has an answer."""
    places = strum_places(part.strums, beats)
    known = {b for b, slots in enumerate(agreed) if slots is not None}
    settled = {t for (b, _o), t in places.items() if b in known}
    strums = [t for t in part.strums if t not in settled]
    for b in known:
        for o in agreed[b]:
            on_grid = read_bars([f"{o}:0"], beats, b)
            if on_grid:
                strums.append(places.get((b, o), on_grid[0].time))
    silent = sorted(n.time for b, o in rests for n in read_bars([f"{o}:0"], beats, b))
    return GuitarPart(part.notes, sorted(strums), part.strummed, silent)


def agreed_bass(tabs: list[tuple[list[str], list[int | None]]], songs: int) -> tuple[list[str], dict[tuple[int, int], set[int]]]:
    """(the line most published versions play, by the song's bars; the pitch classes any of them gives at (bar, sixteenth))."""
    laid, out, given = [_on_song(track, at) for track, at in tabs], [], {}
    for b in range(songs):
        here = [t[b] for t in laid if t.get(b)]
        chosen = {}
        for o in {o for x in here for o in x}:
            notes = [x[o][0] for x in here if o in x]
            given[b, o] = {m % 12 for m in notes}
            if len(notes) >= len(here) / 2:
                top = max(sorted(given[b, o]), key=lambda c: sum(m % 12 == c for m in notes))
                same = [m for m in notes if m % 12 == top]
                chosen[o] = (max(sorted(set(same)), key=same.count),)
        out.append(_bar(chosen))
    return out, given


def _good_bars(notes, heard) -> dict[int, float]:
    bars: dict[int, list[bool]] = {}
    for n in notes:
        bars.setdefault(n.bar, []).append(heard(n))
    return {b: sum(v) / len(v) for b, v in bars.items()}


def checked_guitar(part: GuitarPart, notes: list[TabNote], starts, bar_seconds: float) -> GuitarPart:
    """`part` with the published notes the record has (`starts(t, midi)`: how strongly that note starts there) instead of what was
    heard without help. A bar mostly not on the record stays as heard."""
    share = _good_bars(notes, lambda n: starts(n.time, n.midi) >= NOTE_START)
    kept = [n for n in notes if share[n.bar] >= POOR_BAR and (share[n.bar] >= SURE_BAR or starts(n.time, n.midi) >= NOTE_START)]
    kept.sort(key=lambda n: (n.time, n.midi))
    spans: list[list[float]] = []
    for n in kept:
        if spans and n.time - spans[-1][1] < bar_seconds:
            spans[-1][1] = n.time
        else:
            spans.append([n.time, n.time])
    spans = [(a - 0.05, b + LET_RING) for a, b in spans]
    times = sorted({n.time for n in kept})

    def until(t):
        i = bisect.bisect_right(times, t)
        return min(t + LET_RING, times[i]) if i < len(times) else t + LET_RING

    inside = lambda t: any(a <= t < b for a, b in spans)        # noqa: E731
    strummed = list(part.strummed)
    for a, b in spans:
        strummed = [(s, e) for x, y in strummed for s, e in ((x, min(y, a)), (max(x, b), y)) if e > s]
    lead = [Note(n.time, until(n.time), n.midi, 1.0, "lead") for n in kept]
    return GuitarPart(sorted([n for n in part.notes if not inside(n.start)] + lead, key=lambda n: n.start),
                      [t for t in part.strums if not inside(t)], strummed, part.rests)


def checked_bass(part: BassPart, notes: list[TabNote], figures: list[str], hear, chord_notes) -> tuple[BassPart, int]:
    """(the bass line, how many published notes the record changed). `figures`: each published bar as written; `hear(t)`: ({midi: how
    strongly it sounds there}, {midi: how much it rises there}); `chord_notes(t)`: pitch classes. One moment can be drowned by a guitar,
    so a note is only changed when its figure, averaged over all its repeats, clearly plays another note of the chord."""
    from dataclasses import replace

    if not notes or sum(_sounds(hear(n.time)[0], n.midi) for n in notes) < POOR_BAR * len(notes):
        return part, 0                                          # another version of the song
    same: dict[tuple[str, int, int], list[TabNote]] = {}
    order: dict[int, int] = {}
    for n in notes:
        order[n.bar] = order.get(n.bar, -1) + 1
        same.setdefault((figures[n.bar], order[n.bar], n.midi), []).append(n)
    kept = []
    for (_figure, _place, midi), group in same.items():
        other = _what_it_plays(midi, group, hear, chord_notes) if len(group) >= REPEATS else midi
        kept += [replace(n, midi=other) for n in group]
    kept.sort(key=lambda n: n.time)
    changed = sum(n.midi != k.midi for n, k in zip(sorted(notes, key=lambda n: n.time), kept))
    line = [BassNote(n.time, min(after.time, n.time + 2.0), n.midi) for n, after in zip(kept, kept[1:])]
    line.append(BassNote(kept[-1].time, kept[-1].time + 0.5, kept[-1].midi))
    first, last = kept[0].time - 0.1, line[-1].end
    outside = lambda ns: [n for n in ns if n.start < first or n.start >= last]      # noqa: E731
    return BassPart(sorted(outside(part.notes) + line, key=lambda n: n.start), outside(part.faint)), changed


def _sounds(level: dict[int, float], midi: int) -> bool:
    """The note, or its octave, is among the three strongest low notes."""
    best = sorted(level, key=level.get, reverse=True)[:3]
    return midi in best or midi + 12 in best


def _what_it_plays(midi: int, group: list[TabNote], hear, chord_notes) -> int:
    heard = [hear(n.time) for n in group]
    level, rise = ({m: sum(h[k][m] for h in heard) / len(heard) for m in heard[0][k]} for k in (0, 1))
    if midi not in level or _sounds(level, midi) and rise[midi] >= CLEAR_RISE:
        return midi
    chord = set.intersection(*(chord_notes(n.time) for n in group))
    others = [m for m in level if m % 12 in chord and 28 <= m <= 45 and rise[m] >= CLEAR_RISE]
    best = max(others, key=level.get, default=midi)
    return best if level[best] >= level[midi] + CLEARLY and best % 12 != midi % 12 else midi


# ---- listening

def bass_ears(music: Path, chord_track):
    """(hear, chord_notes) for checked_bass, from the music without the voice."""
    import librosa
    import numpy as np
    import soundfile

    from .bass_part import _chord_notes

    y, rate = soundfile.read(str(music), always_2d=True, dtype="float32")
    y = librosa.resample(y.mean(axis=1), orig_sr=rate, target_sr=11025)
    low, count = 27, 60
    level = np.abs(librosa.vqt(y, sr=11025, hop_length=256, fmin=librosa.midi_to_hz(low), n_bins=count, gamma=6))
    level = np.clip(librosa.amplitude_to_db(level, ref=level.max()) + 60, 0, None)
    at = np.arange(level.shape[1]) * 256 / 11025

    def hear(t):
        i, j, a, b = np.searchsorted(at, [t + 0.02, t + 0.2, t - 0.12, t - 0.03])
        if i >= level.shape[1]:
            return dict.fromkeys(range(low + 1, low + 26), 0.0), dict.fromkeys(range(low + 1, low + 26), 0.0)
        now = level[:, i:max(j, i + 1)].mean(axis=1)
        before = level[:, a:max(b, a + 1)].mean(axis=1)
        whole = lambda s, z: float(s[z] + 0.8 * s[z + 12] + 0.4 * s[z + 19])        # noqa: E731
        return ({low + z: whole(now, z) for z in range(1, 26)}, {low + z: whole(now, z) - whole(before, z) for z in range(1, 26)})

    def chord_notes(t):
        return _chord_notes(next((e.label for e in chord_track.events if e.start - 0.08 <= t < e.end - 0.08), "N"))

    return hear, chord_notes


def guitar_starts(guitar_wav: Path):
    """`starts(t, midi)` for checked_guitar, from the separated guitar."""
    import numpy as np
    from basic_pitch.note_creation import model_frames_to_time

    from .melody_tab import _basic_pitch_model

    model, predict = _basic_pitch_model()
    onset = np.asarray(predict(str(guitar_wav), model)[0]["onset"], dtype=float)
    at = model_frames_to_time(len(onset))

    def starts(t, midi):
        i, j = np.searchsorted(at, [t - 0.09, t + 0.09])
        return float(onset[i:j, midi - 21].max()) if j > i and 21 <= midi <= 108 else 0.0

    return starts


def check_song(work_dir: Path, guitar_wav: Path | None = None) -> str:
    """Rewrites the song's guitar and bass parts from its published tab; what was found, in words."""
    import tempfile

    from .band_parts import BASS_FILE, GUITAR_FILE, split_song
    from .models import atomic_write_text, load_song
    from .pipeline import load_redo_inputs
    from .stems import stem_for

    work_dir = Path(work_dir)
    tab = json.loads((work_dir / TAB_FILE).read_text(encoding="utf-8"))
    beats = [(float(t), int(p)) for t, p in json.loads((work_dir / "time_signature.json").read_text(encoding="utf-8"))["bars"]["beats"]]
    downs = [t for t, p in beats if p == 1]
    bar_seconds, said = (downs[-1] - downs[0]) / max(1, len(downs) - 1), []
    stems = next((work_dir / "htdemucs").glob("*/no_vocals.wav"), None)
    if stems is None:                       # removed after the song's last video
        stems = stem_for(work_dir, load_redo_inputs(work_dir)[0], "no_vocals.wav")
    audio = next(p for p in work_dir.iterdir() if p.stem == stems.parent.name and p.suffix.lower() in (".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac"))

    def save(file, part, share):
        saved = json.loads((work_dir / file).read_text(encoding="utf-8"))
        atomic_write_text(work_dir / file, json.dumps({"made_from": saved["made_from"], "checked_with": tab["source"],
                                                       "share": round(share, 3), "part": part.to_json(),
                                                       "heard": saved.get("heard", saved["part"])}))        # a second check starts from it

    def heard_part(file):
        saved = json.loads((work_dir / file).read_text(encoding="utf-8"))
        return saved.get("heard", saved["part"])

    hear, chord_notes = bass_ears(stems, load_song(work_dir / "lyrics_timed.json").chord_track)
    hear = functools.lru_cache(maxsize=None)(hear)
    laid = [(t, *lay_on_bars(t["bass"], beats, hear)) for t in tab["tabs"]]
    moved = move_short_bars(beats, [({int(b): n for b, n in t["short"].items()}, at) for t, at, _fit in laid if "short" in t])
    if moved != beats:
        again = [(t, *lay_on_bars(t["bass"], moved, hear)) for t in tab["tabs"]]
        if sum(fit for *_x, fit in again) > sum(fit for *_x, fit in laid):              # the record says so too
            beats, laid = moved, again
            downs = [t for t, p in beats if p == 1]
            grid = json.loads((work_dir / "time_signature.json").read_text(encoding="utf-8"))
            grid["bars"]["beats"] = [[t, p] for t, p in beats]
            atomic_write_text(work_dir / "time_signature.json", json.dumps(grid))
            said.append("the short bars were moved to where the published versions have them: check the chord names between")
    said += [f"{t['source']}: fits {fit:.2f}" for t, _at, fit in laid]
    songs, tab["source"] = len(downs), [t["source"] for t, _at, _fit in laid]
    guitars = [(t["guitar"], at) for t, at, _fit in laid if t.get("guitar")]
    if len(guitars) >= FEWEST_TABS:
        part = GuitarPart.from_json(heard_part(GUITAR_FILE))
        with tempfile.TemporaryDirectory(prefix=".published_", dir=work_dir) as tmp:
            starts = guitar_starts(guitar_wav or split_song(audio, Path(tmp)) / "guitar.wav")

        def starts_at(b, o, m):
            at = read_bars([f"{o}:{m}"], beats, b)
            return starts(at[0].time, m) if at else 0.0

        notes = read_bars(agreed_guitar(guitars, songs, starts_at), beats)
        share = sum(starts(n.time, n.midi) >= NOTE_START for n in notes) / len(notes)
        places = strum_places(part.strums, beats)
        strums, rests = agreed_strums(guitars, songs, lambda b, o: (b, o) in places)
        part = checked_strums(part, strums, rests, beats)
        agreed = [(b, o) for b, slots in enumerate(strums) for o in slots or ()]
        save(GUITAR_FILE, checked_guitar(part, notes, starts, bar_seconds), share)
        said.append(f"guitar: {len(guitars)} tabs; {share:.0%} of the {len(notes)} notes they agree on are on the record")
        if agreed:
            said.append(f"strumming: {sum(p in places for p in agreed) / len(agreed):.0%} of the {len(agreed)} strums they agree on "
                        "are on the record")
    if len(laid) >= FEWEST_TABS:
        line, given = agreed_bass([(t["bass"], at) for t, at, _fit in laid], songs)
        notes = read_bars(line, beats)

        def could_be(t):                                        # the chord's notes, and any a published version has there
            b = max(0, bisect.bisect_right(downs, t + 0.05) - 1)
            end = downs[b + 1] if b + 1 < songs else downs[b] + bar_seconds
            return set(chord_notes(t)) | given.get((b, round((t - downs[b]) / (end - downs[b]) * 16)), set())

        part = BassPart.from_json(heard_part(BASS_FILE))
        share = sum(_sounds(hear(n.time)[0], n.midi) for n in notes) / len(notes)
        settled, changed = checked_bass(part, notes, line, hear, could_be)
        save(BASS_FILE, settled, share)
        said.append(f"bass: {len(laid)} tabs; {share:.0%} of the {len(notes)} notes they agree on are on the record; "
                    f"{changed} changed to what it plays")
    return "\n".join(said)


if __name__ == "__main__":
    import sys

    print(check_song(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None))
