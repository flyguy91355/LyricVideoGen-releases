"""The guitar and bass of a video from the owner's printed tabs, every note put on the song's own bars and checked against the record
(owner, 2027-01-01: "how you did these 2 songs are in my opnion, next level ... make sure this is part of the program").

The bass tab finds the place (published_tab.lay_on_bars: a bass line is the surest thing to hear); every other part of the same print has
the same bars, so it follows. The guitar row shows one guitar at a time: the lead wherever it plays, the rhythm guitar elsewhere."""
from __future__ import annotations

import bisect
import json
from dataclasses import dataclass, field
from pathlib import Path

from .bass_part import BassNote, BassPart
from .guitar_part import GuitarPart
from .melody_tab import Note
from .published_tab import NOTE_START, _sounds, lay_on_bars
from .tab_folder import SavedTabs
from .text_tabs import agreement

FITS = 0.12                     # lay_on_bars of the right song: 0.33 and 0.56 on the two songs checked by hand
GUITAR_FLOOR, BASS_FLOOR = 0.7, 0.6     # of all notes on the record; the songs checked by hand: 0.85-1.0 and 0.78
SECTION_BARS, SECTION_FLOOR, SECTION_NOTES = 8, 0.5, 12
BACKS = 0.4                     # of a part found in another published version: the right song 0.43-0.99, another song at most 0.04 (one power
                                # chord figure 0.41)
ALONE_FLOOR = 0.85              # on the record, for a part only the owner's print has
RING = 1.0                      # seconds a note is drawn when nothing follows it


@dataclass
class FromTabs:
    guitar: GuitarPart | None = None
    bass: BassPart | None = None
    bars: list[int | None] = field(default_factory=list)                # the song's bar (from 0) of each bar of the tab
    shares: dict[str, float] = field(default_factory=dict)              # of each part's notes, how many are on the record
    backed: dict[str, int] = field(default_factory=dict)                # by how many other published versions
    chords: list[tuple] = field(default_factory=list)                   # (time, lowest note, pitch classes, those with the bass's) of
                                                                        # every chord the guitars play
    said: list[str] = field(default_factory=list)
    problem: str = ""                                                   # why a video should not be made from this, or ""


def as_track(bars) -> list[str]:
    """tab_pdf's bars in published_tab's form."""
    return [" ".join(f"{o:g}:{','.join(str(n[0]) for n in notes)}" for o, notes in sorted(bar.items())) for bar in bars]


class Clock:
    """When a sixteenth of a song bar sounds."""

    def __init__(self, beats: list[tuple[float, int]]):
        self.beats = beats
        self.starts = [i for i, (_t, place) in enumerate(beats) if place == 1]

    def __call__(self, bar: int, sixteenth: float) -> float | None:
        if not 0 <= bar < len(self.starts):
            return None
        beat = self.starts[bar] + float(sixteenth) / 4
        i = int(beat)
        if i + 1 >= len(self.beats) or (bar + 1 < len(self.starts) and beat >= self.starts[bar + 1]):
            return None                                     # past the song's end, or past a bar the record has shorter
        a, b = self.beats[i][0], self.beats[i + 1][0]
        return a + (b - a) * (beat - i)


def guitar_by_bar(tracks: list[tuple[str, list]], count: int) -> list[tuple[str, dict]]:
    """(whose bar it is: "lead", "rhythm" or "", its notes) for each bar of the tab. `tracks`: (kind, tab_pdf bars), the leads first, then
    the others, the best first. A lone lead note in the middle of the rhythm does not take its bar: nobody stops playing for it."""
    def first(b, wanted):
        return next((bars[b] for kind, bars in tracks if (kind == "lead") == wanted and b < len(bars) and bars[b]), {})

    out = []
    for b in range(count):
        if len(first(b, True)) == 1 and first(b, False) and not any(0 <= k < count and first(k, True) for k in (b - 1, b + 1)):
            out.append(("rhythm", first(b, False)))
            continue
        out.append(next(((("lead" if kind == "lead" else "rhythm"), bars[b]) for kind, bars in tracks if b < len(bars) and bars[b]), ("", {})))
    return out


def _spans(times: list[tuple[float, bool]], end: float) -> list[tuple[float, float]]:
    """The stretches of (time, is it rhythm) that are rhythm."""
    out: list[tuple[float, float]] = []
    for i, (t, rhythm) in enumerate(times):
        after = times[i + 1][0] if i + 1 < len(times) else end
        if rhythm and out and abs(out[-1][1] - t) < 1e-6:
            out[-1] = (out[-1][0], after)
        elif rhythm:
            out.append((t, after))
    return out


def from_tabs(saved: SavedTabs, beats: list[tuple[float, int]], hear, starts, others=()) -> FromTabs:
    """`hear` and `starts`: published_tab's ears for the bass and for a guitar note starting at a time and pitch.
    `others`: tab_sites.TextVersions, the other published versions."""
    out = FromTabs(said=list(saved.skipped))
    bass = next((p for p in saved.parts if p.kind == "bass"), None)
    guitars = [p for p in saved.parts if p.kind != "bass"]
    missing = [name for name, there in (("the bass", bass), ("a guitar", guitars)) if not there]
    if missing:
        out.problem = f"the tabs folder has no printed tab of {' or '.join(missing)}"
        return out
    clock, bass_bars = Clock(beats), bass.tab.midi_bars(bass.tuning)
    out.bars, fit = lay_on_bars(as_track(bass_bars), beats, hear)
    if fit < FITS:
        out.problem = f"the bass tab does not fit this recording ({fit:.2f}; a right one is over {FITS})"
        return out
    uneven = [p.file.name for p in guitars if len(p.tab.bars) != len(bass_bars)]
    if uneven:
        out.problem = f"{', '.join(uneven)} and the bass tab have different numbers of bars"
        return out

    def timed(bars):
        """(time, tab bar, notes) of every strike that falls on the song."""
        got = []
        for b, (bar, at) in enumerate(zip(bars, out.bars)):
            for o, notes in sorted(bar.items()) if at is not None else ():
                t = clock(at, o)
                if t is not None:
                    got.append((t, b, notes))
        return got

    def share(strikes, heard):
        notes = [heard(t, n[0]) for t, _b, ns in strikes for n in ns]
        return sum(notes) / len(notes) if notes else 0.0

    on_guitar = lambda t, m: starts(t, m) >= NOTE_START                     # noqa: E731
    on_bass = lambda t, m: _sounds(hear(t)[0], m)                           # noqa: E731
    read = [(p.kind, p.tab.midi_bars(p.tuning)) for p in guitars]
    read.sort(key=lambda kb: (kb[0] != "lead", -share(timed(kb[1]), on_guitar)))
    chosen = guitar_by_bar(read, len(bass_bars))
    strikes = timed([bar for _kind, bar in chosen])
    if not strikes:
        out.problem = "the guitar tabs have no notes where this recording plays"
        return out
    notes = []
    for i, (t, _b, ns) in enumerate(strikes):
        end = min(t + RING, strikes[i + 1][0]) if i + 1 < len(strikes) else t + RING
        notes += [Note(t, end, m, 1.0, "lead", how=how, place=(s, f, up)) for m, s, f, up, how in ns]
    out.guitar = GuitarPart(notes, [], rhythm=_spans([(t, chosen[b][0] == "rhythm") for t, b, _ns in strikes], notes[-1].end))
    low = timed(bass_bars)
    low_times = [t for t, _b, _ns in low]

    def under(t):                                           # the bass note sounding under a chord
        i = bisect.bisect_right(low_times, t + 0.02) - 1
        return {low[i][2][0][0] % 12} if i >= 0 and t - low[i][0] < 2 else set()

    out.chords = sorted({(round(t, 3), min(n[0] for n in ns), tuple(sorted({n[0] % 12 for n in ns})),
                          tuple(sorted({n[0] % 12 for n in ns} | under(t))))
                         for _kind, bars in read for t, _b, ns in timed(bars) if len(ns) >= 2})
    times = [t for t, _b, _ns in low]
    out.bass = BassPart([BassNote(t, min(times[i + 1], t + 2.0) if i + 1 < len(low) else t + 0.5, ns[0][0],
                                   (ns[0][1], ns[0][0] - bass.tuning[ns[0][1]])) for i, (t, _b, ns) in enumerate(low)])

    weak = []
    for name, part, heard, floor in (("guitar", strikes, on_guitar, GUITAR_FLOOR), ("bass", low, on_bass, BASS_FLOOR)):
        out.shares[name] = share(part, heard)
        out.said.append(f"{name}: {out.shares[name]:.0%} of {sum(len(ns) for _t, _b, ns in part)} notes are on the record")
        lowest = [(b, min(n[0] for n in ns)) for _t, b, ns in part]
        backing = [(share_too, bars) for v in others for share_too, bars in [agreement(lowest, getattr(v, name))] if share_too >= BACKS]
        out.backed[name] = len(backing)
        out.said.append(f"{name}: {len(backing)} other published versions have it too"
                        + (f" ({', '.join(f'{x:.0%}' for x, _bars in sorted(backing, reverse=True))} of it)" if backing else ""))
        if not backing and out.shares[name] < ALONE_FLOOR:
            weak.append(f"no other published version of the {name} was found, and {out.shares[name]:.0%} of its notes on the record is too few "
                        "for one version alone")
        if out.shares[name] < floor:
            weak.append(f"only {out.shares[name]:.0%} of the {name} tab's notes are on the record")
        for first in range(0, len(bass_bars), SECTION_BARS):
            here = [x for x in part if first <= x[1] < first + SECTION_BARS]
            if sum(len(ns) for _t, _b, ns in here) >= SECTION_NOTES and share(here, heard) < SECTION_FLOOR:
                out.said.append(f"{name}, bars {first + 1}-{first + SECTION_BARS} of the tab: {share(here, heard):.0%}")
    out.problem = "; ".join(weak)
    return out


CHORDS_FLOOR, FEWEST_CHORDS = 0.75, 20      # of the tabbed chords, how many have their lowest note in the chord shown: 89% and 100% by hand
ON_STRIKE = 0.35                            # seconds a chord change may be off the strike of its chord and is moved onto it


def chords_on_tab(track, strikes: list[tuple[float, int]]):
    """(the chord track with each change on the tab's strike of that chord, how many of the tab's chords go with it or None for too few to
    tell). `strikes`: (time, lowest MIDI note) of every chord the guitars play."""
    from dataclasses import replace

    from .bass_part import _chord_notes
    from .chord_theory import parse_chord_label

    events, at = [e for e in track.events if e.end > e.start], sorted(strikes)
    times = [t for t, _m in at]
    for i in range(1, len(events)):
        parsed = parse_chord_label(events[i].label)
        if parsed is None or abs(events[i - 1].end - events[i].start) > 0.05:
            continue
        near = [t for t, m in at[bisect.bisect_left(times, events[i].start - ON_STRIKE):bisect.bisect_right(times, events[i].start + ON_STRIKE)]
                if m % 12 == parsed[0] % 12 and events[i - 1].start + 0.1 < t < events[i].end - 0.1]
        if near:
            t = min(near, key=lambda t: abs(t - events[i].start))
            events[i - 1], events[i] = replace(events[i - 1], end=t), replace(events[i], start=t)
    starts, good = [e.start for e in events], 0
    for t, m in at:
        i = bisect.bisect_right(starts, t + 0.06) - 1
        good += i >= 0 and m % 12 in _chord_notes(events[i].label)
    return replace(track, events=events), (good / len(at) if len(at) >= FEWEST_CHORDS else None)


def same_notes_same_chord(track, strikes: list[tuple[float, int, tuple[int, ...], tuple[int, ...]]]):
    """The chord track with a chord the tab contradicts named as the same notes are named elsewhere in the song (Eye of the Tiger's last chorus:
    Fm heard where the other choruses have Cm and Eb). `strikes`: (time, lowest MIDI note, the guitar's pitch classes, those with the
    bass's). The guitar contradicts a chord, the bass alone does not: it passes through other notes."""
    from collections import Counter
    from dataclasses import replace

    from .bass_part import _chord_notes

    events, at = [e for e in track.events if e.end > e.start], sorted(strikes)
    starts = [e.start for e in events]

    def shown(t):
        i = bisect.bisect_right(starts, t + 0.06) - 1
        return events[i] if i >= 0 and events[i].end > t else None

    fits = lambda e, low, notes: e is not None and low % 12 in _chord_notes(e.label) and set(notes) <= _chord_notes(e.label)   # noqa: E731
    names: dict[tuple[int, ...], Counter] = {}
    for t, low, _own, notes in at:
        if fits(shown(t), low, notes):
            names.setdefault(notes, Counter())[shown(t).label] += 1
    for k, (t, low, own, notes) in enumerate(at):
        e = shown(t)
        if e is None or fits(e, low, own) or not names.get(notes):
            continue
        label, votes = names[notes].most_common(1)[0]
        if votes < 2:
            continue
        end = min([e.end, *(x[0] for x in at[k + 1:] if x[3] != notes)][:2]) if k + 1 < len(at) else e.end
        i = events.index(e)
        t = max(t, e.start)
        pieces = [replace(e, end=t), replace(e, start=t, end=end, label=label), replace(e, start=end)]
        if pieces[0].duration < 0.1:                        # the change was a hair before the strike
            pieces[0:2] = [replace(pieces[1], start=e.start)]
        if pieces[-1].duration < 0.1:
            pieces[-2:] = [replace(pieces[-2], end=e.end)]
        if i and events[i - 1].label == pieces[0].label and abs(events[i - 1].end - pieces[0].start) < 0.05:
            i, pieces[0] = i - 1, replace(pieces[0], start=events[i - 1].start)
            events[i:i + 2] = pieces
        else:
            events[i:i + 1] = pieces
        starts = [x.start for x in events]
    joined = events[:1]
    for e in events[1:]:
        if e.label == joined[-1].label and abs(joined[-1].end - e.start) < 0.05:
            joined[-1] = replace(joined[-1], end=e.end)
        else:
            joined.append(e)
    return replace(track, events=joined)


# ---- a song's folder

REPORT_FILE = "song_tabs.json"          # what was read, how well it fits, and why a video should not be made from it
TABS_HOLD_PREFIX = "Tabs check:"        # a HeldBeforeVideo concern starting with this is a tabs hold
VERSION = 5


def _inputs(folder: Path | None, audio: Path) -> list:
    """What an answer was made from: this version of the reader, the recording and the files in the tabs folder."""
    files = sorted(folder.glob("*.pdf")) if folder is not None else []
    return [VERSION, audio.stat().st_size, [[f.name, f.stat().st_size] for f in files]]


def settle_from_tabs(work_dir: Path, audio_name: str, title: str, artist: str, client=None, *, root: Path | None = None) -> str:
    """Writes the song's guitar and bass parts from its saved tabs; returns why it should wait for the owner, or "". Read once: the same
    files and recording keep their answer."""
    import functools
    import tempfile

    from .band_parts import BASS_FILE, GUITAR_FILE, split_song
    from .band_parts import VERSION as PARTS_VERSION
    from .models import atomic_write_text, load_song
    from .published_tab import bass_ears, guitar_starts
    from .stems import stem_for
    from .tab_folder import find_folder, read_saved_tabs
    from .tab_sites import versions_for
    from .time_signature import song_time_for_render

    work_dir = Path(work_dir)
    audio, folder = work_dir / audio_name, find_folder(title, artist, root)
    made_from = _inputs(folder, audio)
    try:
        report = json.loads((work_dir / REPORT_FILE).read_text(encoding="utf-8"))
        if report["made_from"] == made_from:
            return _with_chords(work_dir, str(report["problem"]), report["chords"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:                                # settled by hand against several tabs (published_tab.py): it stays
        if "checked_with" in json.loads((work_dir / GUITAR_FILE).read_text(encoding="utf-8")) and not (work_dir / REPORT_FILE).exists():
            return ""
    except (OSError, ValueError):
        pass
    if folder is None:
        return f"there is no folder of printed tabs for {title} - {artist}"        # not written down: the folder may come any time
    saved = read_saved_tabs(title, artist, root)
    bars = song_time_for_render(work_dir, audio_name, client).bars
    if bars is None:
        return "the song's bar lines could not be found, so its tabs can't be lined up"
    hear, _chord_notes = bass_ears(stem_for(work_dir, audio, "no_vocals.wav"), load_song(work_dir / "lyrics_timed.json").chord_track)
    with tempfile.TemporaryDirectory(prefix=".song_tabs_", dir=work_dir) as tmp:
        starts = guitar_starts(split_song(audio, Path(tmp)) / "guitar.wav")
        found = from_tabs(saved, list(bars.beats), functools.lru_cache(maxsize=None)(hear), starts, versions_for(work_dir, title, artist))
    stat = audio.stat()
    for name, part, file in (("guitar", found.guitar, GUITAR_FILE), ("bass", found.bass, BASS_FILE)):
        if part is not None:                # a poor score too: still nearer the record than listening with no help
            atomic_write_text(work_dir / file, json.dumps({
                "made_from": [PARTS_VERSION, stat.st_size, stat.st_mtime_ns], "checked_with": [p.file.name for p in saved.parts],
                "share": round(found.shares.get(name, 0.0), 3), "part": part.to_json()}))
    atomic_write_text(work_dir / REPORT_FILE, json.dumps({
        "made_from": made_from, "problem": found.problem, "shares": found.shares, "backed": found.backed, "said": found.said, "bars": found.bars,
        "chords": found.chords}))
    print("\n".join(f"  {line}" for line in found.said))
    return _with_chords(work_dir, found.problem, found.chords)


def _with_chords(work_dir: Path, problem: str, chords) -> str:
    """Puts the song's chord changes on the tab's strikes (also after a Redo found the chords again); `problem`, and what is wrong with the chords."""
    from .models import load_song, save_song

    path = work_dir / "lyrics_timed.json"
    song = load_song(path)
    strikes = [(float(t), int(m), tuple(own), tuple(notes)) for t, m, own, notes in chords]
    track, share = chords_on_tab(same_notes_same_chord(song.chord_track, strikes), [(t, m) for t, m, *_notes in strikes])
    if track != song.chord_track:
        song.chord_track = track
        save_song(song, path)
    if share is not None:
        print(f"  chords: {share:.0%} of the {len(chords)} chords in the tabs go with the chords shown")
        if share < CHORDS_FLOOR:
            return "; ".join(filter(None, [problem, f"only {share:.0%} of the chords in its tabs go with the chords the app found"]))
    return problem
