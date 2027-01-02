"""A song's chords, as accurately as the app can tell: four listens, its beats, and its published charts, weighed together.

Runs chord_listen, beat_grid, published_chords, chord_fit and chord_decide in order. The slow and paid answers are kept in
the song's folder (chord_listens.json, published_chords.json) and used again until the audio, the words or METHOD_VERSION
change; chord_evidence.json records what each chord on the screen rests on."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import re
from pathlib import Path

from .ai_generated import is_ai_generated
from . import suno_song
from .beat_grid import BeatGrid
from .blues_form import blues_choruses, in_blues_form
from .chord_decide import Decided, decide, settle_repeats, song_confidence
from .chord_fit import OFF_PITCH, TAIL_SECONDS, chord_closeness, copy_groups, fit_sections, music_chroma, one_key, recording_tuning
from .chord_gaps import _stem_bar_chroma, _stem_level_db, fill_no_chord_gaps
from .chord_listen import LISTEN_NAMES, raw_beats, raw_listens, to_listen
from .chord_theory import parse_chord_label
from .layout import _plausible_line_end
from .models import ChordEvent, ChordTrack, LyricLine, Song, atomic_write_text
from .published_chords import PublishedChords, PublishedSection, look_up_charts, website

log = logging.getLogger("playalongvideoproduction")

METHOD_VERSION = 1
MIN_LISTENS = 2
# Below this a song is held before its pictures are bought (pipeline._hold_for_chords). Red House, a third of it wrong, came
# through at 0.64 when this was 0.6 (owner, 2026-12-29: "make sure this mistake doesnt happen again.. this is costly"). Of the 30
# test songs, 0.64 to 0.94 sure, this stops two that were right: he listens to those.
CONFIDENCE_FLOOR = 0.7
FILLED_SUPPORT = 0.25       # a gap filled from the raw harmony: better than nothing, worth little as evidence


def _digest(*parts: bytes) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(hashlib.sha256(part).digest())
    return h.hexdigest()


def _saved(path: Path, key: str) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and data.get("made_from") == key else None
    except (OSError, ValueError):
        return None


def _save(path: Path, key: str, data: dict) -> None:
    atomic_write_text(path, json.dumps({"made_from": key, **data}, indent=1))


def _song_seconds(stem: Path) -> float:
    import soundfile
    return float(soundfile.info(str(stem)).duration)


def _librosa_bpm(stem: Path) -> float:
    import librosa
    import numpy as np
    from .audio_decode import decode_audio
    from .detect_chords import HOP, SR, _fold_tempo
    try:
        tempo, _beats = librosa.beat.beat_track(y=decode_audio(stem, SR), sr=SR, hop_length=HOP, units="frames")
        return round(_fold_tempo(float(np.atleast_1d(tempo)[0])), 1)
    except Exception:
        return 0.0


def _heard(work_dir: Path, mix: Path, stem: Path) -> tuple[dict[str, list], BeatGrid | None]:
    path, key = work_dir / "chord_listens.json", f"{METHOD_VERSION}:{_digest(mix.read_bytes(), stem.read_bytes())}"
    saved = _saved(path, key)
    try:
        if saved is not None:
            return {n: saved["listens"][n] for n in LISTEN_NAMES}, BeatGrid.from_json(saved["beats"])
    except (KeyError, TypeError, ValueError):
        pass
    listens, beats = raw_listens(mix, stem), suno_song.beats(work_dir) or raw_beats(mix)
    if len(listens) == len(LISTEN_NAMES) and beats:      # a run with something missing is not kept, so the next one retries
        _save(path, key, {"listens": listens, "beats": beats})
    return listens, BeatGrid.from_json(beats) if beats else None


def _published(work_dir: Path, song: Song, client) -> list[PublishedChords]:
    if client is None or is_ai_generated(work_dir):       # nobody has published a chart of our own AI song
        return []
    try:
        info = json.loads((work_dir / "song_info.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}
    title, artist = str(info.get("title") or song.title), str(info.get("artist") or "")
    lines = [line.text for line in song.lines]
    path = work_dir / "published_chords.json"
    key = f"{METHOD_VERSION}:{_digest(title.encode(), artist.encode(), chr(10).join(lines).encode())}"
    saved = _saved(path, key)
    try:
        if saved is not None:
            return [PublishedChords([PublishedSection(**s) for s in c["sections"]], c["source"], c["capo"], c["notes"])
                    for c in saved["charts"]]
    except (KeyError, TypeError):
        pass
    charts = look_up_charts(client, title, artist, lines)
    if charts:
        _save(path, key, {"charts": [dataclasses.asdict(c) for c in charts]})
    return charts


def _line_times(lines: list[LyricLine]) -> list[tuple[float | None, float | None]]:
    times = []
    for line in lines:
        starts = [w.start_time for w in line.words if w.start_time is not None]
        end = _plausible_line_end(line)         # not the raw end: one word can be timed far too long
        times.append((min(starts), end) if starts and end is not None else (None, None))
    return times


def repeated_sections(lines: list[LyricLine]) -> list[list[tuple[float, float]]]:
    """The (start, end) times of every run of two or more lines sung three times or more, longest runs first."""
    words = [" ".join(re.findall(r"[^\W_]+", line.text.lower())) for line in lines]
    times, used, found = _line_times(lines), set(), []
    for length in range(len(lines) // 3, 1, -1):
        places: dict[tuple, list[int]] = {}
        for i in range(len(lines) - length + 1):
            block = range(i, i + length)
            run = tuple(words[i:i + length])
            if used & set(block) or not all(run) or any(times[j][0] is None for j in block):
                continue
            starts = places.setdefault(run, [])
            if not starts or i >= starts[-1] + length:
                starts.append(i)
        for starts in places.values():
            starts = [i for i in starts if not used & set(range(i, i + length))]
            if len(starts) < 3:
                continue
            spans = []
            for i in starts:
                used |= set(range(i, i + length))
                end = times[i + length - 1][1] + TAIL_SECONDS
                after = next((a for a, _b in times[i + length:] if a is not None), None)
                spans.append((times[i][0], end if after is None else min(end, after)))
            found.append(spans)
    return found


def _simple_seventh(label: str) -> str:
    """"Am7/G" -> "Am/G", for an owner who has sevenths off."""
    parsed = parse_chord_label(label)
    if parsed is None or parsed[1] not in ("7", "min7", "maj7"):
        return label
    chord, slash, bass = label.partition("/")
    return chord.removesuffix({"7": "7", "min7": "7", "maj7": "maj7"}[parsed[1]]) + slash + bass


def _fill_gaps(decided: list[Decided], stem: Path, bpm: float, min_seconds: float) -> list[Decided]:
    """N over audible music read from the raw harmony as a power chord (chord_gaps); silence stays N."""
    track = ChordTrack([ChordEvent(d.start, d.end, d.label) for d in decided], bpm=bpm)
    if not any(e.label == "N" for e in track.events):
        return decided
    filled, seconds = fill_no_chord_gaps(
        track, level_db=_stem_level_db(stem), full_mix_events=lambda: [], bar_chroma=_stem_bar_chroma(stem),
        min_chord_seconds=min_seconds,
    )
    if not seconds:
        return decided
    out = []
    for e in filled.events:
        same = [d for d in decided if d.label == e.label and min(d.end, e.end) > max(d.start, e.start)]
        known = sum(min(d.end, e.end) - max(d.start, e.start) for d in same)
        support = (sum(d.support * (min(d.end, e.end) - max(d.start, e.start)) for d in same)
                   + FILLED_SUPPORT * max(0.0, e.duration - known)) / max(e.duration, 1e-6)
        out.append(Decided(e.start, e.end, e.label, support, same[0].source if known >= e.duration / 2 else "filled"))
    return out


def accurate_chord_track(work_dir: Path, mix: Path, stem: Path, song: Song, client, settings) -> tuple[ChordTrack, float] | None:
    """(the chords, spelled with sharps and with no key yet, and how well supported they are, 0 to 1); None when fewer than
    two listens worked, and the caller uses the old single listen instead."""
    work_dir, mix, stem = Path(work_dir), Path(mix), Path(stem)
    raw, grid = _heard(work_dir, mix, stem)
    if len(raw) < MIN_LISTENS:
        log.warning("Chords: only %d of %d listens worked; not enough to weigh against each other.", len(raw), len(LISTEN_NAMES))
        return None
    listens = {name: to_listen(rows, settings.include_seventh_chords) for name, rows in raw.items()}
    published = _published(work_dir, song, client)
    charts, used, closeness, tuning = [], [], None, 0.0
    if published:
        chroma, fps = music_chroma(stem)
        tuning = recording_tuning(stem)
        if abs(tuning) < OFF_PITCH:         # between two keys the harmony cannot say which name is nearer
            closeness = chord_closeness(chroma, fps)
        times = _line_times(song.lines)
        for chart in published:
            fitted = fit_sections(chroma, fps, chart.sections, times, grid, tuning)
            if not fitted:
                continue
            if not settings.include_seventh_chords:
                for section in fitted:
                    section.events = [ChordEvent(e.start, e.end, _simple_seventh(e.label)) for e in section.events]
            charts.append(fitted)
            used.append(chart)
        # One vote per website: of two versions on the same site, the one that fits more of this recording.
        best: dict[str, int] = {}
        for i, chart in enumerate(used):
            covers = [sum(s.end - s.start for s in fitted) for fitted in charts]
            if covers[i] > covers[best.setdefault(website(chart.source), i)]:
                best[website(chart.source)] = i
        charts, used = [charts[i] for i in sorted(best.values())], [used[i] for i in sorted(best.values())]
        log.info("Chords: %d of %d published charts fit the recording.", len(charts), len(published))
    copies = copy_groups([chart.sections for chart in used])
    charts, listens = one_key(charts, copies, listens, tuning)
    decided = decide(listens, charts, grid, _song_seconds(stem), settings.min_chord_seconds, closeness, copies)
    decided = in_blues_form(decided, blues_choruses(listens, _song_seconds(stem)))
    decided = settle_repeats(decided, repeated_sections(song.lines))
    bpm = round(grid.bpm, 1) if grid is not None and grid.steady else _librosa_bpm(stem)
    decided = _fill_gaps(decided, stem, bpm, settings.min_chord_seconds)
    confidence = song_confidence(decided)
    atomic_write_text(work_dir / "chord_evidence.json", json.dumps({
        "method": METHOD_VERSION, "confidence": round(confidence, 3), "listens": sorted(raw),
        "charts_found": len(published),
        "charts": [{"source": c.source, "copy_group": g, "sections_used": len(f), "sections": len(c.sections), "shift": f[0].shift}
                   for c, f, g in zip(used, charts, copies)],
        "pieces": [{"start": round(d.start, 2), "end": round(d.end, 2), "label": d.label, "support": round(d.support, 2),
                    "source": d.source} for d in decided],
    }, indent=1))
    return ChordTrack([ChordEvent(d.start, d.end, d.label) for d in decided], key="", bpm=bpm), confidence
