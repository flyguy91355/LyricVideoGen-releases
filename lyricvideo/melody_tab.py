"""The melody tab strip's notes (owner, 2026-12-13: "a scrolling sheet ... that would show the notes of lead being
played ... maybe tab like" -- "lets do it from now on"; spec 2026-12-13-melody-tab-design.md).

While words are sung the strip shows the SINGER'S melody; in a stretch of LEAD_GAP seconds or more with no singing (an
intro, a solo) it shows the LEAD GUITAR. The singer is followed through every word (sung_melody.py); a break is shown
only when it passes the lead check. A failure only leaves that part empty: the video is always made.

This module holds the pure note logic (sections, one note at a time, the lead check, frets). Nothing heavy is
imported at module level: `import lyricvideo.gui` must not load Basic Pitch, onnxruntime, TensorFlow or librosa."""
from __future__ import annotations

import statistics
from pathlib import Path
from dataclasses import dataclass, replace

STRINGS = [64, 59, 55, 50, 45, 40]          # high e, B, G, D, A, low E (standard tuning), as MIDI note numbers
STRING_NAMES = ["e", "B", "G", "D", "A", "E"]
MAX_FRET = 15

LEAD_GAP = 4.0                     # seconds without singing that make a lead (guitar) section
SUNG_LEAD_IN = 0.15                # a sung stretch starts this long before its first word ...
SUNG_TAIL = 0.3                    # ... and lasts this long after its last

# The lead check, measured 2026-12-13 on 18 real breaks (spec, "Lead check"): 6 of 9 guitar solos shown, none of 9
# harmonica/sax/piano breaks. All must hold.
LEAD_MAX_STRUM_SHARE = 0.5         # share of notes starting together with 2+ others (within STRUM_WINDOW)
STRUM_WINDOW = 0.05
LEAD_MIN_TOP_TO_REST = 0.97        # top line's mean strength / the mean strength of the notes under it
LEAD_MIN_TOP_NOTES = 6
LEAD_RANGE_BELOW, LEAD_RANGE_ABOVE = 9, 12      # lead notes kept around the solo's median pitch


@dataclass(frozen=True)
class Note:
    start: float
    end: float
    midi: int
    strength: float
    part: str = "melody"           # "melody" (the singer) | "lead" (the lead guitar)
    how: str = ""                  # a solo's note not picked: "slide" | "bend" | "legato", from the note before
    place: tuple[int, int, int] | None = None      # where published tabs have it: string (0 = high e), fret, semitones it is bent up


@dataclass(frozen=True)
class Section:
    start: float
    end: float
    part: str                      # "melody" | "lead"


def song_sections(word_times: list[tuple[float, float]], song_end: float, lead_gap: float = LEAD_GAP) -> list[Section]:
    """The song cut into melody and lead sections from its sung words' (start, end) times. Sung stretches closer than
    lead_gap merge; every gap of lead_gap or more (before the first word and after the last too) is a lead section; a
    shorter gap at either end belongs to the singing next to it. A song with no words is one lead section."""
    sung: list[list[float]] = []
    for a, b in sorted(word_times):
        a, b = max(0.0, a - SUNG_LEAD_IN), b + SUNG_TAIL
        if sung and a - sung[-1][1] < lead_gap:
            sung[-1][1] = max(sung[-1][1], b)
        else:
            sung.append([a, b])
    if not sung:
        return [Section(0.0, song_end, "lead")] if song_end > 0 else []
    sections: list[Section] = []
    t = 0.0
    for a, b in sung:
        b = min(b, song_end)
        if a - t >= lead_gap:
            sections.append(Section(t, a, "lead"))
            start = a
        else:
            start = t
        sections.append(Section(start, b, "melody"))
        t = b
    if song_end - t >= lead_gap:
        sections.append(Section(t, song_end, "lead"))
    elif song_end > t:
        last = sections[-1]
        sections[-1] = Section(last.start, song_end, last.part)
    return sections


def strum_share(notes: list[Note]) -> float:
    """Share of the notes that start together with two or more others -- a strummed chord, not a lead line."""
    if not notes:
        return 1.0
    starts = sorted(n.start for n in notes)
    together = 0
    for s in starts:
        together += sum(1 for o in starts if abs(o - s) <= STRUM_WINDOW) >= 3
    return together / len(starts)


def _top_line_indexes(notes: list[Note]) -> list[int]:
    """Indexes (into start-sorted notes) of the highest note at each moment: a note starting under the current top
    note replaces it only when more than two semitones higher."""
    top: list[int] = []
    for i, n in enumerate(notes):
        if top:
            j = top[-1]
            if n.start < notes[j].end - 0.03:
                if n.midi > notes[j].midi + 2:
                    top.append(i)
                continue
        top.append(i)
    return top


def lead_section_passes(notes: list[Note], stem_rms: dict[str, float]) -> bool:
    """True when a break's separated-guitar notes look like a guitar solo (spec, "Lead check"): mostly single notes,
    a top line at least LEAD_MIN_TOP_TO_REST as strong as the notes under it, the guitar louder than the break's
    other/piano/vocals stems, and at least LEAD_MIN_TOP_NOTES top-line notes."""
    notes = sorted(notes, key=lambda n: n.start)
    top = _top_line_indexes(notes)
    if len(top) < LEAD_MIN_TOP_NOTES:
        return False
    if strum_share(notes) >= LEAD_MAX_STRUM_SHARE:
        return False
    guitar = stem_rms.get("guitar", 0.0)
    if guitar <= 0 or max(stem_rms.get(s, 0.0) for s in ("other", "piano", "vocals")) >= guitar:
        return False
    top_set = set(top)
    rest = [n.strength for i, n in enumerate(notes) if i not in top_set]
    if rest:
        top_mean = sum(notes[i].strength for i in top) / len(top)
        if top_mean / (sum(rest) / len(rest)) < LEAD_MIN_TOP_TO_REST:
            return False
    return True


def trim_to_lead_range(notes: list[Note]) -> list[Note]:
    """Drops lead notes far below or above the solo's own range (rhythm guitar showing through where the lead pauses,
    overtones): kept within LEAD_RANGE_BELOW under to LEAD_RANGE_ABOVE over the median pitch."""
    if not notes:
        return []
    middle = statistics.median(n.midi for n in notes)
    return [n for n in notes if middle - LEAD_RANGE_BELOW <= n.midi <= middle + LEAD_RANGE_ABOVE]


def place_on_neck(midis: list[int], capo: int = 0) -> list[tuple[int, int]]:
    """(string, fret) for each note -- string 0 is the high e, the fret counted from the capo (0 = the capo or the open
    string). Every playable spot within MAX_FRET is considered and the path with the least hand movement wins (dynamic
    programming), with a small preference for low frets; an open string is free only while the hand is near the nut. A
    note below the lowest string (or above the highest fret) is moved by octaves onto the neck."""
    open_strings = [s + capo for s in STRINGS]
    options: list[list[tuple[int, int]]] = []
    for p in midis:
        while p < open_strings[-1]:
            p += 12
        while p > open_strings[0] + MAX_FRET:
            p -= 12
        options.append([(s, p - o) for s, o in enumerate(open_strings) if 0 <= p - o <= MAX_FRET])
    if not options:
        return []
    cost = [[f * 0.25 for _s, f in options[0]]]
    back: list[list[int]] = [[-1] * len(options[0])]
    for i in range(1, len(options)):
        row, brow = [], []
        for s, f in options[i]:
            best, arg = None, -1
            for j, (ps, pf) in enumerate(options[i - 1]):
                near_nut = max(f, pf) <= 5
                jump = abs((f or pf) - (pf or f)) if near_nut else abs(f - pf)
                c = cost[-1][j] + jump + 0.3 * abs(s - ps) + (2.0 if jump > 4 else 0.0) + f * 0.25
                if best is None or c < best:
                    best, arg = c, j
            row.append(best)
            brow.append(arg)
        cost.append(row)
        back.append(brow)
    j = min(range(len(cost[-1])), key=cost[-1].__getitem__)
    path: list[tuple[int, int]] = []
    for i in range(len(options) - 1, -1, -1):
        path.append(options[i][j])
        j = back[i][j]
    return list(reversed(path))


# ---- a song's tab: found once, kept in the song folder ----

MELODY_TAB_FILE = "melody_tab.json"
MELODY_TAB_VERSION = 6   # 6: a record off concert pitch is heard in tune (12-29)
GUITAR_HZ = (150.0, 1400.0)        # a lead guitar lives above the low rhythm strings


@dataclass
class MelodyTab:
    sections: list[Section]
    notes: list[Note]                      # every note that passed its check, by start time
    lead_shown: int                        # breaks shown as LEAD GUITAR
    lead_empty: int                        # breaks left empty by the lead check

    def to_json(self) -> dict:
        return {
            "sections": [[round(s.start, 3), round(s.end, 3), s.part] for s in self.sections],
            "notes": [[round(n.start, 3), round(n.end, 3), n.midi, round(n.strength, 3), n.part, n.how] for n in self.notes],
            "lead_shown": self.lead_shown, "lead_empty": self.lead_empty,
        }

    @classmethod
    def from_json(cls, data: dict) -> "MelodyTab":
        return cls(
            sections=[Section(float(a), float(b), str(p)) for a, b, p in data["sections"]],
            notes=[Note(float(a), float(b), int(m), float(s), str(p), *map(str, how)) for a, b, m, s, p, *how in data["notes"]],
            lead_shown=int(data.get("lead_shown", 0)),
            lead_empty=int(data.get("lead_empty", 0)),
        )


def sung_word_times(lines) -> list[tuple[float, float]]:
    return [(w.start_time, w.end_time) for line in lines for w in line.words
            if w.start_time is not None and w.end_time is not None]


def build_melody_tab(lines, vocals_path: Path, audio_path: Path, tmp_parent: Path, *, song_end: float | None = None,
                     notes_in=None, listen=None, separate_breaks=None, hear_solo=None) -> MelodyTab:
    """Finds and checks the song's notes: the singer's melody through every sung word (sung_melody.follow_melody), and
    the lead guitar in each break that passes the lead check (solo_line.follow_solo). The heavy parts are parameters so tests can stand in for
    them; the defaults are Basic Pitch, pYIN and Demucs' 6-stem model."""
    import tempfile

    from . import solo_line
    from .in_tune import cents_off, in_tune
    from .sung_melody import follow_melody, voice_frames

    notes_in = notes_in or basic_pitch_notes
    listen = listen or voice_frames
    hear_solo = hear_solo or solo_line.hear_solo
    separate_breaks = separate_breaks or separate_breaks_with_demucs
    if song_end is None:
        import soundfile
        song_end = float(soundfile.info(str(vocals_path)).duration)
    sections = song_sections(sung_word_times(lines), song_end)

    notes: list[Note] = []
    if any(s.part == "melody" for s in sections):
        notes += [Note(*found, "melody") for found in follow_melody(lines, listen(vocals_path))]
    shown = empty = 0
    breaks = [s for s in sections if s.part == "lead"]
    if breaks:
        with tempfile.TemporaryDirectory(prefix=".melody_tab_", dir=tmp_parent) as tmp:
            music = Path(vocals_path).with_name("no_vocals.wav")             # the whole song says how it is tuned
            off = cents_off(music) if music.exists() else None
            for i, (section, guitar_wav, stem_rms) in enumerate(separate_breaks(audio_path, breaks, Path(tmp))):
                if off is None:
                    off = cents_off(guitar_wav) if Path(guitar_wav).exists() else 0.0
                tuned = in_tune(guitar_wav, Path(tmp) / f"in_tune_{i}.wav", off)
                guitar_wav = tuned.wav
                raw = [Note(n.start, n.end, n.midi, n.strength, "lead") for n in notes_in(guitar_wav, *GUITAR_HZ)]
                if lead_section_passes(raw, stem_rms):
                    solo = map(tuned.back, trim_to_lead_range(solo_line.follow_solo(raw, hear_solo(guitar_wav))))
                    notes += [replace(n, start=section.start + n.start, end=min(section.start + n.end, section.end))
                              for n in solo]
                    shown += 1
                else:
                    empty += 1
    notes.sort(key=lambda n: n.start)
    return MelodyTab(sections=sections, notes=notes, lead_shown=shown, lead_empty=empty)


def tab_fingerprint(vocals_path: Path, audio_path: Path, lines) -> dict:
    """What the saved tab was made from: a changed stem, audio copy or word timing makes it again. The stem counts by its size
    alone: it is removed after the video and made again from the same audio (stems.py)."""
    import hashlib

    words = ";".join(f"{a:.3f},{b:.3f}" for a, b in sung_word_times(lines))
    audio = Path(audio_path).stat()
    return {"version": MELODY_TAB_VERSION, "vocals": [Path(vocals_path).stat().st_size] if Path(vocals_path).exists() else None,
            "audio": [audio.st_size, audio.st_mtime_ns], "words": hashlib.sha1(words.encode()).hexdigest()}


def _made_from_the_same(saved: dict, now: dict) -> bool:
    """A tab saved before 2026-12-31 has the stem's time beside its size; a removed stem has nothing to compare."""
    if {**saved, "vocals": None} != {**now, "vocals": None}:
        return False
    return now["vocals"] is None or (saved.get("vocals") or [])[:1] == now["vocals"]


def melody_tab_for_render(work_dir: Path, lines, audio_name: str, *, build=None) -> MelodyTab | None:
    """The song's tab for its video, or None (with one warning) when it can't be had -- never raises: a problem here
    must never stop the video. An EASY CHORD version uses its song's stems and saved tab (models.original_song_dir).
    The tab is kept in the song folder (MELODY_TAB_FILE) and reused while its stems and word times are unchanged."""
    import json
    import sys

    from .models import atomic_write_text, original_song_dir
    from .stems import stem_for

    build = build or build_melody_tab
    try:
        song_dir = original_song_dir(Path(work_dir))
        vocals = song_dir / "htdemucs" / Path(audio_name).stem / "vocals.wav"
        audio = song_dir / audio_name
        if not audio.exists():
            audio = Path(work_dir) / audio_name
        if not audio.exists():
            print(f"WARNING: no melody tab for this video: {audio} is missing.", file=sys.stderr)
            return None
        fingerprint = tab_fingerprint(vocals, audio, lines)
        saved_path = song_dir / MELODY_TAB_FILE
        try:
            saved = json.loads(saved_path.read_text(encoding="utf-8"))
            if _made_from_the_same(saved["fingerprint"], fingerprint):
                return MelodyTab.from_json(saved["tab"])
        except FileNotFoundError:
            pass
        except Exception as e:             # a damaged file is simply made again
            print(f"NOTE: {saved_path} could not be read ({type(e).__name__}); finding the notes again.", file=sys.stderr)
        vocals = stem_for(song_dir, audio, "vocals.wav")
        fingerprint = tab_fingerprint(vocals, audio, lines)
        tab = build(lines, vocals, audio, song_dir)
        atomic_write_text(saved_path, json.dumps({"fingerprint": fingerprint, "tab": tab.to_json()}))
        return tab
    except Exception as e:
        print(f"WARNING: no melody tab for this video ({type(e).__name__}: {e}).", file=sys.stderr)
        return None


# ---- the real note finders (imported only when a video is made) ----

_BASIC_PITCH_MODEL = None


def _load_basic_pitch():
    """(Model, predict, ONNX model path). Basic Pitch warns at import that CoreML and TFLite -- formats this app never
    uses -- are not installed; in the owner's log that read like a broken install, so it is imported quietly."""
    import logging

    logging.disable(logging.WARNING)
    try:
        from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
        from basic_pitch.inference import Model, predict
    finally:
        logging.disable(logging.NOTSET)
    return Model, predict, build_icassp_2022_model_path(FilenameSuffix.onnx)


def _basic_pitch_model():
    global _BASIC_PITCH_MODEL
    Model, predict, model_path = _load_basic_pitch()
    if _BASIC_PITCH_MODEL is None:
        _BASIC_PITCH_MODEL = Model(model_path)
    return _BASIC_PITCH_MODEL, predict


def basic_pitch_frames(wav: Path):
    """(frame times, frames x 88 note strengths from A0, frames x 264 finer strengths, three bins a note)."""
    model, _predict = _basic_pitch_model()
    from basic_pitch.inference import run_inference
    from basic_pitch.note_creation import model_frames_to_time

    out = run_inference(str(wav), model)
    return model_frames_to_time(len(out["note"])), out["note"], out["contour"]


def basic_pitch_notes(wav: Path, lo_hz: float, hi_hz: float) -> list[Note]:
    """Every note Spotify's Basic Pitch (Apache-2.0) hears in `wav` between lo_hz and hi_hz, its ONNX model on the CPU,
    with the settings the owner's test clips used (2026-12-13)."""
    model, predict = _basic_pitch_model()
    _out, _midi, events = predict(
        str(wav), model, onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=90,
        minimum_frequency=lo_hz, maximum_frequency=hi_hz, melodia_trick=True,
    )
    return sorted((Note(float(s), float(e), int(p), float(a)) for s, e, p, a, _bends in events), key=lambda n: n.start)


def pyin_track(wav: Path):
    """(frame times, pitch in MIDI with NaN where nothing is voiced) from librosa's pYIN -- a different pitch method
    from Basic Pitch, the melody's other evidence."""
    import librosa
    import numpy as np

    y, sr = librosa.load(str(wav), sr=22050, mono=True)
    f0, voiced, _prob = librosa.pyin(y, fmin=70, fmax=900, sr=sr, frame_length=2048)
    midi = np.where(voiced & ~np.isnan(f0), librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)), np.nan)
    return librosa.times_like(f0, sr=sr), midi


def _rms(wav: Path) -> float:
    import numpy as np
    import soundfile

    y, _sr = soundfile.read(str(wav), always_2d=True)
    return float(np.sqrt(np.mean(y.mean(axis=1) ** 2))) if len(y) else 0.0


def separate_breaks_with_demucs(audio_path: Path, sections: list[Section], tmp_dir: Path):
    """Cuts each break out of the song (ffmpeg, exact paths) and splits them all in ONE Demucs run of its 6-stem model,
    which gives guitar and piano their own stems. Yields (section, guitar stem, {stem: RMS}) per break."""
    import subprocess
    import sys

    from .audio_decode import find_ffmpeg
    from .separate import _run_demucs, compute_device

    clips = []
    for i, s in enumerate(sections):
        clip = Path(tmp_dir) / f"break_{i:02d}.wav"
        subprocess.run([find_ffmpeg(), "-nostdin", "-v", "error", "-y", "-ss", f"{s.start:.3f}", "-to", f"{s.end:.3f}",
                        "-i", str(audio_path), "-ac", "2", "-ar", "44100", str(clip)], check=True)
        clips.append(clip)
    out = Path(tmp_dir) / "sep"
    device = compute_device()
    try:
        _run_demucs([sys.executable, "-m", "demucs", "-n", "htdemucs_6s", "-d", device, "-o", str(out), *map(str, clips)])
    except subprocess.CalledProcessError:
        if device == "cpu":
            raise
        print("The guitar separation failed on the GPU; trying again on the CPU.")
        _run_demucs([sys.executable, "-m", "demucs", "-n", "htdemucs_6s", "-d", "cpu", "-o", str(out), *map(str, clips)])
    results = []
    for s, clip in zip(sections, clips):
        stems = out / "htdemucs_6s" / clip.stem
        results.append((s, stems / "guitar.wav", {n: _rms(stems / f"{n}.wav") for n in ("guitar", "other", "piano", "vocals")}))
    return results


def tab_notes(tab: MelodyTab, capo: int = 0):
    """The tab's notes as the strip draws them: each part placed on the neck as one run (frets counted from `capo`). A
    note slid, bent or hammered to knows where it came from; a bent one keeps the fret the finger is on."""
    from .solo_line import place_solo
    from .tab_strip import TabNote

    placed = {}
    melody = [n for n in tab.notes if n.part == "melody"]
    for n, (string, fret) in zip(melody, place_on_neck([n.midi for n in melody], capo)):
        placed[id(n)] = TabNote(n.start, n.end, string, fret, "melody")
    before = None
    solo = [n for n in tab.notes if n.part == "lead"]
    for n, (string, fret) in zip(solo, place_solo(solo, capo)):
        note = TabNote(n.start, n.end, string, fret, "lead")
        if n.how and before is not None and before.string == string and before.fret != fret:
            bend = fret - before.fret if n.how == "bend" else 0
            note = replace(note, how=n.how, from_start=before.start, bend=bend, fret=before.fret if bend else fret)
        placed[id(n)] = before = note
    return [placed[id(n)] for n in tab.notes]
