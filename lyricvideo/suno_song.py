"""A Suno song's own folder, `<song>/suno/`, and what the videos take from it (owner, 2027-01-01: "we get all the info").

Everything is fetched once, the day the owner picks the song, so that a stored song can become a video later without Suno:
suno.json (the song as Suno has it, and the plan it was made on), words.json, analysis.json, notes.json and stems/*.flac. No clean-up
removes them. A song without the folder is untouched by all of this."""
from __future__ import annotations

import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path

from .models import atomic_write_text, original_song_dir

FOLDER, INFO, WORDS, ANALYSIS, NOTES, STEMS = "suno", "suno.json", "words.json", "analysis.json", "notes.json", "stems"
VOICE = ("vocals", "backing_vocals")
SAME_TIME = 0.08                     # seconds: two listeners' notes of one pitch this near are the same note
MOST_WORDS = 0.95                    # of the lyrics' words that Suno's list must have for its times to be used
_AS_SIX = {"guitar": "guitar", "bass": "bass", "drums": "drums", "percussion": "drums", "keyboard": "piano",
           "vocals": "vocals", "backing_vocals": "vocals"}              # every other part is "other"
SIX = ("vocals", "drums", "bass", "guitar", "piano", "other")


def suno_dir(song_dir: Path) -> Path:
    return original_song_dir(Path(song_dir)) / FOLDER


def _read(song_dir: Path, name: str):
    try:
        return json.loads((suno_dir(song_dir) / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def info(song_dir: Path) -> dict:
    """What suno.json says; {} for a song that is not Suno's."""
    found = _read(song_dir, INFO)
    return found if isinstance(found, dict) else {}


def free_plan(song_dir: Path) -> bool:
    """Made on Suno's free plan: it may not earn money, so it is never uploaded."""
    return bool(info(song_dir).get("free_plan"))


# ---------------------------------------------------------------- fetching

def _ffmpeg(*args: str) -> None:
    from .audio_decode import find_ffmpeg
    subprocess.run([find_ffmpeg(), "-nostdin", "-v", "error", "-y", *args], check=True)


def _fetch(url: str, to: Path, http_client=None) -> None:
    """The WAV behind `url`, kept as FLAC (the same sound in half the space). Nothing half-written keeps the real name."""
    import httpx

    raw, flac = to.with_suffix(".download"), to.with_name(to.stem + ".part.flac")
    try:
        with (http_client or httpx).stream("GET", url, timeout=120, follow_redirects=True) as r:
            r.raise_for_status()
            with open(raw, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        _ffmpeg("-i", str(raw), "-c:a", "flac", str(flac))
        os.replace(flac, to)
    finally:
        raw.unlink(missing_ok=True)
        flac.unlink(missing_ok=True)


def fetch_song(clip_id: str, song_dir: Path, *, spend: bool, free: bool = False, say=print) -> None:
    """Splits, downloads and saves everything Suno has about the song. Takes up where an earlier try stopped; a part already here is
    not fetched, or paid for, again. `spend`: the owner agreed to the split's credits and one download."""
    from . import suno

    folder = Path(song_dir) / FOLDER
    stems = folder / STEMS
    stems.mkdir(parents=True, exist_ok=True)
    have = info(song_dir)
    if have.get("id") not in (None, clip_id):
        raise ValueError(f"{folder} already holds another Suno song")

    def save(name, data):
        atomic_write_text(folder / name, json.dumps(data, ensure_ascii=False))

    if not have:
        have = {"id": clip_id, "free_plan": free, "clip": suno.clip(clip_id)}
        save(INFO, have)
    if "parts" not in have:
        if not spend:
            raise suno.SunoUnavailable("The song has not been split into its parts yet")
        say("Suno is splitting the song into its parts...")
        have["parts"] = suno.split(clip_id)
        save(INFO, have)
    say("Downloading the song and its parts...")
    if not (stems / "song.flac").exists():
        _fetch(suno.download_url(clip_id, spend=spend), stems / "song.flac")

    def part(item):
        name, part_id = item
        if not (stems / f"{name}.flac").exists():
            _fetch(suno.download_url(part_id), stems / f"{name}.flac")

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(part, have["parts"].items()))
    say("Asking Suno for its notes, beats and word times...")
    seconds = float(((have.get("clip") or {}).get("metadata") or {}).get("duration") or 0)
    wanted = {WORDS: lambda: suno.words(clip_id), ANALYSIS: lambda: suno.analysis(clip_id),
              NOTES: lambda: {i: suno.notes(clip_id, i, seconds) for i in ("guitar", "bass")}}
    for name, get in wanted.items():
        if not (folder / name).exists():
            save(name, get())


def write_audio(song_dir: Path, to: Path, title: str, band: str) -> Path:
    """The song as the tagged MP3 the pipeline starts from."""
    part = to.with_name(to.stem + ".part.mp3")
    _ffmpeg("-i", str(Path(song_dir) / FOLDER / STEMS / "song.flac"), "-ar", "44100", "-b:a", "320k",
            "-metadata", f"title={title}", "-metadata", f"artist={band}", str(part))
    os.replace(part, to)
    return to


# ---------------------------------------------------------------- what the pipeline reads

def parts(song_dir: Path) -> dict[str, Path]:
    """{part: its file}, or {} unless every part Suno made is here."""
    names, folder = info(song_dir).get("parts") or {}, suno_dir(song_dir) / STEMS
    files = {name: folder / f"{name}.flac" for name in names}
    return files if "guitar" in files and "vocals" in files and all(f.is_file() for f in files.values()) else {}


def _mix(files: list[Path], to: Path) -> None:
    inputs = [x for f in files for x in ("-i", str(f))]
    _ffmpeg(*inputs, "-filter_complex", f"amix=inputs={len(files)}:normalize=0", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(to))


def write_voice_and_music(song_dir: Path, folder: Path) -> bool:
    """vocals.wav and no_vocals.wav from Suno's own parts, cleaner than taking the song apart again; False when there are none."""
    have = parts(song_dir)
    if not have:
        return False
    folder.mkdir(parents=True, exist_ok=True)
    for name, files in (("vocals.wav", [f for p, f in have.items() if p in VOICE]),
                        ("no_vocals.wav", [f for p, f in have.items() if p not in VOICE])):
        part = folder / f"part-{name}"
        _mix(files, part)
        os.replace(part, folder / name)
    return True


def write_part(song_dir: Path, name: str, to: Path) -> bool:
    """One of Suno's parts by itself as a WAV; False when there is none."""
    have = parts(song_dir)
    if name not in have:
        return False
    _mix([have[name]], to)
    return True


def write_six(song_dir: Path, folder: Path) -> bool:
    """The six files band_parts.split_song makes, from Suno's parts; False when there are none."""
    have = parts(song_dir)
    if not have:
        return False
    folder.mkdir(parents=True, exist_ok=True)
    for six in SIX:
        files = [f for p, f in have.items() if _AS_SIX.get(p, "other") == six]
        if files:
            _mix(files, folder / f"{six}.wav")
        else:
            _ffmpeg("-i", str(have["vocals"]), "-af", "volume=0", "-ac", "2", "-ar", "44100", str(folder / f"{six}.wav"))
    return True


def beats(song_dir: Path) -> dict | None:
    """Suno's beats and bar starts, in beat_grid's form."""
    found = _read(song_dir, ANALYSIS) or {}
    listed = [b for b in found.get("beats") or [] if isinstance(b, dict) and "time_s" in b]
    if len(listed) < 8:
        return None
    return {"beats": [float(b["time_s"]) for b in listed],
            "downbeats": [float(b["time_s"]) for b in listed if b.get("bar_position") == 1]}


def notes(song_dir: Path, instrument: str) -> list[tuple[float, float, int]]:
    found = (_read(song_dir, NOTES) or {}).get(instrument) or []
    return [(float(s), float(e), int(m)) for s, e, m, *_ in found]


def _bare(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower().replace("\u2019", "'"))


def _whole_words(pieces: list[dict]) -> list[tuple[str, float, float]]:
    """Suno gives words in pieces ("cre", "ase"); white space inside a piece is where a word starts."""
    out: list[list] = []
    for piece in pieces:
        text, start, end = str(piece.get("word") or ""), piece.get("start_s"), piece.get("end_s")
        if start is None or end is None or piece.get("success") is False:
            continue
        before, *after = re.split(r"\s+", text)
        if before and out and _bare(before):
            out[-1][0] += before
            if not any(_bare(a) for a in after):
                out[-1][2] = float(end)
        elif before and not out:
            out.append([before, float(start), float(end)])
        out += [[a, float(start), float(end)] for a in after if a]
    return [(w, s, e) for w, s, e in out if _bare(w)]


def word_times(song_dir: Path, lyrics: list[str]) -> list[tuple[float, float]] | None:
    """Suno's start and end for each word of `lyrics`; None unless it has nearly all of them. A word it lacks is put between its
    neighbours."""
    theirs = _whole_words(_read(song_dir, WORDS) or [])
    if not theirs or not lyrics:
        return None
    found: dict[int, tuple[float, float]] = {}
    for a, b, size in SequenceMatcher(None, [_bare(w) for w in lyrics], [_bare(w) for w, _s, _e in theirs], autojunk=False).get_matching_blocks():
        found.update({a + k: theirs[b + k][1:] for k in range(size)})
    if len(found) < MOST_WORDS * len(lyrics):
        return None
    times, i = [], 0
    while i < len(lyrics):
        if i in found:
            times.append(found[i])
            i += 1
            continue
        j = next((k for k in range(i, len(lyrics)) if k in found), len(lyrics))
        start = times[-1][1] if times else max(0.0, found[j][0] - 0.3 * (j - i))
        stop = max(start, found[j][0]) if j in found else start + 0.3 * (j - i)
        times += [(start + (stop - start) * k / (j - i), start + (stop - start) * (k + 1) / (j - i)) for k in range(j - i)]
        i = j
    return times


def heard_by_both(ours, theirs, same=lambda a, b: a == b, their_time: bool = False):
    """The notes of `ours` that Suno has too: the same pitch, as good as the same moment, each of Suno's used once. `their_time`: each at
    Suno's moment; strings struck together are heard hundredths apart, and two of them could land on one string ("52")."""
    left, out = sorted(theirs), []
    for n in sorted(ours, key=lambda n: n.start):
        near = [t for t in left if abs(t[0] - n.start) <= SAME_TIME and same(t[2], n.midi)]
        if near:
            match = min(near, key=lambda t: abs(t[0] - n.start))
            left.remove(match)
            out.append(replace(n, start=match[0], end=max(n.end, match[0] + 0.05)) if their_time else n)
    return out
