"""What the guitar and the bass play through the whole song, for the play-along screen (spec 2026-12-25, part 3).

The guitar is heard in a Demucs split of the recording (its 6-stem model, about two minutes a song on the CPU); the bass in the
music without the voice the song folder already has (bass_part.py, half a minute). Each is only made when a video shows it, kept
in the song folder, and made again only for other audio or a newer way of listening. A problem here never stops the video:
that row is left out, with one warning."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .bass_part import BassPart, listen_to_bass
from .guitar_part import GuitarPart, listen_to_guitar, with_picked
from .stems import stem_for

GUITAR_FILE, BASS_FILE, PICKED_FILE = "guitar_part.json", "bass_part.json", "guitar_picked.json"
VERSION = 3                         # 3: a bass not tuned down is not heard an octave too low; 2: heard in tune (12-29)


def split_song(audio_path: Path, tmp: Path) -> Path:
    """The folder with the song's six stems, inside `tmp`. A Suno song comes with its own."""
    import subprocess

    from .audio_decode import find_ffmpeg
    from .separate import _run_demucs, compute_device
    from .suno_song import write_six

    if write_six(audio_path.parent, tmp / "suno"):
        return tmp / "suno"
    song = tmp / "song.wav"
    subprocess.run([find_ffmpeg(), "-nostdin", "-v", "error", "-y", "-i", str(audio_path), "-ac", "2", "-ar", "44100",
                    str(song)], check=True)
    device = compute_device()
    command = lambda d: [sys.executable, "-m", "demucs", "-n", "htdemucs_6s", "-d", d, "-o", str(tmp / "sep"), str(song)]  # noqa: E731
    try:
        _run_demucs(command(device))
    except subprocess.CalledProcessError:
        if device == "cpu":
            raise
        print("Splitting the guitar and bass out failed on the GPU; trying again on the CPU.")
        _run_demucs(command("cpu"))
    return tmp / "sep" / "htdemucs_6s" / "song"


def build_guitar(audio: Path) -> GuitarPart:
    import tempfile

    with tempfile.TemporaryDirectory(prefix=".guitar_part_", dir=audio.parent) as tmp:
        return listen_to_guitar(split_song(audio, Path(tmp)))


def build_bass(audio: Path) -> BassPart:
    import tempfile

    from .suno_song import write_part

    with tempfile.TemporaryDirectory(prefix=".bass_part_", dir=audio.parent) as tmp:
        if write_part(audio.parent, "bass", Path(tmp) / "bass.wav"):        # a Suno song's own bass: no guitar's low strings in it
            return listen_to_bass(Path(tmp) / "bass.wav")
    return listen_to_bass(stem_for(audio.parent, audio, "no_vocals.wav"))


def _part(name: str, kind, file: str, build, work_dir: Path, audio_name: str):
    """The saved part, or a new one; None when it could not be had. An EASY CHORD version uses its song's."""
    from .models import atomic_write_text, original_song_dir

    try:
        song_dir = original_song_dir(Path(work_dir))
        audio = song_dir / audio_name
        if not audio.exists():
            audio = Path(work_dir) / audio_name
        st = audio.stat()
        made_from, saved_path = [VERSION, st.st_size, st.st_mtime_ns], song_dir / file
        try:
            saved = json.loads(saved_path.read_text(encoding="utf-8"))
            if saved["made_from"] == made_from or ("checked_with" in saved and saved["made_from"][1:] == made_from[1:]):  # published_tab.py
                return kind.from_json(saved["part"])
        except FileNotFoundError:
            pass
        except Exception as e:                  # a damaged file is simply made again
            print(f"NOTE: {saved_path} could not be read ({type(e).__name__}); listening again.", file=sys.stderr)
        part = build(audio)
        atomic_write_text(saved_path, json.dumps({"made_from": made_from, "part": part.to_json()}))
        return part
    except Exception as e:
        print(f"WARNING: no {name} row for this video ({type(e).__name__}: {e}).", file=sys.stderr)
        return None


def guitar_part_for_render(work_dir: Path, audio_name: str, *, build=None) -> GuitarPart | None:
    part = _part("guitar", GuitarPart, GUITAR_FILE, build or build_guitar, work_dir, audio_name)
    stretches = picked_stretches(work_dir)
    return with_picked(part, stretches) if part is not None and stretches else part


def without_ears_solo(tab, work_dir: Path):
    """The melody tab without the lead guitar it heard unaided, once the song's guitar part was checked against published
    tabs: that part has the solo too, and the screen would show the unaided one over it."""
    from dataclasses import replace

    from .models import original_song_dir

    try:
        checked = "checked_with" in json.loads((original_song_dir(Path(work_dir)) / GUITAR_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        checked = False
    return replace(tab, notes=[n for n in tab.notes if n.part != "lead"]) if tab is not None and checked else tab


def picked_stretches(work_dir: Path) -> list[tuple[float, float]]:
    """The song's PICKED_FILE: [[start, end], ...] in seconds, where published guides say a riff is picked while another
    guitar strums. The two sound together, so the record alone can't tell (Who'll Stop the Rain's intro)."""
    from .models import original_song_dir

    path = original_song_dir(Path(work_dir)) / PICKED_FILE
    try:
        return [(float(a), float(b)) for a, b in json.loads(path.read_text(encoding="utf-8")) if b > a]
    except FileNotFoundError:
        return []
    except Exception as e:
        print(f"WARNING: {path} could not be read ({type(e).__name__}); the guitar is shown as heard.", file=sys.stderr)
        return []


def bass_part_for_render(work_dir: Path, audio_name: str, *, build=None) -> BassPart | None:
    return _part("bass", BassPart, BASS_FILE, build or build_bass, work_dir, audio_name)
