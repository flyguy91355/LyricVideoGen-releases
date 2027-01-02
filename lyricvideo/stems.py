"""The voice and the music of a song (Demucs' vocals.wav / no_vocals.wav, about 100 MB a song): made again whenever something needs
them, removed once the song's videos are finished (owner, 2026-12-31: "there should be a cleanup after every song").

Everything that reads a stem asks stem_for() for it, so a song whose stems were removed never loses a row of its video."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .models import VERSION_DIRS, original_song_dir

STEMS = ("no_vocals.wav", "vocals.wav")
# Not .mp4: the finished video can carry the recording's name.
AUDIO_SUFFIXES = (".mp3", ".m4a", ".flac", ".wav", ".ogg", ".opus", ".aac", ".wma")
LEFTOVERS = ("*.rendering", "*.rendering-audio.m4a", ".stems_*", ".melody_tab_*", ".guitar_part_*", ".bass_part_*", ".published_*")
LEFTOVER_AGE = 24 * 3600                # seconds: a file of a render still running is younger


def stem_for(song_dir: Path, audio: Path, name: str) -> Path:
    """The song's `name` stem ("vocals.wav" / "no_vocals.wav"); both are made again when it is missing. Raises when they can't be."""
    song_dir, audio = Path(song_dir), Path(audio)
    folder = song_dir / "htdemucs" / audio.stem
    if (folder / name).exists():
        return folder / name
    if not audio.is_file():
        raise FileNotFoundError(f"{folder / name} is missing, and so is the audio to make it from ({audio})")
    print(f"The voice and music of {song_dir.name} were removed after its last video; separating them again...")
    _separate(song_dir, audio, folder)
    return folder / name


def _separate(song_dir: Path, audio: Path, folder: Path) -> None:
    """Into a temporary folder first: a run that is cut off must not leave half a song that looks complete."""
    from .separate import SeparationError, separate_vocals
    from .suno_song import write_voice_and_music

    if write_voice_and_music(song_dir, folder):
        return
    info = song_dir / "song_info.json"
    try:
        seconds = float(json.loads(info.read_text(encoding="utf-8"))["duration"])
    except (OSError, ValueError, KeyError, TypeError):
        seconds = None
    with tempfile.TemporaryDirectory(prefix=".stems_", dir=song_dir) as tmp:
        made = Path(tmp) / "htdemucs" / audio.stem
        try:
            separate_vocals(audio, Path(tmp), expected_seconds=seconds)
        except SeparationError:
            from .pipeline import _stems_are_complete

            if not _stems_are_complete(made / "vocals.wav", made / "no_vocals.wav", audio, info, seconds):
                raise                           # else only song_info.json's length was wrong
        folder.mkdir(parents=True, exist_ok=True)
        for name in STEMS:
            os.replace(made / name, folder / name)


def has_stems(song_dir: Path) -> bool:
    return any(Path(song_dir).glob("htdemucs/*/*.wav"))


@contextmanager
def only_borrowed(work_dir: Path):
    """Stems that had to be made again inside the block are removed after it; ones that were there stay (the song's own run, or
    a song still waiting for its video, needs them). An error keeps them for the next try. Only while holding pipeline's
    one-video-at-a-time lock: another run of the same song could be using them."""
    song_dir = original_song_dir(Path(work_dir))
    had = has_stems(song_dir)
    yield
    if not had:
        clean_up_after_song(song_dir)


def clean_up_after_song(song_dir: Path) -> None:
    """Removes the stems, each only while the audio to make it again is in the folder, and what stopped renders left behind.
    Never raises: the video is finished."""
    try:
        freed = _remove_stems(Path(song_dir)) + _remove_leftovers(Path(song_dir))
        if freed >= 1e6:
            print(f"Cleaned up after {Path(song_dir).name}: {freed / 1e6:.0f} MB freed.")
    except Exception as e:
        print(f"WARNING: could not clean up after {Path(song_dir).name} ({type(e).__name__}: {e})", file=sys.stderr)


def _remove_stems(song_dir: Path) -> int:
    freed = 0
    recordings = {p.stem for p in song_dir.iterdir()
                  if p.suffix.lower() in AUDIO_SUFFIXES and p.is_file() and p.stat().st_size > 0}
    root = song_dir / "htdemucs"
    if root.is_symlink() or not root.is_dir():
        return 0
    for folder in list(root.iterdir()):
        if folder.is_symlink() or not folder.is_dir() or folder.name not in recordings:
            continue
        for name in STEMS:
            if (folder / name).is_file():
                freed += (folder / name).stat().st_size
                (folder / name).unlink()
        _remove_if_empty(folder)
    _remove_if_empty(root)
    return freed


def _remove_if_empty(folder: Path) -> None:
    if not any(folder.iterdir()):
        folder.rmdir()


def _remove_leftovers(song_dir: Path) -> int:
    freed, before = 0, time.time() - LEFTOVER_AGE
    for folder in (song_dir, *(song_dir / name for name in VERSION_DIRS)):
        for path in [p for pattern in LEFTOVERS for p in folder.glob(pattern)]:
            if path.is_symlink() or path.stat().st_mtime > before:
                continue
            if path.is_dir():
                freed += sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
                shutil.rmtree(path)
            else:
                freed += path.stat().st_size
                path.unlink()
    return freed
