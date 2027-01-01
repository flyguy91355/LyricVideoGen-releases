"""A song whose chords the app is not sure of (accurate_chords.CONFIDENCE_FLOOR) waits for the owner to listen to it.

chord_doubt.json in the song's folder says so. It outlives the hold before the video, which Render Anyway ends, and an older
Mark Verified, which was given to other chords. Mark Verified or Upload Anyway ends it (owner_verified.mark_verified), and so
does a new detection that is sure enough. An EASY CHORD version waits with its song."""

from __future__ import annotations

import json
from pathlib import Path

from .models import atomic_write_text, original_song_dir

CHORD_DOUBT_FILE = "chord_doubt.json"
CHORD_HOLD_PREFIX = "Chord check:"      # a HeldBeforeVideo concern starting with this is a chord hold (the GUI words it so)


def _path(song_dir: Path) -> Path:
    song_dir = Path(song_dir)
    return original_song_dir(song_dir) / CHORD_DOUBT_FILE


def set_chord_doubt(song_dir: Path, confidence: float) -> str:
    """Records the doubt and returns its wording."""
    atomic_write_text(_path(song_dir), json.dumps({"confidence": round(confidence, 3)}))
    return chord_doubt(song_dir)


def clear_chord_doubt(song_dir: Path) -> None:
    (Path(song_dir) / CHORD_DOUBT_FILE).unlink(missing_ok=True)      # never the song's from its EASY version


def chord_doubt(song_dir: Path) -> str:
    """Why this song's chords need the owner's ear, or "". A damaged file still counts."""
    path = _path(song_dir)
    if not path.exists():
        return ""
    try:
        sure = f"only {json.loads(path.read_text(encoding='utf-8'))['confidence']:.0%} sure"
    except (OSError, ValueError, KeyError, TypeError):
        sure = "not sure enough"
    return (f"{CHORD_HOLD_PREFIX} the app is {sure} of this song's chords. Use Render Anyway if it has no video yet, listen to "
            "the chords, then Mark Verified or Upload Anyway.")
