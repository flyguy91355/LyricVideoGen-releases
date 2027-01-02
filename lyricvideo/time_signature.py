"""The song's time signature and bars, for the new screen (spec 2026-12-25, part 2).

The beats say how many are in a bar (bars.py). A clear four is shown on that alone; anything else needs a published time signature that
fits, since 3/4, 6/8 and 12/8 sound alike to a computer. When the two disagree nothing is shown: a wrong time signature
teaches the wrong thing. Kept in the song's folder (time_signature.json); nothing here ever stops a video."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from .ai_generated import is_ai_generated
from .bars import METERS, Bars, find_bars
from .beat_grid import BeatGrid, find_beats
from .models import atomic_write_text, original_song_dir

log = logging.getLogger("playalongvideoproduction")

FILE = "time_signature.json"
VERSION = 1
MODEL = "claude-haiku-5-5"
# What a published time signature may look like to the beat finder, in beats a bar: 12/8 is felt as four, 6/8 may be counted by three.
FITS = {"4/4": (4,), "2/2": (4,), "3/4": (3, 6), "6/8": (6, 3), "9/8": (3,), "12/8": (4, 6, 3)}
_AHEAD = 0.5                # an unclear count is believed when a published one fits it and no count that doesn't fit is this near


@dataclass(frozen=True)
class SongTime:
    bars: Bars | None = None        # None: no bar lines to show
    signature: str = ""             # "": not sure enough to show one


def decide(grid: BeatGrid | None, published: str | None) -> SongTime:
    bars = find_bars(grid)
    if bars is None:
        return SongTime()
    fits = bars.per_bar in FITS.get(published or "", ())
    if not bars.clear:
        others = tuple(m for m in METERS if m not in FITS.get(published or "", METERS))
        sure = fits and others and bars.fit - find_bars(grid, others).fit >= _AHEAD
        return SongTime(None, published if sure else "")
    if published is None:
        return SongTime(bars, "4/4" if bars.per_bar == 4 else "")
    if published == "6/8" and bars.per_bar == 3:        # counted by its half bars
        bars = find_bars(grid, (6,))
    return SongTime(bars, published if fits else "")


def _prompt(title: str, artist: str) -> str:
    by = f" by {artist.strip()}" if artist and artist.strip() else ""
    return (
        f'What is the time signature of the original studio recording of "{title}"{by}? Search for sheet music or a song '
        "analysis page that states it; do not answer from memory. If it changes, give the one most of the song is in. "
        "Reply with ONLY one line: the time signature like 4/4, or unknown when no page states it."
    )


def published_time_signature(client, title: str, artist: str) -> str | None:
    """"6/8"; "" when no page says; None when the web could not be asked."""
    try:
        response = client.messages.create(
            model=MODEL, max_tokens=2000, output_config={"effort": "low"},
            tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 2}],
            messages=[{"role": "user", "content": _prompt(title, artist)}],
        )
        if response.stop_reason != "end_turn":
            return None
        blocks = response.content
        searched = any(isinstance(getattr(b, "content", None), list) and b.content for b in blocks
                       if getattr(b, "type", "") == "web_search_tool_result")
        text = "".join(b.text for b in blocks if getattr(b, "type", "") == "text")
    except Exception as e:      # network, quota, an unexpected reply...
        log.warning("The time signature of %r could not be looked up (%s: %s).", title, type(e).__name__, e)
        return None
    said = set(re.findall(r"\b(\d{1,2}/\d{1,2})\b", text))
    return said.pop() if searched and len(said) == 1 else ""


def _beats(song_dir: Path, audio: Path) -> BeatGrid | None:
    try:
        return BeatGrid.from_json(json.loads((song_dir / "chord_listens.json").read_text(encoding="utf-8"))["beats"])
    except (OSError, ValueError, KeyError, TypeError):
        from .suno_song import beats
        theirs = beats(song_dir)
        return BeatGrid.from_json(theirs) if theirs else find_beats(audio)


def _made_from(song_dir: Path, audio: Path) -> list:
    st = audio.stat()
    try:
        listens = hashlib.sha1((song_dir / "chord_listens.json").read_bytes()).hexdigest()
    except OSError:
        listens = ""
    return [VERSION, st.st_size, st.st_mtime_ns, listens]


def song_time_for_render(work_dir: Path, audio_name: str, client=None) -> SongTime:
    """The song's bars and time signature; an EASY CHORD version uses its song's. Never raises."""
    try:
        song_dir = original_song_dir(Path(work_dir))
        audio = song_dir / audio_name
        if not audio.exists():
            audio = Path(work_dir) / audio_name
        path, made_from = song_dir / FILE, _made_from(song_dir, audio)
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["made_from"] == made_from:
                return SongTime(Bars.from_json(saved["bars"]) if saved["bars"] else None, str(saved["signature"]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        grid = _beats(song_dir, audio)
        if grid is None:
            return SongTime()
        published, asked = None, True
        if client is not None and not is_ai_generated(song_dir):        # nobody has published our own songs
            try:
                info = json.loads((song_dir / "song_info.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                info = {}
            if info.get("title"):
                published = published_time_signature(client, str(info["title"]), str(info.get("artist") or ""))
                asked = published is not None
        found = decide(grid, published or None)
        log.info("Time signature: %s (published: %s).", found.signature or "not sure, left off", published or "none found")
        if asked:           # a lookup that failed is tried again next time
            atomic_write_text(path, json.dumps({"made_from": made_from, "signature": found.signature, "published": published,
                                                "bars": found.bars.to_json() if found.bars else None}))
        return found
    except Exception as e:
        log.warning("No bar lines or time signature for this video (%s: %s).", type(e).__name__, e)
        return SongTime()
