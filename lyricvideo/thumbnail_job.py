"""Makes a song folder's thumbnail when it has none (owner, 2026-10-04) -- the one place that knows where a folder's title,
artist and lyrics live, shared by the render step (pipeline.py), the upload (youtube_schedule.py) and
scripts/backfill_thumbnails.py. An EASY CHORD folder reuses its song's picture with an EASY CHORDS tag (no new picture)."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

from .models import BASS_DIR, load_song, original_song_dir
from .thumbnail import (
    ARTIST_MAX_WIDTH, ARTIST_SIZE, THUMBNAIL_FILE, THUMBNAIL_OWN_FILE, THUMBNAIL_SET_FILE, _bold_font, compose_from_saved_background,
    compose_thumbnail, generate_thumbnail, pick_song_image, THUMBNAIL_BG_FILE,
)

log = logging.getLogger("playalongvideoproduction")


def _title_and_artist(work_dir: Path) -> tuple[str, str]:
    info = {}
    try:
        info = json.loads((Path(work_dir) / "song_info.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    title = str(info.get("title") or "").strip()
    artist = str(info.get("artist") or "").strip()
    if not title:
        try:
            title = load_song(Path(work_dir) / "lyrics_timed.json").title
        except Exception:
            title = ""
    return title, artist


def _lyrics_of(work_dir: Path) -> str:
    try:
        return "\n".join(line.text for line in load_song(Path(work_dir) / "lyrics_timed.json").lines)
    except Exception:
        return ""


def _version_badge(work_dir: Path) -> str:
    """"BASS TABS" for a bass version; else "EASY CHORDS", or "EASY CHORDS · CAPO 2" when the folder's marker records it."""
    if Path(work_dir).name == BASS_DIR:
        return "BASS TABS"
    from .chord_theory import load_easy_chord_capo_marker
    fret = (load_easy_chord_capo_marker(work_dir) or {}).get("capo_fret")
    return f"EASY CHORDS · CAPO {int(fret)}" if isinstance(fret, (int, float)) and fret else "EASY CHORDS"


def _chord_labels(work_dir: Path) -> list[str]:
    """The chords the folder's own saved chord track is made of (an EASY folder: its capo shapes), in order of first appearance;
    a passing chord, under MAIN_CHORD of the song, is left out, and no more than MOST_CHARTS, the longest played, are kept.
    Empty for a bass version: guitar chord shapes are not what its viewers play."""
    if Path(work_dir).name == BASS_DIR:
        return []
    try:
        from .pipeline import ordered_unique_chords
        track = load_song(Path(work_dir) / "lyrics_timed.json").chord_track
        labels, time = list(ordered_unique_chords(track)), Counter()
        for e in track.events:
            if e.label in labels:
                time[e.label] += e.end - e.start
        main = [c for c, seconds in time.most_common(MOST_CHARTS) if seconds >= MAIN_CHORD * sum(time.values())]
        return [c for c in labels if c in main]
    except Exception:
        return []


MAIN_CHORD, MOST_CHARTS = 0.02, 10   # owner, 2026-12-29: 14 charts, most of them of chords that hardly sound, covered the picture
TAB_NOTES = 13                  # enough of the song's notes to run off the thumbnail's right edge

TAB_SHOWN = 10                  # about how many of them can be seen


def _bass_tab(work_dir: Path) -> tuple[list[str], list[tuple[int, int, float]]] | None:
    """A bass version's own tab for its thumbnail: (string names, [(string, fret, start)]) of the liveliest run of notes in the
    song, exactly as its video places them. None for any other folder, or when the notes can't be read."""
    if Path(work_dir).name != BASS_DIR:
        return None
    try:
        from .band_parts import BASS_FILE
        from .bass_part import BassPart, bass_line, bass_strings, place_bass
        from .guitar_tuning import saved_tuning
        heard = BassPart.from_json(json.loads((Path(original_song_dir(work_dir)) / BASS_FILE).read_text(encoding="utf-8"))["part"])
        track = load_song(Path(work_dir) / "lyrics_timed.json").chord_track
        line, tuning = bass_line(heard, track), saved_tuning(original_song_dir(work_dir), track.key).in_standard()
        strings = bass_strings(line)
        best = _liveliest([(s, f, n.start) for n, s, f in place_bass(line, strings)])
        return (tuning.lowered([name for name, _open in strings]), best) if best else None
    except Exception as e:
        log.warning("No bass tab on the thumbnail of %s: %s: %s", Path(work_dir).parent.name, type(e).__name__, e)
        return None


def _liveliest(placed: list[tuple[int, int, float]]) -> list[tuple[int, int, float]] | None:
    """The TAB_NOTES notes in a row that are most all over the strings, not one string or one note over and over; the first of
    them. `placed`: (string, fret, start) in playing order. None with too few notes."""
    runs = [placed[i:i + TAB_NOTES] for i in range(len(placed) - TAB_NOTES + 1)]
    if not runs:
        return None
    joined = [r for r in runs if all(0.15 <= b[2] - a[2] <= 1.5 for a, b in zip(r, r[1:]))] or runs

    def lively(run):
        seen = [(s, f) for s, f, _start in run[:TAB_SHOWN]]
        return sum(min(3, sum(s == k for s, _f in seen)) for k in {s for s, _f in seen}) + 0.5 * len(set(seen))

    return max(joined, key=lively)


def _guitar_tab(work_dir: Path) -> tuple[list[str], list[tuple[int, int, float]]] | None:
    """The song's own guitar tab for its thumbnail (owner, 2026-12-29), like _bass_tab: single notes with the frets and string
    names its video shows. None for a bass version, a song that is only strummed, or notes that can't be read."""
    if Path(work_dir).name == BASS_DIR:
        return None
    try:
        from .band_parts import BASS_FILE, GUITAR_FILE, picked_stretches, without_ears_solo
        from .bass_part import BassPart, bass_line
        from .chord_theory import load_easy_chord_capo_marker
        from .guitar_part import GuitarPart, lay_out_guitar, without_bass_line, with_picked
        from .guitar_tuning import saved_tuning
        from .melody_tab import MELODY_TAB_FILE, MelodyTab, tab_notes
        song_dir = Path(original_song_dir(work_dir))
        if not (song_dir / GUITAR_FILE).exists():
            return None
        read = lambda name: json.loads((song_dir / name).read_text(encoding="utf-8"))      # noqa: E731
        part, track = with_picked(GuitarPart.from_json(read(GUITAR_FILE)["part"]), picked_stretches(work_dir)), load_song(Path(work_dir) / "lyrics_timed.json").chord_track
        marker = load_easy_chord_capo_marker(work_dir) or {}
        capo = int(marker.get("capo_fret") or 0)
        if (song_dir / BASS_FILE).exists():
            part = without_bass_line(part, bass_line(BassPart.from_json(read(BASS_FILE)["part"]), track, capo))
        tuning = saved_tuning(song_dir, marker.get("original_key") or track.key)
        if marker:
            tuning = tuning.in_standard()
        track, capo = tuning.played(track), capo - tuning.shift
        solos, solo_notes = [], []
        if (song_dir / MELODY_TAB_FILE).exists():
            tab = without_ears_solo(MelodyTab.from_json(read(MELODY_TAB_FILE)["tab"]), work_dir)
            solo_notes = [n for n in tab_notes(tab, -tuning.shift) if n.part == "lead"]
            solos = [(s.start, s.end) for s in tab.sections if s.part == "lead" and any(s.start <= n.start < s.end for n in solo_notes)]
        picked, _strums = lay_out_guitar(part, track, (), capo, solos, solo_notes, -tuning.shift)
        single = [n for i, n in enumerate(picked) if all(abs(n.start - m.start) > 0.05 for m in picked[max(0, i - 1):i] + picked[i + 1:i + 2])]
        best = _liveliest([(n.string, n.fret, n.start) for n in single])
        return (tuning.string_names, best) if best else None
    except Exception as e:
        log.warning("No guitar tab on the thumbnail of %s: %s: %s", Path(work_dir).name, type(e).__name__, e)
        return None


def _what_it_shows(work_dir: Path, show_chords: bool) -> dict:
    """The song's own tab scrolling across the bottom, the charts of its main chords, and the green badge: which version this
    is, or GUITAR TABS on the song's own video when its tab is shown."""
    tab = _bass_tab(work_dir) or _guitar_tab(work_dir)
    own = Path(original_song_dir(work_dir)) == Path(work_dir)
    return {"tab": tab, "chord_labels": _chord_labels(work_dir) if show_chords else None,
            "sub_tag": ("GUITAR TABS" if tab else None) if own else _version_badge(work_dir)}


def ensure_thumbnail(
    work_dir: Path, anthropic_client, replicate_token: str, *, font_path: str | None = None, http_client=None,
    show_chords: bool = True, use_song_images: bool = True,
) -> Path | None:
    """The folder's thumbnail.jpg, made now if it has none; None when nothing could be made (missing title, no API keys, a
    failed image). Never raises. A folder that already has one keeps it (a Redo does not buy another)."""
    work_dir = Path(work_dir)
    existing = work_dir / THUMBNAIL_FILE
    if existing.exists():
        return existing
    try:
        title, artist = _title_and_artist(work_dir)
        if not title:
            return None
        song_dir = original_song_dir(work_dir)
        if Path(song_dir) != work_dir:                      # an EASY CHORD version: its song's picture, its own tag
            shown = _what_it_shows(work_dir, show_chords)
            made = compose_from_saved_background(work_dir, song_dir, title=_title_and_artist(song_dir)[0] or title,
                                                 artist=artist or _title_and_artist(song_dir)[1],
                                                 font_path=font_path, **shown)
            if made is not None:
                return made
            if ensure_thumbnail(song_dir, anthropic_client, replicate_token, font_path=font_path, http_client=http_client,
                                show_chords=show_chords, use_song_images=use_song_images) is None:
                return None
            title, artist = _shown_title_and_artist(work_dir)
            return compose_from_saved_background(work_dir, song_dir, title=title, artist=artist,
                                                 font_path=font_path, **shown)
        if anthropic_client is None or not replicate_token:
            return None
        if use_song_images:
            picked, _cost = pick_song_image(anthropic_client, title, artist, _lyrics_of(work_dir), work_dir / "images")
            if picked is not None:
                from PIL import Image
                with Image.open(picked) as img:
                    data = img.convert("RGB")
                    data.load()
                data.save(work_dir / THUMBNAIL_BG_FILE, "PNG")
                (work_dir / THUMBNAIL_OWN_FILE).write_text("1", encoding="utf-8")
                return compose_thumbnail(data, title, artist, work_dir / THUMBNAIL_FILE, font_path=font_path,
                                         reframe=False, **_what_it_shows(work_dir, show_chords))
        kwargs = {"http_client": http_client} if http_client is not None else {}
        return generate_thumbnail(
            work_dir, anthropic_client, replicate_token, title=title, artist=artist, lyrics=_lyrics_of(work_dir),
            font_path=font_path, **_what_it_shows(work_dir, show_chords), **kwargs,
        ).path
    except Exception as e:
        log.warning("Could not make a thumbnail for %s: %s: %s", work_dir.name, type(e).__name__, e)
        return None


def _shown_title_and_artist(work_dir: Path) -> tuple[str, str]:
    """What the folder's thumbnail shows: an EASY CHORD folder its song's title, and its own artist else its song's."""
    title, artist = _title_and_artist(work_dir)
    song_dir = Path(original_song_dir(work_dir))
    if song_dir != Path(work_dir):
        song_title, song_artist = _title_and_artist(song_dir)
        title, artist = song_title or title, artist or song_artist
    return title, artist


def redraw_thumbnail(work_dir: Path, *, font_path: str | None = None, show_chords: bool = True) -> Path | None:
    """Draws the folder's thumbnail.jpg AGAIN from the picture it already has (thumbnail_bg.png; an EASY CHORD folder: its
    song's) with the current lettering -- no new picture, no Claude call, no cost. None when there is no saved picture or
    no title. Used to give videos already on YouTube a layout fix (owner, 2026-11-15: a long artist on two lines)."""
    work_dir = Path(work_dir)
    title, artist = _shown_title_and_artist(work_dir)
    if not title:
        return None
    song_dir = Path(original_song_dir(work_dir))
    return compose_from_saved_background(work_dir, song_dir, title=title, artist=artist, font_path=font_path,
                                         **_what_it_shows(work_dir, show_chords))


_REDRAWN_KEY = "artist_two_lines"


def needs_artist_redraw(work_dir: Path, font_path: str | None = None) -> bool:
    """True when the folder's thumbnail was made with its artist shrunk onto one line (too wide at ARTIST_SIZE) and has
    not been redrawn and set again yet (thumbnail_set.json records it, so a re-run continues where it stopped)."""
    from PIL import Image, ImageDraw
    _title, artist = _shown_title_and_artist(Path(work_dir))
    text = (artist or "").upper().strip()
    if not text:
        return False
    if ImageDraw.Draw(Image.new("RGB", (8, 8))).textlength(text, font=_bold_font(ARTIST_SIZE, font_path)) <= ARTIST_MAX_WIDTH:
        return False
    try:
        return not json.loads((Path(work_dir) / THUMBNAIL_SET_FILE).read_text(encoding="utf-8")).get(_REDRAWN_KEY)
    except (OSError, ValueError, AttributeError):
        return True


def mark_artist_redrawn(work_dir: Path, video_id: str) -> None:
    (Path(work_dir) / THUMBNAIL_SET_FILE).write_text(json.dumps({"video_id": video_id, _REDRAWN_KEY: True}), encoding="utf-8")
