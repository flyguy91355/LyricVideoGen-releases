"""A song's video for bass players (owner, 2026-12-28: "make another video for bass players"): the same words, chord names and
pictures as its main video, with the chords and ONE big bass tab underneath.

Made from the song as it is now into `<song>/bassvideo/`, a version of the song like its EASY CHORD one: its own title, description,
thumbnail and upload record, its place in the upload lists, and a copy of the song's words, timing, chords and pictures. Songs whose
bass can't be heard well enough get none. The app never uploads one on its own: the owner ticks it in Pending."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

from .bass_part import bass_line, bass_strings
from .guitar_tuning import tuning_for_render
from .models import BASS_DIR, atomic_write_text, is_song_version, load_song, save_song
from .stems import only_borrowed

BASS_MARKER = "bass_version.json"
TITLE_SUFFIX = " Bass"


def bass_settings(settings):
    """The owner's Settings, with the bass player's screen: no charts, strums or other tabs."""
    return replace(settings, show_play_screen=True, show_bass_tab=True, show_guitar_tab=False, show_strum_pattern=False,
                   show_melody_row=False, show_neck_row=False, show_chord_legend=False)


def bass_video_problem(work_dir: Path) -> str:
    """Why no bass video can be made of the song in `work_dir`, "" when one can. Whether its bass can be heard is only known
    once it was listened to."""
    from .key_decision import load_decision
    from .pipeline import HELD_MARKER, _available_audio, _song_facts, _song_info_title

    work_dir = Path(work_dir)
    if is_song_version(work_dir):
        return "it is itself a version of a song -- make the bass video from the song."
    if _song_facts(work_dir) is None or not _song_info_title(work_dir):
        return "the song is not made yet."
    if (work_dir / HELD_MARKER).exists():
        return "the song is held for review -- make its own video first."
    decision = load_decision(work_dir)
    if decision is None or not decision.confirmed:
        return "its key is not settled yet."
    if _available_audio(work_dir) is None:
        return "its audio file is gone."
    return ""


def load_bass_marker(folder: Path) -> dict | None:
    """What the bass version was made as: {"original_title", "strings"}; None when it is missing or damaged."""
    try:
        data = json.loads((Path(folder) / BASS_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    good = isinstance(data, dict) and data.get("original_title") and isinstance(data.get("strings"), list) and data["strings"]
    return data if good else None


def bass_version_problem(folder: Path) -> str:
    """Why the bass version in `folder` (`<song>/bassvideo`) no longer matches its song: other words, timing, chords or key.
    "" when it does, and for any other folder. Read-only; cached per version of the files it reads."""
    from .key_decision import KEY_DECISION_FILE
    from .pipeline import _easy_cached, file_signature

    folder = Path(folder)
    if folder.name != BASS_DIR:
        return ""
    song_dir = folder.parent
    signature = tuple(file_signature(path) for path in (
        folder / "lyrics_timed.json", folder / BASS_MARKER, song_dir / "lyrics_timed.json", song_dir / KEY_DECISION_FILE))
    if signature[0] is None:
        return ""
    return _easy_cached("bass", folder, signature, lambda: _problem_now(folder))


def _problem_now(folder: Path) -> str:
    from .owner_verified import timing_fingerprint

    if load_bass_marker(folder) is None:
        return f"its {BASS_MARKER} is missing or unreadable."
    try:
        song, bass = load_song(folder.parent / "lyrics_timed.json"), load_song(folder / "lyrics_timed.json")
    except Exception as e:
        return f"its song could not be read to check it ({type(e).__name__})."
    if timing_fingerprint(bass) != timing_fingerprint(song):
        return "the song's lyrics or their timing were changed since."
    if (bass.chord_track.key, bass.chord_track.events) != (song.chord_track.key, song.chord_track.events):
        return "the song's chords or key were changed since."
    return ""


def _write_version(work_dir: Path, folder: Path, song, notes, tuning):
    """The bass version's own files, from the song as it is now. Held until its video is finished, so a render that stops
    leaves nothing that looks ready."""
    from . import pipeline as p

    title = p._song_info_title(work_dir)
    version = replace(song, title=title + TITLE_SUFFIX)
    folder.mkdir(exist_ok=True)
    p._hold_easy_version(folder, "The bass video is being made; if this stays, that did not finish. Use Rebuild bass video.")
    info = json.loads((work_dir / "song_info.json").read_text(encoding="utf-8"))
    atomic_write_text(folder / "song_info.json", json.dumps({**info, "title": version.title}))
    strings = tuning.lowered([name for name, _open_note in reversed(bass_strings(notes))])
    atomic_write_text(folder / BASS_MARKER, json.dumps({"original_title": title, "strings": strings}))
    save_song(version, folder / "lyrics_timed.json")
    p._carry_owner_verification(work_dir, song, folder, version)
    p._mirror_song_images(work_dir / "images", folder / "images")
    return version


def set_aside_bass_video(work_dir: Path) -> None:
    """A bass video made from the song as it was before is no longer its current one; nothing is deleted."""
    from .pipeline import _set_aside_videos

    folder = Path(work_dir) / BASS_DIR
    if folder.is_dir():
        _set_aside_videos(folder)


def build_bass_video(work_dir: Path, settings=None, font_path: str | None = None) -> Path | None:
    """Makes the video, or says why not and returns None. `settings`: the owner's saved ones when not given."""
    from .pipeline import _one_video_at_a_time

    def build():
        with only_borrowed(work_dir):
            return _build(Path(work_dir), settings, font_path)

    return _one_video_at_a_time(build)()


def _build(work_dir: Path, settings, font_path: str | None) -> Path | None:
    from . import pipeline as p
    problem = bass_video_problem(work_dir)
    if problem:
        print(f"Bass video not made for {work_dir.name}: {problem}")
        return None
    settings = bass_settings(settings if settings is not None else p.Settings.load())
    p.check_disk_space(work_dir)
    song, audio = load_song(work_dir / "lyrics_timed.json"), Path(p._available_audio(work_dir))
    print("Listening to the bass...")
    part = p.bass_part_for_render(work_dir, audio.name)
    set_aside_bass_video(work_dir)
    if part is None or not bass_line(part, song.chord_track):
        print(f"Bass video not made for {work_dir.name}: its bass can't be heard clearly enough.")
        return None
    folder = work_dir / BASS_DIR
    tuning = tuning_for_render(work_dir, audio.name, song.chord_track.key, p._key_client()).in_standard()
    version = _write_version(work_dir, folder, song, bass_line(part, song.chord_track), tuning)
    song_time = p.song_time_for_render(work_dir, audio.name, p._key_client())
    out = folder / f"{p.slugify(version.title)}.mp4"
    p._checked_song_images(folder, folder / "images", version, settings, False, out, render_only=True)
    kwargs = p.render_settings(settings)
    font = font_path or kwargs.pop("font_path", None) or getattr(settings, "font_path", None)
    p.assemble_video(
        song.lines, replace(song.chord_track, bpm=p.true_tempo(song.chord_track.bpm, song_time.bars)), folder / "images", audio, out, p.resolve_font(font),
        chord_legend_labels=p.ordered_unique_chords(song.chord_track), bass_part=part,
        song_time=song_time,
        tuning=tuning, **{k: v for k, v in kwargs.items() if k != "font_path"},
    )
    (folder / p.HELD_MARKER).unlink(missing_ok=True)
    p._make_thumbnail_after_render(folder, settings)
    return out


def update_bass_video_after_render(work_dir: Path, settings, font_path: str | None = None) -> None:
    """After the song's own video: makes its bass video when Settings.generate_bass_videos is on, else sets an old one aside.
    Never raises: a problem here must not make the finished video look failed."""
    if is_song_version(work_dir):
        return
    try:
        if settings is not None and settings.generate_bass_videos:
            build_bass_video(work_dir, settings, font_path)
        else:
            set_aside_bass_video(work_dir)
    except Exception as e:
        print(f"WARNING: the bass video of {Path(work_dir).name} was NOT made: {type(e).__name__}: {e}", file=sys.stderr)
