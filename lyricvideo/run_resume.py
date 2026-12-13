"""Picks up a song that was cut off by closing the app (owner, 2026-12-13: "why cant it? and it should").

Every single-song run the GUI starts -- Generate, Create a Song and the scheduled AI songs, Redo, Render Anyway -- keeps a
small note, `run_in_progress.json`, in its song folder: the audio, the title override, the step it began at, the step it
is on now and its Redo choices. The note is removed when the video is made ("done"), and when the run ends in a hold or an
error (nothing was cut off then). A note still there when the app opens means the app was closed mid-song: the GUI asks
whether to pick it up, starting at the step it was on -- never earlier than the step its run began at.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .models import atomic_write_text
from .pipeline import STAGES

RUN_MARKER = "run_in_progress.json"

# The question names the step in the owner's words.
STAGE_WORDS = {
    "identify": "identifying the song",
    "separate": "splitting the voice from the music",
    "fetch_lyrics": "finding the lyrics",
    "align": "timing the words",
    "detect_chords": "finding the chords",
    "images": "making the pictures",
    "render": "making the video",
}


@dataclass(frozen=True)
class UnfinishedRun:
    work_dir: Path
    audio_path: Path
    title: str | None
    start_stage: str
    stage: str
    force_easy_chord: bool
    fresh_images: bool
    updated_at: str

    @property
    def resume_stage(self) -> str:
        """The step it was on, but never one before the step its run began at."""
        return max(self.start_stage, self.stage, key=STAGES.index)

    def display_name(self) -> str:
        try:
            title = json.loads((self.work_dir / "song_info.json").read_text(encoding="utf-8")).get("title")
        except (OSError, ValueError, AttributeError):
            title = None
        return str(title or self.title or self.work_dir.name)

    def usable_audio(self) -> Path | None:
        """The audio the run used, else the copy the pipeline keeps in the song folder, else None."""
        for path in (self.audio_path, self.work_dir / self.audio_path.name):
            if path.is_file():
                return path
        return None


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write(work_dir: Path, note: dict) -> None:
    try:
        atomic_write_text(Path(work_dir) / RUN_MARKER, json.dumps(note, indent=1))
    except OSError as e:
        print(f"WARNING: could not note how far {Path(work_dir).name!r} has got ({e}); if the app is closed before it "
              "finishes, it will not be offered to pick up.", file=sys.stderr)


def start_run(work_dir: Path, audio_path: Path, title: str | None, start_stage: str, *,
              force_easy_chord: bool = False, fresh_images: bool = False, now: str | None = None) -> None:
    _write(work_dir, {
        "audio_path": str(audio_path), "title": title, "start_stage": start_stage, "stage": start_stage,
        "force_easy_chord": bool(force_easy_chord), "fresh_images": bool(fresh_images), "updated_at": now or _now(),
    })


def finish_run(work_dir: Path) -> None:
    try:
        (Path(work_dir) / RUN_MARKER).unlink(missing_ok=True)
    except OSError as e:
        print(f"WARNING: could not clear {RUN_MARKER} in {Path(work_dir).name!r}: {e}", file=sys.stderr)


def note_stage(work_dir: Path, stage: str, *, now: str | None = None) -> None:
    """Records the step a run has started. "done" (the video is made) forgets the run; a folder with no note is left
    alone, so a stray report never invents one."""
    if stage == "done":
        finish_run(work_dir)
        return
    if stage not in STAGES:
        return
    path = Path(work_dir) / RUN_MARKER
    try:
        note = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(note, dict):
        return
    note["stage"] = stage
    note["updated_at"] = now or _now()
    _write(work_dir, note)


def _load(path: Path) -> UnfinishedRun | None:
    try:
        note = json.loads(path.read_text(encoding="utf-8"))
        run = UnfinishedRun(
            work_dir=path.parent, audio_path=Path(note["audio_path"]), title=note.get("title") or None,
            start_stage=note["start_stage"], stage=note["stage"],
            force_easy_chord=bool(note.get("force_easy_chord")), fresh_images=bool(note.get("fresh_images")),
            updated_at=str(note.get("updated_at") or ""),
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f"WARNING: skipping an unreadable {RUN_MARKER} in {path.parent.name!r}: {type(e).__name__}: {e}",
              file=sys.stderr)
        return None
    if run.start_stage not in STAGES or run.stage not in STAGES:
        print(f"WARNING: skipping {RUN_MARKER} in {path.parent.name!r}: unknown step {run.stage!r}", file=sys.stderr)
        return None
    return run


def find_unfinished_runs(work_root: Path) -> list[UnfinishedRun]:
    """Songs cut off by closing the app, the most recently active first."""
    runs = [run for path in Path(work_root).glob(f"*/{RUN_MARKER}") if (run := _load(path)) is not None]
    return sorted(runs, key=lambda r: r.updated_at, reverse=True)
