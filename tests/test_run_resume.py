"""A song cut off by closing the app picks up from the step it was on (owner, 2026-12-13: "why cant it? and it should")."""
import json
from pathlib import Path

from lyricvideo import run_resume
from lyricvideo.run_resume import (
    RUN_MARKER, UnfinishedRun, find_unfinished_runs, finish_run, note_stage, start_run,
)


def _song(tmp_path: Path, name: str = "second-gear-sunday") -> tuple[Path, Path]:
    work_dir = tmp_path / "work" / name
    work_dir.mkdir(parents=True)
    audio = tmp_path / "Second Gear Sunday.mp3"
    audio.write_bytes(b"mp3")
    return work_dir, audio


def test_a_started_run_is_found_until_it_finishes(tmp_path):
    work_dir, audio = _song(tmp_path)

    start_run(work_dir, audio, "Second Gear Sunday", "identify")
    note_stage(work_dir, "align")

    [run] = find_unfinished_runs(tmp_path / "work")
    assert run.work_dir == work_dir and run.audio_path == audio and run.title == "Second Gear Sunday"
    assert run.stage == "align" and run.resume_stage == "align"

    finish_run(work_dir)
    assert find_unfinished_runs(tmp_path / "work") == []
    finish_run(work_dir)                                  # already gone: fine


def test_reaching_done_means_the_video_is_made_and_the_run_is_forgotten(tmp_path):
    work_dir, audio = _song(tmp_path)
    start_run(work_dir, audio, None, "identify")

    note_stage(work_dir, "render")
    note_stage(work_dir, "done")

    assert not (work_dir / RUN_MARKER).exists()


def test_a_resume_never_starts_before_the_step_its_run_began_at(tmp_path):
    """Render Anyway starts at the chords with the saved timing; when its stems are gone it re-splits them first and
    reports "separate". Picking that up at "separate" would re-time the lyrics it was told to keep."""
    work_dir, audio = _song(tmp_path)
    start_run(work_dir, audio, "X", "detect_chords")

    note_stage(work_dir, "separate")

    [run] = find_unfinished_runs(tmp_path / "work")
    assert run.stage == "separate" and run.resume_stage == "detect_chords"


def test_the_run_keeps_its_redo_choices_for_the_resume(tmp_path):
    work_dir, audio = _song(tmp_path)

    start_run(work_dir, audio, "X", "fetch_lyrics", force_easy_chord=True, fresh_images=True)

    [run] = find_unfinished_runs(tmp_path / "work")
    assert run.start_stage == "fetch_lyrics" and run.force_easy_chord and run.fresh_images


def test_the_most_recently_cut_off_song_comes_first(tmp_path):
    older, audio = _song(tmp_path, "older")
    newer, _ = _song(tmp_path, "newer")
    start_run(older, audio, "Older", "identify", now="2026-12-13T08:00:00")
    start_run(newer, audio, "Newer", "identify", now="2026-12-13T09:00:00")
    note_stage(older, "render", now="2026-12-13T08:30:00")

    assert [r.work_dir.name for r in find_unfinished_runs(tmp_path / "work")] == ["newer", "older"]


def test_a_stage_note_for_a_folder_with_no_run_writes_nothing(tmp_path):
    work_dir, _ = _song(tmp_path)

    note_stage(work_dir, "align")

    assert not (work_dir / RUN_MARKER).exists()


def test_a_note_that_cannot_be_written_never_stops_the_song(tmp_path, monkeypatch, capsys):
    work_dir, audio = _song(tmp_path)

    def disk_full(*a, **k):
        raise OSError("No space left on device")

    monkeypatch.setattr(run_resume, "atomic_write_text", disk_full)
    start_run(work_dir, audio, "X", "identify")
    note_stage(work_dir, "align")

    assert "could not note" in capsys.readouterr().err


def test_an_unreadable_note_is_skipped_and_left_alone(tmp_path):
    work_dir, _ = _song(tmp_path)
    (work_dir / RUN_MARKER).write_text("{cut off")

    assert find_unfinished_runs(tmp_path / "work") == []
    assert (work_dir / RUN_MARKER).read_text() == "{cut off"


def test_a_note_naming_an_unknown_step_is_skipped(tmp_path):
    work_dir, audio = _song(tmp_path)
    (work_dir / RUN_MARKER).write_text(json.dumps({"audio_path": str(audio), "start_stage": "identify",
                                                  "stage": "lunch", "updated_at": "x"}))

    assert find_unfinished_runs(tmp_path / "work") == []


def test_the_song_is_named_by_its_identified_title(tmp_path):
    work_dir, audio = _song(tmp_path)
    start_run(work_dir, audio, None, "identify")
    (work_dir / "song_info.json").write_text(json.dumps({"title": "Second Gear Sunday", "artist": "Golden Freeway"}))

    [run] = find_unfinished_runs(tmp_path / "work")
    assert run.display_name() == "Second Gear Sunday"


def test_the_audio_falls_back_to_the_song_folders_own_copy(tmp_path):
    work_dir, audio = _song(tmp_path)
    start_run(work_dir, audio, "X", "identify")
    (work_dir / audio.name).write_bytes(b"copy")
    audio.unlink()

    [run] = find_unfinished_runs(tmp_path / "work")
    assert run.usable_audio() == work_dir / audio.name

    (work_dir / audio.name).unlink()
    assert run.usable_audio() is None


def test_every_step_has_words_for_the_question():
    from lyricvideo.pipeline import STAGES
    assert set(run_resume.STAGE_WORDS) == set(STAGES)
    assert isinstance(UnfinishedRun.resume_stage, property)
