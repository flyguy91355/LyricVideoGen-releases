"""run_pipeline and Batch around the clean-up (stems.py; owner, 2026-12-31: "there should be a cleanup after every song")."""
import json
from pathlib import Path

import pytest

from lyricvideo import pipeline
from lyricvideo.pipeline import run_pipeline
from lyricvideo.settings import Settings

from tests.test_pipeline import _patch_common
from tests.test_stems import _stems


@pytest.fixture
def song(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    folder = tmp_path / "work" / "test-song"
    folder.mkdir(parents=True)
    (folder / "audio.mp3").write_bytes(b"audio")
    (folder / "song_info.json").write_text(json.dumps({"title": "Test Song", "artist": "A", "duration": 10.0, "alt_titles": []}))
    monkeypatch.setattr(pipeline, "separate_vocals", lambda audio, out, **k: _stems(Path(out), Path(audio).stem) / "vocals.wav")
    monkeypatch.setattr(pipeline, "assemble_video", lambda *a, **k: Path(a[4]).write_bytes(b"video"))
    for part in ("melody_tab_for_render", "guitar_part_for_render", "bass_part_for_render"):
        monkeypatch.setattr(pipeline, part, lambda *a, **k: None)
    return folder


def _run(folder, **kw):
    return run_pipeline(folder / "audio.mp3", folder, **kw)


def test_a_finished_song_keeps_its_video_and_loses_its_stems(song):
    video = _run(song)
    assert video.exists() and not (song / "htdemucs").exists() and (song / "audio.mp3").exists()


def test_the_stems_are_there_until_the_easy_and_bass_versions_are_made(song, monkeypatch):
    seen = []
    look = lambda work_dir, *a: seen.append((song / "htdemucs" / "audio" / "vocals.wav").exists())  # noqa: E731
    monkeypatch.setattr(pipeline, "_update_easy_version_after_render", look)
    monkeypatch.setattr(pipeline, "update_bass_video_after_render", look)
    _run(song)
    assert seen == [True, True] and not (song / "htdemucs").exists()


def test_a_run_that_fails_or_stops_early_keeps_them(song, monkeypatch):
    _run(song, end_stage="align")
    assert (song / "htdemucs" / "audio" / "vocals.wav").exists()
    monkeypatch.setattr(pipeline, "assemble_video", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _run(song)
    assert (song / "htdemucs" / "audio" / "vocals.wav").exists()


def test_a_version_made_on_its_own_takes_away_only_stems_it_had_made(song, monkeypatch):
    _run(song)
    easy = song / "easychords"
    easy.mkdir()
    for name in ("song_info.json", "lyrics_timed.json"):
        (easy / name).write_bytes((song / name).read_bytes())
    monkeypatch.setattr(pipeline, "melody_tab_for_render", lambda *a, **k: _stems(song, "audio") and None)
    run_pipeline(song / "audio.mp3", easy, start_stage="render", settings=Settings())
    assert not (song / "htdemucs").exists()
    _stems(song, "audio")
    run_pipeline(song / "audio.mp3", easy, start_stage="render", settings=Settings())
    assert (song / "htdemucs" / "audio" / "vocals.wav").exists()


def test_batch_redoes_a_finished_song_from_its_lyrics_though_its_stems_are_gone(tmp_path, monkeypatch):
    """Starting again at identify would replace its song_info.json (corrected artist, genres, gear)."""
    from lyricvideo.batch import resolve_batch_items
    audio = tmp_path / "some-song.mp3"
    audio.write_bytes(b"x")
    folder = tmp_path / "work" / "some-song"
    folder.mkdir(parents=True)
    (folder / "some-song.mp4").write_bytes(b"video")
    (folder / "song_info.json").write_text(json.dumps({"title": "Some Song"}))
    monkeypatch.setattr("lyricvideo.batch.extract_metadata", lambda path: type("Info", (), {"title": "Some Song"})())
    assert resolve_batch_items([audio], tmp_path / "work")[0].resume_stage == "fetch_lyrics"
