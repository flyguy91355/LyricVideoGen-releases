"""The accurate chords (accurate_chords.py) in a real run: used when they can be had, today's single listen otherwise, and a
song they are unsure of stops before any picture is bought."""

import json
import logging
from pathlib import Path

import pytest

from lyricvideo import pipeline
from lyricvideo.accurate_chords import CONFIDENCE_FLOOR
from lyricvideo.models import ChordEvent, ChordTrack, load_song, save_song
from lyricvideo.pipeline import CHORD_HOLD_PREFIX, HELD_MARKER, HeldBeforeVideo, review_concern, run_pipeline
from tests.test_pipeline import _patch_common


def _accurate(monkeypatch, confidence=0.9, labels=("C", "Fsus4", "G/B", "C"), calls=None):
    def answer(work_dir, mix, stem, song, client, settings):
        if calls is not None:
            calls.append(settings)
        return ChordTrack([ChordEvent(i * 2.5, i * 2.5 + 2.5, x) for i, x in enumerate(labels)], key="", bpm=120.0), confidence
    monkeypatch.setattr("lyricvideo.pipeline._accurate_chords", answer)


def _saved_labels(work_dir):
    return [e.label for e in load_song(work_dir / "lyrics_timed.json").chord_track.events]


def test_new_chords_are_used(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    calls = []
    _accurate(monkeypatch, calls=calls)
    run_pipeline(Path("audio.mp3"), tmp_path / "work")
    track = load_song(tmp_path / "work" / "lyrics_timed.json").chord_track
    assert [e.label for e in track.events] == ["C", "Fsus4", "G/B", "C"] and track.key == "C major"
    assert calls[0].include_seventh_chords is not None          # real Settings even when the caller gave none


@pytest.mark.parametrize("failure", ["none", "raises"])
def test_falls_back_to_todays_chords(tmp_path, monkeypatch, caplog, failure):
    _patch_common(monkeypatch, tmp_path)

    def broken(*a, **k):
        if failure == "raises":
            raise OSError("no internet for the beat-this download")
    monkeypatch.setattr("lyricvideo.pipeline._accurate_chords", broken)
    with caplog.at_level(logging.WARNING, logger="playalongvideoproduction"):
        run_pipeline(Path("audio.mp3"), tmp_path / "work")
    assert _saved_labels(tmp_path / "work") == ["C"]
    assert "single" in caplog.text and (failure == "none" or "beat-this download" in caplog.text)


def test_low_confidence_song_is_held_before_images(tmp_path, monkeypatch):
    from lyricvideo.gui import _stage_to_resume

    _patch_common(monkeypatch, tmp_path)
    calls, pictures, renders = [], [], []
    _accurate(monkeypatch, confidence=CONFIDENCE_FLOOR - 0.01, calls=calls)
    monkeypatch.setattr("lyricvideo.pipeline.get_or_generate_image", lambda *a, **k: pictures.append(1) or Path("x"))
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", lambda *a, **k: renders.append(1))
    work = tmp_path / "work"
    with pytest.raises(HeldBeforeVideo) as held:
        run_pipeline(Path("audio.mp3"), work)
    assert held.value.concern.startswith(CHORD_HOLD_PREFIX) and "Render Anyway" in held.value.concern
    assert not pictures and _saved_labels(work) == ["C", "Fsus4", "G/B", "C"]
    assert review_concern(work).startswith(CHORD_HOLD_PREFIX)

    run_pipeline(Path("audio.mp3"), work, start_stage=_stage_to_resume(work))        # Render Anyway
    assert len(calls) == 1 and renders and not (work / HELD_MARKER).exists()


def _held_then_rendered(tmp_path, monkeypatch):
    """A song under work/ held for its chords, whose video Render Anyway then made."""
    _patch_common(monkeypatch, tmp_path)
    _accurate(monkeypatch, confidence=CONFIDENCE_FLOOR - 0.01)
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", lambda lines, track, images, audio, out, *a, **k: Path(out).write_bytes(b"v"))
    monkeypatch.setattr("lyricvideo.pipeline._timing_concern_now", lambda *a: "")
    work = tmp_path / "work" / "test-song"
    with pytest.raises(HeldBeforeVideo):
        run_pipeline(Path("audio.mp3"), work)
    run_pipeline(Path("audio.mp3"), work, start_stage="images")
    return work


def test_after_render_anyway_it_still_waits_for_the_owner(tmp_path, monkeypatch):
    """Its video made, it must not upload itself: nobody has listened to it yet."""
    from lyricvideo.gui import _maybe_upload_to_youtube
    from lyricvideo.owner_verified import mark_verified
    from lyricvideo.settings import Settings

    work = _held_then_rendered(tmp_path, monkeypatch)
    root = work.parent
    assert pipeline.needs_review(work) and pipeline.list_pending_uploads(root) == []
    assert pipeline.list_flagged_songs(root) == ["test-song"] and pipeline.list_uploadable_songs(root) == []
    assert review_concern(work).startswith(CHORD_HOLD_PREFIX)
    sent = []
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: object())
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: object())
    monkeypatch.setattr("lyricvideo.gui.organize_video", lambda *a, **k: None)
    monkeypatch.setattr("lyricvideo.gui._upload_within_todays_cap", lambda *a, **k: sent.append(1) or "uploaded")
    _maybe_upload_to_youtube(work, Settings(youtube_auto_upload=True))
    assert not sent
    mark_verified(work)
    assert not pipeline.needs_review(work) and pipeline.list_pending_uploads(root) == ["test-song"]
    _maybe_upload_to_youtube(work, Settings(youtube_auto_upload=True))
    assert sent


def test_an_easy_version_waits_with_its_song(tmp_path):
    from lyricvideo.chord_doubt import chord_doubt, set_chord_doubt
    (tmp_path / "song" / "easychords").mkdir(parents=True)
    set_chord_doubt(tmp_path / "song", 0.4)
    assert chord_doubt(tmp_path / "song" / "easychords").startswith(CHORD_HOLD_PREFIX)


def test_surer_chords_from_a_redo_end_the_doubt(tmp_path, monkeypatch):
    work = _held_then_rendered(tmp_path, monkeypatch)
    _accurate(monkeypatch, confidence=0.9)
    run_pipeline(Path("audio.mp3"), work, start_stage="detect_chords")
    assert not pipeline.needs_review(work)


def test_a_song_held_for_its_key_also_says_its_chords_are_unsure(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    _accurate(monkeypatch, confidence=CONFIDENCE_FLOOR - 0.01)
    monkeypatch.setattr("lyricvideo.key_decision.ask_published_key", lambda *a, **k: None)
    monkeypatch.setattr("lyricvideo.pipeline.settle_song_key", lambda work_dir, track, *a, **k: (
        type("D", (), {"confirmed": False, "concern": lambda self: "Key check: unsure."})(), track))
    with pytest.raises(HeldBeforeVideo) as held:
        run_pipeline(Path("audio.mp3"), tmp_path / "work")
    assert held.value.concern.startswith("Key check:") and CHORD_HOLD_PREFIX in held.value.concern


def test_an_older_approval_does_not_cover_doubtful_new_chords(tmp_path, monkeypatch):
    from lyricvideo.owner_verified import mark_verified

    _patch_common(monkeypatch, tmp_path)
    work = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work)
    mark_verified(work)
    _accurate(monkeypatch, confidence=CONFIDENCE_FLOOR - 0.01)
    with pytest.raises(HeldBeforeVideo):
        run_pipeline(Path("audio.mp3"), work, start_stage="detect_chords")
    assert pipeline.needs_review(work) and review_concern(work).startswith(CHORD_HOLD_PREFIX)


@pytest.mark.parametrize("stage", ["images", "render"])
def test_render_only_keeps_saved_chords(tmp_path, monkeypatch, stage):
    _patch_common(monkeypatch, tmp_path)
    work = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work)                       # an older song: chords from the single listen
    song = load_song(work / "lyrics_timed.json")
    song.chord_track = ChordTrack([ChordEvent(0.0, 5.0, "C"), ChordEvent(5.0, 10.0, "A#")], key="C major", bpm=99.0)
    save_song(song, work / "lyrics_timed.json")
    before = json.loads((work / "lyrics_timed.json").read_text())["chord_track"]
    calls = []
    _accurate(monkeypatch, calls=calls)
    run_pipeline(Path("audio.mp3"), work, start_stage=stage)
    assert json.loads((work / "lyrics_timed.json").read_text())["chord_track"] == before and not calls


def test_low_disk_stops_before_any_work(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr("lyricvideo.pipeline._free_gb", lambda path: 4.9)
    reported = []
    with pytest.raises(RuntimeError, match=r"4\.9 GB"):
        run_pipeline(Path("audio.mp3"), tmp_path / "work", progress_callback=reported.append)
    assert not reported and not (tmp_path / "work").exists()


def test_free_space_is_read_from_the_nearest_folder_that_exists(tmp_path):
    from tests.conftest import REAL_FREE_GB
    assert REAL_FREE_GB(tmp_path / "not" / "yet") > 0


def test_deep_review_skips_chord_holds(tmp_path, monkeypatch):
    from deep_review.diagnosis import Category, diagnose_song

    _patch_common(monkeypatch, tmp_path)
    _accurate(monkeypatch, confidence=CONFIDENCE_FLOOR - 0.01)
    work = tmp_path / "work" / "song"
    with pytest.raises(HeldBeforeVideo):
        run_pipeline(Path("audio.mp3"), work)
    assert diagnose_song(work).category == Category.WAITING_FOR_CHORDS
    (work / HELD_MARKER).unlink()                               # Render Anyway made its video: still nothing for deep_review
    assert diagnose_song(work).category == Category.WAITING_FOR_CHORDS
