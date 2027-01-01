"""One song a day (owner, 2027-01-01, docs/superpowers/specs/2027-01-01-published-tabs-design.md): its guitar, bass and EASY videos go out the
same day, after one approval."""
from datetime import datetime
from pathlib import Path

import pytest

from lyricvideo import gui
from lyricvideo.pipeline import (
    WATCH_FIRST_FILE, list_flagged_songs, list_pending_uploads, review_concern, waits_to_be_watched,
)
from lyricvideo.settings import Settings
from lyricvideo.youtube_schedule import next_slot_for, version_slot
from lyricvideo.youtube_state import YoutubeState, save_youtube_state
from tests.test_create_song_pipeline import _rendered

DAILY = Settings(youtube_upload_times="09:00", youtube_ai_upload_times="12:30", youtube_ai_every_days=3, youtube_max_uploads_per_day=1)
at = lambda day, hour, minute=0: datetime(2027, 1, day, hour, minute)      # noqa: E731


def test_a_songs_versions_go_out_on_its_own_day():
    first = version_slot(at(4, 8), at(6, 9), [at(6, 9)], DAILY)
    assert first == at(6, 12)
    assert version_slot(at(4, 8), at(6, 9), [at(6, 9), first], DAILY) == at(6, 15)


def test_a_version_made_after_its_songs_day_goes_out_at_the_next_free_time():
    assert version_slot(at(8, 13), at(6, 9), [at(6, 9)], DAILY) == at(8, 15)
    assert version_slot(at(8, 16), at(6, 9), [], DAILY) == at(9, 12)
    assert version_slot(at(8, 10), None, [], DAILY) == at(8, 12)                 # the song's own time can't be read
    assert version_slot(at(6, 8), at(6, 13), [], DAILY) == at(6, 15)             # never before its song


def test_versions_never_use_up_a_songs_day():
    late_versions = [at(4, 12), at(4, 15)]
    assert next_slot_for(at(4, 8), late_versions, DAILY, ai_song=False) == at(4, 9)


def test_a_new_video_waits_for_one_approval_that_covers_its_versions(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.pipeline.version_problem", lambda d: "")     # its bass version is up to date
    root = tmp_path / "work"
    song = _rendered(root / "hit", created=False)
    bass = _rendered(song / "bassvideo", created=False)
    (song / WATCH_FIRST_FILE).write_text("{}")

    assert waits_to_be_watched(song) and list_pending_uploads(root) == []
    assert list_flagged_songs(root) == ["hit"] and "Mark Verified" in review_concern(song)      # one row, not one per video

    gui._record_owner_verification(song)

    assert not waits_to_be_watched(song) and not waits_to_be_watched(bass)
    assert "hit" in list_pending_uploads(root)
    assert (bass / "owner_verified.json").exists()


def test_todays_songs_versions_do_not_need_another_days_upload(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(gui, "load_uploads_today", lambda: 1)                    # the song itself used today's one
    monkeypatch.setattr(gui, "record_upload", lambda: sent.append("counted"))
    monkeypatch.setattr(gui, "schedule_upload", lambda y, a, work_dir, s, **k: sent.append(work_dir.name))
    for name, when in (("new", datetime.now().astimezone().isoformat()), ("old", "2026-11-01T09:00:00-05:00")):
        (tmp_path / name / "bassvideo").mkdir(parents=True)
        save_youtube_state(tmp_path / name, YoutubeState(video_id="v", uploaded_at=when, title="t"))
    upload = lambda d: gui._upload_within_todays_cap(None, None, d, DAILY, only_if_not_uploaded=True)     # noqa: E731

    assert upload(tmp_path / "new" / "bassvideo") == "uploaded" and sent == ["bassvideo"]
    assert upload(tmp_path / "old" / "bassvideo") == "deferred"                  # a backlog still goes out one a day
    assert upload(tmp_path / "other") == "deferred"


def test_a_version_waits_until_its_song_is_up(tmp_path):
    slugs = ["a", "a/bassvideo", "b", "b/easychords"]
    for s in slugs:
        (tmp_path / s).mkdir(parents=True)
    save_youtube_state(tmp_path / "b", YoutubeState(video_id="v", uploaded_at="2027-01-01", title="t"))
    assert gui._songs_then_versions(tmp_path, slugs) == (["a", "b"], ["b/easychords"])
