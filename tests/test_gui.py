import queue
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from lyricvideo.gui import (
    PROJECT_ROOT, _default_work_dir_from_audio, _maybe_upload_to_youtube, _retry_pending_uploads,
    _slugify, _split_log_text,
)
from lyricvideo.settings import Settings
from lyricvideo.youtube_state import YoutubeState, load_youtube_state, save_youtube_state


@pytest.fixture(autouse=True)
def _no_quota_block_by_default(monkeypatch):
    # Isolates every test in this file from whatever's actually on disk at
    # ~/.playalongvideoproduction/youtube_quota_state.json -- a test that
    # specifically wants a quota block in effect overrides this with its
    # own later monkeypatch.setattr call on the same name.
    monkeypatch.setattr("lyricvideo.gui.load_quota_blocked_until", lambda: None)


@pytest.fixture(autouse=True)
def _keys_settled_by_default(monkeypatch):
    # Every test in this file that is not about the key check assumes a song whose key is settled, as every song made since
    # 2026-09-26 has; the key tests below override this with their own later monkeypatch.setattr on the same name.
    monkeypatch.setattr("lyricvideo.gui.key_state", lambda work_dir: "confirmed")


@pytest.fixture(autouse=True)
def _no_upload_cap_by_default(monkeypatch):
    # Isolates every test in this file from whatever's actually on disk at
    # ~/.playalongvideoproduction/youtube_upload_count.json, and from ever
    # writing to it -- a test that specifically wants to exercise the daily
    # upload cap overrides load_uploads_today with its own later
    # monkeypatch.setattr call on the same name.
    monkeypatch.setattr("lyricvideo.gui.load_uploads_today", lambda: 0)
    monkeypatch.setattr("lyricvideo.gui.record_upload", lambda: None)


def test_maybe_upload_to_youtube_skips_when_auto_upload_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "lyricvideo.gui.youtube_auth.load_credentials",
        lambda: (_ for _ in ()).throw(AssertionError("should not check credentials when disabled")),
    )
    settings = Settings(youtube_auto_upload=False)

    _maybe_upload_to_youtube(tmp_path, settings)  # must not raise


def test_maybe_upload_to_youtube_skips_when_not_connected(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: None)
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda *a, **k: calls.append(True) or (_ for _ in ()).throw(AssertionError("should not upload")),
    )
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)  # must not raise

    assert calls == []


def test_maybe_upload_to_youtube_skips_when_already_uploaded_and_still_live(tmp_path, monkeypatch):
    save_youtube_state(tmp_path, YoutubeState(video_id="abc", uploaded_at="2026-01-01T00:00:00", title="t"))
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.video_exists", lambda client, video_id: True)
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not re-upload a still-live video")),
    )
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)  # must not raise


def test_maybe_upload_to_youtube_re_uploads_when_saved_video_was_deleted_on_youtube(tmp_path, monkeypatch):
    """Real incident 2026-09-10: the owner deleted "Come As You Are" directly
    on YouTube after a redo; the stale local youtube_state.json kept the
    song permanently stuck as "already uploaded" with no way to recover
    short of manually deleting the JSON file. video_exists() now catches
    this and lets the real upload proceed."""
    save_youtube_state(tmp_path, YoutubeState(video_id="deleted-id", uploaded_at="2026-01-01T00:00:00", title="t"))
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.video_exists", lambda client, video_id: False)
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda youtube_client, anthropic_client, work_dir, settings, **kw: calls.append(work_dir),
    )
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)

    assert calls == [tmp_path]


def test_maybe_upload_to_youtube_skips_when_verification_itself_fails(tmp_path, monkeypatch):
    """A network hiccup while checking video_exists must fail CLOSED (skip,
    not upload) -- never risk a duplicate video because a status check
    happened to time out."""
    save_youtube_state(tmp_path, YoutubeState(video_id="abc", uploaded_at="2026-01-01T00:00:00", title="t"))
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")

    def _raise(client, video_id):
        raise RuntimeError("network hiccup")

    monkeypatch.setattr("lyricvideo.gui.video_exists", _raise)
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not upload when verification failed")),
    )
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)  # must not raise


def test_maybe_upload_to_youtube_calls_schedule_upload_when_eligible(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda youtube_client, anthropic_client, work_dir, settings, **kw: calls.append(
            (youtube_client, anthropic_client, work_dir, settings)
        ),
    )
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)

    assert calls == [("fake-youtube-client", "fake-anthropic-client", tmp_path, settings)]


def test_maybe_upload_to_youtube_skips_a_song_flagged_for_lyrics_review(tmp_path, monkeypatch):
    from lyricvideo.models import Song, save_song

    save_song(
        Song(title="t", audio_path="a.mp3", lyrics_accuracy_concern="looks like the wrong song"),
        tmp_path / "lyrics_timed.json",
    )
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    calls = []
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: calls.append("build") or "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.schedule_upload", lambda *a, **k: calls.append("schedule_upload"))
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)

    assert calls == []  # never even got as far as building a YouTube client


def test_maybe_upload_to_youtube_uploads_a_song_with_no_concern(tmp_path, monkeypatch):
    from lyricvideo.models import Song, save_song

    save_song(Song(title="t", audio_path="a.mp3"), tmp_path / "lyrics_timed.json")
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda youtube_client, anthropic_client, work_dir, settings, **kw: calls.append(work_dir),
    )
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)

    assert calls == [tmp_path]


def test_maybe_upload_to_youtube_never_raises_on_upload_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")

    def _raise(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr("lyricvideo.gui.schedule_upload", _raise)
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)  # must not raise


def test_maybe_upload_to_youtube_skips_when_still_in_quota_cooldown(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr(
        "lyricvideo.gui.load_quota_blocked_until",
        lambda: datetime.now().astimezone() + timedelta(hours=1),
    )
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not upload during a quota cooldown")),
    )
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)  # must not raise


def test_maybe_upload_to_youtube_proceeds_once_quota_cooldown_has_expired(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr(
        "lyricvideo.gui.load_quota_blocked_until",
        lambda: datetime.now().astimezone() - timedelta(hours=1),
    )
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda youtube_client, anthropic_client, work_dir, settings, **kw: calls.append(work_dir),
    )
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)

    assert calls == [tmp_path]


def test_maybe_upload_to_youtube_saves_a_quota_cooldown_on_a_quota_exceeded_error(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("quota exceeded")),
    )
    monkeypatch.setattr("lyricvideo.gui.is_quota_exceeded_error", lambda e: True)
    saved = []
    monkeypatch.setattr("lyricvideo.gui.save_quota_blocked_until", lambda dt: saved.append(dt))
    settings = Settings(youtube_auto_upload=True, youtube_quota_retry_hours=6)

    before = datetime.now().astimezone()
    _maybe_upload_to_youtube(tmp_path, settings)  # must not raise

    assert len(saved) == 1
    assert before + timedelta(hours=5, minutes=59) < saved[0] < before + timedelta(hours=6, minutes=1)


def test_maybe_upload_to_youtube_stops_retrying_after_a_real_upload_limit_exceeded_error(tmp_path, monkeypatch):
    """Regression, 2026-09-19: every other test here stubs is_quota_exceeded_error
    to `lambda e: True`, so none noticed that the real predicate never recognized
    YouTube's actual HTTP 400 uploadLimitExceeded -- no cooldown was recorded and
    every following song in a Batch attempted (and failed) its own upload. This
    one uses the real error and the real predicate, across two songs."""
    from types import SimpleNamespace

    from googleapiclient.errors import ResumableUploadError

    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.load_uploads_today", lambda: 0)
    cooldown = []
    monkeypatch.setattr("lyricvideo.gui.save_quota_blocked_until", lambda dt: cooldown.append(dt))
    monkeypatch.setattr("lyricvideo.gui.load_quota_blocked_until", lambda: cooldown[-1] if cooldown else None)
    error = ResumableUploadError(
        SimpleNamespace(status=400, reason="Bad Request"),
        b'{"error": {"code": 400, "message": "The user has exceeded the number of videos they may upload.", '
        b'"errors": [{"domain": "youtube.video", "reason": "uploadLimitExceeded"}]}}',
    )
    attempts = []

    def failing_upload(youtube_client, anthropic_client, work_dir, settings, **kw):
        attempts.append(work_dir)
        raise error

    monkeypatch.setattr("lyricvideo.gui.schedule_upload", failing_upload)
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path / "song-one", settings)
    _maybe_upload_to_youtube(tmp_path / "song-two", settings)

    assert attempts == [tmp_path / "song-one"]  # song-two must be skipped by the recorded cooldown
    assert len(cooldown) == 1


def test_maybe_upload_to_youtube_skips_when_todays_upload_cap_is_reached(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.load_uploads_today", lambda: 3)
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not upload once today's cap is reached")),
    )
    settings = Settings(youtube_auto_upload=True, youtube_max_uploads_per_day=3)

    _maybe_upload_to_youtube(tmp_path, settings)  # must not raise


def test_maybe_upload_to_youtube_proceeds_when_todays_upload_cap_still_has_room(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.load_uploads_today", lambda: 2)
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda youtube_client, anthropic_client, work_dir, settings, **kw: calls.append(work_dir),
    )
    settings = Settings(youtube_auto_upload=True, youtube_max_uploads_per_day=3)

    _maybe_upload_to_youtube(tmp_path, settings)

    assert calls == [tmp_path]


def test_maybe_upload_to_youtube_records_the_upload_on_success(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.schedule_upload", lambda *a, **k: None)
    recorded = []
    monkeypatch.setattr("lyricvideo.gui.record_upload", lambda: recorded.append(True))
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)

    assert recorded == [True]


def test_maybe_upload_to_youtube_calls_organize_video_after_a_successful_upload(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.schedule_upload", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui.organize_video",
        lambda youtube_client, anthropic_client, work_dir: calls.append((youtube_client, work_dir)),
    )
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)

    assert calls == [("fake-youtube-client", tmp_path)]


def test_maybe_upload_to_youtube_survives_organize_video_failure(tmp_path, monkeypatch):
    """The video itself is the important part -- a playlist/comment
    organization failure must never make an otherwise-successful upload
    look like it failed."""
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.schedule_upload", lambda *a, **k: None)

    def _raise(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr("lyricvideo.gui.organize_video", _raise)
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)  # must not raise


def test_maybe_upload_to_youtube_saves_a_quota_cooldown_when_organize_video_hits_quota(tmp_path, monkeypatch):
    """A fresh quota-exceeded error discovered while organizing playlists
    must engage the same global cooldown as one discovered during the
    upload itself (2026-09-18) -- otherwise every other song's own
    organize_video call keeps hammering the API right alongside it."""
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.schedule_upload", lambda *a, **k: None)
    monkeypatch.setattr(
        "lyricvideo.gui.organize_video",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("quota exceeded")),
    )
    monkeypatch.setattr("lyricvideo.gui.is_quota_exceeded_error", lambda e: True)
    saved = []
    monkeypatch.setattr("lyricvideo.gui.save_quota_blocked_until", lambda dt: saved.append(dt))
    settings = Settings(youtube_auto_upload=True)

    _maybe_upload_to_youtube(tmp_path, settings)  # must not raise

    assert len(saved) == 1


def test_retry_pending_uploads_uploads_every_pending_song(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a", "song-b"])
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda youtube_client, anthropic_client, work_dir, settings, **kw: calls.append(work_dir),
    )
    settings = Settings()

    results = _retry_pending_uploads(tmp_path, settings)

    assert calls == [tmp_path / "song-a", tmp_path / "song-b"]
    assert results == {"succeeded": ["song-a", "song-b"], "failed": [], "deferred": []}


def test_retry_pending_uploads_continues_after_a_single_song_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a", "song-b"])
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")

    def upload(youtube_client, anthropic_client, work_dir, settings, **kw):
        if work_dir.name == "song-a":
            raise RuntimeError("uploadLimitExceeded")

    monkeypatch.setattr("lyricvideo.gui.schedule_upload", upload)
    settings = Settings()

    results = _retry_pending_uploads(tmp_path, settings)

    assert results == {
        "succeeded": ["song-b"],
        "failed": [("song-a", "RuntimeError: uploadLimitExceeded")],
        "deferred": [],
    }


def test_retry_pending_uploads_raises_when_not_connected(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a"])
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: None)
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not upload")),
    )

    try:
        _retry_pending_uploads(tmp_path, Settings())
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_retry_pending_uploads_raises_while_still_in_a_quota_cooldown(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr(
        "lyricvideo.gui.load_quota_blocked_until",
        lambda: datetime.now().astimezone() + timedelta(hours=1),
    )
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not upload")),
    )

    try:
        _retry_pending_uploads(tmp_path, Settings())
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_retry_pending_uploads_force_bypasses_the_quota_cooldown_check(tmp_path, monkeypatch):
    """force=True is how a manual retry-upload trigger proceeds after the
    owner explicitly confirms past a quota-cooldown warning (2026-09-18) --
    see gui.py's _start_retry_upload / _confirm_quota_override_if_blocked."""
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a"])
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr(
        "lyricvideo.gui.load_quota_blocked_until",
        lambda: datetime.now().astimezone() + timedelta(hours=1),
    )
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda youtube_client, anthropic_client, work_dir, settings, **kw: calls.append(work_dir),
    )

    results = _retry_pending_uploads(tmp_path, Settings(), force=True)

    assert calls == [tmp_path / "song-a"]
    assert results["succeeded"] == ["song-a"]


def test_retry_pending_uploads_stops_and_saves_a_cooldown_on_quota_exceeded(tmp_path, monkeypatch):
    """Every remaining song would fail identically right now -- stop after
    the first quota-exceeded failure instead of reporting the same root
    cause for every one of them."""
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a", "song-b", "song-c"])
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.is_quota_exceeded_error", lambda e: True)
    saved = []
    monkeypatch.setattr("lyricvideo.gui.save_quota_blocked_until", lambda dt: saved.append(dt))

    def upload(youtube_client, anthropic_client, work_dir, settings, **kw):
        raise RuntimeError("quota exceeded")

    monkeypatch.setattr("lyricvideo.gui.schedule_upload", upload)

    results = _retry_pending_uploads(tmp_path, Settings())

    assert results["succeeded"] == []
    assert len(results["failed"]) == 1  # only song-a attempted -- b and c never even tried
    assert results["failed"][0][0] == "song-a"
    assert len(saved) == 1


def test_retry_pending_uploads_defers_songs_once_todays_upload_cap_is_reached(tmp_path, monkeypatch):
    """A big "Select All" + Upload Selected must be safe to click without
    blowing through a day's quota in one run (2026-09-18) -- once the cap's
    hit, the rest stay pending for a later day instead of all being
    attempted (and likely all failing on YouTube's own quota error) in one
    go."""
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a", "song-b", "song-c"])
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    # A real mutable counter, not a fixed stub -- must reflect that
    # record_upload() actually ran, or every song would wrongly see "0
    # uploaded today" and the cap would never engage mid-loop.
    count = [0]
    monkeypatch.setattr("lyricvideo.gui.load_uploads_today", lambda: count[0])
    monkeypatch.setattr("lyricvideo.gui.record_upload", lambda: count.__setitem__(0, count[0] + 1))
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda youtube_client, anthropic_client, work_dir, settings, **kw: calls.append(work_dir),
    )
    settings = Settings(youtube_max_uploads_per_day=1)

    results = _retry_pending_uploads(tmp_path, settings)

    assert calls == [tmp_path / "song-a"]  # only one upload call made, matching the cap
    assert count[0] == 1
    assert results == {"succeeded": ["song-a"], "failed": [], "deferred": ["song-b", "song-c"]}


def test_retry_pending_uploads_uploads_only_seven_of_twenty_pending_songs(tmp_path, monkeypatch):
    """Owner's intended behavior (2026-09-19): 20 songs are ready but the
    Maximum uploads per day is 7 -- exactly 7 upload today, the other 13 stay
    pending for a later day."""
    slugs = [f"song-{i:02d}" for i in range(20)]
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: list(slugs))
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    count = [0]
    monkeypatch.setattr("lyricvideo.gui.load_uploads_today", lambda: count[0])
    monkeypatch.setattr("lyricvideo.gui.record_upload", lambda: count.__setitem__(0, count[0] + 1))
    monkeypatch.setattr("lyricvideo.gui.schedule_upload", lambda *a, **k: None)
    monkeypatch.setattr("lyricvideo.gui.organize_video", lambda *a, **k: None)

    results = _retry_pending_uploads(tmp_path, Settings())  # default cap

    assert Settings().youtube_max_uploads_per_day == 7
    assert results["succeeded"] == slugs[:7]
    assert results["deferred"] == slugs[7:]
    assert results["failed"] == []


def test_retry_pending_uploads_defers_everything_when_todays_upload_cap_is_already_used_up(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a", "song-b"])
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.load_uploads_today", lambda: 3)
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not upload once today's cap is reached")),
    )
    settings = Settings(youtube_max_uploads_per_day=3)

    results = _retry_pending_uploads(tmp_path, settings)

    assert results == {"succeeded": [], "failed": [], "deferred": ["song-a", "song-b"]}


def test_retry_pending_uploads_only_attempts_the_given_slugs(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "lyricvideo.gui.list_pending_uploads",
        lambda work_root: (_ for _ in ()).throw(AssertionError("should not list all pending songs")),
    )
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload",
        lambda youtube_client, anthropic_client, work_dir, settings, **kw: calls.append(work_dir),
    )

    results = _retry_pending_uploads(tmp_path, Settings(), slugs=["song-a"])

    assert calls == [tmp_path / "song-a"]
    assert results == {"succeeded": ["song-a"], "failed": [], "deferred": []}


def test_retry_pending_uploads_calls_organize_video_for_each_succeeded_song(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a"])
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.schedule_upload", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui.organize_video",
        lambda youtube_client, anthropic_client, work_dir: calls.append(work_dir),
    )

    results = _retry_pending_uploads(tmp_path, Settings())

    assert calls == [tmp_path / "song-a"]
    assert results == {"succeeded": ["song-a"], "failed": [], "deferred": []}


def test_retry_pending_uploads_still_succeeds_when_organize_video_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a"])
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.schedule_upload", lambda *a, **k: None)

    def _raise(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr("lyricvideo.gui.organize_video", _raise)

    results = _retry_pending_uploads(tmp_path, Settings())

    assert results == {"succeeded": ["song-a"], "failed": [], "deferred": []}


def test_retry_pending_uploads_stops_and_saves_a_cooldown_when_organize_video_hits_quota(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a", "song-b"])
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui.schedule_upload", lambda *a, **k: None)
    monkeypatch.setattr(
        "lyricvideo.gui.organize_video",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("quota exceeded")),
    )
    monkeypatch.setattr("lyricvideo.gui.is_quota_exceeded_error", lambda e: True)
    saved = []
    monkeypatch.setattr("lyricvideo.gui.save_quota_blocked_until", lambda dt: saved.append(dt))

    results = _retry_pending_uploads(tmp_path, Settings())

    assert results["succeeded"] == ["song-a"]  # the upload itself still succeeded
    assert len(saved) == 1  # but song-b was never even attempted


def test_slugify_lowercases_and_hyphenates():
    assert _slugify("Wish You Were Here") == "wish-you-were-here"


def test_slugify_strips_punctuation():
    assert _slugify("Turn The Page (Live!)") == "turn-the-page-live"


def test_slugify_collapses_whitespace_and_trims_hyphens():
    assert _slugify("  Some   Song  ") == "some-song"


def test_slugify_falls_back_on_empty_title():
    assert _slugify("") == "untitled-song"
    assert _slugify("   ") == "untitled-song"


def test_default_work_dir_from_audio_uses_the_audio_filenames_own_stem():
    """Real incident, 2026-09-13: Generate clicked before (or despite) the
    GUI's own background title-identification finishing left both the title
    and work-directory fields blank, blocking Generate with no way to
    proceed short of typing something into Title -- since there's no Browse
    button for the work-directory field itself. This fallback (wired into
    _on_generate) means a blank work directory never blocks Generate."""
    result = _default_work_dir_from_audio("/some/path/01 My Song.mp3")
    assert result == str(PROJECT_ROOT / "work" / "01-my-song")


def test_default_work_dir_from_audio_matches_title_based_slug_convention():
    """Uses the exact same slugify() call _on_title_changed already uses for
    a real identified title, just fed the filename stem instead."""
    assert _default_work_dir_from_audio("/x/Some Song.mp3") == str(
        PROJECT_ROOT / "work" / _slugify("Some Song")
    )


def test_split_log_text_plain_text_with_no_newline_stays_pending():
    pending, to_commit = _split_log_text("", "loading")
    assert pending == "loading"
    assert to_commit == ""


def test_split_log_text_newline_commits_the_line():
    pending, to_commit = _split_log_text("", "done\n")
    assert pending == ""
    assert to_commit == "done\n"


def test_split_log_text_accumulates_across_calls_until_newline():
    pending, to_commit = _split_log_text("load", "ing")
    assert pending == "loading"
    assert to_commit == ""
    pending, to_commit = _split_log_text(pending, "...\n")
    assert pending == ""
    assert to_commit == "loading...\n"


def test_split_log_text_carriage_return_discards_pending_line():
    # tqdm-style: prints a whole new percentage after \r, not an appendix to
    # the old one -- \r must throw away whatever was pending, not keep it.
    pending, to_commit = _split_log_text("50%", "\r75%")
    assert pending == "75%"
    assert to_commit == ""


def test_split_log_text_progress_bar_burst_collapses_to_one_committed_line():
    # A realistic tqdm burst: many \r-separated updates in one chunk, then a
    # final newline -- only the LAST update should ever get committed.
    text = "\r10%|#|\r50%|#####|\r100%|##########|\n"
    pending, to_commit = _split_log_text("", text)
    assert pending == ""
    assert to_commit == "100%|##########|\n"


def test_split_log_text_multiple_real_lines_all_committed():
    pending, to_commit = _split_log_text("", "line one\nline two\n")
    assert pending == ""
    assert to_commit == "line one\nline two\n"


def test_split_log_text_empty_chunk_is_a_noop():
    pending, to_commit = _split_log_text("partial", "")
    assert pending == "partial"
    assert to_commit == ""


# --- GUI worker error paths ------------------------------------------------
# These drive real LyricVideoGUI methods against a plain stub `self` (no Tk
# window) with threading.Thread swapped for a synchronous stand-in, so the
# callbacks a worker schedules via root.after() can be asserted on directly.

from types import SimpleNamespace  # noqa: E402

from lyricvideo.batch import BatchItem  # noqa: E402
from lyricvideo.gui import LyricVideoGUI  # noqa: E402
from lyricvideo.youtube_comment_state import PendingComment, PendingReply  # noqa: E402


class _ImmediateThread:
    """Stands in for threading.Thread: runs the target synchronously on
    start(), so a worker's after()-scheduled callbacks fire before the test
    asserts."""

    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self._target, self._args, self._kwargs = target, args, kwargs or {}

    def start(self):
        self._target(*self._args, **self._kwargs)


class _ImmediateRoot:
    """A root whose after() runs the callback immediately -- the exact call
    site where the deferred error-dialog lambdas below used to raise."""

    def after(self, _delay, callback, *args):
        callback(*args)


def _gui_stub(**attrs):
    attrs.setdefault("settings", Settings())
    # Default: no quota cooldown in effect, so every existing test's manual
    # action proceeds exactly as before this gate was added (2026-09-18). A
    # test exercising the gate itself overrides this attribute directly.
    attrs.setdefault("_confirm_quota_override_if_blocked", lambda: True)
    return SimpleNamespace(root=_ImmediateRoot(), **attrs)


def _must_not_run(*args, **kwargs):
    raise AssertionError("this must not be reached")


def test_connect_youtube_failure_shows_the_error_dialog(monkeypatch):
    """Real latent bug (static analysis, 2026-09-14): the worker's except
    block handed `e` to a lambda that root.after() ran later -- but Python
    unbinds `e` the moment the except block ends, so that lambda raised
    NameError inside the Tk event loop and the owner never saw why the
    connect failed. Same bug in the manual-upload and Approve workers."""
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)

    def failing_connect(path):
        raise RuntimeError("consent screen closed")

    monkeypatch.setattr("lyricvideo.gui.youtube_auth.connect", failing_connect)
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append((title, msg)))

    stub = _gui_stub(settings=Settings(youtube_client_secrets_path="secrets.json"))
    LyricVideoGUI._on_connect_youtube(stub)

    assert shown == [("Could not connect to YouTube", "RuntimeError: consent screen closed")]


def test_connect_youtube_success_refreshes_the_status_label(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.connect", lambda path: "credentials")
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", _must_not_run)
    refreshed = []

    stub = _gui_stub(
        settings=Settings(youtube_client_secrets_path="secrets.json"),
        _refresh_youtube_status=lambda: refreshed.append(True),
    )
    LyricVideoGUI._on_connect_youtube(stub)

    assert refreshed == [True]


def test_approve_reply_failure_shows_the_error_dialog_and_keeps_the_draft(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")

    def failing_post(client, comment_id, text):
        raise RuntimeError("commentsDisabled")

    monkeypatch.setattr("lyricvideo.gui.post_reply", failing_post)
    monkeypatch.setattr("lyricvideo.gui.remove_pending_reply", _must_not_run)
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append((title, msg)))

    reply = PendingReply(
        comment_id="c1", video_id="v1", author="fan", comment_text="wrong chord at 1:02?",
        draft_reply="Thanks!", is_error_report=True,
    )
    text_box = SimpleNamespace(get=lambda start, end: "Thanks for the heads-up!\n")
    LyricVideoGUI._on_approve_reply(_gui_stub(), reply, text_box)

    assert shown == [("Could not post reply", "RuntimeError: commentsDisabled")]


def test_mark_engagement_comment_posted_updates_the_matching_song(tmp_path, monkeypatch):
    from lyricvideo.gui import _mark_engagement_comment_posted

    work_dir = tmp_path / "work" / "my-song"
    work_dir.mkdir(parents=True)
    save_youtube_state(work_dir, YoutubeState(video_id="vid123", uploaded_at="2026-09-10T15:00:00", title="t"))
    other_dir = tmp_path / "work" / "other-song"
    other_dir.mkdir(parents=True)
    save_youtube_state(other_dir, YoutubeState(video_id="vid999", uploaded_at="2026-09-10T15:00:00", title="t2"))
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)

    _mark_engagement_comment_posted("vid123")

    assert load_youtube_state(work_dir).engagement_comment_posted is True
    assert load_youtube_state(other_dir).engagement_comment_posted is False


def test_approve_comment_posts_marks_posted_and_removes_from_queue(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.is_video_public", lambda *a, **k: True)
    posted = []
    monkeypatch.setattr(
        "lyricvideo.gui.post_top_level_comment",
        lambda client, video_id, text: posted.append((video_id, text)) or "new-comment-id",
    )
    removed = []
    monkeypatch.setattr("lyricvideo.gui.remove_pending_comment", lambda video_id: removed.append(video_id))
    marked = []
    monkeypatch.setattr("lyricvideo.gui._mark_engagement_comment_posted", lambda video_id: marked.append(video_id))
    seen = []
    monkeypatch.setattr("lyricvideo.gui.mark_comment_seen", lambda comment_id: seen.append(comment_id))
    monkeypatch.setattr("lyricvideo.gui.messagebox.showinfo", lambda *a, **k: None)
    invalidated = []

    comment = PendingComment(video_id="vid123", song_title="My Song", draft_text="Which instrument?")
    text_box = SimpleNamespace(get=lambda start, end: "Which instrument are you playing?\n")
    stub = _gui_stub(_invalidate_pending_comments=lambda: invalidated.append(True))
    LyricVideoGUI._on_approve_comment(stub, comment, text_box)

    assert posted == [("vid123", "Which instrument are you playing?")]
    assert removed == ["vid123"]
    assert marked == ["vid123"]
    assert seen == ["new-comment-id"]    # F116: the channel's own comment never comes back as a "new" one to reply to
    assert invalidated == [True]


def test_approve_comment_skips_posting_while_the_video_is_still_private(monkeypatch):
    """A just-scheduled video is private until its own publishAt -- YouTube
    refuses commentThreads.insert on it the same way it refuses reads
    (is_video_public's own docstring), so Approve must check first instead
    of surfacing a raw 403 HttpError (real 2026-09-18 bug)."""
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.is_video_public", lambda *a, **k: False)
    monkeypatch.setattr("lyricvideo.gui.post_top_level_comment", _must_not_run)
    monkeypatch.setattr("lyricvideo.gui.remove_pending_comment", _must_not_run)
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showinfo", lambda title, msg: shown.append((title, msg)))

    comment = PendingComment(video_id="vid123", song_title="My Song", draft_text="Which instrument?")
    text_box = SimpleNamespace(get=lambda start, end: "Which instrument are you playing?\n")
    LyricVideoGUI._on_approve_comment(_gui_stub(), comment, text_box)

    assert shown == [("Video not public yet", shown[0][1])]
    assert "still scheduled/private" in shown[0][1]


def test_approve_comment_failure_shows_the_error_dialog_and_keeps_the_draft(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.is_video_public", lambda *a, **k: True)

    def failing_post(client, video_id, text):
        raise RuntimeError("commentsDisabled")

    monkeypatch.setattr("lyricvideo.gui.post_top_level_comment", failing_post)
    monkeypatch.setattr("lyricvideo.gui.remove_pending_comment", _must_not_run)
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append((title, msg)))

    comment = PendingComment(video_id="vid123", song_title="My Song", draft_text="Which instrument?")
    text_box = SimpleNamespace(get=lambda start, end: "Which instrument are you playing?\n")
    LyricVideoGUI._on_approve_comment(_gui_stub(), comment, text_box)

    assert shown == [("Could not post comment", "RuntimeError: commentsDisabled")]


def test_dismiss_comment_removes_from_queue_and_invalidates(monkeypatch):
    removed = []
    monkeypatch.setattr("lyricvideo.gui.remove_pending_comment", lambda video_id: removed.append(video_id))
    marked = []
    monkeypatch.setattr("lyricvideo.gui._mark_engagement_comment_posted", lambda video_id: marked.append(video_id))
    invalidated = []

    comment = PendingComment(video_id="vid123", song_title="My Song", draft_text="Which instrument?")
    stub = _gui_stub(_invalidate_pending_comments=lambda: invalidated.append(True))
    LyricVideoGUI._on_dismiss_comment(stub, comment)

    assert removed == ["vid123"]
    assert marked == ["vid123"]          # dismissed = done with: a later backfill never drafts (and pays for) another
    assert invalidated == [True]


def test_maybe_upload_to_youtube_uploads_the_waiting_ai_songs_before_a_band_song(tmp_path, monkeypatch):
    """Owner, 2026-11-01: one AI song publishes at 12:30 each day. A verified one waited behind the band backlog while
    12:30 stood empty, so a Batch's band song lets the waiting AI songs take today's uploads first."""
    import lyricvideo.gui as gui_module

    order = []
    monkeypatch.setattr(gui_module._AiFirstRetries, "_auto_retry_not_before", {})
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui._waiting_ai_songs", lambda work_root: ["my-ai-song"])
    monkeypatch.setattr(
        "lyricvideo.gui._retry_pending_uploads",
        lambda work_root, settings, slugs: order.append(("ai", work_root, slugs)) or {"succeeded": slugs, "failed": []},
    )
    monkeypatch.setattr(
        "lyricvideo.gui.schedule_upload", lambda yt, an, work_dir, settings, **kw: order.append(("band", work_dir)),
    )
    band = tmp_path / "band-song"
    band.mkdir()

    _maybe_upload_to_youtube(band, Settings(youtube_auto_upload=True), tmp_path)

    assert order == [("ai", tmp_path, ["my-ai-song"]), ("band", band)]


def test_maybe_upload_to_youtube_leaves_the_ai_songs_alone_without_an_ai_lane(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    monkeypatch.setattr("lyricvideo.gui._waiting_ai_songs", _must_not_run)
    monkeypatch.setattr("lyricvideo.gui.schedule_upload", lambda *a, **kw: None)

    _maybe_upload_to_youtube(tmp_path / "band-song", Settings(youtube_auto_upload=True, youtube_ai_upload_times=""),
                             tmp_path)


def test_waiting_ai_songs_lists_only_ai_songs_that_are_not_removed_or_held(tmp_path, monkeypatch):
    from lyricvideo.gui import _waiting_ai_songs

    for slug in ("ai-ready", "ai-removed", "ai-held", "band"):
        (tmp_path / slug).mkdir()
        if slug.startswith("ai"):
            (tmp_path / slug / "AI_GENERATED.txt").write_text("x", encoding="utf-8")
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["ai-held", "ai-ready", "ai-removed", "band"])
    monkeypatch.setattr("lyricvideo.gui.load_dismissed", lambda list_name: {"ai-removed"})
    monkeypatch.setattr("lyricvideo.gui.list_flagged_songs", lambda work_root: ["ai-held"])

    assert _waiting_ai_songs(tmp_path) == ["ai-ready"]


def test_retry_pending_uploads_if_due_uploads_ai_songs_first(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["band-a", "my-ai-song", "band-b"])
    monkeypatch.setattr("lyricvideo.gui.load_dismissed", lambda list_name: set())
    monkeypatch.setattr("lyricvideo.gui.list_flagged_songs", lambda work_root: [])
    monkeypatch.setattr("lyricvideo.gui.is_ai_generated", lambda folder: Path(folder).name == "my-ai-song")
    calls = []
    monkeypatch.setattr("lyricvideo.gui._retry_pending_uploads", lambda work_root, settings, slugs: calls.append(slugs))
    stub = _gui_stub(
        _running=False, settings=Settings(youtube_auto_upload=True), _refresh_retry_upload_options=lambda: None,
    )

    LyricVideoGUI._retry_pending_uploads_if_due(stub)

    assert calls == [["my-ai-song", "band-a", "band-b"]]


def test_retry_pending_uploads_if_due_skips_while_generate_redo_or_batch_is_running(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", _must_not_run)
    stub = _gui_stub(_running=True, settings=Settings(youtube_auto_upload=True))

    LyricVideoGUI._retry_pending_uploads_if_due(stub)  # must not raise


def test_retry_pending_uploads_if_due_skips_when_auto_upload_is_off(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", _must_not_run)
    stub = _gui_stub(_running=False, settings=Settings(youtube_auto_upload=False))

    LyricVideoGUI._retry_pending_uploads_if_due(stub)  # must not raise


def test_retry_pending_uploads_if_due_skips_when_not_connected(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: None)
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", _must_not_run)
    stub = _gui_stub(_running=False, settings=Settings(youtube_auto_upload=True))

    LyricVideoGUI._retry_pending_uploads_if_due(stub)  # must not raise


def test_retry_pending_uploads_if_due_skips_during_a_quota_cooldown(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr(
        "lyricvideo.gui.load_quota_blocked_until",
        lambda: datetime.now().astimezone() + timedelta(hours=1),
    )
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", _must_not_run)
    stub = _gui_stub(_running=False, settings=Settings(youtube_auto_upload=True))

    LyricVideoGUI._retry_pending_uploads_if_due(stub)  # must not raise


def test_retry_pending_uploads_if_due_skips_when_nothing_is_pending(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: [])
    monkeypatch.setattr("lyricvideo.gui.load_dismissed", lambda list_name: set())
    monkeypatch.setattr("lyricvideo.gui._retry_pending_uploads", _must_not_run)
    stub = _gui_stub(_running=False, settings=Settings(youtube_auto_upload=True))

    LyricVideoGUI._retry_pending_uploads_if_due(stub)  # must not raise


def test_retry_pending_uploads_if_due_retries_pending_songs_excluding_dismissed_ones(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a", "song-b"])
    monkeypatch.setattr("lyricvideo.gui.load_dismissed", lambda list_name: {"song-b"})
    monkeypatch.setattr("lyricvideo.gui.list_flagged_songs", lambda work_root: [])
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui._retry_pending_uploads",
        lambda work_root, settings, slugs: calls.append(slugs),
    )
    refreshed = []
    stub = _gui_stub(
        _running=False, settings=Settings(youtube_auto_upload=True),
        _refresh_retry_upload_options=lambda: refreshed.append(True),
    )

    LyricVideoGUI._retry_pending_uploads_if_due(stub)

    assert calls == [["song-a"]]
    assert refreshed == [True]


def test_retry_pending_uploads_if_due_excludes_flagged_songs(monkeypatch):
    """A song flagged for lyrics review must never auto-retry -- only a
    deliberate owner click (Upload Anyway) uploads one of these."""
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.list_pending_uploads", lambda work_root: ["song-a", "song-b"])
    monkeypatch.setattr("lyricvideo.gui.load_dismissed", lambda list_name: set())
    monkeypatch.setattr("lyricvideo.gui.list_flagged_songs", lambda work_root: ["song-b"])
    calls = []
    monkeypatch.setattr(
        "lyricvideo.gui._retry_pending_uploads",
        lambda work_root, settings, slugs: calls.append(slugs),
    )
    stub = _gui_stub(
        _running=False, settings=Settings(youtube_auto_upload=True),
        _refresh_retry_upload_options=lambda: None,
    )

    LyricVideoGUI._retry_pending_uploads_if_due(stub)

    assert calls == [["song-a"]]


def test_confirm_quota_override_returns_true_without_a_prompt_when_not_blocked(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.load_quota_blocked_until", lambda: None)
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", _must_not_run)

    assert LyricVideoGUI._confirm_quota_override_if_blocked(_gui_stub()) is True


def test_confirm_quota_override_prompts_and_honors_a_no(monkeypatch):
    monkeypatch.setattr(
        "lyricvideo.gui.load_quota_blocked_until",
        lambda: datetime.now().astimezone() + timedelta(hours=1),
    )
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda title, msg: False)

    assert LyricVideoGUI._confirm_quota_override_if_blocked(_gui_stub()) is False


def test_confirm_quota_override_prompts_and_honors_a_yes(monkeypatch):
    monkeypatch.setattr(
        "lyricvideo.gui.load_quota_blocked_until",
        lambda: datetime.now().astimezone() + timedelta(hours=1),
    )
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda title, msg: True)

    assert LyricVideoGUI._confirm_quota_override_if_blocked(_gui_stub()) is True


def test_start_retry_upload_aborts_without_uploading_when_the_owner_declines_the_prompt(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _must_not_run)
    monkeypatch.setattr("lyricvideo.gui._retry_pending_uploads", _must_not_run)
    stub = _gui_stub(_confirm_quota_override_if_blocked=lambda: False)

    LyricVideoGUI._start_retry_upload(stub, ["song-a"])  # must not raise, must not start a thread


def test_check_youtube_comments_aborts_when_the_owner_declines_the_prompt(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _must_not_run)
    stub = _gui_stub(_confirm_quota_override_if_blocked=lambda: False)

    LyricVideoGUI._on_check_youtube_comments(stub)  # must not raise, must not start a thread


def test_check_youtube_comments_proceeds_when_the_owner_confirms(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: None)
    ran = []
    stub = _gui_stub(
        _confirm_quota_override_if_blocked=lambda: True,
        _check_youtube_comments_worker=lambda **k: ran.append(k),
    )

    LyricVideoGUI._on_check_youtube_comments(stub)

    assert ran == [{"manual": True}]          # Check Now asks for the result message


def test_approve_reply_aborts_without_posting_when_the_owner_declines_the_prompt(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _must_not_run)
    monkeypatch.setattr("lyricvideo.gui.post_reply", _must_not_run)
    stub = _gui_stub(_confirm_quota_override_if_blocked=lambda: False)
    reply = PendingReply(
        comment_id="c1", video_id="v1", author="fan", comment_text="wrong chord at 1:02?",
        draft_reply="Thanks!", is_error_report=True,
    )
    text_box = SimpleNamespace(get=lambda start, end: "Thanks!\n")

    LyricVideoGUI._on_approve_reply(stub, reply, text_box)  # must not raise, must not post


def test_approve_comment_aborts_without_posting_when_the_owner_declines_the_prompt(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _must_not_run)
    monkeypatch.setattr("lyricvideo.gui.post_top_level_comment", _must_not_run)
    stub = _gui_stub(_confirm_quota_override_if_blocked=lambda: False)
    comment = PendingComment(video_id="v1", song_title="Song", draft_text="Thanks for watching!")
    text_box = SimpleNamespace(get=lambda start, end: "Thanks for watching!\n")

    LyricVideoGUI._on_approve_comment(stub, comment, text_box)  # must not raise, must not post


def test_approve_reply_saves_a_quota_cooldown_on_a_fresh_quota_exceeded_error(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr(
        "lyricvideo.gui.post_reply",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("quota exceeded")),
    )
    monkeypatch.setattr("lyricvideo.gui.is_quota_exceeded_error", lambda e: True)
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: None)
    saved = []
    monkeypatch.setattr("lyricvideo.gui.save_quota_blocked_until", lambda dt: saved.append(dt))
    stub = _gui_stub()
    reply = PendingReply(
        comment_id="c1", video_id="v1", author="fan", comment_text="wrong chord at 1:02?",
        draft_reply="Thanks!", is_error_report=True,
    )
    text_box = SimpleNamespace(get=lambda start, end: "Thanks!\n")

    LyricVideoGUI._on_approve_reply(stub, reply, text_box)

    assert len(saved) == 1


def test_youtube_status_text_skips_the_api_call_while_quota_blocked(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr(
        "lyricvideo.gui.load_quota_blocked_until",
        lambda: datetime.now(timezone.utc) + timedelta(hours=6),  # was a hardcoded date that expired 2026-09-19
    )
    monkeypatch.setattr(
        "lyricvideo.gui.youtube_auth.get_channel_title",
        _must_not_run,
    )
    stub = _gui_stub()

    text = LyricVideoGUI._youtube_status_text(stub)

    assert text.startswith("YouTube: quota exceeded")


def test_youtube_status_text_saves_a_cooldown_on_a_fresh_quota_exceeded_error(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.load_quota_blocked_until", lambda: None)
    monkeypatch.setattr(
        "lyricvideo.gui.youtube_auth.get_channel_title",
        lambda creds: (_ for _ in ()).throw(RuntimeError("quota exceeded")),
    )
    monkeypatch.setattr("lyricvideo.gui.is_quota_exceeded_error", lambda e: True)
    saved = []
    monkeypatch.setattr("lyricvideo.gui.save_quota_blocked_until", lambda dt: saved.append(dt))
    stub = _gui_stub(settings=Settings(youtube_quota_retry_hours=6))

    text = LyricVideoGUI._youtube_status_text(stub)

    assert text.startswith("YouTube: quota exceeded")
    assert len(saved) == 1


def test_check_youtube_comments_worker_stops_and_saves_a_cooldown_on_quota_exceeded(tmp_path, monkeypatch):
    """One video's comment-check hitting quota means every other video would
    fail identically right now -- stop the whole scan instead of hammering
    the API for each remaining one (2026-09-18)."""
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    monkeypatch.setattr("lyricvideo.gui.anthropic.Anthropic", lambda: "fake-anthropic-client")
    for slug in ("song-a", "song-b"):
        work_dir = tmp_path / "work" / slug
        work_dir.mkdir(parents=True)
        save_youtube_state(work_dir, YoutubeState(video_id=slug, uploaded_at="2026-01-01T00:00:00", title="t"))
    monkeypatch.setattr(
        "lyricvideo.gui._video_comment_stats",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("quota exceeded")),
    )
    monkeypatch.setattr("lyricvideo.gui.list_new_comments", _must_not_run)
    monkeypatch.setattr("lyricvideo.gui.is_quota_exceeded_error", lambda e: True)
    saved = []
    monkeypatch.setattr("lyricvideo.gui.save_quota_blocked_until", lambda dt: saved.append(dt))
    stub = _gui_stub(settings=Settings(youtube_quota_retry_hours=6), _render_pending_replies=lambda: None)

    LyricVideoGUI._check_youtube_comments_worker(stub)

    assert len(saved) == 1


def test_check_youtube_comments_worker_stops_at_the_first_comment_read_that_hits_quota(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: "fake-credentials")
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: "fake-youtube-client")
    for slug in ("song-a", "song-b"):
        work_dir = tmp_path / "work" / slug
        work_dir.mkdir(parents=True)
        save_youtube_state(work_dir, YoutubeState(video_id=slug, uploaded_at="2026-01-01T00:00:00", title="t"))
    monkeypatch.setattr("lyricvideo.gui._video_comment_stats",
                        lambda client, ids: {vid: (True, 2) for vid in ids})
    read = []

    def quota_read(client, video_id, seen, own_channel=""):
        read.append(video_id)
        raise RuntimeError("quota exceeded")

    monkeypatch.setattr("lyricvideo.gui.list_new_comments", quota_read)
    monkeypatch.setattr("lyricvideo.gui.is_quota_exceeded_error", lambda e: True)
    saved = []
    monkeypatch.setattr("lyricvideo.gui.save_quota_blocked_until", lambda dt: saved.append(dt))

    LyricVideoGUI._check_youtube_comments_worker(_gui_stub(settings=Settings(youtube_quota_retry_hours=6)))

    assert read == ["song-a"] and len(saved) == 1              # song-b never read: it would fail the same way


def test_youtube_periodic_tick_skips_comment_check_and_retry_while_quota_blocked(monkeypatch):
    monkeypatch.setattr(
        "lyricvideo.gui.load_quota_blocked_until",
        lambda: datetime.now().astimezone() + timedelta(hours=1),
    )
    ran = []
    stub = _gui_stub(
        _youtube_status_text=lambda: "YouTube: quota exceeded, retrying after 2026-09-19 06:00",
        _check_youtube_comments_worker=lambda: ran.append("comments"),
        _retry_pending_uploads_if_due=lambda: ran.append("retry"),
        youtube_status_var=SimpleNamespace(set=lambda text: None),
    )

    LyricVideoGUI._youtube_periodic_tick(stub)

    assert ran == []


def test_youtube_periodic_tick_still_updates_the_status_label_while_quota_blocked(monkeypatch):
    """_youtube_status_text() itself makes no real API call while blocked, so
    it's safe (and useful, so the label doesn't go stale) to keep calling it
    every tick even during a cooldown."""
    monkeypatch.setattr(
        "lyricvideo.gui.load_quota_blocked_until",
        lambda: datetime.now().astimezone() + timedelta(hours=1),
    )
    set_values = []
    stub = _gui_stub(
        _youtube_status_text=lambda: "YouTube: quota exceeded, retrying after 2026-09-19 06:00",
        _check_youtube_comments_worker=_must_not_run,
        _retry_pending_uploads_if_due=_must_not_run,
        youtube_status_var=SimpleNamespace(set=lambda text: set_values.append(text)),
    )

    LyricVideoGUI._youtube_periodic_tick(stub)

    assert set_values == ["YouTube: quota exceeded, retrying after 2026-09-19 06:00"]


def test_youtube_periodic_tick_runs_normally_when_not_blocked(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.load_quota_blocked_until", lambda: None)
    ran = []
    stub = _gui_stub(
        _youtube_status_text=lambda: "YouTube: connected as Test Channel",
        _check_youtube_comments_worker=lambda: ran.append("comments"),
        _retry_pending_uploads_if_due=lambda: ran.append("retry"),
        youtube_status_var=SimpleNamespace(set=lambda text: None),
    )

    LyricVideoGUI._youtube_periodic_tick(stub)

    assert ran == ["comments", "retry"]


def test_generate_refuses_a_missing_audio_file_before_starting_anything(monkeypatch, tmp_path):
    """A typo'd or moved path used to surface only minutes later as an
    obscure Demucs/ffmpeg failure deep in the log."""
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append((title, msg)))
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _must_not_run)

    stub = _gui_stub(
        _running=False,
        title_var=SimpleNamespace(get=lambda: "Song"),
        audio_var=SimpleNamespace(get=lambda: str(tmp_path / "gone.mp3")),
        work_dir_var=SimpleNamespace(get=lambda: "", set=_must_not_run),
    )
    LyricVideoGUI._on_generate(stub)

    assert [title for title, _ in shown] == ["Audio file not found"]
    assert str(tmp_path / "gone.mp3") in shown[0][1]


def test_redo_refuses_when_the_original_audio_file_is_gone(monkeypatch, tmp_path):
    """The redo re-reads the original audio (sidecar lyrics, final render);
    if the owner moved it since, fail with the path up front -- before
    backing anything up or starting a run that would die at render time."""
    monkeypatch.setattr("lyricvideo.gui.load_redo_inputs", lambda song_dir: (tmp_path / "gone.mp3", "Angie"))
    monkeypatch.setattr("lyricvideo.gui.backup_song_outputs", _must_not_run)
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", _must_not_run)
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _must_not_run)
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append((title, msg)))

    stub = _gui_stub(_running=False, redo_song_var=SimpleNamespace(get=lambda: "angie"))
    LyricVideoGUI._on_redo(stub)

    assert [title for title, _ in shown] == ["Original audio file not found"]
    assert str(tmp_path / "gone.mp3") in shown[0][1]
    assert "Angie" in shown[0][1]


def test_on_redo_passes_the_easy_chord_checkbox_through_to_the_worker_thread(monkeypatch, tmp_path):
    """Owner, 2026-09-23: the per-Redo "Easy Chords" checkbox must reach the worker thread as
    force_easy_chord, so a redo can build the capo variant for one song without touching the global
    Settings toggle."""
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
    audio_path = tmp_path / "angie.mp3"
    audio_path.write_bytes(b"fake")
    monkeypatch.setattr("lyricvideo.gui.load_redo_inputs", lambda song_dir: (audio_path, "Angie"))
    monkeypatch.setattr("lyricvideo.gui.backup_song_outputs", lambda *a, **k: None)
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda *a, **k: True)
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)

    calls = []
    button = SimpleNamespace(configure=lambda **kw: None)
    stub = _gui_stub(
        _running=False,
        redo_song_var=SimpleNamespace(get=lambda: "angie"),
        redo_new_images_var=SimpleNamespace(get=lambda: False),
        redo_easy_chord_var=SimpleNamespace(get=lambda: True),
        generate_button=button, redo_button=button, batch_button=button,
        status_var=SimpleNamespace(set=lambda v: None),
        progress_bar=SimpleNamespace(set=lambda v: None),
        _clear_log=lambda: None,
        _run_worker=lambda *a, **k: calls.append((a, k)),
        _poll_queue=lambda: None,
    )

    LyricVideoGUI._on_redo(stub)

    assert calls == [
        ((audio_path, tmp_path / "work" / "angie", "Angie", "fetch_lyrics"),
         {"force_easy_chord": True, "fresh_images": False}),
    ]


def test_retry_upload_refuses_when_nothing_is_selected(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _must_not_run)
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append((title, msg)))

    stub = _gui_stub(_running=False, retry_upload_song_var=SimpleNamespace(get=lambda: "  "))
    LyricVideoGUI._on_retry_upload(stub)

    assert [title for title, _ in shown] == ["No song selected"]


def test_retry_upload_confirms_before_re_uploading_an_already_uploaded_song(monkeypatch):
    monkeypatch.setattr(
        "lyricvideo.gui.load_youtube_state",
        lambda work_dir: YoutubeState(video_id="abc", uploaded_at="2026-01-01T00:00:00", title="t"),
    )
    asked = []
    monkeypatch.setattr(
        "lyricvideo.gui.messagebox.askyesno", lambda title, msg: asked.append((title, msg)) or False,
    )
    started = []

    stub = _gui_stub(
        _running=False,
        retry_upload_song_var=SimpleNamespace(get=lambda: "angie"),
        _start_retry_upload=lambda slugs: started.append(slugs),
    )
    LyricVideoGUI._on_retry_upload(stub)

    assert len(asked) == 1
    assert started == []  # declined -- must not proceed


def test_retry_upload_proceeds_after_confirming_an_already_uploaded_song(monkeypatch):
    monkeypatch.setattr(
        "lyricvideo.gui.load_youtube_state",
        lambda work_dir: YoutubeState(video_id="abc", uploaded_at="2026-01-01T00:00:00", title="t"),
    )
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda title, msg: True)
    started = []

    stub = _gui_stub(
        _running=False,
        retry_upload_song_var=SimpleNamespace(get=lambda: "angie"),
        _start_retry_upload=lambda slugs, **kw: started.append((slugs, kw)),
    )
    LyricVideoGUI._on_retry_upload(stub)

    assert started == [(["angie"], {"allow_reupload": True})]   # the owner's confirmed duplicate, never re-checked away


def test_retry_upload_skips_confirmation_for_a_never_uploaded_song(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.load_youtube_state", lambda work_dir: None)
    monkeypatch.setattr("lyricvideo.gui._state_file_exists", lambda work_dir: False)   # never the real work/angie
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", _must_not_run)
    started = []

    stub = _gui_stub(
        _running=False,
        retry_upload_song_var=SimpleNamespace(get=lambda: "angie"),
        _start_retry_upload=lambda slugs: started.append(slugs),
    )
    LyricVideoGUI._on_retry_upload(stub)

    assert started == [["angie"]]


def test_retry_upload_all_shows_a_summary_and_refreshes_the_lists(monkeypatch, tmp_path):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
    monkeypatch.setattr(
        "lyricvideo.gui._retry_pending_uploads",
        lambda work_root, settings, slugs, force=False, **kw: {
            "succeeded": ["song-a"], "failed": [("song-b", "RuntimeError: boom")],
        },
    )
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showinfo", lambda title, msg: shown.append((title, msg)))
    button_states = []
    refreshed = []

    stub = _gui_stub(
        _running=False,
        retry_upload_button=SimpleNamespace(configure=lambda **kw: button_states.append(("upload", kw))),
        upload_selected_button=SimpleNamespace(configure=lambda **kw: button_states.append(("upload_selected", kw))),
        _refresh_retry_upload_options=lambda: refreshed.append(True),
    )
    stub._on_retry_upload_done = lambda results: LyricVideoGUI._on_retry_upload_done(stub, results)
    LyricVideoGUI._start_retry_upload(stub, None)

    assert shown == [(
        "Retry upload results",
        "Uploaded 1 song(s).\n1 failed:\n  song-b: RuntimeError: boom",
    )]
    assert ("upload", {"state": "disabled"}) in button_states
    assert ("upload_selected", {"state": "disabled"}) in button_states
    assert refreshed == [True]


def test_upload_selected_pending_refuses_when_nothing_is_checked(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _must_not_run)
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append((title, msg)))

    stub = _gui_stub(_running=False, _pending_upload_vars={"song-a": SimpleNamespace(get=lambda: False)})
    LyricVideoGUI._on_upload_selected_pending(stub)

    assert [title for title, _ in shown] == ["No songs selected"]


def test_upload_selected_pending_uploads_only_the_checked_songs(monkeypatch):
    started = []
    stub = _gui_stub(
        _running=False,
        _pending_upload_vars={
            "song-a": SimpleNamespace(get=lambda: True),
            "song-b": SimpleNamespace(get=lambda: False),
            "song-c": SimpleNamespace(get=lambda: True),
        },
        _start_retry_upload=lambda slugs: started.append(slugs),
    )
    LyricVideoGUI._on_upload_selected_pending(stub)

    assert started == [["song-a", "song-c"]]


# --- EASY CHORD (capo) backfill: trigger 3 of 3 from the design spec -------------------------------------

def test_generate_selected_easy_chord_backfill_refuses_when_nothing_is_checked(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _must_not_run)
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append((title, msg)))

    stub = _gui_stub(_running=False, _easy_chord_backfill_vars={"song-a": SimpleNamespace(get=lambda: False)})
    LyricVideoGUI._on_generate_selected_easy_chord_backfill(stub)

    assert [title for title, _ in shown] == ["No songs selected"]


def test_generate_selected_easy_chord_backfill_does_nothing_if_declined(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _must_not_run)
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda *a, **k: False)

    stub = _gui_stub(_running=False, _easy_chord_backfill_vars={"song-a": SimpleNamespace(get=lambda: True)})
    LyricVideoGUI._on_generate_selected_easy_chord_backfill(stub)  # must not raise (Thread must_not_run confirms it never starts)


def test_generate_selected_easy_chord_backfill_starts_the_worker_with_only_the_checked_songs(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda *a, **k: True)
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
    button = SimpleNamespace(configure=lambda **kw: None)
    calls = []
    stub = _gui_stub(
        _running=False,
        _easy_chord_backfill_vars={
            "song-a": SimpleNamespace(get=lambda: True),
            "song-b": SimpleNamespace(get=lambda: False),
        },
        generate_button=button, redo_button=button, batch_button=button,
        generate_easy_chord_backfill_button=button,
        status_var=SimpleNamespace(set=lambda v: None),
        progress_bar=SimpleNamespace(set=lambda v: None),
        _clear_log=lambda: None,
        _run_easy_chord_backfill_worker=lambda slugs: calls.append(slugs),
        _poll_queue=lambda: None,
    )

    LyricVideoGUI._on_generate_selected_easy_chord_backfill(stub)

    assert calls == [["song-a"]]
    assert stub._running is True


def test_run_easy_chord_backfill_worker_tolerates_one_songs_failure_and_reports_both(monkeypatch):
    """One bad song must never abort the rest -- same convention as _run_batch_worker."""
    built = []

    def fake_build_capo_variant(work_dir, **kwargs):
        built.append(work_dir.name)
        if work_dir.name == "bad-song":
            raise RuntimeError("boom")
        return work_dir / f"{work_dir.name}-easychords.mp4"

    monkeypatch.setattr("lyricvideo.gui.build_capo_variant", fake_build_capo_variant)
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", Path("/repo"))
    stub = _gui_stub(_queue=queue.Queue())

    LyricVideoGUI._run_easy_chord_backfill_worker(stub, ["good-song", "bad-song"])

    assert built == ["good-song", "bad-song"]
    messages = []
    while not stub._queue.empty():
        messages.append(stub._queue.get_nowait())
    done_kind, results = messages[-1]
    assert done_kind == "easy_chord_backfill_done"
    assert results["succeeded"] == ["good-song"]
    assert results["failed"][0][0] == "bad-song" and "boom" in results["failed"][0][1]


def test_easy_chord_backfill_done_resets_running_state_and_reports_a_summary(monkeypatch):
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showinfo", lambda title, msg: shown.append((title, msg)))
    button_states = []
    button = SimpleNamespace(configure=lambda **kw: button_states.append(kw))
    stub = _gui_stub(
        _running=True,
        generate_button=button, redo_button=button, batch_button=button,
        generate_easy_chord_backfill_button=button,
        status_var=SimpleNamespace(set=lambda v: None),
        progress_bar=SimpleNamespace(set=lambda v: None),
        _invalidate_easy_chord_backfill_list=lambda: None,
        _refresh_retry_upload_options=lambda: None,
    )

    LyricVideoGUI._on_easy_chord_backfill_done(stub, {"succeeded": ["a"], "failed": [("b", "RuntimeError: boom")]})

    assert stub._running is False
    assert {"state": "normal"} in button_states
    assert "Built 1 EASY CHORD version(s)." in shown[0][1]
    assert "b: RuntimeError: boom" in shown[0][1]


class _FakeBooleanVar:
    def __init__(self, value: bool):
        self._value = value

    def get(self) -> bool:
        return self._value

    def set(self, value: bool) -> None:
        self._value = value


def test_toggle_pending_select_all_sets_every_checkbox(monkeypatch):
    var_a = _FakeBooleanVar(False)
    var_b = _FakeBooleanVar(False)
    stub = _gui_stub(
        pending_select_all_var=SimpleNamespace(get=lambda: True),
        _pending_upload_vars={"song-a": var_a, "song-b": var_b},
    )
    LyricVideoGUI._on_toggle_pending_select_all(stub)

    assert var_a.get() is True
    assert var_b.get() is True


def test_watch_song_shows_error_when_not_rendered_yet(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.song_video_path", lambda work_dir: None)
    opened = []
    monkeypatch.setattr("lyricvideo.gui._open_with_default_app", lambda path: opened.append(path))
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append((title, msg)))

    stub = _gui_stub()
    LyricVideoGUI._on_watch_song(stub, "angie")

    assert opened == []
    assert [title for title, _ in shown] == ["No video yet"]


def test_watch_song_opens_the_rendered_video(monkeypatch, tmp_path):
    video_path = tmp_path / "angie.mp4"
    monkeypatch.setattr("lyricvideo.gui.song_video_path", lambda work_dir: video_path)
    opened = []
    monkeypatch.setattr("lyricvideo.gui._open_with_default_app", lambda path: opened.append(path))
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", _must_not_run)

    stub = _gui_stub()
    LyricVideoGUI._on_watch_song(stub, "angie")

    assert opened == [video_path]


def test_watch_song_shows_error_when_the_default_app_fails_to_open(monkeypatch, tmp_path):
    video_path = tmp_path / "angie.mp4"
    monkeypatch.setattr("lyricvideo.gui.song_video_path", lambda work_dir: video_path)

    def failing_open(path):
        raise OSError("no player registered")

    monkeypatch.setattr("lyricvideo.gui._open_with_default_app", failing_open)
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append((title, msg)))

    stub = _gui_stub()
    LyricVideoGUI._on_watch_song(stub, "angie")

    assert [title for title, _ in shown] == ["Could not open video"]


def test_remove_song_does_nothing_when_declined(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda title, msg: False)
    monkeypatch.setattr("lyricvideo.gui.dismiss_song", _must_not_run)

    stub = _gui_stub(_drop_list_row=_must_not_run, _refresh_song_list=_must_not_run)
    LyricVideoGUI._on_remove_song(stub, "pending", "angie")


def test_remove_song_dismisses_and_drops_just_that_row_of_just_that_list(monkeypatch):
    """Issue #7: Remove used to rebuild the whole list (every row's widgets) to hide one song; now just that one row goes,
    from just that list -- no rescan."""
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda title, msg: True)
    dismissed = []
    monkeypatch.setattr("lyricvideo.gui.dismiss_song", lambda list_name, slug: dismissed.append((list_name, slug)))
    dropped = []

    stub = _gui_stub(_drop_list_row=lambda list_name, slug: dropped.append((list_name, slug)),
                     _refresh_song_list=_must_not_run)
    LyricVideoGUI._on_remove_song(stub, "pending", "angie")

    assert dismissed == [("pending", "angie")]
    assert dropped == [("pending", "angie")]


def test_the_redo_list_scan_leaves_out_songs_removed_from_it(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.list_redoable_songs", lambda work_root: ["angie", "crazy", "hidden"])
    monkeypatch.setattr("lyricvideo.gui.load_dismissed", lambda list_name: {"hidden"} if list_name == "redo" else set())

    assert LyricVideoGUI._scan_redo_list(_gui_stub()) == {"songs": ["angie", "crazy"]}


def test_the_upload_list_scan_labels_each_song_and_says_how_many_are_hidden(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.list_uploadable_songs", lambda work_root: ["angie", "hidden"])
    monkeypatch.setattr("lyricvideo.gui.list_rendered_songs", lambda work_root: ["angie", "crazy", "hidden"])
    monkeypatch.setattr("lyricvideo.gui.load_dismissed", lambda list_name: {"hidden"} if list_name == "upload" else set())
    monkeypatch.setattr("lyricvideo.gui.upload_label", lambda work_dir: f"{work_dir.name} (label)")
    stub = _gui_stub(settings=Settings(timing_pass_percent=95))
    stub._uploadable_songs = lambda: LyricVideoGUI._uploadable_songs(stub)
    stub._song_label = lambda list_name, song: LyricVideoGUI._song_label(stub, list_name, song)

    data = LyricVideoGUI._scan_upload_list(stub)

    assert data == {"songs": ["angie"], "labels": {"angie": "angie (label)"}, "note": "1 video hidden: below 95%"}


def test_the_pending_uploads_list_is_refreshed_through_the_background_loader(monkeypatch):
    refreshed = []
    stub = _gui_stub(_refresh_song_list=lambda list_name: refreshed.append(list_name))
    LyricVideoGUI._refresh_pending_uploads_list(stub)

    assert refreshed == ["pending"]


def test_refresh_retry_upload_options_invalidates_rather_than_rebuilds_directly(monkeypatch):
    """Real owner complaint, 2026-09-15: rebuilding the (possibly closed,
    never-opened) Upload-to-YouTube and Pending lists directly after every
    upload was the same expensive CTk-widget-construction cost as the
    launch-time slowness fixed the same day, just re-triggered by a
    different event -- freezing the window for a stretch even when nobody
    had those lists open. _invalidate_*_list() defers the actual rebuild
    unless that section is currently expanded. Issue #7 review: Redo (a
    finished run adds a song), Pending Engagement Comments (each upload
    drafts one) and the EASY CHORD candidates go stale the same way."""
    button_states = []
    invalidated = []
    stub = _gui_stub(
        retry_upload_button=SimpleNamespace(configure=lambda **kw: button_states.append(("upload", kw))),
        upload_selected_button=SimpleNamespace(configure=lambda **kw: button_states.append(("selected", kw))),
        _invalidate_upload_list=lambda: invalidated.append("upload"),
        _invalidate_pending_list=lambda: invalidated.append("pending"),
        _invalidate_flagged_list=lambda: invalidated.append("flagged"),
        _invalidate_redo_list=lambda: invalidated.append("redo"),
        _invalidate_pending_comments=lambda: invalidated.append("comments"),
        _invalidate_easy_chord_backfill_list=lambda: invalidated.append("easy"),
    )
    LyricVideoGUI._refresh_retry_upload_options(stub)

    assert invalidated == ["upload", "pending", "flagged", "redo", "comments", "easy"]
    assert ("upload", {"state": "normal"}) in button_states
    assert ("selected", {"state": "normal"}) in button_states


def test_redo_flagged_sets_the_redo_dropdown_and_calls_on_redo(monkeypatch):
    calls = []
    stub = _gui_stub(
        redo_song_var=SimpleNamespace(set=lambda slug: calls.append(("set", slug))),
        _on_redo=lambda: calls.append(("on_redo",)),
    )

    LyricVideoGUI._on_redo_flagged(stub, "angie-rolling-stones")

    assert calls == [("set", "angie-rolling-stones"), ("on_redo",)]


def test_upload_anyway_flagged_reuses_the_existing_retry_upload_path(monkeypatch):
    calls = []
    stub = _gui_stub(_start_retry_upload=lambda slugs: calls.append(slugs))

    LyricVideoGUI._on_upload_anyway_flagged(stub, "angie-rolling-stones")

    assert calls == [["angie-rolling-stones"]]


def test_poll_queue_refreshes_retry_upload_options_on_each_batch_item_done():
    """Real gap found 2026-09-18: a 100-song Batch run only refreshed the
    Pending/Flagged/Upload lists once, at the very end -- a song flagged
    for lyrics review mid-batch wouldn't show up until the whole batch
    finished. _run_batch_worker now emits one "batch_item_done" per
    completed song specifically so this fires live."""
    refreshed = []
    q = queue.Queue()
    q.put(("batch_item_done", None))
    stub = _gui_stub(
        _queue=q, _running=False, _refresh_retry_upload_options=lambda: refreshed.append(True),
    )

    LyricVideoGUI._poll_queue(stub)

    assert refreshed == [True]


class _RecordingRoot:
    """Stands in for the real Tk root's after(): records the call instead of firing it, so a test can assert a
    reschedule was requested without recursing forever (unlike _ImmediateRoot, which would fire it straight back
    into the same broken handler)."""

    def __init__(self):
        self.after_calls = []

    def after(self, delay, callback, *args):
        self.after_calls.append((delay, callback, args))


def test_poll_queue_keeps_polling_even_when_a_queued_messages_handler_raises():
    """Real incident, 2026-09-22: a Batch finished, but the owner's window kept insisting a video was "still
    being generated" when they tried to close it. Rebuilding an OPEN review list (invalidate() -> populate_now(),
    triggered by the routine post-item _refresh_retry_upload_options() call) threw partway through the batch;
    _poll_queue had no protection around that, so the exception killed this recurring
    root.after(100, self._poll_queue) chain right there -- no later tick ever ran to read the batch's own
    eventual "batch_done" message, so self._running was never reset to False even though the pipeline itself had
    long since finished. A single message's handler failing must never stop the poll loop."""
    q = queue.Queue()
    q.put(("batch_item_done", None))

    def _broken_refresh():
        raise RuntimeError("boom")

    stub = _gui_stub(
        _queue=q, _running=True, _refresh_retry_upload_options=_broken_refresh, _poll_queue="SENTINEL",
    )
    stub.root = _RecordingRoot()

    LyricVideoGUI._poll_queue(stub)

    assert stub.root.after_calls == [(100, "SENTINEL", ())]


def test_run_batch_worker_releases_memory_after_every_item_success_or_failure(monkeypatch):
    """Real incident, 2026-09-18: earlyoom killed the app on song #24 of an
    overnight 100-song Batch run after memory crept up across dozens of
    songs in this one long-lived process. release_memory() must run after
    EVERY item -- including one that raises -- not just the ones that
    succeed, since a failed song can still have allocated real memory
    before failing."""
    released = []
    monkeypatch.setattr("lyricvideo.gui.release_memory", lambda: released.append(True))
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", lambda work_dir, settings, work_root=None: None)

    def fake_run_pipeline(audio_path, work_dir, title, **kwargs):
        if title == "Bad Song":
            raise RuntimeError("boom")

    monkeypatch.setattr("lyricvideo.gui.run_pipeline", fake_run_pipeline)

    items = [
        BatchItem(audio_path=Path("a.mp3"), title="Good Song", work_dir=Path("work/good"), already_done=False),
        BatchItem(audio_path=Path("b.mp3"), title="Bad Song", work_dir=Path("work/bad"), already_done=False),
    ]
    stub = _gui_stub(_queue=queue.Queue(), settings=Settings())

    LyricVideoGUI._run_batch_worker(stub, items)

    assert released == [True, True]


def test_the_batch_stops_when_lrclib_is_down(monkeypatch):
    """2026-10-31: lrclib's outage sent every song of a Batch to NetEase (wrong songs). Every later song would fail the
    same way, so the Batch stops and says how to pick up again."""
    from lyricvideo.fetch_lyrics import LyricsSourceDown
    monkeypatch.setattr("lyricvideo.gui.release_memory", lambda: None)
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", lambda work_dir, settings, work_root=None: None)
    ran = []

    def fake_run_pipeline(audio_path, work_dir, title, **kwargs):
        ran.append(title)
        if title == "Nebraska":
            raise LyricsSourceDown("lrclib.net is not answering (HTTP 502)")

    monkeypatch.setattr("lyricvideo.gui.run_pipeline", fake_run_pipeline)
    items = [BatchItem(audio_path=Path(f"{t}.mp3"), title=t, work_dir=Path(f"work/{t}"), already_done=False)
             for t in ("Hungry Heart", "Nebraska", "Independence Day", "The River")]
    stub = _gui_stub(_queue=queue.Queue(), settings=Settings())

    LyricVideoGUI._run_batch_worker(stub, items)

    assert ran == ["Hungry Heart", "Nebraska"]
    messages = []
    while not stub._queue.empty():
        messages.append(stub._queue.get_nowait())
    results = [payload for kind, payload in messages if kind == "batch_done"][0]
    assert results["succeeded"] == ["Hungry Heart"] and results["failed"] == []
    assert results["stopped"] == ("Nebraska", "lrclib.net is not answering (HTTP 502)", 2)


def test_run_batch_worker_resumes_an_interrupted_item_at_its_own_resume_stage(monkeypatch):
    """resolve_batch_items() computes resume_stage="fetch_lyrics" for an item
    whose Demucs stems already exist on disk (interrupted after separate()
    finished) -- _run_batch_worker must actually pass that through to
    run_pipeline for a not-already-done item, not always default to
    "identify" (real owner complaint, 2026-09-18: closing mid-batch left the
    interrupted song with "no way to resume" other than redoing everything,
    including the slowest stage in the whole pipeline)."""
    monkeypatch.setattr("lyricvideo.gui.release_memory", lambda: None)
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", lambda work_dir, settings, work_root=None: None)
    calls = []

    def fake_run_pipeline(audio_path, work_dir, title, **kwargs):
        calls.append(kwargs.get("start_stage"))

    monkeypatch.setattr("lyricvideo.gui.run_pipeline", fake_run_pipeline)

    items = [
        BatchItem(
            audio_path=Path("a.mp3"), title="Fresh Song", work_dir=Path("work/fresh"),
            already_done=False, resume_stage="identify",
        ),
        BatchItem(
            audio_path=Path("b.mp3"), title="Interrupted Song", work_dir=Path("work/interrupted"),
            already_done=False, resume_stage="fetch_lyrics",
        ),
    ]
    stub = _gui_stub(_queue=queue.Queue(), settings=Settings())

    LyricVideoGUI._run_batch_worker(stub, items)

    assert calls == ["identify", "fetch_lyrics"]


def test_on_batch_done_refreshes_retry_upload_options(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.messagebox.showinfo", lambda *a, **k: None)
    refreshed = []
    stub = _gui_stub(
        generate_button=SimpleNamespace(configure=lambda **kw: None),
        redo_button=SimpleNamespace(configure=lambda **kw: None),
        batch_button=SimpleNamespace(configure=lambda **kw: None),
        batch_stop_button=SimpleNamespace(configure=lambda **kw: None),
        progress_bar=SimpleNamespace(set=lambda v: None),
        status_var=SimpleNamespace(set=lambda v: None),
        _refresh_retry_upload_options=lambda: refreshed.append(True),
    )

    LyricVideoGUI._on_batch_done(stub, {"succeeded": ["Angie"], "skipped_already_done": [], "failed": []})

    assert refreshed == [True]


# --- Watch + Edit Lyrics in the review section (owner request, 2026-09-19) -----------------------------

def test_edit_lyrics_button_opens_the_editor_for_that_song():
    opened = []
    stub = _gui_stub(_open_lyrics_editor=lambda slug: opened.append(slug))

    LyricVideoGUI._on_edit_lyrics_flagged(stub, "angie-rolling-stones")

    assert opened == ["angie-rolling-stones"]


def test_saving_from_the_editor_writes_the_owners_lyrics(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
    (tmp_path / "work" / "angie").mkdir(parents=True)
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append(title))
    stub = _gui_stub()

    ok = LyricVideoGUI._save_owner_lyrics_from_editor(stub, "angie", "  first line \n\nsecond line\n")

    assert ok is True and shown == []
    assert (tmp_path / "work" / "angie" / "lyrics_owner.txt").read_text() == "first line\nsecond line\n"


def test_saving_empty_lyrics_from_the_editor_is_refused_with_a_message(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
    (tmp_path / "work" / "angie").mkdir(parents=True)
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, msg: shown.append(title))
    stub = _gui_stub()

    ok = LyricVideoGUI._save_owner_lyrics_from_editor(stub, "angie", "   \n  ")

    assert ok is False and len(shown) == 1
    assert not (tmp_path / "work" / "angie" / "lyrics_owner.txt").exists()


def test_the_upload_section_lists_only_passing_videos_and_says_how_many_are_hidden(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.list_uploadable_songs", lambda work_root: ["a"])
    monkeypatch.setattr("lyricvideo.gui.list_rendered_songs", lambda work_root: ["a", "b", "c"])
    stub = _gui_stub(settings=Settings(timing_pass_percent=95))

    assert LyricVideoGUI._uploadable_songs(stub) == (["a"], "2 videos hidden: below 95%")


def test_the_gate_reads_the_live_pass_mark_so_a_moved_slider_takes_effect_at_once():
    from lyricvideo.timing_gate import pass_share, use_pass_share_from
    stub = _gui_stub(settings=Settings(timing_pass_percent=90))
    try:
        LyricVideoGUI._use_settings_pass_mark(stub)
        assert pass_share() == 0.90
        stub.settings = Settings(timing_pass_percent=95)
        assert pass_share() == 0.95
    finally:
        use_pass_share_from(None)


class _FakeAfterRoot:
    """A root whose after() queues callbacks (after_cancel drops one) until the test fires them -- a Tk event loop in
    miniature, for the debounced Settings preview."""

    def __init__(self):
        self.pending = {}
        self._next = 0

    def after(self, _delay, callback, *args):
        self._next += 1
        self.pending[f"after#{self._next}"] = (callback, args)
        return f"after#{self._next}"

    def after_cancel(self, after_id):
        self.pending.pop(after_id, None)

    def fire_all(self):
        while self.pending:
            after_id = next(iter(self.pending))
            callback, args = self.pending.pop(after_id)
            callback(*args)


def _settings_change_stub(percents, invalidated, previews=None):
    """A settings popup whose slider hands back each of `percents` in turn (a drag)."""
    values = iter(percents)
    previews = [] if previews is None else previews
    stub = _gui_stub(
        _suppress_settings_save=False, settings=Settings(timing_pass_percent=90), _preview_after_id=None,
        _pass_mark_at_open=90, _settings_window_shown=True, _PREVIEW_DELAY_MS=LyricVideoGUI._PREVIEW_DELAY_MS,
        settings_panel=SimpleNamespace(collect=lambda: Settings(timing_pass_percent=next(values))),
        settings_preview=SimpleNamespace(update_preview=lambda settings: previews.append(settings.timing_pass_percent)),
        _invalidate_upload_list=lambda: invalidated.append("upload"),
        _invalidate_pending_list=lambda: invalidated.append("pending"),
        _invalidate_flagged_list=lambda: invalidated.append("flagged"),
        _invalidate_easy_chord_backfill_list=lambda: invalidated.append("easy"),
        _refresh_create_style_choices=lambda: None,
    )
    stub.root = _FakeAfterRoot()
    for name in ("_schedule_settings_preview", "_flush_settings_preview", "_apply_pass_mark_change"):
        setattr(stub, name, (lambda method: lambda *a: method(stub, *a))(getattr(LyricVideoGUI, name)))
    return stub


def _closed_dialog():
    return SimpleNamespace(grab_release=lambda: None, withdraw=lambda: None)


def test_moving_the_pass_mark_refreshes_the_song_lists_once_when_the_settings_popup_closes():
    """Issue #7 review: every 1% step of a pass-mark drag used to rescan and rebuild each OPEN list on the Tk thread (and
    write timing holds into song files for values the owner only passed through). The lists now follow the pass mark
    once, when the popup closes -- the popup is modal, so nobody can look at them in between."""
    invalidated = []
    stub = _settings_change_stub(range(89, 79, -1), invalidated)

    for _ in range(10):
        LyricVideoGUI._on_settings_changed(stub)
    assert stub.settings.timing_pass_percent == 80 and invalidated == []   # the live value is used at once...

    LyricVideoGUI._hide_settings_dialog(stub, _closed_dialog())

    assert sorted(invalidated) == ["easy", "flagged", "pending", "upload"]  # ...and the lists refresh once


def test_changing_some_other_setting_leaves_the_song_lists_alone():
    invalidated = []
    stub = _settings_change_stub([90], invalidated)

    LyricVideoGUI._on_settings_changed(stub)
    LyricVideoGUI._hide_settings_dialog(stub, _closed_dialog())

    assert invalidated == []


def test_a_slider_drag_redraws_the_preview_once_when_it_pauses_not_per_step():
    """Issue #7: each full-resolution preview render took ~55 ms on the Tk thread, per slider event."""
    previews = []
    stub = _settings_change_stub(range(60, 80), [], previews)

    for _ in range(20):
        LyricVideoGUI._on_settings_changed(stub)

    assert previews == [] and len(stub.root.pending) == 1                   # nothing drawn during the drag
    stub.root.fire_all()
    assert previews == [79]                                                 # one render, of the final value


# --- held before the video: how the GUI callers treat it (2026-09-21) ---------------------------------------------------

def _held_error(concern="SET ASIDE FOR REVIEW -- the lyric timing is not precise enough: only 60% ..."):
    from lyricvideo.pipeline import HeldBeforeVideo
    return HeldBeforeVideo(concern)


def test_a_single_run_held_before_its_video_is_reported_as_held_not_as_an_error_or_a_finished_video(monkeypatch):
    def held_pipeline(*a, **k):
        raise _held_error()

    monkeypatch.setattr("lyricvideo.gui.run_pipeline", held_pipeline)
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", _must_not_run)
    stub = _gui_stub(_queue=queue.Queue(), settings=Settings())

    LyricVideoGUI._run_worker(stub, Path("a.mp3"), Path("work/a"), "A", "identify")

    kinds = []
    while not stub._queue.empty():
        kinds.append(stub._queue.get_nowait())
    assert [k for k, _ in kinds if k in ("held", "done", "error")] == ["held"]
    assert "not precise enough" in dict(kinds)["held"]


def test_the_held_message_says_no_video_was_made_shows_the_reason_and_frees_the_buttons(monkeypatch):
    shown, states = [], []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showinfo", lambda title, message, **kw: shown.append((title, message)))
    button = SimpleNamespace(configure=lambda **kw: states.append(kw))
    stub = _gui_stub(
        status_var=SimpleNamespace(set=lambda v: None), _running=True, generate_button=button, redo_button=button,
        batch_button=button, _refresh_retry_upload_options=lambda: None,
    )

    LyricVideoGUI._on_held_before_video(stub, "only 60% of the lines start within half a second")

    assert stub._running is False and states == [{"state": "normal"}] * 3
    assert shown[0][0] == "Held for review" and "No video was made" in shown[0][1] and "60%" in shown[0][1]


def test_a_batch_carries_on_after_a_song_is_held_before_its_video_and_counts_it_separately(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.release_memory", lambda: None)
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", lambda work_dir, settings, work_root=None: None)
    ran = []

    def fake_run_pipeline(audio_path, work_dir, title, **kwargs):
        ran.append(title)
        if title == "Held Song":
            raise _held_error()

    monkeypatch.setattr("lyricvideo.gui.run_pipeline", fake_run_pipeline)
    items = [
        BatchItem(audio_path=Path("a.mp3"), title="Held Song", work_dir=Path("work/held"), already_done=False),
        BatchItem(audio_path=Path("b.mp3"), title="Good Song", work_dir=Path("work/good"), already_done=False),
    ]
    stub = _gui_stub(_queue=queue.Queue(), settings=Settings())

    LyricVideoGUI._run_batch_worker(stub, items)

    assert ran == ["Held Song", "Good Song"]
    messages = []
    while not stub._queue.empty():
        messages.append(stub._queue.get_nowait())
    results = dict(messages)["batch_done"]
    assert results["held"] == ["Held Song"] and results["succeeded"] == ["Good Song"] and results["failed"] == []
    assert [k for k, _ in messages].count("batch_item_done") == 2           # the review list refreshes for the held one too


def test_the_batch_summary_counts_the_songs_held_before_their_video(monkeypatch):
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showinfo", lambda title, message, **kw: shown.append(message))
    button = SimpleNamespace(configure=lambda **kw: None)
    stub = _gui_stub(
        _batch_items=[1], _batch_index=1, status_var=SimpleNamespace(set=lambda v: None),
        progress_bar=SimpleNamespace(set=lambda v: None), generate_button=button, redo_button=button, batch_button=button,
        batch_stop_button=button, _refresh_retry_upload_options=lambda: None,
    )

    LyricVideoGUI._on_batch_done(stub, {"succeeded": ["a"], "failed": [], "held": ["b", "c"]})

    assert "Held for review (no video made): 2" in shown[0]


def test_a_stopped_batch_says_where_it_stopped_and_how_to_pick_up_again(monkeypatch):
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showwarning", lambda title, message, **kw: shown.append((title, message)))
    button = SimpleNamespace(configure=lambda **kw: None)
    stub = _gui_stub(
        _batch_items=[1], _batch_index=1, status_var=SimpleNamespace(set=lambda v: None),
        progress_bar=SimpleNamespace(set=lambda v: None), generate_button=button, redo_button=button, batch_button=button,
        batch_stop_button=button, _refresh_retry_upload_options=lambda: None,
    )

    LyricVideoGUI._on_batch_done(stub, {"succeeded": ["a"], "failed": [],
                                        "stopped": ("Nebraska", "lrclib.net is not answering (HTTP 502)", 7)})

    title, message = shown[0]
    assert title == "Batch stopped" and '"Nebraska" (7 more not started)' in message and "skip done songs" in message


def test_render_anyway_asks_first_then_resumes_at_the_chords_stage_with_the_saved_timing(tmp_path, monkeypatch):
    audio = tmp_path / "song.mp3"
    audio.write_bytes(b"x")
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("lyricvideo.gui.load_redo_inputs", lambda song_dir: (audio, "Hard Song"))
    asked, started = [], []
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda title, message, **kw: asked.append(message) or True)

    class _Thread:
        def __init__(self, target, args, daemon):
            started.append((target, args))

        def start(self):
            pass

    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _Thread)
    button = SimpleNamespace(configure=lambda **kw: None)
    worker = object()
    stub = _gui_stub(
        _running=False, generate_button=button, redo_button=button, batch_button=button,
        status_var=SimpleNamespace(set=lambda v: None), progress_bar=SimpleNamespace(set=lambda v: None),
        _clear_log=lambda: None, _run_worker=worker, _poll_queue=lambda: None,
    )

    LyricVideoGUI._on_render_anyway_flagged(stub, "hard-song")

    assert "Hard Song" in asked[0]
    assert started == [(worker, (audio, tmp_path / "work" / "hard-song", "Hard Song", "detect_chords"))]
    assert stub._last_work_dir == tmp_path / "work" / "hard-song"


# --- Remove: take a song out of Flagged for Lyrics Review (hide only; nothing is deleted) (2026-09-21) --------------------------

def test_songs_the_owner_removed_are_left_out_of_the_review_list(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("lyricvideo.gui.list_flagged_songs", lambda work_root, include_uploaded=False: ["a", "b", "c"])
    monkeypatch.setattr("lyricvideo.gui.load_dismissed", lambda list_name: {"b"} if list_name == "flagged" else {"a"})

    assert LyricVideoGUI._visible_flagged_songs(_gui_stub()) == ["a", "c"]


def _remove_setup(tmp_path, monkeypatch, answer):
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
    song_dir = tmp_path / "work" / "hard-song"
    song_dir.mkdir(parents=True)
    (song_dir / "lyrics_timed.json").write_text("{}", encoding="utf-8")
    asked, hidden, refreshed = [], [], []
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda title, message, **kw: asked.append(message) or answer)
    monkeypatch.setattr("lyricvideo.gui.dismiss_song", lambda list_name, slug: hidden.append((list_name, slug)))
    stub = _gui_stub(
        _drop_list_row=lambda list_name, slug: refreshed.append((list_name, slug)), _invalidate_flagged_list=_must_not_run,
    )
    return stub, song_dir, asked, hidden, refreshed


def test_remove_asks_first_hides_the_song_from_the_review_list_and_deletes_nothing(tmp_path, monkeypatch):
    stub, song_dir, asked, hidden, refreshed = _remove_setup(tmp_path, monkeypatch, answer=True)

    LyricVideoGUI._on_remove_flagged(stub, "hard-song")

    # just that row leaves the list (issue #7: no rescan of the whole review list to hide one song)
    assert "Nothing is deleted" in asked[0] and hidden == [("flagged", "hard-song")] and refreshed == [("flagged", "hard-song")]
    assert (song_dir / "lyrics_timed.json").exists()


def test_saying_no_to_the_remove_prompt_leaves_the_song_in_review(tmp_path, monkeypatch):
    stub, song_dir, asked, hidden, refreshed = _remove_setup(tmp_path, monkeypatch, answer=False)

    LyricVideoGUI._on_remove_flagged(stub, "hard-song")

    assert hidden == [] and refreshed == []


def test_redoing_a_removed_song_brings_it_back_to_review(monkeypatch):
    brought_back = []
    monkeypatch.setattr("lyricvideo.gui.undismiss_song", lambda list_name, slug: brought_back.append((list_name, slug)))
    monkeypatch.setattr("lyricvideo.gui.run_pipeline", lambda *a, **k: Path("work/a/a.mp4"))
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", lambda work_dir, settings, work_root=None: None)
    stub = _gui_stub(_queue=queue.Queue(), settings=Settings())

    LyricVideoGUI._run_worker(stub, Path("a.mp3"), Path("work/a"), "A", "fetch_lyrics")

    assert brought_back == [("flagged", "a")]


def test_run_worker_force_easy_chord_overrides_the_setting_for_this_one_run_only(monkeypatch):
    """Owner, 2026-09-23: "i could redo a song with easy chords checked.. it would redo that song with the
    capo and easy chords" -- a per-Redo request must work even when the global Settings toggle is off, and
    must never flip that global toggle itself (self.settings stays untouched -- a later plain Redo/Generate
    must not silently inherit it)."""
    captured = {}
    monkeypatch.setattr(
        "lyricvideo.gui.run_pipeline",
        lambda *a, **k: captured.setdefault("settings", k["settings"]) or Path("work/a/a.mp4"),
    )
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", lambda work_dir, settings, work_root=None: None)
    monkeypatch.setattr("lyricvideo.gui.undismiss_song", lambda list_name, slug: None)
    stub = _gui_stub(_queue=queue.Queue(), settings=Settings(generate_easy_chord_versions=False))

    LyricVideoGUI._run_worker(stub, Path("a.mp3"), Path("work/a"), "A", "fetch_lyrics", force_easy_chord=True)

    assert captured["settings"].generate_easy_chord_versions is True
    assert stub.settings.generate_easy_chord_versions is False  # the shared object itself is untouched


def test_run_worker_without_force_easy_chord_passes_settings_through_unchanged(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "lyricvideo.gui.run_pipeline",
        lambda *a, **k: captured.setdefault("settings", k["settings"]) or Path("work/a/a.mp4"),
    )
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", lambda work_dir, settings, work_root=None: None)
    monkeypatch.setattr("lyricvideo.gui.undismiss_song", lambda list_name, slug: None)
    stub = _gui_stub(_queue=queue.Queue(), settings=Settings(generate_easy_chord_versions=False))

    LyricVideoGUI._run_worker(stub, Path("a.mp3"), Path("work/a"), "A", "fetch_lyrics")

    assert captured["settings"] is stub.settings


def test_a_batch_that_regenerates_a_removed_song_brings_it_back_to_review(monkeypatch):
    brought_back = []
    monkeypatch.setattr("lyricvideo.gui.undismiss_song", lambda list_name, slug: brought_back.append((list_name, slug)))
    monkeypatch.setattr("lyricvideo.gui.release_memory", lambda: None)
    monkeypatch.setattr("lyricvideo.gui.run_pipeline", lambda *a, **k: None)
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", lambda work_dir, settings, work_root=None: None)
    monkeypatch.setattr("lyricvideo.gui.backup_song_outputs", lambda *a, **k: None)
    items = [BatchItem(audio_path=Path("a.mp3"), title="A", work_dir=Path("work/a"), already_done=True)]

    LyricVideoGUI._run_batch_worker(_gui_stub(_queue=queue.Queue(), settings=Settings()), items)

    assert brought_back == [("flagged", "a")]


# --- the review rows must never crop a button, however narrow the window (owner, 2026-09-21: "upload anyway is cropped out") ---

def _widest_button_row(frame):
    """Requested width of the widest frame that holds buttons directly (so a row that would not fit is caught)."""
    import customtkinter as ctk
    widest = 0
    stack = [frame]
    while stack:
        widget = stack.pop()
        children = widget.winfo_children()
        buttons = [c for c in children if isinstance(c, ctk.CTkButton)]
        if buttons:
            widest = max(widest, sum(b.winfo_reqwidth() + 6 for b in buttons))
        stack.extend(children)
    return widest


@pytest.mark.parametrize("has_video, on_youtube", [(True, False), (False, False), (True, True)])
def test_no_row_of_review_buttons_is_wider_than_a_narrow_window_can_show(tmp_path, monkeypatch, has_video, on_youtube):
    import customtkinter as ctk
    from lyricvideo.pipeline import HELD_MARKER
    try:
        root = _new_ctk_root(ctk)
    except Exception:
        pytest.skip("no display available for a real window")
    try:
        root.withdraw()
        monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
        song_dir = tmp_path / "work" / "hard-song"
        song_dir.mkdir(parents=True)
        from lyricvideo.models import Song, save_song
        save_song(Song(title="Hard Song", audio_path="a.mp3", lyrics_accuracy_concern="x"), song_dir / "lyrics_timed.json")
        if has_video:
            (song_dir / "hard-song.mp4").write_bytes(b"video")
        else:
            (song_dir / HELD_MARKER).write_text("{}", encoding="utf-8")
        if on_youtube:
            save_youtube_state(song_dir, YoutubeState(video_id="abc", uploaded_at="2026-09-01T00:00:00+00:00", title="t"))
        frame = ctk.CTkFrame(root)
        frame.pack()
        stub = SimpleNamespace(_review_panes={}, _song_views={})

        LyricVideoGUI._build_flagged_details(stub, frame)
        stub._review_panes["flagged"].rows["hard-song"] = LyricVideoGUI._flagged_row_data(stub, "hard-song")
        LyricVideoGUI._show_flagged_details(stub, "hard-song")
        root.update_idletasks()

        assert 0 < _widest_button_row(frame) <= 480
        states = {key: button.cget("state") for key, button in stub._review_panes["flagged"].buttons.items()}
        assert states["mark_verified"] == states["upload_anyway"] == ("normal" if has_video and not on_youtube else "disabled")
        assert states["render_anyway"] == ("disabled" if has_video else "normal")
        assert states["rebuild_easy"] == "disabled"                          # only for an EASY CHORD version
    finally:
        root.destroy()


# --- a popup's own window-close button must actually close it (owner, 2026-09-22: "the popups didnt close
# either.. nothing did" -- CLAUDE.md's own 9-10 history already found this exact failure mode once: Tk does
# nothing when a window's close button is clicked unless the app explicitly binds WM_DELETE_WINDOW) ---

def _find_all(widget, cls) -> list:
    """Every descendant of widget (any depth) that is an instance of cls -- buttons in this GUI are often nested a
    frame deep (a row of buttons inside its own CTkFrame), so a plain winfo_children() alone misses them."""
    found = []
    for child in widget.winfo_children():
        if isinstance(child, cls):
            found.append(child)
        found.extend(_find_all(child, cls))
    return found


def _assert_dialog_closes_via_its_own_close_button(root, ctk) -> None:
    dialogs = [w for w in root.winfo_children() if isinstance(w, ctk.CTkToplevel)]
    assert len(dialogs) == 1
    dialog = dialogs[0]
    close_command = dialog.protocol("WM_DELETE_WINDOW")
    assert close_command, "no WM_DELETE_WINDOW handler is bound -- the window's own close button does nothing"
    dialog.tk.call(close_command)
    root.update_idletasks()
    assert not dialog.winfo_exists()


def test_whisper_text_popup_closes_via_its_own_window_close_button(tmp_path, monkeypatch):
    import customtkinter as ctk
    try:
        root = _new_ctk_root(ctk)
    except Exception:
        pytest.skip("no display available for a real window")
    try:
        root.withdraw()
        monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
        monkeypatch.setattr("lyricvideo.gui.whisper_lines_for", lambda work_dir: ["a line"])
        # Its worker hands the text back with root.after(); from a real thread, with no mainloop running here, that call
        # waited and then failed on the worker thread -- while the NEXT test was starting its own Tk, which intermittently
        # broke Tk's startup ("Can't find a usable init.tcl") and skipped that test. Run it on this thread instead.
        monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
        stub = SimpleNamespace(root=root)

        LyricVideoGUI._on_whisper_text_flagged(stub, "some-song")
        root.update_idletasks()

        _assert_dialog_closes_via_its_own_close_button(root, ctk)
    finally:
        root.destroy()


def test_whisper_text_popup_is_editable_and_prefills_any_saved_correction(tmp_path, monkeypatch):
    """Owner request, 2026-09-27, confirmed against real evidence (Boris the Spider): the box must be editable, not
    read-only, and start from whatever correction was already saved for a row rather than the raw Whisper guess."""
    import customtkinter as ctk
    try:
        root = _new_ctk_root(ctk)
    except Exception:
        pytest.skip("no display available for a real window")
    try:
        root.withdraw()
        monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
        monkeypatch.setattr("lyricvideo.gui.whisper_lines_for", lambda work_dir: ["raw whisper guess", "second line"])
        monkeypatch.setattr("lyricvideo.gui.current_lyric_line_texts", lambda work_dir: ["real lyric one", "real lyric two"])
        monkeypatch.setattr("lyricvideo.gui.owner_whisper_corrections", lambda work_dir: {0: "owner's earlier correction"})
        monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
        stub = SimpleNamespace(root=root)

        LyricVideoGUI._on_whisper_text_flagged(stub, "some-song")
        root.update()  # a real Tk after(0, ...) callback (show_in_box) needs a full event-loop pass, not just idle tasks

        dialog = [w for w in root.winfo_children() if isinstance(w, ctk.CTkToplevel)][0]
        box = _find_all(dialog, ctk.CTkTextbox)[0]
        assert str(box.cget("state")) == "normal"
        assert box.get("1.0", "end-1c") == "owner's earlier correction\nsecond line"
    finally:
        root.destroy()


def test_save_corrections_saves_only_the_rows_the_owner_actually_changed(tmp_path, monkeypatch):
    import customtkinter as ctk
    try:
        root = _new_ctk_root(ctk)
    except Exception:
        pytest.skip("no display available for a real window")
    try:
        root.withdraw()
        monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
        monkeypatch.setattr("lyricvideo.gui.whisper_lines_for", lambda work_dir: ["raw one", "raw two", "raw three"])
        monkeypatch.setattr("lyricvideo.gui.current_lyric_line_texts", lambda work_dir: ["lyric one", "lyric two", "lyric three"])
        monkeypatch.setattr("lyricvideo.gui.owner_whisper_corrections", lambda work_dir: {})
        monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
        saved = []
        monkeypatch.setattr("lyricvideo.gui.save_owner_whisper_line", lambda work_dir, row, text, line_text: saved.append((row, text, line_text)))
        monkeypatch.setattr("lyricvideo.gui.messagebox.showinfo", lambda *a, **k: None)
        stub = SimpleNamespace(root=root, _invalidate_flagged_list=lambda: None)

        LyricVideoGUI._on_whisper_text_flagged(stub, "some-song")
        root.update()
        dialog = [w for w in root.winfo_children() if isinstance(w, ctk.CTkToplevel)][0]
        box = _find_all(dialog, ctk.CTkTextbox)[0]
        box.delete("1.0", "end")
        box.insert("1.0", "raw one\ncorrected two\nraw three")   # only row 1 actually changed
        save_button = [w for w in _find_all(dialog, ctk.CTkButton) if w.cget("text") == "Save Corrections"][0]
        save_button.invoke()

        assert saved == [(1, "corrected two", "lyric two")]
    finally:
        root.destroy()


def test_save_corrections_refuses_when_a_row_was_added_or_removed(tmp_path, monkeypatch):
    import customtkinter as ctk
    try:
        root = _new_ctk_root(ctk)
    except Exception:
        pytest.skip("no display available for a real window")
    try:
        root.withdraw()
        monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
        monkeypatch.setattr("lyricvideo.gui.whisper_lines_for", lambda work_dir: ["raw one", "raw two"])
        monkeypatch.setattr("lyricvideo.gui.current_lyric_line_texts", lambda work_dir: ["lyric one", "lyric two"])
        monkeypatch.setattr("lyricvideo.gui.owner_whisper_corrections", lambda work_dir: {})
        monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)
        saved = []
        monkeypatch.setattr("lyricvideo.gui.save_owner_whisper_line", lambda *a, **k: saved.append(a))
        errors = []
        monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, message, **k: errors.append(message))
        stub = SimpleNamespace(root=root)

        LyricVideoGUI._on_whisper_text_flagged(stub, "some-song")
        root.update()
        dialog = [w for w in root.winfo_children() if isinstance(w, ctk.CTkToplevel)][0]
        box = _find_all(dialog, ctk.CTkTextbox)[0]
        box.delete("1.0", "end")
        box.insert("1.0", "raw one\nan extra row\nraw two")   # a stray newline crept in
        save_button = [w for w in _find_all(dialog, ctk.CTkButton) if w.cget("text") == "Save Corrections"][0]
        save_button.invoke()

        assert saved == [] and errors
    finally:
        root.destroy()


def test_edit_lyrics_dialog_closes_via_its_own_window_close_button(tmp_path, monkeypatch):
    import customtkinter as ctk
    try:
        root = _new_ctk_root(ctk)
    except Exception:
        pytest.skip("no display available for a real window")
    try:
        root.withdraw()
        monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
        from lyricvideo.models import Song, save_song
        song_dir = tmp_path / "work" / "some-song"
        song_dir.mkdir(parents=True)
        save_song(Song(title="Some Song", audio_path="a.mp3"), song_dir / "lyrics_timed.json")
        stub = SimpleNamespace(root=root)

        LyricVideoGUI._open_lyrics_editor(stub, "some-song")
        root.update_idletasks()

        _assert_dialog_closes_via_its_own_close_button(root, ctk)
    finally:
        root.destroy()


def test_on_redo_passes_generate_new_images_through_as_fresh_images(monkeypatch, tmp_path):
    """Redo with "Generate new images" must reach run_pipeline as fresh_images, so the image library is not
    asked for the very pictures the owner just asked to replace."""
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
    audio_path = tmp_path / "angie.mp3"
    audio_path.write_bytes(b"fake")
    monkeypatch.setattr("lyricvideo.gui.load_redo_inputs", lambda song_dir: (audio_path, "Angie"))
    monkeypatch.setattr("lyricvideo.gui.backup_song_outputs", lambda *a, **k: None)
    monkeypatch.setattr("lyricvideo.gui.prepare_images_for_fresh_regeneration", lambda *a, **k: None)
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda *a, **k: True)
    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _ImmediateThread)

    calls = []
    button = SimpleNamespace(configure=lambda **kw: None)
    stub = _gui_stub(
        _running=False,
        redo_song_var=SimpleNamespace(get=lambda: "angie"),
        redo_new_images_var=SimpleNamespace(get=lambda: True),
        redo_easy_chord_var=SimpleNamespace(get=lambda: False),
        generate_button=button, redo_button=button, batch_button=button,
        status_var=SimpleNamespace(set=lambda v: None),
        progress_bar=SimpleNamespace(set=lambda v: None),
        _clear_log=lambda: None,
        _run_worker=lambda *a, **k: calls.append((a, k)),
        _poll_queue=lambda: None,
    )

    LyricVideoGUI._on_redo(stub)

    assert calls[0][1] == {"force_easy_chord": False, "fresh_images": True}


def test_run_worker_passes_fresh_images_through_to_run_pipeline(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "lyricvideo.gui.run_pipeline",
        lambda *a, **k: captured.setdefault("fresh_images", k["fresh_images"]) or Path("work/a/a.mp4"),
    )
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", lambda work_dir, settings, work_root=None: None)
    monkeypatch.setattr("lyricvideo.gui.undismiss_song", lambda list_name, slug: None)
    stub = _gui_stub(_queue=queue.Queue(), settings=Settings())

    LyricVideoGUI._run_worker(stub, Path("a.mp3"), Path("work/a"), "A", "fetch_lyrics", fresh_images=True)

    assert captured["fresh_images"] is True


# --- the key check: nothing uploads without a settled key; Set Key + resuming (owner, 2026-09-26) ---------------------------

def _settled_key(song_dir, key="C major"):
    from lyricvideo.key_decision import KeyDecision, save_decision
    save_decision(song_dir, KeyDecision(status="confirmed", key=key, source="agreed", chord_key=key))


def test_auto_upload_skips_a_song_whose_key_is_not_settled(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("lyricvideo.gui.key_state", lambda work_dir: "unchecked")
    monkeypatch.setattr("lyricvideo.gui.youtube_auth.load_credentials", lambda: object())
    monkeypatch.setattr("lyricvideo.gui.build", lambda *a, **k: calls.append("connect") or object())
    monkeypatch.setattr("lyricvideo.gui.schedule_upload", lambda *a, **k: calls.append("upload"))

    _maybe_upload_to_youtube(tmp_path, Settings(youtube_auto_upload=True))        # no key decision on file: silently skipped

    assert calls == []


def test_a_key_hold_tells_the_owner_to_set_the_key(monkeypatch):
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showinfo", lambda title, message, **kw: shown.append(message))
    button = SimpleNamespace(configure=lambda **kw: None)
    stub = _gui_stub(
        status_var=SimpleNamespace(set=lambda v: None), generate_button=button, redo_button=button, batch_button=button,
        _refresh_retry_upload_options=lambda: None,
    )

    LyricVideoGUI._on_held_before_video(stub, "Key check: the song's key needs your confirmation. The chords say D major; the second opinion says G major.")

    assert "Set Key" in shown[0] and "edit the lyrics" not in shown[0]


def test_stage_to_resume_depends_on_what_the_held_song_already_has(tmp_path):
    from lyricvideo.gui import _stage_to_resume
    from lyricvideo.key_decision import KeyDecision, save_decision
    from lyricvideo.models import ChordEvent, ChordTrack, Song, save_song
    song = tmp_path / "some-song"
    song.mkdir()
    save_song(Song(title="Some Song", audio_path="a.mp3"), song / "lyrics_timed.json")
    assert _stage_to_resume(song) == "detect_chords"                       # held for timing: no chords yet
    save_decision(song, KeyDecision(status="review", chord_key="D major", published_key="G major"))
    assert _stage_to_resume(song) == "detect_chords"                       # a decision alone proves no chords are saved
    save_song(Song(title="Some Song", audio_path="a.mp3", chord_track=ChordTrack(events=[ChordEvent(0.0, 2.0, "D")])),
              song / "lyrics_timed.json")
    assert _stage_to_resume(song) == "images"                              # held for its key: chords are saved
    (song / "some-song.mp4").write_bytes(b"video")
    assert _stage_to_resume(song) == "render"                              # a video exists: only re-render it


def _set_key_stub(tmp_path, monkeypatch, typed, make_video_now=True):
    (tmp_path / "work" / "some-song").mkdir(parents=True)
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("lyricvideo.gui.simpledialog.askstring", lambda title, prompt, **kw: typed)
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda title, message, **kw: make_video_now)
    errors, made = [], []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showerror", lambda title, message, **kw: errors.append(message))
    return _gui_stub(
        _running=False, _invalidate_flagged_list=lambda: None,
        _on_render_anyway_flagged=lambda slug, confirm=True: made.append((slug, confirm)),
    ), errors, made


def test_set_key_saves_the_owners_key_and_offers_to_make_the_video(tmp_path, monkeypatch):
    from lyricvideo.key_decision import load_owner_key
    stub, errors, made = _set_key_stub(tmp_path, monkeypatch, "d major")

    LyricVideoGUI._on_set_key_flagged(stub, "some-song")

    assert load_owner_key(tmp_path / "work" / "some-song") == "D major" and errors == []
    assert made == [("some-song", False)]                                  # already confirmed by the dialog just now


def test_set_key_can_save_the_key_without_making_the_video_yet(tmp_path, monkeypatch):
    from lyricvideo.key_decision import load_owner_key
    stub, _errors, made = _set_key_stub(tmp_path, monkeypatch, "F# minor", make_video_now=False)

    LyricVideoGUI._on_set_key_flagged(stub, "some-song")

    assert load_owner_key(tmp_path / "work" / "some-song") == "F# minor" and made == []


def test_set_key_refuses_something_that_is_not_a_key(tmp_path, monkeypatch):
    from lyricvideo.key_decision import load_owner_key
    stub, errors, made = _set_key_stub(tmp_path, monkeypatch, "lydian")

    LyricVideoGUI._on_set_key_flagged(stub, "some-song")

    assert load_owner_key(tmp_path / "work" / "some-song") is None and made == [] and errors


def test_set_key_cancelled_changes_nothing(tmp_path, monkeypatch):
    from lyricvideo.key_decision import load_owner_key
    stub, errors, made = _set_key_stub(tmp_path, monkeypatch, None)

    LyricVideoGUI._on_set_key_flagged(stub, "some-song")

    assert load_owner_key(tmp_path / "work" / "some-song") is None and made == [] and errors == []


def _new_ctk_root(ctk):
    """A real CTk root. On this Windows box, creating one under pytest's output capture intermittently fails once with
    "Can't find a usable init.tcl/tk.tcl" (~1 in 40 roots) and succeeds on the very next try -- so retry a couple of times
    before calling the display unavailable (a skip would hide a real regression)."""
    for attempt in range(3):
        try:
            return ctk.CTk()
        except Exception:
            if attempt == 2:
                raise


# --- Stop after this song (owner request, 2026-12-13) ------------------------------------------------------------------
# The Batch had no stop control: stopping one meant closing the whole app, and on 12-12 that left it (uploads, AI songs,
# comment replies) off for a day. The button lets the song in progress finish -- its video, EASY version and upload --
# then the Batch stops and says how to pick up again.

class _RecordingButton:
    def __init__(self):
        self.calls = []

    def configure(self, **kw):
        self.calls.append(kw)


def _batch_titles_items(*titles):
    return [BatchItem(audio_path=Path(f"{t}.mp3"), title=t, work_dir=Path(f"work/{t}"), already_done=False)
            for t in titles]


def _batch_done_results(stub):
    messages = []
    while not stub._queue.empty():
        messages.append(stub._queue.get_nowait())
    return [payload for kind, payload in messages if kind == "batch_done"][0]


def test_stop_after_this_song_lets_the_song_finish_and_upload_then_stops_the_batch(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.release_memory", lambda: None)
    uploaded = []
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube",
                        lambda work_dir, settings, work_root=None: uploaded.append(work_dir.name))
    stop = threading.Event()
    ran = []

    def fake_run_pipeline(audio_path, work_dir, title, **kwargs):
        ran.append(title)
        if title == "Two":
            stop.set()                                     # the owner clicks while song Two is being made

    monkeypatch.setattr("lyricvideo.gui.run_pipeline", fake_run_pipeline)
    stub = _gui_stub(_queue=queue.Queue(), settings=Settings())

    LyricVideoGUI._run_batch_worker(stub, _batch_titles_items("One", "Two", "Three", "Four"), stop)

    assert ran == ["One", "Two"]
    assert uploaded == ["One", "Two"]                     # the song in progress still finishes, upload included
    results = _batch_done_results(stub)
    assert results["succeeded"] == ["One", "Two"] and results["failed"] == []
    assert results["stopped_by_owner"] == 2               # Three and Four were never started


def test_a_stop_asked_during_the_last_song_is_just_a_normal_finish(monkeypatch):
    monkeypatch.setattr("lyricvideo.gui.release_memory", lambda: None)
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", lambda work_dir, settings, work_root=None: None)
    stop = threading.Event()
    monkeypatch.setattr("lyricvideo.gui.run_pipeline", lambda audio_path, work_dir, title, **kw: stop.set())
    stub = _gui_stub(_queue=queue.Queue(), settings=Settings())

    LyricVideoGUI._run_batch_worker(stub, _batch_titles_items("Only"), stop)

    assert "stopped_by_owner" not in _batch_done_results(stub)


def test_the_stop_button_asks_the_batch_to_stop_and_shows_it_is_stopping():
    button = _RecordingButton()
    stub = _gui_stub(_batch_stop=threading.Event(), batch_stop_button=button,
                     status_var=SimpleNamespace(set=lambda v: None))

    LyricVideoGUI._on_stop_batch_after_song(stub)

    assert stub._batch_stop.is_set()
    assert button.calls[-1] == {"state": "disabled", "text": "Stopping after this song..."}


def test_starting_a_batch_run_turns_on_the_stop_button_with_a_fresh_stop(monkeypatch):
    started = []

    class _NoStartThread:
        def __init__(self, target, args=(), daemon=None):
            started.append(args)

        def start(self):
            pass

    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _NoStartThread)
    old = threading.Event()
    old.set()                                              # left over from an earlier Batch that was stopped
    button = _RecordingButton()
    stub = _gui_stub(_batch_stop=old, batch_stop_button=button, status_var=SimpleNamespace(set=lambda v: None),
                     progress_bar=SimpleNamespace(set=lambda v: None), _poll_queue=lambda: None,
                     _run_batch_worker=lambda *a: None)
    items = _batch_titles_items("One")

    LyricVideoGUI._start_batch_run(stub, items)

    assert stub._batch_stop is not old and not stub._batch_stop.is_set()
    assert started == [(items, stub._batch_stop)]
    assert button.calls[-1] == {"state": "normal", "text": "Stop after this song"}


def test_a_batch_the_owner_stopped_says_how_many_were_left_and_how_to_pick_up_again(monkeypatch):
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showinfo", lambda title, message, **kw: shown.append((title, message)))
    statuses = []
    button = SimpleNamespace(configure=lambda **kw: None)
    stop_button = _RecordingButton()
    stub = _gui_stub(
        _batch_items=[1], _batch_index=1, status_var=SimpleNamespace(set=statuses.append),
        progress_bar=SimpleNamespace(set=lambda v: None), generate_button=button, redo_button=button,
        batch_button=button, batch_stop_button=stop_button, _refresh_retry_upload_options=lambda: None,
    )

    LyricVideoGUI._on_batch_done(stub, {"succeeded": ["a", "b"], "failed": [], "stopped_by_owner": 49})

    title, message = shown[0]
    assert title == "Batch stopped"
    assert "Succeeded: 2" in message and "49 songs not started" in message and "skip done songs" in message
    assert statuses[-1] == "Batch stopped"
    assert stop_button.calls[-1] == {"state": "disabled", "text": "Stop after this song"}


# --- Pick up a song cut off by closing the app (owner, 2026-12-13: "why cant it? and it should") ----------------------

from lyricvideo.run_resume import RUN_MARKER, find_unfinished_runs, note_stage, start_run  # noqa: E402


class _AppClosed(BaseException):
    """Stands in for the app being closed mid-song: no except clause of the worker runs."""


def _resume_song(tmp_path, name="second-gear-sunday"):
    work_dir = tmp_path / "work" / name
    work_dir.mkdir(parents=True)
    audio = tmp_path / "Second Gear Sunday.mp3"
    audio.write_bytes(b"mp3")
    return work_dir, audio


def test_a_song_being_made_keeps_a_note_of_its_step_until_its_video_is_made(tmp_path, monkeypatch):
    monkeypatch.setattr("lyricvideo.gui._maybe_upload_to_youtube", lambda work_dir, settings, work_root=None: None)
    work_dir, audio = _resume_song(tmp_path)
    seen = []

    def fake_run_pipeline(audio_path, work_dir, title, **kwargs):
        kwargs["progress_callback"]("align")
        seen.append(find_unfinished_runs(work_dir.parent))
        return work_dir / "x.mp4"

    monkeypatch.setattr("lyricvideo.gui.run_pipeline", fake_run_pipeline)
    stub = _gui_stub(_queue=queue.Queue())

    LyricVideoGUI._run_worker(stub, audio, work_dir, "Second Gear Sunday")

    [[run]] = seen
    assert (run.audio_path, run.title, run.start_stage, run.stage) == (audio, "Second Gear Sunday", "identify", "align")
    assert not (work_dir / RUN_MARKER).exists()
    assert ("stage", "align") in list(stub._queue.queue)            # the progress bar still hears every step


def test_closing_the_app_mid_song_leaves_the_note_for_next_time(tmp_path, monkeypatch):
    work_dir, audio = _resume_song(tmp_path)

    def fake_run_pipeline(audio_path, work_dir, title, **kwargs):
        kwargs["progress_callback"]("images")
        raise _AppClosed()

    monkeypatch.setattr("lyricvideo.gui.run_pipeline", fake_run_pipeline)
    stub = _gui_stub(_queue=queue.Queue())

    with pytest.raises(_AppClosed):
        LyricVideoGUI._run_worker(stub, audio, work_dir, "Second Gear Sunday", "fetch_lyrics", True, True)

    [run] = find_unfinished_runs(work_dir.parent)
    assert (run.stage, run.start_stage, run.force_easy_chord, run.fresh_images) == ("images", "fetch_lyrics", True, True)


def test_a_song_that_is_held_or_fails_is_not_offered_to_pick_up(tmp_path, monkeypatch):
    work_dir, audio = _resume_song(tmp_path)
    for outcome in (_held_error(), RuntimeError("boom")):
        def fake_run_pipeline(audio_path, work_dir, title, outcome=outcome, **kwargs):
            kwargs["progress_callback"]("align")
            raise outcome

        monkeypatch.setattr("lyricvideo.gui.run_pipeline", fake_run_pipeline)

        LyricVideoGUI._run_worker(_gui_stub(_queue=queue.Queue()), audio, work_dir, "X")

        assert not (work_dir / RUN_MARKER).exists()


def _offer_stub(tmp_path, monkeypatch, answers):
    monkeypatch.setattr("lyricvideo.gui.PROJECT_ROOT", tmp_path)
    asked, started = [], []
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno",
                        lambda title, message, **kw: asked.append(message) or answers.pop(0))

    class _RecordThread:
        def __init__(self, target, args=(), daemon=None):
            started.append((target, args))

        def start(self):
            pass

    monkeypatch.setattr("lyricvideo.gui.threading.Thread", _RecordThread)
    button = _RecordingButton()
    stub = _gui_stub(_running=False, _closing=False, generate_button=button, redo_button=button, batch_button=button,
                     status_var=SimpleNamespace(set=lambda v: None), progress_bar=SimpleNamespace(set=lambda v: None),
                     _clear_log=lambda: None, _poll_queue=lambda: None, _run_worker="WORKER")
    return stub, asked, started


def test_the_app_offers_to_pick_up_a_cut_off_song_from_the_step_it_was_on(tmp_path, monkeypatch):
    work_dir, audio = _resume_song(tmp_path)
    start_run(work_dir, audio, "Second Gear Sunday", "identify")
    note_stage(work_dir, "align")
    stub, asked, started = _offer_stub(tmp_path, monkeypatch, [True])

    LyricVideoGUI._offer_unfinished_song(stub)

    assert '"Second Gear Sunday"' in asked[0] and "timing the words" in asked[0]
    assert started == [("WORKER", (audio, work_dir, "Second Gear Sunday", "align", False, False))]
    assert stub._running and stub._last_work_dir == work_dir


def test_saying_no_leaves_the_song_for_next_time_and_asks_about_the_next_one(tmp_path, monkeypatch):
    first, audio = _resume_song(tmp_path, "first")
    second, _ = _resume_song(tmp_path, "second")
    start_run(first, audio, "First", "identify", now="2026-12-13T09:00:00")
    start_run(second, audio, "Second", "fetch_lyrics", now="2026-12-13T08:00:00")
    stub, asked, started = _offer_stub(tmp_path, monkeypatch, [False, True])

    LyricVideoGUI._offer_unfinished_song(stub)

    assert len(asked) == 2 and '"First"' in asked[0] and '"Second"' in asked[1]
    assert started == [("WORKER", (audio, second, "Second", "fetch_lyrics", False, False))]
    assert (first / RUN_MARKER).exists()                          # asked again the next time the app opens


def test_a_cut_off_song_whose_audio_is_gone_is_explained_and_forgotten(tmp_path, monkeypatch):
    work_dir, audio = _resume_song(tmp_path)
    start_run(work_dir, audio, "Gone Song", "identify")
    audio.unlink()
    stub, asked, started = _offer_stub(tmp_path, monkeypatch, [])
    warned = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.showwarning", lambda title, message, **kw: warned.append(message))

    LyricVideoGUI._offer_unfinished_song(stub)

    assert asked == [] and started == []
    assert '"Gone Song"' in warned[0] and not (work_dir / RUN_MARKER).exists()


def test_nothing_is_offered_while_something_is_already_running(tmp_path, monkeypatch):
    work_dir, audio = _resume_song(tmp_path)
    start_run(work_dir, audio, "X", "identify")
    stub, asked, started = _offer_stub(tmp_path, monkeypatch, [])
    stub._running = True

    LyricVideoGUI._offer_unfinished_song(stub)

    assert asked == [] and started == []


def test_the_close_warning_says_what_picks_up_again(monkeypatch):
    shown = []
    monkeypatch.setattr("lyricvideo.gui.messagebox.askyesno", lambda title, message, **kw: shown.append(message) or False)
    monkeypatch.setattr("lyricvideo.gui._uploads_busy", lambda: False)

    def warning(**attrs):
        stub = _gui_stub(_running=True, **attrs)
        stub._busy_reasons = lambda: LyricVideoGUI._busy_reasons(stub)
        LyricVideoGUI._confirm_quit_if_busy(stub)
        return shown[-1]

    assert "picks up from the same step the next time you open the app" in warning(_active_run_dir=Path("work/x"))
    assert "skip done songs" in warning(_active_run_dir=None, _batch_items=[1])
    assert "will not resume" in warning(_active_run_dir=None, _batch_items=[])
