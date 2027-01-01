"""The voice/music stems: rebuilt when a video needs them, removed once it is finished (stems.py; owner, 2026-12-31)."""
import json
import os
import time
from pathlib import Path

import pytest

from lyricvideo import stems
from lyricvideo.stems import clean_up_after_song, stem_for


def _song(folder, *names, audio=True):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "song.mp4").write_bytes(b"video")
    for name in names or ("song",):
        if audio:
            (folder / f"{name}.mp3").write_bytes(b"audio")
        _stems(folder, name)
    return folder


def _stems(folder, name="song"):
    d = folder / "htdemucs" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "vocals.wav").write_bytes(b"voice")
    (d / "no_vocals.wav").write_bytes(b"music")
    return d


def _fake_demucs(monkeypatch, fail=False):
    ran = []

    def separate(audio, out, device=None, expected_seconds=None):
        ran.append((Path(audio), expected_seconds))
        d = _stems(Path(out), Path(audio).stem)
        if fail:
            raise RuntimeError("cut off")
        return d / "vocals.wav"

    monkeypatch.setattr("lyricvideo.separate.separate_vocals", separate)
    return ran


def test_stems_on_disk_are_used_as_they_are(tmp_path, monkeypatch):
    song, ran = _song(tmp_path / "s"), _fake_demucs(monkeypatch)
    assert stem_for(song, song / "song.mp3", "vocals.wav").read_bytes() == b"voice"
    assert ran == []


def test_missing_stems_are_made_again_once_for_both(tmp_path, monkeypatch):
    song, ran = _song(tmp_path / "s"), _fake_demucs(monkeypatch)
    (song / "song_info.json").write_text(json.dumps({"duration": 200.0}))
    clean_up_after_song(song)
    assert stem_for(song, song / "song.mp3", "no_vocals.wav") == song / "htdemucs" / "song" / "no_vocals.wav"
    assert stem_for(song, song / "song.mp3", "vocals.wav").exists()
    assert ran == [(song / "song.mp3", 200.0)]
    assert not list(song.glob(".stems_*"))


def test_a_split_that_stops_leaves_nothing_that_looks_like_stems(tmp_path, monkeypatch):
    song = _song(tmp_path / "s")
    clean_up_after_song(song)
    _fake_demucs(monkeypatch, fail=True)
    with pytest.raises(RuntimeError):
        stem_for(song, song / "song.mp3", "vocals.wav")
    assert not (song / "htdemucs").exists() and not list(song.glob(".stems_*"))


def test_without_the_audio_nothing_is_run(tmp_path, monkeypatch):
    ran = _fake_demucs(monkeypatch)
    with pytest.raises(FileNotFoundError):
        stem_for(tmp_path, tmp_path / "gone.mp3", "vocals.wav")
    assert ran == []


def test_the_clean_up_removes_only_the_stems(tmp_path):
    song = _song(tmp_path / "s", "song", "older rip")
    (song / "lyrics_timed.json").write_text("{}")
    (song / "song.previous.mp4").write_bytes(b"old")
    clean_up_after_song(song)
    assert sorted(p.name for p in song.iterdir()) == ["lyrics_timed.json", "older rip.mp3", "song.mp3", "song.mp4", "song.previous.mp4"]


def test_stems_whose_audio_is_gone_or_empty_stay(tmp_path):
    song = _song(tmp_path / "s", audio=False)
    (song / "song.txt").write_text("words")
    (song / "song.mp3").write_bytes(b"")
    clean_up_after_song(song)
    assert (song / "htdemucs" / "song" / "vocals.wav").exists() and (song / "htdemucs" / "song" / "no_vocals.wav").exists()


def test_a_video_is_not_audio_to_rebuild_from(tmp_path):
    """song.mp4 is the finished video itself: its name matching the stems' must not count as the recording."""
    song = _song(tmp_path / "s", audio=False)
    clean_up_after_song(song)
    assert (song / "htdemucs" / "song" / "vocals.wav").exists()


def test_other_files_beside_the_stems_stay(tmp_path):
    song = _song(tmp_path / "s")
    (song / "htdemucs" / "song" / "notes.txt").write_text("mine")
    clean_up_after_song(song)
    assert [p.name for p in (song / "htdemucs" / "song").iterdir()] == ["notes.txt"]


def test_only_old_temporary_files_go(tmp_path):
    song = _song(tmp_path / "s")
    easy = song / "easychords"
    easy.mkdir()
    old, new = [song / "song.mp4.rendering", easy / "e.mp4.rendering-audio.m4a"], song / "b.mp4.rendering"
    for f in (*old, new):
        f.write_bytes(b"x")
    folder = song / ".guitar_part_abc"
    folder.mkdir()
    (folder / "song.wav").write_bytes(b"x")
    long_ago = time.time() - 3 * 86400
    for f in (*old, folder):
        os.utime(f, (long_ago, long_ago))
    clean_up_after_song(song)
    assert not any(f.exists() for f in (*old, folder)) and new.exists()


def test_a_problem_is_a_warning_never_an_error(tmp_path, monkeypatch, capsys):
    song = _song(tmp_path / "s")
    monkeypatch.setattr(stems, "_remove_stems", lambda folder: 1 / 0)
    clean_up_after_song(song)
    assert "WARNING" in capsys.readouterr().err


# ---- what reads them ----

def test_a_missing_stem_is_never_saved_as_a_record_in_tune(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from lyricvideo import guitar_tuning as gt
    (tmp_path / "a.mp3").write_bytes(b"x")
    (tmp_path / "song_info.json").write_text(json.dumps({"title": "T", "artist": "A"}))
    _fake_demucs(monkeypatch, fail=True)
    client = NS(messages=NS(create=lambda **k: NS(stop_reason="end_turn", content=[NS(type="text", text='{"pages": []}')])))
    gt.tuning_for_render(tmp_path, "a.mp3", "A major", client)
    assert not (tmp_path / gt.FILE).exists()


def test_the_tuning_is_measured_on_stems_made_again(tmp_path, monkeypatch):
    from lyricvideo import guitar_tuning as gt
    (tmp_path / "a.mp3").write_bytes(b"x")
    ran = _fake_demucs(monkeypatch)
    monkeypatch.setattr("lyricvideo.in_tune.cents_off", lambda music: -45.0 if Path(music).exists() else 0.0)
    assert gt._record_cents(tmp_path, tmp_path / "a.mp3") == -45.0 and len(ran) == 1


def test_whisper_text_makes_the_stem_again_and_leaves_it(tmp_path, monkeypatch):
    from lyricvideo import pipeline
    song, ran = _song(tmp_path / "s"), _fake_demucs(monkeypatch)
    clean_up_after_song(song)
    monkeypatch.setattr(pipeline, "load_redo_inputs", lambda d: (song / "song.mp3", "Song"))
    monkeypatch.setattr(pipeline, "transcribe_vocals", lambda v, d, model=None: Path(v).read_text())
    assert pipeline.whisper_text_for(song) == "voice" and len(ran) == 1
    assert (song / "htdemucs" / "song" / "vocals.wav").exists()      # a Redo of the song may be running: only a run cleans up
