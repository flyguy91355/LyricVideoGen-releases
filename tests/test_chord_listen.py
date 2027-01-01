import json
import logging
import subprocess

import pytest

from lyricvideo import chord_listen
from lyricvideo.chord_listen import LISTEN_NAMES, listen_all, to_app_label


@pytest.mark.parametrize("raw,sevenths,label", [
    ("D:maj/3", True, "D/F#"), ("G:sus4(b7)", True, "Gsus4"), ("B:hdim7", True, "Bdim"), ("E:5", True, "E5"),
    ("A:minmaj7", True, "Am"), ("X", True, "N"), ("N", True, "N"), ("C:maj", True, "C"), ("A:min7", True, "Am7"),
    ("A:min7", False, "Am"), ("A:min/b7", False, "Am/G"), ("D#:maj/5", True, "D#/A#"), ("C:maj(*3)", True, "C5"),
    ("E:min(*b3)", True, "E5"), ("G:min11", True, "Gm7"), ("C:maj6(9)", True, "C"), ("C:9", True, "C7"),
    ("C:9", False, "C"), ("F:sus2", True, "Fsus2"), ("F:min7(b5)", True, "Fdim"), ("Bb:maj", True, "A#"), ("C:1/1", True, "C5"),
    ("C:(1,5)", True, "C5"), ("C:(1,b3,b5,6)/b3", True, "Cdim/D#"), ("C:aug", True, "C"), ("nonsense", True, "N")])
def test_to_app_label(raw, sevenths, label):
    assert to_app_label(raw, sevenths) == label


@pytest.fixture
def runner(monkeypatch, tmp_path):
    """Children replaced: each records its start and end, and answers with one chord (or fails)."""
    log, fail = [], set()

    def run(kind, audio, out):
        log.append(("start", kind, audio.name))
        if (kind, audio.name) in fail:
            log.append(("end", kind, audio.name))
            raise chord_listen.ListenFailed("exit 1")
        out.write_text(json.dumps([[0.0, 1.0, "C:maj"], [1.0, 2.0, "C:maj"], [2.0, 3.0, "N"]]))
        log.append(("end", kind, audio.name))

    monkeypatch.setattr(chord_listen, "_run_child", run)
    monkeypatch.setattr(chord_listen, "_write_wav", lambda source, target: target.write_bytes(b"wav"))
    return log, fail


def test_listens_run_one_at_a_time(runner, tmp_path):
    log, _ = runner
    result = listen_all(tmp_path / "song.mp3", tmp_path / "no_vocals.wav", True)
    assert tuple(sorted(result)) == tuple(sorted(LISTEN_NAMES))
    assert [step for step, *_ in log] == ["start", "end"] * 4
    assert [(e.start, e.end, e.label) for e in result["lv_mix"]] == [(0.0, 2.0, "C"), (2.0, 3.0, "N")]


def test_a_failed_listen_is_left_out_and_named(runner, tmp_path, caplog):
    _, fail = runner
    fail.add(("lv", "stem.wav"))
    with caplog.at_level(logging.WARNING):
        result = listen_all(tmp_path / "song.mp3", tmp_path / "no_vocals.wav", True)
    assert set(result) == set(LISTEN_NAMES) - {"lv_stem"}
    assert "lv_stem" in caplog.text


def test_a_child_is_killed_after_30_minutes(monkeypatch, tmp_path):
    seen = {}

    def run(cmd, **kwargs):
        seen.update(kwargs)
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(chord_listen.ListenFailed, match="30 minutes"):
        chord_listen._run_child("lv", tmp_path / "a.wav", tmp_path / "o.json")
    assert seen["timeout"] == 1800


def test_a_child_that_fails_says_why(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(cmd, 1, "", "line one\nOSError: no internet\n"))
    with pytest.raises(chord_listen.ListenFailed, match="no internet"):
        chord_listen._run_child("beats", tmp_path / "a.wav", tmp_path / "o.json")


def test_changed_model_files_are_refused(tmp_path):
    bad = tmp_path / "x_s0.best.sdict"
    bad.write_bytes(b"something else")
    with pytest.raises(RuntimeError, match="not the ones"):
        chord_listen._check_lv_weights(tmp_path)
