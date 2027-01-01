import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from lyricvideo.anchors import HeardWord
from lyricvideo.chord_theory import load_easy_chord_capo_marker
from lyricvideo.models import ChordEvent, ChordTrack, LyricLine, Song, Word, load_song, save_song
from lyricvideo.pipeline import (
    run_pipeline,
    build_capo_variant,
    list_flagged_songs,
    list_redoable_songs,
    list_pending_uploads,
    list_rendered_songs,
    load_redo_inputs,
    backup_song_outputs,
    prepare_images_for_fresh_regeneration,
    ordered_unique_chords,
    song_end_time,
    song_video_path,
    whisper_text_for,
    whisper_lines_for,
)
from lyricvideo.settings import Settings


@pytest.fixture(autouse=True)
def _tabs_fit(monkeypatch):
    """These songs have their printed tabs (song_tabs.py); the test about a song without them says so itself."""
    monkeypatch.setattr("lyricvideo.pipeline.settle_from_tabs", lambda *a, **k: "")


def _patch_common(monkeypatch, tmp_path):
    """Shared stubs for every run_pipeline test below: no real Demucs, alignment,
    Claude, or Replicate calls -- exercising the stage wiring, not the ported
    modules themselves (those have their own dedicated tests)."""
    import torch

    monkeypatch.setattr(
        "lyricvideo.pipeline.extract_metadata",
        lambda audio_path: type(
            "Info", (), {"title": "Test Song", "artist": "Test Artist", "duration": 10.0, "alt_titles": []}
        )(),
    )
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified",
        lambda *a, **k: (["hello there", "my friend"], "sidecar", ""),
    )
    monkeypatch.setattr("lyricvideo.pipeline.separate_vocals", lambda *a, **k: tmp_path / "vocals.wav")
    # Never start a real Whisper from a pipeline-wiring test (the audio-check tests below override this).
    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", lambda *a, **k: "hello there my friend")
    monkeypatch.setattr("lyricvideo.pipeline._vocal_stem_seconds", lambda path: 10.0)
    monkeypatch.setattr("lyricvideo.pipeline.align_words", lambda vocals_path, words: [
        (float(i), float(i) + 0.4) for i in range(len(words))
    ])
    # The sync gate has its own tests (test_timing_gate.py, incl. a real _align_lyrics render); these fixtures are
    # two-line songs it rightly cannot check, so here it just accepts the alignment the earlier checks chose.
    from lyricvideo.timing_gate import Settled, SyncReport
    monkeypatch.setattr(
        "lyricvideo.pipeline.settle_alignment",
        lambda candidates, line_words, heard, preferred=None, earlier_concern="", needed=None, lyrics_certain=False: Settled(
            preferred, candidates[preferred], SyncReport(1.0, 0, 0, 0), earlier_concern,
        ),
    )
    monkeypatch.setattr(
        "lyricvideo.pipeline.detect_chords",
        lambda instrumental_stem_path, **kwargs: ChordTrack(
            events=[ChordEvent(0.0, 10.0, "C")], key="C major", bpm=100.0,
        ),
    )
    # The key check (key_decision.py) has its own tests; here the second opinion just agrees with the chords, as it does
    # for most songs. Tests of a disagreement or a missing second opinion override this.
    monkeypatch.setattr(
        "lyricvideo.key_decision.ask_published_key",
        lambda client, title, artist, candidates, chords, **k: candidates[0] if candidates else None,
    )
    monkeypatch.setattr("lyricvideo.pipeline.summarize_song_gist", lambda *a, **k: "a fake song gist")
    monkeypatch.setattr("lyricvideo.pipeline.get_or_generate_image", lambda *a, **k: Path("x"))
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", lambda *a, **k: None)
    monkeypatch.setattr("lyricvideo.pipeline.anthropic", type("M", (), {"Anthropic": lambda: object()}))
    monkeypatch.setenv("REPLICATE_API_TOKEN", "fake-token")


def test_run_pipeline_reports_progress_per_stage(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"

    reported = []
    run_pipeline(Path("audio.mp3"), work_dir, progress_callback=reported.append)

    assert reported == [
        "identify", "separate", "fetch_lyrics", "align", "detect_chords", "images", "render", "done",
    ]


def test_run_pipeline_end_stage_stops_before_the_named_stage(tmp_path, monkeypatch):
    """Owner request, 2026-09-22: vetting a candidate song's real timing-gate share (deep_review-style, or the
    most-popular-songs picker) needs identify/separate/fetch_lyrics/align to run for real, but must NEVER reach
    detect_chords/images/render -- those cost real Replicate/Claude money this check has no business spending.
    `end_stage="align"` stops right after align: no chord detection, no image generation, no render call."""
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    chord_calls, image_calls, render_calls = [], [], []
    monkeypatch.setattr("lyricvideo.pipeline.detect_chords", lambda *a, **k: chord_calls.append(1))
    monkeypatch.setattr("lyricvideo.pipeline.get_or_generate_image", lambda *a, **k: image_calls.append(1))
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", lambda *a, **k: render_calls.append(1))

    reported = []
    result = run_pipeline(Path("audio.mp3"), work_dir, end_stage="align", progress_callback=reported.append)

    assert reported == ["identify", "separate", "fetch_lyrics", "align"]
    assert chord_calls == [] and image_calls == [] and render_calls == []
    assert result is None


def test_run_pipeline_end_stage_default_still_runs_every_stage(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"

    out_path = run_pipeline(Path("audio.mp3"), work_dir)

    assert out_path is not None and out_path.name == "test-song.mp4"


def test_run_pipeline_uses_auto_identified_title_when_none_given(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"

    out_path = run_pipeline(Path("audio.mp3"), work_dir)

    assert out_path.name == "test-song.mp4"


def test_run_pipeline_title_override_replaces_identified_title(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"

    out_path = run_pipeline(Path("audio.mp3"), work_dir, title="My Custom Title")

    assert out_path.name == "my-custom-title.mp4"


def test_run_pipeline_only_needs_the_audio_file_no_pdf_or_chords_text_argument(tmp_path, monkeypatch):
    """The whole point of this merge: run_pipeline() takes no tab/chords-text
    argument at all anymore -- calling it with just (audio_path, work_dir) must
    complete without raising, producing a path inside work_dir."""
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"

    out_path = run_pipeline(Path("audio.mp3"), work_dir)

    assert out_path.parent == work_dir


def test_run_pipeline_carries_lyrics_source_and_concern_onto_the_song(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified",
        lambda *a, **k: (["hello there"], "Genius", "This looks like a different edition of the song."),
    )
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    song = load_song(work_dir / "lyrics_timed.json")
    assert song.lyrics_source == "Genius"
    assert song.lyrics_accuracy_concern == "This looks like a different edition of the song."


def test_run_pipeline_align_stage_tolerates_a_legacy_plain_list_lyric_lines_json(tmp_path, monkeypatch):
    """lyric_lines.json written before fetch_lyric_lines_verified() existed
    is a bare list of strings, not {"lines":..., "source":..., "concern":...}
    -- a --stage align resume against one of these must not crash, and the
    resulting Song just has no source/concern to report."""
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "song_info.json").write_text(
        json.dumps({"title": "t", "artist": "a", "duration": 10.0, "alt_titles": []}), encoding="utf-8",
    )
    (work_dir / "lyric_lines.json").write_text(json.dumps(["hello there"]), encoding="utf-8")

    run_pipeline(Path("audio.mp3"), work_dir, start_stage="align")

    song = load_song(work_dir / "lyrics_timed.json")
    assert song.lyrics_source == ""
    assert song.lyrics_accuracy_concern == ""


def test_run_pipeline_copies_the_source_audio_into_work_dir(tmp_path, monkeypatch):
    """So Redo has a reliable local copy to fall back on even after a batch
    run's original staging-folder file is gone -- see load_redo_inputs()."""
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    audio_path = tmp_path / "song.mp3"
    audio_path.write_bytes(b"fake audio bytes")

    run_pipeline(audio_path, work_dir)

    assert (work_dir / "song.mp3").read_bytes() == b"fake audio bytes"


def test_run_pipeline_fetches_lyrics_against_the_work_dir_copy_not_the_original(tmp_path, monkeypatch):
    """Real bug, 2026-09-15: fetch_lyric_lines_verified()'s sidecar .lrc/.txt
    lookup checks next to whatever audio_path it's called with. run_pipeline()
    copies the source audio into work_dir (the test above) but kept calling
    every later stage, including the lyrics fetch, with the ORIGINAL
    external audio_path -- so a sidecar file the owner dropped next to the
    work_dir copy (following the error message's own filename hint) was
    never actually found; only a sidecar next to the original, possibly
    transient, external location ever counted. Every stage must receive
    the work_dir copy from here on."""
    _patch_common(monkeypatch, tmp_path)
    seen_audio_paths = []
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified",
        lambda audio_path, *a, **k: seen_audio_paths.append(audio_path) or (["hello there"], "sidecar", ""),
    )
    work_dir = tmp_path / "work"
    original_dir = tmp_path / "external" / "staging"
    original_dir.mkdir(parents=True)
    audio_path = original_dir / "song.mp3"
    audio_path.write_bytes(b"fake audio bytes")

    run_pipeline(audio_path, work_dir)

    assert seen_audio_paths == [work_dir / "song.mp3"]


def test_run_pipeline_skips_earlier_stages(tmp_path, monkeypatch):
    calls = []
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.get_or_generate_image",
        lambda *a, **k: calls.append("images") or Path("x"),
    )
    monkeypatch.setattr(
        "lyricvideo.pipeline.assemble_video",
        lambda *a, **k: calls.append("render"),
    )

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "song_info.json").write_text(
        json.dumps({"title": "t", "artist": "a", "duration": 10.0, "alt_titles": []}), encoding="utf-8",
    )
    seeded_line = LyricLine(
        words=[Word(word="hi", start_time=0.0, end_time=1.0)], start_time=0.0, end_time=1.0,
    )
    save_song(
        Song(title="t", audio_path="a.mp3", lines=[seeded_line],
             chord_track=ChordTrack(events=[ChordEvent(0.0, 1.0, "C")])),
        work_dir / "lyrics_timed.json",
    )

    run_pipeline(Path("audio.mp3"), work_dir, start_stage="images")

    assert calls == ["images", "render"]


def test_run_pipeline_resuming_past_identify_uses_saved_song_info(tmp_path, monkeypatch):
    """A redo resuming at 'fetch_lyrics' or later never re-runs identify -- it must
    read the original run's title/artist back from song_info.json instead."""
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "song_info.json").write_text(
        json.dumps({"title": "Original Title", "artist": "Original Artist", "duration": 10.0, "alt_titles": []}),
        encoding="utf-8",
    )

    out_path = run_pipeline(Path("songs/original.mp3"), work_dir, start_stage="fetch_lyrics")

    assert out_path.name == "original-title.mp4"


def test_run_pipeline_resuming_past_identify_bootstraps_missing_song_info(tmp_path, monkeypatch):
    """Real bug found live 2026-09-09: a Redo of a song created BEFORE this merge
    (no song_info.json was ever written for it, since the identify stage didn't
    exist yet) must not crash trying to read a file that was never there --
    it should fall back to running identify anyway, honoring any title override."""
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    # Deliberately NOT writing song_info.json here, unlike the "resuming past
    # identify" test above -- this simulates a pre-merge song's work dir.

    out_path = run_pipeline(
        Path("songs/original.mp3"), work_dir, title="Legacy Song Title", start_stage="fetch_lyrics",
    )

    assert out_path.name == "legacy-song-title.mp4"
    assert (work_dir / "song_info.json").exists()  # bootstrapped for next time


def test_run_pipeline_calls_substitute_fallback_images_with_every_generated_path(tmp_path, monkeypatch):
    """A flat placeholder color left in the final video was a real live
    complaint -- run_pipeline must hand every image it generated this run
    (lines + instrumental captions, in order) to substitute_fallback_images
    so any fallback gets a real neighboring image substituted in instead."""
    _patch_common(monkeypatch, tmp_path)
    counter = {"n": 0}

    def _fake_generate(*a, **k):
        counter["n"] += 1
        return Path(f"generated-{counter['n']}.png")

    monkeypatch.setattr("lyricvideo.pipeline.get_or_generate_image", _fake_generate)
    substitute_calls = []
    monkeypatch.setattr(
        "lyricvideo.pipeline.substitute_fallback_images",
        lambda paths: substitute_calls.append(paths),
    )
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    assert len(substitute_calls) == 1
    assert len(substitute_calls[0]) == counter["n"]
    assert substitute_calls[0] == [Path(f"generated-{i}.png") for i in range(1, counter["n"] + 1)]


def test_run_pipeline_detect_chords_writes_chord_track_onto_song(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    from lyricvideo.models import load_song

    saved = load_song(work_dir / "lyrics_timed.json")
    assert saved.chord_track.key == "C major"
    assert saved.chord_track.events[0].label == "C"


def test_song_end_time_is_the_later_of_last_chord_and_last_line():
    song = Song(
        title="t", audio_path="a.mp3",
        lines=[LyricLine(words=[Word(word="hi", start_time=0.0, end_time=12.5)], start_time=0.0, end_time=12.5)],
        chord_track=ChordTrack(events=[ChordEvent(0.0, 10.0, "C")]),
    )
    assert song_end_time(song) == 12.5

    song.chord_track = ChordTrack(events=[ChordEvent(0.0, 20.0, "C")])
    assert song_end_time(song) == 20.0


def test_song_end_time_is_zero_for_an_empty_song():
    assert song_end_time(Song(title="t", audio_path="a.mp3")) == 0.0


def test_run_pipeline_images_stage_generates_every_instrumental_caption_the_timeline_needs(tmp_path, monkeypatch):
    """The images stage must generate an image for every instrumental key the
    render's own image timeline can look up -- including a chord that only
    OVERLAPS a gap's edge (its midpoint inside a sung line), which the old
    midpoint rule skipped, leaving that stretch a flat placeholder color."""
    _patch_common(monkeypatch, tmp_path)
    # Sung 0-2s; chords C 0-3 (midpoint 1.5 is inside the line, but 2-3 is a
    # real instrumental stretch) and G 3-10.
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified", lambda *a, **k: (["hello there"], "sidecar", ""),
    )
    monkeypatch.setattr("lyricvideo.pipeline.align_words", lambda vocals_path, words: [(0.0, 1.0), (1.0, 2.0)])
    monkeypatch.setattr(
        "lyricvideo.pipeline.detect_chords",
        lambda instrumental_stem_path, **kwargs: ChordTrack(
            events=[ChordEvent(0.0, 3.0, "C"), ChordEvent(3.0, 10.0, "G")], key="C major", bpm=100.0,
        ),
    )
    captions = []
    monkeypatch.setattr(
        "lyricvideo.pipeline.get_or_generate_image",
        lambda client, token, gist, text, images_dir, **k: captions.append(text) or Path("x"),
    )

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert captions == ["hello there", "[Instrumental — chord: C]", "[Instrumental — chord: G]"]


def test_run_pipeline_resuming_past_separate_reruns_demucs_when_stems_are_missing(tmp_path, monkeypatch):
    """A resume at fetch_lyrics/align/detect_chords reads the Demucs stems; if
    they aren't on disk (htdemucs/ deleted, or never produced here) the run
    must re-separate rather than crash on the missing file."""
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "song_info.json").write_text(
        json.dumps({"title": "t", "artist": "a", "duration": 10.0, "alt_titles": []}), encoding="utf-8",
    )
    reported = []

    run_pipeline(Path("audio.mp3"), work_dir, start_stage="fetch_lyrics", progress_callback=reported.append)

    assert reported[:2] == ["separate", "fetch_lyrics"]


def test_run_pipeline_resuming_past_separate_skips_demucs_when_stems_exist(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    stems = work_dir / "htdemucs" / "audio"
    stems.mkdir(parents=True)
    import numpy as np
    import soundfile

    for name in ("vocals.wav", "no_vocals.wav"):        # real audio of the song's length (10 s)
        soundfile.write(str(stems / name), np.zeros(10 * 8000), 8000)
    (work_dir / "song_info.json").write_text(
        json.dumps({"title": "t", "artist": "a", "duration": 10.0, "alt_titles": []}), encoding="utf-8",
    )
    reported = []

    run_pipeline(Path("audio.mp3"), work_dir, start_stage="fetch_lyrics", progress_callback=reported.append)

    assert "separate" not in reported


def test_run_pipeline_resuming_at_images_never_needs_the_stems(tmp_path, monkeypatch):
    """images/render never read the stems, so a resume there must not trigger
    a (slow) re-separation just because htdemucs/ is gone (for a song whose chords are saved -- one with none has
    them detected first; see tests/test_pipeline_stages_resume.py)."""
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "song_info.json").write_text(
        json.dumps({"title": "t", "artist": "a", "duration": 10.0, "alt_titles": []}), encoding="utf-8",
    )
    save_song(
        Song(title="t", audio_path="a.mp3", chord_track=ChordTrack(events=[ChordEvent(0.0, 10.0, "C")], key="C major")),
        work_dir / "lyrics_timed.json",
    )
    reported = []

    run_pipeline(Path("audio.mp3"), work_dir, start_stage="images", progress_callback=reported.append)

    assert "separate" not in reported


def test_run_pipeline_images_stage_explains_a_missing_replicate_token(tmp_path, monkeypatch):
    import pytest

    _patch_common(monkeypatch, tmp_path)
    monkeypatch.delenv("REPLICATE_API_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="REPLICATE_API_TOKEN"):
        run_pipeline(Path("audio.mp3"), tmp_path / "work")


def test_ordered_unique_chords_preserves_first_seen_order():
    chord_track = ChordTrack(events=[
        ChordEvent(0.0, 2.0, "G"), ChordEvent(2.0, 4.0, "D"),
        ChordEvent(4.0, 6.0, "Am"), ChordEvent(6.0, 8.0, "G"),
    ])

    assert ordered_unique_chords(chord_track) == ["G", "D", "Am"]


def test_ordered_unique_chords_excludes_no_chord_label():
    chord_track = ChordTrack(events=[
        ChordEvent(0.0, 2.0, "N"), ChordEvent(2.0, 4.0, "C"), ChordEvent(4.0, 6.0, "N"),
    ])

    assert ordered_unique_chords(chord_track) == ["C"]


def test_ordered_unique_chords_empty_track_returns_empty_list():
    assert ordered_unique_chords(ChordTrack()) == []


def test_list_redoable_songs_finds_folders_with_a_completed_run(tmp_path):
    work_root = tmp_path / "work"
    (work_root / "angie-rolling-stones").mkdir(parents=True)
    save_song(
        Song(title="Angie", audio_path="a.mp3"),
        work_root / "angie-rolling-stones" / "lyrics_timed.json",
    )
    (work_root / "still-in-progress").mkdir(parents=True)

    assert list_redoable_songs(work_root) == ["angie-rolling-stones"]


def test_list_redoable_songs_returns_empty_list_when_work_dir_missing(tmp_path):
    assert list_redoable_songs(tmp_path / "does-not-exist") == []


def test_list_redoable_songs_sorted_alphabetically(tmp_path):
    work_root = tmp_path / "work"
    for slug in ["wish-you-were-here", "angie-rolling-stones", "eye-in-the-sky"]:
        (work_root / slug).mkdir(parents=True)
        save_song(Song(title=slug, audio_path="a.mp3"), work_root / slug / "lyrics_timed.json")

    assert list_redoable_songs(work_root) == [
        "angie-rolling-stones", "eye-in-the-sky", "wish-you-were-here",
    ]


def test_load_redo_inputs_reads_audio_path_and_title(tmp_path):
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()
    save_song(
        Song(title="Angie", audio_path="/home/doug/songs/angie.mp3"),
        song_dir / "lyrics_timed.json",
    )

    audio_path, title = load_redo_inputs(song_dir)

    assert audio_path == Path("/home/doug/songs/angie.mp3")
    assert title == "Angie"


def test_load_redo_inputs_prefers_a_local_copy_in_work_dir_over_the_original_path(tmp_path):
    """A batch-run song's original audio_path can point into a staging
    folder the owner has since emptied -- run_pipeline() now copies the
    source audio into the song's own work_dir precisely so Redo has
    something reliable to fall back on. This is that fallback taking
    priority once the local copy exists."""
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()
    save_song(
        Song(title="Angie", audio_path="/batch/staging/angie.mp3"),
        song_dir / "lyrics_timed.json",
    )
    (song_dir / "angie.mp3").write_bytes(b"local copy")

    audio_path, title = load_redo_inputs(song_dir)

    assert audio_path == song_dir / "angie.mp3"
    assert title == "Angie"


def test_song_video_path_returns_the_rendered_mp4(tmp_path):
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()
    save_song(Song(title="Angie", audio_path="a.mp3"), song_dir / "lyrics_timed.json")
    (song_dir / "angie.mp4").write_bytes(b"video")

    assert song_video_path(song_dir) == song_dir / "angie.mp4"


def test_song_video_path_returns_none_when_not_yet_rendered(tmp_path):
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()
    save_song(Song(title="Angie", audio_path="a.mp3"), song_dir / "lyrics_timed.json")

    assert song_video_path(song_dir) is None


def test_whisper_text_for_returns_the_cached_transcript_without_transcribing(tmp_path, monkeypatch):
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()
    save_song(Song(title="Angie", audio_path="angie.mp3"), song_dir / "lyrics_timed.json")
    (song_dir / "transcript.json").write_text(json.dumps({"text": "cached words"}), encoding="utf-8")

    def _must_not_run(*a, **k):
        raise AssertionError("should not transcribe when a cache already exists")

    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", _must_not_run)

    assert whisper_text_for(song_dir) == "cached words"


def test_whisper_text_for_transcribes_the_vocal_stem_when_no_cache_exists(tmp_path, monkeypatch):
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()
    save_song(Song(title="Angie", audio_path="angie.mp3"), song_dir / "lyrics_timed.json")
    vocals_dir = song_dir / "htdemucs" / "angie"
    vocals_dir.mkdir(parents=True)
    (vocals_dir / "vocals.wav").write_bytes(b"x")

    seen = {}

    def _fake_transcribe(vocals_path, work_dir, model=None):
        seen["vocals_path"] = vocals_path
        seen["work_dir"] = work_dir
        return "fresh words"

    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", _fake_transcribe)

    assert whisper_text_for(song_dir) == "fresh words"
    assert seen["vocals_path"] == vocals_dir / "vocals.wav"
    assert seen["work_dir"] == song_dir


def test_whisper_text_for_raises_a_clear_error_with_no_vocal_stem(tmp_path):
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()
    save_song(Song(title="Angie", audio_path="angie.mp3"), song_dir / "lyrics_timed.json")

    with pytest.raises(FileNotFoundError):
        whisper_text_for(song_dir)


def test_whisper_lines_for_groups_heard_words_by_each_lyric_lines_own_time_window(tmp_path, monkeypatch):
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()
    song = Song(
        title="Angie", audio_path="angie.mp3",
        lines=[
            LyricLine(words=[Word("hello", 1.0, 1.4), Word("there", 1.5, 2.0)]),
            LyricLine(words=[Word("second", 10.0, 10.4), Word("line", 10.5, 11.0)]),
        ],
    )
    save_song(song, song_dir / "lyrics_timed.json")
    (song_dir / "transcript.json").write_text(json.dumps({
        "text": "hello there second line",
        "words": [
            {"word": "hello", "start": 1.05, "end": 1.4},
            {"word": "there", "start": 1.55, "end": 2.0},
            {"word": "second", "start": 10.05, "end": 10.4},
            {"word": "line", "start": 10.55, "end": 11.0},
        ],
    }), encoding="utf-8")

    def _must_not_run(*a, **k):
        raise AssertionError("should not transcribe when a cache already exists")

    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", _must_not_run)

    assert whisper_lines_for(song_dir) == ["hello there", "second line"]


def test_whisper_lines_for_marks_a_line_with_nothing_heard_nearby(tmp_path):
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()
    song = Song(title="Angie", audio_path="angie.mp3", lines=[LyricLine(words=[Word("hello", 1.0, 1.4)])])
    save_song(song, song_dir / "lyrics_timed.json")
    (song_dir / "transcript.json").write_text(json.dumps({"text": "", "words": []}), encoding="utf-8")

    assert whisper_lines_for(song_dir) == ["(nothing heard)"]


def test_whisper_lines_for_skips_a_blank_lyric_line(tmp_path):
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()
    song = Song(
        title="Angie", audio_path="angie.mp3",
        lines=[LyricLine(words=[Word("hello", 1.0, 1.4)]), LyricLine(words=[])],
    )
    save_song(song, song_dir / "lyrics_timed.json")
    (song_dir / "transcript.json").write_text(json.dumps({
        "text": "hello", "words": [{"word": "hello", "start": 1.0, "end": 1.4}],
    }), encoding="utf-8")

    assert whisper_lines_for(song_dir) == ["hello"]


def test_whisper_lines_for_transcribes_fresh_when_no_cache_exists(tmp_path):
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()
    song = Song(title="Angie", audio_path="angie.mp3", lines=[LyricLine(words=[Word("hello", 1.0, 1.4)])])
    save_song(song, song_dir / "lyrics_timed.json")
    vocals_dir = song_dir / "htdemucs" / "angie"
    vocals_dir.mkdir(parents=True)
    (vocals_dir / "vocals.wav").write_bytes(b"x")

    class _WordModel:
        def transcribe(self, path, **kwargs):
            words = [SimpleNamespace(word=" hello", start=1.0, end=1.4)]
            segs = [SimpleNamespace(start=0.9, end=1.5, text=" hello", words=words)]
            return iter(segs), SimpleNamespace(language="en", language_probability=0.9)

    assert whisper_lines_for(song_dir, model=_WordModel()) == ["hello"]


def test_song_video_path_returns_none_with_no_lyrics_timed_json(tmp_path):
    song_dir = tmp_path / "angie-rolling-stones"
    song_dir.mkdir()

    assert song_video_path(song_dir) is None


def test_list_rendered_songs_includes_an_already_uploaded_song(tmp_path):
    """Unlike list_pending_uploads(), this backs the single-song Upload
    dropdown -- it must include a song that already uploaded, so the owner
    can force a fresh re-upload (a correction/re-post) for any past song,
    not just their most-recently-generated one."""
    work_root = tmp_path / "work"
    song_dir = work_root / "angie-rolling-stones"
    song_dir.mkdir(parents=True)
    save_song(Song(title="Angie", audio_path="a.mp3"), song_dir / "lyrics_timed.json")
    (song_dir / "angie.mp4").write_bytes(b"video")
    (song_dir / "youtube_state.json").write_text("{}", encoding="utf-8")

    assert list_rendered_songs(work_root) == ["angie-rolling-stones"]


def test_list_rendered_songs_excludes_a_song_with_no_rendered_video_yet(tmp_path):
    work_root = tmp_path / "work"
    song_dir = work_root / "angie-rolling-stones"
    song_dir.mkdir(parents=True)
    save_song(Song(title="Angie", audio_path="a.mp3"), song_dir / "lyrics_timed.json")

    assert list_rendered_songs(work_root) == []


def test_list_rendered_songs_returns_empty_list_when_work_dir_missing(tmp_path):
    assert list_rendered_songs(tmp_path / "does-not-exist") == []


def test_list_rendered_songs_includes_a_nested_easychords_variant_as_its_own_distinct_song(tmp_path):
    """Owner, 2026-09-23: "i dont need twice the folder" -- the EASY CHORD (capo) variant lives nested at
    <song>/easychords/ instead of a sibling `<song>-capo` folder, but must still be its own separately
    listed/uploadable song everywhere else."""
    work_root = tmp_path / "work"
    song_dir = work_root / "bridge-over-troubled-water"
    song_dir.mkdir(parents=True)
    save_song(Song(title="Bridge Over Troubled Water", audio_path="a.mp3"), song_dir / "lyrics_timed.json")
    (song_dir / "bridge-over-troubled-water.mp4").write_bytes(b"video")

    capo_dir = song_dir / "easychords"
    capo_dir.mkdir()
    _settled(song_dir)                                                       # the EASY folder follows its song's key
    save_song(Song(title="Bridge Over Troubled Water EasyChords", audio_path="a.mp3"), capo_dir / "lyrics_timed.json")
    (capo_dir / "bridge-over-troubled-water-easychords.mp4").write_bytes(b"video")

    assert list_rendered_songs(work_root) == [
        "bridge-over-troubled-water", "bridge-over-troubled-water/easychords",
    ]


def _settled(song_dir):
    """A rendered song whose key was settled -- what every song made since 2026-09-26 has (key_decision.py); without it a
    song is held out of the upload lists."""
    from lyricvideo.key_decision import KeyDecision, save_decision
    save_decision(song_dir, KeyDecision(status="confirmed", key="C major", source="agreed", chord_key="C major"))


def test_list_pending_uploads_finds_a_rendered_song_with_no_youtube_state(tmp_path):
    work_root = tmp_path / "work"
    song_dir = work_root / "angie-rolling-stones"
    song_dir.mkdir(parents=True)
    save_song(Song(title="Angie", audio_path="a.mp3"), song_dir / "lyrics_timed.json")
    (song_dir / "angie.mp4").write_bytes(b"video")
    _settled(song_dir)

    assert list_pending_uploads(work_root) == ["angie-rolling-stones"]


def test_list_pending_uploads_includes_a_nested_easychords_variant_independently(tmp_path):
    """The original song can already be uploaded while its EASY CHORD variant is still pending, or vice
    versa -- each one's own youtube_state.json is tracked separately."""
    work_root = tmp_path / "work"
    song_dir = work_root / "bridge-over-troubled-water"
    song_dir.mkdir(parents=True)
    save_song(Song(title="Bridge Over Troubled Water", audio_path="a.mp3"), song_dir / "lyrics_timed.json")
    (song_dir / "bridge-over-troubled-water.mp4").write_bytes(b"video")
    (song_dir / "youtube_state.json").write_text("{}", encoding="utf-8")   # original already uploaded

    capo_dir = song_dir / "easychords"
    capo_dir.mkdir()
    save_song(Song(title="Bridge Over Troubled Water EasyChords", audio_path="a.mp3"), capo_dir / "lyrics_timed.json")
    (capo_dir / "bridge-over-troubled-water-easychords.mp4").write_bytes(b"video")   # capo variant not uploaded yet
    # What build_capo_variant writes: the marker, made for the song's settled (hard) key -- the EASY folder follows it.
    from lyricvideo.chord_theory import save_easy_chord_capo_marker
    from lyricvideo.key_decision import KeyDecision, save_decision
    save_easy_chord_capo_marker(capo_dir, 1, "D", "Eb major", "Bridge Over Troubled Water")
    save_decision(song_dir, KeyDecision(status="confirmed", key="Eb major", source="agreed", chord_key="Eb major"))

    assert list_pending_uploads(work_root) == ["bridge-over-troubled-water/easychords"]


def test_list_pending_uploads_excludes_a_song_already_recorded_as_uploaded(tmp_path):
    work_root = tmp_path / "work"
    song_dir = work_root / "angie-rolling-stones"
    song_dir.mkdir(parents=True)
    save_song(Song(title="Angie", audio_path="a.mp3"), song_dir / "lyrics_timed.json")
    (song_dir / "angie.mp4").write_bytes(b"video")
    (song_dir / "youtube_state.json").write_text("{}", encoding="utf-8")

    assert list_pending_uploads(work_root) == []


def test_list_pending_uploads_excludes_a_song_with_no_rendered_video_yet(tmp_path):
    work_root = tmp_path / "work"
    song_dir = work_root / "angie-rolling-stones"
    song_dir.mkdir(parents=True)
    save_song(Song(title="Angie", audio_path="a.mp3"), song_dir / "lyrics_timed.json")

    assert list_pending_uploads(work_root) == []


def test_list_pending_uploads_returns_empty_list_when_work_dir_missing(tmp_path):
    assert list_pending_uploads(tmp_path / "does-not-exist") == []


def test_list_flagged_songs_finds_a_rendered_song_with_a_concern(tmp_path):
    work_root = tmp_path / "work"
    song_dir = work_root / "angie-rolling-stones"
    song_dir.mkdir(parents=True)
    save_song(
        Song(title="Angie", audio_path="a.mp3", lyrics_accuracy_concern="looks like the wrong song"),
        song_dir / "lyrics_timed.json",
    )
    (song_dir / "angie.mp4").write_bytes(b"video")

    assert list_flagged_songs(work_root) == ["angie-rolling-stones"]


def test_list_flagged_songs_excludes_a_song_with_no_concern(tmp_path):
    work_root = tmp_path / "work"
    song_dir = work_root / "angie-rolling-stones"
    song_dir.mkdir(parents=True)
    save_song(Song(title="Angie", audio_path="a.mp3"), song_dir / "lyrics_timed.json")
    (song_dir / "angie.mp4").write_bytes(b"video")
    _settled(song_dir)

    assert list_flagged_songs(work_root) == []


def test_list_flagged_songs_excludes_a_song_already_uploaded(tmp_path):
    """A flagged song the owner already uploaded anyway (Upload Anyway)
    drops off this list on its own -- no separate "dismiss" needed."""
    work_root = tmp_path / "work"
    song_dir = work_root / "angie-rolling-stones"
    song_dir.mkdir(parents=True)
    save_song(
        Song(title="Angie", audio_path="a.mp3", lyrics_accuracy_concern="looks wrong"),
        song_dir / "lyrics_timed.json",
    )
    (song_dir / "angie.mp4").write_bytes(b"video")
    (song_dir / "youtube_state.json").write_text("{}", encoding="utf-8")

    assert list_flagged_songs(work_root) == []


def test_list_flagged_songs_excludes_a_song_with_no_rendered_video_yet(tmp_path):
    work_root = tmp_path / "work"
    song_dir = work_root / "angie-rolling-stones"
    song_dir.mkdir(parents=True)
    save_song(
        Song(title="Angie", audio_path="a.mp3", lyrics_accuracy_concern="looks wrong"),
        song_dir / "lyrics_timed.json",
    )

    assert list_flagged_songs(work_root) == []


def test_list_flagged_songs_returns_empty_list_when_work_dir_missing(tmp_path):
    assert list_flagged_songs(tmp_path / "does-not-exist") == []


def test_backup_song_outputs_copies_video_and_timed_json(tmp_path):
    work_dir = tmp_path / "angie-rolling-stones"
    work_dir.mkdir()
    (work_dir / "angie.mp4").write_bytes(b"old video bytes")
    save_song(Song(title="Angie", audio_path="a.mp3"), work_dir / "lyrics_timed.json")

    backup_dir = backup_song_outputs(work_dir, "angie", now=datetime(2026, 9, 8, 12, 0, 0))

    assert backup_dir == work_dir / "redo_backup_20260908-120000"
    assert (backup_dir / "angie.mp4").read_bytes() == b"old video bytes"
    assert (backup_dir / "lyrics_timed.json").exists()
    assert (work_dir / "angie.mp4").exists()
    assert (work_dir / "lyrics_timed.json").exists()


def test_backup_song_outputs_returns_none_when_nothing_to_back_up(tmp_path):
    work_dir = tmp_path / "brand-new-song"
    work_dir.mkdir()

    assert backup_song_outputs(work_dir, "brand-new-song", now=datetime(2026, 9, 8, 12, 0, 0)) is None


def test_backup_song_outputs_backs_up_whichever_of_the_two_exists(tmp_path):
    work_dir = tmp_path / "angie-rolling-stones"
    work_dir.mkdir()
    (work_dir / "angie.mp4").write_bytes(b"old video bytes")

    backup_dir = backup_song_outputs(work_dir, "angie", now=datetime(2026, 9, 8, 12, 0, 0))

    assert (backup_dir / "angie.mp4").exists()
    assert not (backup_dir / "lyrics_timed.json").exists()


def test_prepare_images_for_fresh_regeneration_moves_existing_dir_aside(tmp_path):
    work_dir = tmp_path / "angie-rolling-stones"
    images_dir = work_dir / "images"
    images_dir.mkdir(parents=True)
    (images_dir / "abc123.png").write_bytes(b"old image bytes")

    moved_to = prepare_images_for_fresh_regeneration(images_dir, now=datetime(2026, 9, 8, 12, 0, 0))

    assert moved_to == work_dir / "images_prior_20260908-120000"
    assert (moved_to / "abc123.png").read_bytes() == b"old image bytes"
    assert not images_dir.exists()
    assert not moved_to.name.startswith("images_backup_")


def test_prepare_images_for_fresh_regeneration_returns_none_when_no_images_dir(tmp_path):
    images_dir = tmp_path / "angie-rolling-stones" / "images"

    assert prepare_images_for_fresh_regeneration(images_dir, now=datetime(2026, 9, 8, 12, 0, 0)) is None


def test_run_pipeline_no_settings_argument_uses_all_defaults(tmp_path, monkeypatch):
    """Backward-compatibility contract: omitting settings entirely must call
    detect_chords/assemble_video with exactly the same Settings-derived values
    as before this feature existed. chord_legend_labels and capo are the two
    exceptions -- neither is derived from Settings (chord_legend_labels comes from
    the song's own chord_track; capo is run_pipeline's own direct argument, added
    2026-09-23 for the EASY CHORD capo-conversion feature), so both are always
    passed regardless of whether settings is None. So is melody_tab and guitar_part (its own notes; None here: tests
    never find real notes) and song_time (its bars)."""
    from lyricvideo.time_signature import SongTime
    _patch_common(monkeypatch, tmp_path)
    captured = {}

    def spying_detect_chords(path, **kwargs):
        captured["detect_chords_kwargs"] = kwargs
        return ChordTrack(events=[ChordEvent(0.0, 1.0, "C")])

    def spying_assemble_video(*args, **kwargs):
        captured["assemble_video_kwargs"] = kwargs

    monkeypatch.setattr("lyricvideo.pipeline.detect_chords", spying_detect_chords)
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", spying_assemble_video)

    work_dir = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work_dir)

    assert captured["detect_chords_kwargs"] == {}
    assert captured["assemble_video_kwargs"] == {
        "chord_legend_labels": ["C"], "capo": None, "key_label": None, "melody_tab": None, "guitar_part": None, "bass_part": None, "song_time": SongTime(), "tuning": None,
    }


def test_run_pipeline_settings_reach_detect_chords(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    captured = {}

    def spying_detect_chords(path, **kwargs):
        captured["kwargs"] = kwargs
        return ChordTrack(events=[ChordEvent(0.0, 1.0, "C")])

    monkeypatch.setattr("lyricvideo.pipeline.detect_chords", spying_detect_chords)

    settings = Settings(snap_chords_to_key=False, prefer_flats=False,
                        include_seventh_chords=True, min_chord_seconds=1.0)
    work_dir = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work_dir, settings=settings)

    assert captured["kwargs"] == {
        "snap_chords_to_key": False, "prefer_flats": False,
        "include_seventh_chords": True, "min_chord_seconds": 1.0,
    }


def test_a_new_song_without_its_tabs_waits_before_its_pictures(tmp_path, monkeypatch):
    """Owner, 2027-01-01 ("Build it"): a song that doesn't have enough is held and says what is missing; Render Anyway goes on."""
    from lyricvideo.pipeline import HELD_MARKER, HeldBeforeVideo

    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr("lyricvideo.pipeline.settle_from_tabs", lambda *a, **k: "there is no folder of printed tabs for Song - Band")
    monkeypatch.setattr("lyricvideo.pipeline._checked_song_images", lambda *a, **k: pictures.append(a))
    pictures, work_dir = [], tmp_path / "work"
    with pytest.raises(HeldBeforeVideo) as held:
        run_pipeline(Path("audio.mp3"), work_dir, settings=Settings())
    assert held.value.concern.startswith("Tabs check: there is no folder") and "Render Anyway" in held.value.concern
    assert (work_dir / HELD_MARKER).exists() and not pictures
    run_pipeline(Path("audio.mp3"), work_dir, settings=Settings(), start_stage="images", end_stage="images")
    run_pipeline(Path("audio.mp3"), tmp_path / "other", settings=Settings(hold_without_tabs=False), end_stage="images")
    assert len(pictures) == 2


def test_run_pipeline_settings_reach_assemble_video(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    captured = {}

    def spying_assemble_video(*args, **kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", spying_assemble_video)

    settings = Settings(
        resolution="720p (1280x720)", fps=30, encoder="libx265", crf=24,
        lyric_size=52, text_color="#ff0000", accent_color="#00ff00",
        dim_text_color="#0000ff", panel_color="#111111", panel_alpha=100,
        chord_now_size=70, chord_next_size=36, show_chord_timeline=False,
        show_key_bpm=False, timeline_window_sec=8.0,
    )
    work_dir = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work_dir, settings=settings)

    assert captured["kwargs"]["frame_size"] == (1280, 720)
    assert captured["kwargs"]["fps"] == 30
    assert captured["kwargs"]["encoder"] == "libx265"
    assert captured["kwargs"]["crf"] == 24
    assert captured["kwargs"]["lyric_size"] == 52
    assert captured["kwargs"]["text_color"] == (255, 0, 0)
    assert captured["kwargs"]["accent_color"] == (0, 255, 0)
    assert captured["kwargs"]["dim_text_color"] == (0, 0, 255)
    assert captured["kwargs"]["panel_color"] == (17, 17, 17)
    assert captured["kwargs"]["panel_alpha"] == 100
    assert captured["kwargs"]["chord_now_size"] == 70
    assert captured["kwargs"]["chord_next_size"] == 36
    assert captured["kwargs"]["show_chord_timeline"] is False
    assert captured["kwargs"]["show_key_bpm"] is False
    assert captured["kwargs"]["timeline_window_sec"] == 8.0


def test_run_pipeline_passes_ordered_unique_chords_to_assemble_video(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    captured = {}

    def spying_assemble_video(*args, **kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", spying_assemble_video)
    monkeypatch.setattr(
        "lyricvideo.pipeline.detect_chords",
        lambda path, **kwargs: ChordTrack(events=[
            ChordEvent(0.0, 1.0, "G"), ChordEvent(1.0, 2.0, "D"), ChordEvent(2.0, 3.0, "G"),
        ]),
    )

    work_dir = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work_dir)

    assert captured["kwargs"]["chord_legend_labels"] == ["G", "D"]


def test_run_pipeline_passes_capo_through_to_assemble_video(tmp_path, monkeypatch):
    """Owner, 2026-09-23: the EASY CHORD (capo-conversion) video feature -- run_pipeline() needs to hand its
    own `capo` argument straight to assemble_video() so the CAPO N badge only ever appears on that variant."""
    _patch_common(monkeypatch, tmp_path)
    captured = {}

    def spying_assemble_video(*args, **kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", spying_assemble_video)

    work_dir = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work_dir, capo=3)

    assert captured["kwargs"]["capo"] == 3


def test_run_pipeline_capo_defaults_to_none(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    captured = {}

    def spying_assemble_video(*args, **kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", spying_assemble_video)

    work_dir = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work_dir)

    assert captured["kwargs"]["capo"] is None


def test_run_pipeline_explains_a_song_with_no_lyric_text_instead_of_dying_in_the_aligner(tmp_path, monkeypatch):
    """fetch_lyric_lines_verified returns [] when nothing was found anywhere
    (or the track is flagged instrumental); the align stage then aborted
    inside the aligner with "no words to align", which says nothing about
    what to do next."""
    import pytest

    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified",
        lambda *a, **k: ([], "", "No lyrics found from any source."),
    )

    with pytest.raises(RuntimeError, match=r"No lyrics were found for 'Test Song'.*audio\.lrc"):
        run_pipeline(Path("audio.mp3"), tmp_path / "work")


def test_run_pipeline_gives_the_lyrics_fetch_an_audio_check_built_from_the_transcript(tmp_path, monkeypatch):
    from lyricvideo.lyric_audio_match import audio_match_passes

    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", lambda vocals, work_dir, **k: "pale morning harbor lantern")
    seen = {}

    def fake_fetch(*args, **kwargs):
        seen["audio_check"] = kwargs.get("audio_check")
        return ["pale morning harbor lantern"], "lrclib", ""

    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", fake_fetch)

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    check = seen["audio_check"]
    assert callable(check)
    assert audio_match_passes(check(["pale morning harbor lantern"]))
    assert not audio_match_passes(check(["thunder rolling over concrete valleys"]))


def test_run_pipeline_falls_back_to_the_text_check_when_transcription_fails(tmp_path, monkeypatch, capsys):
    _patch_common(monkeypatch, tmp_path)

    def broken(*a, **k):
        raise RuntimeError("model download blocked")

    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", broken)
    seen = {}

    def fake_fetch(*args, **kwargs):
        seen["audio_check"] = kwargs.get("audio_check", "missing")
        return ["hello there"], "lrclib", ""

    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", fake_fetch)

    run_pipeline(Path("audio.mp3"), tmp_path / "work")  # must not raise

    assert seen["audio_check"] is None
    assert "model download blocked" in capsys.readouterr().err


def test_run_pipeline_tells_the_log_when_lyrics_were_verified_against_the_audio(tmp_path, monkeypatch, capsys):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified", lambda *a, **k: (["hello there"], "lrclib", ""),
    )

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert "verified against the audio (source: lrclib)" in capsys.readouterr().out


def test_run_pipeline_warns_in_the_log_when_lyrics_could_not_be_confirmed(tmp_path, monkeypatch, capsys):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified",
        lambda *a, **k: (["hello there"], "lrclib", "Only 41% of these lyrics match what is sung; lines 3-9 don't match the audio."),
    )

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    err = capsys.readouterr().err
    assert "could not be confirmed against the audio" in err
    assert "lines 3-9" in err
    assert "Flagged for Lyrics Review" in err


def test_run_pipeline_says_it_is_listening_before_the_slow_transcription(tmp_path, monkeypatch, capsys):
    """Transcribing takes about a minute; the log must not sit silent meanwhile."""
    _patch_common(monkeypatch, tmp_path)
    order = []
    monkeypatch.setattr(
        "lyricvideo.pipeline.transcribe_vocals",
        lambda *a, **k: order.append("transcribe") or "hello there my friend",
    )
    monkeypatch.setattr(
        "lyricvideo.pipeline.print",
        lambda *a, **k: order.append(("print", " ".join(str(x) for x in a))),
        raising=False,
    )

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    first_listening = next(i for i, x in enumerate(order) if isinstance(x, tuple) and "Listening" in x[1])
    assert first_listening < order.index("transcribe")


def test_run_pipeline_gives_the_lyrics_fetch_a_repair_step_that_saves_its_suggestion(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    segments = [{"start": 1.0, "end": 3.0, "text": "hello there my friend"}]
    monkeypatch.setattr("lyricvideo.pipeline.load_transcript_segments", lambda work_dir: segments)
    calls = {}

    def fake_reconcile_lyrics(client, lines, match, segs):
        calls.update(client=client, lines=lines, segments=segs)
        return ["hello there", "my friend"], ["line 2 replaced"]

    monkeypatch.setattr("lyricvideo.pipeline.reconcile_lyrics", fake_reconcile_lyrics)
    seen = {}

    def fake_fetch(*args, **kwargs):
        seen["reconcile"] = kwargs.get("reconcile")
        return ["hello there"], "lrclib", ""

    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", fake_fetch)
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    result = seen["reconcile"](["some line"], object())
    assert result == (["hello there", "my friend"], ["line 2 replaced"])
    assert calls["lines"] == ["some line"] and calls["segments"] == segments
    # The suggestion is saved for the owner to read; it is never fed back into the video.
    assert (work_dir / "lyrics_suggested.txt").read_text(encoding="utf-8").splitlines() == ["hello there", "my friend"]


def test_run_pipeline_offers_no_repair_step_when_the_audio_could_not_be_checked(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    seen = {}

    def fake_fetch(*args, **kwargs):
        seen["reconcile"] = kwargs.get("reconcile", "missing")
        return ["hello there"], "lrclib", ""

    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", fake_fetch)

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert seen["reconcile"] is None


def test_run_pipeline_gives_the_lyrics_fetch_an_ai_judge_that_reads_the_saved_transcript(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    segments = [{"start": 1.0, "end": 3.0, "text": "hello there my friend"}]
    monkeypatch.setattr("lyricvideo.pipeline.load_transcript_segments", lambda work_dir: segments)
    calls = {}

    def fake_arbitrate(client, lines, match, segs):
        calls.update(client=client, lines=lines, segments=segs)
        return "the-judgement"

    monkeypatch.setattr("lyricvideo.pipeline.arbitrate", fake_arbitrate)
    seen = {}

    def fake_fetch(*args, **kwargs):
        seen["arbiter"] = kwargs.get("arbiter")
        return ["hello there"], "lrclib", ""

    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", fake_fetch)

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert seen["arbiter"](["some line"], object()) == "the-judgement"
    assert calls["lines"] == ["some line"] and calls["segments"] == segments


def test_run_pipeline_offers_no_ai_judge_when_the_audio_could_not_be_checked(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    seen = {}

    def fake_fetch(*args, **kwargs):
        seen["arbiter"] = kwargs.get("arbiter", "missing")
        return ["hello there"], "lrclib", ""

    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", fake_fetch)

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert seen["arbiter"] is None


def test_run_pipeline_says_when_ai_review_accepted_lyrics_the_recognizer_could_not_confirm(tmp_path, monkeypatch, capsys):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified", lambda *a, **k: (["hello there"], "lrclib+ai-confirmed", ""),
    )

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    out = capsys.readouterr().out
    assert "AI review" in out and "speech-recognition" in out and "lrclib" in out


def _truncated_stems(work_dir, audio_stem="audio", seconds=5):
    import numpy as np
    import soundfile

    stem_dir = work_dir / "htdemucs" / audio_stem
    stem_dir.mkdir(parents=True)
    for name in ("vocals.wav", "no_vocals.wav"):
        soundfile.write(str(stem_dir / name), np.zeros(seconds * 8000), 8000)


def test_run_pipeline_reruns_separation_when_the_stems_on_disk_are_truncated(tmp_path, monkeypatch):
    """Real ('Ironic'): 43-second stems for a 230-second song were used silently, for both the lyric
    alignment and the chords. Resuming past separation must notice and run Demucs again."""
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "song_info.json").write_text(json.dumps({"title": "Test Song", "artist": "A", "duration": 60.0, "alt_titles": []}))
    _truncated_stems(work_dir)
    calls = []
    monkeypatch.setattr("lyricvideo.pipeline.separate_vocals", lambda *a, **k: calls.append(k) or tmp_path / "vocals.wav")

    run_pipeline(Path("audio.mp3"), work_dir, start_stage="fetch_lyrics")

    assert len(calls) == 1
    assert calls[0]["expected_seconds"] == 60.0


def test_run_pipeline_keeps_complete_stems_and_does_not_rerun_demucs(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "song_info.json").write_text(json.dumps({"title": "Test Song", "artist": "A", "duration": 5.0, "alt_titles": []}))
    _truncated_stems(work_dir, seconds=5)               # 5 s stems for a 5 s song: complete
    monkeypatch.setattr(
        "lyricvideo.pipeline.separate_vocals",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("complete stems must not be re-separated")),
    )

    run_pipeline(Path("audio.mp3"), work_dir, start_stage="fetch_lyrics")


def test_run_pipeline_tells_the_separation_stage_how_long_the_song_is(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    seen = {}
    monkeypatch.setattr(
        "lyricvideo.pipeline.separate_vocals",
        lambda *a, **k: seen.update(k) or tmp_path / "vocals.wav",
    )

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert seen["expected_seconds"] == 10.0             # the stubbed identify stage reports 10 s


# --- anchored alignment + the sync check (2026-09-19) -----------------------------------------------

_SYNC_LINES = [
    "the river runs beside the old stone mill", "and morning fog lies heavy on the hill",
    "a lantern swings above the wooden door", "i wait for you like i have waited before",
    "the winter came and covered every road", "we traded all our dreams for heavy loads",
    "a whisper crossed the empty market square", "and told me you were waiting for me there",
]
_TRUE_STARTS = [10.0, 16.0, 22.0, 28.0, 34.0, 40.0, 46.0, 52.0]


def _heard_at(starts):
    return [
        {"word": w, "start": s + i * 0.4, "end": s + i * 0.4 + 0.35}
        for s, line in zip(starts, _SYNC_LINES) for i, w in enumerate(line.split())
    ]


def _times_starting_at(starts):
    times = []
    for s, line in zip(starts, _SYNC_LINES):
        times.extend((s + i * 0.4, s + i * 0.4 + 0.35) for i in range(len(line.split())))
    return times


def _sync_setup(monkeypatch, tmp_path, whole_starts, anchored_starts, heard=True):
    import torch

    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr("lyricvideo.pipeline._vocal_stem_seconds", lambda path: 60.0)  # a 60 s stem
    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", lambda *a, **k: (list(_SYNC_LINES), "lrclib", ""))
    monkeypatch.setattr("lyricvideo.pipeline.load_transcript_words", lambda work_dir: _heard_at(_TRUE_STARTS) if heard else [])
    used = {"whole": 0, "anchored": 0, "prepared": 0}
    monkeypatch.setattr("lyricvideo.pipeline.prepare_alignment", lambda *a, **k: used.__setitem__("prepared", used["prepared"] + 1) or object())

    def whole(vocals_path, words, prepared=None):
        used["whole"] += 1
        return _times_starting_at(whole_starts)

    def anchored(vocals_path, lines_words, anchors, prepared=None, **k):
        used["anchored"] += 1
        return _times_starting_at(anchored_starts), []

    monkeypatch.setattr("lyricvideo.pipeline.align_words", whole)
    monkeypatch.setattr("lyricvideo.pipeline.align_words_anchored", anchored)
    return used


def _heard_at_with_line_garbled(starts, garbled_line_index):
    """Like _heard_at, but every word of one line is replaced with a token that matches nothing in the lyrics --
    Whisper's real failure mode (Boris the Spider): it clearly hears something sung right there, just not the real
    words, so the line is scored OUT rather than excused as unjudged."""
    out = []
    for li, (s, line) in enumerate(zip(starts, _SYNC_LINES)):
        for i, w in enumerate(line.split()):
            out.append({"word": "garbled" if li == garbled_line_index else w, "start": s + i * 0.4, "end": s + i * 0.4 + 0.35})
    return out


def _sync_setup_with_real_gate(monkeypatch, tmp_path, whole_starts, anchored_starts):
    """_sync_setup, but with the REAL timing_gate.settle_alignment restored: _patch_common stubs it to an always-
    100%-pass fake (documented there as being for the file's many two-line-song tests that "rightly cannot" be sync-
    checked at all) -- fine for tests that only check WHICH alignment's times got applied, but it silently discards
    any real concern text, hiding exactly the class of bug this reproduces."""
    from lyricvideo.timing_gate import settle_alignment as real_settle_alignment

    used = _sync_setup(monkeypatch, tmp_path, whole_starts, anchored_starts)
    monkeypatch.setattr("lyricvideo.pipeline.settle_alignment", real_settle_alignment)
    monkeypatch.setattr("lyricvideo.pipeline.vocal_loudness", lambda path: [])
    return used


def test_a_redo_uses_a_saved_whisper_correction_to_confirm_a_misheard_but_correctly_placed_line(tmp_path, monkeypatch):
    """Real incident, 2026-09-27 ("Boris the Spider"): a Redo re-ran _align_lyrics from scratch and produced the
    IDENTICAL "out of sync" concern even after the owner saved a Whisper correction, because _align_lyrics built its
    own concern straight from the raw transcript, never consulting a saved correction. A correctly-placed line whose
    words Whisper mis-transcribed (not missed entirely) must be excused by a saved correction on the very next Redo,
    not only in a read-only re-judge of an unrelated list."""
    from lyricvideo.owner_whisper import save_owner_whisper_line
    from lyricvideo.pipeline import HeldBeforeVideo

    _sync_setup_with_real_gate(monkeypatch, tmp_path, _TRUE_STARTS, [s + 99 for s in _TRUE_STARTS])
    monkeypatch.setattr("lyricvideo.pipeline.load_transcript_words", lambda work_dir: _heard_at_with_line_garbled(_TRUE_STARTS, 3))
    work_dir = tmp_path / "work"

    with pytest.raises(HeldBeforeVideo) as held:                          # first render: line 4 (1-indexed) is out of sync, 87.5% < 90%
        run_pipeline(Path("audio.mp3"), work_dir)
    assert "4" in str(held.value) and "87.5%" in str(held.value)

    save_owner_whisper_line(work_dir, 3, _SYNC_LINES[3], _SYNC_LINES[3])   # the owner confirms line 3 (0-indexed) by ear
    run_pipeline(Path("audio.mp3"), work_dir)                              # Redo: must NOT be held any more

    after = load_song(work_dir / "lyrics_timed.json").lyrics_accuracy_concern
    assert after == ""


def test_a_line_with_no_correction_is_unaffected_by_an_unrelated_one(tmp_path, monkeypatch):
    from lyricvideo.owner_whisper import save_owner_whisper_line
    from lyricvideo.pipeline import HeldBeforeVideo

    _sync_setup_with_real_gate(monkeypatch, tmp_path, _TRUE_STARTS, [s + 99 for s in _TRUE_STARTS])
    monkeypatch.setattr("lyricvideo.pipeline.load_transcript_words", lambda work_dir: _heard_at_with_line_garbled(_TRUE_STARTS, 3))
    work_dir = tmp_path / "work"
    with pytest.raises(HeldBeforeVideo):
        run_pipeline(Path("audio.mp3"), work_dir)

    save_owner_whisper_line(work_dir, 5, _SYNC_LINES[5], _SYNC_LINES[5])   # a DIFFERENT, already-fine line
    with pytest.raises(HeldBeforeVideo) as held:
        run_pipeline(Path("audio.mp3"), work_dir)

    assert "4" in str(held.value)   # line 3 (0-indexed)/4 (1-indexed) is still genuinely unconfirmed


def test_a_whole_song_alignment_that_agrees_with_what_was_heard_is_kept(tmp_path, monkeypatch, capsys):
    used = _sync_setup(monkeypatch, tmp_path, _TRUE_STARTS, [s + 99 for s in _TRUE_STARTS])
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    song = load_song(work_dir / "lyrics_timed.json")
    assert abs(song.lines[0].words[0].start_time - 10.0) < 0.01
    assert "sync" not in song.lyrics_accuracy_concern.lower() and "timing" not in song.lyrics_accuracy_concern.lower()
    assert "whole-song" in capsys.readouterr().out


def test_a_drifted_whole_song_alignment_is_replaced_by_the_anchored_one(tmp_path, monkeypatch, capsys):
    """Real ('Girls Just Want to Have Fun'): the whole-song pass put lines 20-50 s early."""
    drifted = [max(0.0, s - 25.0) for s in _TRUE_STARTS]
    _sync_setup(monkeypatch, tmp_path, drifted, _TRUE_STARTS)
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    song = load_song(work_dir / "lyrics_timed.json")
    assert abs(song.lines[3].words[0].start_time - 28.0) < 0.01           # the anchored time, not the drifted one
    assert song.lyrics_accuracy_concern == ""
    assert "anchored" in capsys.readouterr().out


def test_a_song_whose_timing_cannot_be_fixed_is_set_aside_for_review(tmp_path, monkeypatch):
    _sync_setup(monkeypatch, tmp_path, [max(0.0, s - 25.0) for s in _TRUE_STARTS], [s + 30.0 for s in _TRUE_STARTS])
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    concern = load_song(work_dir / "lyrics_timed.json").lyrics_accuracy_concern
    assert "timing" in concern.lower() and "review" in concern.lower()


def test_without_word_timings_the_original_whole_song_alignment_is_used_unchanged(tmp_path, monkeypatch):
    used = _sync_setup(monkeypatch, tmp_path, _TRUE_STARTS, _TRUE_STARTS, heard=False)

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert used == {"whole": 1, "anchored": 0, "prepared": 0}


def test_the_timing_concern_is_added_to_an_existing_lyrics_concern(tmp_path, monkeypatch):
    _sync_setup(monkeypatch, tmp_path, [max(0.0, s - 25.0) for s in _TRUE_STARTS], [s + 30.0 for s in _TRUE_STARTS])
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified",
        lambda *a, **k: (list(_SYNC_LINES), "lrclib", "Only 60% of these lyrics match what is sung."),
    )
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    concern = load_song(work_dir / "lyrics_timed.json").lyrics_accuracy_concern
    assert concern.startswith("Only 60%") and "timing" in concern.lower()


def test_words_heard_in_a_silent_stretch_do_not_anchor_any_line(tmp_path, monkeypatch):
    """Real ('Girls Just Want to Have Fun'): Whisper 'heard' words after the vocals had gone silent, which
    anchored a line at the wrong time and dragged the rest into the silent tail."""
    used = _sync_setup(monkeypatch, tmp_path, _TRUE_STARTS, _TRUE_STARTS)
    ghost_starts = _TRUE_STARTS[:6] + [50.0, 56.0]                        # the last two lines "heard" in silence
    monkeypatch.setattr("lyricvideo.pipeline.load_transcript_words", lambda work_dir: _heard_at(ghost_starts))
    monkeypatch.setattr("lyricvideo.pipeline.vocal_loudness", lambda path: [0.5] * 90 + [0.0] * 30)   # voiced to 45 s
    seen = {}

    def anchored(vocals_path, lines_words, anchors, prepared=None, **k):
        seen["anchors"] = sorted(anchors)
        return _times_starting_at(_TRUE_STARTS), []

    monkeypatch.setattr("lyricvideo.pipeline.align_words", lambda vocals_path, words, prepared=None: _times_starting_at([s - 30 for s in _TRUE_STARTS]))
    monkeypatch.setattr("lyricvideo.pipeline.align_words_anchored", anchored)

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert seen["anchors"] == [0, 1, 2, 3, 4, 5]


def test_the_lyrics_stage_saves_the_sources_line_times_for_the_aligner(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)

    def fetch(*args, **kwargs):
        kwargs["times_out"]["line_times"] = [1.5, 4.0]
        return ["hello there", "my friend"], "lrclib", ""

    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", fetch)
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    assert json.loads((work_dir / "lyric_lines.json").read_text())["line_times"] == [1.5, 4.0]


def test_lrclib_line_times_repair_whisper_anchors_that_picked_the_wrong_chorus_copy(tmp_path, monkeypatch):
    """Real ('Girls Just Want to Have Fun'): repeated lines were anchored to the wrong occurrence, 20-30 s off."""
    _sync_setup(monkeypatch, tmp_path, _TRUE_STARTS, _TRUE_STARTS)
    wrong = list(_TRUE_STARTS)
    wrong[5] = 100.0                                     # line 6 "heard" at the wrong copy
    monkeypatch.setattr("lyricvideo.pipeline.load_transcript_words", lambda work_dir: _heard_at(wrong))
    monkeypatch.setattr("lyricvideo.pipeline.vocal_loudness", lambda path: [])

    def fetch(*args, **kwargs):
        kwargs["times_out"]["line_times"] = [s - 3.0 for s in _TRUE_STARTS]     # lrclib's edition runs 3 s earlier
        return list(_SYNC_LINES), "lrclib", ""

    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", fetch)
    seen = {}

    def anchored(vocals_path, lines_words, anchors, prepared=None, **k):
        seen["anchors"] = anchors
        return _times_starting_at(_TRUE_STARTS), []

    monkeypatch.setattr("lyricvideo.pipeline.align_words", lambda vocals_path, words, prepared=None: _times_starting_at([s - 30 for s in _TRUE_STARTS]))
    monkeypatch.setattr("lyricvideo.pipeline.align_words_anchored", anchored)

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert abs(seen["anchors"][5].start - _TRUE_STARTS[5]) < 0.6         # lrclib + the offset, not the bad 100.0


def _loud_song_setup(monkeypatch, tmp_path, source_times):
    """Whisper hears lines 1-3 about 9 s late (a consistent run, so combine_anchors keeps it) -- only ~62% agree.
    Precision (lyricvideo/precision.py) needs plenty of heard words; with too few the line-level gate is used."""
    _sync_setup(monkeypatch, tmp_path, _TRUE_STARTS, _TRUE_STARTS)
    monkeypatch.setattr("lyricvideo.precision.MIN_MATCHED_WORDS", 10**6)
    misheard = [s + 9.0 if i < 3 else s for i, s in enumerate(_TRUE_STARTS)]
    monkeypatch.setattr("lyricvideo.pipeline.load_transcript_words", lambda work_dir: _heard_at(misheard))
    monkeypatch.setattr("lyricvideo.pipeline.vocal_loudness", lambda path: [])

    def fetch(*args, **kwargs):
        kwargs["times_out"]["line_times"] = source_times
        return list(_SYNC_LINES), "netease", ""

    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", fetch)


def test_a_loud_song_whisper_only_half_confirms_is_kept_when_the_sources_own_line_times_agree(tmp_path, monkeypatch):
    """Real ('Back in the Saddle', 2026-09-19): NetEase's timestamps agreed on 31 of 33 lines, Whisper on ~70%."""
    _loud_song_setup(monkeypatch, tmp_path, [s - 0.5 for s in _TRUE_STARTS])
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    assert load_song(work_dir / "lyrics_timed.json").lyrics_accuracy_concern == ""


def test_the_same_song_is_set_aside_when_the_source_has_no_line_times(tmp_path, monkeypatch):
    _loud_song_setup(monkeypatch, tmp_path, None)
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    assert "review" in load_song(work_dir / "lyrics_timed.json").lyrics_accuracy_concern.lower()


def test_the_better_alignment_is_used_line_by_line_and_reported_as_blended(tmp_path, monkeypatch, capsys):
    """Real (Go Your Own Way, Money, The Chain 2026-09-19): the whole-song pass was exact on some lines and 2 s late
    on others, the anchored pass the reverse; neither alone was right."""
    whole = [s if i < 4 else s + 2.0 for i, s in enumerate(_TRUE_STARTS)]
    anchored = [s + 2.0 if i < 4 else s for i, s in enumerate(_TRUE_STARTS)]
    _sync_setup(monkeypatch, tmp_path, whole, anchored)
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    song = load_song(work_dir / "lyrics_timed.json")
    assert all(abs(line.words[0].start_time - s) < 0.01 for line, s in zip(song.lines, _TRUE_STARTS))
    assert song.lyrics_accuracy_concern == ""
    assert "blended" in capsys.readouterr().out


def test_a_song_whose_lines_are_close_but_not_precise_is_set_aside_naming_the_lines(tmp_path, monkeypatch):
    """The old line check tolerated ~2 s (+2.5 s of bias); on screen a line 1.9 s late means the singer is a line ahead."""
    late = [s + 1.9 for s in _TRUE_STARTS]
    _sync_setup(monkeypatch, tmp_path, late, late)
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    concern = load_song(work_dir / "lyrics_timed.json").lyrics_accuracy_concern
    assert "half a second" in concern and "lines 1, 2" in concern and "review" in concern.lower()


def _credit_fetch(times):
    def fetch(*args, **kwargs):
        kwargs["times_out"]["line_times"] = times
        return ["By. Someone", "Composer 2", "hello there", "my friend"], "netease", ""
    return fetch


def test_lines_stamped_before_anyone_sings_are_dropped_as_credits(tmp_path, monkeypatch, capsys):
    """Owner, 2026-09-20: 'if its not part of the audio, its a credit'. Real: 'By. DanChu' opened Girls Just Want to Have
    Fun and '作词 : David Bowie' opened Space Oddity, stamped at 0:00 with the first singing 17-30 s later."""
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", _credit_fetch([0.5, 1.0, 5.0, 8.0]))
    monkeypatch.setattr("lyricvideo.pipeline.load_transcript_words", lambda work_dir: [{"word": "hello", "start": 5.1, "end": 5.4}])
    monkeypatch.setattr("lyricvideo.pipeline.vocal_loudness", lambda path: [0.0] * 10 + [1.0] * 100)
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    data = json.loads((work_dir / "lyric_lines.json").read_text())
    assert data["lines"] == ["hello there", "my friend"] and data["line_times"] == [5.0, 8.0]
    assert "By. Someone" in capsys.readouterr().out                    # the log says what was removed


def test_credits_stamped_after_the_singing_ends_are_dropped_from_the_end(tmp_path, monkeypatch, capsys):
    """Real (Desperado, 2026-09-20): 'Lead Vocals : Don Henley' ... 'Strings : London Philharmonic Orchestra' were stamped
    205-212 s, after the singing ended at 194 s, and were timed inside a guitar solo."""
    _patch_common(monkeypatch, tmp_path)

    def fetch(*args, **kwargs):
        kwargs["times_out"]["line_times"] = [5.0, 8.0, 30.0, 31.0]
        return ["hello there", "my friend", "Lead Vocals : Someone", "Strings : An Orchestra"], "netease", ""

    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", fetch)
    monkeypatch.setattr("lyricvideo.pipeline.load_transcript_words", lambda work_dir: [{"word": "friend", "start": 8.1, "end": 9.0}])
    monkeypatch.setattr("lyricvideo.pipeline.vocal_loudness", lambda path: [0.0] * 8 + [1.0] * 12 + [0.0] * 100)     # sung 4-10 s
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    data = json.loads((work_dir / "lyric_lines.json").read_text())
    assert data["lines"] == ["hello there", "my friend"] and data["line_times"] == [5.0, 8.0]
    assert "Strings : An Orchestra" in capsys.readouterr().out


def test_nothing_is_dropped_when_the_audio_evidence_is_unavailable(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", _credit_fetch([0.5, 1.0, 5.0, 8.0]))
    monkeypatch.setattr("lyricvideo.pipeline.load_transcript_words", lambda work_dir: [])
    monkeypatch.setattr("lyricvideo.pipeline.vocal_loudness", lambda path: (_ for _ in ()).throw(RuntimeError("unreadable")))
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    assert json.loads((work_dir / "lyric_lines.json").read_text())["lines"] == ["By. Someone", "Composer 2", "hello there", "my friend"]


# --- the owner's own edited lyrics (2026-09-19) ---------------------------------------------------

def test_the_owners_edited_lyrics_are_used_instead_of_any_online_source(tmp_path, monkeypatch, capsys):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "lyrics_owner.txt").write_text("my corrected first line\nmy second line\n", encoding="utf-8")

    def must_not_run(*a, **k):
        raise AssertionError("no online lookup or AI check may override the owner's lyrics")

    monkeypatch.setattr("lyricvideo.pipeline.fetch_lyric_lines_verified", must_not_run)

    run_pipeline(Path("audio.mp3"), work_dir)

    saved = json.loads((work_dir / "lyric_lines.json").read_text())
    assert saved["lines"] == ["my corrected first line", "my second line"]
    assert saved["source"] == "owner" and saved["concern"] == ""
    song = load_song(work_dir / "lyrics_timed.json")
    assert song.lyrics_source == "owner" and song.lyrics_accuracy_concern == ""
    assert "lyrics you edited" in capsys.readouterr().out


def test_the_owners_lyrics_still_get_whisper_word_timings_for_the_aligner(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "lyrics_owner.txt").write_text("a line\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", lambda *a, **k: calls.append(a) or "words")

    run_pipeline(Path("audio.mp3"), work_dir)

    assert len(calls) == 2              # the plain listening the timing gate grades by, then the hinted one for anchors


def test_the_owners_own_lyrics_are_used_as_whisper_hotwords(tmp_path, monkeypatch):
    """Real incident, 2026-09-27 ("Boris the Spider"): Whisper never once heard the word "Boris" anywhere in the
    song, so the aligner had no real anchor for those lines and produced an 8+ second single-word duration filling
    the gap. Hinting Whisper with the owner's own confirmed text lets it recognize the word correctly instead."""
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "lyrics_owner.txt").write_text("Boris the spider\nBoris the spider\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", lambda *a, **k: calls.append(k) or "words")

    run_pipeline(Path("audio.mp3"), work_dir)

    assert calls == [{}, {"hotwords": "Boris the spider"}]      # plain first (the timing gate grades by it)


def test_the_accepted_fetched_lyrics_hint_a_second_transcription_for_the_aligner_only(tmp_path, monkeypatch):
    """Decoupled (owner + fresh whole-branch review, 2026-09-27): the audio check that decides whether a fetched
    candidate matches what is sung must stay UNHINTED -- hinting it with the very candidate it is judging would
    make a wrong/mismatched candidate more likely to falsely pass (those coverage/timing bars were calibrated on
    unhinted transcripts). Once a candidate is ACCEPTED, a separate re-transcription hinted with that accepted
    text feeds the aligner's own anchors, so an unusual word (real case: "Boris") still gets a real anchor,
    without weakening the lyrics-vs-audio check's independence. Costs one extra Whisper call for a fetched-lyrics
    song (the owner-edited branch, Task 3, still needs only one, since the owner's own text needs no independent
    check)."""
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified",
        lambda *a, **k: (["Boris the spider", "Boris the spider"], "lrclib", ""),
    )
    calls = []
    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", lambda *a, **k: calls.append(k) or "words")

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert calls == [{}, {"hotwords": "Boris the spider"}]


def test_a_failing_transcription_does_not_stop_a_song_with_owner_lyrics(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "lyrics_owner.txt").write_text("a line\n", encoding="utf-8")
    monkeypatch.setattr("lyricvideo.pipeline.transcribe_vocals", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no model")))

    run_pipeline(Path("audio.mp3"), work_dir)          # must not raise

    assert load_song(work_dir / "lyrics_timed.json").lyrics_source == "owner"


def test_list_flagged_songs_can_include_songs_already_uploaded(tmp_path):
    """The review panel also shows set-aside songs that are already on YouTube (e.g. the damaged 'Ironic'), since
    replacing those there is the owner's call; the auto-upload paths keep using the default (pending only)."""
    work_root = tmp_path / "work"
    for slug, uploaded in (("pending-song", False), ("uploaded-song", True)):
        song_dir = work_root / slug
        song_dir.mkdir(parents=True)
        save_song(Song(title=slug, audio_path="a.mp3", lyrics_accuracy_concern="looks wrong"), song_dir / "lyrics_timed.json")
        (song_dir / f"{slug}.mp4").write_bytes(b"video")
        if uploaded:
            (song_dir / "youtube_state.json").write_text("{}", encoding="utf-8")

    assert list_flagged_songs(work_root) == ["pending-song"]
    assert list_flagged_songs(work_root, include_uploaded=True) == ["pending-song", "uploaded-song"]


# --- the permanent record of redone songs -----------------------------------------------------------

def test_backing_up_a_song_for_a_redo_starts_a_redo_record(tmp_path):
    from lyricvideo.redo_log import redone_songs

    work_dir = tmp_path / "work" / "angie"
    work_dir.mkdir(parents=True)
    (work_dir / "angie.mp4").write_bytes(b"video")
    (work_dir / "youtube_state.json").write_text(json.dumps({"video_id": "abc", "uploaded_at": "2026-09-01T00:00:00", "title": "t"}))

    backup = backup_song_outputs(work_dir, "angie")

    records = redone_songs()
    assert len(records) == 1 and records[0]["slug"] == "angie" and records[0]["status"] == "started"
    assert records[0]["on_youtube"] is True and records[0]["video_id"] == "abc"
    assert records[0]["backup_dir"] == str(backup)


def test_a_redo_that_finishes_completes_its_record_with_the_songs_concern(tmp_path, monkeypatch):
    from lyricvideo.redo_log import redone_songs

    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified",
        lambda *a, **k: (["hello there"], "lrclib", "Only 60% of these lyrics match what is sung."),
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "work.mp4").write_bytes(b"video")
    backup_song_outputs(work_dir, "work")                       # what every redo path does first

    run_pipeline(Path("audio.mp3"), work_dir, start_stage="fetch_lyrics")

    record = redone_songs()[0]
    assert record["status"] == "done" and record["set_aside"] is True and "60%" in record["concern"]


def test_a_first_run_of_a_new_song_leaves_no_redo_record(tmp_path, monkeypatch):
    from lyricvideo.redo_log import redone_songs

    _patch_common(monkeypatch, tmp_path)

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert redone_songs() == []


# --- only cleared songs are pending; every run records cleared / removed (2026-09-20) ------------------------------

def test_list_pending_uploads_leaves_out_a_song_held_for_review(tmp_path):
    """Owner, 2026-09-20: 'if there bad remove them'. A held song (any concern) must not be a checkbox that Select All
    + Upload Selected could send to YouTube; it lives in Flagged for Lyrics Review, where Upload Anyway is deliberate."""
    work_root = tmp_path / "work"
    for name, concern in (("good-song", ""), ("bad-song", "SET ASIDE FOR REVIEW -- the lyric timing is not precise enough")):
        song_dir = work_root / name
        song_dir.mkdir(parents=True)
        save_song(Song(title=name, audio_path="a.mp3", lyrics_accuracy_concern=concern), song_dir / "lyrics_timed.json")
        (song_dir / f"{name}.mp4").write_bytes(b"video")
        _settled(song_dir)

    assert list_pending_uploads(work_root) == ["good-song"]


def test_a_finished_run_with_no_concern_is_recorded_as_cleared(tmp_path, monkeypatch):
    from lyricvideo.cleared_log import cleared_songs

    _patch_common(monkeypatch, tmp_path)

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert [e["slug"] for e in cleared_songs()] == ["work"]


def test_a_nested_easychords_work_dir_is_recorded_under_its_own_unique_slug(tmp_path, monkeypatch):
    """Owner, 2026-09-23: "i dont need twice the folder" -- an EASY CHORD (capo) variant's own directory is
    always literally named "easychords" (nested inside its original song's folder), the same for every
    song; cleared_log.py's history must still record which song it actually was."""
    from lyricvideo.cleared_log import cleared_songs

    _patch_common(monkeypatch, tmp_path)
    easy_dir = tmp_path / "work" / "bridge-over-troubled-water" / "easychords"
    easy_dir.mkdir(parents=True)
    (easy_dir / "song_info.json").write_text(
        json.dumps({"title": "Bridge EasyChords", "artist": "a", "duration": 10.0, "alt_titles": []}), encoding="utf-8",
    )
    save_song(
        Song(title="Bridge EasyChords", audio_path="a.mp3", chord_track=ChordTrack(events=[ChordEvent(0.0, 10.0, "C")], key="C major")),
        easy_dir / "lyrics_timed.json",
    )

    run_pipeline(Path("audio.mp3"), easy_dir, start_stage="render")     # how build_capo_variant renders it

    assert [e["slug"] for e in cleared_songs()] == ["bridge-over-troubled-water/easychords"]


def test_a_finished_run_records_the_real_achieved_percentage_not_just_a_flat_pass_message(tmp_path, monkeypatch):
    """Owner, 2026-09-23: "i want to know how close it is when actually creating a video" -- a flat "it passed"
    note says nothing about whether a song squeaked by or breezed through."""
    from lyricvideo.cleared_log import history
    from lyricvideo.timing_gate import Settled, SyncReport

    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.settle_alignment",
        lambda candidates, line_words, heard, preferred=None, earlier_concern="", needed=None, lyrics_certain=False: Settled(
            preferred, candidates[preferred], SyncReport(0.923, 0, 0, 0), earlier_concern,
        ),
    )

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert "92.3%" in history()[-1]["note"]


def test_a_finished_run_with_a_concern_is_recorded_as_removed_with_the_reason(tmp_path, monkeypatch):
    from lyricvideo.cleared_log import cleared_songs, history

    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.fetch_lyric_lines_verified",
        lambda *a, **k: (["hello there", "my friend"], "lrclib", "Only 60% of these lyrics match what is sung."),
    )

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert cleared_songs() == []
    assert history()[-1]["status"] == "removed" and "60%" in history()[-1]["note"]


# --- a song that fails the sync check is HELD BEFORE any video is made (owner, 2026-09-21) ---------------------------------

def _failing_gate(monkeypatch, share=0.6):
    from lyricvideo.timing_gate import Settled, SyncReport
    report = SyncReport(share, 20, 0, 20, (1, 2, 3), 0.9)
    monkeypatch.setattr(
        "lyricvideo.pipeline.settle_alignment",
        lambda candidates, line_words, heard, preferred=None, earlier_concern="", needed=None, lyrics_certain=False: Settled(
            preferred, candidates[preferred], report, report.concern,
        ),
    )


def _must_not_run(*args, **kwargs):
    raise AssertionError("the video stages must not run for a song held before the video")


def test_a_song_that_fails_the_sync_check_stops_before_chords_images_and_video_and_is_held(tmp_path, monkeypatch):
    import pytest
    from lyricvideo.cleared_log import history
    from lyricvideo.pipeline import HELD_MARKER, HeldBeforeVideo, song_video_path

    _patch_common(monkeypatch, tmp_path)
    _failing_gate(monkeypatch)
    for name in ("detect_chords", "summarize_song_gist", "get_or_generate_image", "assemble_video"):
        monkeypatch.setattr(f"lyricvideo.pipeline.{name}", _must_not_run)
    work_dir = tmp_path / "work"

    with pytest.raises(HeldBeforeVideo) as held:
        run_pipeline(Path("audio.mp3"), work_dir)

    assert "60%" in str(held.value) and "90% are needed" in str(held.value)
    assert (work_dir / HELD_MARKER).exists() and song_video_path(work_dir) is None
    assert "not precise enough" in load_song(work_dir / "lyrics_timed.json").lyrics_accuracy_concern
    assert history()[-1]["status"] == "removed"


def test_a_video_left_from_before_a_redo_is_moved_aside_when_the_new_timing_is_held(tmp_path, monkeypatch):
    import pytest
    from lyricvideo.pipeline import HeldBeforeVideo

    _patch_common(monkeypatch, tmp_path)
    _failing_gate(monkeypatch)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "test-song.mp4").write_bytes(b"the old video")

    with pytest.raises(HeldBeforeVideo):
        run_pipeline(Path("audio.mp3"), work_dir)

    assert not (work_dir / "test-song.mp4").exists()                       # it is not the current video any more
    assert (work_dir / "test-song.previous.mp4").read_bytes() == b"the old video"


def test_a_song_that_passes_the_sync_check_is_rendered_and_leaves_no_hold(tmp_path, monkeypatch):
    from lyricvideo.pipeline import HELD_MARKER

    _patch_common(monkeypatch, tmp_path)                                   # its stand-in gate accepts the alignment
    work_dir = tmp_path / "work"

    out = run_pipeline(Path("audio.mp3"), work_dir)

    assert out.name == "test-song.mp4" and not (work_dir / HELD_MARKER).exists()


def test_render_anyway_makes_the_video_from_the_saved_timing_and_clears_the_hold(tmp_path, monkeypatch):
    import pytest
    from lyricvideo.pipeline import HELD_MARKER, HeldBeforeVideo

    _patch_common(monkeypatch, tmp_path)
    _failing_gate(monkeypatch)
    work_dir = tmp_path / "work"
    with pytest.raises(HeldBeforeVideo):
        run_pipeline(Path("audio.mp3"), work_dir)
    rendered = []
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", lambda *a, **k: rendered.append(True))

    out = run_pipeline(Path("audio.mp3"), work_dir, start_stage="detect_chords")      # what the Render Anyway button runs

    assert rendered == [True] and out.name == "test-song.mp4"
    assert not (work_dir / HELD_MARKER).exists()
    assert "not precise enough" in load_song(work_dir / "lyrics_timed.json").lyrics_accuracy_concern   # still flagged


def test_a_song_held_before_its_video_is_listed_for_review_but_never_for_upload(tmp_path):
    from lyricvideo.pipeline import HELD_MARKER

    work_root = tmp_path / "work"
    for name, held in (("held-song", True), ("half-built-song", False)):
        (work_root / name).mkdir(parents=True)
        save_song(Song(title="T", audio_path="a.mp3", lyrics_accuracy_concern="x" if held else ""), work_root / name / "lyrics_timed.json")
    (work_root / "held-song" / HELD_MARKER).write_text("{}", encoding="utf-8")

    assert list_flagged_songs(work_root) == ["held-song"]
    assert list_pending_uploads(work_root) == []


def _write_original_song_for_capo(work_dir, key="Eb major", title="Bridge Over Troubled Water", with_images=True, confirmed=True):
    from lyricvideo.key_decision import KeyDecision, save_decision
    work_dir.mkdir(parents=True, exist_ok=True)
    if confirmed:                       # the EASY version is only ever built from a key that was settled (owner, 2026-09-26)
        save_decision(work_dir, KeyDecision(status="confirmed", key=key, source="agreed", chord_key=key))
    (work_dir / "song_info.json").write_text(
        json.dumps({"title": title, "artist": "Simon and Garfunkel", "duration": 295.8, "alt_titles": []}),
        encoding="utf-8",
    )
    line = LyricLine(words=[Word(word="hello", start_time=0.0, end_time=1.0)], start_time=0.0, end_time=1.0)
    song = Song(
        title=title,
        audio_path="/gone/staging/audio.m4a",
        lines=[line],
        chord_track=ChordTrack(
            events=[ChordEvent(0.0, 2.0, "Eb"), ChordEvent(2.0, 4.0, "Cm7")], key=key, bpm=83.4,
        ),
    )
    save_song(song, work_dir / "lyrics_timed.json")
    if with_images:
        images_dir = work_dir / "images"
        images_dir.mkdir()
        (images_dir / "hello.png").write_bytes(b"fake-png-bytes")
    return song


def test_build_capo_variant_returns_none_for_an_already_easy_key_song(tmp_path):
    work_dir = tmp_path / "work" / "some-song"
    _write_original_song_for_capo(work_dir, key="C major")

    assert build_capo_variant(work_dir) is None
    assert not (tmp_path / "work" / "some-song" / "easychords").exists()


def test_build_capo_variant_returns_none_with_no_lyrics_timed_json_yet(tmp_path):
    work_dir = tmp_path / "work" / "some-song"
    work_dir.mkdir(parents=True)

    assert build_capo_variant(work_dir) is None


def test_build_capo_variant_builds_the_capo_dir_and_renders_it(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work" / "bridge-over-troubled-water"
    _write_original_song_for_capo(work_dir, key="Eb major", title="Bridge Over Troubled Water")
    override_audio = tmp_path / "real-plex-copy.m4a"

    out_path = build_capo_variant(work_dir, audio_path_override=override_audio)

    # Owner, 2026-09-23: "i dont need twice the folder" -- nested inside the original song's own folder,
    # not a sibling `-capo` folder next to it.
    capo_work_dir = tmp_path / "work" / "bridge-over-troubled-water" / "easychords"
    assert out_path == capo_work_dir / "bridge-over-troubled-water-easychords.mp4"

    capo_info = json.loads((capo_work_dir / "song_info.json").read_text(encoding="utf-8"))
    assert capo_info["title"] == "Bridge Over Troubled Water EasyChords"
    assert capo_info["artist"] == "Simon and Garfunkel"        # copied, unchanged

    capo_song = load_song(capo_work_dir / "lyrics_timed.json")
    assert capo_song.chord_track.key == "D major"              # Eb major -> capo 1, D shapes
    assert [e.label for e in capo_song.chord_track.events] == ["D", "Bm7"]
    assert capo_song.lines[0].text == "hello"                  # lyrics/timing untouched

    assert (capo_work_dir / "images" / "hello.png").exists()   # reused, not regenerated

    marker = load_easy_chord_capo_marker(capo_work_dir)
    assert marker == {
        "capo_fret": 1, "shape_key": "D", "original_key": "Eb major",
        "original_title": "Bridge Over Troubled Water",
    }


def test_build_capo_variant_renders_the_original_key(tmp_path, monkeypatch):
    """Owner, 2026-09-23: "the key of the song doesnt change... we need to keep the original key in the capo
    videos" -- the stored chord_track.key stays the shape key (EASY playlists key off it), but the rendered
    Key badge gets the original key."""
    _patch_common(monkeypatch, tmp_path)
    captured = {}
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", lambda *a, **k: captured.update(k))
    work_dir = tmp_path / "work" / "bridge-over-troubled-water"
    _write_original_song_for_capo(work_dir, key="Eb major")

    build_capo_variant(work_dir, audio_path_override=tmp_path / "audio.m4a")

    assert captured["key_label"] == "Eb major"
    assert captured["capo"] == 1


def test_run_pipeline_passes_no_key_override_for_an_ordinary_song(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    captured = {}
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", lambda *a, **k: captured.update(k))
    audio = tmp_path / "song.mp3"
    audio.write_bytes(b"fake")

    run_pipeline(audio, tmp_path / "work" / "plain")

    assert captured["key_label"] is None


def test_run_pipeline_builds_the_easy_chord_variant_when_setting_is_on_and_key_is_hard(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.detect_chords",
        lambda instrumental_stem_path, **kwargs: ChordTrack(
            events=[ChordEvent(0.0, 10.0, "Eb")], key="Eb major", bpm=100.0,
        ),
    )
    calls = []
    monkeypatch.setattr("lyricvideo.pipeline.build_capo_variant", lambda work_dir, **kwargs: calls.append(work_dir))
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir, settings=Settings(generate_easy_chord_versions=True))

    assert calls == [work_dir]


def test_run_pipeline_does_not_build_the_easy_chord_variant_when_the_setting_is_off(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.detect_chords",
        lambda instrumental_stem_path, **kwargs: ChordTrack(
            events=[ChordEvent(0.0, 10.0, "Eb")], key="Eb major", bpm=100.0,
        ),
    )
    calls = []
    monkeypatch.setattr("lyricvideo.pipeline.build_capo_variant", lambda work_dir, **kwargs: calls.append(work_dir))
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir, settings=Settings(generate_easy_chord_versions=False))

    assert calls == []


def test_run_pipeline_does_not_build_the_easy_chord_variant_for_an_already_easy_key_song(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)   # detect_chords stub here already returns "C major" -- easy
    calls = []
    monkeypatch.setattr("lyricvideo.pipeline.build_capo_variant", lambda work_dir, **kwargs: calls.append(work_dir))
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir, settings=Settings(generate_easy_chord_versions=True))

    assert calls == []


def test_run_pipeline_logs_but_does_not_raise_when_the_easy_chord_variant_build_fails(tmp_path, monkeypatch):
    """A capo-variant build problem must never make an otherwise-successful video generation look like it
    failed -- same reasoning as the existing YouTube-upload failure handling."""
    _patch_common(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "lyricvideo.pipeline.detect_chords",
        lambda instrumental_stem_path, **kwargs: ChordTrack(
            events=[ChordEvent(0.0, 10.0, "Eb")], key="Eb major", bpm=100.0,
        ),
    )

    def _boom(work_dir):
        raise RuntimeError("boom")

    monkeypatch.setattr("lyricvideo.pipeline.build_capo_variant", _boom)
    work_dir = tmp_path / "work"

    out_path = run_pipeline(Path("audio.mp3"), work_dir, settings=Settings(generate_easy_chord_versions=True))

    assert out_path is not None and out_path.name == "test-song.mp4"  # the real video's own result, unaffected


def test_build_capo_variant_is_idempotent(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work" / "bridge-over-troubled-water"
    _write_original_song_for_capo(work_dir, key="Eb major")

    first = build_capo_variant(work_dir, audio_path_override=tmp_path / "audio.m4a")
    second = build_capo_variant(work_dir, audio_path_override=tmp_path / "audio.m4a")

    assert first == second


def test_run_pipeline_images_stage_hands_the_library_session_to_every_image_and_closes_it(tmp_path, monkeypatch, capsys):
    _patch_common(monkeypatch, tmp_path)

    class _Session:
        closed = False

        def summary_line(self):
            return "Image library: 0 reused, 2 bought (about $0.00 saved at $0.003/image)"

        def close(self):
            self.closed = True

    session, opened = _Session(), {}

    def _fake_open(settings, song_slug, song_title, images_dir, fresh_images=False, **kwargs):
        opened.update(settings=settings, slug=song_slug, title=song_title, fresh=fresh_images)
        return session

    monkeypatch.setattr("lyricvideo.pipeline.open_library_session", _fake_open)
    seen = []
    monkeypatch.setattr(
        "lyricvideo.pipeline.get_or_generate_image", lambda *a, **k: seen.append(k.get("library")) or Path("x"),
    )
    settings = Settings(use_image_library=True)

    run_pipeline(Path("audio.mp3"), tmp_path / "work", settings=settings, fresh_images=True)

    assert seen and all(library is session for library in seen)
    assert opened == {"settings": settings, "slug": "work", "title": "Test Song", "fresh": True}
    assert session.closed is True
    assert "Image library: 0 reused, 2 bought" in capsys.readouterr().out


def test_run_pipeline_without_the_library_passes_none_and_prints_no_summary(tmp_path, monkeypatch, capsys):
    _patch_common(monkeypatch, tmp_path)
    seen = []
    monkeypatch.setattr(
        "lyricvideo.pipeline.get_or_generate_image",
        lambda *a, **k: seen.append(k.get("library", "missing")) or Path("x"),
    )

    run_pipeline(Path("audio.mp3"), tmp_path / "work")

    assert seen and all(library is None for library in seen)
    assert "Image library:" not in capsys.readouterr().out


# --- the song's key is settled (chords + second opinion agree, or the owner chooses) before any video (owner, 2026-09-26) ---

def _disagreeing_second_opinion(monkeypatch):
    monkeypatch.setattr(
        "lyricvideo.key_decision.ask_published_key",
        lambda client, title, artist, candidates, chords, **k: next((c for c in candidates[1:]), None),
    )


def _chords_away_from_home(monkeypatch):
    # Opens on C but ends on G: the home-chord rule (key_estimate.home_key) cannot settle it, so the second opinion decides.
    monkeypatch.setattr(
        "lyricvideo.pipeline.detect_chords",
        lambda instrumental_stem_path, **kwargs: ChordTrack(
            events=[ChordEvent(0.0, 6.0, "C"), ChordEvent(6.0, 8.0, "F"), ChordEvent(8.0, 10.0, "G")], key="", bpm=100.0,
        ),
    )


def test_a_confirmed_key_is_what_the_video_and_the_saved_song_carry(tmp_path, monkeypatch):
    from lyricvideo.key_decision import load_decision

    _patch_common(monkeypatch, tmp_path)
    seen = []
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", lambda lines, chord_track, *a, **k: seen.append(chord_track.key))
    work_dir = tmp_path / "work"

    run_pipeline(Path("audio.mp3"), work_dir)

    assert seen == ["C major"]
    assert load_song(work_dir / "lyrics_timed.json").chord_track.key == "C major"
    assert load_decision(work_dir).confirmed


def test_a_song_whose_key_is_in_doubt_is_held_before_images_and_video_and_not_marked_cleared(tmp_path, monkeypatch):
    import pytest
    from lyricvideo.cleared_log import cleared_songs
    from lyricvideo.key_decision import KEY_HOLD_PREFIX, load_decision
    from lyricvideo.pipeline import HELD_MARKER, HeldBeforeVideo, song_video_path

    _patch_common(monkeypatch, tmp_path)
    _chords_away_from_home(monkeypatch)
    _disagreeing_second_opinion(monkeypatch)
    for name in ("summarize_song_gist", "get_or_generate_image", "assemble_video"):
        monkeypatch.setattr(f"lyricvideo.pipeline.{name}", _must_not_run)
    work_dir = tmp_path / "work"

    with pytest.raises(HeldBeforeVideo) as held:
        run_pipeline(Path("audio.mp3"), work_dir)

    assert held.value.concern.startswith(KEY_HOLD_PREFIX)
    assert (work_dir / HELD_MARKER).exists() and song_video_path(work_dir) is None
    assert not load_decision(work_dir).confirmed
    assert cleared_songs() == []                                            # a held song is never "cleared for upload"


def test_no_second_opinion_also_holds_the_song(tmp_path, monkeypatch):
    import pytest
    from lyricvideo.pipeline import HeldBeforeVideo

    _patch_common(monkeypatch, tmp_path)
    _chords_away_from_home(monkeypatch)
    monkeypatch.setattr("lyricvideo.key_decision.ask_published_key", lambda *a, **k: None)
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", _must_not_run)

    with pytest.raises(HeldBeforeVideo):
        run_pipeline(Path("audio.mp3"), tmp_path / "work")


def test_a_video_left_from_before_a_redo_is_moved_aside_when_the_new_key_is_held(tmp_path, monkeypatch):
    import pytest
    from lyricvideo.pipeline import HeldBeforeVideo

    _patch_common(monkeypatch, tmp_path)
    _chords_away_from_home(monkeypatch)
    _disagreeing_second_opinion(monkeypatch)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "test-song.mp4").write_bytes(b"the old video")

    with pytest.raises(HeldBeforeVideo):
        run_pipeline(Path("audio.mp3"), work_dir)

    assert (work_dir / "test-song.previous.mp4").read_bytes() == b"the old video"


def test_the_owners_key_lets_the_held_song_resume_at_images_and_be_rendered_with_that_key(tmp_path, monkeypatch):
    import pytest
    from lyricvideo.key_decision import load_decision, save_owner_key
    from lyricvideo.pipeline import HELD_MARKER, HeldBeforeVideo

    _patch_common(monkeypatch, tmp_path)
    _chords_away_from_home(monkeypatch)
    _disagreeing_second_opinion(monkeypatch)
    work_dir = tmp_path / "work"
    with pytest.raises(HeldBeforeVideo):
        run_pipeline(Path("audio.mp3"), work_dir)
    save_owner_key(work_dir, "A minor")
    seen = []
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", lambda lines, chord_track, *a, **k: seen.append(chord_track.key))

    out = run_pipeline(Path("audio.mp3"), work_dir, start_stage="images")     # what Set Key -> make the video runs

    assert out.name == "test-song.mp4" and seen == ["A minor"]
    assert not (work_dir / HELD_MARKER).exists()
    assert load_decision(work_dir).source == "owner"


def test_resuming_a_key_held_song_without_choosing_a_key_holds_it_again(tmp_path, monkeypatch):
    import pytest
    from lyricvideo.pipeline import HeldBeforeVideo

    _patch_common(monkeypatch, tmp_path)
    _chords_away_from_home(monkeypatch)
    _disagreeing_second_opinion(monkeypatch)
    work_dir = tmp_path / "work"
    with pytest.raises(HeldBeforeVideo):
        run_pipeline(Path("audio.mp3"), work_dir)
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", _must_not_run)

    with pytest.raises(HeldBeforeVideo):
        run_pipeline(Path("audio.mp3"), work_dir, start_stage="images")


def test_a_saved_song_with_no_key_decision_is_resumed_exactly_as_before(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work_dir)
    (work_dir / "key_decision.json").unlink()                                # an older song: no decision on file
    _disagreeing_second_opinion(monkeypatch)                                 # ...and nothing here may consult one

    out = run_pipeline(Path("audio.mp3"), work_dir, start_stage="render")

    assert out.name == "test-song.mp4"


def test_build_capo_variant_is_not_built_from_a_key_that_was_never_settled(tmp_path):
    work_dir = tmp_path / "work" / "some-song"
    _write_original_song_for_capo(work_dir, key="Eb major", confirmed=False)              # no key decision on file

    assert build_capo_variant(work_dir) is None
    assert not (work_dir / "easychords").exists()


def test_build_capo_variant_is_not_built_while_the_key_is_still_in_review(tmp_path):
    from lyricvideo.key_decision import KeyDecision, save_decision
    work_dir = tmp_path / "work" / "some-song"
    _write_original_song_for_capo(work_dir, key="Eb major", confirmed=False)
    save_decision(work_dir, KeyDecision(status="review", chord_key="Eb major", published_key="G major"))

    assert build_capo_variant(work_dir) is None
    assert not (work_dir / "easychords").exists()


def test_build_capo_variant_refuses_chords_that_are_not_the_songs_own_shifted_by_the_capo(tmp_path, monkeypatch):
    import pytest
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work" / "bridge-over-troubled-water"
    _write_original_song_for_capo(work_dir)
    monkeypatch.setattr("lyricvideo.pipeline.transpose_chord_track", lambda track, capo, shape, **kw: track)   # a broken transposition

    with pytest.raises(RuntimeError, match="capo"):
        build_capo_variant(work_dir)


# --- a song whose key is unchecked or waiting for the owner is never offered for upload (owner, 2026-09-26) ---------------

def _rendered_song(work_root, name):
    song_dir = work_root / name
    song_dir.mkdir(parents=True)
    save_song(Song(title=name, audio_path="a.mp3"), song_dir / "lyrics_timed.json")
    (song_dir / f"{name}.mp4").write_bytes(b"video")
    return song_dir


def test_a_rendered_song_whose_key_was_never_checked_is_flagged_and_not_pending(tmp_path):
    work_root = tmp_path / "work"
    _rendered_song(work_root, "unchecked-song")
    _settled(_rendered_song(work_root, "settled-song"))

    assert list_pending_uploads(work_root) == ["settled-song"]
    assert list_flagged_songs(work_root) == ["unchecked-song"]


def test_a_rendered_song_whose_key_waits_for_the_owner_is_flagged_and_not_pending(tmp_path):
    from lyricvideo.key_decision import KeyDecision, save_decision
    work_root = tmp_path / "work"
    save_decision(_rendered_song(work_root, "waiting-song"), KeyDecision(status="review", chord_key="D major", published_key="G major"))

    assert list_pending_uploads(work_root) == []
    assert list_flagged_songs(work_root) == ["waiting-song"]


def test_a_song_already_on_youtube_is_left_alone_even_without_a_key_decision(tmp_path):
    work_root = tmp_path / "work"
    (_rendered_song(work_root, "live-song") / "youtube_state.json").write_text("{}", encoding="utf-8")

    assert list_pending_uploads(work_root) == []
    assert list_flagged_songs(work_root, include_uploaded=True) == []


def _spy_on_the_melody_tab(monkeypatch):
    asked, given = [], []
    tab = object()

    def melody_tab_for_render(work_dir, lines, audio_name):
        asked.append((Path(work_dir), audio_name))
        return tab

    monkeypatch.setattr("lyricvideo.pipeline.melody_tab_for_render", melody_tab_for_render)
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video", lambda *a, **k: given.append(k.get("melody_tab")))
    return tab, asked, given


def test_the_render_finds_the_melody_tab_and_puts_it_in_the_video(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work_dir)
    tab, asked, given = _spy_on_the_melody_tab(monkeypatch)

    run_pipeline(Path("audio.mp3"), work_dir, start_stage="render", settings=Settings())

    assert asked == [(work_dir, "audio.mp3")]
    assert given == [tab]


def test_the_render_leaves_the_melody_tab_out_when_it_is_turned_off(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work_dir)
    _tab, asked, given = _spy_on_the_melody_tab(monkeypatch)

    run_pipeline(Path("audio.mp3"), work_dir, start_stage="render", settings=Settings(show_play_screen=False, show_melody_tab=False))

    assert asked == [] and given == [None]


def test_an_easy_version_gets_the_melody_tab_when_it_is_on(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    easy_dir = tmp_path / "work" / "some-song" / "easychords"
    easy_dir.mkdir(parents=True)
    (easy_dir / "song_info.json").write_text(
        json.dumps({"title": "Some Song", "artist": "a", "duration": 10.0, "alt_titles": []}), encoding="utf-8",
    )
    save_song(Song(title="Some Song", audio_path="a.mp3",
                   chord_track=ChordTrack(events=[ChordEvent(0.0, 10.0, "C")], key="C major")),
              easy_dir / "lyrics_timed.json")
    tab, asked, given = _spy_on_the_melody_tab(monkeypatch)

    run_pipeline(Path("audio.mp3"), easy_dir, start_stage="render", settings=Settings(), capo=2)

    assert asked == [(easy_dir, "audio.mp3")] and given == [tab]


def test_the_play_screen_only_listens_for_the_rows_it_shows(tmp_path, monkeypatch):
    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work_dir)
    _tab, melody, _given = _spy_on_the_melody_tab(monkeypatch)
    guitar, bass = [], []
    monkeypatch.setattr("lyricvideo.pipeline.guitar_part_for_render", lambda *a: guitar.append(a))
    monkeypatch.setattr("lyricvideo.pipeline.bass_part_for_render", lambda *a: bass.append(a))

    def asked(**boxes):
        melody.clear(), guitar.clear(), bass.clear()
        off = dict(show_guitar_tab=False, show_strum_pattern=False)
        run_pipeline(Path("audio.mp3"), work_dir, start_stage="render", settings=Settings(**{**off, **boxes}))
        return bool(melody), bool(guitar), bool(bass)

    assert asked() == (False, False, False)
    assert asked(show_guitar_tab=True) == (True, True, False)           # its solos come from the melody finder
    assert asked(show_strum_pattern=True) == (False, True, False)
    assert asked(show_bass_tab=True) == (False, False, True)
    assert asked(show_melody_row=True) == (True, False, False)
    assert asked(show_play_screen=False) == (True, False, False)        # the old screen: its own box


def _spy_on_the_song_time(monkeypatch):
    from lyricvideo.time_signature import SongTime

    asked, given = [], []
    monkeypatch.setattr("lyricvideo.pipeline.melody_tab_for_render", lambda *a: None)
    monkeypatch.setattr("lyricvideo.pipeline.song_time_for_render",
                        lambda work_dir, audio_name, client: asked.append((Path(work_dir), audio_name)) or SongTime(signature="4/4"))
    monkeypatch.setattr("lyricvideo.pipeline.assemble_video",
                        lambda *a, **k: given.append((k.get("show_play_screen"), k["song_time"])))
    return asked, given


def test_the_render_finds_the_bars_for_the_play_screen_only(tmp_path, monkeypatch):
    from lyricvideo.time_signature import SongTime

    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work"
    run_pipeline(Path("audio.mp3"), work_dir)
    asked, given = _spy_on_the_song_time(monkeypatch)

    run_pipeline(Path("audio.mp3"), work_dir, start_stage="render", settings=Settings())
    run_pipeline(Path("audio.mp3"), work_dir, start_stage="render", settings=Settings(show_play_screen=False))

    assert asked == [(work_dir, "audio.mp3")]
    assert given == [(True, SongTime(signature="4/4")), (False, SongTime())]


# Red House, 2026-12-29: its capo video was remade with the right chords, its thumbnail kept fourteen wrong ones
def test_a_remade_capo_version_gets_its_thumbnail_with_the_owners_settings(tmp_path, monkeypatch):
    from lyricvideo import pipeline

    _patch_common(monkeypatch, tmp_path)
    work_dir = tmp_path / "work" / "bridge"
    _write_original_song_for_capo(work_dir, key="Eb major", title="Bridge")
    asked = []
    monkeypatch.setattr(pipeline, "_make_thumbnail_after_render", lambda folder, settings: asked.append((folder.name, settings.thumbnail_show_chords)))
    build_capo_variant(work_dir, audio_path_override=tmp_path / "a.m4a", settings=Settings(thumbnail_show_chords=False))
    assert asked == [("easychords", False)]
