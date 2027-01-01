"""The bass player's version of a song (owner, 2026-12-28)."""
import json
from types import SimpleNamespace

import pytest

import lyricvideo.bass_video as bv
import lyricvideo.pipeline as p
from lyricvideo.bass_part import BassNote, BassPart
from lyricvideo.models import ChordEvent, ChordTrack, LyricLine, Song, Word, save_song
from lyricvideo.settings import Settings
from lyricvideo.bars import Bars
from lyricvideo.time_signature import SongTime

TRACK = ChordTrack([ChordEvent(2 * i, 2 * i + 2, "G") for i in range(20)], key="G major", bpm=120)
HEARD = BassPart([BassNote(2.0 * i, 2.0 * i + 1, 31) for i in range(20)])
WRONG = BassPart([BassNote(2.0 * i, 2.0 * i + 1, 32 + i % 2 * 2) for i in range(20)])

ITS_TIME = SongTime(Bars([(0.48 * i, i % 4 + 1) for i in range(80)], 4, 1.0), "4/4")      # 125 a minute


@pytest.fixture
def song(tmp_path, monkeypatch):
    folder = tmp_path / "my-song"
    folder.mkdir()
    (folder / "a.mp3").write_bytes(b"x")
    (folder / "song_info.json").write_text(json.dumps({"title": "My Song"}))
    save_song(Song("My Song", str(folder / "a.mp3"), "", "", [LyricLine([Word("hi", 1, 2)], 1, 2)], TRACK),
              folder / "lyrics_timed.json")
    monkeypatch.setattr("lyricvideo.key_decision.load_decision", lambda d: SimpleNamespace(confirmed=True))
    monkeypatch.setattr(p, "check_disk_space", lambda d: None)
    monkeypatch.setattr(p, "_key_client", lambda: None)
    monkeypatch.setattr(p, "_checked_song_images", lambda *a, **k: None)
    monkeypatch.setattr(p, "_make_thumbnail_after_render", lambda *a: None)
    monkeypatch.setattr(p, "song_time_for_render", lambda *a: ITS_TIME)
    monkeypatch.setattr(p, "bass_part_for_render", lambda *a: HEARD)
    made = []

    def assemble(lines, track, images, audio, out, font, **kw):
        out.write_bytes(b"video")
        made.append(SimpleNamespace(track=track, images=images, audio=audio, out=out, **kw))

    monkeypatch.setattr(p, "assemble_video", assemble)
    return SimpleNamespace(folder=folder, made=made)


def test_it_is_made_in_its_own_folder_with_only_the_bass_tab(song):
    out = bv.build_bass_video(song.folder, Settings(show_melody_row=True, show_neck_row=True, crf=30))
    assert out == song.folder / "bassvideo" / "my-song-bass.mp4" and out.exists()
    (kw,) = song.made
    assert kw.show_play_screen and kw.show_bass_tab and kw.bass_part == HEARD and kw.song_time == ITS_TIME and round(kw.track.bpm) == 125 and kw.crf == 30
    assert not (kw.show_guitar_tab or kw.show_strum_pattern or kw.show_melody_row or kw.show_neck_row or kw.show_chord_legend)
    assert kw.images == out.parent / "images" and kw.audio == song.folder / "a.mp3"


@pytest.mark.parametrize("part", [None, BassPart([]), WRONG])
def test_a_song_whose_bass_is_not_heard_gets_none(song, monkeypatch, capsys, part):
    monkeypatch.setattr(p, "bass_part_for_render", lambda *a: part)
    assert bv.build_bass_video(song.folder, Settings()) is None and not song.made
    assert "can't be heard" in capsys.readouterr().out


def test_it_says_why_a_song_can_have_none(song, monkeypatch):
    assert bv.bass_video_problem(song.folder) == ""
    (song.folder / p.HELD_MARKER).write_text("{}")
    assert "held" in bv.bass_video_problem(song.folder)
    (song.folder / p.HELD_MARKER).unlink()
    monkeypatch.setattr("lyricvideo.key_decision.load_decision", lambda d: None)
    assert "key" in bv.bass_video_problem(song.folder)
    assert "version" in bv.bass_video_problem(song.folder / "easychords")
    assert "not made" in bv.bass_video_problem(song.folder.parent / "nothing")
    assert bv.build_bass_video(song.folder, Settings()) is None and not song.made


def test_after_the_songs_own_video(song, monkeypatch, capsys):
    old = song.folder / "bassvideo" / "my-song-bass.mp4"
    bv.update_bass_video_after_render(song.folder, Settings(generate_bass_videos=True))
    assert old.exists() and len(song.made) == 1
    bv.update_bass_video_after_render(song.folder / "easychords", Settings(generate_bass_videos=True))
    assert len(song.made) == 1
    bv.update_bass_video_after_render(song.folder, Settings())                  # the song changed: the old one is not current
    assert not old.exists() and old.with_name("my-song-bass.previous.mp4").exists()
    monkeypatch.setattr(p, "assemble_video", lambda *a, **k: 1 / 0)
    bv.update_bass_video_after_render(song.folder, Settings(generate_bass_videos=True))
    assert "NOT made" in capsys.readouterr().err


def test_it_waits_while_another_video_is_being_made(song):
    import threading

    p._ONE_VIDEO_AT_A_TIME.acquire()
    try:
        other = threading.Thread(target=lambda: bv.build_bass_video(song.folder, Settings()))
        other.start()
        other.join(timeout=0.5)
        assert other.is_alive() and not song.made
    finally:
        p._ONE_VIDEO_AT_A_TIME.release()
    other.join(timeout=30)
    assert len(song.made) == 1


def _build(song):
    out = bv.build_bass_video(song.folder, Settings())
    return out.parent


def test_it_is_a_version_of_its_song_in_the_upload_lists(song, monkeypatch):
    from lyricvideo.models import display_slug, load_song, original_song_dir
    from lyricvideo.youtube_state import song_dirs

    (song.folder / "images").mkdir()
    (song.folder / "images" / "a.png").write_bytes(b"pic")
    folder = _build(song)
    monkeypatch.setattr(p, "key_needs_attention", lambda d: False)
    monkeypatch.setattr(p, "_timing_concern_now", lambda *a: "")
    root = song.folder.parent
    assert "my-song/bassvideo" in p.list_pending_uploads(root) and "my-song/bassvideo" in [s for s, _d in song_dirs(root)]
    assert display_slug(folder) == "my-song/bassvideo" and original_song_dir(folder) == song.folder
    assert load_song(folder / "lyrics_timed.json").title == "My Song Bass" and (folder / "images" / "a.png").read_bytes() == b"pic"
    assert bv.load_bass_marker(folder) == {"original_title": "My Song", "strings": ["E", "A", "D", "G"]}
    assert not (folder / p.HELD_MARKER).exists()


def test_it_waits_to_be_made_again_once_its_song_changes(song, monkeypatch):
    from lyricvideo.models import load_song

    folder = _build(song)
    monkeypatch.setattr(p, "key_needs_attention", lambda d: False)
    monkeypatch.setattr(p, "_timing_concern_now", lambda *a: "")
    assert bv.bass_version_problem(folder) == "" and bv.bass_version_problem(song.folder) == ""
    changed = load_song(song.folder / "lyrics_timed.json")
    changed.chord_track.events[0].label = "Em"
    save_song(changed, song.folder / "lyrics_timed.json")
    assert "chords" in bv.bass_version_problem(folder)
    root = song.folder.parent
    assert "my-song/bassvideo" not in p.list_pending_uploads(root) and "my-song/bassvideo" in p.list_flagged_songs(root)
    assert p.review_concern(folder).endswith("Use Rebuild bass video.")
    _build(song)
    assert bv.bass_version_problem(folder) == ""
    (folder / bv.BASS_MARKER).unlink()
    assert "bass_version.json" in bv.bass_version_problem(folder)


def test_a_render_that_stops_leaves_it_held(song, monkeypatch):
    monkeypatch.setattr(p, "assemble_video", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        bv.build_bass_video(song.folder, Settings())
    assert "did not finish" in p.review_concern(song.folder / "bassvideo")


def test_the_pipeline_itself_never_runs_on_one(song):
    with pytest.raises(ValueError, match="made from its song"):
        p.run_pipeline(song.folder / "a.mp3", _build(song), "x", start_stage="render")


def test_its_title_line_and_tags():
    from lyricvideo.youtube_metadata import bass_description_line, bass_tags, build_bass_title

    assert build_bass_title("Something", "The Beatles") == "Something - The Beatles - (BASS Play Along with Tabs & Lyrics)"
    assert len(build_bass_title("x" * 90, "Y")) <= 100
    assert "4-string bass (Eb Ab Db Gb, tune down ½ step)" in bass_description_line(["Eb", "Ab", "Db", "Gb"], "B major")
    assert "4-string bass (E A D G, standard tuning)" in bass_description_line(["E", "A", "D", "G"], "C major")
    assert "tune down ½ step" in bass_description_line(["Eb", "Ab", "Db", "Gb"], "Eb minor")
    assert "5-string bass (B E A D G, standard" in bass_description_line(["B", "E", "A", "D", "G"], "C major")
    assert bass_tags(["Bass Tab", "beatles"]) == ["bass tab", "bass play along", "bass cover with tabs", "beatles"]


def test_its_description_never_promises_an_exact_tab():
    from lyricvideo.youtube_metadata import generate_video_metadata

    asked = []
    reply = SimpleNamespace(content=[SimpleNamespace(type="text", text="DESCRIPTION: d\nTAGS: t")])
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **k: asked.append(k["messages"][0]["content"]) or reply))
    generate_video_metadata(client, "T", "A", "la", bass=True)
    generate_video_metadata(client, "T", "A", "la")
    assert "Never call the tab exact" in asked[0] and "bass tab video" in asked[0]
    assert "bass" not in asked[1] and "lyric+chord video of this song. Reply with EXACTLY two lines" in asked[1]


def test_its_upload(song, monkeypatch):
    import lyricvideo.youtube_schedule as ys

    folder = _build(song)
    (folder / "song_info.json").write_text(json.dumps({"title": "My Song Bass", "artist": "Us"}))
    asked, sent = [], []
    monkeypatch.setattr(ys, "confirmed_key_for_upload", lambda d: "G major")
    monkeypatch.setattr(ys, "check_video_complete", lambda *a: (1, 1))
    monkeypatch.setattr(ys, "check_pictures_before_upload", lambda *a, **k: False)
    monkeypatch.setattr(ys, "gear_block_for_video", lambda *a: "")
    monkeypatch.setattr(ys, "_set_thumbnail_soft", lambda *a: None)
    monkeypatch.setattr(ys, "generate_video_metadata",
                        lambda c, title, artist, lyrics, **k: asked.append((title, k["bass"])) or ("wrong", "About it.", ["x"]))
    monkeypatch.setattr(ys, "upload_video", lambda c, path, title, description, tags, **k: sent.append((path, title, description, tags)) or "vid")
    ys.schedule_upload(None, None, folder, Settings(youtube_privacy="unlisted"))
    ((path, title, description, tags),) = sent
    assert asked == [("My Song", True)] and path == folder / "my-song-bass.mp4"
    assert title == "My Song - Us - (BASS Play Along with Tabs & Lyrics)" and tags[0] == "bass tab"
    assert "About it.\n\nBASS with tabs" in description and "Key: G major." in description
    assert (folder / "youtube_state.json").exists() and not (song.folder / "youtube_state.json").exists()

    (folder / bv.BASS_MARKER).unlink()
    with pytest.raises(ys.BassVersionStale):
        ys.schedule_upload(None, None, folder, Settings(youtube_privacy="unlisted"))
    assert len(sent) == 1


def test_only_the_owner_uploads_one(song, monkeypatch):
    import lyricvideo.gui as gui

    assert gui._is_bass_version("my-song/bassvideo") and not gui._is_bass_version("my-song/easychords")
    assert not gui._is_bass_version("bassvideo") and gui._is_easy_variant("my-song/bassvideo")
    monkeypatch.setattr(gui, "load_dismissed", lambda n: [])
    monkeypatch.setattr(gui, "list_flagged_songs", lambda r: [])
    monkeypatch.setattr(gui, "list_pending_uploads", lambda r: ["ai", "ai/bassvideo"])
    monkeypatch.setattr(gui, "is_ai_generated", lambda d: True)
    assert gui._waiting_ai_songs(song.folder.parent) == ["ai"]


def test_its_thumbnail_playlist_and_gear(song, monkeypatch):
    import lyricvideo.gear_links as gl
    import lyricvideo.thumbnail_job as tj
    import lyricvideo.youtube_playlists as yp
    from lyricvideo.models import load_song

    folder = _build(song)
    assert tj._version_badge(folder) == "BASS TABS" and tj._chord_labels(folder) == [] and tj._chord_labels(song.folder) == ["G"]
    assert yp.wanted_easy_like_playlists(folder, load_song(folder / "lyrics_timed.json")) == set()
    monkeypatch.setattr(gl, "song_instrument", lambda *a, **k: ("acoustic", False))
    monkeypatch.setattr(gl, "load_gear_links", lambda path=None: [
        gl.GearLink("acoustic", "Guitar strings", "https://a/1"), gl.GearLink("everyone", "Clip-on tuner", "https://a/2")])
    block = gl.gear_block_for_video(folder, None)                               # no guitar strings for a bass player
    assert "tuner" in block and "strings" not in block and (folder / gl.PICKED_FILE).exists()


def test_a_song_is_only_ever_made_one_at_a_time():
    assert p.run_pipeline.__wrapped__.__name__ == "run_pipeline"
