import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from lyricvideo import thumbnail_job as job
from lyricvideo.models import LyricLine, Song, Word, save_song
from lyricvideo.thumbnail import THUMBNAIL_BG_FILE, THUMBNAIL_FILE


def make_song(folder: Path, title="Blackbird", artist="The Beatles"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "song_info.json").write_text(json.dumps({"title": title, "artist": artist}), encoding="utf-8")
    line = LyricLine(words=[Word(word="blackbird", start_time=0.0, end_time=1.0)], start_time=0.0, end_time=1.0)
    save_song(Song(title=title, audio_path="a.m4a", lines=[line]), folder / "lyrics_timed.json")


def test_existing_thumbnail_is_kept_and_nothing_is_bought(tmp_path, monkeypatch):
    make_song(tmp_path)
    (tmp_path / THUMBNAIL_FILE).write_bytes(b"x")
    monkeypatch.setattr(job, "generate_thumbnail", lambda *a, **k: (_ for _ in ()).throw(AssertionError("bought")))
    assert job.ensure_thumbnail(tmp_path, object(), "tok") == tmp_path / THUMBNAIL_FILE


def test_makes_one_from_the_folders_title_artist_and_lyrics(tmp_path, monkeypatch):
    make_song(tmp_path)
    seen = {}

    def fake(work_dir, client, token, *, title, artist, lyrics, **kw):
        seen.update(title=title, artist=artist, lyrics=lyrics)
        (work_dir / THUMBNAIL_FILE).write_bytes(b"jpg")
        from lyricvideo.thumbnail import ThumbnailResult
        return ThumbnailResult(work_dir / THUMBNAIL_FILE, 0.01)

    monkeypatch.setattr(job, "generate_thumbnail", fake)
    assert job.ensure_thumbnail(tmp_path, object(), "tok") == tmp_path / THUMBNAIL_FILE
    assert seen == {"title": "Blackbird", "artist": "The Beatles", "lyrics": "blackbird"}


def test_missing_keys_or_title_make_nothing_and_never_raise(tmp_path):
    make_song(tmp_path)
    assert job.ensure_thumbnail(tmp_path, None, "tok") is None
    assert job.ensure_thumbnail(tmp_path, object(), "") is None
    assert job.ensure_thumbnail(tmp_path / "nowhere", object(), "tok") is None


def test_a_failure_inside_is_swallowed(tmp_path, monkeypatch):
    make_song(tmp_path)
    monkeypatch.setattr(job, "generate_thumbnail", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("replicate down")))
    assert job.ensure_thumbnail(tmp_path, object(), "tok") is None


def test_easy_folder_reuses_its_songs_picture_with_no_purchase(tmp_path, monkeypatch):
    song, easy = tmp_path / "blackbird", tmp_path / "blackbird" / "easychords"
    make_song(song)
    make_song(easy)
    Image.new("RGB", (1280, 720), (200, 120, 60)).save(song / THUMBNAIL_BG_FILE)
    monkeypatch.setattr(job, "generate_thumbnail", lambda *a, **k: (_ for _ in ()).throw(AssertionError("bought")))
    out = job.ensure_thumbnail(easy, object(), "tok")
    assert out == easy / THUMBNAIL_FILE and out.exists()


def test_set_thumbnail_sends_the_file_to_the_video(tmp_path):
    from lyricvideo.youtube import set_thumbnail
    image = tmp_path / "t.jpg"
    image.write_bytes(b"\xff\xd8\xff\xd9")
    calls = {}

    class Thumbs:
        def set(self, **kw):
            calls.update(kw)
            return SimpleNamespaceExec()

    class SimpleNamespaceExec:
        def execute(self):
            calls["executed"] = True

    class Client:
        def thumbnails(self):
            return Thumbs()

    set_thumbnail(Client(), "vid1", image)
    assert calls["videoId"] == "vid1" and calls["executed"] and calls["media_body"].mimetype() == "image/jpeg"


def test_pipeline_hook_respects_the_setting_and_never_raises(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from lyricvideo import pipeline
    called = []
    monkeypatch.setattr(job, "ensure_thumbnail", lambda *a, **k: called.append(a) or None)
    pipeline._make_thumbnail_after_render(tmp_path, SimpleNamespace(generate_thumbnails=False))
    pipeline._make_thumbnail_after_render(tmp_path, None)
    assert called == []
    monkeypatch.setattr(pipeline.anthropic, "Anthropic", lambda: object(), raising=False)
    pipeline._make_thumbnail_after_render(tmp_path, SimpleNamespace(generate_thumbnails=True))
    assert len(called) == 1
    monkeypatch.setattr(job, "ensure_thumbnail", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    pipeline._make_thumbnail_after_render(tmp_path, SimpleNamespace(generate_thumbnails=True))     # swallowed


def test_the_songs_own_chords_go_on_its_thumbnail_and_the_setting_turns_them_off(tmp_path, monkeypatch):
    from lyricvideo.models import ChordEvent, ChordTrack
    folder = tmp_path / "s"
    make_song(folder)
    song = job.load_song(folder / "lyrics_timed.json")
    song.chord_track = ChordTrack(events=[ChordEvent(0.0, 2.0, "C"), ChordEvent(2.0, 4.0, "G")], bpm=100.0)
    job.save_song(song, folder / "lyrics_timed.json") if hasattr(job, "save_song") else __import__("lyricvideo.models", fromlist=["save_song"]).save_song(song, folder / "lyrics_timed.json")
    got = []

    def fake(work_dir, client, token, *, title, artist, lyrics, chord_labels=None, **kw):
        got.append(chord_labels)
        (work_dir / THUMBNAIL_FILE).write_bytes(b"jpg")
        from lyricvideo.thumbnail import ThumbnailResult
        return ThumbnailResult(work_dir / THUMBNAIL_FILE, 0.0)

    monkeypatch.setattr(job, "generate_thumbnail", fake)
    job.ensure_thumbnail(folder, object(), "tok")
    (folder / THUMBNAIL_FILE).unlink()
    job.ensure_thumbnail(folder, object(), "tok", show_chords=False)
    assert got == [["C", "G"], None]


def test_easy_thumbnail_says_easy_chords_and_the_capo(tmp_path, monkeypatch):
    import json
    song, easy = tmp_path / "s", tmp_path / "s" / "easychords"
    make_song(song)
    make_song(easy)
    (easy / "easy_chord_capo.json").write_text(json.dumps({"capo_fret": 2, "shape_key": "D"}), encoding="utf-8")
    Image.new("RGB", (1280, 720), (200, 120, 60)).save(song / THUMBNAIL_BG_FILE)
    got = {}
    real = job.compose_from_saved_background
    monkeypatch.setattr(job, "compose_from_saved_background", lambda *a, **k: (got.update(k), real(*a, **k))[1])
    assert job.ensure_thumbnail(easy, object(), "tok") is not None
    assert got["sub_tag"] == "EASY CHORDS · CAPO 2"
    assert job._version_badge(tmp_path) == "EASY CHORDS"          # no marker / no fret: just EASY CHORDS


def test_the_songs_own_picture_is_used_with_no_image_purchase(tmp_path, monkeypatch):
    from lyricvideo import thumbnail as th
    make_song(tmp_path)
    for i in range(4):
        (tmp_path / "images").mkdir(exist_ok=True)
        Image.new("RGB", (1280, 720), (60 + 20 * i, 90, 120)).save(tmp_path / "images" / f"i{i}.png")
    monkeypatch.setattr(job, "generate_thumbnail", lambda *a, **k: (_ for _ in ()).throw(AssertionError("bought")))
    monkeypatch.setattr(job, "pick_song_image", lambda client, t, a, l, d: (sorted(Path(d).glob("*.png"))[1], 0.004))
    out = job.ensure_thumbnail(tmp_path, object(), "tok")
    assert out == tmp_path / THUMBNAIL_FILE and out.exists() and (tmp_path / THUMBNAIL_BG_FILE).exists()


def test_no_song_pictures_falls_back_to_generating_and_the_setting_can_force_it(tmp_path, monkeypatch):
    make_song(tmp_path)
    monkeypatch.setattr(job, "pick_song_image", lambda *a: (None, 0.0))
    made = []

    def fake(work_dir, client, token, **kw):
        made.append(1)
        (work_dir / THUMBNAIL_FILE).write_bytes(b"jpg")
        from lyricvideo.thumbnail import ThumbnailResult
        return ThumbnailResult(work_dir / THUMBNAIL_FILE, 0.01)

    monkeypatch.setattr(job, "generate_thumbnail", fake)
    assert job.ensure_thumbnail(tmp_path, object(), "tok") is not None and made == [1]
    (tmp_path / THUMBNAIL_FILE).unlink()
    monkeypatch.setattr(job, "pick_song_image", lambda *a: (_ for _ in ()).throw(AssertionError("asked")))
    assert job.ensure_thumbnail(tmp_path, object(), "tok", use_song_images=False) is not None and made == [1, 1]


def test_a_songs_own_picture_is_marked_and_an_easy_thumbnail_uses_it_uncropped(tmp_path, monkeypatch):
    from lyricvideo import thumbnail as th
    song, easy = tmp_path / "s", tmp_path / "s" / "easychords"
    make_song(song)
    make_song(easy)
    song_images = song / "images"
    song_images.mkdir()
    for i in range(3):
        Image.new("RGB", (1280, 720), (60 + 20 * i, 90, 120)).save(song_images / f"i{i}.png")
    monkeypatch.setattr(job, "pick_song_image", lambda client, t, a, l, d: (sorted(Path(d).glob("*.png"))[0], 0.0))
    job.ensure_thumbnail(song, object(), "tok")
    assert (song / th.THUMBNAIL_OWN_FILE).exists()
    seen = {}
    real = th.compose_thumbnail
    monkeypatch.setattr(th, "compose_thumbnail", lambda *a, **k: (seen.update(reframe=k.get("reframe")), real(*a, **k))[1])
    job.ensure_thumbnail(easy, None, "")
    assert seen["reframe"] is False                      # the EASY version shows the same uncropped picture


def test_a_generated_picture_clears_the_own_marker(tmp_path, monkeypatch):
    from lyricvideo import thumbnail as th
    (tmp_path / th.THUMBNAIL_OWN_FILE).write_text("1")
    monkeypatch.setattr(th, "write_background_prompt", lambda *a: ("p", 0.0))
    monkeypatch.setattr(th, "generate_line_image", lambda tok, p, out, **k: Image.new("RGB", (1280, 720), (100, 100, 100)).save(out))
    th.generate_thumbnail(tmp_path, object(), "tok", title="t", artist="a", lyrics="x", candidates=1)
    assert not (tmp_path / th.THUMBNAIL_OWN_FILE).exists()


# owner, 2026-11-15: a long artist on two lines at full size, for the thumbnails already on YouTube too
LONG = "Bob Seger & The Silver Bullet Band"


def test_redraw_draws_again_from_the_saved_picture_even_when_one_exists(tmp_path, monkeypatch):
    make_song(tmp_path, title="Against the Wind", artist=LONG)
    Image.new("RGB", (1280, 720), (200, 120, 60)).save(tmp_path / THUMBNAIL_BG_FILE)
    (tmp_path / THUMBNAIL_FILE).write_bytes(b"old")
    monkeypatch.setattr(job, "generate_thumbnail", lambda *a, **k: (_ for _ in ()).throw(AssertionError("bought")))
    monkeypatch.setattr(job, "pick_song_image", lambda *a, **k: (_ for _ in ()).throw(AssertionError("asked Claude")))
    out = job.redraw_thumbnail(tmp_path)
    assert out == tmp_path / THUMBNAIL_FILE and out.read_bytes() != b"old"
    with Image.open(out) as img:
        assert img.size == (1280, 720)


def test_redraw_of_an_easy_folder_uses_its_songs_picture_and_badge(tmp_path, monkeypatch):
    song, easy = tmp_path / "s", tmp_path / "s" / "easychords"
    make_song(song, artist=LONG)
    make_song(easy, artist=LONG)
    (easy / "easy_chord_capo.json").write_text(json.dumps({"capo_fret": 2, "shape_key": "D"}), encoding="utf-8")
    Image.new("RGB", (1280, 720), (200, 120, 60)).save(song / THUMBNAIL_BG_FILE)
    got = {}
    real = job.compose_from_saved_background
    monkeypatch.setattr(job, "compose_from_saved_background", lambda *a, **k: (got.update(k, source=a[1]), real(*a, **k))[1])
    assert job.redraw_thumbnail(easy) == easy / THUMBNAIL_FILE
    assert got["source"] == song and got["sub_tag"] == "EASY CHORDS · CAPO 2"


def test_redraw_without_a_saved_picture_makes_nothing(tmp_path):
    make_song(tmp_path, artist=LONG)
    assert job.redraw_thumbnail(tmp_path) is None


def test_only_folders_whose_artist_shrank_and_are_not_done_need_the_redraw(tmp_path):
    long_one, short_one = tmp_path / "a", tmp_path / "b"
    make_song(long_one, artist=LONG)
    make_song(short_one, artist="Neil Young")
    assert job.needs_artist_redraw(long_one) and not job.needs_artist_redraw(short_one)
    job.mark_artist_redrawn(long_one, "vid123")
    assert not job.needs_artist_redraw(long_one)                       # a re-run continues where it stopped
    assert json.loads((long_one / "thumbnail_set.json").read_text())["video_id"] == "vid123"


# owner, 2026-12-28: "show the bass tabs in the thumbnail"
def bass_song(tmp_path, midis, gap=0.5):
    from lyricvideo.bass_part import BassNote, BassPart
    song, bass = tmp_path / "s", tmp_path / "s" / "bassvideo"
    make_song(song)
    make_song(bass, title="Blackbird Bass")
    part = BassPart([BassNote(gap * i, gap * i + 0.4, m) for i, m in enumerate(midis)])
    (song / "bass_part.json").write_text(json.dumps({"made_from": [1, 1, 1], "part": part.to_json()}), encoding="utf-8")
    Image.new("RGB", (1280, 720), (200, 120, 60)).save(song / THUMBNAIL_BG_FILE)
    return song, bass


def test_a_bass_thumbnail_shows_the_songs_liveliest_notes(tmp_path):
    song, bass = bass_song(tmp_path, [28] * 20 + [28, 29, 31, 33, 35, 36, 38, 40, 41, 43, 45, 47, 48] + [28] * 20)
    strings, notes = job._bass_tab(bass)
    assert strings == ["G", "D", "A", "E"]
    opens = [43, 38, 33, 28]
    assert [opens[s] + f for s, f, _start in notes] == [28, 29, 31, 33, 35, 36, 38, 40, 41, 43, 45, 47, 48]        # real notes, in the order played
    assert job._bass_tab(song) is None                                                       # only the bass version has it
    from lyricvideo import thumbnail as th
    out = job.ensure_thumbnail(bass, None, "")
    with Image.open(out) as img:                                                             # the dark strip across the bottom
        assert max(img.convert("RGB").getpixel((1200, th.TAB_BOTTOM - 4))) < 80
        assert max(img.convert("RGB").getpixel((1200, th.TAB_TOP - 20))) > 120


def test_the_tab_prefers_notes_on_every_string_to_a_run_on_one(tmp_path):
    one_string, all_strings = [43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55], [28, 33, 38, 43, 45, 40, 35, 30, 28, 33, 38, 43, 45]
    _song, bass = bass_song(tmp_path, one_string + [28] * 13 + all_strings)
    strings, notes = job._bass_tab(bass)
    assert {s for s, _f, _t in notes[:job.TAB_SHOWN]} == {0, 1, 2, 3}


def test_a_bass_thumbnail_is_still_made_without_readable_notes(tmp_path):
    song, bass = bass_song(tmp_path, [28] * 3)
    assert job._bass_tab(bass) is None                                                       # too few to show
    (song / "bass_part.json").write_text("{", encoding="utf-8")
    assert job._bass_tab(bass) is None
    assert job.ensure_thumbnail(bass, None, "").exists()


def test_the_tab_looks_caught_mid_scroll():
    from lyricvideo import thumbnail as th
    spots = th.tab_spots([0, .5, 1, 1.5, 1.6, 2.1, 9] + [9 + .5 * i for i in range(1, 8)])
    assert spots[th.TAB_PLAYED] == th.TAB_NOW_X and spots[0] > 100                          # two are past, still on screen
    assert spots[-1] > 1280                                                                  # the rest run off the edge
    assert all(84 <= b - a <= 190 for a, b in zip(spots, spots[1:]))                         # quick notes stay readable
    assert th.tab_spots([1, 1, 1]) == [162, 246, 330]
    img = th.draw_tab(Image.new("RGB", (1280, 720)), ["G", "D", "A", "E"], [(3, 15, .5 * i) for i in range(13)], None)
    row = [img.getpixel((x, 720 - 20)) for x in range(110, 1280)]
    assert th._TAB_NOW in row and th._TAB_GREEN in row


# owner, 2026-12-29: "thought we were going the have the tabs like there scrolling", "show the accurate chords of course"
def test_the_songs_own_thumbnail_shows_its_guitar_tab_and_its_main_chords(tmp_path):
    from lyricvideo.guitar_part import GuitarPart
    from lyricvideo.melody_tab import Note
    from lyricvideo.models import ChordEvent, load_song, save_song
    song = tmp_path / "s"
    make_song(song)
    saved = load_song(song / "lyrics_timed.json")
    saved.chord_track.events = [ChordEvent(0, 40, "B7"), ChordEvent(40, 40.5, "A#m"), ChordEvent(40.5, 70, "E7")]
    saved.chord_track.key = "B major"
    save_song(saved, song / "lyrics_timed.json")
    assert job._chord_labels(song) == ["B7", "E7"]                       # not the half second of A#m
    assert job._guitar_tab(song) is None                                 # no notes written down: the charts alone
    assert job._what_it_shows(song, True)["sub_tag"] is None
    midis = [59, 62, 64, 66, 69, 71, 69, 66, 64, 62, 59, 57, 59, 62, 64, 66]
    part = GuitarPart([Note(.5 * i, .5 * i + .4, m, 0.9) for i, m in enumerate(midis)], [.5 * i for i in range(16)], [])
    (song / "guitar_part.json").write_text(json.dumps({"made_from": [1, 1, 1], "part": part.to_json()}), encoding="utf-8")
    strings, notes = job._guitar_tab(song)
    assert job._what_it_shows(song, True)["sub_tag"] == "GUITAR TABS"     # owner, 2026-12-29: said like the bass one's
    opens = [64, 59, 55, 50, 45, 40]
    heard = [opens[s] + f for s, f, _t in notes]
    assert strings == ["e", "B", "G", "D", "A", "E"] and any(midis[i:i + len(heard)] == heard for i in range(4))
    (song / "guitar_tuning.json").write_text(json.dumps({"made_from": [], "cents": 0, "pages": [
        [f"https://site{i}.com", "Eb Ab Db Gb Bb Eb", "C"] for i in range(2)]}), encoding="utf-8")
    strings, lowered = job._guitar_tab(song)
    assert strings[0] == "eb" and [opens[s] - 1 + f for s, f, _t in lowered] == [
        m for i in range(4) for m in midis[i:i + 13] if lowered[0][2] == .5 * i]
    (song / "guitar_part.json").write_text("{", encoding="utf-8")
    assert job._guitar_tab(song) is None


def test_a_remade_songs_thumbnail_shows_its_chords_as_they_are_now(tmp_path, monkeypatch):
    from PIL import Image
    from lyricvideo import pipeline
    from lyricvideo.models import ChordEvent, load_song, save_song
    make_song(tmp_path)
    Image.new("RGB", (1280, 720), (90, 60, 40)).save(tmp_path / THUMBNAIL_BG_FILE)
    (tmp_path / THUMBNAIL_FILE).write_bytes(b"the old one, with wrong chords")
    monkeypatch.setattr(job, "ensure_thumbnail", lambda *a, **k: pytest.fail("a new picture must not be bought"))
    monkeypatch.setattr(pipeline.anthropic, "Anthropic", lambda: object(), raising=False)
    drawn = []
    for chord in ("C", "G"):
        song = load_song(tmp_path / "lyrics_timed.json")
        song.chord_track.events = [ChordEvent(0, 4, chord)]
        save_song(song, tmp_path / "lyrics_timed.json")
        pipeline._make_thumbnail_after_render(tmp_path, SimpleNamespace(generate_thumbnails=True))
        drawn.append((tmp_path / THUMBNAIL_FILE).read_bytes())
    assert drawn[0] != drawn[1] and drawn[0][:2] == b"\xff\xd8"
