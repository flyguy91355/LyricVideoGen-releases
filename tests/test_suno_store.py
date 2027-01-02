"""suno_store.py: a Suno song from the owner's sentence to the folder its video is made from."""
import json

import pytest

from lyricvideo import suno, suno_song, suno_store
from lyricvideo.song_maker import SongPlan


@pytest.fixture
def maker(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(suno, "account", lambda: suno.Account("Pro Plan", 2440, 19, "2027-02-01"))
    monkeypatch.setattr(suno, "make_song", lambda title, style, lyrics, voice, key: log.append(("song", key)) or ["a", "b"])
    monkeypatch.setattr(suno, "make_cover", lambda i, title, style, lyrics, key: log.append(("cover", i)) or ["c", "d"])
    monkeypatch.setattr(suno, "wait_for", lambda ids: ids)
    band = {"name": "The Wrens", "voice": "female", "vocal": "Soft alto.", "sound": "Warm acoustic guitars."}
    monkeypatch.setattr(suno_store, "plan_song", lambda *a, **k: log.append(("taken", tuple(k["also_taken"]))) or (
        {"artists": [band]}, band, SongPlan("Blue Door", "G major", 90, ["G", "C"], "[Verse]\nhello there")))

    def fetch(clip_id, folder, *, spend, **k):
        log.append(("fetch", clip_id, spend))
        (folder / "suno").mkdir(exist_ok=True)
        (folder / "suno" / "suno.json").write_text(json.dumps({"id": clip_id, "clip": {"metadata": {"lyrics": "[Verse]\nhello there\nagain"}}}))

    monkeypatch.setattr(suno_song, "fetch_song", fetch)
    monkeypatch.setattr(suno_song, "write_audio", lambda folder, to, title, band: (to.write_bytes(b"x"), to)[1])
    return log


def _create(tmp_path):
    return suno_store.create_song(tmp_path / "work", "Female", "Acoustic", "a door", "The Wrens", None, store=tmp_path / "store",
                                  roster_path=tmp_path / "roster.json")


def test_create_pick_store_and_make(tmp_path, maker):
    song = _create(tmp_path)
    assert (song.state, song.versions) == ("pick", ["a", "b"]) and not any(x[0] == "fetch" for x in maker)
    assert song.listen_url(1) == "https://suno.com/song/b"
    with pytest.raises(ValueError):
        suno_store.take_for_video(song, tmp_path / "work")
    kept = suno_store.keep(song, 1)
    assert ("fetch", "b", True) in maker
    assert [s.state for s in suno_store.list_songs(tmp_path / "store")] == ["stored"]
    assert (kept.folder / "Blue Door.txt").read_text() == "hello there\nagain\n"
    made = suno_store.take_for_video(kept, tmp_path / "work")
    assert made.work_dir == tmp_path / "work" / "blue-door" and made.audio_path.name == "Blue Door.mp3"
    assert (made.work_dir / "AI_GENERATED.txt").exists() and suno_store.list_songs(tmp_path / "store") == []


def test_the_other_version_is_not_paid_for_too(tmp_path, maker):
    kept = suno_store.keep(_create(tmp_path), 0)
    with pytest.raises(ValueError):
        suno_store.keep(kept, 1)
    assert [x for x in maker if x[0] == "fetch"] == [("fetch", "a", True)]


def test_a_song_cut_off_is_asked_for_under_the_same_key(tmp_path, maker, monkeypatch):
    real = suno.make_song
    monkeypatch.setattr(suno, "make_song", lambda *a: (_ for _ in ()).throw(suno.SunoUnavailable("lost")))
    with pytest.raises(suno.SunoUnavailable):
        _create(tmp_path)
    (cut,) = suno_store.list_songs(tmp_path / "store")
    key = json.loads((cut.folder / "ai_song.json").read_text())["suno"]["key"]
    monkeypatch.setattr(suno, "make_song", real)
    assert suno_store.finish_making(cut).versions == ["a", "b"] and ("song", key) in maker


def test_nothing_is_made_on_the_free_plan_or_without_credits(tmp_path, maker, monkeypatch):
    for account in (suno.Account("Free", 50, 0, ""), suno.Account("Pro Plan", 5, 3, "")):
        monkeypatch.setattr(suno, "account", lambda a=account: a)
        with pytest.raises(suno.SunoUnavailable):
            _create(tmp_path)
    assert maker == []


def test_a_new_version_of_a_free_song(tmp_path, maker):
    old = tmp_path / "work" / "old"
    (old / "suno").mkdir(parents=True)
    (old / "ai_song.json").write_text(json.dumps({"title": "Old", "band": "The Wrens", "lyrics": "x", "voice": "Female"}))
    (old / "suno" / "suno.json").write_text(json.dumps({"id": "free1", "free_plan": True, "clip": {"metadata": {"lyrics": "[Verse]\ny", "style": "folk"}}}))
    assert [(s.title, s.state) for s in suno_store.free_songs(tmp_path / "work")] == [("Old", "free")]
    song = suno_store.remake(old, store=tmp_path / "store")
    assert ("cover", "free1") in maker and song.versions == ["c", "d"]
    assert not suno_song.free_plan(suno_store.keep(song, 0).folder)


def test_the_sound_suno_is_told_keeps_key_and_chords(maker):
    text = suno_store.suno_style("Female", "Acoustic", {"voice": "female", "vocal": "v" * 900, "sound": "s" * 900}, SongPlan("T", "G major", 90, ["G", "C"], ""))
    assert len(text) <= 1000 and "90 BPM, G major, chords G, C" in text


def test_the_panel_offers_only_what_the_song_can_do():
    from lyricvideo.suno_panel import choices_of

    song = lambda **k: suno_store.StoredSong(**{"folder": None, "title": "T", "band": "B", "state": "pick", "versions": ["a", "b"], "kept": "", **k})  # noqa: E731
    on = lambda s, busy=False: {k for k, v in choices_of(s, busy).items() if v}      # noqa: E731
    assert on(None) == set()
    assert on(song()) == {"listen1", "listen2", "keep1", "keep2"}
    assert on(song(), busy=True) == {"listen1", "listen2"}
    assert on(song(kept="b")) == {"listen1", "listen2", "keep2"}         # saving version 2 was cut off
    assert on(song(versions=[])) == {"finish"}
    assert on(song(state="stored", kept="a")) == {"listen1", "listen2", "video"}
    assert on(song(state="free", versions=["a"])) == {"listen1", "remake"}
