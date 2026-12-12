"""The Create a Song section (owner, 2026-10-31): the Band menu is the roster's pick for the voice and style, changeable."""

import json

import customtkinter as ctk

import lyricvideo.gui as gui
from lyricvideo import song_maker
from lyricvideo.gui import LyricVideoGUI
from lyricvideo.song_maker import NEW_BAND
from tests.test_gui_perf_lists import app, isolated  # noqa: F401 -- fixtures


def test_the_band_menu_offers_the_rosters_band_for_the_voice_and_style(app):
    song_maker.ROSTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    song_maker.ROSTER_PATH.write_text(json.dumps({"artists": [
        {"name": "Burning Ember", "style": "Hard rock", "voice": "female", "status": "active"},
        {"name": "Copperleaf", "style": "Acoustic", "voice": "male", "status": "active"},
    ]}), encoding="utf-8")
    app._build_create_song_section(ctk.CTkFrame(app.root))

    assert app.create_band_var.get() == NEW_BAND                     # Female + Acoustic: no band yet
    app.create_voice_var.set("Male")
    app._refresh_band_choices()
    assert app.create_band_var.get() == "Copperleaf"
    app.create_voice_var.set("Female")
    app.create_style_var.set("Hard rock")
    app._refresh_band_choices()
    assert app.create_band_var.get() == "Burning Ember"
    assert list(app.create_band_menu.cget("values")) == ["Burning Ember", NEW_BAND, "Copperleaf"]


def test_the_style_menu_offers_only_the_styles_settings_allow(app):
    app.settings.ai_song_styles = "Soft rock, Blues rock"
    app._build_create_song_section(ctk.CTkFrame(app.root))

    assert list(app.create_style_menu.cget("values")) == ["Soft rock", "Blues rock"]
    assert app.create_style_var.get() == "Soft rock"
    app.create_style_var.set("Blues rock")
    app.settings.ai_song_styles = ""                                  # blank: every style again; the choice is kept
    app._refresh_create_style_choices()
    assert list(app.create_style_menu.cget("values")) == list(song_maker.STYLES)
    assert app.create_style_var.get() == "Blues rock"
    app.settings.ai_song_styles = "Classic rock"                      # a choice no longer allowed moves to one that is
    app._refresh_create_style_choices()
    assert app.create_style_var.get() == "Classic rock"


def test_a_song_is_not_started_without_a_sentence_about_it(app, monkeypatch):
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda title, text: errors.append(text))
    monkeypatch.setattr(LyricVideoGUI, "_run_create_song", lambda self, *a: errors.append("started"))
    app._build_create_song_section(ctk.CTkFrame(app.root))

    app._on_create_song()

    assert errors == ["Say in one sentence what the song is about."] and not app._running


def _ready(app, monkeypatch, band):
    started = []
    monkeypatch.setattr(LyricVideoGUI, "_run_create_song", lambda self, *a: started.append(a))
    monkeypatch.setattr(gui.threading, "Thread", _Inline)
    song_maker.ROSTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    song_maker.ROSTER_PATH.write_text(json.dumps({"artists": [
        {"name": "Burning Ember", "style": "Hard rock", "voice": "female", "status": "active"},
    ]}), encoding="utf-8")
    app._build_create_song_section(ctk.CTkFrame(app.root))
    app.create_about_entry.insert(0, "a love gone wrong")
    app.create_band_var.set(band)
    app.root.after = lambda ms, func=None, *a: func(*a) if func is not None and ms == 0 else None
    return started


class _Inline:
    def __init__(self, target, args=(), daemon=None):
        self.target, self.args = target, args

    def start(self):
        self.target(*self.args)


def test_a_roster_band_starts_the_song_without_asking_musicbrainz(app, monkeypatch):
    started = _ready(app, monkeypatch, "Burning Ember")
    monkeypatch.setattr(song_maker, "musicbrainz_has_artist", lambda name: (_ for _ in ()).throw(AssertionError(name)))

    app._on_create_song()

    assert started == [("Female", "Acoustic", "Burning Ember", "a love gone wrong", False)]


def test_a_typed_name_a_real_act_has_is_used_only_if_the_owner_says_so(app, monkeypatch):
    asked = []
    started = _ready(app, monkeypatch, "Burning Embers")
    monkeypatch.setattr(song_maker, "musicbrainz_has_artist", lambda name: name == "Burning Embers")
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda title, text: asked.append(title) or False)

    app._on_create_song()
    assert asked == ["Band name taken"] and started == [] and not app._running

    monkeypatch.setattr(gui.messagebox, "askyesno", lambda title, text: True)
    app._on_create_song()
    assert started == [("Female", "Acoustic", "Burning Embers", "a love gone wrong", False)]


def test_a_free_typed_name_starts_at_once_and_an_unchecked_one_asks(app, monkeypatch):
    asked = []
    started = _ready(app, monkeypatch, "Gravel Saints")
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda title, text: asked.append(title) or False)
    monkeypatch.setattr(song_maker, "musicbrainz_has_artist", lambda name: False)

    app._on_create_song()
    assert asked == [] and len(started) == 1

    app._running = False
    monkeypatch.setattr(song_maker, "musicbrainz_has_artist", lambda name: (_ for _ in ()).throw(RuntimeError("offline")))
    app._on_create_song()
    assert asked == ["Band name not checked"] and len(started) == 1


def test_a_scheduled_song_starts_only_when_due_and_nothing_else_is_being_made(app, monkeypatch):
    started = []
    monkeypatch.setattr(LyricVideoGUI, "_start_create_song", lambda self, *a, **k: started.append(k))
    monkeypatch.setattr(song_maker, "scheduled_song_due", lambda per_day: per_day > 0)

    app.settings.scheduled_songs_per_day = 0
    assert not app._maybe_start_scheduled_song()
    app.settings.scheduled_songs_per_day = 1
    app._running = True
    assert not app._maybe_start_scheduled_song()
    app._running = False
    assert app._maybe_start_scheduled_song() and started == [{"scheduled": True}]

    monkeypatch.setattr(song_maker, "scheduled_song_due", lambda per_day: False)
    assert not app._maybe_start_scheduled_song()


def test_a_scheduled_song_picks_itself_and_is_counted_made_or_failed(app, monkeypatch, tmp_path):
    counted, ran = [], []
    monkeypatch.setattr(gui, "anthropic", type("A", (), {"Anthropic": staticmethod(lambda: "claude")}))
    monkeypatch.setattr(song_maker, "load_roster", lambda: {"artists": []})
    offered = []
    monkeypatch.setattr(song_maker, "plan_scheduled_song",
                        lambda client, roster, styles=None: offered.append(styles) or ("Male", "Folk", NEW_BAND, "a river"))
    app.settings.ai_song_styles = "Soft rock, Blues rock"
    monkeypatch.setattr(song_maker, "record_scheduled_song", lambda made: counted.append(made))
    monkeypatch.setattr(LyricVideoGUI, "_run_worker", lambda self, *a: ran.append(a))
    made = song_maker.CreatedSong("River", "New Band", tmp_path / "river", tmp_path / "river" / "River.mp3")
    calls = []
    monkeypatch.setattr(song_maker, "create_song", lambda *a, **k: calls.append((a[1:5], k)) or made)

    app._run_create_song("", "", "", "", scheduled=True)

    assert calls == [(("Male", "Folk", "a river", NEW_BAND), {"scheduled": True})]
    assert offered == [["Soft rock", "Blues rock"]]                 # Settings' AI song styles
    assert counted == [True] and ran == [(made.audio_path, made.work_dir, "River")]

    monkeypatch.setattr(song_maker, "create_song", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("MiniMax")))
    app._run_create_song("", "", "", "", scheduled=True)
    kinds = []
    while not app._queue.empty():
        kinds.append(app._queue.get_nowait()[0])
    assert counted == [True, False] and "error" in kinds
