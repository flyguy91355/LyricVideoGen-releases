import json
from dataclasses import asdict

import pytest

from lyricvideo.settings import ENCODERS, FPS_OPTIONS, RESOLUTIONS, Settings


def test_settings_defaults_match_current_hardcoded_render_behavior():
    s = Settings()
    assert s.resolution == "1080p (1920x1080)"
    assert RESOLUTIONS[s.resolution] == (1920, 1080)
    assert s.fps == 24
    assert s.encoder == "libx264"
    assert s.crf == 20
    assert s.countdown_beats == 4
    assert s.font_path == ""
    assert s.lyric_size == 48
    assert s.chord_now_size == 64
    assert s.chord_next_size == 32
    assert s.accent_color == "#38bdf8"
    assert s.text_color == "#ffffff"
    assert s.dim_text_color == "#94a3b8"
    assert s.panel_color == "#0b1220"
    assert s.panel_alpha == 150
    assert s.show_chord_timeline is True
    assert s.show_key_bpm is True
    assert s.timeline_window_sec == 12.0
    assert s.snap_chords_to_key is True
    assert s.prefer_flats is True
    assert s.include_seventh_chords is False
    assert s.min_chord_seconds == 0.5
    assert s.show_chord_legend is True
    assert s.chord_legend_size == 100
    assert s.chord_diagram_panel_alpha == 235
    assert s.image_min_hold_seconds == 2.0
    assert s.image_transition_seconds == 0.25
    assert s.support_overlay_text == ""
    assert s.support_overlay_size == 100
    assert s.support_overlay_lead_seconds == 20.0
    assert s.support_description_text == ""


def test_easy_chord_capo_video_settings_default_off():
    # Owner, 2026-09-23: matches this app's existing cost-conscious convention (e.g. "Generate
    # new images" on Redo also defaults off) -- an opt-in toggle for a real, if free, extra render.
    assert Settings().generate_easy_chord_versions is False


def test_youtube_settings_defaults():
    s = Settings()
    assert s.youtube_auto_upload is False
    assert s.youtube_client_secrets_path == ""
    assert s.youtube_privacy == "public"
    assert s.youtube_category_id == "27"
    assert s.youtube_made_for_kids is False
    assert s.youtube_uploads_per_day == 5
    assert s.youtube_upload_times == "09:00,12:00,15:00,18:00,21:00"
    assert s.youtube_max_uploads_per_day == 7
    assert s.youtube_quota_retry_hours == 24


def test_resolutions_encoders_fps_options_are_nonempty():
    assert "1080p (1920x1080)" in RESOLUTIONS
    assert "720p (1280x720)" in RESOLUTIONS
    assert "1440p (2560x1440)" in RESOLUTIONS
    assert "libx264" in ENCODERS
    assert 24 in FPS_OPTIONS


def test_hex_to_rgb_parses_a_hex_color():
    from lyricvideo.settings import hex_to_rgb

    assert hex_to_rgb("#38bdf8") == (56, 189, 248)


def test_hex_to_rgb_tolerates_missing_hash_prefix():
    from lyricvideo.settings import hex_to_rgb

    assert hex_to_rgb("38bdf8") == (56, 189, 248)


def test_hex_to_rgb_falls_back_on_invalid_input():
    from lyricvideo.settings import hex_to_rgb

    assert hex_to_rgb("not-a-color") == (255, 255, 255)
    assert hex_to_rgb("") == (255, 255, 255)


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "settings.json"
    original = Settings(accent_color="#ff0000", fps=30, show_key_bpm=False)

    original.save(path)
    restored = Settings.load(path)

    assert restored == original


def test_load_returns_defaults_when_file_missing(tmp_path):
    path = tmp_path / "does-not-exist.json"

    loaded = Settings.load(path)

    assert loaded == Settings()


def test_from_dict_tolerates_unknown_and_missing_keys():
    settings = Settings.from_dict({"accent_color": "#00ff00", "some_future_field": 123})

    assert settings.accent_color == "#00ff00"
    assert settings.fps == 24  # untouched fields keep their defaults


def test_load_tolerates_unknown_keys(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"accent_color": "#00ff00", "some_future_field": 123}), encoding="utf-8")

    loaded = Settings.load(path)

    assert loaded.accent_color == "#00ff00"
    assert loaded.fps == 24  # untouched fields keep their defaults


def test_load_tolerates_missing_keys(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"fps": 30}), encoding="utf-8")

    loaded = Settings.load(path)

    assert loaded.fps == 30
    assert loaded.accent_color == "#38bdf8"  # default, not crashed


def test_load_tolerates_corrupt_json(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{not valid json", encoding="utf-8")

    loaded = Settings.load(path)

    assert loaded == Settings()


def test_render_kwargs_maps_resolution_and_colors():
    settings = Settings(
        resolution="720p (1280x720)", lyric_size=52, text_color="#ff0000",
        accent_color="#00ff00", dim_text_color="#0000ff", panel_color="#111111",
        panel_alpha=100, chord_now_size=70, chord_next_size=36,
        show_chord_timeline=False, show_key_bpm=False, timeline_window_sec=8.0,
    )

    kwargs = settings.render_kwargs()

    assert kwargs == {
        "frame_size": (1280, 720),
        "lyric_size": 52,
        "text_color": (255, 0, 0),
        "accent_color": (0, 255, 0),
        "dim_text_color": (0, 0, 255),
        "panel_color": (17, 17, 17),
        "panel_alpha": 100,
        "chord_now_size": 70,
        "chord_next_size": 36,
        "show_chord_timeline": False,
        "show_key_bpm": False,
        "timeline_window_sec": 8.0,
        "show_chord_legend": True,
        "chord_legend_scale": 1.0,
        "chord_diagram_panel_alpha": 235,
        "show_lyric_chords": True,
        "show_guitar_neck": True,
        "show_play_screen": True,
        "show_strum_pattern": True,
        "show_guitar_tab": True,
        "show_bass_tab": False,
        "show_melody_row": False,
        "show_neck_row": False,
        "play_lyric_size": 70,
        "prefer_flats": True,
        "lyric_chord_color": (255, 210, 63),
        "min_hold_seconds": 2.0,
        "image_transition_seconds": 0.25,
        "lyric_preview_lead_seconds": 3.0,
        "support_overlay_text": "",
        "support_overlay_subtext": "",
        "support_overlay_scale": 1.0,
        "support_overlay_lead_seconds": 20.0,
        "countdown_seconds": 4.0,
        "show_like_subscribe": True,
        "like_subscribe_lead_seconds": 10.0,
        "like_subscribe_on_countdown": True,
        "like_subscribe_text": "New Play Along songs every day",
    }


def test_render_kwargs_matches_defaults_when_settings_are_default():
    kwargs = Settings().render_kwargs()

    assert kwargs["frame_size"] == (1920, 1080)
    assert kwargs["text_color"] == (255, 255, 255)
    assert kwargs["accent_color"] == (56, 189, 248)


def test_render_kwargs_includes_show_chord_legend():
    assert Settings().render_kwargs()["show_chord_legend"] is True
    assert Settings(show_chord_legend=False).render_kwargs()["show_chord_legend"] is False


def test_render_kwargs_includes_chord_legend_scale():
    assert Settings().render_kwargs()["chord_legend_scale"] == 1.0
    assert Settings(chord_legend_size=50).render_kwargs()["chord_legend_scale"] == 0.5


def test_render_kwargs_includes_chord_diagram_panel_alpha():
    assert Settings().render_kwargs()["chord_diagram_panel_alpha"] == 235
    assert Settings(chord_diagram_panel_alpha=90).render_kwargs()["chord_diagram_panel_alpha"] == 90


def test_render_kwargs_includes_image_min_hold_seconds():
    assert Settings().render_kwargs()["min_hold_seconds"] == 2.0
    assert Settings(image_min_hold_seconds=5.0).render_kwargs()["min_hold_seconds"] == 5.0


def test_render_kwargs_includes_image_transition_seconds():
    assert Settings().render_kwargs()["image_transition_seconds"] == 0.25
    assert Settings(image_transition_seconds=1.0).render_kwargs()["image_transition_seconds"] == 1.0


def test_render_kwargs_includes_support_overlay_text():
    assert Settings().render_kwargs()["support_overlay_text"] == ""
    assert Settings(support_overlay_text="ko-fi.com/x").render_kwargs()["support_overlay_text"] == "ko-fi.com/x"


def test_render_kwargs_includes_support_overlay_scale():
    assert Settings().render_kwargs()["support_overlay_scale"] == 1.0
    assert Settings(support_overlay_size=50).render_kwargs()["support_overlay_scale"] == 0.5


def test_render_kwargs_includes_support_overlay_lead_seconds():
    assert Settings().render_kwargs()["support_overlay_lead_seconds"] == 20.0
    assert Settings(support_overlay_lead_seconds=10.0).render_kwargs()["support_overlay_lead_seconds"] == 10.0


def test_render_kwargs_falls_back_to_the_default_resolution_for_an_unknown_label():
    """A hand-edited or stale settings.json label must not KeyError every
    render -- and the Settings window, which previews through this same
    mapping, with it."""
    from lyricvideo.settings import DEFAULT_RESOLUTION

    kwargs = Settings(resolution="8K (someday)").render_kwargs()

    assert kwargs["frame_size"] == RESOLUTIONS[DEFAULT_RESOLUTION] == (1920, 1080)


def test_default_publish_times_match_the_default_maximum_publish_per_day():
    """The times box and its "Maximum publish per day" slider must never start
    out disagreeing: the slider auto-fills the box, so the default box text has
    to be exactly what the slider would generate at its own default."""
    from lyricvideo.youtube_schedule import evenly_spaced_upload_times, format_upload_times

    defaults = Settings()
    assert defaults.youtube_upload_times == format_upload_times(
        evenly_spaced_upload_times(defaults.youtube_uploads_per_day)
    )


def test_the_timing_pass_mark_defaults_to_ninety_percent_and_survives_a_save_and_load(tmp_path):
    assert Settings().timing_pass_percent == 90
    Settings(timing_pass_percent=95).save(tmp_path / "s.json")

    assert Settings.load(tmp_path / "s.json").timing_pass_percent == 95


def test_image_library_settings_default_off_with_a_provisional_score():
    s = Settings()
    assert s.use_image_library is False
    assert s.image_library_min_score == 0.34


def test_image_library_settings_survive_a_save_and_load(tmp_path):
    path = tmp_path / "settings.json"
    Settings(use_image_library=True, image_library_min_score=0.31).save(path)

    loaded = Settings.load(path)

    assert loaded.use_image_library is True
    assert loaded.image_library_min_score == 0.31


def test_an_old_settings_file_without_the_image_library_keys_loads_the_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"fps": 30}), encoding="utf-8")

    loaded = Settings.load(path)

    assert loaded.fps == 30
    assert loaded.use_image_library is False
    assert loaded.image_library_min_score == 0.34


# --- a failed save is never reported as a success, and never empties the saved file (issue #7 review) ------

def test_a_failed_save_raises_instead_of_pretending_it_worked(tmp_path):
    """A settings path that is really a folder cannot be written: the Save button must be told, so it keeps the
    unsaved markers instead of showing a save that never happened."""
    folder = tmp_path / "settings.json"
    folder.mkdir()

    with pytest.raises(OSError):
        Settings(fps=30).save(folder)


def test_a_write_that_fails_part_way_leaves_the_previous_settings_file_intact(tmp_path, monkeypatch):
    """Disk full mid-write: the old settings.json must survive untouched (a truncated file loads as all
    defaults -- every YouTube setting silently gone)."""
    path = tmp_path / "settings.json"
    Settings(timing_pass_percent=95, youtube_auto_upload=True).save(path)
    before = path.read_bytes()

    def disk_full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("lyricvideo.settings.os.replace", disk_full)
    with pytest.raises(OSError):
        Settings(timing_pass_percent=80).save(path)

    assert path.read_bytes() == before
    loaded = Settings.load(path)
    assert loaded.timing_pass_percent == 95 and loaded.youtube_auto_upload is True
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]      # no temp file left behind


def test_save_writes_the_whole_file_in_one_step(tmp_path):
    path = tmp_path / "settings.json"
    Settings(fps=60).save(path)
    Settings(fps=30).save(path)

    assert Settings.load(path).fps == 30
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


@pytest.mark.parametrize("content", ["null", "[]", '"x"', "42"])
def test_a_settings_file_that_is_not_a_json_object_loads_the_defaults(tmp_path, content):
    """Valid JSON that is not an object once raised AttributeError out of Settings.load() -- the app could not
    start until the file was deleted by hand."""
    path = tmp_path / "settings.json"
    path.write_text(content, encoding="utf-8")

    assert Settings.load(path) == Settings()


def test_a_wrong_typed_value_falls_back_to_that_fields_default_and_keeps_the_rest(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "lyric_size": None, "fps": "sixty", "show_key_bpm": "yes", "accent_color": 12,
        "timeline_window_sec": 20, "crf": 18.0, "youtube_category_id": 10, "timing_pass_percent": 95,
    }), encoding="utf-8")

    loaded = Settings.load(path)

    defaults = Settings()
    assert loaded.lyric_size == defaults.lyric_size
    assert loaded.fps == defaults.fps
    assert loaded.show_key_bpm is defaults.show_key_bpm
    assert loaded.timeline_window_sec == 20.0 and isinstance(loaded.timeline_window_sec, float)
    assert loaded.crf == 18 and isinstance(loaded.crf, int)
    assert loaded.youtube_category_id == "10"
    assert loaded.accent_color == "12"
    assert loaded.timing_pass_percent == 95


def test_from_dict_keeps_every_value_the_settings_panel_hands_it():
    """The panel's collect() passes real bools/ints/floats/strs: none of them may be dropped by the type check."""
    values = {
        "fps": 30, "crf": 22, "show_chord_legend": False, "timeline_window_sec": 8.5, "image_library_min_score": 0.3,
        "youtube_upload_times": "10:00,20:00", "youtube_auto_upload": True, "support_description_text": "a\n{description}",
    }

    loaded = Settings.from_dict(values)

    for name, value in values.items():
        assert getattr(loaded, name) == value


def test_the_support_note_has_a_second_line_setting_handed_to_the_render():
    """Owner, 2026-12-12: the big note's second line says the gear links pay a small commission (the FTC wants
    affiliate links mentioned in the video itself, in plain words)."""
    assert Settings().support_overlay_subtext == ""
    settings = Settings(support_overlay_subtext="I earn a small commission on gear bought through them")
    assert settings.render_kwargs()["support_overlay_subtext"] == "I earn a small commission on gear bought through them"
    assert Settings.from_dict(asdict(settings)).support_overlay_subtext == settings.support_overlay_subtext


def test_the_melody_tab_is_on_by_default_and_can_be_turned_off(tmp_path):
    path = tmp_path / "settings.json"

    assert Settings().show_melody_tab is True
    Settings(show_melody_tab=False).save(path)
    assert Settings.load(path).show_melody_tab is False
    assert Settings.from_dict({"show_melody_tab": "yes"}).show_melody_tab is True       # a wrong type -> the default


def test_the_guitar_neck_is_on_by_default_and_can_be_turned_off(tmp_path):
    path = tmp_path / "settings.json"

    assert Settings().show_guitar_neck is True
    Settings(show_guitar_neck=False).save(path)
    assert Settings.load(path).show_guitar_neck is False
    assert Settings.from_dict({"show_guitar_neck": "yes"}).show_guitar_neck is True     # a wrong type -> the default


def test_render_kwargs_carries_the_neck_and_the_flats_setting():
    assert Settings().render_kwargs()["show_guitar_neck"] is True
    assert Settings(show_guitar_neck=False).render_kwargs()["show_guitar_neck"] is False
    assert Settings().render_kwargs()["prefer_flats"] is True
    assert Settings(prefer_flats=False).render_kwargs()["prefer_flats"] is False


def test_chord_names_over_lyrics_are_on_and_yellow_by_default():
    kwargs = Settings().render_kwargs()

    assert kwargs["show_lyric_chords"] is True
    assert kwargs["lyric_chord_color"] == (255, 210, 63)
    assert Settings(lyric_chord_color="#00ff00", show_lyric_chords=False).render_kwargs()["lyric_chord_color"] == (0, 255, 0)
