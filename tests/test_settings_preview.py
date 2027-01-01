import numpy as np

from lyricvideo.settings import Settings
from lyricvideo.settings_preview import PREVIEW_FRAME_SIZE, render_preview_frame


def _old(**kw):
    """Settings with the old bar, strip and neck."""
    return Settings(show_play_screen=False, **kw)


def test_render_preview_frame_returns_the_expected_size():
    frame = render_preview_frame(Settings())

    assert frame.size == PREVIEW_FRAME_SIZE


def test_render_preview_frame_is_a_real_image_not_blank():
    frame = render_preview_frame(Settings())

    assert frame.getextrema() != ((0, 0), (0, 0), (0, 0))


def test_render_preview_frame_respects_custom_accent_color():
    default_frame = np.array(render_preview_frame(Settings()))
    red_frame = np.array(render_preview_frame(Settings(accent_color="#ff0000")))

    assert not np.array_equal(default_frame, red_frame)


def test_render_preview_frame_respects_custom_text_color():
    default_frame = np.array(render_preview_frame(Settings()))
    red_frame = np.array(render_preview_frame(Settings(text_color="#ff0000")))

    assert not np.array_equal(default_frame, red_frame)


def test_render_preview_frame_respects_panel_alpha():
    transparent = np.array(render_preview_frame(_old(panel_alpha=0)))
    opaque = np.array(render_preview_frame(_old(panel_alpha=255)))

    assert not np.array_equal(transparent, opaque)


def test_render_preview_frame_hides_chord_timeline_when_disabled():
    shown = np.array(render_preview_frame(_old(show_chord_timeline=True)))
    hidden = np.array(render_preview_frame(_old(show_chord_timeline=False)))

    assert not np.array_equal(shown, hidden)


def test_render_preview_frame_hides_key_bpm_badge_when_disabled():
    shown = np.array(render_preview_frame(Settings(show_key_bpm=True)))
    hidden = np.array(render_preview_frame(Settings(show_key_bpm=False)))

    assert not np.array_equal(shown, hidden)


def test_render_preview_frame_ignores_chord_detection_settings():
    """Chord-detection tuning (snap_chords_to_key etc.) has nothing to do with
    how a frame is drawn -- the synthetic preview chord track is fixed, so
    these fields must never change the rendered pixels."""
    default_frame = np.array(render_preview_frame(Settings()))
    detection_tweaked = np.array(render_preview_frame(
        Settings(snap_chords_to_key=False, prefer_flats=False,
                 include_seventh_chords=True, min_chord_seconds=2.0)
    ))

    assert np.array_equal(default_frame, detection_tweaked)


def test_render_preview_frame_shows_the_chord_legend():
    shown = np.array(render_preview_frame(Settings(show_chord_legend=True)))
    hidden = np.array(render_preview_frame(Settings(show_chord_legend=False)))

    assert not np.array_equal(shown, hidden)


def test_render_preview_frame_shows_the_melody_tab_strip_only_when_on():
    on = np.array(render_preview_frame(_old(show_melody_tab=True)))
    off = np.array(render_preview_frame(_old(show_melody_tab=False)))

    bottom = int(on.shape[0] * 0.93)
    assert not np.array_equal(on[bottom:], off[bottom:])


def test_render_preview_frame_shows_the_guitar_neck_only_with_the_tab_on():
    neck = np.array(render_preview_frame(_old(show_melody_tab=True, show_guitar_neck=True)))
    no_neck = np.array(render_preview_frame(_old(show_melody_tab=True, show_guitar_neck=False)))
    no_tab = np.array(render_preview_frame(_old(show_melody_tab=False, show_guitar_neck=True)))
    neither = np.array(render_preview_frame(_old(show_melody_tab=False, show_guitar_neck=False)))

    band = slice(int(neck.shape[0] * 0.74), int(neck.shape[0] * 0.87))       # the neck's panel
    assert not np.array_equal(neck[band], no_neck[band])
    assert np.array_equal(no_tab, neither)


def test_the_preview_neck_shows_the_chord_being_played():
    """Owner, 2026-12-17: "Show the chord" -- the preview is at a sung moment (NOW = G), so its neck shows G."""
    def chord_pixels(settings):
        a = np.asarray(render_preview_frame(settings)).astype(int)
        band = a[int(a.shape[0] * 0.74):int(a.shape[0] * 0.87)]           # the neck's panel
        return int((np.abs(band - np.array([255, 210, 63])).max(axis=2) <= 30).sum())

    assert chord_pixels(_old(show_melody_tab=True, show_guitar_neck=True)) > 5       # small preview, key-dot size
    assert chord_pixels(_old(show_melody_tab=True, show_guitar_neck=False)) == 0


def test_render_preview_frame_shows_chord_names_only_when_on():
    def yellow(settings):                  # above the chord bar: the neck's chord is yellow too (2026-12-17)
        a = np.asarray(render_preview_frame(settings)).astype(int)
        a = a[:int(a.shape[0] * 0.55)]
        return int((np.abs(a - np.array([255, 210, 63])).max(axis=2) <= 30).sum())

    assert yellow(Settings(show_lyric_chords=True)) > 3
    assert yellow(Settings(show_lyric_chords=False)) == 0


def test_the_play_screen_box_changes_the_screen_and_its_parts_follow_their_own_boxes():
    def shot(**kw):
        return np.array(render_preview_frame(Settings(**kw)))
    new = shot()
    bottom = int(new.shape[0] * 0.6)
    for other in (dict(show_play_screen=False), dict(show_melody_row=True), dict(show_neck_row=True),
                  dict(show_strum_pattern=False), dict(show_bass_tab=True), dict(show_guitar_tab=False)):
        assert not np.array_equal(new[bottom:], shot(**other)[bottom:])
    for old in (dict(show_melody_tab=False), dict(show_guitar_neck=False), dict(lyric_size=90)):       # the old screen's
        assert np.array_equal(new, shot(**old))
    for above in (dict(play_lyric_size=40), dict(show_chord_legend=False), dict(chord_legend_size=60)):
        assert not np.array_equal(new[:bottom], shot(**above)[:bottom])
    assert not np.array_equal(new[:bottom], shot(show_key_bpm=False)[:bottom])
