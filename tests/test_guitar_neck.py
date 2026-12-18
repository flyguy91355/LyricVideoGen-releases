import numpy as np
from PIL import Image

from lyricvideo.guitar_neck import (
    draw_guitar_neck,
    key_spots,
    neck_band,
    neck_label,
    neck_shows_lead,
    note_names,
    scale_pitch_classes,
    spot_xy,
)
from lyricvideo.melody_tab import Section
from lyricvideo.tab_strip import LEAD_COLOR, TabNote

HD = (1920, 1080)


def _black(size=HD):
    return Image.new("RGB", size, (0, 0, 0))


def _pixel(img, xy):
    return tuple(int(v) for v in np.asarray(img)[round(xy[1]), round(xy[0])])


def test_scale_pitch_classes():
    assert scale_pitch_classes(7, "major") == frozenset({7, 9, 11, 0, 2, 4, 6})
    assert scale_pitch_classes(4, "minor") == frozenset({4, 6, 7, 9, 11, 0, 2})


def test_key_spots_mark_only_the_keys_notes():
    spots = key_spots(7, "major")

    assert (0, 3) in spots and (5, 3) in spots       # G on the e and low E strings
    assert (0, 1) not in spots                       # F is not in G major
    assert (1, 0) in spots                           # the open B
    assert all(0 <= fret <= 15 for _string, fret in spots)


def test_key_spots_of_a_minor_key():
    spots = key_spots(4, "minor")                    # E minor

    assert (0, 0) in spots and (0, 2) in spots       # E, F#
    assert (0, 1) not in spots                       # F


def test_note_names_follow_the_key_and_the_flats_setting():
    assert note_names(7, "major", True)[6] == "F#"
    assert note_names(5, "major", True)[10] == "Bb"
    assert note_names(5, "major", False)[10] == "A#"


def test_neck_label():
    assert neck_label(7, "major", 0, True) == ("KEY OF", "G")
    assert neck_label(4, "minor", 0, True) == ("KEY OF", "Em")
    assert neck_label(7, "major", 2, True) == ("CAPO 2", "G SHAPES")
    assert neck_label(10, "major", 0, False) == ("KEY OF", "A#")


def test_spots_line_up_with_the_tab_strings_and_frets():
    x0, y0 = spot_xy(0, 1, HD)
    x1, y1 = spot_xy(5, 2, HD)

    assert (round(y0), round(y1)) == (802, 802 + 5 * 23)
    assert abs((x1 - x0) - 1675 / 15.75) < 0.01       # one fret apart
    assert spot_xy(0, 0, HD)[0] < spot_xy(0, 1, HD)[0]


def test_the_playing_note_lights_at_the_tabs_string_and_fret(test_font_path):
    note = TabNote(1.0, 2.0, 1, 3, "lead")
    out = draw_guitar_neck(_black(), [note], 1.5, test_font_path, key="G major")

    x, y = spot_xy(1, 3, HD)
    assert _pixel(out, (x - 11, y)) == LEAD_COLOR


def test_a_melody_note_lights_in_the_accent_colour(test_font_path):
    note = TabNote(1.0, 2.0, 2, 5, "melody")
    out = draw_guitar_neck(_black(), [note], 1.5, test_font_path, key="G major", accent_color=(10, 200, 30))

    x, y = spot_xy(2, 5, HD)
    assert _pixel(out, (x - 11, y)) == (10, 200, 30)


def test_a_note_that_ended_fades_and_is_gone_after_03_s(test_font_path):
    note = TabNote(1.0, 2.0, 1, 3, "lead")
    plain = np.asarray(draw_guitar_neck(_black(), [], 2.1, test_font_path, key="G major"))
    x, y = spot_xy(1, 3, HD)

    fading = draw_guitar_neck(_black(), [note], 2.1, test_font_path, key="G major")
    gone = draw_guitar_neck(_black(), [note], 2.31, test_font_path, key="G major")

    assert _pixel(fading, (x - 11, y)) != tuple(plain[round(y), round(x - 11)])
    assert np.array_equal(np.asarray(gone), plain)


def test_the_neck_draws_only_in_its_band(test_font_path):
    for size in (HD, (1280, 720)):
        out = draw_guitar_neck(_black(size), [TabNote(0.0, 1.0, 0, 15, "lead")], 0.5, test_font_path,
                               key="G major", frame_size=size)
        top, bottom = neck_band(size)
        a = np.asarray(out)

        assert a[:top].max() == 0 and a[bottom:].max() == 0
        assert a[top:bottom].max() > 0


def test_the_band_is_the_panel_plus_room_for_the_glow():
    assert neck_band(HD) == (776, 951)


def test_a_blank_or_unreadable_key_draws_the_neck_without_dots(test_font_path):
    keyed = draw_guitar_neck(_black(), [], 1.0, test_font_path, key="G major")
    x, y = spot_xy(0, 3, HD)                          # a G: dotted in G major

    for key in ("", None, "lydian"):
        bare = draw_guitar_neck(_black(), [], 1.0, test_font_path, key=key)
        assert _pixel(bare, (x - 6, y)) != _pixel(keyed, (x - 6, y))


def test_a_blank_key_still_lights_the_playing_note(test_font_path):
    out = draw_guitar_neck(_black(), [TabNote(1.0, 2.0, 1, 3, "lead")], 1.5, test_font_path, key="")

    x, y = spot_xy(1, 3, HD)
    assert _pixel(out, (x - 11, y)) == LEAD_COLOR


def test_the_input_frame_is_not_changed(test_font_path):
    frame = _black()

    draw_guitar_neck(frame, [TabNote(0.0, 1.0, 0, 3, "lead")], 0.5, test_font_path, key="G major")

    assert np.asarray(frame).max() == 0


# ---- chords while sung (owner, 2026-12-17: "Show the chord") ----

YELLOW = (255, 210, 63)


def _lit(img, string, fret, colour=YELLOW):
    """Lit = lots of exact `colour` in the spot's own cell (strings are 23 px apart; a lit chord dot's fill, letter
    aside, is about 200 pixels, and a neighbour's never reaches in)."""
    x, y = (round(v) for v in spot_xy(string, fret))
    cell = np.asarray(img).astype(int)[y - 11:y + 12, x - 12:x + 13]
    return int((cell == np.array(colour)).all(axis=2).sum()) > 100


def test_a_chord_lights_its_shape_in_the_chord_colour(test_font_path):
    out = draw_guitar_neck(_black(), [], 1.0, test_font_path, key="G major", chord="C", chord_color=YELLOW)

    # C = x32010, low E to high e; the neck's string 0 is the high e
    assert all(_lit(out, s, f) for s, f in [(4, 3), (3, 2), (2, 0), (1, 1), (0, 0)])
    assert not _lit(out, 5, 3) and not _lit(out, 4, 2)


def test_a_muted_string_covers_its_key_dot(test_font_path):
    plain = draw_guitar_neck(_black(), [], 1.0, test_font_path, key="G major")
    chord = draw_guitar_neck(_black(), [], 1.0, test_font_path, key="G major", chord="C")
    x, y = spot_xy(5, 0)                              # the low E: muted in C, an E (in G major) gets a key dot

    assert _pixel(chord, (x - 9, y)) != _pixel(plain, (x - 9, y))
    assert not _lit(chord, 5, 0)


def test_chord_dots_on_neighbouring_strings_do_not_overlap(test_font_path):
    out = draw_guitar_neck(_black(), [], 1.0, test_font_path, key="A major", chord="A")    # x02220

    x, y_d = (round(v) for v in spot_xy(3, 2))
    _x, y_g = (round(v) for v in spot_xy(2, 2))
    between = np.asarray(out).astype(int)[(y_d + y_g) // 2, x]
    assert tuple(between) != YELLOW                    # the two fills don't meet halfway between the strings
    assert _lit(out, 3, 2) and _lit(out, 2, 2) and _lit(out, 1, 2)


def test_a_barre_chord_counts_from_its_base_fret(test_font_path):
    out = draw_guitar_neck(_black(), [], 1.0, test_font_path, key="E major", chord="G#m")   # 133111 from fret 4

    assert _lit(out, 5, 4) and _lit(out, 4, 6) and _lit(out, 3, 6) and _lit(out, 0, 4)


def test_no_chord_or_an_unknown_one_lights_nothing(test_font_path):
    plain = np.asarray(draw_guitar_neck(_black(), [], 1.0, test_font_path, key="G major"))

    for label in (None, "N", "X", "Qq9"):
        out = draw_guitar_neck(_black(), [], 1.0, test_font_path, key="G major", chord=label)
        assert np.array_equal(np.asarray(out), plain)


def test_a_chord_and_a_fading_solo_note_both_show(test_font_path):
    note = TabNote(1.0, 2.0, 1, 8, "lead")
    out = draw_guitar_neck(_black(), [note], 2.1, test_font_path, key="G major", chord="C")

    x, y = spot_xy(1, 8)
    assert _pixel(out, (x - 11, y)) != (0, 0, 0)
    assert _lit(out, 4, 3)


def test_the_neck_shows_the_solo_only_inside_a_lead_section():
    sections = [Section(0.0, 6.0, "lead"), Section(8.0, 10.0, "melody"), Section(12.0, 20.0, "lead")]

    assert neck_shows_lead(sections, -1.0)            # count-in: the song opens with the guitar
    assert neck_shows_lead(sections, 3.0)
    assert not neck_shows_lead(sections, 7.0)         # a gap: the chord
    assert not neck_shows_lead(sections, 9.0)         # sung: the chord
    assert neck_shows_lead(sections, 12.0)
    assert not neck_shows_lead(sections, 25.0)        # after the last section: the chord


def test_the_count_in_shows_what_plays_at_the_songs_first_moment():
    assert not neck_shows_lead([Section(1.0, 4.0, "melody"), Section(5.0, 9.0, "lead")], -2.0)
    assert not neck_shows_lead([Section(20.0, 30.0, "lead")], -2.0)     # a chord intro before a late solo
    assert not neck_shows_lead([Section(20.0, 30.0, "lead")], 5.0)
    assert not neck_shows_lead([], 3.0)
