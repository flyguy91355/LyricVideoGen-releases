import numpy as np
from PIL import Image

from lyricvideo.layout import Scene, SceneLine, SceneWord
from lyricvideo.melody_tab import Section
from lyricvideo.render import (
    CHORD_BOX_LAYOUT_DEFAULT,
    _support_note_card,
    compute_chord_bar_layout,
    content_center_y,
    draw_countdown,
    draw_scene,
)
from lyricvideo.tab_strip import LEAD_COLOR, TabNote, draw_tab_strip, strip_label

HD = (1920, 1080)


def _black(size=HD):
    return Image.new("RGB", size, (0, 0, 0))


def _rows_with_content(img):
    a = np.asarray(img).max(axis=(1, 2))
    rows = np.nonzero(a > 40)[0]
    return rows.min(), rows.max()


def test_the_raised_chord_bar_runs_from_0575_to_0800_of_the_height():
    assert compute_chord_bar_layout(HD, tab_strip=True)["chord_box"] == (120, 621, 1800, 864)


def test_without_the_strip_the_chord_bar_layout_is_unchanged():
    assert compute_chord_bar_layout(HD) == CHORD_BOX_LAYOUT_DEFAULT


def test_the_lyrics_centre_moves_up_only_with_the_strip():
    assert content_center_y(HD) == 540
    assert content_center_y(HD, tab_strip=True) == 453


def test_the_current_lyric_line_is_drawn_higher_with_the_strip(test_font_path):
    scene = Scene(lines=[SceneLine(words=[SceneWord(text="hello")], is_current=True)], image_key="k",
                  ken_burns_progress=0.0)

    plain = _rows_with_content(draw_scene(scene, _black(), test_font_path))
    raised = _rows_with_content(draw_scene(scene, _black(), test_font_path, tab_strip=True))

    assert sum(plain) / 2 - sum(raised) / 2 == 540 - 453


def test_the_count_in_box_follows_the_lyrics_centre(test_font_path):
    top, bottom = _rows_with_content(draw_countdown(_black(), 3, test_font_path, tab_strip=True))

    assert abs((top + bottom) / 2 - 453) <= 2


def test_the_start_note_fits_between_the_count_in_and_the_raised_chord_bar(test_font_path):
    card = _support_note_card("Tips & gear links in the description", "I earn a small commission", test_font_path,
                              HD, 1.0, "start", tab_strip=True)[-1]

    assert card[1] >= 453 + int(1080 * 0.12) // 2
    assert card[3] <= 621


def test_the_end_note_sits_above_the_raised_chord_bar(test_font_path):
    card = _support_note_card("Tips & gear links in the description", "I earn a small commission", test_font_path,
                              HD, 1.0, "end", tab_strip=True)[-1]

    assert card[3] <= 621
    assert abs((card[1] + card[3]) / 2 - 453) <= 2


MELODY = [Section(0.0, 10.0, "melody")]


def test_the_strip_draws_only_in_the_bottom_band(test_font_path):
    out = draw_tab_strip(_black(), [TabNote(4.9, 5.4, 2, 5, "melody")], MELODY, 5.0, test_font_path)

    a = np.asarray(out)
    assert a[:880].max() == 0
    assert a[880:].max() > 0


def test_the_label_names_the_part_being_played():
    sections = [Section(0.0, 8.0, "melody"), Section(8.0, 20.0, "lead")]

    assert strip_label(sections, 3.0) == "SUNG MELODY"
    assert strip_label(sections, 12.0) == "LEAD GUITAR"
    assert strip_label(sections, -2.0) == "SUNG MELODY"         # the count-in shows what comes first
    assert strip_label([], 3.0) == ""


def _pixels_of(img, colour, tol=6):
    a = np.asarray(img).astype(int)
    return int((np.abs(a - np.array(colour)).max(axis=2) <= tol).sum())


def test_a_lead_note_at_now_is_drawn_in_orange_and_one_ahead_is_not(test_font_path):
    lead = [Section(0.0, 20.0, "lead")]
    note = TabNote(10.0, 10.6, 1, 8, "lead")

    playing = draw_tab_strip(_black(), [note], lead, 10.2, test_font_path)
    ahead = draw_tab_strip(_black(), [note], lead, 8.0, test_font_path)

    assert _pixels_of(playing, LEAD_COLOR) > 200
    assert _pixels_of(ahead, LEAD_COLOR) < 20


def _leftmost_note_x(img, string_row):
    a = np.asarray(img).astype(int)[string_row - 3:string_row + 4, 300:]
    cols = np.nonzero((np.abs(a - 235).max(axis=2) <= 6).any(axis=0))[0]
    return 300 + cols.min()


def test_notes_scroll_left_as_time_passes(test_font_path):
    note = [TabNote(6.0, 6.5, 0, 3, "melody")]
    e_row = int(1080 * 0.815) + 46

    early = _leftmost_note_x(draw_tab_strip(_black(), note, MELODY, 4.0, test_font_path), e_row)
    later = _leftmost_note_x(draw_tab_strip(_black(), note, MELODY, 4.5, test_font_path), e_row)

    assert abs((early - later) - 150) <= 3                   # 300 px a second at 1920 wide


def test_the_strip_scales_to_a_720p_frame(test_font_path):
    out = draw_tab_strip(_black((1280, 720)), [TabNote(1.0, 1.5, 3, 2, "melody")], MELODY, 1.0, test_font_path,
                         frame_size=(1280, 720))

    a = np.asarray(out)
    assert a[:int(720 * 0.815)].max() == 0 and a[int(720 * 0.815):].max() > 0


def test_the_strip_draws_in_the_count_in_and_after_the_last_note(test_font_path):
    """The count-in runs on negative song time and the outro past the last note: the strip still draws (strings, NOW
    line) and a note coming up early in the song is already on its way in during the count-in."""
    notes = [TabNote(0.5, 0.9, 1, 3, "melody"), TabNote(1.0, 1.4, 0, 0, "melody")]

    count_in = draw_tab_strip(_black(), notes, MELODY, -2.0, test_font_path)
    outro = draw_tab_strip(_black(), notes, MELODY, 60.0, test_font_path)

    assert np.asarray(count_in)[880:].max() > 0 and np.asarray(outro)[880:].max() > 0
    b_row = int(1080 * 0.815) + 46 + 25
    assert _leftmost_note_x(count_in, b_row) > 430                   # ahead of the NOW line, coming in


def test_a_long_held_note_keeps_its_fret_number_after_its_start_scrolls_off(test_font_path):
    """Wonderful Tonight's outro (12-13): a lead note held for seconds showed only its orange line once its start had
    scrolled past the left edge -- a viewer saw a note sounding with no fret to play. Its number stays at the edge."""
    held = TabNote(10.0, 16.0, 0, 7, "lead")
    lead = [Section(0.0, 20.0, "lead")]

    out = draw_tab_strip(_black(), [held], lead, 14.0, test_font_path)        # its start is 4 s back: off the strip

    e_row = int(1080 * 0.815) + 46
    above_the_line = np.asarray(out).astype(int)[e_row - 12:e_row - 4, 205:260]     # the line itself is 5 px high
    assert (np.abs(above_the_line - np.array(LEAD_COLOR)).max(axis=2) <= 6).sum() > 100   # the orange box, at the edge
