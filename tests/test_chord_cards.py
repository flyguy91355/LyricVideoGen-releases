import numpy as np
from PIL import Image

from lyricvideo.chord_cards import CARDS_BOTTOM_FRAC, ChordCards
from lyricvideo.models import ChordEvent, ChordTrack

ACCENT, PANEL = (0, 144, 236), (11, 18, 32)
TRACK = ChordTrack([ChordEvent(0, 4, "G"), ChordEvent(4, 6, "N"), ChordEvent(6, 8, "D"), ChordEvent(8, 9, "Am"),
                    ChordEvent(9, 10, "C"), ChordEvent(10, 12, "Em")])


def _cards(font, track=TRACK, size=(1920, 1080), **kw):
    return ChordCards(track, font, frame_size=size, accent_color=ACCENT, panel_color=PANEL, **kw)


def _blue(img, x0, x1):
    a = np.asarray(img.convert("RGB")).astype(int)[:, x0:x1]
    return int((np.abs(a - np.array(ACCENT)).max(axis=2) <= 12).sum())


def test_the_chord_playing_and_the_next_three(test_font_path):
    cards = _cards(test_font_path)
    assert [(e.label, lit) for e, _x, _a, lit in cards.shown(1.0)] == [("G", True), ("D", False), ("Am", False), ("C", False)]
    assert [(e.label, lit) for e, _x, _a, lit in cards.shown(9.1)] == [("C", True), ("Em", False)]
    assert cards.shown(50.0) == []


def test_where_no_chord_plays_nothing_is_lit(test_font_path):
    assert [(e.label, lit) for e, _x, _a, lit in _cards(test_font_path).shown(5.0)][0] == ("D", False)


def test_the_next_chord_slides_into_the_first_place(test_font_path):
    cards = _cards(test_font_path)
    home = [x for _e, x, _a, _l in cards.shown(7.0)]
    before, almost, after = (next(x for e, x, _a, _l in cards.shown(t) if e.label == "Am") for t in (7.5, 7.95, 8.0))
    assert before == home[1] > almost > after == home[0]


def test_a_very_short_chord_still_gets_its_moment(test_font_path):
    cards = _cards(test_font_path, ChordTrack([ChordEvent(0, 2, "G"), ChordEvent(2, 2.1, "D"), ChordEvent(2.1, 4, "C")]))
    assert ("D", True) in [(e.label, lit) for e, _x, _a, lit in cards.shown(2.04)]


def test_they_stay_in_their_corner_and_leave_the_input_alone(test_font_path):
    for size in ((1280, 720), (1920, 1080), (2560, 1440)):
        frame = Image.new("RGB", size, (90, 110, 120))
        for scale in (.4, 1.0, 1.5):                       # the size slider never makes them bigger than their corner
            out = _cards(test_font_path, size=size, scale=scale).draw(frame, 1.0)
            changed = np.argwhere(np.asarray(out) != np.asarray(frame))
            assert changed[:, 0].max() < size[1] * CARDS_BOTTOM_FRAC and changed[:, 1].max() < size[0] * .34
        assert _blue(out, 0, int(size[0] * .095)) > 100 and frame.getpixel((60, 60)) == (90, 110, 120)


def test_a_chord_with_no_known_shape_and_a_song_with_no_chords(test_font_path):
    frame = Image.new("RGB", (1920, 1080), (90, 110, 120))
    odd = _cards(test_font_path, ChordTrack([ChordEvent(0, 4, "Zz9")])).draw(frame, 1.0)
    assert not np.array_equal(np.asarray(odd), np.asarray(frame))
    assert np.array_equal(np.asarray(_cards(test_font_path, ChordTrack()).draw(frame, 1.0)), np.asarray(frame))


def test_the_capo_sits_beside_them(test_font_path):
    frame = Image.new("RGB", (1920, 1080), (90, 110, 120))
    plain, capo = _cards(test_font_path), _cards(test_font_path, capo=3)
    changed = np.argwhere(np.asarray(capo.draw(frame, 1.0)) != np.asarray(plain.draw(frame, 1.0)))
    assert changed[:, 1].min() > 640 and changed[:, 1].max() < 900 and changed[:, 0].max() < 1080 * CARDS_BOTTOM_FRAC
    assert np.array_equal(np.asarray(_cards(test_font_path, capo=0).draw(frame, 1.0)), np.asarray(plain.draw(frame, 1.0)))
