import numpy as np
import pytest
from PIL import Image

from lyricvideo.bars import Bars
from lyricvideo.models import ChordEvent, ChordTrack
from lyricvideo.play_screen import NOW_X, PlayScreen, font_file, lay_out
from lyricvideo.tab_strip import TabNote
from lyricvideo.time_signature import SongTime

ACCENT, PANEL, LEAD = (0, 144, 236), (11, 18, 32), (244, 176, 96)
SIZES = [(1280, 720), (1920, 1080), (2560, 1440)]
BARS = SongTime(Bars([(0.5 * i, i % 4 + 1) for i in range(80)], 4, 1.0), "4/4")
TRACK = ChordTrack([ChordEvent(0, 4, "G"), ChordEvent(4, 8, "D"), ChordEvent(8, 40, "Am")], key="G major", bpm=120)
MELODY = [TabNote(1.0 * i, 1.0 * i + .8, 1, 3, "melody") for i in range(30)]
SOLO = [TabNote(1.0 * i, 1.0 * i + .8, 2, 7, "lead") for i in range(30, 38)]


def _screen(font, track=TRACK, notes=MELODY + SOLO, time=BARS, size=(1920, 1080), **kw):
    return PlayScreen(track, notes, time, font, accent_color=ACCENT, panel_color=PANEL, frame_size=size, **kw)


def _frame(size=(1920, 1080)):
    return Image.new("RGB", size, (90, 110, 120))


def _shown(img, color, box, near=12):
    a = np.asarray(img.crop([round(v) for v in box])).astype(int)
    return int((np.abs(a - np.array(color)).max(axis=2) <= near).sum())


def _band(screen, y0, y1, x0=195, x1=1885):
    return (x0 * screen.sx, y0 * screen.sy, x1 * screen.sx, y1 * screen.sy)


@pytest.mark.parametrize("neck", [True, False])
@pytest.mark.parametrize("beats", [True, False])
@pytest.mark.parametrize("tabs", [(), (6,), (6, 6), (6, 6, 4)])
@pytest.mark.parametrize("strums", [True, False])
def test_rows_follow_each_other_and_stay_on_the_screen(neck, beats, tabs, strums):
    lay = lay_out(neck, beats, tabs, strums)
    edges = [lay.top]
    if neck:
        edges += [lay.neck_y, lay.neck_y + 5 * lay.neck_gap + 20]
    if beats:
        edges += [lay.beats_y - 7, lay.beats_y + 7]
    edges += lay.chords
    if strums:
        edges += lay.strums
    for (y, gap), strings in zip(lay.tabs, tabs):
        assert gap >= 11                                    # numbers on it can still be read
        edges += [y - gap / 2, y + (strings - 1) * gap + gap / 2]
    edges.append(1080)
    assert edges == sorted(edges) and lay.bottom <= 1080


def test_fewer_rows_are_bigger():
    assert lay_out(True, True, (6,)).tabs[0][1] > lay_out(True, True, (6, 6)).tabs[0][1] > lay_out(True, True, (6, 6, 4)).tabs[0][1]


def test_one_tab_row_leaves_more_of_the_frame_to_the_picture():
    assert lay_out(False, True, (6,), True).top == 700 and lay_out(False, True, (6,), True).tabs[0][1] > 28
    assert lay_out(True, True, (6,), True).top == lay_out(False, True, (6, 6), True).top == 632
    assert lay_out(False, True, (), True).top > 850                     # no tab: only the chords and the strums


def test_rows_can_be_switched_off(test_font_path):
    from lyricvideo.guitar_part import GuitarPart

    guitar = GuitarPart([], [.5 * i for i in range(60)], [(0.0, 30.0)])
    assert [r.name for r in _screen(test_font_path, guitar=guitar).rows] == ["Guitar", "Melody"]
    assert [r.name for r in _screen(test_font_path, guitar=guitar, show_melody=False).rows] == ["Guitar"]
    neither = _screen(test_font_path, guitar=guitar, show_melody=False, show_guitar=False, show_neck=False)
    assert neither.rows == [] and neither.strumming is not None         # the arrows do not need the guitar's row
    assert neither.top > 850


def test_now_is_one_place_and_time_is_one_scale(test_font_path):
    s = _screen(test_font_path)
    for t in (-3.0, 0.0, 12.345, 200.0):
        assert s.x_at(t, t) == NOW_X
        assert abs(s.x_at(t + 2, t) - (NOW_X + 600)) <= 1


@pytest.mark.parametrize("size", SIZES)
def test_a_chord_a_bar_and_a_note_at_one_moment_line_up(test_font_path, size):
    s = _screen(test_font_path, size=size)
    img = s.draw(_frame(size), 2.0, "G")                    # the D, bar 3 and a melody note all start at 4.0
    x = s.x_at(4.0, 2.0)
    c0, c1 = s.layout.chords
    y0, gap = s.layout.tabs[1]
    pixels = np.asarray(img).astype(int)
    row = pixels[round((c0 + c1) / 2 * s.sy)]
    tick = [i for i in range(x - 8, x + 12) if row[i].min() > 80]
    line = [i for i in range(x - 8, x + 12) if pixels[round((y0 + 4.5 * gap) * s.sy), i].min() > 70]
    assert tick and line and abs(tick[0] - x) <= 4 * s.sx + 1 and abs(line[0] - x) <= 1


@pytest.mark.parametrize("size", SIZES)
def test_the_now_line_runs_through_every_row(test_font_path, size):
    s = _screen(test_font_path, size=size)
    img = np.asarray(s.draw(_frame(size), 3.9, "G"))        # nothing is playing at NOW
    column = img[round(s.layout.chords[0] * s.sy):round(s.layout.bottom * s.sy) - 2, s.x_at(3.9, 3.9)]
    assert (column.min(axis=1) > 200).all()


def test_what_a_song_does_not_have_gets_no_row(test_font_path):
    assert [r.name for r in _screen(test_font_path).rows] == ["Lead", "Melody"]
    assert [r.name for r in _screen(test_font_path, notes=MELODY).rows] == ["Melody"]
    bare = _screen(test_font_path, notes=[], time=SongTime(), show_neck=False)
    assert bare.rows == [] and bare.layout.neck_y is None and bare.layout.beats_y is None
    bare.draw(_frame(), 5.0, "D")
    _screen(test_font_path, track=ChordTrack([], key="", bpm=0), notes=[], time=SongTime()).draw(_frame(), 5.0, None)


def test_the_frame_above_the_panel_is_left_alone_and_the_input_is_not_changed(test_font_path):
    s, frame = _screen(test_font_path, show_badge=False), _frame()
    before = frame.tobytes()
    out = s.draw(frame, 5.0, "D")
    assert frame.tobytes() == before and out.mode == "RGB" and out.size == frame.size
    assert out.crop((0, 0, 1920, 632)).tobytes() == frame.crop((0, 0, 1920, 632)).tobytes()


def test_the_neck_lights_the_chord_and_in_a_solo_the_solo(test_font_path):
    s = _screen(test_font_path, lead_times=[(30.0, 38.0)])
    neck = _band(s, 632, s.layout.neck_y + 5 * s.layout.neck_gap + 12, x0=190)
    sung, solo, silent = (s.draw(_frame(), t, c) for t, c in ((5.0, "D"), (30.5, "Am"), (5.0, None)))
    assert _shown(sung, ACCENT, neck) > 300 and _shown(sung, LEAD, neck) == 0
    assert _shown(solo, LEAD, neck) > 100 and _shown(solo, ACCENT, neck) == 0
    assert _shown(silent, ACCENT, neck) == 0


def test_a_long_name_never_leaves_its_block(test_font_path):
    track = ChordTrack([ChordEvent(0, 5, "G"), ChordEvent(5, 5.3, "C#m7/G#"), ChordEvent(5.3, 9, "N")], key="G major", bpm=120)
    s = _screen(test_font_path, track=track, notes=MELODY)
    y0, y1 = s.layout.chords
    with_name = np.asarray(s.draw(_frame(), 3.0, "G")).astype(int)
    track.events[1].label = "X"
    x0, x1 = s.x_at(5.0, 3.0), s.x_at(5.3, 3.0)
    without = np.asarray(_screen(test_font_path, track=track, notes=MELODY).draw(_frame(), 3.0, "G")).astype(int)
    changed = np.abs(with_name - without)[round(y0):round(y1)].max(axis=(0, 2)).nonzero()[0]
    assert changed.min() >= x0 and changed.max() <= x1


def test_the_current_name_stays_readable_until_its_chord_ends(test_font_path):
    s = _screen(test_font_path)
    lane = Image.new("RGB", (1700, 448))
    for t in (0.0, 0.5, 3.0, 3.8, 3.95):
        (x, _y, text, font, _c), *_rest = [n for n in s._draw_chord_blocks(lane, lambda m: s.x_at(m, t) - 190, t, t - 1, t + 5)
                                           if n[2] == "G"]
        assert x + font.getlength(text) <= s.x_at(4.0, t) - 190 and x >= s.x_at(0.0, t) - 190


def test_the_badge(test_font_path):
    def badge(**kw):
        return _screen(test_font_path, **kw)._badge
    full, no_sign = badge(), badge(time=SongTime())
    assert full[0].width > no_sign[0].width
    assert badge(track=ChordTrack([], key="", bpm=0), time=SongTime()) is None
    assert badge(show_badge=False) is None
    assert badge(key_label="F# minor")[0].width > full[0].width          # an EASY version shows its song's key
    for size in SIZES:
        img, (x, y) = badge(size=size)
        assert x > size[0] / 2 and x + img.width < size[0] and 0 <= y and y + img.height < size[1] * .12


def test_the_count_in_shows_the_first_chord_coming(test_font_path):
    s = _screen(test_font_path)
    img = s.draw(_frame(), -2.0, "G")
    y0, y1 = s.layout.chords
    assert _shown(img, (18, 61, 101), _band(s, y0, y1)) == 0             # nothing is lit yet
    neck = _band(s, 632, 760, x0=190)
    assert _shown(img, ACCENT, neck) > 100


def test_the_fonts_ship_with_the_app(test_font_path):
    assert font_file("Medium", "x").endswith("Roboto-Medium.ttf") and font_file("Regular", "x") != "x"
    assert font_file("Gone", test_font_path) == test_font_path


@pytest.mark.parametrize("size", SIZES)
def test_the_root_is_ringed_in_the_same_color_as_the_other_notes(test_font_path, size):
    """Owner, 2026-12-27: "i want the root note the same color as the others but a circle around it"."""
    s = _screen(test_font_path, size=size)                   # G major: G on the high e string is fret 3, F# is fret 2
    img = np.asarray(s.draw(_frame(size), 1.0, None)).astype(int)

    def spot(string, fret):
        x, y, r = s._neck_x(fret), s.top + s._neck_string_y(string), round((s.layout.neck_gap / 2 + 1) * s.sy)
        return img[y - r:y + r + 1, x - r:x + r + 1], r

    (root, r), (other, _) = spot(0, 3), spot(0, 2)
    assert (root.max(axis=2) - root.min(axis=2)).max() < 40                  # grey like the rest: no colour of its own
    assert abs(int(root[2:-2, 4:-4].max()) - int(other[2:-2, 4:-4].max())) < 60
    bright = lambda a: [a[0:3, r].max(), a[-3:, r].max(), a[r, 0:3].max(), a[r, -3:].max()]     # noqa: E731
    assert min(bright(root)) > 90 and max(bright(other)[:2]) < 60            # a ring above and below; none on F#


def test_the_ring_stays_when_the_chord_is_on_the_root(test_font_path):
    s = _screen(test_font_path)
    img = np.asarray(s.draw(_frame(), 1.0, "G")).astype(int)
    x, y, r = s._neck_x(3), s.top + s._neck_string_y(0), round((s.layout.neck_gap / 2 + 1) * s.sy)
    assert img[y - r:y - r + 3, x].min(axis=1).max() > 150                   # light ring around the lit dot


@pytest.mark.parametrize("size", SIZES)
def test_the_guitar_row_shows_strums_and_picked_notes(test_font_path, size):
    from lyricvideo.guitar_part import GuitarPart
    from lyricvideo.melody_tab import Note

    guitar = GuitarPart([Note(20 + .5 * i, 20.4 + .5 * i, 55, .8, "lead") for i in range(20)], [.25 * i for i in range(72)], [(0, 18)])
    s = _screen(test_font_path, notes=MELODY, size=size, guitar=guitar)
    assert [r.name for r in s.rows] == ["Guitar", "Melody"]
    (y, gap), x0 = s.layout.tabs[0], 460
    at = lambda t: _shown(s.draw(_frame(size), t, "G"), (255, 255, 255), _band(s, y - gap / 2, y + 5.5 * gap, x0), 40)  # noqa: E731
    assert at(2.6) > 40 and at(21.0) > 20 and at(35.0) == 0         # frets of a strum, picked notes, nothing
    assert _shown(s.draw(_frame(size), 4.05, "D"), LEAD, _band(s, y, y + 5 * gap, 400, 440)) > 100       # lit at NOW
    s.draw(_frame(size), -4.0, None)
    empty = _screen(test_font_path, notes=MELODY, guitar=GuitarPart([], []))
    assert [r.name for r in empty.rows] == ["Melody"]


@pytest.mark.parametrize("size", SIZES)
def test_strum_arrows_sit_under_the_chords_and_light_up_at_now(test_font_path, size):
    from lyricvideo.guitar_part import GuitarPart

    guitar = GuitarPart([], [.5 * i for i in range(72)] + [.5 * i + .25 for i in range(72) if i % 2], [(0, 36)])
    s = _screen(test_font_path, notes=MELODY, size=size, guitar=guitar)
    assert [(k.time, k.down) for k in s.strumming.strokes[:4]] == [(0, True), (.5, True), (.75, False), (1, True)]
    y0, y1 = s.layout.strums
    now = _band(s, y0, y1, 415, 445)
    assert _shown(s.draw(_frame(size), 4.05, "D"), LEAD, now) > 20                  # on a strum
    assert _shown(s.draw(_frame(size), 4.45, "D"), LEAD, now) == 0                  # between two


def test_strum_arrows_point_the_right_way():
    from lyricvideo.play_screen import _arrow

    down, up = (np.asarray(_arrow(15, 24, d, (255, 255, 255)).split()[3]).astype(int) for d in (True, False))
    assert down[12:].sum() > 1.5 * down[:12].sum() and up[:12].sum() > 1.5 * up[12:].sum()


def test_no_strum_row_when_switched_off_or_without_a_pattern(test_font_path):
    from lyricvideo.guitar_part import GuitarPart

    guitar = GuitarPart([], [.5 * i for i in range(72)], [(0, 36)])
    assert _screen(test_font_path, guitar=guitar).layout.strums is not None
    off = _screen(test_font_path, guitar=guitar, show_strums=False)
    assert off.layout.strums is None and off.rows[0].strums                         # the guitar row keeps what was heard
    assert _screen(test_font_path, guitar=guitar, time=SongTime()).layout.strums is None
    assert _screen(test_font_path).layout.strums is None
    off.draw(_frame(), 3.0, "G")


@pytest.mark.parametrize("size", SIZES)
def test_the_bass_has_its_own_four_strings_under_the_rest(test_font_path, size):
    from lyricvideo.bass_part import BassNote, BassPart

    bass = BassPart([BassNote(.5 * i, .5 * i + .4, 31 + 5 * (i % 3)) for i in range(60)])
    s = _screen(test_font_path, notes=MELODY, size=size, bass=bass)
    assert [r.name for r in s.rows] == ["Melody", "Bass"] and s.rows[1].strings == ("G", "D", "A", "E")
    y, gap = s.layout.tabs[1]
    box = _band(s, y - gap, y + 4 * gap, 385, 425)
    assert _shown(s.draw(_frame(size), 4.1, "D"), (122, 201, 143), box) > 60                 # lit at NOW
    assert _shown(s.draw(_frame(size), 4.45, "D"), (122, 201, 143), box) == 0
    # a capo moves the guitar's frets, never the bass's
    assert _screen(test_font_path, notes=MELODY, bass=bass, capo=3).rows[1].notes == s.rows[1].notes
    assert len(_screen(test_font_path, notes=MELODY, bass=BassPart([])).rows) == 1


@pytest.mark.parametrize("size", SIZES)
def test_a_bass_players_video_has_one_big_row(test_font_path, size):
    from lyricvideo.bass_part import BassNote, BassPart

    bass = BassPart([BassNote(.5 * i, .5 * i + .4, 31 + 5 * (i % 3)) for i in range(60)])
    s = _screen(test_font_path, notes=[], size=size, bass=bass, show_neck=False)
    assert [r.name for r in s.rows] == ["Bass"] and s.layout.top == 716
    (y, gap), = s.layout.tabs
    assert gap > 45 and s._tab_font_size(gap, alone=True) == 36 and y + 3 * gap < s.layout.bottom <= 1070
    s.draw(_frame(size), 4.1, "D")


def _solo_row(font, *notes):
    return _screen(font, notes=[TabNote(*n) for n in notes], show_neck=False, show_melody=False, lead_times=[(0.0, 9.0)])


def test_a_bend_is_a_curve_from_its_fret_and_not_a_second_number(test_font_path):
    start = (2.0, 2.4, 2, 7, "lead")
    white = lambda screen: int((np.asarray(screen.draw(_frame(), 1.0, "C")).min(axis=2) > 225).sum())     # noqa: E731

    alone = white(_solo_row(test_font_path, start))
    held = white(_solo_row(test_font_path, start, (2.4, 3.0, 2, 7, "lead"))) - alone
    bent = white(_solo_row(test_font_path, start, (2.4, 3.0, 2, 7, "lead", "bend", 2.0, 2))) - alone

    assert held > 50 and abs(bent) < held / 5


@pytest.mark.parametrize("how", ["slide", "legato", "bend"])
@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720), (640, 360)])
def test_joined_notes_draw_at_any_size_and_moment(test_font_path, how, size):
    notes = [TabNote(2.0, 2.05, 0, 7, "lead"), TabNote(2.05, 3.0, 0, 7 if how == "bend" else 9, "lead", how, 2.0, 2 * (how == "bend"))]
    screen = _screen(test_font_path, notes=notes, size=size, show_neck=False, show_melody=False, lead_times=[(0.0, 9.0)])

    for t in (0.5, 2.02, 2.06, 2.9, 3.5, 5.0):
        screen.draw(_frame(size), t, "C")


def test_a_lowered_guitar_shows_its_tuning_and_its_own_strings(test_font_path):
    from lyricvideo.guitar_tuning import STANDARD, Tuning

    plain = _screen(test_font_path, tuning=STANDARD)
    down = _screen(test_font_path, tuning=Tuning((-1,) * 6, 0, 55))
    assert plain.rows[0].strings == ("e", "B", "G", "D", "A", "E") and down.rows[0].strings == ("eb", "Bb", "Gb", "Db", "Ab", "Eb")
    assert down._badge[0].width > plain._badge[0].width and plain._badge[0].width == _screen(test_font_path)._badge[0].width
    from lyricvideo.bass_part import BassNote, BassPart
    bass = BassPart([BassNote(i, i + .8, 28 + 5 * (i % 3)) for i in range(60)])
    assert _screen(test_font_path, bass=bass, tuning=Tuning((-1,) * 6, 0, 55)).rows[-1].strings == ("Gb", "Db", "Ab", "Eb")
    dropped = _screen(test_font_path, tuning=Tuning((-2, 0, 0, 0, 0, 0)))
    assert dropped.rows[0].strings == plain.rows[0].strings and dropped._badge[0].width > plain._badge[0].width


def test_every_sign_of_a_tuning_can_be_drawn():
    """A flat sign came out as an empty box on Red House's strings (2026-12-29)."""
    from PIL import ImageFont

    from lyricvideo.guitar_tuning import Tuning
    from lyricvideo.play_screen import font_file
    from lyricvideo.pipeline import default_font

    said = "".join("".join(t.string_names) + t.label for t in (Tuning((-d,) * 6, 0, c) for d in range(1, 6) for c in (55, -45)))
    said += Tuning((-3, -1, -1, -1, -1, -1)).label
    for weight in ("Medium", "Regular"):
        font = ImageFont.truetype(font_file(weight, default_font()), 40)
        missing = bytes(font.getmask("\uffff"))
        assert not [c for c in set(said) - {" "} if bytes(font.getmask(c)) == missing]
