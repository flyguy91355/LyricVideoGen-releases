"""The guitar neck drawn right above the melody tab strip (owner, 2026-12-17; spec 2026-12-17-guitar-neck-design.md):
the whole neck, open strings to fret 15, with only the song key's notes marked (owner: "only highlight the notes that
are in the key of the song, would make it look less complicated"), and the note the strip is playing lit at the same
string and fret -- both draw the same placed notes (melody_tab.tab_notes), so they always agree. The look is the one
in the test clips the owner approved (bigger, brighter key dots after "the notes in the fretboard are dull").

Positions along the neck are in fret units: the open strings at OPEN_U, the nut at 0, fret f's middle at f - 0.5.
An EASY CHORD version counts frets from the capo and its key is the shape key, so the capo is the neck's nut and the
letters match the video's chord names.

While the song is sung (anywhere outside a lead-guitar section) the neck shows the chord being played instead of the
melody -- owner, 2026-12-17: "Show the chord" -- in the chord-name yellow; in a solo it lights the solo's notes."""
from __future__ import annotations

import bisect
from functools import lru_cache

from PIL import Image, ImageDraw

from .chord_shapes import get_chord_shape
from .chord_theory import spell_in_key
from .key_estimate import parse_key
from .melody_tab import MAX_FRET, STRINGS
from .render import ACCENT_COLOR, FRAME_SIZE, LYRIC_CHORD_COLOR, load_font
from .tab_strip import LEAD_COLOR, STRING_LABEL_COLOR, STRING_NAMES, STRIP_ALPHA, TabNote

# 1080p geometry, scaled to the frame. The strings and their names line up with the tab strip's.
NECK_TOP_FRAC = 786 / 1080
NECK_BOTTOM_FRAC = 951 / 1080
_GLOW_ROOM = 10                    # the playing note's glow may reach this far above the panel
_LEFT, _RIGHT, _NAME_X = 210, 1885, 184
_FIRST_STRING_Y, _STRING_GAP = 802, 23
_FRET_NUMBER_Y = 939
U_MIN, U_MAX, OPEN_U = -0.7, 15.05, -0.35
_FRET_W = (_RIGHT - _LEFT) / (U_MAX - U_MIN)
_INLAYS = (3, 5, 7, 9, 15)
_LABEL_X, _LABEL_MAX_W = 24, 150

BOARD_COLOR = (30, 36, 50)
FRET_COLOR = (118, 126, 140)
NUT_COLOR = (225, 225, 225)
INLAY_COLOR = (64, 72, 90)
NECK_STRING_COLOR = (150, 156, 168)
FRET_NUMBER_COLOR, FRET_NUMBER_MARKED_COLOR = (120, 128, 142), (205, 212, 222)
KEY_DOT, KEY_RING, KEY_TEXT = (62, 74, 98), (165, 178, 202), (245, 247, 252)
ROOT_DOT, ROOT_RING = (172, 42, 56), (255, 120, 130)
_KEY_DOT_R, _KEY_FONT = 11, 15
_PLAYING_R, _PLAYING_FONT, _GLOW = 16, 19, 5
FADE_SECONDS = 0.3
_LONGEST_NOTE_SECONDS = 12.0       # notes starting this long before t are not looked at


def neck_shows_lead(sections, t: float) -> bool:
    """True when the neck lights the solo's notes (t inside a lead-guitar section), False when it shows the chord.
    The count-in (t < 0) is judged at the song's first moment."""
    t = max(t, 0.0)
    return any(s.part == "lead" and s.start <= t < s.end for s in sections)


def scale_pitch_classes(tonic: int, mode: str) -> frozenset[int]:
    """The key's scale: major, or natural minor."""
    steps = (0, 2, 4, 5, 7, 9, 11) if mode == "major" else (0, 2, 3, 5, 7, 8, 10)
    return frozenset((tonic + s) % 12 for s in steps)


def key_spots(tonic: int, mode: str) -> list[tuple[int, int]]:
    """(string, fret) of every spot on the neck, open to MAX_FRET, whose note is in the key. Frets count from the capo
    and an EASY version's key is its shape key, so the capo is never added here."""
    scale = scale_pitch_classes(tonic, mode)
    return [(s, f) for s, open_midi in enumerate(STRINGS) for f in range(MAX_FRET + 1) if (open_midi + f) % 12 in scale]


def note_names(tonic: int, mode: str, prefer_flats: bool = True) -> list[str]:
    """The 12 notes' names, spelled the way the video spells its chords in this key."""
    return [spell_in_key(pc, "maj", tonic, mode, prefer_flats) for pc in range(12)]


def neck_label(tonic: int, mode: str, capo: int, prefer_flats: bool = True) -> tuple[str, str]:
    """The two lines left of the neck: ("KEY OF", "G") -- or, on an EASY version, ("CAPO 2", "G SHAPES")."""
    name = note_names(tonic, mode, prefer_flats)[tonic] + ("m" if mode == "minor" else "")
    return (f"CAPO {capo}", f"{name} SHAPES") if capo else ("KEY OF", name)


def _u(fret: int) -> float:
    return OPEN_U if fret == 0 else fret - 0.5


def _string_y(string: int) -> float:
    return _FIRST_STRING_Y + string * _STRING_GAP


def spot_xy(string: int, fret: int, frame_size: tuple[int, int] = FRAME_SIZE) -> tuple[float, float]:
    """Where a (string, fret) sits in the frame, in pixels."""
    sx, sy = frame_size[0] / 1920, frame_size[1] / 1080
    return (_LEFT + (_u(fret) - U_MIN) * _FRET_W) * sx, _string_y(string) * sy


def neck_band(frame_size: tuple[int, int] = FRAME_SIZE) -> tuple[int, int]:
    """The rows the neck draws in: its panel plus room above for the playing note's glow."""
    sy = frame_size[1] / 1080
    return round(NECK_TOP_FRAC * frame_size[1]) - round(_GLOW_ROOM * sy), round(NECK_BOTTOM_FRAC * frame_size[1])


@lru_cache(maxsize=8)
def _neck_background(frame_size: tuple[int, int], font_path: str, key: tuple[int, str] | None, capo: int,
                     prefer_flats: bool, panel_color: tuple[int, int, int]) -> Image.Image:
    """The neck's still parts, band-sized: panel, fretboard, frets, nut, inlays, strings and their names, fret numbers,
    the label and the key's notes."""
    w, h = frame_size
    sx, sy = w / 1920, h / 1080
    top, bottom = neck_band(frame_size)
    img = Image.new("RGBA", (w, bottom - top), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    X = lambda u: round((_LEFT + (u - U_MIN) * _FRET_W) * sx)              # noqa: E731
    Y = lambda y: round(y * sy) - top                                      # noqa: E731
    d.rectangle([0, round(NECK_TOP_FRAC * h) - top, w, bottom - top], fill=(*panel_color, STRIP_ALPHA))
    board_top, board_bottom = _string_y(0) - 12, _string_y(5) + 12
    d.rectangle([X(0), Y(board_top), X(U_MAX), Y(board_bottom)], fill=(*BOARD_COLOR, 255))
    r_in = max(2, round(6 * sy))
    marks = [(f - 0.5, (_string_y(2) + _string_y(3)) / 2) for f in _INLAYS]
    marks += [(11.5, (_string_y(1) + _string_y(2)) / 2), (11.5, (_string_y(3) + _string_y(4)) / 2)]
    for u, y in marks:
        d.ellipse([X(u) - r_in, Y(y) - r_in, X(u) + r_in, Y(y) + r_in], fill=(*INLAY_COLOR, 255))
    for f in range(1, MAX_FRET + 1):
        d.line([X(f), Y(board_top), X(f), Y(board_bottom)], fill=(*FRET_COLOR, 255), width=max(1, round(2 * sx)))
    d.line([X(0), Y(board_top - 2), X(0), Y(board_bottom + 2)], fill=(*NUT_COLOR, 255), width=max(2, round(7 * sx)))
    name_font = load_font(font_path, max(8, round(18 * sy)))
    for s, name in enumerate(STRING_NAMES):
        y = Y(_string_y(s))
        d.line([X(U_MIN), y, X(U_MAX), y], fill=(*NECK_STRING_COLOR, 255), width=max(1, round((1.5 + 0.45 * s) * sy)))
        d.text((round(_NAME_X * sx), y), name, font=name_font, fill=(*STRING_LABEL_COLOR, 255), anchor="mm")
    number_font = load_font(font_path, max(8, round(15 * sy)))
    for f in range(MAX_FRET + 1):
        marked = f in _INLAYS or f == 12
        d.text((X(_u(f)), Y(_FRET_NUMBER_Y)), str(f), font=number_font,
               fill=(*(FRET_NUMBER_MARKED_COLOR if marked else FRET_NUMBER_COLOR), 255), anchor="mm")
    if key is None:
        return img
    tonic, mode = key
    first, second = neck_label(tonic, mode, capo, prefer_flats)
    d.text((round(_LABEL_X * sx), Y(_string_y(2))), first, font=load_font(font_path, max(8, round(20 * sy))),
           fill=(*STRING_LABEL_COLOR, 255), anchor="lm")
    size = 26
    while size > 12 and d.textlength(second, font=load_font(font_path, max(8, round(size * sy)))) > _LABEL_MAX_W * sx:
        size -= 1
    d.text((round(_LABEL_X * sx), Y(_string_y(3) + 4)), second, font=load_font(font_path, max(8, round(size * sy))),
           fill=(*ROOT_RING, 255), anchor="lm")
    names = note_names(tonic, mode, prefer_flats)
    dot_font = load_font(font_path, max(8, round(_KEY_FONT * sy)))
    r, ring = max(3, round(_KEY_DOT_R * sy)), max(1, round(2 * sy))
    for s, f in key_spots(tonic, mode):
        pc = (STRINGS[s] + f) % 12
        root = pc == tonic
        x, y = X(_u(f)), Y(_string_y(s))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(*(ROOT_DOT if root else KEY_DOT), 255),
                  outline=(*(ROOT_RING if root else KEY_RING), 255), width=ring)
        d.text((x, y), names[pc], font=dot_font, fill=((255, 255, 255, 255) if root else (*KEY_TEXT, 255)), anchor="mm")
    return img


def draw_guitar_neck(
    frame: Image.Image,
    notes: list[TabNote],
    t: float,
    font_path: str,
    *,
    key: str | None,
    capo: int = 0,
    prefer_flats: bool = True,
    frame_size: tuple[int, int] = FRAME_SIZE,
    accent_color: tuple[int, int, int] = ACCENT_COLOR,
    panel_color: tuple[int, int, int] = (11, 18, 32),
    chord: str | None = None,
    chord_color: tuple[int, int, int] = LYRIC_CHORD_COLOR,
) -> Image.Image:
    """The neck composited over its band of `frame` at song time `t`: the key's notes (none when `key` can't be read);
    `chord`'s shape (the chord charts' fingering) lit in `chord_color`, a muted string's key dot covered by an "x"
    (nothing for N.C. or a chord with no shape); and every note of `notes` (sorted by start) playing at t -- or
    ended under FADE_SECONDS ago, fading -- lit at its string and fret, orange for lead guitar, `accent_color` for
    the sung melody. Returns a new image; `frame` is not changed."""
    w, h = frame_size
    sx, sy = w / 1920, h / 1080
    parsed = parse_key(key)
    top, bottom = neck_band(frame_size)
    region = frame.crop((0, top, w, bottom)).convert("RGBA")
    region.alpha_composite(_neck_background(tuple(frame_size), font_path, parsed, capo, prefer_flats,
                                            tuple(panel_color)))
    names = note_names(*parsed, prefer_flats) if parsed else note_names(0, "major", False)
    shape = get_chord_shape(chord) if chord else None
    if shape is not None:
        _draw_chord(region, shape, names, top, frame_size, font_path, tuple(chord_color))
    starts = [n.start for n in notes]
    lit = []
    for n in notes[bisect.bisect_left(starts, t - _LONGEST_NOTE_SECONDS):bisect.bisect_right(starts, t)]:
        if n.start <= t < n.end:
            lit.append((n, 1.0))
        elif 0 <= t - n.end < FADE_SECONDS:
            lit.append((n, 1.0 - (t - n.end) / FADE_SECONDS))
    if lit:
        layer = Image.new("RGBA", region.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        font = load_font(font_path, max(8, round(_PLAYING_FONT * sy)))
        r, glow = _PLAYING_R * sy, (_PLAYING_R + _GLOW) * sy
        for n, strength in sorted(lit, key=lambda item: item[1]):          # the note playing now goes on top
            hue = LEAD_COLOR if n.part == "lead" else tuple(accent_color)
            a = round(255 * strength)
            x, y = spot_xy(n.string, n.fret, frame_size)
            y -= top
            d.ellipse([x - glow, y - glow, x + glow, y + glow], fill=(*hue, round(70 * strength)))
            d.ellipse([x - r, y - r, x + r, y + r], fill=(*hue, a), outline=(255, 255, 255, a),
                      width=max(2, round(3 * sy)))
            d.text((x, y), names[(STRINGS[n.string] + n.fret) % 12], font=font, fill=(255, 255, 255, a), anchor="mm")
        region.alpha_composite(layer)
    out = frame.copy()
    out.paste(region.convert(frame.mode), (0, top))
    return out


def _draw_chord(region: Image.Image, shape, names: list[str], top: int, frame_size: tuple[int, int], font_path: str,
                color: tuple[int, int, int]) -> None:
    """`shape` (low E first; -1 muted, 0 open, else a fret counted from base_fret) lit on the neck band `region`."""
    sy = frame_size[1] / 1080
    layer = Image.new("RGBA", region.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = load_font(font_path, max(8, round(_PLAYING_FONT * sy)))
    # Key-dot size, not the solo note's: a chord often has neighbouring strings at one fret (A: x02220), and
    # strings 23 px apart only fit 22 px dots side by side.
    dot_font = load_font(font_path, max(8, round(_KEY_FONT * sy)))
    r, glow = _KEY_DOT_R * sy, (_KEY_DOT_R + 3) * sy
    for i, f in enumerate(shape.frets):
        string = len(STRINGS) - 1 - i
        if f < 0:
            x, y = spot_xy(string, 0, frame_size)
            y -= top
            hide = (_KEY_DOT_R + 2) * sy
            d.ellipse([x - hide, y - hide, x + hide, y + hide], fill=(*BOARD_COLOR, 255))
            d.text((x, y), "x", font=font, fill=(*NUT_COLOR, 255), anchor="mm")
            continue
        fret = f if f == 0 or shape.base_fret == 1 else f + shape.base_fret - 1
        if fret > MAX_FRET:
            continue
        x, y = spot_xy(string, fret, frame_size)
        y -= top
        d.ellipse([x - glow, y - glow, x + glow, y + glow], fill=(*color, 80))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(*color, 255), outline=(255, 255, 255, 255),
                  width=max(1, round(2 * sy)))
        d.text((x, y), names[(STRINGS[string] + fret) % 12], font=dot_font, fill=(20, 20, 20, 255), anchor="mm")
    region.alpha_composite(layer)
