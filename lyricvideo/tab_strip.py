"""Draws the melody tab strip along the bottom of a frame (owner, 2026-12-13; spec 2026-12-13-melody-tab-design.md):
six string lines (high e on top), a NOW line, fret numbers sliding left toward it, and a label for the part being
played -- SUNG MELODY in the accent colour, LEAD GUITAR in orange. The look is the test clips' and layout picture the
owner approved. Only drawn when the song has notes that passed their checks (melody_tab.py); without it every frame is
exactly what it was before."""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw

from .render import ACCENT_COLOR, FRAME_SIZE, TAB_STRIP_TOP_FRAC, load_font

STRING_NAMES = ["e", "B", "G", "D", "A", "E"]
LEAD_COLOR = (255, 150, 50)
LEAD_AHEAD_COLOR = (255, 205, 160)
MELODY_AHEAD_COLOR = (235, 235, 235)
PAST_COLOR = (90, 96, 108)
STRING_COLOR = (110, 118, 132)
STRING_LABEL_COLOR = (170, 178, 190)
LABEL_COLOR = (235, 235, 235)
STRIP_ALPHA = 215                  # darker than the chord bar's panel: fret numbers must read over any picture

# 1080p geometry (scaled to the frame): x across 1920, y down from the strip's top.
_LEFT, _RIGHT, _NOW_X = 210, 1885, 430
_PX_PER_SECOND = 300
_LONGEST_NOTE_SECONDS = 12.0       # notes starting this long before the left edge are not looked at
# The slim strip sits under the guitar neck (guitar_neck.py; owner, 2026-12-17: "the scrolling tab can be smaller").
SLIM_STRIP_TOP_FRAC = 953 / 1080


@dataclass(frozen=True)
class _Geometry:
    """The strip's 1080p sizes (y down from the strip's top; fonts in px)."""
    first_string_y: int
    string_gap: int
    name_font: int
    now_font: int
    now_y: int                     # the NOW word's baseline
    now_reach: int                 # the NOW line runs this far past the outer strings
    label_font: int
    label_ys: tuple[int, int]
    small_font: int
    big_font: int
    box_half: int
    pad: int
    line_w: int


_FULL = _Geometry(46, 25, 20, 20, 22, 22, 24, (64, 96), 22, 26, 15, 4, 5)
_SLIM = _Geometry(26, 17, 15, 15, 17, 12, 20, (36, 62), 17, 20, 11, 3, 4)


@dataclass(frozen=True)
class TabNote:
    start: float
    end: float
    string: int                    # 0 = high e
    fret: int                      # counted from the capo
    part: str                      # "melody" | "lead"
    how: str = ""                  # "slide" | "bend" | "legato": not picked, but reached from the note ...
    from_start: float = 0.0        # ... that starts here, on the same string
    bend: int = 0                  # a bend's semitones; `fret` is then where the finger is


def strip_label(sections, t: float) -> str:
    """The label for the part at time t ("" when there is no section); before the song starts (the count-in), the
    first section's."""
    if not sections:
        return ""
    part = next((s.part for s in sections if s.start <= t < s.end), None)
    if part is None:
        part = sections[0].part if t < sections[0].start else sections[-1].part
    return "LEAD GUITAR" if part == "lead" else "SUNG MELODY"


@lru_cache(maxsize=8)
def _strip_background(size: tuple[int, int], frame_size: tuple[int, int], font_path: str,
                      panel_color: tuple[int, int, int], accent_color: tuple[int, int, int],
                      g: _Geometry = _FULL) -> Image.Image:
    """The strip's still parts: panel, top rule, string lines and names, NOW line and word."""
    w, h = size
    sx, sy = frame_size[0] / 1920, frame_size[1] / 1080
    img = Image.new("RGBA", size, (*panel_color, STRIP_ALPHA))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, max(1, round(3 * sy)) - 1], fill=(*accent_color, 255))
    name_font = load_font(font_path, max(8, round(g.name_font * sy)))
    for i, name in enumerate(STRING_NAMES):
        y = round((g.first_string_y + i * g.string_gap) * sy)
        d.line([round(_LEFT * sx), y, round(_RIGHT * sx), y], fill=(*STRING_COLOR, 255), width=max(1, round(2 * sy)))
        d.text((round((_LEFT - 26) * sx), y), name, font=name_font, fill=(*STRING_LABEL_COLOR, 255), anchor="lm")
    now_x = round(_NOW_X * sx)
    d.line([now_x, round((g.first_string_y - g.now_reach) * sy), now_x,
            round((g.first_string_y + 5 * g.string_gap + g.now_reach) * sy)],
           fill=(*accent_color, 255), width=max(2, round(4 * sy)))
    d.text((now_x, round(g.now_y * sy)), "NOW", font=load_font(font_path, max(8, round(g.now_font * sy))),
           fill=(*accent_color, 255), anchor="ms")
    return img


def draw_tab_strip(
    frame: Image.Image,
    notes: list[TabNote],
    sections,
    t: float,
    font_path: str,
    *,
    frame_size: tuple[int, int] = FRAME_SIZE,
    accent_color: tuple[int, int, int] = ACCENT_COLOR,
    panel_color: tuple[int, int, int] = (11, 18, 32),
    slim: bool = False,
) -> Image.Image:
    """The strip composited over the bottom of `frame` at song time `t`. `notes` sorted by start; `sections` only the
    ones that have notes (an empty part shows no label). `slim`: the smaller strip under the guitar neck, from
    SLIM_STRIP_TOP_FRAC down. Returns a new image; `frame` is not mutated."""
    w, h = frame_size
    g = _SLIM if slim else _FULL
    top = round(h * SLIM_STRIP_TOP_FRAC) if slim else int(h * TAB_STRIP_TOP_FRAC)
    sx, sy = w / 1920, h / 1080
    region = frame.crop((0, top, w, h)).convert("RGBA")
    region.alpha_composite(_strip_background(region.size, tuple(frame_size), font_path, tuple(panel_color),
                                             tuple(accent_color), g))
    d = ImageDraw.Draw(region)

    label = strip_label(sections, t)
    if label:
        label_font = load_font(font_path, max(8, round(g.label_font * sy)))
        first, second = label.split(" ")
        d.text((round(24 * sx), round(g.label_ys[0] * sy)), first, font=label_font, fill=LABEL_COLOR)
        d.text((round(24 * sx), round(g.label_ys[1] * sy)), second, font=label_font, fill=LABEL_COLOR)

    pps, now_x = _PX_PER_SECOND * sx, _NOW_X * sx
    left, right = _LEFT * sx, _RIGHT * sx
    seen_from = t - (now_x - left) / pps - _LONGEST_NOTE_SECONDS
    seen_to = t + (right - now_x) / pps
    starts = [n.start for n in notes]
    small = load_font(font_path, max(8, round(g.small_font * sy)))
    big = load_font(font_path, max(8, round(g.big_font * sy)))
    line_w, box_half, pad = max(2, round(g.line_w * sy)), round(g.box_half * sy), round(g.pad * sx)
    for n in notes[bisect.bisect_left(starts, seen_from):bisect.bisect_right(starts, seen_to)]:
        x0 = now_x + (n.start - t) * pps
        x1 = now_x + (n.end - t) * pps
        if x1 < left - 30 * sx or x0 > right:
            continue
        y = round((g.first_string_y + n.string * g.string_gap) * sy)
        playing, past = n.start <= t < n.end, n.end <= t
        hue = LEAD_COLOR if n.part == "lead" else accent_color
        ahead = LEAD_AHEAD_COLOR if n.part == "lead" else MELODY_AHEAD_COLOR
        colour = hue if playing else (PAST_COLOR if past else ahead)
        d.line([max(x0, left), y, min(x1, right), y], fill=colour, width=line_w)
        text = str(n.fret)
        font = big if playing else small
        tw = d.textlength(text, font=font)
        if playing:
            x0 = max(x0, left + pad)      # a held note keeps its number in view once its start has scrolled off
        if x0 < left - tw or x0 > right:
            continue
        d.rounded_rectangle([x0 - pad, y - box_half, x0 + tw + pad + 2 * sx, y + box_half], radius=max(2, round(6 * sy)),
                            fill=(hue if playing else (*panel_color, 255)), outline=colour, width=max(1, round(2 * sy)))
        d.text((x0 + sx, y), text, font=font, fill=((255, 255, 255) if playing else colour), anchor="lm")

    out = frame.copy()
    out.paste(region.convert(frame.mode), (0, top))
    return out
