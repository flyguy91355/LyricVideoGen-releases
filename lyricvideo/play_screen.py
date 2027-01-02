"""The play-along screen (spec 2026-12-25, part 2; owner, 2026-12-26: "With the neck"): one dark panel under the lyrics
with the guitar neck, bar and beat numbers, the chords and a tab row per part, all sliding past ONE NOW line at one speed, so
whatever is lined up on the screen is played together (owner: "line up all the now lines").

Look, after the owner asked for "more professional looking": numbers sit on the string with the line broken behind them,
strings are thin and grey, each part has one soft colour, only what is being played is lit, and what has been played fades.

A PlayScreen is built once per video and knows which rows the song has; a row never comes or goes within a song. A tab row
is just a name, a colour, its strings and its notes."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

from .bars import Bars
from .chord_shapes import get_chord_shape
from .guitar_neck import key_spots, note_names
from .key_estimate import parse_key
from .melody_tab import MAX_FRET, STRINGS
from .models import ChordTrack
from .render import ACCENT_COLOR, FRAME_SIZE, key_bpm_badge_bottom, load_font
from .tab_strip import STRING_NAMES, TabNote
from .time_signature import SongTime

_FONTS = Path(__file__).parent / "fonts"

# 1080p geometry, scaled to the frame
LEFT, RIGHT, NOW_X, PX_PER_SECOND = 190, 1890, 430, 300
_BOTTOM = 1070
_TOP_FULL, _TOP_ONE_TAB, _TOP_NO_TAB = 632, 700, 890     # the panel's top: the fewer the rows, the more of the picture shows
_NAME_X = 28
_NECK_LEFT, _NECK_RIGHT = 236, 1880
_MAX_STRING_GAP, _MAX_TAB_FONT = 35, 31.0
_TOP_BASS, _BASS_STRING_GAP, _BASS_TAB_FONT = 716, 50, 36.0     # a bass player's video: one row of four strings, so all bigger
_LONGEST_NOTE_SECONDS = 12.0

TEXT, MUTED = (236, 239, 244), (139, 147, 161)
LEAD, BASS = (244, 176, 96), (122, 201, 143)
_SS = 3                     # still parts and small shapes are drawn this much larger, then shrunk: smooth edges


def font_file(weight: str, fallback: str) -> str:
    path = _FONTS / f"Roboto-{weight}.ttf"
    return str(path) if path.is_file() else fallback


def _mix(a, b, k):
    return tuple(round(x * (1 - k) + y * k) for x, y in zip(a, b))


@dataclass(frozen=True)
class TabRow:
    name: str
    color: tuple[int, int, int]
    strings: tuple[str, ...]            # top line first
    notes: tuple[TabNote, ...]          # sorted by start
    strums: tuple = ()                  # guitar_part.Strum, sorted by start


@dataclass(frozen=True)
class Layout:
    """Where each row sits, in 1080p pixels from the frame's top; None or empty for a row the song does not have."""
    neck_y: float | None                # the neck's top string
    neck_gap: float
    beats_y: float | None               # the middle of the bar and beat numbers
    chords: tuple[float, float]
    tabs: tuple[tuple[float, float], ...]       # (top string, string gap) of each tab row
    bottom: float                       # where the NOW line ends
    strums: tuple[float, float] | None = None   # the strum pattern's arrows, right under the chords
    top: float = _TOP_FULL              # the panel's own top edge


def lay_out(show_neck: bool, show_beats: bool, string_counts: tuple[int, ...], show_strums: bool = False) -> Layout:
    """The rows from the panel's top to its bottom: the fewer there are, the bigger each is."""
    bass_only = len(string_counts) == 1 and string_counts[0] < 6 and not show_neck
    many, any_tabs = len(string_counts) + show_strums >= 3, bool(string_counts)
    top = _TOP_FULL if show_neck or len(string_counts) > 1 else _TOP_ONE_TAB if any_tabs else _TOP_NO_TAB
    if bass_only:
        top = _TOP_BASS
    y = top + 14
    neck_y, neck_gap = None, 17 if many else 20 if any_tabs else 30
    if show_neck:
        neck_y = y
        y += 5 * neck_gap + 30
    beats_y = None
    if show_beats:
        beats_y = y + 15
        y += 16
    y += 14
    chords = (y, y + (40 if many else 48 if any_tabs else 76))
    strums, y = None, chords[1]
    if show_strums:
        strums = (y + 8, y + (30 if many else 36))
        y = strums[1]
    room = _BOTTOM - y
    if not any_tabs:
        return Layout(neck_y, neck_gap, beats_y, chords, (), y + 10, strums, top)
    # each row: 1.6 gaps above it, then its strings; 0.6 of a gap after the last
    gaps = sum(n - 1 for n in string_counts) + 1.6 * len(string_counts) + 0.6
    gap = min(_BASS_STRING_GAP if bass_only else _MAX_STRING_GAP, room / gaps)
    spare = (room - gap * gaps) / (len(string_counts) + 1)
    tabs = []
    for n in string_counts:
        y += 1.6 * gap + spare
        tabs.append((y, gap))
        y += (n - 1) * gap
    return Layout(neck_y, neck_gap, beats_y, chords, tuple(tabs), min(_BOTTOM, y + 0.6 * gap), strums, top)


def solo_spans(notes: list[TabNote]) -> list[tuple[float, float]]:
    """(start, end) of each stretch where the solo's own notes really follow each other: elsewhere in a break the guitar
    row shows what the guitar strums or picks, never an empty row."""
    runs: list[list[float]] = []
    for n in sorted((n for n in notes if n.part == "lead"), key=lambda n: n.start):
        if runs and n.start - runs[-1][1] < 2.0:
            runs[-1][1] = max(runs[-1][1], n.end)
        else:
            runs.append([n.start, n.end])
    return [(a, b) for a, b in runs if b - a >= 1.5]


@lru_cache(maxsize=256)
def _shape(w: int, h: int, radius: int, color: tuple[int, int, int]) -> Image.Image:
    """A smooth-edged rounded rectangle (a circle when the radius is half of it), RGBA."""
    big = Image.new("L", (w * _SS, h * _SS), 0)
    ImageDraw.Draw(big).rounded_rectangle([0, 0, w * _SS - 1, h * _SS - 1], radius * _SS, fill=255)
    out = Image.new("RGBA", (w, h), (*color, 255))
    out.putalpha(big.resize((w, h), Image.LANCZOS))
    return out


@lru_cache(maxsize=64)
def _ring(size: int, width: int, color: tuple[int, int, int]) -> Image.Image:
    """A smooth-edged circle line, RGBA: what marks the key's root on the neck."""
    big = Image.new("L", (size * _SS, size * _SS), 0)
    ImageDraw.Draw(big).ellipse([0, 0, size * _SS - 1, size * _SS - 1], outline=255, width=width * _SS)
    out = Image.new("RGBA", (size, size), (*color, 255))
    out.putalpha(big.resize((size, size), Image.LANCZOS))
    return out


@lru_cache(maxsize=64)
def _arrow(w: int, h: int, down: bool, color: tuple[int, int, int]) -> Image.Image:
    """A thin strum arrow, RGBA."""
    W, H = w * _SS, h * _SS
    big, line, head = Image.new("L", (W, H), 0), max(_SS, round(W * .16)), round(W * .62)
    d = ImageDraw.Draw(big)
    d.line([W // 2, 0, W // 2, H - head // 2], fill=255, width=line)
    d.polygon([(0, H - head), (W - 1, H - head), (W // 2, H - 1)], fill=255)
    big = big.resize((w, h), Image.LANCZOS)
    out = Image.new("RGBA", (w, h), (*color, 255))
    out.putalpha(big if down else big.transpose(Image.FLIP_TOP_BOTTOM))
    return out


class PlayScreen:
    def __init__(
        self,
        chord_track: ChordTrack,
        tab_notes: list[TabNote],
        song_time: SongTime,
        font_path: str,
        *,
        key_label: str | None = None,
        capo: int = 0,
        lead_capo: int | None = None,
        prefer_flats: bool = True,
        show_neck: bool = True,
        show_badge: bool = True,
        frame_size: tuple[int, int] = FRAME_SIZE,
        accent_color: tuple[int, int, int] = ACCENT_COLOR,
        panel_color: tuple[int, int, int] = (11, 18, 32),
        lead_times=(),
        guitar=None,
        show_strums: bool = True,
        bass=None,
        show_guitar: bool = True,
        show_melody: bool = True,
        tuning=None,
    ):
        """`key_label`: the key on the badge when it is not the chords' own (an EASY version's original key).
        `lead_times`: the (start, end) of each solo; there the neck lights the solo's notes and not the chord.
        `guitar`: what the guitar plays through the whole song (guitar_part.GuitarPart); None: only the solos.
        `show_strums`: the strum pattern's arrows, in a song that has one (strum_pattern.py). `bass`: its line (bass_part.BassPart); a capo is no concern of its.
        `tuning`: guitar_tuning.Tuning, whose name is on the badge and whose strings are on the guitar row; the chords and
        `tab_notes` are then the fingered ones, and `capo` counts below the nut (-1: a half step down). `lead_capo`: where the lead's
        frets (`tab_notes` too) count from when only the chords are played with the capo; its row says "no capo"."""
        self.size, self.sx, self.sy = tuple(frame_size), frame_size[0] / 1920, frame_size[1] / 1080
        self.accent, self.bg = tuple(accent_color), tuple(panel_color)
        self.regular, self.medium = font_file("Regular", font_path), font_file("Medium", font_path)
        self.events = [e for e in chord_track.events if e.end > e.start]
        self.bars: Bars | None = song_time.bars
        self.lead_times = tuple(lead_times)
        self.key, self.capo = parse_key(chord_track.key), capo
        self.names = note_names(*self.key, prefer_flats) if self.key else note_names(0, "major", False)
        lead = tuple(n for n in tab_notes if n.part == "lead")
        melody = tuple(n for n in tab_notes if n.part != "lead")
        strums = ()
        self.strumming = None
        if guitar is not None:
            from .guitar_part import lay_out_guitar
            from .strum_pattern import find_strumming, with_pattern

            if show_strums:
                self.strumming = find_strumming(guitar, self.bars)
            if self.strumming is not None:                  # the guitar row strums where the arrows are, not near them
                guitar = with_pattern(guitar, self.strumming)
            lead, strums = map(tuple, lay_out_guitar(guitar, chord_track, self.bars.starts if self.bars else (), capo,
                                                     self.lead_times, lead, lead_capo))
        if not show_guitar:                                 # the arrows above still come from it
            lead, strums = (), ()
        if not show_melody:
            melody = ()
        self.lead_without_capo = lead_capo is not None and lead_capo != capo and any(
            guitar is None or not guitar.picks(n.start) for n in lead)
        rows = (("Guitar" if guitar is not None else "Lead", LEAD, lead, strums), ("Melody", self.accent, melody, ()))
        strings = tuple(tuning.string_names) if tuning is not None and tuning.down else tuple(STRING_NAMES)
        self.rows = [TabRow(name, color, strings, notes, struck)
                     for name, color, notes, struck in rows if notes or struck]
        from .bass_part import bass_line, bass_strings, place_bass

        line = bass_line(bass, chord_track, capo) if bass is not None else []
        if line:
            strings = bass_strings(line)
            names = [name for name, _open in strings]
            self.rows.append(TabRow("Bass", BASS, tuple(tuning.lowered(names) if tuning is not None else names),
                                    tuple(TabNote(n.start, n.end, s, f, "bass") for n, s, f in place_bass(line, strings))))
        self.layout = lay_out(show_neck, self.bars is not None, tuple(len(r.strings) for r in self.rows),
                              self.strumming is not None)
        self._stroke_starts = [s.time for s in self.strumming.strokes] if self.strumming else []
        self.top, self.top_frac = round(self.layout.top * self.sy), self.layout.top / 1080
        self._starts = [[n.start for n in r.notes] for r in self.rows]
        self._strum_starts = [[s.start for s in r.strums] for r in self.rows]
        self._still = self._draw_still()
        badge_key = key_label or chord_track.key
        self._badge = self._draw_badge(badge_key, chord_track.bpm, song_time.signature,
                                       tuning.label if tuning is not None else "") if show_badge else None

    # --- places and sizes

    def x_at(self, moment: float, t: float) -> int:
        """Where `moment` of the song is on the screen at song time `t`, the same in every row. Both are rounded by
        themselves, so everything on the screen moves by the same whole pixels."""
        pps = PX_PER_SECOND * self.sx
        return round(NOW_X * self.sx) + round(moment * pps) - round(t * pps)

    def _y(self, y: float) -> int:
        return round(y * self.sy) - self.top

    def _font(self, size: float, weight: str = "medium"):
        return load_font(getattr(self, weight), max(8, round(size * self.sy)))

    def _tab_font_size(self, gap: float, alone: bool = False) -> float:
        """`alone`: a row that plays one note at a time; no number stands right above another, so they may be bigger."""
        return min(_BASS_TAB_FONT if gap > _MAX_STRING_GAP else _MAX_TAB_FONT, gap * (1.6 if alone else 1.3))

    # --- still parts

    def _draw_still(self) -> Image.Image:
        """Panel, row names, the neck without a chord, string lines."""
        w, h = self.size
        img = Image.new("RGB", (w, h - self.top), self.bg)
        d = ImageDraw.Draw(img)
        L, R = round(LEFT * self.sx), round(RIGHT * self.sx)
        thin = max(1, round(self.sy))
        lay = self.layout
        hair, line = _mix(self.bg, TEXT, .11), _mix(self.bg, TEXT, .24)
        name_x = round(_NAME_X * self.sx)
        if lay.neck_y is not None:
            self._draw_neck_base(img, d, hair, line)
        c0, c1 = lay.chords
        d.text((name_x, self._y((c0 + c1) / 2)), "Chords", font=self._font(19), fill=TEXT, anchor="lm")
        if lay.strums is not None:
            d.text((name_x, self._y(sum(lay.strums) / 2)), "Strum", font=self._font(19), fill=TEXT, anchor="lm")
        for row, (y0, gap) in zip(self.rows, lay.tabs):
            tall = (len(row.strings) - 1) * gap
            bar = _shape(max(2, round(4 * self.sx)), max(4, round(tall * self.sy)), max(1, round(2 * self.sx)), row.color)
            img.paste(bar, (name_x, self._y(y0)), bar)
            d.text((round(44 * self.sx), self._y(y0 + tall / 2)), row.name, font=self._font(19), fill=TEXT, anchor="lm")
            if self.lead_without_capo and row.name in ("Guitar", "Lead"):
                d.text((round(44 * self.sx), self._y(y0 + tall / 2 + 24)), "Lead: no capo", font=self._font(15), fill=row.color, anchor="lm")
            for i, name in enumerate(row.strings):
                y = self._y(y0 + i * gap)
                d.line([L, y, R, y], fill=line, width=thin)
                d.text((L - round(26 * self.sx), y), name, font=self._font(min(24, gap * .8)),
                       fill=_mix(self.bg, TEXT, .75), anchor="mm")
        return img

    def _neck_x(self, fret: int) -> int:
        width = (_NECK_RIGHT - _NECK_LEFT) / MAX_FRET
        return round((_NECK_LEFT + (fret - .5) * width if fret else _NECK_LEFT - 18) * self.sx)

    def _neck_string_y(self, string: int) -> int:
        return self._y(self.layout.neck_y + string * self.layout.neck_gap)

    def _ring_root(self, panel: Image.Image, x: int, y: int, color) -> None:
        """Owner, 2026-12-27: the root in the other notes' colour, with a circle around it."""
        r = round((self.layout.neck_gap / 2 + 1) * self.sy)
        ring = _ring(2 * r + 1, max(1, round(1.6 * self.sy)), color)
        panel.paste(ring, (x - r, y - r), ring)

    def _draw_neck_base(self, img: Image.Image, d: ImageDraw.ImageDraw, hair, line) -> None:
        lay, thin = self.layout, max(1, round(self.sy))
        top, bottom = self._neck_string_y(0), self._neck_string_y(5)
        width = (_NECK_RIGHT - _NECK_LEFT) / MAX_FRET
        for fret in range(1, MAX_FRET + 1):
            x = round((_NECK_LEFT + fret * width) * self.sx)
            d.line([x, top, x, bottom], fill=hair, width=thin)
        nut, right = round(_NECK_LEFT * self.sx), round(_NECK_RIGHT * self.sx)
        for s in range(6):
            d.line([nut, self._neck_string_y(s), right, self._neck_string_y(s)], fill=line, width=thin)
        d.line([nut, top, nut, bottom], fill=_mix(self.bg, TEXT, .7), width=max(2, round(3 * self.sx)))
        for fret in (3, 5, 7, 9, 12, 15):
            d.text((self._neck_x(fret), bottom + round(17 * self.sy)), str(fret), font=self._font(13, "regular"), fill=MUTED,
                   anchor="mm")
        size = 12 if lay.neck_gap < 19 else 13 if lay.neck_gap < 25 else 17
        in_key = set(key_spots(*self.key)) if self.key else set()
        font, half = self._font(size), round(size * .62 * self.sy)
        for s in range(6):
            for fret in range(MAX_FRET + 1):
                if (s, fret) not in in_key and fret:
                    continue
                pc = (STRINGS[s] + fret) % 12
                x, y, name = self._neck_x(fret), self._neck_string_y(s), self.names[pc]
                reach = round(d.textlength(name, font=font) / 2 + 3 * self.sx)
                root = bool(self.key) and pc == self.key[0]
                if root:                                    # nothing but the note inside its circle
                    r = round((lay.neck_gap / 2 + 1) * self.sy)
                    d.ellipse([x - r, y - r, x + r, y + r], fill=self.bg)
                elif fret:
                    d.rectangle([x - reach, y - half, x + reach, y + half], fill=self.bg)
                shade = _mix(self.bg, TEXT, .46 if (s, fret) in in_key else .25)
                d.text((x, y), name, font=font, fill=shade, anchor="mm")
                if root:
                    self._ring_root(img, x, y, _mix(self.bg, TEXT, .6))
        if self.key:
            tonic, mode = self.key
            minor = "m" if mode == "minor" else ""
            first, second = (f"Capo {self.capo}", f"{self.names[tonic]}{minor} shapes") if self.capo else \
                (f"{self.names[tonic]} {mode}", "scale + chord")
            y = self._neck_string_y(2) - round(8 * self.sy)
            d.text((round(_NAME_X * self.sx), y), first, font=self._font(20), fill=TEXT, anchor="lm")
            d.text((round(_NAME_X * self.sx), y + round(24 * self.sy)), second, font=self._font(14, "regular"), fill=MUTED,
                   anchor="lm")

    def _draw_badge(self, key: str, bpm: float, signature: str, tuning: str = ""):
        """(picture, place) of the tuning (when it is not the ordinary one), key, tempo and time signature, upper right;
        None with nothing to say."""
        parts = [(name, value) for name, value in (("TUNING", tuning), ("KEY", key), ("TEMPO", f"{round(bpm)} BPM" if bpm else ""))
                 if value]
        if not parts and not signature:
            return None
        sy = self.sy
        small, big, stacked = self._font(12, "regular"), self._font(22), self._font(29)
        pad, gap, height = round(22 * sy), round(34 * sy), round(60 * sy)
        widths = [max(small.getlength(a), big.getlength(b)) for a, b in parts]
        top_n, _, low_n = signature.partition("/")
        sign_w = max(stacked.getlength(top_n), stacked.getlength(low_n)) if signature else 0
        blocks = [*widths, *([sign_w] if signature else [])]
        width = round(sum(blocks) + gap * (len(blocks) - 1) + 2 * pad)
        img = _shape(width, height, round(10 * sy), self.bg).copy()
        d = ImageDraw.Draw(img)
        x = pad
        for (name, value), w in zip(parts, widths):
            d.text((x, round(17 * sy)), name, font=small, fill=(*MUTED, 255), anchor="lm")
            d.text((x, round(40 * sy)), value, font=big, fill=(*TEXT, 255), anchor="lm")
            x += w + gap
        if signature:
            for n, y in ((top_n, 18), (low_n, 43)):
                d.text((x + sign_w / 2, round(y * sy)), n, font=stacked, fill=(*TEXT, 255), anchor="mm")
        return img, (round(1830 * self.sx) - width, key_bpm_badge_bottom(self.size) - height)

    # --- every frame

    def draw(self, frame: Image.Image, t: float, chord: str | None) -> Image.Image:
        """The screen over `frame` at song time `t` (below zero in the count-in); `chord` is the one to show on the
        neck. Returns a new image."""
        w, h = self.size
        panel = self._still.copy()
        if self.layout.neck_y is not None:
            self._draw_on_neck(panel, t, chord)
        L, R = round(LEFT * self.sx), round(RIGHT * self.sx)
        lane = panel.crop((L, 0, R, panel.height))          # whatever is drawn here is cut off at the lane's ends
        self._draw_lane(lane, L, t)
        panel.paste(lane, (L, 0))
        self._draw_marker(panel)
        out = frame.copy()
        out.paste(panel.convert(frame.mode), (0, self.top))
        if self._badge is not None:
            img, at = self._badge
            out.paste(img.convert("RGB").convert(frame.mode), at, img)
        return out

    def _draw_marker(self, panel: Image.Image) -> None:
        x, y, r = round(NOW_X * self.sx), self._y(self.layout.chords[0]), round(8 * self.sx)
        ImageDraw.Draw(panel).polygon([(x - r, y - round(14 * self.sy)), (x + r, y - round(14 * self.sy)),
                                       (x, y - round(3 * self.sy))], fill=TEXT)

    def _in_solo(self, t: float) -> bool:
        return any(a <= max(t, 0.0) < b for a, b in self.lead_times)

    def _draw_on_neck(self, panel: Image.Image, t: float, chord: str | None) -> None:
        d = ImageDraw.Draw(panel)
        size = 12 if self.layout.neck_gap < 19 else 13 if self.layout.neck_gap < 25 else 17
        r = round((self.layout.neck_gap / 2 + .5) * self.sy)
        if self._in_solo(t):
            lead = next((i for i, row in enumerate(self.rows) if row.color == LEAD), None)
            notes = self._near(lead, t, t) if lead is not None else []
            spots, color = [(n.string, n.fret) for n in notes if n.start <= t < n.end], LEAD
        else:
            spots, color = chord_spots(chord), self.accent
        dot = _shape(2 * r, 2 * r, r, color)
        for s, fret in spots:
            x, y = self._neck_x(max(fret, 0)), self._neck_string_y(s)
            if fret < 0:                                    # a string this chord does not play
                d.rectangle([x - r, y - r, x + r, y + r], fill=self.bg)
                d.text((x, y), "×", font=self._font(size + 4), fill=MUTED, anchor="mm")
                continue
            panel.paste(dot, (x - r, y - r), dot)
            pc = (STRINGS[s] + fret) % 12
            d.text((x, y), self.names[pc], font=self._font(size), fill=_on(color), anchor="mm")
            if self.key and pc == self.key[0]:
                self._ring_root(panel, x, y, TEXT)

    def _near(self, row: int, first: float, last: float) -> list[TabNote]:
        starts = self._starts[row]
        a, b = bisect.bisect_left(starts, first - _LONGEST_NOTE_SECONDS), bisect.bisect_right(starts, last)
        return [n for n in self.rows[row].notes[a:b] if n.end >= first]

    def _draw_lane(self, lane: Image.Image, left: int, t: float) -> None:
        d, lay = ImageDraw.Draw(lane), self.layout
        X = lambda moment: self.x_at(moment, t) - left      # noqa: E731
        now, pps = X(t), PX_PER_SECOND * self.sx
        first, last = t - now / pps, t + (lane.width - now) / pps
        top, bottom, thin = self._y(lay.chords[0]), self._y(lay.bottom), max(1, round(self.sy))
        band = round(15 * self.sx)
        soft = Image.new("RGB", (2 * band, bottom - top), TEXT)
        lane.paste(soft, (now - band, top), Image.new("L", soft.size, 16))
        if self.bars is not None:
            self._draw_bars(d, X, first, last, top, bottom, thin)
        names = self._draw_chord_blocks(lane, X, t, first, last)
        for i in range(len(self.rows)):
            self._draw_note_lengths(d, i, X, t, first, last)
        d.line([now, top - round(6 * self.sy), now, bottom], fill=TEXT, width=max(2, round(2 * self.sx)))
        for x, y, text, font, shade in names:
            d.text((x, y), text, font=font, fill=shade, anchor="lm")
        self._draw_arrows(lane, X, t, first, last)
        for i in range(len(self.rows)):
            self._draw_strums(lane, d, i, X, t, first, last)
            self._draw_joins(d, i, X, t, first, last)
            self._draw_numbers(lane, d, i, X, t, first, last, now)

    def _draw_bars(self, d, X, first, last, top, bottom, thin) -> None:
        beats, y = self.bars.beats, self._y(self.layout.beats_y)
        starts = self.bars.starts
        for i in range(bisect.bisect_left(beats, (first, 0)), bisect.bisect_right(beats, (last, 99))):
            at, place = beats[i]
            x = X(at)
            if place == 1:
                d.line([x, top, x, bottom], fill=_mix(self.bg, TEXT, .34), width=thin)
                d.text((x, y), str(bisect.bisect_right(starts, at)), font=self._font(15), fill=_mix(self.bg, TEXT, .75),
                       anchor="mm")
            else:
                d.text((x, y), str(place), font=self._font(13, "regular"), fill=_mix(self.bg, TEXT, .36), anchor="mm")

    def _draw_chord_blocks(self, lane, X, t, first, last) -> list:
        """The blocks; returns their names to draw once the NOW line is down."""
        c0, c1 = self._y(self.layout.chords[0]), self._y(self.layout.chords[1])
        tall, k, names = c1 - c0, (self.layout.chords[1] - self.layout.chords[0]) / 40, []
        edge = round(2 * self.sx)
        for e in self.events:
            if e.end <= first or e.start >= last:
                continue
            x0, x1 = X(e.start) + edge, X(e.end) - edge
            width = x1 - x0
            if width < 2:
                continue
            current, silent = e.start <= t < e.end, e.label in ("N", "X")
            fill = _mix(self.bg, self.accent, .34) if current and not silent else _mix(self.bg, TEXT, .03 if silent else .08)
            # only the part in view: a long chord is thousands of pixels wide
            a, b = max(x0, -20), min(x1, lane.width + 20)
            block = _shape(b - a, tall, min(round(6 * self.sy), (b - a) // 2), fill)
            lane.paste(block, (a, c0), block)
            mark = round(4 * self.sx)
            if x0 > -20 and width > 3 * mark and not silent:
                tick = _shape(mark, tall, max(1, mark // 2), self.accent if current else _mix(self.bg, TEXT, .4))
                lane.paste(tick, (x0, c0), tick)
            text = "N.C." if silent else e.label
            size = (30 if current else 25) * k ** .5
            left, right = x0 + round(12 * self.sx), x1 - round(6 * self.sx)
            font = self._font(size)
            while font.getlength(text) > right - left and size > 15:
                size -= 1
                font = self._font(size)
            wide = font.getlength(text)
            if wide > right - left:
                continue                                    # too short for any name: the block and the neck still show it
            # the current chord's name waits just right of NOW, until its block's end pushes it along
            x = max(left, min(X(t) + round(20 * self.sx), right - wide)) if current else left
            past = e.end <= t
            shade = TEXT if current else _mix(self.bg, TEXT, .35 if past or silent else .84)
            names.append((x, (c0 + c1) // 2, text, font, shade))
        return names

    def _draw_note_lengths(self, d, i, X, t, first, last) -> None:
        row, (y0, gap) = self.rows[i], self.layout.tabs[i]
        for n in self._near(i, first, last):
            strength = .8 if n.start <= t < n.end else .22 if n.end <= t else .55
            y = self._y(y0 + n.string * gap)
            d.line([X(n.start), y, X(n.end), y], fill=_mix(self.bg, row.color, strength), width=max(2, round(3 * self.sy)))

    def _draw_arrows(self, lane, X, t, first, last) -> None:
        """Down and up strums of the pattern; the one being played is lit until the next, 0.3 s at most."""
        if self.strumming is None:
            return
        at, (y0, y1) = self._stroke_starts, self.layout.strums
        w, h = max(5, round(15 * self.sx) | 1), max(8, round((y1 - y0) * self.sy))
        for i in range(bisect.bisect_left(at, first - .3), bisect.bisect_right(at, last + .3)):
            until = min(at[i] + .3, at[i + 1] if i + 1 < len(at) else at[i] + .3)
            shade = LEAD if at[i] <= t < until else _mix(self.bg, TEXT, .28 if until <= t else .78)
            arrow = _arrow(w, h, self.strumming.strokes[i].down, shade)
            lane.paste(arrow, (X(at[i]) - w // 2, self._y(y0)), arrow)

    def _draw_strums(self, lane, d, i, X, t, first, last) -> None:
        """A strum is its chord's frets one above the other, or a tick across the strings when it only repeats."""
        row, (y0, gap), at = self.rows[i], self.layout.tabs[i], self._strum_starts[i]
        size = self._tab_font_size(gap)
        font, half = self._font(size), round(size * .5 * self.sy)
        written_until = -10 ** 6                            # a tick never runs through a number
        for s in row.strums[bisect.bisect_left(at, first - .3):bisect.bisect_right(at, last + .3)]:
            x, lit = X(s.start), s.start <= t < s.end
            top, bottom = (self._y(y0 + string * gap) for string in s.span)
            if not s.frets:
                if x > written_until:
                    shade = row.color if lit else _mix(self.bg, row.color, .2 if s.end <= t else .5)
                    d.line([x, top - half // 2, x, bottom + half // 2], fill=shade, width=max(2, round(2 * self.sx)))
                continue
            wide = max(font.getlength(str(f)) for _s, f in s.frets)
            r = round(wide / 2 + (6 if lit else 3) * self.sx)
            written_until = x + r + round(3 * self.sx)
            if lit:
                chip = _shape(2 * r, bottom - top + 2 * half + round(4 * self.sy), max(2, round(5 * self.sy)), row.color)
                lane.paste(chip, (x - r, top - half - round(2 * self.sy)), chip)
            shade = _on(row.color) if lit else _mix(self.bg, TEXT, .36) if s.end <= t else TEXT
            if not lit:                                     # the lines broken behind all of them first: one number's
                for string, _fret in s.frets:               # background must not cut into the next number
                    y = self._y(y0 + string * gap)
                    d.rectangle([x - r, y - half, x + r, y + half], fill=self.bg)
            for string, fret in s.frets:
                d.text((x, self._y(y0 + string * gap)), str(fret), font=font, fill=shade, anchor="mm")

    def _draw_joins(self, d, i, X, t, first, last) -> None:
        """How a note not picked is reached, as printed tab shows it: a slanted line for a slide, a curve up to "full" or
        "1/2" for a bend, an arc for a hammer-on or pull-off."""
        row, (y0, gap) = self.rows[i], self.layout.tabs[i]
        thick, half = max(2, round(2.5 * self.sy)), round(self._tab_font_size(gap, row.color != LEAD) * .5 * self.sy)
        clear = round(13 * self.sx)                         # beside a number, not through it
        frets = {n.start: n.fret for n in self._near(i, first - 2, last)}
        for n in self._near(i, first, last):
            if not n.how:
                continue
            a, b, y = X(n.from_start) + clear, X(n.start), self._y(y0 + n.string * gap)
            shade = _mix(self.bg, row.color, .36) if n.end <= t else row.color
            if n.how == "bend":
                a, b, top = min(a, b - clear), b + clear, y - round(gap * .62 * self.sy)
                d.line([(a + (b - a) * k / 12, y - (y - top) * (k / 12) ** 2) for k in range(13)], fill=shade, width=thick)
                tip = round(6 * self.sx)
                d.polygon([(b - tip, top + tip), (b + tip, top + tip), (b, top - tip // 2)], fill=shade)
                font = self._font(17)
                d.text((b + tip + round(3 * self.sx), top), "full" if n.bend >= 2 else "1/2", font=font, fill=shade, anchor="lm")
                continue
            b -= clear
            if b - a < 2 * thick:                           # hardly room: a short mark between the numbers
                middle = (a + b) // 2
                a, b = middle - thick, middle + thick
            if n.how == "slide":
                lean = round(half * .55) * (1 if frets.get(n.from_start, 0) < n.fret else -1)
                d.rectangle([a, y - thick, b, y + thick], fill=self.bg)     # the slant instead of the held note's line
                d.line([a, y + lean, b, y - lean], fill=shade, width=thick + 1)
            else:
                d.arc([a - clear // 2, y - half - round(9 * self.sy), b + clear // 2, y - half + round(9 * self.sy)], 180, 360,
                      fill=shade, width=thick)

    def _draw_numbers(self, lane, d, i, X, t, first, last, now) -> None:
        row, (y0, gap) = self.rows[i], self.layout.tabs[i]
        size = self._tab_font_size(gap, row.color != LEAD)
        plain, lit, half = self._font(size), self._font(size + 2), round(size * .5 * self.sy)
        for n in self._near(i, first, last):
            x, y, text = X(n.start), self._y(y0 + n.string * gap), str(n.fret)
            if n.start <= t < n.end:
                x = max(x, now - round(24 * self.sx))       # a held note keeps its number beside NOW
                r, tall = round(lit.getlength(text) / 2 + 7 * self.sx), 2 * round(size * .64 * self.sy)
                chip = _shape(2 * r, tall, max(2, round(5 * self.sy)), row.color)
                lane.paste(chip, (x - r, y - tall // 2), chip)
                d.text((x, y), text, font=lit, fill=_on(row.color), anchor="mm")
                continue
            r = round(plain.getlength(text) / 2 + 3 * self.sx)
            if x + r < 0 or n.bend:                         # a bend is written at the fret it starts from
                continue
            d.rectangle([x - r, y - half, x + r, y + half], fill=self.bg)
            d.text((x, y), text, font=plain, fill=_mix(self.bg, TEXT, .36) if n.end <= t else TEXT, anchor="mm")


def _on(color: tuple[int, int, int]) -> tuple[int, int, int]:
    """Black or white, whichever reads better on `color`."""
    return (14, 18, 26) if color[0] * .299 + color[1] * .587 + color[2] * .114 > 135 else (255, 255, 255)


def chord_spots(chord: str | None) -> list[tuple[int, int]]:
    """(string from the high e, fret, -1 for not played) of the chord chart's fingering; [] for no chord or no fingering."""
    shape = get_chord_shape(chord) if chord and chord not in ("N", "X") else None
    if shape is None:
        return []
    frets = [f if f <= 0 or shape.base_fret == 1 else f + shape.base_fret - 1 for f in shape.frets]
    return [(len(STRINGS) - 1 - i, f) for i, f in enumerate(frets) if f <= MAX_FRET]
