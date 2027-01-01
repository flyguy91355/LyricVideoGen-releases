"""The play-along screen's chord charts (owner, 2026-12-28: the old chart of every chord was clutter, and big ones were
"massivly too big"): one small row in the top left corner -- the chord to play now, then the next three."""
import bisect

from PIL import Image, ImageDraw

from .chord_shapes import get_chord_shape
from .models import ChordTrack
from .render import ACCENT_COLOR, FRAME_SIZE, load_font

_X, _Y, _W, _H, _GAP = 40, 36, 140, 168, 14          # 1080p pixels
_STRENGTH = (1.0, 1.0, 0.9, 0.8)                     # how solid each place is
_SLIDE_SECONDS = 0.2                                 # the row moves up this long before the next chord
CARDS_BOTTOM_FRAC = (_Y + _H + 2) / 1080
_LINE, _DIM, _LIGHT, _NAME = (120, 132, 150), (71, 85, 105), (203, 213, 225), (236, 239, 244)
_SS = 3


def _ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


class ChordCards:
    def __init__(self, chord_track: ChordTrack, font_path: str, *, frame_size=FRAME_SIZE, accent_color=ACCENT_COLOR,
                 panel_color=(11, 18, 32), panel_alpha: int = 235, scale: float = 1.0, capo: int | None = None):
        """`font_path`: the face of the names and numbers. `scale` only makes the charts smaller: at 1 they fill their
        corner. `capo`: an EASY CHORD version's, written beside the charts."""
        self.events = [e for e in chord_track.events if e.end > e.start and e.label not in ("N", "X")]
        self._ends = [e.end for e in self.events]
        self.font, self.size = font_path, tuple(frame_size)
        self.k = frame_size[1] / 1080
        self.accent, self.bg, self.capo = tuple(accent_color), (*panel_color, panel_alpha), capo
        self.scale = max(0.3, min(1.0, scale))
        self.step = (_W * self.scale + _GAP) * self.k
        self._drawn: dict = {}
        self._capo = self._capo_badge() if capo else None

    def shown(self, t: float) -> list:
        """[(event, x, strength 0-1, playing now)] at song time `t`, left to right."""
        i = bisect.bisect_right(self._ends, t)
        if i >= len(self.events):
            return []
        now = self.events[i]
        slide = min(_SLIDE_SECONDS, (now.end - now.start) / 2)
        moved = _ease(1 - (now.end - t) / slide)
        out = []
        for j, event in enumerate(self.events[i:i + len(_STRENGTH) + 1]):
            place = j - moved
            if place <= -1 or place >= len(_STRENGTH):
                continue
            a = [0.0, *_STRENGTH, 0.0]
            at = int(place + 1)
            strength = a[at] + (a[at + 1] - a[at]) * (place + 1 - at)
            if strength > 0:
                out.append((event, round(_X * self.k + max(0.0, place) * self.step), strength, event.start <= t < event.end))
        return out

    def draw(self, frame: Image.Image, t: float) -> Image.Image:
        """The charts over `frame` at song time `t`. Returns a new image."""
        out = frame.copy()
        for event, x, strength, lit in self.shown(t):
            card = self._card(event.label, lit)
            if strength < 1:
                card = card.copy()
                card.putalpha(card.getchannel("A").point(lambda v, s=strength: round(v * s)))
            out.paste(card.convert(out.mode), (x, round(_Y * self.k)), card)
        if self._capo is not None:
            out.paste(self._capo.convert(out.mode), (round(_X * self.k + 4 * self.step), round(_Y * self.k)), self._capo)
        return out

    def _capo_badge(self) -> Image.Image:
        k, text = self.k * _SS, f"CAPO {self.capo}"
        font = load_font(self.font, round(26 * k))
        w, h = round(font.getlength(text) + 36 * k), round(50 * k)
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, w - 1, h - 1], round(8 * k), fill=self.bg, outline=(*self.accent, 255), width=round(2 * k))
        d.text((w / 2, h / 2), text, font=font, fill=(*_NAME, 255), anchor="mm")
        return img.resize((w // _SS, h // _SS), Image.LANCZOS)

    def _card(self, label: str, lit: bool) -> Image.Image:
        if (label, lit) not in self._drawn:
            self._drawn[label, lit] = self._draw_card(label, lit)
        return self._drawn[label, lit]

    def _draw_card(self, label: str, lit: bool) -> Image.Image:
        size = round(_W * self.scale * self.k), round(_H * self.scale * self.k)
        k = size[0] * _SS / 140                            # drawn on a 140 x 168 grid, larger, then shrunk
        img = Image.new("RGBA", (size[0] * _SS, size[1] * _SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        w = lambda v: max(1, round(v * k))                  # noqa: E731
        ink = self.accent if lit else _LIGHT
        d.rounded_rectangle([0, 0, img.width - 1, img.height - 1], w(8), fill=self.bg,
                            outline=(*(self.accent if lit else _DIM), 255), width=w(3.7 if lit else 1))
        points = 31
        while points > 12 and load_font(self.font, w(points)).getlength(label) > 124 * k:
            points -= 1
        d.text((70 * k, 23 * k), label, font=load_font(self.font, w(points)), fill=self.accent if lit else _NAME, anchor="mm")
        shape = get_chord_shape(label)
        if shape is not None:
            x0, x1, y0, y1 = 29 * k, 120.4 * k, 58 * k, 156.8 * k
            dx, dy = (x1 - x0) / 5, (y1 - y0) / 4
            for i in range(6):
                d.line([x0 + i * dx, y0, x0 + i * dx, y1], fill=_LINE, width=w(1))
            for i in range(5):
                nut = i == 0 and shape.base_fret == 1
                d.line([x0, y0 + i * dy, x1, y0 + i * dy], fill=_NAME if nut else _LINE, width=w(2.8 if nut else 1))
            if shape.base_fret > 1:
                d.text((12.5 * k, y0 + dy / 2), f"{shape.base_fret}fr", font=load_font(self.font, w(9.5)), fill=_LIGHT, anchor="mm")
            r, dot = 9 * k, ink
            for i, (fret, finger) in enumerate(zip(shape.frets, shape.fingers)):
                x = x0 + i * dx
                if fret < 0:
                    c = 3 * k
                    d.line([x - c, 50 * k - c, x + c, 50 * k + c], fill=_LIGHT, width=w(1.2))
                    d.line([x - c, 50 * k + c, x + c, 50 * k - c], fill=_LIGHT, width=w(1.2))
                elif fret == 0:
                    d.ellipse([x - 3.5 * k, 46.5 * k, x + 3.5 * k, 53.5 * k], outline=_LIGHT, width=w(1.2))
                else:
                    y = y0 + (fret - .5) * dy
                    d.ellipse([x - r, y - r, x + r, y + r], fill=dot)
                    if finger:
                        d.text((x, y), str(finger), font=load_font(self.font, w(13)), fill=(11, 18, 32), anchor="mm")
        return img.resize(size, Image.LANCZOS)
