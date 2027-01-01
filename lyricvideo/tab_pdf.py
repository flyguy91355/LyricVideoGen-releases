"""Reads a tab the owner printed to PDF (his tabs folder): every strike with its string, fret and length, bends, slides and hammer-ons.

The print is pictures of one row of bars each, always in the same type, so nothing is guessed: each digit is matched with the shapes in
tab_glyphs.json, and each bar's note lengths must add up to the bar (`Bar.sure`). Tried on 22 printed parts (2,400 bars): all but a few
add up, and Livin' on a Prayer's three parts agree with a reading by eye (2027-01-01)."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

LINE_GAP = 18.8                     # pixels between two strings
LINE_INK, DARK = 235, 128
REST_LENGTHS = {"r4": Fraction(4), "r8": Fraction(2), "r16": Fraction(1), "r32": Fraction(1, 2)}
OPEN_STRINGS = {6: (64, 59, 55, 50, 45, 40), 4: (43, 38, 33, 28)}          # highest first
FULL_BAR = Fraction(16)             # sixteenths


class TabPdfError(Exception):
    """This PDF holds no tab rows this reader knows, or it can't be opened here."""


@dataclass
class Strike:
    at: Fraction                    # sixteenths from the start of its bar
    length: Fraction
    frets: dict[int, str]           # string (0 = highest) -> "7" or "X"
    bends: dict[int, int] = field(default_factory=dict)          # string -> semitones
    how: dict[int, str] = field(default_factory=dict)            # string -> "slide" or "legato" from the note before


@dataclass
class Bar:
    strikes: list[Strike]
    length: Fraction                # what its notes and rests add up to
    sure: bool


@dataclass
class TabPart:
    strings: int
    bars: list[Bar]                 # bar 1 first, long rests written out

    def midi_bars(self, tuning: tuple[int, ...] | None = None) -> list[dict[float, list[tuple[int, int, int, int, str]]]]:
        """Each bar as {sixteenth: [(MIDI note, string, fret, semitones bent, how), ...]}, muted notes left out."""
        open_notes = tuning or OPEN_STRINGS[self.strings]
        return [{float(s.at): [(open_notes[i] + int(f) + s.bends.get(i, 0), i, int(f), s.bends.get(i, 0), s.how.get(i, ""))
                               for i, f in sorted(s.frets.items()) if f != "X"]
                 for s in bar.strikes if any(f != "X" for f in s.frets.values())} for bar in self.bars]


KINDS = {"digit": lambda n: n.isdigit() or n == "X", "rest": lambda n: n[0] == "r", "amount": lambda n: n in ("n1", "/2", "/4"),
         "letter": lambda n: n in ("H", "P")}


@lru_cache(maxsize=None)
def _glyphs(kind: str):
    """(every shape of a kind at nine small shifts, its ink, its name)"""
    known = [(name, np.array([[int(c) for c in row] for row in rows], np.float32) / 9)
             for name, rows in json.loads(Path(__file__).with_name("tab_glyphs.json").read_text(encoding="utf-8")) if KINDS[kind](name)]
    size = max(g.shape[0] for _n, g in known) + 5, max(g.shape[1] for _n, g in known) + 5
    shapes, names = [], []
    for name, g in known:
        for dy in (1, 2, 3):
            for dx in (1, 2, 3):
                canvas = np.zeros(size, np.float32)
                canvas[dy:dy + g.shape[0], dx:dx + g.shape[1]] = g
                shapes.append(canvas)
                names.append(name)
    shapes = np.array(shapes)
    return shapes, shapes.sum((1, 2)), names


_KNOWN: dict[bytes, str] = {}


def _name(ink: np.ndarray, kind: str) -> str:
    """What a shape is: the nearest one of a kind, "" when none is near."""
    h, w = ink.shape
    key = kind.encode() + bytes((h, w)) + (ink * 15).round().astype("uint8").tobytes() if h < 256 and w < 256 else b""
    if key not in _KNOWN:
        shapes, sums, names = _glyphs(kind)
        if h + 2 > shapes.shape[1] or w + 2 > shapes.shape[2]:
            return ""
        canvas = np.zeros(shapes.shape[1:], np.float32)
        canvas[2:2 + h, 2:2 + w] = ink
        far = np.abs(shapes - canvas).sum((1, 2)) / np.maximum(sums, canvas.sum())
        i = int(far.argmin())
        _KNOWN[key] = names[i] if far[i] < 0.35 else ""
    return _KNOWN[key]


def _runs(flags) -> list[tuple[int, int]]:
    edge = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(flags, np.int8), [0]))))
    return list(zip(edge[::2].tolist(), edge[1::2].tolist()))


def _string_lines(a: np.ndarray) -> list[float]:
    """The height of each string line, highest first: 4 or 6 evenly spaced lines right across. [] when there are none."""
    inked = (a < LINE_INK).any(0)
    if not inked.any():
        return []
    share, groups = (a < LINE_INK).sum(1) / (np.flatnonzero(inked).max() + 1), []
    for i in np.flatnonzero(share > 0.6):
        if groups and i - groups[-1][-1] <= 2:
            groups[-1].append(i)
        else:
            groups.append([i])
    lines = [float(np.average(g, weights=255.01 - a[g].mean(1))) for g in groups]
    for n in (6, 4):
        for first in lines:
            got = [min(lines, key=lambda y: abs(y - (first + k * LINE_GAP))) for k in range(n)]
            if all(abs(y - (first + k * LINE_GAP)) <= 1.6 for k, y in enumerate(got)):
                return got
    return []


def _without_lines(a: np.ndarray, lines: list[float]) -> np.ndarray:
    """The row without its string lines. A digit's own strokes are shorter than a line, which stops on either side of a number."""
    out, width = a.copy(), np.flatnonzero((a < LINE_INK).any(0)).max() + 1
    for y in lines:
        rows = [q for q in range(max(0, round(y) - 2), min(a.shape[0], round(y) + 3)) if (a[q] < LINE_INK).sum() / width > 0.5]
        if not rows:
            continue
        above, below = max(0, rows[0] - 1), min(a.shape[0] - 1, rows[-1] + 1)
        crossed = (a[above] < 150) | (a[below] < 150)
        for q in rows:
            for i, j in _runs(a[q] < LINE_INK):
                if j - i >= 12:
                    out[q, i:j] = np.where(crossed[i:j], a[q, i:j], 255)
    return out


@dataclass
class _Shape:
    x0: int
    x1: int
    y0: int
    y1: int
    ink: np.ndarray

    w = property(lambda s: s.x1 - s.x0)
    h = property(lambda s: s.y1 - s.y0)
    cx = property(lambda s: (s.x0 + s.x1) / 2)
    cy = property(lambda s: (s.y0 + s.y1) / 2)
    filled = property(lambda s: float((s.ink > 0.5).mean()))


def _shapes(a: np.ndarray) -> list[_Shape]:
    from scipy import ndimage

    joined = np.ones((3, 3))
    labels, _n = ndimage.label(a < DARK, joined)
    ink = (255 - a) / 255
    return [_Shape(s[1].start, s[1].stop, s[0].start, s[0].stop, ink[s] * ndimage.binary_dilation(labels[s] == k, joined))
            for k, s in enumerate(ndimage.find_objects(labels), 1)]


@dataclass
class _Number:
    x0: int
    x1: int
    string: int
    fret: str
    ringing: bool = False           # in brackets: the note before, still sounding
    bend: int = 0
    how: str = ""

    cx = property(lambda s: (s.x0 + s.x1) / 2)


@dataclass
class _Event:
    x: float
    length: Fraction
    numbers: list[_Number] = field(default_factory=list)


class _Row:
    """One printed row of bars."""

    def __init__(self, a: np.ndarray, lines: list[float]):
        self.a, self.lines, self.clean = a, lines, _without_lines(a, lines)
        self.top, self.bottom = round(lines[0]), round(lines[-1])
        self.height, self.width = a.shape
        self.shapes = _shapes(self.clean)
        self.numbers = self._numbers()
        self.bends, self.letters = self._bends(), self._letters()
        self.events = sorted(self._stems() + self._rests(), key=lambda e: e.x)
        self._tuplets()
        self.loose = self._give_numbers()

    def in_staff(self, s: _Shape) -> bool:
        return self.top - 10 < s.cy < self.bottom + 10

    def _numbers(self) -> list[_Number]:
        digits = []
        for s in self.shapes:
            if self.in_staff(s) and 11 <= s.h <= 17 and 4 <= s.w <= 13:
                string = min(range(len(self.lines)), key=lambda i: abs(self.lines[i] - s.cy))
                name = _name(s.ink, "digit") if abs(self.lines[string] - s.cy) <= 3 else ""
                if name:
                    digits.append(_Number(s.x0, s.x1, string, name))
        out: list[_Number] = []
        for d in sorted(digits, key=lambda d: d.x0):
            before = next((n for n in out if n.string == d.string and -1 <= d.x0 - n.x1 <= 6 and len(n.fret) == 1), None)
            if before and "X" not in (before.fret, d.fret):
                before.x1, before.fret = d.x1, before.fret + d.fret
            else:
                out.append(d)
        for n in out:
            y = round(self.lines[n.string])

            def side(x0, x1):                           # a bracket, not a bar line, which goes on to the next string
                part = self.clean[max(0, y - 13):y + 14, max(0, x0):x1] < 140
                return any((part[9:18].mean(0) > 0.6) & ~(part.mean(0) > 0.9))
            # a slide drawn from the bracketed number pushes the second bracket away
            n.ringing = side(n.x0 - 9, n.x0 - 1) and side(n.x1 + 1, min(self.width, n.x1 + 32))
        return out

    def _stems(self) -> list[_Event]:
        a, bottom = self.a, self.bottom
        under = a[bottom + 13:min(self.height, bottom + 50)] < 170
        found: list[tuple[int, bool]] = []
        if under.shape[0] >= 30:
            low, high = under[21:34].mean(0) > 0.9, under[1:16].mean(0) > 0.9
            for x in np.flatnonzero(low):
                if found and x - found[-1][0] <= 2:
                    continue
                if not high[x] and not any(abs(s.x0 - x) <= 1 and s.w <= 2 and 15 <= s.h <= 20 and abs(s.y0 - bottom - 32) <= 4
                                           for s in self.shapes):
                    continue                            # a lyric's letter, not a half note's short stem
                found.append((int(x), bool(high[x])))
        return [_Event(float(x), self._length(x, tall)) for x, tall in found]

    def _length(self, x: int, tall: bool) -> Fraction:
        a, bottom, end = self.a, self.bottom, min(self.height, self.bottom + 54)
        flag = next((s for s in self.shapes if -2 <= s.x0 - x <= 1 and 11 <= s.w <= 19 and 24 <= s.h <= 44), None) if tall else None
        if not tall:
            length = Fraction(8)
        elif flag:
            length = Fraction(1 if (self.clean[flag.y0:flag.y1, flag.x0:flag.x1] < 150).sum() >= 200 else 2)
        else:
            def beams(c):
                return {round(i / 2) for i, j in _runs(a[bottom + 13:end, c] < DARK) if 3 <= j - i <= 6} if 0 <= c < self.width else set()
            length = Fraction(4) / 2 ** max(len(beams(x - 4) & beams(x - 7)), len(beams(x + 4) & beams(x + 7)))
        dotted = any(4 <= s.h <= 6 and 4 <= s.w <= 6 and 4 <= s.x0 - x <= (25 if flag else 17) and bottom + 13 < s.y0 < bottom + 52
                     for s in self.shapes)
        return length * Fraction(3, 2) if dotted else length

    def _rests(self) -> list[_Event]:
        dots = sorted(s.x0 for s in self.shapes if self.in_staff(s) and 3 <= s.h <= 7 and 3 <= s.w <= 7 and s.filled > 0.5)
        out = []
        for s in self.shapes:
            if not self.in_staff(s):
                continue
            length = None
            if 18 <= s.h <= 50 and 8 <= s.w <= 22:
                length = REST_LENGTHS.get(_name(s.ink, "rest"))
            elif 5 <= s.h <= 8 and 14 <= s.w <= 19 and s.filled > 0.85:       # hanging from a line: the whole bar; lying on one: half
                hangs = min(abs(y - s.y0) for y in self.lines) < min(abs(y - s.y1) for y in self.lines)
                length = FULL_BAR if hangs else Fraction(8)
            if length is None:
                continue
            n = sum(1 <= x - s.x1 <= 16 for x in dots)
            out.append(_Event(s.cx, length * {0: Fraction(1), 1: Fraction(3, 2)}.get(n, Fraction(7, 4))))
        return out

    def _tuplets(self) -> None:
        """Notes over a bracket with a number in it share the time of fewer."""
        for number in self.shapes:
            if not (12 <= number.h <= 17 and 5 <= number.w <= 13 and 52 <= number.y0 - self.bottom <= 70):
                continue
            ends = self._bracket(number)
            if ends is None:
                continue
            inside = [e for e in self.events if ends[0] - 4 <= e.x <= ends[1] + 4]
            if len(inside) < 2 or abs(number.cx - sum(ends) / 2) > 5 or abs(inside[0].x - ends[0]) > 8 or abs(inside[-1].x - ends[1]) > 8:
                continue                                # a word between two hyphens of the lyrics
            even = len({e.length for e in inside}) == 1 and len(inside) in (5, 7)
            for e in inside:
                e.length *= Fraction(4, len(inside)) if even else Fraction(2, 3)

    def _bracket(self, number: _Shape) -> tuple[int, int] | None:
        """Where the bracket around a number starts and ends: a thin line on either side of it, turned up at its far end."""
        for y in range(round(number.cy) - 3, min(self.height, round(number.cy) + 4)):
            lines = _runs(self.a[y] < LINE_INK)
            left = next((r for r in lines if 0 <= number.x0 - r[1] <= 12 and r[1] - r[0] >= 8), None)
            right = next((r for r in lines if 0 <= r[0] - number.x1 <= 12 and r[1] - r[0] >= 8), None)
            if left and right:
                def turned_up(x0, x1):
                    return (self.a[max(0, y - 9):y, max(0, x0):x1] < 200).sum(0).max(initial=0) >= 7
                if turned_up(left[0] - 1, left[0] + 3) and turned_up(right[1] - 3, right[1] + 1):
                    return left[0], right[1]
        return None

    def _give_numbers(self) -> list[_Number]:
        """Each number to the stem under it; the numbers with no stem (whole notes, grace notes) come back."""
        stems, loose = [e for e in self.events], []
        for n in self.numbers:
            e = min(stems, key=lambda e: abs(e.x - n.cx), default=None)
            if e is not None and abs(e.x - n.cx) <= 6:
                e.numbers.append(n)
            else:
                loose.append(n)
        return loose

    def _bends(self) -> list[tuple[float, int | None]]:
        """(x of each bend's arrowhead, semitones; None: none printed, the bend before is held)"""
        y = self.top - 31
        if y < 2:
            return []
        shafts = [s for s in self.shapes if -40 <= s.y0 - self.top <= -35 and s.h >= 20]
        heads = [(i + j) / 2 for i, j in _runs(self.a[y] < DARK) if 5 <= j - i <= 11
                 and sum(v - u for u, v in _runs(self.a[y - 4, i:j] < DARK)) < j - i - 1
                 and any(s.x0 <= i + 2 and j - 2 <= s.x1 for s in shafts)]
        marks = [(s, _name(s.ink, "amount")) for s in self.shapes if -58 <= s.y0 - self.top <= -38 and 6 <= s.h <= 15 and 5 <= s.w <= 9]
        out = []
        for x in heads:
            near = [(s, m) for s, m in marks if m and abs(s.cx - x) <= 14]
            whole = any(m == "n1" and s.h >= 12 for s, m in near)
            half = any(m == "/2" for _s, m in near)
            quarter = any(m == "/4" for _s, m in near)
            out.append((x, 2 * whole + half if whole or half else 0 if quarter else None))
        return out

    def _letters(self) -> list[float]:
        """Where an H or P stands alone over the strings: between the two notes one pick stroke sounds."""
        high = [s for s in self.shapes if -45 <= s.y0 - self.top <= self.bottom - self.top and 12 <= s.h <= 15 and 10 <= s.w <= 17]
        return [s.cx for s in high if _name(s.ink, "letter")
                and not any(o is not s and 8 <= o.h and abs(o.cy - s.cy) < 5 and min(abs(o.x0 - s.x1), abs(s.x0 - o.x1)) <= 4
                            for o in self.shapes)]

    def marks(self, before: list[_Number]) -> None:
        """Bends, slides and hammer-ons onto the notes they belong to. `before`: the notes of the row before."""
        struck = before + sorted((n for n in self.numbers if not n.ringing and n.fret != "X"), key=lambda n: n.cx)
        amount = 0
        for x, semitones in self.bends:
            amount = semitones if semitones is not None else amount
            at = [n for n in struck if n in self.numbers and abs(n.cx - x) <= 7]
            note = at[0] if at else next((n for n in reversed(struck) if n not in self.numbers or n.cx < x), None)
            if note is not None and not note.bend:
                note.bend = amount
        mine = [n for n in struck if n in self.numbers]
        for string in range(len(self.lines)):
            row = [n for n in mine if n.string == string]
            for one, two in zip(row, row[1:]):
                y = self.lines[string]
                if any(s.x0 >= one.x1 - 2 and s.x1 <= two.x0 + 2 and 8 <= s.w and 4 <= s.h <= 16 and s.w >= 0.5 * (two.x0 - one.x1)
                       and abs(s.cy - y) <= 5 and s.filled < 0.45 for s in self.shapes):
                    two.how = "slide"
                elif any(one.cx < x < two.cx for x in self.letters) and two.cx - one.cx < 90 \
                        and not any(one.cx + 7 < n.cx < two.cx - 7 for n in mine):
                    two.how = "legato"


def read_row(a: np.ndarray) -> _Row | None:
    lines = _string_lines(a)
    return _Row(a, lines) if lines else None


def _row_bars(row: _Row) -> list[tuple[list[_Event], Fraction, int]]:
    """(events, what they add up to, how many bars it stands for) of each bar of the row"""
    a, edges = row.a, []
    for x in np.flatnonzero((a[row.top:row.bottom + 1] < 140).mean(0) > 0.97):
        if not edges or x - edges[-1][-1] > 8:
            edges.append([x])
        else:
            edges[-1].append(x)
    out = []
    for left, right in zip(edges, edges[1:]):
        x0, x1 = left[-1], right[0]
        events = [e for e in row.events if left[0] <= e.x < x1]
        loose = [n for n in row.loose if x0 < n.cx < x1]
        total = sum((e.length for e in events), Fraction(0))
        if loose and total < FULL_BAR and max(n.cx for n in loose) - min(n.cx for n in loose) <= 6:
            events = sorted(events + [_Event(loose[0].cx, FULL_BAR - total, loose)], key=lambda e: e.x)      # a whole note has no stem
            total = FULL_BAR
        block = next((s for s in row.shapes if x0 < s.cx < x1 and s.w > 60 and 20 <= s.h <= 30 and s.filled > 0.3 and row.in_staff(s)), None)
        out.append((events, total, _rest_count(row, block) if block is not None and not events else 1))
    return out


def _rest_count(row: _Row, block: _Shape) -> int:
    """The number over the middle of a long rest."""
    big = sorted((s for s in row.shapes if abs(s.cx - block.cx) < 30 and 20 <= s.h <= 28 and 8 <= s.w <= 26 and s.y1 <= row.top + 4), key=lambda s: s.x0)
    digits = "".join(_big_digit(s.ink) for s in big)
    if not digits.isdigit():
        raise TabPdfError("the number over a long rest could not be read")
    return int(digits)


@lru_cache(maxsize=1)
def _big_digits():
    return [(name, np.array([[int(c) for c in row] for row in rows], np.float32) / 9)
            for name, rows in json.loads(Path(__file__).with_name("tab_glyphs_big.json").read_text(encoding="utf-8"))]


def _big_digit(ink: np.ndarray) -> str:
    small = np.asarray(Image.fromarray((np.clip(ink, 0, 1) * 255).astype("uint8")).resize((12, 16)), np.float32) / 255
    far = [(float(np.abs(small - rows).sum() / max(1.0, small.sum())), name) for name, rows in _big_digits()]
    return min(far)[1] if far and min(far)[0] < 0.45 else "?"


def read_part(rows: list[np.ndarray]) -> TabPart:
    """A printed part from its rows, top to bottom. Raises TabPdfError when none of them is a tab row."""
    bars, strings, struck = [], 0, []
    for a in rows:
        row = read_row(a)
        if row is None:
            continue
        strings = strings or len(row.lines)
        row.marks(struck)
        struck = [n for n in sorted(row.numbers, key=lambda n: n.cx) if not n.ringing and n.fret != "X"][-1:] or struck
        bars += [(events, total) for events, total, count in _row_bars(row) for _ in range(count)]
    if not bars:
        raise TabPdfError("no tab lines in it (printed with an instrument whose part has no tab?)")
    out = []
    for events, total in bars:                          # made last: a bend's arrow can stand in the row after its note
        strikes, at = [], Fraction(0)
        for e in events:
            played = {n.string: n for n in e.numbers if not n.ringing}
            if played:
                strikes.append(Strike(at, e.length, {i: n.fret for i, n in played.items()}, {i: n.bend for i, n in played.items() if n.bend},
                                      {i: n.how for i, n in played.items() if n.how}))
            at += e.length
        out.append(Bar(strikes, total or FULL_BAR, total in (0, FULL_BAR)))
    return TabPart(strings, out)


def pdf_rows(pdf: Path) -> list[np.ndarray]:
    """The pictures in a PDF, in order, as grey levels."""
    tool = shutil.which("pdfimages")
    if tool is None:
        raise TabPdfError("the pdfimages program is not installed (package poppler-utils)")
    with tempfile.TemporaryDirectory() as folder:
        try:
            subprocess.run([tool, "-png", str(pdf), f"{folder}/r"], check=True, capture_output=True, timeout=120)
        except (subprocess.SubprocessError, OSError) as e:
            raise TabPdfError(f"{Path(pdf).name} could not be opened ({type(e).__name__})") from None
        return [np.array(Image.open(f).convert("L"), np.float32) for f in sorted(Path(folder).iterdir())]


def read_pdf(pdf: Path) -> TabPart:
    """One printed instrument. Raises TabPdfError, whose text says why."""
    return read_part(pdf_rows(pdf))
