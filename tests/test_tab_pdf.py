"""The reader of printed tabs, on rows drawn here with its own shapes (no published tab is kept in the project)."""
import json
from pathlib import Path

import numpy as np
import pytest

from lyricvideo import tab_pdf
from lyricvideo.tab_pdf import TabPdfError, read_part

SHAPES = {}
for _name, _rows in json.loads(Path(tab_pdf.__file__).with_name("tab_glyphs.json").read_text()):
    SHAPES.setdefault(_name, np.array([[int(c) for c in r] for r in _rows]) / 9)
BIG = {n: np.array([[int(c) for c in r] for r in rows]) / 9
       for n, rows in json.loads(Path(tab_pdf.__file__).with_name("tab_glyphs_big.json").read_text())}


class Page:
    def __init__(self, strings=6, top=80, bar_lines=(2, 400, 798)):
        self.a, self.top = np.full((top + 19 * (strings - 1) + 110, 800), 255.0, np.float32), top
        self.y = [round(top + i * 18.8) for i in range(strings)]
        self.bottom = self.y[-1]
        for y in self.y:
            self.a[y, 2:800] = 90
        for x in bar_lines:
            self.a[top:self.bottom + 1, x] = 0

    def put(self, g, x, y):
        h, w = g.shape
        part = self.a[y:y + h, x:x + w]
        part[:] = np.minimum(part, 255 - g * 255)

    def number(self, x, string, text, bracket=False):
        """`text` centered on x, the line stopping on either side of it"""
        width = sum(SHAPES[c].shape[1] for c in text) + 3 * (len(text) - 1)
        x0, y = x - width // 2, self.y[string]
        self.a[y - 1:y + 2, x0 - 3:x0 + width + 3] = 255
        at = x0
        for c in text:
            self.put(SHAPES[c], at, y - SHAPES[c].shape[0] // 2)
            at += SHAPES[c].shape[1] + 3
        if bracket:
            self.a[y - 7:y + 8, [x0 - 5, x0 + width + 4]] = 0

    def stem(self, x, short=False, dot=False):
        self.a[self.bottom + (32 if short else 12):self.bottom + 50, x] = 0
        if dot:
            self.a[self.bottom + 38:self.bottom + 43, x + 9:x + 14] = 0

    def beam(self, x0, x1, level=0):
        self.a[self.bottom + 46 - 9 * level:self.bottom + 50 - 9 * level, x0:x1 + 1] = 0

    def quarters(self, x0, string=0, fret="5"):
        for x in range(x0, x0 + 320, 80):
            self.number(x, string, fret)
            self.stem(x)


def _midi(part):
    return [{at: [n[0] for n in notes] for at, notes in bar.items()} for bar in part.midi_bars()]


def test_numbers_strings_and_lengths_are_read():
    p = Page()
    for i, (string, fret) in enumerate(((0, "15"), (1, "8"), (2, "3"), (5, "0"), (4, "12"), (3, "9"), (0, "7"), (0, "6"))):
        p.number(40 + 42 * i, string, fret)
        p.stem(40 + 42 * i)
    p.beam(40, 166)
    p.beam(208, 334)
    p.number(440, 1, "10")
    p.stem(440, short=True, dot=True)
    p.number(700, 1, "X")
    p.stem(700)
    part = read_part([p.a])
    assert part.strings == 6 and [b.sure for b in part.bars] == [True, True]
    assert _midi(part) == [{0: [79], 2: [67], 4: [58], 6: [40], 8: [57], 10: [59], 12: [71], 14: [70]}, {0: [69]}]
    assert part.bars[1].strikes[1].frets == {1: "X"} and part.bars[1].strikes[1].at == 12


def test_a_bass_part_has_four_strings_and_chords_share_a_stem():
    p = Page(strings=4)
    p.quarters(40, 3, "3")
    p.quarters(440, 2, "0")
    p.number(440, 0, "5")
    assert _midi(read_part([p.a])) == [{0: [31], 4: [31], 8: [31], 12: [31]}, {0: [48, 33], 4: [33], 8: [33], 12: [33]}]


@pytest.mark.parametrize("shade", (0, 190))                       # the line is fainter on some rows
def test_three_notes_under_a_bracket_share_the_time_of_two(shade):
    p = Page()
    p.quarters(440)
    for x in (40, 80, 120, 200, 280):
        p.number(x, 0, "5")
        p.stem(x)
    y = p.bottom + 65
    p.a[y, 40:71] = p.a[y, 89:121] = shade
    p.a[y - 9:y, [40, 120]] = 0
    p.put(SHAPES["3"], 75, y - 7)
    first = read_part([p.a]).bars[0]
    assert first.sure and [round(float(s.at), 2) for s in first.strikes] == [0, 2.67, 5.33, 8, 12]


def test_a_note_in_brackets_is_still_ringing_not_played_again():
    p = Page()
    p.quarters(40)
    p.number(440, 0, "5", bracket=True)
    p.stem(440)
    for x in (520, 600, 680):
        p.number(x, 0, "7")
        p.stem(x)
    assert list(_midi(read_part([p.a]))[1]) == [4, 8, 12]


def test_a_note_next_to_a_bar_line_is_not_in_brackets():
    p = Page(bar_lines=(2, 300, 798))
    for i, x in enumerate((40, 110, 180, 281)):
        p.number(x, 0, "5")
        p.stem(x)
    p.quarters(340)
    assert list(_midi(read_part([p.a]))[0]) == [0, 4, 8, 12]


def test_a_long_rest_stands_for_the_bars_it_counts():
    p = Page()
    y = (p.top + p.bottom) // 2
    p.a[y - 4:y + 5, 60:340] = 0
    p.a[y - 12:y + 13, [60, 61, 338, 339]] = 0
    from PIL import Image
    for x, digit in ((178, "1"), (198, "3")):
        big = np.asarray(Image.fromarray((BIG[digit] * 255).astype("uint8")).resize((17, 24))) / 255
        p.put(big, x, p.top - 30)
    p.quarters(440)
    bars = _midi(read_part([p.a]))
    assert len(bars) == 14 and bars[:13] == [{}] * 13 and bars[13][0] == [69]


def test_a_bar_that_does_not_add_up_is_not_sure():
    p = Page()
    p.quarters(40)
    p.number(440, 0, "5")
    p.stem(440)
    assert [b.sure for b in read_part([p.a]).bars] == [True, False]


def test_a_bend_belongs_to_the_note_its_arrow_starts_at():
    p = Page()
    p.quarters(40, 1, "15")
    p.a[p.top - 37:p.y[1] - 9, 120] = 0                       # over the second note, its arrowhead at the top
    for i in range(10):
        p.a[p.top - 37 + i, 120 - i // 2:121 + i // 2] = 0
    p.put(SHAPES["n1"], 117, p.top - 53)
    p.quarters(440)
    notes = [n for at, notes in read_part([p.a]).midi_bars()[0].items() for n in notes]
    assert [(midi, fret, bent) for midi, _s, fret, bent, _h in notes] == [(74, 15, 0), (76, 15, 2), (74, 15, 0), (74, 15, 0)]


def test_a_page_without_tab_says_so():
    with pytest.raises(TabPdfError, match="no tab lines"):
        read_part([np.full((100, 800), 255.0, np.float32)])


def test_without_the_pdf_program_it_says_what_to_install(monkeypatch, tmp_path):
    monkeypatch.setattr(tab_pdf.shutil, "which", lambda name: None)
    with pytest.raises(TabPdfError, match="poppler-utils"):
        tab_pdf.read_pdf(tmp_path / "a.pdf")
