"""Typed tabs ("E|--3--5--") from free sites, as further opinions on a printed one (owner, 2026-12-29: "1 published tab isnt enough and you
know that"). They seldom say when a note is played or how often a bar repeats, so they are not laid on the song: what counts is whether the
same notes come in the same order. Repeated notes are taken as one on both sides."""
from __future__ import annotations

import re

RUN = 4                                 # this many changes of note in a row, found in the other version: that place agrees
_LINE = re.compile(r"^\s*(?:[A-Ga-g][#b]?)?\s*[|:\]\[]*(?=[-|])(.*)$")
_OPEN = {6: (64, 59, 55, 50, 45, 40), 4: (43, 38, 33, 28), 5: (43, 38, 33, 28, 23)}


def _tab_line(line: str) -> str | None:
    """The part of a line that is a string with its frets, or None for words."""
    m = _LINE.match(line.expandtabs(8).rstrip())
    if not m:
        return None
    body = line.expandtabs(8).rstrip()
    marks = sum(c in "-|" for c in body)
    return body if marks >= 5 and marks >= 0.4 * len(body.strip()) else None


def systems(text: str) -> list[list[str]]:
    """Every block of four to six lines that stand together as the strings of a tab."""
    out, block = [], []
    text = re.sub("[\u2010-\u2015\u2212]", "-", text)            # a site that prints long dashes
    for line in [*text.splitlines(), ""]:
        row = _tab_line(line)
        if row is not None:
            block.append(row)
            continue
        if block and len(block) % 6 == 0:
            out += [block[i:i + 6] for i in range(0, len(block), 6)]
        elif len(block) in _OPEN:
            out.append(block)
        block = []
    return out


def read_text_tab(text: str) -> dict[str, list[list[int]]]:
    """{"guitar": its blocks, "bass": its blocks}; a block is the lowest note (MIDI) of each strike, in order."""
    out: dict[str, list[list[int]]] = {"guitar": [], "bass": []}
    for rows in systems(text):
        at: dict[int, list[int]] = {}
        for row, open_note in zip(rows, _OPEN[len(rows)]):
            label = re.match(r"\s*[A-Ga-g][#b]?\d?(?=[-|:])", row)
            for m in re.finditer(r"\d{1,2}", row):
                if label and m.start() < label.end():
                    continue
                if int(m.group()) <= 24:
                    at.setdefault(m.start(), []).append(open_note + int(m.group()))
        if at:
            out["guitar" if len(rows) == 6 else "bass"].append([min(at[x]) for x in sorted(at)])
    return out


def _changes(notes) -> list[int]:
    out: list[int] = []
    for n in notes:
        if not out or out[-1] != n % 12:
            out.append(n % 12)
    return out


def agreement(strikes: list[tuple[int, int]], blocks: list[list[int]]) -> tuple[float, set[int]]:
    """(how much of a part the other version has too, the bars of it that agree). `strikes`: (bar, lowest MIDI note), in order."""
    other = _changes(n for block in blocks for n in block)
    known = {tuple(other[i:i + RUN]) for i in range(len(other) - RUN + 1)}
    mine: list[tuple[int, int]] = []
    for bar, n in strikes:
        if not mine or mine[-1][1] != n % 12:
            mine.append((bar, n % 12))
    covered = [False] * len(mine)
    for i in range(len(mine) - RUN + 1):
        if tuple(n for _b, n in mine[i:i + RUN]) in known:
            covered[i:i + RUN] = [True] * RUN
    return (sum(covered) / len(mine) if mine else 0.0), {bar for (bar, _n), yes in zip(mine, covered) if yes}
