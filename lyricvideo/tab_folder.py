"""The published tabs the owner saved for a song: `~/PlayAlongVideoProductionTabs/<Title> - <Artist>/`, one printed PDF per instrument
(tab_pdf.py reads them). Every PDF says in words which song, artist and tuning it is, and that decides -- not its file name or folder, so a
cover printed by mistake (Clementine Duo's Don't Stop Believin', in C) is never used."""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .fetch_lyrics import artist_matches
from .tab_pdf import TabPart, TabPdfError, read_pdf
from .text_clean import normalize

TABS_ROOT = Path.home() / "PlayAlongVideoProductionTabs"
STANDARD = (64, 59, 55, 50, 45, 40)                 # the open strings, high e first
STANDARD_BASS = (43, 38, 33, 28)
_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_BASS_MOST_STRINGS = 5
LEAD_WORDS, RHYTHM_WORDS = ("lead", "solo"), ("rhythm", "rythm", "rythem", "rythym", "rhythem", "additional")


@dataclass(frozen=True)
class PdfHead:
    title: str
    artist: str
    tuning: tuple[int, ...] = ()                    # the open strings as MIDI notes, highest string first


@dataclass
class SavedPart:
    file: Path
    kind: str                                       # "bass" | "lead" | "rhythm" | "guitar" (its name doesn't say)
    tab: TabPart
    tuning: tuple[int, ...]


@dataclass
class SavedTabs:
    folder: Path | None = None
    parts: list[SavedPart] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)       # why a file was not used, in words for the owner


def title_words(title: str) -> str:
    """A title as it is compared: "Dont Stop", "Don't Stop" and "Livin' On A Prayer" however they are typed."""
    return " ".join(normalize(re.sub(r"['\u2018\u2019`]", "", title)).split())


def open_strings(names: list[str]) -> tuple[int, ...]:
    """The MIDI notes of a tuning written lowest string first ("E A E A C\u266f E"): each name's octave is the one nearest to where that string
    usually is. () for a tuning of another number of strings than a guitar's or a bass's."""
    usual = {6: STANDARD, 4: STANDARD_BASS, 5: (*STANDARD_BASS, 23)}.get(len(names))
    if usual is None:
        return ()
    out = []
    for name, near in zip(reversed(names), usual):
        pitch = _STEP[name[0].upper()] + {"#": 1, "\u266f": 1, "b": -1, "\u266d": -1}.get(name[1:2], 0)
        out.append(near + (pitch - near + 6) % 12 - 6)
    return tuple(out)


def read_head(pdf: Path) -> PdfHead | None:
    """What the top of a printed page says: the title, the artist and the tuning stand on lines of their own. None for any other PDF."""
    said = subprocess.run(["pdftotext", "-l", "1", "-layout", str(pdf), "-"], capture_output=True, text=True, timeout=60)
    return parse_head(said.stdout)


def parse_head(text: str) -> PdfHead | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    at = next((i for i, line in enumerate(lines) if re.match(r"Tuning:", line)), None)
    if at is None or at < 2:
        return None
    names = re.findall(r"[A-G][#b\u266f\u266d]?", lines[at].split(":", 1)[1])
    return PdfHead(lines[at - 2], lines[at - 1], open_strings(names))


def find_folder(title: str, artist: str, root: Path | None = None) -> Path | None:
    """The song's folder: its name is the title, then " - " and the artist."""
    root = Path(root or TABS_ROOT)
    if not title or not root.is_dir():
        return None
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        name, _, act = folder.name.rpartition(" - ")
        if name and title_words(name) == title_words(title) and artist_matches(act, artist):
            return folder
    return None


def _kind(file: Path, tab: TabPart) -> str:
    if tab.strings <= _BASS_MOST_STRINGS:
        return "bass"
    name = file.stem.lower()
    if any(w in name for w in RHYTHM_WORDS):
        return "rhythm"
    return "lead" if any(w in name for w in LEAD_WORDS) else "guitar"


def read_saved_tabs(title: str, artist: str, root: Path | None = None) -> SavedTabs:
    """Every part in the song's folder that is this song by this artist, the same part printed twice counted once."""
    out = SavedTabs(find_folder(title, artist, root))
    if out.folder is None:
        return out
    for file in sorted(out.folder.glob("*.pdf")):
        head = read_head(file)
        if head is None:
            out.skipped.append(f"{file.name}: not one instrument's printed tab")
            continue
        if title_words(head.title) != title_words(title) or not artist_matches(head.artist, artist):
            out.skipped.append(f"{file.name}: this is {head.title} by {head.artist}")
            continue
        try:
            tab = read_pdf(file)
        except TabPdfError as e:
            out.skipped.append(f"{file.name}: {e}")
            continue
        twin = next((p for p in out.parts if (p.tab.strings, p.tab.bars) == (tab.strings, tab.bars)), None)
        if twin is not None:
            out.skipped.append(f"{file.name}: the same part as {twin.file.name}")
            if twin.kind == "guitar":                           # the copy whose name says what it is
                twin.kind = _kind(file, tab)
            continue
        usual = STANDARD_BASS if tab.strings == 4 else STANDARD
        out.parts.append(SavedPart(file, _kind(file, tab), tab, head.tuning if len(head.tuning) == tab.strings else usual))
    return out
