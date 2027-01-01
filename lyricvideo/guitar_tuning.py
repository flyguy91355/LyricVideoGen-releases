"""How the song's guitar is tuned (owner, 2026-12-29: "if guitar is not standard tuning, that must be know in the video").

A tuning is not heard but looked up: two websites the search really returned must state it, and no fewer than say standard.
A guitar with every string lowered alike is shown as it is played: its string names, and the chord names and frets fingered
on it. Another tuning (drop D, open G) is named, while the screen stays playable in the ordinary one.

It is said as published tabs say it, "Tune down ½ step" (owner, 2026-12-29), never in cents, though a record can also be off
concert pitch (in_tune.py): Red House runs 55 cents above its half step down. Only the description says that."""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .models import ChordTrack, atomic_write_text, original_song_dir

log = logging.getLogger("playalongvideoproduction")

FILE, VERSION = "guitar_tuning.json", 1
MODEL = "claude-haiku-5-5"
TWO_SITES = 2
FEW_CENTS = 20                      # nearer than this nobody hears a clash
_OPEN = (4, 9, 2, 7, 11, 4)         # E A D G B E
_LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")        # the screen's font has no flat sign
_STEPS = {1: "½ step", 2: "1 step", 3: "1½ steps", 4: "2 steps", 5: "2½ steps"}


@dataclass(frozen=True)
class Tuning:
    offsets: tuple[int, ...] = (0,) * 6     # each string against standard, low to high, in half steps
    shift: int = 0                          # how much higher the fingered chords are named than the app names them
    cents: int = 0                          # how far the record lies from this tuning

    @property
    def down(self) -> int:
        """How far the whole guitar is lowered; 0 for a tuning no even lowering explains."""
        d = -self.offsets[-1]
        return d if d > 0 and all(o == -d for o in self.offsets[1:]) else 0

    @property
    def label(self) -> str:
        """What the video says; "" for a guitar in standard tuning."""
        name = ""
        if any(self.offsets):
            names = [_NAMES[(o + p) % 12] for o, p in zip(self.offsets, _OPEN)]
            if len(set(self.offsets)) == 1:
                name = f"Tune down {_STEPS[self.down]}"
            elif len(set(self.offsets[1:])) == 1 and self.offsets[0] == self.offsets[1] - 2:
                name = f"Record: Drop {names[0]}"
            else:
                name = "Record: " + " ".join(names)
        return name

    @property
    def description_note(self) -> str:
        """For the video's description, only when the record itself lies off the tuning; the video never says it."""
        if abs(self.cents) < FEW_CENTS:
            return ""
        above = self.cents > 0
        start = f"Tuning: tune down {_STEPS[self.down]}. " if self.down else ""
        return (f"{start}This recording sits a little {'higher' if above else 'lower'} than {'that' if start else 'normal pitch'}, "
                f"so {'bring every string up' if above else 'ease every string down'} slightly until you match it.")

    @property
    def string_names(self) -> list[str]:
        """Top line first, as the tab rows want them."""
        names = [_NAMES[(p - self.down) % 12] for p in reversed(_OPEN)]
        return [names[0].lower(), *names[1:]]

    def lowered(self, strings: list[str]) -> list[str]:
        """The names of another instrument's strings (a bass), tuned down with this guitar."""
        return [_NAMES[(_note(s) - self.down) % 12] for s in strings] if self.down else list(strings)

    def played(self, track: ChordTrack) -> ChordTrack:
        """The chords as this guitar fingers them."""
        from .chord_theory import key_name, transpose_chord_track
        from .key_estimate import parse_key

        key = parse_key(track.key)
        if not self.shift or key is None:
            return track
        return transpose_chord_track(track, -self.shift, key_name((key[0] + self.shift) % 12, key[1]))

    def in_standard(self) -> "Tuning":
        """For the versions whose chords stay in the song's own names (EASY CHORD, bass): what is still to tune down there.
        Red House is named in B, as it is fingered, so those versions tune down like the guitar."""
        left = self.down - self.shift
        return Tuning((-left,) * 6, 0, self.cents) if left > 0 else Tuning(cents=self.cents - left * 100)


STANDARD = Tuning()


def _note(name: str) -> int | None:
    found = re.fullmatch(r"([A-Ga-g])([#♯b♭]?)", name)
    return (_LETTERS[found[1].upper()] + {"": 0, "#": 1, "♯": 1, "b": -1, "♭": -1}[found[2]]) % 12 if found else None


def read_tuning(text: str) -> tuple[int, ...] | None:
    """"Eb Ab Db Gb Bb Eb" (low to high), or in a page's own words "Eb standard", "1/2 step down", "drop D" -> half steps from
    standard, a string never more than five up or six down. None when it names no tuning."""
    text = str(text).replace("♭", "b").replace("♯", "#")
    six = re.search(r"(?<![A-Za-z#])(?:[A-G][#b]?[\s,\-]*){6}(?![A-Za-z#])", text)
    if six:
        notes = [_note(n) for n in re.findall(r"[A-G][#b]?", six[0])]
        return tuple((n - p + 6) % 12 - 6 for n, p in zip(notes, _OPEN))
    said = re.sub(r"\b([a-g])[\s\-]*flat\b", r"\1b", text.lower())
    if re.search(r"\bdrop(ped)?[\s\-]*d\b", said):
        return (-2, 0, 0, 0, 0, 0)
    if re.search(r"(1/2|½|half)[\s\-]*(a[\s\-]*)?step|semitone|\beb\b|\bd#", said):
        return (-1,) * 6
    if re.search(r"\b(whole|full|1|one)[\s\-]*step|\bd[\s\-]*standard", said):
        return (-2,) * 6
    return (0,) * 6 if "standard" in said else None


def decide(pages, app_key: str, cents: float) -> Tuning:
    """`pages`: (web address, tuning low to high, tonic of the key its chords are fingered in). `app_key`: the song's key
    as the app has it; `cents`: how far the record is from concert pitch."""
    from .key_estimate import parse_key
    from .published_chords import website

    read = [(website(source), read_tuning(text), shape) for source, text, shape in pages]
    sites: dict[str, Counter] = {}
    for site, offsets, _shape in read:
        if offsets is not None:
            sites.setdefault(site, Counter())[offsets] += 1
    votes = Counter(c.most_common(1)[0][0] for c in sites.values())       # one vote a website: what most of its pages say
    plain = votes.pop((0,) * 6, 0)
    best, count = votes.most_common(1)[0] if votes else (None, 0)
    if best is None or count < max(TWO_SITES, plain):
        return Tuning(cents=round(cents / 5) * 5)
    down = Tuning(best).down
    shift, key = down, parse_key(app_key)
    shapes = Counter(n for _w, o, s in read if o == best for n in [_note(str(s).strip().rstrip("m"))] if n is not None)
    if down and key is not None and shapes:
        # a record between two keys is named in the nearer one, which may be the very key that is fingered
        found = (shapes.most_common(1)[0][0] - key[0]) % 12
        shift = found if found == down or (found == down - 1 and cents < 0) or (found == down + 1 and cents > 0) else down
    return Tuning(best, shift, round(((down - shift) * 100 + cents) / 5) * 5)


def _prompt(title: str, artist: str) -> str:
    by = f" by {artist.strip()}" if artist and artist.strip() else ""
    return (
        f'How is the main guitar tuned on the original studio recording of "{title}"{by}? Search for guitar tabs, lessons '
        "and songbooks that state it, on different websites; do not answer from memory. For every page that states a "
        "tuning, copy what that page says, even where the pages disagree. Leave out pages that state none, and pages "
        "about a live version or a cover.\n"
        'tuning: the six strings from low to high, such as "Eb Ab Db Gb Bb Eb" for a half step down or "E A D G B E" for '
        "standard. key_shape: the tonic of the key as the chords are FINGERED on that page, such as B, or empty.\n"
        'Reply with ONLY this JSON: {"pages": [{"source": "<URL of that page>", "tuning": "E A D G B E", "key_shape": "B"}]}'
    )


def published_tunings(client, title: str, artist: str) -> list[tuple[str, str, str]] | None:
    """What each page says; None when the web could not be asked."""
    from .published_chords import _hosts_found, website

    try:
        response = client.messages.create(
            model=MODEL, max_tokens=4000, output_config={"effort": "low"},
            tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}],
            messages=[{"role": "user", "content": _prompt(title, artist)}],
        )
        if response.stop_reason != "end_turn":
            return None
        text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
        hosts = _hosts_found(response)
        found = re.search(r"\{.*\}", text, re.S)
        pages = json.loads(found[0])["pages"] if found else []
        return [(p["source"], str(p.get("tuning", "")), str(p.get("key_shape", ""))) for p in pages
                if isinstance(p, dict) and isinstance(p.get("source"), str) and website(p["source"]) in hosts]
    except Exception as e:      # network, quota, an unexpected reply...
        log.warning("The guitar tuning of %r could not be looked up (%s: %s).", title, type(e).__name__, e)
        return None


def _record_cents(song_dir: Path, audio: Path) -> float | None:
    """How far off pitch the record is; None when it can't be measured now."""
    from .in_tune import cents_off
    from .stems import stem_for

    try:
        return cents_off(stem_for(song_dir, audio, "no_vocals.wav"))
    except Exception as e:
        log.warning("The record's pitch could not be measured (%s: %s).", type(e).__name__, e)
        return None


def saved_tuning(song_dir: Path, app_key: str) -> Tuning:
    """What tuning_for_render found for the song's video; standard when it never looked."""
    try:
        saved = json.loads((Path(song_dir) / FILE).read_text(encoding="utf-8"))
        return decide([tuple(p) for p in saved["pages"]], app_key, float(saved["cents"]))
    except (OSError, ValueError, KeyError, TypeError):
        return STANDARD


def tuning_for_render(work_dir: Path, audio_name: str, app_key: str, client=None) -> Tuning:
    """The song's guitar tuning, looked up once and kept in its folder. Never raises: without an answer it is standard."""
    from .ai_generated import is_ai_generated

    try:
        song_dir = original_song_dir(Path(work_dir))
        audio = song_dir / audio_name
        if not audio.exists():
            audio = Path(work_dir) / audio_name
        st, path = audio.stat(), song_dir / FILE
        made_from = [VERSION, st.st_size, st.st_mtime_ns]
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["made_from"] == made_from:
                return decide([tuple(p) for p in saved["pages"]], app_key, float(saved["cents"]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        cents, pages = _record_cents(song_dir, audio), []
        if not is_ai_generated(song_dir):               # nobody has published our own songs
            info = json.loads((song_dir / "song_info.json").read_text(encoding="utf-8"))
            pages = published_tunings(client, str(info["title"]), str(info.get("artist") or "")) if client is not None else None
        if pages is not None and cents is not None:     # a lookup or a measurement that failed is tried again next time
            atomic_write_text(path, json.dumps({"made_from": made_from, "cents": round(cents, 1), "pages": pages}))
        found = decide(pages or [], app_key, cents or 0.0)
        log.info("Guitar tuning: %s (%d pages state one).", found.label or "standard", len(pages or []))
        return found
    except Exception as e:
        log.warning("No guitar tuning for this video (%s: %s).", type(e).__name__, e)
        return STANDARD
