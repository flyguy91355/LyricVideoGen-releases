"""The song's key, worked out from its DETECTED CHORDS (owner, 2026-09-26: the old estimate -- the average pitch of the
whole recording, Krumhansl-Schmuckler, since removed -- was right for only 55 of the 80 songs whose true key was checked against
Musicnotes/Tunebat/Hooktheory; this chord-based estimate gets 73). Pure functions over a ChordTrack; nothing here reads
audio or talks to a network. It is still only an estimate -- see key_decision.py, which never lets it stand alone."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .chord_theory import chord_bass, key_name, parse_chord_label, spell_in_key
from .models import ChordEvent, ChordTrack

TONIC_WEIGHT = 0.75     # how much time on the key's own chord counts (chosen on the 80 verified songs; 0.5-1.0 all score 72-73)
EDGE_WEIGHT = 0.25      # how much a song opening / closing on the key's own chord counts (its first chord and last two)

# (semitones above the tonic, triad quality): the chords a key contains. A minor key also takes the major V and the
# major chords built on its flat 3rd / 6th / 7th, as rock and pop use them.
_MAJOR_KEY = ((0, "maj"), (2, "min"), (4, "min"), (5, "maj"), (7, "maj"), (9, "min"), (11, "dim"))
_MINOR_KEY = ((0, "min"), (2, "dim"), (3, "maj"), (5, "min"), (7, "min"), (7, "maj"), (8, "maj"), (10, "maj"), (11, "dim"))


@dataclass(frozen=True)
class KeyEstimate:
    tonic: int
    mode: str           # "major" | "minor"
    margin: float       # how far the best key beat the runner-up -- small means "could easily be another key"

    @property
    def name(self) -> str:
        return key_name(self.tonic, self.mode, True)


def _triad(quality: str) -> str:
    """"maj", "min" or "dim"; "" for a sus or power chord, which has no third to say which."""
    if quality in ("sus2", "sus4", "5"):
        return ""
    return "dim" if quality == "dim" else "min" if quality in ("min", "min7") else "maj"


def _scored_keys(track: ChordTrack) -> list[tuple[float, int, str]]:
    """Every (score, tonic, mode), best first -- empty when the track has no real chord."""
    seconds: dict[tuple[int, str], float] = {}
    order: list[tuple[int, str]] = []
    for e in track.events:
        parsed = parse_chord_label(e.label)
        if parsed is None:
            continue
        chord = (parsed[0], _triad(parsed[1]))
        seconds[chord] = seconds.get(chord, 0.0) + (e.end - e.start)
        order.append(chord)
    total = sum(seconds.values())
    if not seconds or total <= 0:
        return []
    edge = order[:1] + order[-2:]
    scored = []
    for tonic in range(12):
        for mode, degrees in (("major", _MAJOR_KEY), ("minor", _MINOR_KEY)):
            inside = {((tonic + step) % 12, quality) for step, quality in degrees}
            inside |= {(root, "") for root, quality in inside if quality != "dim"}
            home = (tonic, "maj" if mode == "major" else "min")
            # a chord with no third could be either home chord: half its time to each
            open_home = (tonic, "")
            score = (
                sum(s for c, s in seconds.items() if c in inside) / total
                + TONIC_WEIGHT * (seconds.get(home, 0.0) + seconds.get(open_home, 0.0) / 2) / total
                + EDGE_WEIGHT * sum(1.0 if c == home else 0.5 if c == open_home else 0.0 for c in edge) / len(edge)
            )
            scored.append((score, tonic, mode))
    scored.sort(reverse=True)
    return scored


def estimate_key_from_chords(track: ChordTrack) -> KeyEstimate | None:
    """None when the track has no real chord ("N" and unparseable labels do not count)."""
    scored = _scored_keys(track)
    if not scored:
        return None
    return KeyEstimate(tonic=scored[0][1], mode=scored[0][2], margin=scored[0][0] - scored[1][0])


HOME_MIN_SECONDS = 1.0      # a chord shorter than this is a detection blip, not where the song starts or ends


def home_key(track: ChordTrack) -> tuple[int, str] | None:
    """(tonic, mode) of the chord the song starts on, ends on AND plays most -- its home chord, which names its key (owner,
    2026-11-02: "is c the first and last chord of the song???"; it named the settled key of all 71 settled songs it
    applied to, none wrong). A sus or power chord counts as whichever triad the song plays most on that root. None when
    those are not one chord, or it is neither major nor minor."""
    triads: dict[tuple[int, str], float] = {}
    for e in track.events:
        parsed = parse_chord_label(e.label)
        if parsed is not None and _triad(parsed[1]):
            chord = (parsed[0], _triad(parsed[1]))
            triads[chord] = triads.get(chord, 0.0) + (e.end - e.start)
    seconds: dict[tuple[int, str], float] = {}
    held: list[tuple[int, str]] = []
    for e in track.events:
        parsed = parse_chord_label(e.label)
        if parsed is None:
            continue
        chord = (parsed[0], _triad(parsed[1]))
        if not chord[1]:
            chord = max((c for c in triads if c[0] == chord[0]), key=triads.get, default=chord)
        seconds[chord] = seconds.get(chord, 0.0) + (e.end - e.start)
        if e.end - e.start >= HOME_MIN_SECONDS:
            held.append(chord)
    if not held:
        return None
    top = max(seconds, key=seconds.get)
    if held[0] != top or held[-1] != top or top[1] not in ("maj", "min"):
        return None
    return top[0], "major" if top[1] == "maj" else "minor"


def candidate_keys(track: ChordTrack, count: int = 4) -> list[str]:
    """The `count` best-fitting keys, best first ("D major", "B minor", ...) -- what a second opinion chooses between."""
    return [key_name(tonic, mode, True) for _score, tonic, mode in _scored_keys(track)[:count]]


def chord_summary(track: ChordTrack, count: int = 8) -> str:
    """"D 48%, G 26%, A 11%, ..." -- the chords the song spends the most time on, for showing to a second opinion."""
    seconds: dict[str, float] = {}
    for e in track.events:
        if parse_chord_label(e.label) is not None:
            seconds[e.label] = seconds.get(e.label, 0.0) + (e.end - e.start)
    total = sum(seconds.values()) or 1.0
    top = sorted(seconds.items(), key=lambda kv: -kv[1])[:count]
    return ", ".join(f"{label} {round(100 * secs / total)}%" for label, secs in top)


_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# letter, then an optional accidental (sign or word, "F-sharp"), then an optional mode word. Case is dealt with below.
_KEY_TEXT = re.compile(
    r"^([a-g])\s*-?\s*(#|b|sharp|flat)?\s*-?\s*(major|maj|minor|min|m)?$", re.IGNORECASE,
)


def parse_key(text: str | None) -> tuple[int, str] | None:
    """"Bb major" / "F#m" / "a minor" / "Eb" / "C♯ MINOR" / "F sharp minor" -> (pitch class, "major"|"minor"); a bare
    note means major. Every real key spelling is accepted, including Cb, Fb, E# and B# (issue #7 review: those four
    raised KeyError, which closed the Set Key dialog with no message and could fail a pipeline run on a "KEY: Cb major"
    second opinion). None for anything else -- blank, a mode like "lydian", a note that does not exist ("H"), a double
    accidental, or a lone capital "M" (major in chord symbols, minor to anyone typing in capitals) -- a key is never
    guessed, and this never raises."""
    if not isinstance(text, str):
        return None
    cleaned = " ".join(text.replace("♯", "#").replace("♭", "b").split()).rstrip(".").strip()
    m = _KEY_TEXT.match(cleaned)
    if m is None:
        return None
    letter, accidental, mode_word = m.group(1).upper(), (m.group(2) or "").lower(), m.group(3) or "major"
    if mode_word == "M":
        return None
    shift = 1 if accidental in ("#", "sharp") else -1 if accidental in ("b", "flat") else 0
    mode = "minor" if mode_word.lower() in ("minor", "min", "m") else "major"
    return (_LETTER_PC[letter] + shift) % 12, mode


def respell_chord_track(track: ChordTrack, key: str, prefer_flats: bool = True) -> ChordTrack:
    """A copy of `track` whose chord names are spelled for `key` (chord_theory.spell_in_key: the key's own chords in its
    flats or sharps -- Gbm becomes F#m when the key turns out to be F# minor -- and a borrowed chord by the step it
    alters, so the bVI of D major is Bb) and whose .key is that key's name. Same chords, same times; "N" is left alone.
    `prefer_flats` is Settings.prefer_flats ("Use flats in flat keys"): off, every chord and the key name use sharps."""
    parsed = parse_key(key)
    if parsed is None:
        raise ValueError(f"not a key: {key!r}")
    tonic, mode = parsed
    events = []
    for e in track.events:
        chord = parse_chord_label(e.label)
        label = spell_in_key(chord[0], chord[1], tonic, mode, prefer_flats) if chord else e.label
        bass = chord_bass(e.label)
        if bass is not None:
            label += "/" + spell_in_key(bass, "maj", tonic, mode, prefer_flats)
        events.append(ChordEvent(start=e.start, end=e.end, label=label))
    return ChordTrack(events=events, key=key_name(tonic, mode, prefer_flats), bpm=track.bpm)
