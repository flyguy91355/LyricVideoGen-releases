"""Music-theory helpers: pitch classes, chord templates, key names, spelling.

Ported from LyricChord's chords/theory.py. Chord "qualities" are kept deliberately
small (triads plus optional sevenths) so the on-screen chords stay playable for a
strumming guitarist/pianist. The song's key is worked out from its chords in
key_estimate.py (the old average-pitch Krumhansl-Schmuckler estimator that lived
here had no caller left and was removed, issue #7 review).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .models import ChordEvent, ChordTrack

NOTES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# quality -> semitone intervals from the root
QUALITY_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "min7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "dim": (0, 3, 6),
    "5": (0, 7),
}
QUALITY_SUFFIX: dict[str, str] = {"maj": "", "min": "m", "7": "7", "min7": "m7", "maj7": "maj7",
                                  "sus2": "sus2", "sus4": "sus4", "dim": "dim", "5": "5"}

TRIADS = ["maj", "min"]
SEVENTHS = ["7", "min7", "maj7"]

# Keys conventionally written with flats (major tonics; minors via relative major).
_FLAT_MAJOR_TONICS = {5, 10, 3, 8, 1, 6}  # F Bb Eb Ab Db Gb

Chord = tuple[int, str]  # (root pitch class, quality)


def build_templates(qualities: list[str]) -> tuple[list[Chord], np.ndarray]:
    """Return chord list and a (n_chords, 12) matrix of unit-norm binary templates."""
    chords: list[Chord] = []
    rows = []
    for q in qualities:
        for root in range(12):
            vec = np.zeros(12)
            for iv in QUALITY_INTERVALS[q]:
                vec[(root + iv) % 12] = 1.0
            vec[root] = 1.15  # slight emphasis on the root
            rows.append(vec / np.linalg.norm(vec))
            chords.append((root, q))
    return chords, np.vstack(rows)


def diatonic_chords(tonic: int, mode: str, include_sevenths: bool = False) -> set[Chord]:
    """Chords built on the scale degrees of the key (harmonic-minor V included)."""
    if mode == "major":
        degrees = [(0, "maj"), (2, "min"), (4, "min"), (5, "maj"), (7, "maj"), (9, "min")]
        sevenths = [(0, "maj7"), (2, "min7"), (4, "min7"), (5, "maj7"), (7, "7"), (9, "min7")]
    else:
        degrees = [(0, "min"), (3, "maj"), (5, "min"), (7, "min"), (7, "maj"), (8, "maj"), (10, "maj")]
        sevenths = [(0, "min7"), (3, "maj7"), (5, "min7"), (7, "7"), (8, "maj7"), (10, "7")]
    out = {((tonic + d) % 12, q) for d, q in degrees}
    if include_sevenths:
        out |= {((tonic + d) % 12, q) for d, q in sevenths}
    return out


def key_uses_flats(tonic: int, mode: str) -> bool:
    rel_major = tonic if mode == "major" else (tonic + 3) % 12
    return rel_major in _FLAT_MAJOR_TONICS


def key_name(tonic: int, mode: str, prefer_flats: bool = True) -> str:
    names = NOTES_FLAT if (prefer_flats and key_uses_flats(tonic, mode)) else NOTES_SHARP
    return f"{names[tonic]} {mode}"


def spell(root: int, quality: str, use_flats: bool) -> str:
    names = NOTES_FLAT if use_flats else NOTES_SHARP
    return names[root % 12] + QUALITY_SUFFIX.get(quality, quality)


_LETTERS = "CDEFGAB"
_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# The scale step (0 = the key's own letter ... 6) a chord root that many semitones above the tonic is written on. One
# table serves both modes: a major key's flat side (bII bIII bVI bVII) and its #IV, and a minor key's raised 3rd, 6th
# and 7th and its #iv, each keep the letter of the step they alter -- so the bVI of D major is Bb (not A#), the bVII of
# C major Bb, and the raised 7th of D minor C# (not Db).
_STEP_OF_INTERVAL = (0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6)


def spell_in_key(root: int, quality: str, tonic: int, mode: str, prefer_flats: bool = True) -> str:
    """A chord's name spelled by what it does in the key (`tonic`, `mode`), the way a chart in that key writes it: the
    key's own chords take its scale's letters (the same flats/sharps as key_name), and a borrowed or altered chord takes
    the letter of the step it alters (issue #7 review: every chord used to get one blanket sharp-or-flat choice, so a
    D-minor shape's VI read "A#" and a D-major song's bVI "A#"). Only the 17 names the app and its chord diagrams use are
    ever returned -- Cb/Fb/E#/B# and double accidentals become their plain name (Cb -> B). `prefer_flats=False` (Settings'
    "Use flats" box off) spells every chord with sharps, as the app did before flats existed."""
    if not prefer_flats:
        return spell(root, quality, False)
    tonic_letter = key_name(tonic, mode, True)[0]
    interval = (root - tonic) % 12
    step = _STEP_OF_INTERVAL[interval]
    if mode == "major" and interval in (1, 8) and quality.startswith(("min", "dim")):
        step -= 1               # a minor chord there is the raised step (C#m in C major: Something's bridge), not the lowered
    letter = _LETTERS[(_LETTERS.index(tonic_letter) + step) % 7]
    offset = (root - _LETTER_PC[letter] + 6) % 12 - 6
    name = letter + {0: "", 1: "#", -1: "b"}.get(offset, "?")
    if name not in NOTES_SHARP and name not in NOTES_FLAT:
        name = NOTES_SHARP[root % 12] if offset > 0 else NOTES_FLAT[root % 12]
    return name + QUALITY_SUFFIX.get(quality, quality)


# Owner, 2026-09-23, the full arc: "the keys that have the most easy chords ... c major D major a minor",
# then "dont forget B and F major and minor", then the real rule stated plainly: "i dont want any flat or
# sharp keys at all in this.. those where the hard chords are" -- and finally, walked back on reflection:
# "you didnt have them, i added them, maybe i shouldnt have" / "lets do b an f hard". F and B are natural
# tonics, but neither has a true OPEN chord shape on guitar (F is at least a mini-barre, B at least a partial
# barre), so they're excluded. Only the 5 true open major shapes and 3 true open minor shapes count -- there
# is no simple open Cm or Gm either, which is exactly why the minor set is smaller than the major one. This
# is the SAME set capo_and_shape_key() uses as its own shape candidates, by construction, so the two rules
# (is this song's own key easy already / what capo converts a hard one) can never drift apart. Independently
# verified against guitar-chord.org's own published capo transposition chart.
_CAGED_MAJOR_SHAPES = {"C": 0, "D": 2, "E": 4, "G": 7, "A": 9}
_CAGED_MINOR_SHAPES = {"Am": 9, "Dm": 2, "Em": 4}


def is_easy_key(key: str) -> bool:
    tonic, _, mode = key.partition(" ")
    if mode == "major":
        return tonic in _CAGED_MAJOR_SHAPES
    if mode == "minor":
        return f"{tonic}m" in _CAGED_MINOR_SHAPES
    return False


def capo_and_shape_key(key: str) -> tuple[int, str] | None:
    """(capo_fret, shape_key) for a hard key -- e.g. ("F# major") -> (2, "E"), meaning "capo 2, play E
    shapes." None for a key that's already easy (is_easy_key) or unrecognized: nothing to convert."""
    if is_easy_key(key):
        return None
    tonic, _, mode = key.partition(" ")
    root = NOTES_SHARP.index(tonic) if tonic in NOTES_SHARP else (NOTES_FLAT.index(tonic) if tonic in NOTES_FLAT else None)
    if root is None or mode not in ("major", "minor"):
        return None
    candidates = _CAGED_MAJOR_SHAPES if mode == "major" else _CAGED_MINOR_SHAPES
    capo, shape = min(((root - pitch) % 12, name) for name, pitch in candidates.items())
    return None if capo == 0 else (capo, shape)


def _note(name: str) -> int | None:
    for names in (NOTES_SHARP, NOTES_FLAT):
        if name in names:
            return names.index(name)
    return None


def parse_chord_label(label: str) -> tuple[int, str] | None:
    """(root, quality) for a real chord label like "F#m7" -> (6, "min7") -- the inverse of spell(). A slash chord gives
    the chord above its bass ("D/F#" -> (2, "maj"); chord_bass has the bass). None for "N" (no-chord) or anything that
    doesn't parse as a real chord, a slash with no real bass note included. Tries 2-letter note names (sharps/flats)
    before 1-letter ones."""
    chord, slash, bass = label.partition("/")
    if slash and _note(bass) is None:
        return None
    for note_len in (2, 1):
        root = _note(chord[:note_len])
        if root is not None:
            for quality, suffix in QUALITY_SUFFIX.items():
                if suffix == chord[note_len:]:
                    return root, quality
    return None


def chord_bass(label: str) -> int | None:
    """The pitch class of a slash chord's bass note ("D/F#" -> 6); None for any other label."""
    return _note(label.partition("/")[2]) if parse_chord_label(label) is not None else None


_SIMPLE_SUFFIX = {"sus2": "", "sus4": "", "5": "", "dim": "m"}


def simple_label(label: str) -> str:
    """The plain chord a beginner plays for `label`: no bass note, sus and power chords as major, diminished as minor.
    Sevenths, "N" and unreadable text are unchanged, and the root keeps its spelling."""
    parsed = parse_chord_label(label)
    if parsed is None:
        return label
    chord = label.partition("/")[0]
    suffix = QUALITY_SUFFIX[parsed[1]]
    return chord[:len(chord) - len(suffix)] + _SIMPLE_SUFFIX[parsed[1]] if parsed[1] in _SIMPLE_SUFFIX else chord


def simplify_chord_track(track: ChordTrack) -> ChordTrack:
    """`track` in simple chords (simple_label), event for event: times and count unchanged, equal neighbours not merged."""
    return ChordTrack([ChordEvent(e.start, e.end, simple_label(e.label)) for e in track.events], key=track.key, bpm=track.bpm)


def merge_equal_neighbours(track: ChordTrack) -> ChordTrack:
    """A copy with touching events of one chord joined, so a screen shows it once (an EASY version's C, Csus4, C is C)."""
    events: list[ChordEvent] = []
    for e in track.events:
        if events and events[-1].label == e.label and e.start - events[-1].end < 1e-6:
            events[-1] = ChordEvent(events[-1].start, e.end, e.label)
        else:
            events.append(ChordEvent(e.start, e.end, e.label))
    return ChordTrack(events, key=track.key, bpm=track.bpm)


def _shape_tonic_and_mode(shape_key: str) -> tuple[int, str] | None:
    """(pitch class, "major"|"minor") of a capo shape key -- "Dm", "E", or written out ("D minor"); None if unreadable."""
    text = shape_key.strip()
    if " " in text:
        tonic, _, mode = text.partition(" ")
        mode = mode.strip().lower()
    elif text.endswith("m"):
        tonic, mode = text[:-1], "minor"
    else:
        tonic, mode = text, "major"
    names = NOTES_SHARP if tonic in NOTES_SHARP else NOTES_FLAT
    if tonic not in names or mode not in ("major", "minor"):
        return None
    return names.index(tonic), mode


def transpose_chord_label(label: str, capo: int, shape_key: str | None = None, prefer_flats: bool = True) -> str:
    """A chord label re-spelled `capo` semitones DOWN -- what you'd actually finger with that capo on to
    sound the original chord. "N" and anything unparseable pass through unchanged. Spelled by what the chord
    does in `shape_key` (spell_in_key) when it is given: Dm shapes are a FLAT key (their VI is Bb), and a
    borrowed bVII in C shapes is Bb too (issue #7 review: this used to spell every chord with sharps, on the
    mistaken belief that no shape key uses flats). Without a shape key, plain sharps."""
    parsed = parse_chord_label(label)
    if parsed is None:
        return label
    root, quality = parsed
    shape = _shape_tonic_and_mode(shape_key) if shape_key else None
    bass = chord_bass(label)
    if shape is None:
        slash = "" if bass is None else "/" + NOTES_SHARP[(bass - capo) % 12]
        return spell((root - capo) % 12, quality, use_flats=False) + slash
    slash = "" if bass is None else "/" + spell_in_key((bass - capo) % 12, "maj", shape[0], shape[1], prefer_flats)
    return spell_in_key((root - capo) % 12, quality, shape[0], shape[1], prefer_flats) + slash


def transpose_chord_track(chord_track: ChordTrack, capo_fret: int, shape_key: str, prefer_flats: bool = True) -> ChordTrack:
    """The whole track re-spelled for a capo at `capo_fret`, fretting `shape_key`'s open shapes
    (e.g. ("D", 1) for Eb major -- see capo_and_shape_key). Timing is untouched -- only each
    event's own label is transposed (transpose_chord_label, spelled in the shape key) and the track's
    key is renamed to the shape actually fretted, e.g. "D major"/"E minor" (a minor shape_key like "Em"
    carries its trailing "m", stripped here since ChordTrack.key spells minors as "<tonic> minor", the
    same convention key_name() uses elsewhere). `prefer_flats` is Settings.prefer_flats (off: sharps)."""
    events = [ChordEvent(start=e.start, end=e.end, label=transpose_chord_label(e.label, capo_fret, shape_key, prefer_flats))
              for e in chord_track.events]
    if " " in shape_key.strip():
        key = shape_key.strip()                     # already written out ("D minor")
    elif shape_key.endswith("m"):
        key = f"{shape_key[:-1]} minor"
    else:
        key = f"{shape_key} major"
    return ChordTrack(events=events, key=key, bpm=chord_track.bpm)


def capo_track_matches(original: ChordTrack, capo_track: ChordTrack, capo_fret: int) -> bool:
    """True when `capo_track` really is `original` played with a capo on `capo_fret`: the same events at the same times,
    every chord (and any slash bass) exactly `capo_fret` semitones lower with the same quality ("N" stays "N"). The EASY CHORD version's chords
    are never separately detected, so this is the whole proof they are the song's own chords. The EASY version is made
    from the song's simple chords, so callers pass simplify_chord_track(song's track)."""
    if len(original.events) != len(capo_track.events):
        return False
    for a, b in zip(original.events, capo_track.events):
        if (a.start, a.end) != (b.start, b.end):
            return False
        pa, pb = parse_chord_label(a.label), parse_chord_label(b.label)
        if pa is None or pb is None:
            if a.label != b.label:
                return False
            continue
        if pb != ((pa[0] - capo_fret) % 12, pa[1]):
            return False
        ba, bb = chord_bass(a.label), chord_bass(b.label)
        if bb != (None if ba is None else (ba - capo_fret) % 12):
            return False
    return True


EASY_CHORD_MARKER_FILENAME = "easy_chord_capo.json"


def save_easy_chord_capo_marker(
    work_dir: Path, capo_fret: int, shape_key: str, original_key: str, original_title: str,
) -> None:
    """Written by pipeline.build_capo_variant() into the `-capo` work dir it just built -- the one
    structured, durable record of "this song is an EASY CHORD (capo) variant" and what it was converted
    from/to. Read back by youtube_schedule.schedule_upload() (owner, 2026-09-23: "should maybe have that
    in the upload file too"), which can run days after the render -- a folder-name or title-suffix
    convention alone would work today but isn't something upload code should have to re-parse and trust
    indefinitely. `original_title` is the CLEAN pre-suffix title (the capo work dir's own song.title
    already carries the "EasyChords" filename suffix, needed for the real rendered .mp4's name, not for
    the YouTube title)."""
    Path(work_dir).joinpath(EASY_CHORD_MARKER_FILENAME).write_text(
        json.dumps({
            "capo_fret": capo_fret, "shape_key": shape_key,
            "original_key": original_key, "original_title": original_title,
        }),
        encoding="utf-8",
    )


def load_easy_chord_capo_marker(work_dir: Path) -> dict | None:
    """None for an ordinary song (no marker file, or an unreadable/corrupt one) -- never raises, since a
    marker-reading problem must never block or corrupt an otherwise-normal upload."""
    path = Path(work_dir) / EASY_CHORD_MARKER_FILENAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def ordered_unique_chords(chord_track: ChordTrack) -> list[str]:
    """Every distinct chord label in the song, in first-seen order across ALL
    events (sung or instrumental) -- backs the chord fingering legend, which
    shows one diagram per chord regardless of whether it happens during vocals.
    'N' (no-chord) is excluded -- there's nothing to finger. Moved here from
    pipeline.py (2026-09-23, still re-exported from there) so a light module
    like youtube_playlists.py can count a song's chords -- for the 3-CHORD/
    4-CHORD playlists -- without importing all of pipeline.py's heavy deps."""
    labels: list[str] = []
    for event in chord_track.events:
        if event.label != "N" and event.label not in labels:
            labels.append(event.label)
    return labels
