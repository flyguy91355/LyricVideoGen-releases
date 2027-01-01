"""Chooses each chord of a song from the four listens and the published charts, and says how well it is supported.

The charts name the chord where they fitted the recording, unless three listens outvote them on another root for a beat or
more: then the recording wins. Major or minor is every chart's and listen's vote. With no chart the listens vote. A name beyond plain major, minor and sevenths (sus, diminished, power,
slash) needs two listens or the chart behind it, so one listener's guess never puts a hard chord on the screen."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

from .beat_grid import BeatGrid, snap
from .chord_fit import FittedSection
from .chord_listen import LISTEN_NAMES, Listen
from .chord_shapes import get_chord_shape
from .chord_theory import NOTES_SHARP, QUALITY_SUFFIX, chord_bass, parse_chord_label
from .models import ChordEvent

OVERRULE_LISTENS = 3
_SPECIAL = ("sus2", "sus4", "dim", "5")
_FAMILY = {"maj": "maj", "7": "maj", "maj7": "maj", "min": "min", "min7": "min"}


@dataclass
class Decided:
    start: float
    end: float
    label: str
    support: float      # share of the working listens (and the chart, when there is one) that agree on the root
    source: str         # "published" | "recording" | "vote" | "filled"


def _root(label: str | None) -> int | None:
    parsed = parse_chord_label(label) if label else None
    return parsed[0] if parsed else None


def _at(events: list[ChordEvent], t: float) -> str | None:
    return next((e.label for e in events if e.start <= t < e.end), None)


def _own_third(root: int, listens: dict[str, Listen]) -> str:
    """The triad ("maj"/"min") the song's listens hear most on `root`."""
    time = Counter()
    for events in listens.values():
        for e in events:
            parsed = parse_chord_label(e.label)
            if parsed and parsed[0] == root and parsed[1] in _FAMILY:
                time[_FAMILY[parsed[1]]] += e.duration
    return "min" if time["min"] > time["maj"] else "maj"


def _name(root: int, heard: list[str], listens: dict[str, Listen]) -> str:
    """The chord on `root` that `heard` (most trusted first) back best."""
    qualities = [parse_chord_label(label)[1] for label in heard]
    families = Counter(_FAMILY.get(q, q) for q in qualities)
    allowed = [f for f in dict.fromkeys(_FAMILY.get(q, q) for q in qualities) if f not in _SPECIAL or families[f] >= 2]
    if not allowed:
        quality = "min" if qualities[0] == "dim" else _own_third(root, listens)
    else:
        family = max(allowed, key=lambda f: families[f])                    # a tie: the most trusted listen's
        exact = Counter(q for q in qualities if _FAMILY.get(q, q) == family)
        quality = max(exact, key=lambda q: (exact[q], q == family))         # a tie: the plain triad over a seventh
    basses = Counter(b for label in heard if (b := chord_bass(label)) is not None)
    bass = next((b for b, votes in basses.most_common(1) if votes >= 2), None)
    label = NOTES_SHARP[root] + QUALITY_SUFFIX[quality]
    return label if bass is None or bass == root else f"{label}/{NOTES_SHARP[bass]}"


def _playable(label: str) -> str:
    """Without its bass note when the slash chord has no fingering to show."""
    return label.partition("/")[0] if "/" in label and get_chord_shape(label) is None else label


def _joined(pieces: list[Decided]) -> list[Decided]:
    out: list[Decided] = []
    for p in pieces:
        if out and out[-1].label == p.label:
            last, a, b = out[-1], out[-1].end - out[-1].start, p.end - p.start
            out[-1] = Decided(last.start, p.end, p.label, (last.support * a + p.support * b) / (a + b),
                              last.source if a >= b else p.source)
        else:
            out.append(replace(p))
    return out


def _without_slivers(pieces: list[Decided], min_seconds: float) -> list[Decided]:
    out: list[Decided] = []
    for p in _joined(pieces):
        if out and p.end - p.start < min_seconds:
            out[-1].end = p.end
        elif out and out[-1].end - out[-1].start < min_seconds:         # only the very first piece can still be short
            out[-1] = replace(p, start=out[-1].start)
        else:
            out.append(p)
    return _joined(out)


def _charted_name(root: int, printed: list[tuple[str, int]], heard: list[str]) -> str:
    """The chord on `root`, named by the charts that have it there ((label, group) each) together with the listens."""
    votes: dict[str, set[int]] = {}
    for label, group in printed:
        quality = parse_chord_label(label)[1]
        votes.setdefault(_FAMILY.get(quality, quality), set()).add(group)
    groups = {g for _label, g in printed}
    family = max(votes, key=lambda f: (len(votes[f]), f in _SPECIAL))
    if family not in _SPECIAL or len(votes[family]) * 2 <= len(groups):
        # major or minor: every chart and every listen that says which has a vote, so one website's slip is outvoted
        thirds = Counter({f: len(votes.get(f, ())) for f in ("maj", "min")})
        thirds.update(f for label in heard if (f := _FAMILY.get(parse_chord_label(label)[1])))
        if thirds:
            family = max(("maj", "min"), key=lambda f: (thirds[f], len(votes.get(f, ()))))
    names: dict[str, set[int]] = {}
    for label, group in printed:
        quality = parse_chord_label(label)[1]
        if _FAMILY.get(quality, quality) == family:
            names.setdefault(label, set()).add(group)
    if names:
        return max(names, key=lambda n: len(names[n]))          # a tie: the first chart's
    return NOTES_SHARP[root] + QUALITY_SUFFIX[family]


def decide(
    listens: dict[str, Listen], charts: list[list[FittedSection]], grid: BeatGrid | None, duration: float,
    min_chord_seconds: float = 0.5, closeness: Callable[[float, float, str], float] | None = None,
    copies: list[int] | None = None,
) -> list[Decided]:
    """`charts`: each website's fitted sections; `copies`: chord_fit.copy_groups of them, one vote per group.

    The charts name the root when more than half of those there agree; if they are split, charts and listens vote together.
    Three listens that agree against the charts win when they outvote them for a beat or more and the music itself is nearer
    to their chord (`closeness`, chord_fit.chord_closeness), since all listens can miss the same quick change."""
    heard = {name: snap(listens[name], grid) for name in LISTEN_NAMES if name in listens}
    prints = [([e for section in chart for e in section.events], copies[i] if copies else i) for i, chart in enumerate(charts)]
    cuts = {0.0, duration}
    for events in (*heard.values(), *(events for events, _group in prints)):
        cuts |= {t for e in events for t in (e.start, e.end) if 0 < t < duration}
    times = sorted(cuts)
    spans = [(a, b) for a, b in zip(times, times[1:]) if b - a > 1e-6]

    answers, printed, chosen = [], [], []           # per span: the listens' chords; the charts'; (root, from the charts?)
    against: list[int | None] = []                  # the root three listens hold against the charts
    gain: list[float] = []                          # how much nearer the music is to it
    for a, b in spans:
        middle = (a + b) / 2
        labels = [label for name in heard if (label := _at(heard[name], middle)) and _root(label) is not None]
        there = [(label, group) for events, group in prints if (label := _at(events, middle)) and _root(label) is not None]
        by_listens = Counter(map(_root, labels))
        groups: dict[int, set[int]] = {}
        for label, group in there:
            groups.setdefault(_root(label), set()).add(group)
        sites = Counter(_root(label) for label, _group in there)
        answers.append(labels)
        printed.append(there)
        against.append(None)
        gain.append(0.0)
        if not there:
            chosen.append((max(by_listens, key=lambda r: by_listens[r]) if labels else None, False))
            continue
        root = max(groups, key=lambda r: (len(groups[r]), by_listens[r], sites[r]))
        if len(groups[root]) * 2 <= len({g for _label, g in there}):
            root = max([*groups, *by_listens], key=lambda r: (len(groups.get(r, ())) + by_listens[r], sites[r]))
        chosen.append((root, root in groups))
        other, votes = (by_listens.most_common(1) or [(None, 0)])[0]
        if votes >= OVERRULE_LISTENS and other != root and votes + len(groups.get(other, ())) > len(groups.get(root, ())):
            against[-1] = other
            if closeness:
                ours = Counter(x for x in labels if _root(x) == other).most_common(1)[0][0]
                theirs = next((label for label, _group in there if _root(label) == root), ours)
                gain[-1] = closeness(a, b, ours) - closeness(a, b, theirs)
    beat = 60.0 / grid.bpm if grid and grid.steady else 0.5
    i = 0
    while i < len(spans):
        j = i
        while j < len(spans) and against[j] is not None and against[j] == against[i]:
            j += 1
        if j > i and spans[j - 1][1] - spans[i][0] >= beat - 0.05 and (closeness is None or sum(gain[i:j]) > 0):
            chosen[i:j] = [(against[i], False)] * (j - i)
        i = max(j, i + 1)

    pieces = []
    for (a, b), labels, there, (root, from_charts) in zip(spans, answers, printed, chosen):
        if root is None:
            pieces.append(Decided(a, b, "N", 1.0, "vote"))
            continue
        ours, theirs = [x for x in labels if _root(x) == root], [(x, g) for x, g in there if _root(x) == root]
        label = _charted_name(root, theirs, ours) if from_charts else _name(root, ours, heard)
        agree, voters = len(ours) + len({g for _x, g in theirs}), len(heard) + len({g for _x, g in there})
        pieces.append(Decided(a, b, _playable(label), agree / voters, "published" if from_charts else "recording" if there else "vote"))
    return _without_slivers(pieces, min_chord_seconds)


def settle_repeats(decided: list[Decided], sections: list[list[tuple[float, float]]]) -> list[Decided]:
    """Where a section with the same words comes three times or more, a chord the others agree against is changed to
    theirs, unless it is the better supported. Each inner list holds one repeated section's (start, end) times."""
    out = [replace(d) for d in decided]

    def heard_in(start: float, end: float) -> tuple[str, float] | None:
        """(the chord filling most of start..end in the song as decided, its support); None when none fills 60% of it."""
        time: Counter = Counter()
        for d in decided:
            overlap = min(d.end, end) - max(d.start, start)
            if overlap > 0:
                time[(d.label, d.support)] += overlap
        if not time:
            return None
        by_label: Counter = Counter()
        for (label, _support), seconds in time.items():
            by_label[label] += seconds
        label, seconds = by_label.most_common(1)[0]
        if seconds < 0.6 * (end - start):
            return None
        return label, sum(s * t for (n, s), t in time.items() if n == label) / seconds

    for spans in sections:
        lengths = sorted(b - a for a, b in spans)
        usual = lengths[len(lengths) // 2]
        alike = [(a, b) for a, b in spans if abs((b - a) - usual) <= 0.1 * usual]
        if len(alike) < 3:
            continue
        for a, b in alike:
            for piece in out:
                if min(piece.end, b) - max(piece.start, a) < 0.8 * (piece.end - piece.start):
                    continue
                others = []
                for c, d in alike:
                    if (c, d) != (a, b):
                        scale = (d - c) / (b - a)
                        others.append(heard_in(c + (piece.start - a) * scale, c + (piece.end - a) * scale))
                if any(o is None for o in others) or len({o[0] for o in others}) != 1:
                    continue
                label, support = others[0][0], sum(o[1] for o in others) / len(others)
                if label != piece.label and support > piece.support:
                    piece.label = label
    return _joined(out)


def song_confidence(decided: list[Decided]) -> float:
    chords = [d for d in decided if d.label != "N"]
    seconds = sum(d.end - d.start for d in chords)
    return sum(d.support * (d.end - d.start) for d in chords) / seconds if seconds else 0.0
