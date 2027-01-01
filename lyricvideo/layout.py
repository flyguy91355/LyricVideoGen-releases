from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .chord_theory import parse_chord_label, simple_label, spell
from .models import ChordTrack, LyricLine, current_chord_at, line_hash


@dataclass
class SceneWord:
    text: str
    word_active: bool = False  # karaoke-style: true once this word has actually been sung


@dataclass(frozen=True)
class ChordMark:
    """A chord name printed over a lyric word (owner, 2026-12-13): over `word_index`, `fraction` of the way along it."""
    word_index: int
    fraction: float
    label: str


# A chord change this close to a word's start is printed over that word; further away, partway along the held word.
CHORD_ON_WORD_SECONDS = 0.35
_NO_CHORD = ("N", "X")


def lyric_chord_marks(line: LyricLine, chord_track: ChordTrack, previous: str | None = None) -> list[ChordMark]:
    """Where the chord names go over one lyric line: the chord playing as its first word starts over that word, then
    each change over the word whose start is within CHORD_ON_WORD_SECONDS of it, else partway along the word being
    sung, by time. A name is printed only where it differs from the last one shown -- `previous`, the last name over
    the lines before (song_chord_marks) -- so reading back always gives the chord playing (owner, 12-14). N.C. is never
    printed and changes nothing. Untimed words are passed over."""
    timed = [(i, w) for i, w in enumerate(line.words) if w.start_time is not None]
    if not timed:
        return []
    first_start = timed[0][1].start_time
    line_end = line.end_time or max((w.end_time or w.start_time) for _, w in timed)
    events = sorted(chord_track.events, key=lambda e: e.start)
    playing = next((e.label for e in events if e.start <= first_start + 0.05 < e.end), None)
    marks: list[ChordMark] = []
    if playing is not None and playing not in _NO_CHORD:
        marks.append(ChordMark(timed[0][0], 0.0, playing))
    for e in events:
        if not (first_start + 0.05 < e.start < line_end) or e.label in _NO_CHORD:
            continue
        index, word = min(timed, key=lambda iw: abs(iw[1].start_time - e.start))
        if abs(word.start_time - e.start) <= CHORD_ON_WORD_SECONDS:
            marks = [m for m in marks if not (m.word_index == index and m.fraction == 0.0)]
            marks.append(ChordMark(index, 0.0, e.label))
            continue
        index, word = [iw for iw in timed if iw[1].start_time <= e.start][-1]
        end = word.end_time if word.end_time is not None and word.end_time > e.start else line_end
        fraction = (e.start - word.start_time) / max(end - word.start_time, 1e-6)
        marks.append(ChordMark(index, min(max(fraction, 0.0), 1.0), e.label))
    shown: list[ChordMark] = []
    for m in sorted(marks, key=lambda m: (m.word_index, m.fraction)):
        if m.label != previous:
            shown.append(m)
            previous = m.label
    return shown


def song_chord_marks(lines: list[LyricLine], chord_track: ChordTrack) -> list[list[ChordMark]]:
    """lyric_chord_marks for every line in order, each starting from the last name shown before it: a line that starts
    on the chord still playing gets no name there."""
    previous: str | None = None
    out: list[list[ChordMark]] = []
    for line in lines:
        marks = lyric_chord_marks(line, chord_track, previous)
        out.append(marks)
        if marks:
            previous = marks[-1].label
    return out


@dataclass
class SceneLine:
    words: list[SceneWord] = field(default_factory=list)
    is_current: bool = False
    distance_from_current: int = 0
    chords: list[ChordMark] = field(default_factory=list)    # chord names over the words (lyric_chords)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class Scene:
    lines: list[SceneLine]
    image_key: str
    ken_burns_progress: float
    scroll_progress: float = 0.0
    prev_image_key: str | None = None
    image_blend: float = 1.0  # 0.0 = fully prev_image_key, 1.0 = fully image_key


@dataclass
class ImageSegment:
    """One span of time during which the SAME background image is shown --
    the unit build_image_timeline() produces and build_scene() looks up by
    time. Every boundary is a real event from the song itself (a line's own
    start, or a real chord onset) -- never an independent fixed timer, so
    the display can't drift out of sync with the actual music."""
    start: float
    end: float
    image_key: str


def find_current_line_index(lines: list[LyricLine], t: float) -> int:
    idx = 0
    for i, line in enumerate(lines):
        if line.start_time is not None and line.start_time <= t:
            idx = i
        else:
            break
    return idx


def _plausible_sung_intervals(
    line: LyricLine, max_word_duration: float = 3.0, max_gap: float = 5.0,
) -> list[tuple[float, float]]:
    """The real singing window(s) within a line, discounting alignment
    artifacts -- NOT just the line's own raw (start_time, end_time) envelope.
    Real bug found live, 2026-09-09: forced alignment gave a single word a
    105-second duration while the rest of that same line's words were
    tightly and plausibly clustered together 8 seconds later, so the whole
    116-second span (trusting the line's raw end_time) read as 'still
    singing' and suppressed the instrumental per-chord image-follow and Ken
    Burns pacing for nearly two minutes. Any single word's duration is capped
    at max_word_duration (generous even for a long held note), and a gap
    between consecutive (capped) words wider than max_gap starts a new
    interval. A line with no per-word timing at all falls back to its own
    (start_time, end_time) as a single interval unchanged -- there's no
    word-level data to sanity-check against, so there's nothing to cap.
    Returns [] only when there's neither word timing nor a line-level window."""
    words = [w for w in line.words if w.start_time is not None and w.end_time is not None]
    if not words:
        if line.start_time is not None and line.end_time is not None:
            return [(line.start_time, line.end_time)]
        return []
    intervals: list[list[float]] = [
        [words[0].start_time, min(words[0].end_time, words[0].start_time + max_word_duration)]
    ]
    for w in words[1:]:
        capped_end = min(w.end_time, w.start_time + max_word_duration)
        if w.start_time - intervals[-1][1] > max_gap:
            intervals.append([w.start_time, capped_end])
        else:
            intervals[-1][1] = capped_end
    return [(start, end) for start, end in intervals]


def _plausible_line_end(line: LyricLine, max_word_duration: float = 3.0) -> float | None:
    """The line's real, plausible end -- the end of its last plausible sung
    interval (see _plausible_sung_intervals above), not its raw end_time,
    which a single outlier word can inflate arbitrarily. Real bug found
    live, 2026-09-10: a repeated one-word line ("Memoria") got a 6.86s
    duration in forced alignment for what's normally close to a 1-second
    utterance -- unlike the earlier 2026-09-09 "Breathe," bug, this single
    line's own start/end weren't wildly displaced, so `_in_a_line` and Ken
    Burns pacing weren't affected, but the line's own on-screen SCROLL
    animation (paced across its own start->end) was distorted, since that
    used the line's raw end_time directly. Returns None if the line has no
    plausible interval at all (matches _plausible_sung_intervals' own
    empty-list case)."""
    intervals = _plausible_sung_intervals(line, max_word_duration=max_word_duration)
    return intervals[-1][1] if intervals else None


def _in_a_line(lines: list[LyricLine], t: float) -> bool:
    """True if t falls within some line's own real, plausible singing
    window(s) -- False during an intro, an instrumental gap between two lines,
    or after the last line has finished. Used to decide whether the background
    image should follow the lyric text or the active chord (2026-09-09 owner
    request: the image used to freeze on the last-sung line for the whole
    instrumental gap). Uses _plausible_sung_intervals rather than a line's raw
    start_time/end_time envelope, since a single misaligned word can otherwise
    make the rest of that line falsely read as 'still singing' for a long time
    (real bug, 2026-09-09)."""
    return any(
        start <= t < end
        for line in lines
        for start, end in _plausible_sung_intervals(line)
    )


def instrumental_caption(chord_label: str | None) -> str:
    """The caption an instrumental-stretch background image is generated
    from and cached under (via line_hash) -- one per distinct chord label,
    or a single generic one when there's no chord to name. The ONLY place
    this string is spelled: pipeline.py's images stage generates from it
    and build_image_timeline()/build_scene() look images up by it, so the
    two can never drift apart (real bug, 2026-09-14: they did -- see
    instrumental_image_captions below). A sus, power, diminished or slash
    chord is filed under its simple chord (chord_theory.simple_label), so
    "Dsus4" and "D/F#" show D's picture and never buy one of their own."""
    return f"[Instrumental — chord: {simple_label(chord_label)}]" if chord_label else "[Instrumental]"


def _instrumental_image_key(chord_track: ChordTrack, t: float) -> str:
    chord = current_chord_at(chord_track, t)
    return line_hash(instrumental_caption(chord.label if chord else None))


def _instrumental_micro_segments(
    chord_track: ChordTrack | None, gap_start: float, gap_end: float,
) -> list[tuple[float, float, str]]:
    """(start, end, caption) triples covering [gap_start, gap_end) at raw
    per-chord granularity -- one per chord event overlapping the gap. A
    sub-range the chord track doesn't cover (a sliver before its first
    event, or between the detected track's own end and the container's
    slightly longer decoded audio duration) adopts the NEAREST real chord's
    caption -- the one just before it, else the one just after -- rather
    than a generic '[Instrumental]' caption that no image was ever
    generated for: that generic key rendered as a flat placeholder color
    (real bug, 2026-09-14). Only a song with no chord events at all uses
    the generic caption. These are the RAW boundaries _merge_into_hold_blocks
    smooths into hold-respecting blocks; every one of them is a real chord
    onset, never a guess."""
    if gap_end <= gap_start:
        return []
    if chord_track is None or not chord_track.events:
        return [(gap_start, gap_end, instrumental_caption(None))]

    segments: list[tuple[float, float, str]] = []
    cursor = gap_start
    previous_label: str | None = None
    for event in chord_track.events:
        seg_start, seg_end = max(event.start, gap_start), min(event.end, gap_end)
        if seg_end <= seg_start:
            if event.end <= gap_start:
                previous_label = event.label
            continue
        if seg_start > cursor:
            neighbor = previous_label if previous_label is not None else event.label
            segments.append((cursor, seg_start, instrumental_caption(neighbor)))
        segments.append((seg_start, seg_end, instrumental_caption(event.label)))
        cursor = seg_end
        previous_label = event.label
    if cursor < gap_end:
        segments.append((cursor, gap_end, instrumental_caption(previous_label)))
    return segments


def _instrumental_gaps(lines: list[LyricLine], end_time: float) -> list[tuple[float, float]]:
    """Every stretch of [0, end_time) that no line is plausibly sung during
    -- the intro, each gap between lines, and the outro -- in order. Shared
    by build_image_timeline (which fills each gap with chord segments) and
    instrumental_image_captions (which lists the images those segments will
    need), so the two walk the identical set of gaps."""
    vocal_intervals = sorted(
        (start, end)
        for line in lines
        for start, end in _plausible_sung_intervals(line)
    )
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in vocal_intervals:
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < end_time:
        gaps.append((cursor, end_time))
    return gaps


def instrumental_image_captions(
    lines: list[LyricLine], chord_track: ChordTrack | None, end_time: float,
) -> list[str]:
    """Every distinct instrumental-image caption build_image_timeline() can
    ask for over [0, end_time), in first-seen order -- exactly the set the
    images stage must generate so no instrumental stretch ever falls back
    to a flat placeholder color. Derived from the same gap walk and the same
    micro-segments the timeline itself uses, NOT re-derived independently:
    the previous images-stage rule ("a chord whose MIDPOINT falls outside
    every sung line") missed any chord that merely overlapped a gap's edge,
    and never generated the generic caption at all, so the render silently
    showed a flat color for those stretches (found by code review,
    2026-09-14). Only the caption of each hold block's FIRST micro-segment
    is ever displayed, but every micro-segment's caption is listed here so
    the set stays right whatever image_min_hold_seconds the owner later
    renders with."""
    captions: list[str] = []
    for gap_start, gap_end in _instrumental_gaps(lines, end_time):
        for _start, _end, caption in _instrumental_micro_segments(chord_track, gap_start, gap_end):
            if caption not in captions:
                captions.append(caption)
    return captions


# Issue #7 review: an instrumental picture is filed under its chord's NAME (instrumental_caption), so a chord whose name
# changes while the chord itself does not -- respelled to the settled key's convention ("A#" -> "Bb", apply_saved_owner_key
# / settle_song_key / key_rollout), or shifted by a capo in an EASY CHORD version ("Eb" -> "D", build_capo_variant) --
# looked up a file nobody ever made, and every such stretch showed one arbitrary picture (or the images stage bought the
# same chord's picture again). The helpers below carry the picture a chord already has over to its new name.
_CHORD_CAPTION_PREFIX = instrumental_caption("\0").split("\0")[0]


def enharmonic_instrumental_captions(caption: str) -> list[str]:
    """The same chord's instrumental caption in its other spelling ("[Instrumental — chord: A#]" ->
    ["[Instrumental — chord: Bb]"]). [] for a lyric line, the generic "[Instrumental]" caption, "N" and a natural-root
    chord (nothing else to call it)."""
    if not (caption.startswith(_CHORD_CAPTION_PREFIX) and caption.endswith("]")):
        return []
    parsed = parse_chord_label(caption[len(_CHORD_CAPTION_PREFIX):-1])
    if parsed is None:
        return []
    root, quality = parsed
    others: list[str] = []
    for use_flats in (False, True):
        other = instrumental_caption(spell(root, quality, use_flats))
        if other != caption and other not in others:
            others.append(other)
    return others


def instrumental_caption_sources(original: ChordTrack | None, derived: ChordTrack | None) -> dict[str, list[str]]:
    """For a chord track made event by event from another (the EASY CHORD version's capo-shifted track, or a respelled
    one): each caption of `derived` -> the caption(s) of the chord(s) it was made from, whose pictures show that same
    moment of the song. {} when the tracks do not line up event for event."""
    if original is None or derived is None or len(original.events) != len(derived.events):
        return {}
    sources: dict[str, list[str]] = {}
    for made_from, made in zip(original.events, derived.events):
        target, source = instrumental_caption(made.label), instrumental_caption(made_from.label)
        if target != source:
            known = sources.setdefault(target, [])
            if source not in known:
                known.append(source)
    return sources


def _copy_file_atomically(source: Path, target: Path) -> None:
    """A private temp file renamed into place: a render (or a list scan) never sees a half-copied picture."""
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def fill_missing_instrumental_images(
    image_dir: Path,
    lines: list[LyricLine],
    chord_track: ChordTrack | None,
    end_time: float,
    *,
    source_dirs: Iterable[Path] = (),
    source_captions: dict[str, list[str]] | None = None,
    replace_from_sources: bool = False,
) -> list[str]:
    """Gives every instrumental caption the render will look up (instrumental_image_captions) a picture file in
    `image_dir` when the same chord already has one under another name: first the caption(s) `source_captions` says it
    was made from (see instrumental_caption_sources), then the caption itself, each also in its other spelling
    (enharmonic_instrumental_captions), looked for in each of `source_dirs` and then `image_dir`. A local copy -- no AI
    or image spend; a caption with no picture anywhere is left for the images stage (or the render's fallback).
    For the song's own images folder before the images stage and the render (a respelled chord keeps its picture: nothing
    is bought again, and a render-only resume shows the right one), and for the EASY CHORD version (build_capo_variant).

    `replace_from_sources` (the EASY CHORD version, whose folder mirrors its song's pictures): a caption with a source
    gets the source's picture even when a file already has its name -- that file is the song's picture of a DIFFERENT
    chord that happens to share the shifted name (an Eb-major song's own D chord, where the EASY version's "D" is the
    song's Eb). Returns the captions it filled."""
    image_dir = Path(image_dir)
    # The source folders are searched FIRST: they hold the song's own pictures untouched, while `image_dir` may already
    # hold a picture this very call just copied under a shifted name (an Eb-major song's D chord becomes the EASY
    # version's C#, and its Eb becomes D: "D" must still be found as the song's own D picture, not the Eb one).
    search_dirs: list[Path] = []
    for folder in (*source_dirs, image_dir):
        folder = Path(folder)
        if folder not in search_dirs:
            search_dirs.append(folder)

    def first_picture(names: list[str]) -> Path | None:
        spelled_names: list[str] = []
        for name in names:
            for spelled in (name, *enharmonic_instrumental_captions(name)):
                if spelled not in spelled_names:
                    spelled_names.append(spelled)
        for name in spelled_names:
            for folder in search_dirs:
                candidate = folder / f"{line_hash(name)}.png"
                if candidate.is_file():
                    return candidate
        return None

    filled: list[str] = []
    for caption in instrumental_image_captions(lines, chord_track, end_time):
        target = image_dir / f"{line_hash(caption)}.png"
        sources = (source_captions or {}).get(caption, [])
        found = None
        if replace_from_sources and sources:
            found = first_picture(sources)
        if found is None:
            if target.exists():
                continue
            found = first_picture([*sources, caption])
        if found is None or found == target:
            continue
        image_dir.mkdir(parents=True, exist_ok=True)
        _copy_file_atomically(found, target)
        filled.append(caption)
    return filled


def _merge_into_hold_blocks(
    micro_segments: list[tuple[float, float, str]], min_hold_seconds: float,
) -> list[ImageSegment]:
    """Walks micro_segments in order, merging consecutive short ones forward
    until the accumulated run spans at least min_hold_seconds -- real owner
    complaint: fast chord changes made the background image flip too often.
    A segment that already meets the minimum ON ITS OWN flushes any shorter
    run pending before it (even if that run is still under the minimum --
    there's nothing left to merge it with once a self-sufficient segment
    follows) and then stands as its own block; a trailing short run with
    nothing left to merge with at all is still emitted as its own final
    block rather than dropped. Every block's own start/end are real
    boundaries lifted straight from micro_segments, so a block can never
    drift from the actual music -- it can only show a real chord's image a
    little LONGER than that one chord's own raw span, never independently
    of it."""
    blocks: list[ImageSegment] = []
    pending_start: float | None = None
    pending_key: str | None = None
    pending_end: float | None = None
    for start, end, key in micro_segments:
        if end - start >= min_hold_seconds:
            if pending_start is not None:
                blocks.append(ImageSegment(pending_start, pending_end, pending_key))
                pending_start = None
            blocks.append(ImageSegment(start, end, key))
            continue
        if pending_start is None:
            pending_start, pending_key = start, key
        pending_end = end
        if pending_end - pending_start >= min_hold_seconds:
            blocks.append(ImageSegment(pending_start, pending_end, pending_key))
            pending_start = None
    if pending_start is not None:
        blocks.append(ImageSegment(pending_start, pending_end, pending_key))
    return blocks


def build_image_timeline(
    lines: list[LyricLine],
    chord_track: ChordTrack | None,
    audio_duration: float,
    min_hold_seconds: float = 2.0,
) -> list[ImageSegment]:
    """The full ordered background-image schedule for a song, start to end:
    one segment per sung line's own plausible interval(s) (image keyed to
    that line's text, unchanged from the original per-line behavior), and --
    during instrumental stretches -- one segment per real chord onset UNLESS
    that chord's own span is shorter than min_hold_seconds, in which case it
    merges forward with the chord(s) after it until the combined block
    reaches that minimum (see _merge_into_hold_blocks). build_scene() looks
    this up by time instead of re-deriving the active chord itself, and also
    uses it to find the PREVIOUS segment for the crossfade transition."""
    vocal_intervals = sorted(
        (start, end, line_hash(line.text))
        for line in lines
        for start, end in _plausible_sung_intervals(line)
    )

    def instrumental_blocks(gap_start: float, gap_end: float) -> list[ImageSegment]:
        micro = [
            (start, end, line_hash(caption))
            for start, end, caption in _instrumental_micro_segments(chord_track, gap_start, gap_end)
        ]
        return _merge_into_hold_blocks(micro, min_hold_seconds)

    def extend_into_gap_or_insert(gap_start: float, gap_end: float) -> None:
        # A gap SHORTER than min_hold_seconds gets no segment of its own at
        # all -- hold whatever image is already showing (the previous
        # segment) straight through it, rather than swap to a distinct
        # instrumental image for a moment and swap again just as fast once
        # the next line begins. Real owner complaint, 2026-09-15: a brief,
        # ordinary pause between two sung lines read as chaotic image
        # flicker. _merge_into_hold_blocks already merges short chords
        # WITHIN one gap, but a gap with only a single short micro-segment
        # has nothing there to merge with -- this is what actually prevents
        # that segment from being emitted on its own. Only applies once a
        # real segment already exists to extend (never the leading intro,
        # which has nothing before it to hold).
        if segments and (gap_end - gap_start) < min_hold_seconds:
            segments[-1].end = gap_end
        else:
            segments.extend(instrumental_blocks(gap_start, gap_end))

    segments: list[ImageSegment] = []
    cursor = 0.0
    for start, end, key in vocal_intervals:
        if start > cursor:
            extend_into_gap_or_insert(cursor, start)
        if end > cursor:
            segments.append(ImageSegment(max(start, cursor), end, key))
            cursor = end
    if cursor < audio_duration:
        extend_into_gap_or_insert(cursor, audio_duration)

    return segments


def _segment_index_at(timeline: list[ImageSegment], t: float) -> int | None:
    for i, seg in enumerate(timeline):
        if seg.start <= t < seg.end:
            return i
    return None


def build_scene(
    lines: list[LyricLine],
    t: float,
    chord_track: ChordTrack | None = None,
    window: int = 1,
    audio_duration: float | None = None,
    min_hold_seconds: float = 2.0,
    image_transition_seconds: float = 0.25,
    image_timeline: list[ImageSegment] | None = None,
    lyric_preview_lead_seconds: float = 3.0,
    lyric_chords: bool = False,
    chord_marks: list[list[ChordMark]] | None = None,
) -> Scene:
    """`lyric_chords`: each shown line carries the chord names over its words -- `chord_marks` (song_chord_marks for
    these lines, worked out once per video), else worked out here."""
    if not lines:
        raise ValueError("no lines to build a scene from")

    idx = find_current_line_index(lines, t)
    # During a gap AFTER a line has already been sung -- not before the very
    # first line, that's the intro, handled by current_has_started below --
    # advance to the NEXT line early instead of leaving the finished one as
    # "current" (blanked) with only the line after it visible as "upcoming".
    # That read as the display having jumped ahead to the next line early,
    # for both a song's musical intro and any mid-song instrumental break
    # (owner complaint, 2026-09-15). Reuses the exact same unsung/not-yet-
    # started preview state the intro case already gets right below, rather
    # than a second, inconsistent blanked-current special case. Only
    # advances onto a line with real timing (lines[idx + 1].start_time is
    # not None) -- an untimed line was never reachable via
    # find_current_line_index's own scan either, so this doesn't hand
    # "current" to a line nothing else in this function is prepared for.
    if idx + 1 < len(lines) and lines[idx + 1].start_time is not None:
        plausible_end = _plausible_line_end(lines[idx])
        # Strictly greater-than: AT the exact instant a line's own plausible
        # content ends, it's still that line's own final frame (its scroll
        # animation should read as fully complete, not already reset to the
        # next line's not-yet-started state) -- only once t moves past that
        # instant does the gap actually begin.
        if plausible_end is not None and t > plausible_end:
            idx += 1
    current = lines[idx]

    # Computed up front (not just where Ken Burns pacing already used it below)
    # so the CURRENT line's own text can be blanked during a real instrumental
    # gap too. Real bug, 2026-09-10 ("Wish You Were Here"): a line's forced-
    # alignment end_time stretched to the next real line's start_time 85
    # seconds later (radio-dialogue intro text with nothing to align against
    # until real singing resumed) -- find_current_line_index keys only on
    # start_time, so that stale line just sat on screen the entire gap. This
    # reuses the same plausibility check the Ken Burns pacing below already
    # trusted, rather than adding a second, possibly-inconsistent notion of
    # "are we still in this line."
    in_a_line = _in_a_line(lines, t)
    # Before the very first line has begun (the intro), find_current_line_index
    # still reports index 0 -- but that line is UPCOMING, not stale, so it must
    # show as the preview of what's about to be sung. The blanking below is
    # only for a line that has already started and is now past its real
    # content. Without this distinction the whole intro showed line 2 as
    # "next" while line 1 stayed invisible until its first word popped in
    # (regression from the 2026-09-10 blanking fix, found by code review,
    # 2026-09-14).
    current_has_started = current.start_time is None or t >= current.start_time
    # No lyric text at all during most of an intro or a solo -- both current
    # and upcoming stay hidden until vocals are about to resume, not shown
    # the instant a line finishes (owner request, 2026-09-15: "I don't want
    # the lyric displayed in any just music... in intro and solos no
    # lyrics"). Only gates the case where "current" is itself an upcoming,
    # not-yet-started line (current_has_started False) -- once real singing
    # is underway this never applies, and past the last line there's no
    # start_time left to measure a lead-in against anyway.
    hide_until_vocals_are_close = (
        not current_has_started
        and current.start_time is not None
        and t < current.start_time - lyric_preview_lead_seconds
    )

    scene_lines: list[SceneLine] = []
    if lyric_chords and chord_track is not None and chord_marks is None:
        chord_marks = song_chord_marks(lines, chord_track)
    # Only current (0) and upcoming (+1..+window) lines are shown -- no previous line.
    for offset in range(0, window + 1):
        i = idx + offset
        if not (0 <= i < len(lines)):
            continue
        line = lines[i]
        is_current = offset == 0
        words = []
        stale_finished_line = is_current and current_has_started and not in_a_line
        if not stale_finished_line and not hide_until_vocals_are_close:
            for w in line.words:
                word_sung = bool(is_current and w.start_time is not None and w.start_time <= t)
                words.append(SceneWord(text=w.word, word_active=word_sung))
        chords = chord_marks[i] if lyric_chords and chord_marks is not None and words else []
        scene_lines.append(SceneLine(words=words, is_current=is_current, distance_from_current=offset, chords=chords))

    # Ken Burns progress spans the image's REAL on-screen duration -- until the
    # next line begins, or the song ends for the last line -- not just the
    # current line's own singing window (unchanged from before this merge).
    # This baseline is what still governs a normal instrumental gap with no
    # chord data to further distinguish it.
    kb_start = current.start_time or 0.0
    if idx + 1 < len(lines) and lines[idx + 1].start_time is not None:
        kb_end = lines[idx + 1].start_time
    elif audio_duration is not None:
        kb_end = audio_duration
    else:
        kb_end = None
    if kb_end is None or kb_end <= kb_start:
        kb_end = current.end_time if (current.end_time and current.end_time > kb_start) else kb_start + 1.0

    # The image timeline (one segment per sung line, one per hold-respecting
    # instrumental block -- see build_image_timeline) drives both the
    # instrumental Ken Burns span and the image_key/crossfade below, so a
    # merged hold block's pan covers its WHOLE visible span instead of
    # resetting at each chord absorbed into it.
    timeline = image_timeline
    if timeline is None:
        timeline_duration = audio_duration if audio_duration is not None else t + 1.0
        timeline = build_image_timeline(lines, chord_track, timeline_duration, min_hold_seconds)
    seg_idx = _segment_index_at(timeline, t)

    if not in_a_line and seg_idx is not None:
        # Instrumental with a real timeline segment: pace the pan to that
        # segment's own span instead of the baseline current-to-next-line
        # span, which can be far longer than what's actually being shown
        # right now (real bug, 2026-09-09: a mistimed line's raw end_time
        # stretched that span to ~2 minutes, making the pan read as frozen
        # even after _in_a_line correctly started following the chord).
        segment = timeline[seg_idx]
        kb_start, kb_end = segment.start, max(segment.end, segment.start + 1.0)

    ken_burns_progress = min(max((t - kb_start) / (kb_end - kb_start), 0.0), 1.0)

    scroll_start = current.start_time or 0.0
    plausible_end = _plausible_line_end(current)
    scroll_end = plausible_end if (plausible_end and plausible_end > scroll_start) else scroll_start + 1.0
    scroll_progress = min(max((t - scroll_start) / (scroll_end - scroll_start), 0.0), 1.0)

    if seg_idx is not None:
        image_key = timeline[seg_idx].image_key
    elif in_a_line:
        image_key = line_hash(current.text)
    else:
        image_key = _instrumental_image_key(chord_track or ChordTrack(), t)

    # Crossfade: blend from the PREVIOUS timeline segment's image into this
    # one over image_transition_seconds, starting the instant this segment
    # begins -- capped so the fade can never eat more than 40% of either
    # neighboring segment's own length (a briefly-held image must not spend
    # its whole visible life mid-fade).
    prev_image_key: str | None = None
    image_blend = 1.0
    if seg_idx is not None and seg_idx > 0:
        segment = timeline[seg_idx]
        prev_segment = timeline[seg_idx - 1]
        span = min(
            image_transition_seconds,
            (segment.end - segment.start) * 0.4,
            (prev_segment.end - prev_segment.start) * 0.4,
        )
        if span > 0:
            prev_image_key = prev_segment.image_key
            image_blend = min(1.0, max(0.0, (t - segment.start) / span))

    return Scene(
        lines=scene_lines,
        image_key=image_key,
        ken_burns_progress=ken_burns_progress,
        scroll_progress=scroll_progress,
        prev_image_key=prev_image_key,
        image_blend=image_blend,
    )
