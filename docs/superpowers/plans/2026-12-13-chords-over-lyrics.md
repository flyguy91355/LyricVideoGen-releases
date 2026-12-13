# Chords Over Lyrics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Print each chord name above the lyric word it lands on, in yellow, in every new video.

**Architecture:** A pure placement function in `layout.py` turns a lyric line + the chord track into chord marks (word
index, fraction along the word, label); `build_scene` attaches them to each `SceneLine`; `render.draw_scene` draws a
chord row above every lyric row when asked. `assemble_video` and Settings switch it on; the Settings preview shows it.

**Tech Stack:** Python 3.11, Pillow, pytest.

**Spec:** `docs/superpowers/specs/2026-12-13-chords-over-lyrics-design.md`

## Global Constraints

- Colour `#ffd23f` = RGB (255, 210, 63); chord name size `round(lyric_size * 0.72)`; 6 px between a chord name and
  its word row; 10 px minimum between two chord names (all x frame width / 1920).
- Off (the default for `draw_scene`, `build_scene`, `assemble_video`) is pixel-identical to today. Settings default on.
- A change within 0.35 s of a word's start sits on that word; otherwise partway along the word being sung, by time.
- N.C. ("N", "X") is never printed. A song with no real chord gets no chord row.
- `render_kwargs()` gains `show_lyric_chords` and `lyric_chord_color` (RGB); `test_render_kwargs_maps_resolution_and_
  colors` is updated to the new exact dict.
- Every commit stages CLAUDE.md (hook; <= 40,000 bytes). One commit at the end, as for the melody tab.

## Review Focus

- A line that starts during N.C. (a rubato intro) -> no first mark; a later real chord still placed.
- A word with no timing (start_time None) -> ignored when placing; its index still lines up with the scene words.
- Two changes inside one held word -> both printed, the second moved right so they don't overlap.
- A wrapped two-row line -> each row has its own chord row; a mark on a second-row word is drawn above that row.
- The same chord detected twice in a row -> printed once.

---

### Task 1: Chord marks on lyric lines

**Files:**
- Modify: `lyricvideo/layout.py` (new `ChordMark`, `lyric_chord_marks`; `SceneLine.chords`; `build_scene(...,
  lyric_chords: bool = False)`)
- Test: `tests/test_lyric_chords.py` (new)

**Interfaces:**
- Produces: `@dataclass(frozen=True) class ChordMark: word_index: int; fraction: float; label: str`;
  `lyric_chord_marks(line: LyricLine, chord_track: ChordTrack) -> list[ChordMark]` (sorted by (word_index,
  fraction)); `SceneLine.chords: list[ChordMark]` (default empty); `build_scene(..., lyric_chords=False)`.

- [ ] **Step 1: Write the failing tests** (`_line(words: list[tuple[str, float, float]])`, `_track(*(start, end, label))`):
  - `test_a_line_starts_with_the_chord_playing_as_it_begins` — G from 20.4, line at 21.4 -> `[ChordMark(0, 0.0, "G")]`.
  - `test_a_change_near_a_word_start_sits_on_that_word` — Wonderful Tonight line 1 data (It's 21.42, late 21.72, in
    22.22, the 22.34, evening 23.06-26.44; G 20.43, D 22.94, C 25.45) -> marks G@0 0.0, D@4 0.0, C@4 ~0.71.
  - `test_a_change_right_at_the_first_word_replaces_the_line_start_chord` — G until 21.5, D from 21.5, first word
    21.42 -> only `ChordMark(0, 0.0, "D")`.
  - `test_no_chord_is_printed_for_n_c` — N over the line start, then C mid-line -> only the C mark.
  - `test_the_same_chord_twice_in_a_row_is_printed_once` — G 20-22, G 22-24 over one line -> one G mark.
  - `test_untimed_words_are_skipped_but_indexes_still_match` — a middle word with start_time None; the change after
    it lands on the right index.
  - `test_build_scene_attaches_marks_only_when_asked` — `build_scene(lines, t, chord_track=...)` lines have `chords
    == []`; with `lyric_chords=True` the current and next lines carry their marks; a hidden line (no words) none.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_lyric_chords.py -q` — Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** in `layout.py`. Changes in `(first_word_start + 0.05, line_end)`; line_end = line.end_time
  or the last timed word's end; the word being sung = last timed word whose start <= change; fraction = (change -
  word.start) / (end - word.start), end = word.end if it is after the change, else line_end; clamped to [0, 1].
- [ ] **Step 4: Run** the same command — Expected: PASS.

### Task 2: Drawing the chord row

**Files:**
- Modify: `lyricvideo/render.py` (`LYRIC_CHORD_COLOR = (255, 210, 63)`, `LYRIC_CHORD_SIZE_FRAC = 0.72`,
  `_LYRIC_CHORD_GAP = 6`; `draw_scene(..., lyric_chords: bool = False, lyric_chord_color=LYRIC_CHORD_COLOR)`;
  `_rows_and_block_height` / `_draw_line_words` take an optional chord band height and the line's marks)
- Test: `tests/test_lyric_chords.py`

**Interfaces:**
- Consumes: `SceneLine.chords`, `ChordMark`.
- Produces: `draw_scene(..., lyric_chords=False, lyric_chord_color=(255, 210, 63))`.

- [ ] **Step 1: Write the failing tests** (black 1920x1080 background, the test font):
  - `test_without_lyric_chords_the_frame_is_unchanged` — a scene WITH marks drawn with `lyric_chords=False` equals the
    same scene without marks, pixel for pixel.
  - `test_chord_names_are_yellow_and_sit_above_their_word` — mark D on word 2: yellow pixels exist only in the band
    above the text rows, and their left edge is within 4 px of word 2's left edge (computed with the same font).
  - `test_two_changes_in_one_word_do_not_overlap` — marks (0, 0.0, "G") and (0, 0.05, "Em"): the two labels' yellow
    column ranges do not intersect.
  - `test_every_line_keeps_its_chord_row_so_nothing_jumps` — with `lyric_chords=True`, a line with no marks has its
    text at the same y as the same line with marks.
  - `test_a_mark_on_a_wrapped_lines_second_row_is_drawn_above_that_row` — a line wider than 92% of the frame; a mark
    on its last word: yellow pixels sit between the two text rows.
- [ ] **Step 2: Run** — Expected: FAIL (unexpected keyword `lyric_chords`).
- [ ] **Step 3: Implement.** Each row is a unit of band (chord font ascent+descent + gap) + text row; the block centred
  on the line's y as today; chord x = word left + fraction x word width, then max(that, previous label right + 10).
- [ ] **Step 4: Run** `pytest tests/test_lyric_chords.py tests/test_render.py tests/test_tab_strip.py -q` — PASS.

### Task 3: Switching it on (assemble, Settings, panel, preview)

**Files:**
- Modify: `lyricvideo/assemble.py` (`show_lyric_chords: bool = False`, `lyric_chord_color=(255, 210, 63)`; on only
  when the track has a real chord; passed to the make_frame `build_scene` and `draw_scene`)
- Modify: `lyricvideo/settings.py` (`show_lyric_chords: bool = True`, `lyric_chord_color: str = "#ffd23f"`, both in
  `render_kwargs`), `lyricvideo/settings_panel.py` (`_check("show_lyric_chords", "Chord names over lyrics")` under
  Chord bar; `_color("lyric_chord_color", "Chord names over lyrics")` with the colours),
  `lyricvideo/settings_preview.py` (sample marks G over "Sample", D over "lyric" when on)
- Test: `tests/test_assemble.py`, `tests/test_settings.py`, `tests/test_settings_panel.py`,
  `tests/test_settings_preview.py`

- [ ] **Step 1: Write the failing tests:**
  - assemble: `test_lyric_chords_reach_the_scene_and_drawing` (spy on draw_scene: `lyric_chords=True`, the colour, the
    scene's current line has marks from the chord_track given — an EASY version's shapes come through as given);
    `test_a_song_with_no_chords_gets_no_chord_row` (only "N" events -> `lyric_chords=False`).
  - settings: `test_chord_names_over_lyrics_are_on_and_yellow_by_default` (render_kwargs: True, (255, 210, 63));
    the updated exact dict test.
  - panel: `_raw_defaults` gains both fields; `test_the_lyric_chords_box_and_colour_change_the_settings`.
  - preview: `test_render_preview_frame_shows_chord_names_only_when_on` (yellow pixels present only when on).
- [ ] **Step 2: Run** them — Expected: FAIL.
- [ ] **Step 3: Implement** as listed under Files.
- [ ] **Step 4: Run** `pytest tests/test_assemble.py tests/test_settings*.py tests/test_lyric_chords.py -q` — PASS.

### Task 4: A real song, docs, release

- [ ] Render Wonderful Tonight to `reports/chords_over_lyrics_preview.mp4` (its saved data, `assemble_video` with
  the owner's Settings and its melody tab); check frames: verse, "evening" (D and C), wrapped/long line if any, the
  line scrolling up at its end (clear of the chord chart), the count-in.
- [ ] CLAUDE.md: one line in the render section (<= 40,000 bytes); CLAUDE_HISTORY entry if > 15 added lines.
- [ ] Full suite in the background; one commit (spec, plan, code, tests, CLAUDE.md); push;
  `scripts/cut_release.sh v2.0.137 <notes>`.
