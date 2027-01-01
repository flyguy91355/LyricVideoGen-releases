# New Screen and Time Signature Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** the owner's chosen screen (`reports/new_screen_A_all_rows.png`): one NOW line through every scrolling row, a
scrolling chord row, bar and beat numbers, and a key/tempo/time signature badge.

**Architecture:** `bars.py` turns the beat finder's beats into regular bars. `time_signature.py` checks them against a
published time signature and keeps the answer in the song's folder. `play_screen.py` draws the panel and badge from a list of
rows, so parts 3 and 4 add rows and not a new screen. `assemble_video` picks the new or the old screen.

**Tech Stack:** Pillow, beat-this (already a child process of chord_listen.py), Claude Haiku 5.5 web search.

**Spec:** `docs/superpowers/specs/2026-12-25-accurate-chords-new-screen-design.md`, part 2.

## Global Constraints

- Setting `show_play_screen` ("New play-along screen"), default on. Off gives exactly today's frames.
- NOW at x=430 of 1920, 300 px a second, in every row. Lyrics, yellow chord names, chord chart, CAPO, count-in and support note unchanged.
- Rows never appear or vanish within a song; a row with nothing in the whole song is left out and the others grow.
- Nothing drawn for strum or bass until parts 3 and 4. Lead: the solos that already pass today's check, in their own row.
- Roboto Regular/Medium ship in `lyricvideo/fonts/` with their Apache 2.0 licence.
- A failure here never stops a video. `import lyricvideo.gui` stays light. CLAUDE.md under 40,000 bytes.
- Every frame size scales; nothing assumes 1080p.

## Review Focus

- No beats, or beats too loose for bars: the screen still draws, with no bar lines and no time signature.
- An EASY CHORD version: its song's bars, its own chord shapes, the original key on the badge.
- A chord too short for its name; a very long name (C#m7/G#): nothing overlaps the next chord.
- Count-in (time below zero) and the last seconds: notes and bar lines still in the right places.
- A song with no melody notes and no lead: neck and chord row only, still below the lyrics.

### Task 1: bars

**Files:** create `lyricvideo/bars.py`, `tests/test_bars.py`
**Produces:** `Bars(starts: list[float], beats: list[tuple[float, int]], per_bar: int, fit: float)`;
`find_bars(grid: BeatGrid) -> Bars | None`, `Bars.clear -> bool`, `to_json/from_json`.

Best path over positions in the bar, for 3, 4 and 6 beats a bar: +1 for a heard bar line on beat 1, 0 on the half bar of 4
and 6, -1 elsewhere, -0.5 for a beat 1 with none heard, -2 to break the count. `fit` is that total per bar. Measured on 36
songs: true meter 0.8 to 1.0 for clear songs, wrong meter always below 0.

- [x] Tests: steady 4s; 3s; 6s; half-bar lines heard in 4 stay one bar; one dropped beat restarts the count and moves no other
  bar; random lines are not `clear`; under 8 beats gives None. RED, implement, GREEN, commit.

### Task 2: time signature

**Files:** create `lyricvideo/time_signature.py`, `tests/test_time_signature.py`
**Produces:** `decide(bars, published) -> str` ("4/4", "" when unsure); `published_time_signature(client, title, artist) ->
str | None`; `SongTime(bars: Bars | None, signature: str)`; `song_time_for_render(work_dir, audio_name) -> SongTime`, kept
in `time_signature.json`, never raises, an EASY version uses its song's.

Rules: 4 beats and clear and nothing published against it: 4/4. Published 4/4 with an unclear 4 that beats the others by
0.5: 4/4. 3 or 6 beats: only the published 3/4, 6/8, 9/8 or 12/8 that fits. A disagreement: "". Beats come from
`chord_listens.json`, else the beat finder. An AI song is never looked up. A lookup that failed is tried again next time.

- [x] Tests for each rule and for caching, failure, EASY and AI. RED, implement, GREEN.
- [x] Measure on the 30 chord songs and 10 songs in 3 and 6. Expected: no wrong signature shown. Commit.

### Task 3: the panel

**Files:** create `lyricvideo/play_screen.py`, `lyricvideo/fonts/`, `tests/test_play_screen.py`; modify `lyricvideo/render.py`
(layout value `PLAY_SCREEN`: chord box top 632/1080, content centre 0.415)
**Produces:** `PlayScreen(chord_track, notes, song_time, key, key_label, capo, prefer_flats, frame_size, colours, show_neck,
show_badge)` with `.draw(frame, t, chord_t) -> Image`.

- [x] Tests: `x_at(t, t) == 430`; the same moment has the same x in chord, bar and tab rows; no rows for missing parts;
  rows inside the frame and not overlapping at 720p, 1080p, 1440p; long chord name clipped to its block; no bar lines
  without clear bars; the input frame is not changed; neck lights the chord, or the solo's notes in a solo. RED, implement, GREEN.
- [x] Compare a frame with the mock-up by eye. Commit.

### Task 4: wire it in

**Files:** modify `assemble.py`, `pipeline.py`, `settings.py`, `settings_panel.py`, `settings_preview.py`, their tests, `CLAUDE.md`,
`docs/CLAUDE_HISTORY.md`

- [x] Tests: setting on draws the new screen and neither old bar nor strip; off gives today's calls; the render stage passes the
  song's time; EASY passes the original's; preview follows the box. RED, implement, GREEN, full suite, commit.
- [ ] Render the scratch Pinball Wizard, look at frames, send the owner a one-minute clip. No release without his OK.
