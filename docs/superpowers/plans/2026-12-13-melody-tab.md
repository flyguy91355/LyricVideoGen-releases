# Melody Tab Strip Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A scrolling guitar-tab strip at the bottom of every new video: the sung melody while words are sung, the lead
guitar in breaks of 4 s or more, each part shown only when its notes pass a check.

**Architecture:** `lyricvideo/melody_tab.py` finds and checks the notes (Basic Pitch, pYIN, Demucs 6-stem for breaks)
and caches them in the song folder; `lyricvideo/tab_strip.py` draws the strip; `render.py` gains a raised layout used
only when a strip is drawn; `assemble_video(melody_tab=...)` and `run_pipeline` wire it in behind `show_melody_tab`.

**Tech Stack:** Python 3.11, basic-pitch 0.4.0 (ONNX model on CPU), librosa pYIN, Demucs `htdemucs_6s`, Pillow, moviepy 1.0.3.

**Spec:** `docs/superpowers/specs/2026-12-13-melody-tab-design.md`

## Global Constraints

- Frame 1920×1080 default; every position is a fraction of the frame size.
- Raised layout: chord box 0.575h–0.800h (same widths/margins), lyrics/count-in/support-note centre 0.42h, strip 0.815h–1.0h.
- No strip (setting off, or no notes passed): every frame pixel-identical to today's.
- Lead gap 4.0 s; sung stretch = word start −0.15 s … word end +0.3 s.
- Melody check: pYIN hears the same note (rounded MIDI) on ≥ 85% of the notes it can judge (≥ 3 voiced frames).
- Never raises out of the render: any tab failure = one warning, the video without the strip.
- `import lyricvideo.gui` must not import basic_pitch, onnxruntime, tensorflow or librosa (imports inside functions).
- Fret numbers count from the capo; frets 0–15; standard tuning e B G D A E = MIDI 64 59 55 50 45 40.
- CLAUDE.md ≤ 40,000 bytes (hook); >15 added CLAUDE.md lines needs docs/CLAUDE_HISTORY.md staged.

## Review Focus

- A song with no words at all (instrumental) → one lead section over the whole song; no melody check.
- A break played on harmonica/sax/piano → that break stays empty (lead check), the rest of the strip still shows.
- An EASY CHORD version → reads its song's `melody_tab.json`; frets counted from the capo; a note below the capo'd
  low E is raised an octave, never a negative fret.
- A song folder whose vocal stem is gone (old songs, cleaned folders) → no strip, one warning, video still made.
- The count-in (negative song time) and the outro → strip shows the NOW line and approaching notes, no crash.

---

### Task 1: Notes logic (pure functions)

**Files:** Create `lyricvideo/melody_tab.py`; Test `tests/test_melody_tab.py`

**Interfaces — Produces:**
- `@dataclass(frozen=True) Note(start: float, end: float, midi: int, strength: float, part: str = "melody")`
- `@dataclass(frozen=True) Section(start: float, end: float, part: str)` — part "melody" | "lead"
- `song_sections(word_times: list[tuple[float, float]], song_end: float, lead_gap: float = 4.0) -> list[Section]`
- `one_line(notes: list[Note]) -> list[Note]`
- `fix_octave_jumps(notes: list[Note]) -> list[Note]`
- `melody_agreement(notes: list[Note], times: np.ndarray, midi_f0: np.ndarray) -> tuple[float, int]` (share, judged)
- `trim_to_lead_range(notes: list[Note]) -> list[Note]` (median −9 … +12)
- `lead_section_passes(...)` — the measured lead check (values in Step 5 below)
- `place_on_neck(midis: list[int], capo: int = 0) -> list[tuple[int, int]]` — (string index 0=high e, fret from capo)

- [ ] **Step 1: Failing tests** — `test_sections_split_on_a_four_second_gap_without_singing` (words (1,2),(2.2,3),(9,10),
  end 20 → melody 0.85–3.3, lead 3.3–8.85, melody 8.85–10.3, lead 10.3–20, lead 0–0.85 dropped as < 4 s… see Step 2
  rule), `test_a_song_with_no_words_is_one_lead_section`, `test_one_line_keeps_the_stronger_of_two_overlapping_notes`,
  `test_one_line_drops_notes_shorter_than_90_ms`, `test_an_isolated_octave_jump_is_moved_back`,
  `test_a_real_octave_leap_that_stays_is_kept`, `test_agreement_counts_only_judgeable_notes`,
  `test_lead_notes_far_outside_the_solo_range_are_dropped`, `test_low_notes_prefer_low_frets_and_stay_on_one_area`,
  `test_frets_count_from_the_capo_and_never_go_negative`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_melody_tab.py -q` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** Ports of `~/PlayAlongTabTest/transcribe.py` (`one_line`, `place_on_neck` with the same
  costs: fret×0.25, jump + 0.3×string change + 2 if jump > 4, open string free only when max(f, pf) ≤ 5) and
  `merge_parts.py` (sections). Sections: sung stretches merged when the gap < lead_gap; every gap ≥ lead_gap (including
  before the first word and after the last) is a lead section; shorter gaps belong to the neighbouring melody section.
  Octave fix: a note ≥ 10 semitones from BOTH neighbours (within 1.0 s each) in the same direction moves 12 toward them.
  Capo: tuning + capo; a pitch below the lowest open string is raised by octaves; above fret 15 lowered.
- [ ] **Step 4: Run** the same command — Expected: PASS. Commit `Melody tab: notes, sections and frets`.
- [ ] **Step 5: Lead check** — failing test(s) for the measured rule, implement, pass, commit.

### Task 2: Finding the notes in a song, cached

**Files:** Modify `lyricvideo/melody_tab.py`, `requirements.txt`; Test `tests/test_melody_tab.py`

**Interfaces — Produces:**
- `MELODY_TAB_FILE = "melody_tab.json"`, `MELODY_TAB_VERSION = 1`
- `@dataclass MelodyTab(sections: list[Section], notes: list[Note], melody_agreement: float | None, lead_kept: int, lead_dropped: int)`
- `melody_tab_for_render(work_dir: Path, lines: list[LyricLine], audio_name: str, *, finder=None) -> MelodyTab | None`
  — never raises; song folder = `models.original_song_dir(work_dir)`; vocals = `<song>/htdemucs/<audio stem>/vocals.wav`,
  audio = `<song>/<audio_name>`; reuses `melody_tab.json` when its fingerprint (version, vocals size+mtime_ns, audio
  size+mtime_ns, sha1 of the word times to the ms) matches; otherwise builds and writes it atomically.
- `build_melody_tab(lines, vocals_path, audio_path, *, notes_in=..., pitch_track=..., separate_breaks=...) -> MelodyTab`
  with injectable heavy parts: `notes_in(wav, lo_hz, hi_hz) -> list[Note]` (Basic Pitch ONNX, onset 0.5, frame 0.3,
  min 90 ms, melodia_trick; vocals 80–1000 Hz, guitar 150–1400 Hz), `pitch_track(wav) -> (times, midi_f0)` (librosa
  pYIN 22050 Hz, fmin 70, fmax 900, frame 2048), `separate_breaks(audio_path, sections, tmp_dir) -> list[(Section, guitar_wav, stems_rms)]`
  (ffmpeg cuts with exact paths, ONE `python -m demucs -n htdemucs_6s -d compute_device()` call, `_run_demucs`).

- [ ] **Step 1: Failing tests** with fakes: `test_melody_notes_outside_sung_sections_are_left_out`,
  `test_a_melody_that_fails_the_second_opinion_is_left_out_entirely`, `test_a_break_that_fails_the_lead_check_stays_empty`,
  `test_the_tab_is_reused_while_its_inputs_are_unchanged`, `test_changed_word_times_build_it_again`,
  `test_an_easy_version_reads_its_songs_tab`, `test_a_missing_vocal_stem_gives_no_tab_and_does_not_raise`,
  `test_any_error_while_finding_notes_gives_no_tab`, `test_importing_the_gui_does_not_load_basic_pitch` (subprocess
  checking `sys.modules`).
- [ ] **Step 2: Run** — Expected: FAIL. **Step 3: Implement** (+ `basic-pitch==0.4.0` in requirements.txt; install in
  `.venv` with `pip install basic-pitch==0.4.0`, then `pip check`). **Step 4: Run** — Expected: PASS. Commit
  `Melody tab: find the notes once per song`.

### Task 3: The raised layout and the strip drawing

**Files:** Modify `lyricvideo/render.py`; Create `lyricvideo/tab_strip.py`; Test `tests/test_tab_strip.py`, `tests/test_render.py`

**Interfaces — Produces:**
- `render.compute_chord_bar_layout(frame_size, tab_strip: bool = False)`; `render.content_center_y(frame_size, tab_strip=False) -> int`
- `tab_strip=False` kwarg on `draw_scene`, `draw_chord_bar`, `draw_countdown`, `draw_support_note` (count-in, start and
  end notes and lyrics centre at `content_center_y`; `_support_note_card` limits use the raised chord top).
- `tab_strip.draw_tab_strip(frame, notes: list[TabNote], sections, t: float, font_path, *, frame_size, accent_color, panel_color, panel_alpha) -> Image`
  where `TabNote(start, end, string, fret, part)`; `melody_tab.tab_notes(tab, capo) -> list[TabNote]`.

- [ ] **Step 1: Failing tests:** `test_raised_chord_box_is_0575_to_0800` ((120, 621, 1800, 864) at 1080p),
  `test_default_layout_is_unchanged`, `test_lyrics_centre_moves_up_only_with_the_strip`,
  `test_strip_draws_only_in_the_bottom_band`, `test_label_says_lead_guitar_in_a_lead_section`,
  `test_the_note_at_now_is_highlighted`, `test_notes_scroll_left_as_time_passes`, `test_strip_at_720p_scales`.
- [ ] **Step 2–4:** run (FAIL), implement (drawing per the spec: NOW line at 22% width, 300 px/s at 1920 scaled,
  labels SUNG MELODY / LEAD GUITAR, melody accent, lead (255,150,50), upcoming lead (255,205,160), past dim; static
  background cached; fonts via `render.load_font`), run (PASS + existing render tests). Commit
  `Melody tab: raised layout and the strip`.

### Task 4: Frames with the strip

**Files:** Modify `lyricvideo/assemble.py`; Test `tests/test_assemble.py`

**Interfaces — Consumes:** Task 1–3. **Produces:** `assemble_video(..., melody_tab: MelodyTab | None = None)`.

- [ ] **Step 1: Failing tests:** `test_frames_with_a_melody_tab_draw_the_strip_and_raise_the_chord_bar`,
  `test_frames_without_a_melody_tab_are_unchanged` (spy: draw_chord_bar gets tab_strip False; no strip call),
  `test_easy_version_strip_counts_frets_from_the_capo`.
- [ ] **Step 2–4:** run, implement (`tab_notes(melody_tab, capo or 0)` once; per frame `song_t`), run. Commit.

### Task 5: Setting, pipeline, preview

**Files:** Modify `lyricvideo/settings.py`, `lyricvideo/settings_panel.py`, `lyricvideo/pipeline.py`,
`lyricvideo/settings_preview.py`; Tests `tests/test_settings.py`, `tests/test_settings_panel.py`, `tests/test_pipeline*.py`

- [ ] `Settings.show_melody_tab: bool = True`; checkbox "Show melody tab (bottom)" under Chord bar.
- [ ] `run_pipeline`: read the flag before an EASY version drops its settings; in the render stage, when on, log
  "Finding the melody notes for the tab…", `melody_tab_for_render(work_dir, song.lines, Path(audio_path).name)`, pass
  `melody_tab=` to assemble_video.
- [ ] Settings preview: with the box on, a short sample strip and the raised layout.
- [ ] Tests: `test_show_melody_tab_defaults_on`, panel field list, `test_render_finds_the_melody_tab_when_on`,
  `test_render_skips_it_when_off`, `test_a_tab_failure_still_makes_the_video`. Commit.

### Task 6: One real song, docs, release

- [ ] Render Wonderful Tonight to `reports/melody_tab_preview.mp4` from its saved data (the real video untouched); check
  frames at a melody moment, the solo, the count-in and the end note; send it to the owner.
- [ ] CLAUDE.md (render section, one paragraph; trim to stay ≤ 40,000 bytes), CLAUDE_HISTORY if needed.
- [ ] Full suite in the background; commit; push; `scripts/cut_release.sh v2.0.136 <notes>`.
