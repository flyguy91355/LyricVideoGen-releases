# Guitar Neck Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put a guitar neck directly above the melody tab strip in every new video. It lights the tab's current note at the same string and fret and marks only the song key's notes.

**Architecture:** A new `lyricvideo/guitar_neck.py` draws the neck from the same `TabNote`s the strip draws (`melody_tab.tab_notes`). `assemble_video` draws it right after the strip when `show_guitar_neck` is on. When the neck shows, the layout functions in `render.py` take a third layout value, `WITH_NECK` (passed in the existing `tab_strip` argument): the chord bar is shorter, the lyrics sit higher, and the strip is drawn slim. Neck off leaves every frame exactly as today.

**Tech Stack:** Python 3.11, Pillow, moviepy 1.0.3 (through `assemble_video`), CustomTkinter (Settings panel), pytest.

**Spec:** `docs/superpowers/specs/2026-12-17-guitar-neck-design.md`

## Global Constraints

- 1080p numbers scale with the frame (`sx = w/1920`, `sy = h/1080`), as `tab_strip.py` does.
- Neck panel 786–951 px. Neck strings first at 802, 23 px apart. Fret numbers centred at 939. Strip top 953 px (slim).
  Chord bar 0.555h–0.725h. Lyrics centre 0.38h.
- Strings and string names line up with the strip: string lines run from x 210 to 1885, names centred at x 184,
  high e on top.
- Neck geometry along x is in fret units: the open strings at u = -0.35, the nut at u = 0, fret f's middle at f - 0.5,
  frets 1–15 (`melody_tab.MAX_FRET`). `x = 210 + (u + 0.7) * (1885 - 210) / 15.75`.
- Key dots: 22 px circles; fill (62, 74, 98), ring (165, 178, 202), letter (245, 247, 252) at 15 px bold.
  The tonic: fill (172, 42, 56), ring (255, 120, 130), white letter.
- Playing note: 32 px circle in `LEAD_COLOR` (lead) or the accent colour (melody), white 3 px ring, white 19 px letter,
  a 5 px glow at alpha 70. It fades linearly over 0.3 s after `end`.
- Note letters: `chord_theory.spell_in_key(pc, "maj", tonic, mode, prefer_flats)`.
- Labels: no capo -> ("KEY OF", "G" / "Em"). Capo n -> ("CAPO n", "G SHAPES"). The second line is red (255, 120, 130),
  shrunk until it fits 150 px. An unknown key gives no label and no key dots.
- `render.py`, `tab_strip.py`, `guitar_neck.py` and `assemble.py` never import `settings.py` (CLAUDE.md rule).
- One commit at the end: the repo hook needs a CLAUDE.md change in every code commit, and CLAUDE.md sits at its
  40,000-byte cap.

## Review Focus

- **Blank or unreadable key** (`ChordTrack().key == ""`, old songs): the neck draws with no dots and no label and
  never raises; the playing note still lights. Test in Task 3.
- **Minor key** ("E minor"): natural-minor dots, "Em" label. Test in Task 3.
- **EASY version** (capo 2, shape key "G major"): frets from the capo, shape names, ("CAPO 2", "G SHAPES"). Tests in
  Tasks 3 and 5.
- **720p frame:** the neck and the slim strip scale, and nothing is drawn outside their bands. Tests in Tasks 2 and 3.
- **Neck on but no tab notes** (melody tab off, or nothing passed): no neck, no slim strip, today's layout. Test in
  Task 5.

---

### Task 1: The with-neck layout in render.py

**Files:**
- Modify: `lyricvideo/render.py:49-54` (constants), `:399-439` (`compute_chord_bar_layout`, `chord_bar_layout`,
  `content_center_y`)
- Test: `tests/test_tab_strip.py` (next to the existing layout tests)

**Interfaces:**
- Produces: `render.WITH_NECK = "neck"`. Every `tab_strip` parameter in render.py now accepts
  `False | True | WITH_NECK` (annotation `bool | str`), and the callers pass it through unchanged.
  `render.NECK_CHORD_BOX_FRAC = (0.555, 0.725)`, `render.NECK_CENTER_FRAC = 0.38`.

- [ ] **Step 1: Write the failing tests**

```python
def test_with_the_neck_the_chord_bar_runs_from_0555_to_0725():
    box = compute_chord_bar_layout((1920, 1080), WITH_NECK)["chord_box"]
    assert (box[1], box[3]) == (int(1080 * 0.555), int(1080 * 0.725))

def test_with_the_neck_the_lyrics_centre_on_038():
    assert content_center_y((1920, 1080), WITH_NECK) == int(1080 * 0.38)
    assert content_center_y((1920, 1080), True) == int(1080 * 0.42)      # tab only: unchanged

def test_with_the_neck_the_count_in_and_start_note_follow(test_font_path):
    # draw_countdown / the start support note centre on 0.38h and stay above the 0.555h chord bar
```

- [ ] **Step 2: Run `.venv/bin/python -m pytest tests/test_tab_strip.py -v`.** Expected: the new tests fail with ImportError on `WITH_NECK`.
- [ ] **Step 3: Add the constants. Pick fractions in the two layout functions with `tab_strip == WITH_NECK` first, then `tab_strip` truthy, then the plain layout. Widen the `tab_strip` annotations in render.py to `bool | str`.**
- [ ] **Step 4: Run all of `tests/test_tab_strip.py` and `tests/test_render*.py`.** Expected: PASS, with the old layout tests unchanged.

### Task 2: The slim tab strip

**Files:**
- Modify: `lyricvideo/tab_strip.py` (geometry constants, `_strip_background`, `draw_tab_strip`)
- Test: `tests/test_tab_strip.py`

**Interfaces:**
- Produces: `draw_tab_strip(frame, notes, sections, t, font_path, *, frame_size, accent_color, panel_color, slim: bool = False)`
  and `SLIM_STRIP_TOP_FRAC = 953 / 1080`.

The full strip keeps today's numbers. The slim strip (1080p, y from the strip's top): first string 26, string gap 17;
string-name font 15; NOW label font 15 at y 17; NOW line from 12 above the first string to 12 below the last; part
label font 20 at y 36 and 62; fret fonts 17 (small) and 20 (playing); box half-height 11, pad 3, note line 4 px.
x numbers stay the same. Hold the two sets as one frozen dataclass `_Geometry` with instances `_FULL` and `_SLIM`.
`_strip_background` gets the geometry as part of its cache key.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_slim_strip_draws_only_from_its_own_top(test_font_path):
    # 1080p blank frame, draw slim; rows < round(1080 * SLIM_STRIP_TOP_FRAC) identical, rows below changed
def test_the_slim_strip_scales_to_720p(test_font_path):
    # same check at (1280, 720): rows < round(720 * SLIM_STRIP_TOP_FRAC) identical
def test_a_lead_note_at_now_is_orange_on_the_slim_strip_too(test_font_path):
    # like the existing full-strip test, but at the slim string y; LEAD_COLOR found near (430 + 6, 953 + 26)
```

- [ ] **Step 2: Run them.** Expected: FAIL (`slim` is an unexpected keyword).
- [ ] **Step 3: Implement.** Use `SLIM_STRIP_TOP_FRAC` for the band top when `slim`, otherwise `TAB_STRIP_TOP_FRAC`.
- [ ] **Step 4: Run `tests/test_tab_strip.py`.** Expected: PASS. The full-strip tests are unchanged.

### Task 3: guitar_neck.py

**Files:**
- Create: `lyricvideo/guitar_neck.py`
- Test: `tests/test_guitar_neck.py`

**Interfaces:**
- Consumes: `tab_strip.TabNote`, `tab_strip.LEAD_COLOR`, `tab_strip.STRING_NAMES`, `tab_strip.STRING_LABEL_COLOR`,
  `tab_strip.STRIP_ALPHA`, `melody_tab.STRINGS`, `melody_tab.MAX_FRET`, `key_estimate.parse_key`,
  `chord_theory.spell_in_key`, `render.load_font`, `render.FRAME_SIZE`, `render.ACCENT_COLOR`.
- Produces:
  - `NECK_TOP_FRAC = 786 / 1080`, `NECK_BOTTOM_FRAC = 951 / 1080`
  - `scale_pitch_classes(tonic: int, mode: str) -> frozenset[int]`: major steps 0 2 4 5 7 9 11; minor 0 2 3 5 7 8 10.
  - `key_spots(tonic: int, mode: str) -> list[tuple[int, int]]`: (string, fret) for frets 0..MAX_FRET whose
    `(STRINGS[string] + fret) % 12` is in the scale. Frets count from the capo, and the key is the shape key, so the
    capo is never added.
  - `neck_label(tonic: int, mode: str, capo: int, prefer_flats: bool) -> tuple[str, str]`
  - `spot_xy(string: int, fret: int, frame_size: tuple[int, int]) -> tuple[float, float]` (frame pixels)
  - `draw_guitar_neck(frame, notes: list[TabNote], t: float, font_path: str, *, key: str | None, capo: int = 0,
    prefer_flats: bool = True, frame_size=FRAME_SIZE, accent_color=ACCENT_COLOR, panel_color=(11, 18, 32)) -> Image.Image`:
    returns a new image; `frame` is not changed. `notes` are sorted by start.

Drawing:
- Only the band from `NECK_TOP_FRAC*h - 10*sy` to `NECK_BOTTOM_FRAC*h` is cropped, composited and pasted back, so the
  playing note's glow may spill 10 px up.
- The still parts are one lru_cached RGBA image per (band size, frame size, font, tonic, mode, capo, prefer_flats,
  panel colour): panel at `STRIP_ALPHA` from 786 down, fretboard fill (30, 36, 50) from 12 above the first string to
  12 below the last, fret wires (118, 126, 140), a nut (225, 225, 225) 7 px wide, inlays (64, 72, 90) r 6 at 3/5/7/9/15
  (between G and D) and 12 (two, between B/G and D/A), strings (150, 156, 168) of width 1.5 + 0.45*string, string
  names, fret numbers 0–15 (15 px; brighter (205, 212, 222) at 3/5/7/9/12/15, else (120, 128, 142)), the label, and
  the key dots.
- Playing notes: every note with `start <= t < end` (full strength), or that ended under 0.3 s ago (faded). The most
  recent is drawn last.
- An unparseable `key`: no dots, no label, and letters on playing notes spelled with sharps.

- [ ] **Step 1: Write the failing tests**

```python
def test_scale_pitch_classes():
    assert scale_pitch_classes(7, "major") == frozenset({7, 9, 11, 0, 2, 4, 6})
    assert scale_pitch_classes(4, "minor") == frozenset({4, 6, 7, 9, 11, 0, 2})

def test_key_spots_mark_only_the_keys_notes():
    spots = key_spots(7, "major")
    assert (0, 3) in spots and (5, 3) in spots      # G on the e and low E strings
    assert (0, 1) not in spots                      # F is not in G major
    assert (1, 0) in spots                          # open B

def test_neck_label():
    assert neck_label(7, "major", 0, True) == ("KEY OF", "G")
    assert neck_label(4, "minor", 0, True) == ("KEY OF", "Em")
    assert neck_label(7, "major", 2, True) == ("CAPO 2", "G SHAPES")
    assert neck_label(10, "major", 0, False) == ("KEY OF", "A#")

def test_the_playing_note_lights_at_the_tabs_string_and_fret(test_font_path):
    # TabNote(1.0, 2.0, string=1, fret=3, part="lead") at t=1.5; pixel at spot_xy(1, 3) offset 11*sx left == LEAD_COLOR
def test_a_melody_note_lights_in_the_accent_colour(test_font_path): ...
def test_a_note_that_ended_fades_and_is_gone_after_03_s(test_font_path):
    # t = end + 0.1: the pixel differs from the no-notes frame; t = end + 0.31: equal to the no-notes frame
def test_the_neck_draws_only_in_its_band(test_font_path):
    # 1080p and 720p: rows above NECK_TOP_FRAC*h - 10*sy and below NECK_BOTTOM_FRAC*h are unchanged
def test_a_blank_key_draws_the_neck_without_dots(test_font_path):
    # key="" and key=None do not raise; a key-dot position (spot_xy(0, 3)) differs from the "G major" frame
def test_the_input_frame_is_not_changed(test_font_path): ...
```

- [ ] **Step 2: Run `.venv/bin/python -m pytest tests/test_guitar_neck.py -v`.** Expected: FAIL (no module).
- [ ] **Step 3: Implement `lyricvideo/guitar_neck.py`.** The test script `~/PlayAlongTabTest/neck_test2.py` (functions
  `long_neck`, `neck_panel`, `draw_neck`) is the reference drawing, with the window code removed: the whole neck
  always shows.
- [ ] **Step 4: Run the tests.** Expected: PASS.

### Task 4: Setting, Settings panel and preview

**Files:**
- Modify: `lyricvideo/settings.py` (field after `show_melody_tab`; `render_kwargs`), `lyricvideo/settings_panel.py:521`,
  `lyricvideo/settings_preview.py`
- Test: `tests/test_settings.py`, `tests/test_settings_panel.py`, `tests/test_settings_preview.py`

**Interfaces:**
- Produces: `Settings.show_guitar_neck: bool = True`. `render_kwargs()` gains `"show_guitar_neck"` and `"prefer_flats"`;
  Task 5's `assemble_video` must accept both.

- [ ] **Step 1: Write the failing tests**

```python
def test_show_guitar_neck_defaults_on_and_round_trips(tmp_path):     # like the show_melody_tab test, incl. wrong type
def test_render_kwargs_carries_the_neck_and_flats():
    assert Settings().render_kwargs()["show_guitar_neck"] is True
    assert Settings(prefer_flats=False).render_kwargs()["prefer_flats"] is False
def test_the_guitar_neck_box_shows_and_changes_the_setting(panel_factory): ...   # label "Show guitar neck"
def test_the_preview_shows_the_neck_only_with_the_tab_on():
    # show_melody_tab on: neck on != neck off; show_melody_tab off: neck on == neck off
```

Add `"show_guitar_neck": True` to the full settings dict near the top of `tests/test_settings_panel.py`, next to
`show_melody_tab`.

- [ ] **Step 2: Run the three test files.** Expected: the new tests fail.
- [ ] **Step 3: Implement.** Field comment: `# the guitar neck above the melody tab (guitar_neck.py; owner, 2026-12-17)`.
  Checkbox: `self._check("show_guitar_neck", "Show guitar neck")`, right after the melody-tab box. Preview: with the
  tab on and the neck on, pass `WITH_NECK` as `tab_strip`, draw the strip with `slim=True`, then
  `draw_guitar_neck(..., key=_PREVIEW_CHORD_TRACK.key, prefer_flats=settings.prefer_flats)`.
- [ ] **Step 4: Run the three files.** Expected: PASS.

### Task 5: Wire the neck into assemble_video

**Files:**
- Modify: `lyricvideo/assemble.py` (signature, after the strip set-up at about line 463, `make_frame`)
- Test: `tests/test_assemble.py` (next to the tab-strip frame tests, about line 1350)

**Interfaces:**
- Consumes: `guitar_neck.draw_guitar_neck`, `render.WITH_NECK`, `draw_tab_strip(..., slim=)`.
- Produces: `assemble_video(..., show_guitar_neck: bool = False, prefer_flats: bool = True)`. The default is False,
  which is today's video. The pipeline passes the Setting through `render_kwargs`.

In `make_frame`: `neck = tab_strip and show_guitar_neck`. `layout = WITH_NECK if neck else tab_strip` goes to
`draw_scene`, `draw_chord_bar`, `draw_support_note` and `draw_countdown`. The strip is drawn with `slim=neck`. Then,
if `neck`, `draw_guitar_neck(frame, strip_notes, T - countdown_duration, font_path, key=chord_track.key,
capo=capo or 0, prefer_flats=prefer_flats, frame_size=..., accent_color=..., panel_color=...)`.

- [ ] **Step 1: Write the failing tests** (extend `_tab_spies` to record `draw_guitar_neck` calls)

```python
def test_with_the_neck_on_the_frame_gets_the_neck_and_the_with_neck_layout(...):
    seen, frame = _render_one_frame(..., 0.3, melody_tab=_a_melody_tab(), show_guitar_neck=True)
    assert seen["bar"] == [WITH_NECK]
    (notes, t), = seen["neck"]                         # same notes as the strip
    assert notes == seen["strip"][0][0] and t == pytest.approx(0.3)
def test_with_the_neck_off_frames_are_todays(...):
    # show_guitar_neck=False: bar [True], no neck call, strip drawn full size
def test_the_neck_needs_tab_notes(...):
    # show_guitar_neck=True with melody_tab None / empty: bar [False], no strip, no neck
def test_an_easy_versions_neck_counts_from_the_capo_and_uses_the_shape_key(...):
    # capo=2, ChordTrack(key="G major"): the neck gets tab_notes(tab, capo=2), capo=2, key="G major"
def test_assemble_video_accepts_every_render_kwarg(...):
    # assemble_video(..., **Settings().render_kwargs()) does not raise TypeError
```

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the full suite: `.venv/bin/python -m pytest tests/ -q`.** Expected: everything passes.

### Task 6: Real renders, docs and release

**Files:**
- Modify: `CLAUDE.md` (the Melody tab bullet, about line 199; trim elsewhere to stay at or under 40,000 bytes), and
  `docs/CLAUDE_HISTORY.md` if more than 15 lines are added
- Release notes: `reports/release_notes_<tag>.txt` (reports/ is gitignored)

- [ ] **Step 1: Render real frames with the app's own render path**, using a throwaway script like
  `~/PlayAlongTabTest/neck_test2.py` but calling the new code with no patches. Check these frames:
  - Wonderful Tonight at 6, 9.68, 15.68, 30 and 140 s: the neck lights the tab's NOW note, with no overlaps.
  - A song with 10 or more chords (two rows of chord charts) at three lyric line changes: lyrics against the charts,
    compared with today's tab layout.
  - An EASY version's frame: capo label and shape letters.
  Fix any overlap before going on.
- [ ] **Step 2: Render a 45 s clip (0–45 s) of Wonderful Tonight with the real code to `reports/neck_final_wonderful-tonight.mp4`.**
  Check it plays, is 45 s long, and has both video and audio.
- [ ] **Step 3: Update CLAUDE.md** in the Melody tab bullet: the neck (`guitar_neck.py`, spec 12-17,
  `Settings.show_guitar_neck`); the layout with the neck (chord bar 0.555–0.725h, lyrics 0.38h, neck 786–951,
  slim strip from 953); `WITH_NECK`. Check with `wc -c CLAUDE.md`: at most 40,000 bytes.
- [ ] **Step 4: Run the full suite again,** then commit the code, tests, spec, plan and CLAUDE.md. Leave out VERSION
  and .gitignore, which aren't ours. Then push `origin main`.
- [ ] **Step 5: Cut the release:** take the next tag from `git ls-remote --tags https://github.com/flyguy91355/LyricVideoGen-releases.git`,
  write owner-facing notes, then run `scripts/cut_release.sh <tag> <notes>`. Check the release exists.

### Task 7: Chords while sung (owner's pick after v2.0.140; spec section "Chords while sung")

**Files:** `lyricvideo/guitar_neck.py`, `lyricvideo/assemble.py`, `lyricvideo/settings_preview.py`, their tests.

**Interfaces:**
- Produces: `guitar_neck.neck_shows_lead(sections, t: float) -> bool` (True only inside a lead section; the count-in,
  t < 0, is judged at t = 0) and `draw_guitar_neck(..., chord: str | None = None,
  chord_color=LYRIC_CHORD_COLOR)` (draws `chord`'s shape, then `notes`).
- assemble: the neck always gets the strip's LEAD notes only; `chord` = the label `current_chord_at(chord_track,
  chord_t)` (N/X -> None) unless `neck_shows_lead(strip_sections, song_t)`.

- [ ] Tests first: C lights A3, D2, G0, B1, e0 in the chord colour and covers the low E's key dot with "×"; G#m
  (base fret 4) lights E4 and A6; "N" and an unknown label draw nothing; `neck_shows_lead` for count-in, lead, melody
  and gaps; assemble passes chord=label in a melody section, None in a lead section, lead notes only; the preview's neck
  band shows the chord colour.
- [ ] Implement, run the touched tests, then the full suite; real frames (Wonderful Tonight sung + solo, La Isla
  Bonita EASY); CLAUDE.md line; commit, push, release.
