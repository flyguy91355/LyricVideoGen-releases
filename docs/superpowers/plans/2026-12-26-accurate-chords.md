# Accurate Chords (Part 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the single chord listen with four listens, a beat grid and published chords fitted to the recording, and ship it only if it beats today's chords on 20 songs.

**Architecture:** Each heavy model runs in its own short-lived process and writes JSON to the song's folder. Pure-Python modules then snap changes to beats, fit published sections, decide each chord and record the evidence. Nothing is wired into the app until the 20-song test passes (Task 8), so a failure there leaves the app exactly as it is.

**Tech Stack:** Python 3.11, crema, lv-chordia 1.1.0 (MIT), beat-this 1.1.0 (code MIT), librosa, numpy, Anthropic web search.

**Spec:** `docs/superpowers/specs/2026-12-25-accurate-chords-new-screen-design.md`, Part 1 and "Rules for all four"

## Global Constraints

- Heavy models run one at a time, each in its own process that ends before the next starts.
- A song stops with a clear message before starting if less than 5 GB is free.
- Published lookup: at most 10 cents a song, logged.
- A published section is used only if its best key beats every other key by at least 0.05 and the shift is the same for the whole song.
- The recording wins where at least three of four listens agree on a different root for a beat or more.
- A chord change within a third of a beat of a beat moves onto it; others stay.
- Results are reused until the audio, lyrics or method version changes.
- A failure never stops a video (only a low-confidence hold does): without the new listens, today's chords are used.
- `import lyricvideo.gui` loads none of torch, tensorflow, crema, lv_chordia, beat_this. Windows must work.
- Don't touch the uncommitted `.gitignore` and `VERSION`. Every code commit needs `CLAUDE.md` staged (40,000-byte cap, 5 bytes free: trim before adding); details go in `docs/CLAUDE_HISTORY.md`.
- Don't install anything into `.venv`, or start a song in the app, while the app is making a video.

## Review Focus

1. **The song isn't in 4/4 or has no steady beat** (rubato intro, live take): chords stay where they were heard; nothing is stretched onto a bad grid. (Task 4)
2. **The published chart is for a capo, a half-step-down tuning, or another version:** a constant shift is accepted; a chart fitting no better than another key is ignored. (Task 6)
3. **A song that changes key part-way:** sections needing different shifts are not used, and the listens decide. (Task 6)
4. **An older finished song is only re-rendered:** its saved chords are not re-detected or renamed. (Task 9)
5. **The internet or a model download is unavailable:** the song still gets made, with a warning naming what was missing. (Tasks 3, 5, 9)

## File map

| File | Responsibility |
|---|---|
| `lyricvideo/chord_theory.py`, `chord_shapes.py`, `key_estimate.py` | new chord names, their notes, spelling, fingerings |
| `lyricvideo/chord_listen.py` (new) | one model on one file, in its own process |
| `lyricvideo/beat_grid.py` (new) | beats, bar lines, tempo, snapping |
| `lyricvideo/published_chords.py` (new) | the web lookup and its saved answer |
| `lyricvideo/chord_fit.py` (new) | lining a published section up to the recording |
| `lyricvideo/chord_decide.py` (new) | choosing each chord, repeats, confidence |
| `lyricvideo/accurate_chords.py` (new) | runs the above in order, caches, falls back |
| `scripts/score_chords.py` (new) | the 20-song test |

---

### Task 1: The new chord names

**Files:** Modify `lyricvideo/chord_theory.py`, `lyricvideo/chord_shapes.py`, `lyricvideo/key_estimate.py`. Test `tests/test_chord_theory.py`, `tests/test_chord_shapes.py`, `tests/test_key_estimate.py`.

**Interfaces — Produces:**
- `QUALITY_INTERVALS` / `QUALITY_SUFFIX` gain `sus2` (0,2,7) "sus2", `sus4` (0,5,7) "sus4", `dim` (0,3,6) "dim", `5` (0,7) "5".
- `parse_chord_label(label) -> tuple[int, str] | None` keeps its shape: `"D/F#"` gives `(2, "maj")`.
- `chord_bass(label: str) -> int | None`: the slash note's pitch class, None without one.
- `simple_label(label: str) -> str`: drops the bass; sus2, sus4 and 5 become major, dim becomes minor; sevenths, "N" and unreadable text unchanged.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("label,parsed,bass,simple", [
    ("Dsus4", (2, "sus4"), None, "D"), ("Asus2", (9, "sus2"), None, "A"),
    ("Bdim", (11, "dim"), None, "Bm"), ("E5", (4, "5"), None, "E"),
    ("D/F#", (2, "maj"), 6, "D"), ("Am7/G", (9, "min7"), 7, "Am7"),
    ("Bbm/Db", (10, "min"), 1, "Bbm"), ("N", None, None, "N"), ("D/H", None, None, "D/H")])
def test_new_names(label, parsed, bass, simple):
    assert (parse_chord_label(label), chord_bass(label), simple_label(label)) == (parsed, bass, simple)

def test_slash_chords_move_and_respell_with_their_bass():
    assert transpose_chord_label("D/F#", 2, "C") == "C/E"
    t = ChordTrack([ChordEvent(0, 1, "D#/G"), ChordEvent(1, 2, "A#sus4")])
    assert [e.label for e in respell_chord_track(t, "Eb major").events] == ["Eb/G", "Bbsus4"]

def test_capo_proof_checks_the_bass():
    a = ChordTrack([ChordEvent(0, 1, "D/F#")])
    assert capo_track_matches(a, ChordTrack([ChordEvent(0, 1, "C/E")]), 2)
    assert not capo_track_matches(a, ChordTrack([ChordEvent(0, 1, "C")]), 2)

def test_every_new_name_has_a_fingering_that_sounds_right():
    for root in range(12):
        for q in ("sus2", "sus4", "dim", "5"):
            for flats in (False, True):
                shape = get_chord_shape(spell(root, q, flats))
                assert sounding(shape) == {(root + i) % 12 for i in QUALITY_INTERVALS[q]}

def test_power_and_sus_chords_do_not_pull_the_key_to_major():
    t = ChordTrack([ChordEvent(i * 2, i * 2 + 2, c) for i, c in enumerate(["E5", "G5", "A5", "Em", "E5"])])
    assert estimate_key_from_chords(t).name == "E minor"
```

  `sounding(shape)` is a test helper: the pitch classes of the unmuted strings (EADGBE = 4,9,2,7,11,4; an open string sounds as 0, a fretted one as `fret + base_fret - 1`). Also test every slash shape in the table: its lowest sounding string is the bass note.

- [ ] **Step 2: Run them:** `.venv/bin/python -m pytest tests/test_chord_theory.py tests/test_chord_shapes.py tests/test_key_estimate.py -q` — the new ones FAIL.
- [ ] **Step 3: Implement.** Split a slash off first in `parse_chord_label`; an unreadable bass makes the whole label unreadable. `transpose_chord_label` and `respell_chord_track` spell the bass with `spell_in_key(bass, "maj", ...)`. In `key_estimate._scored_keys`, add (11, "dim") to `_MAJOR_KEY`; a sus or power chord counts as inside when either triad on its root is, and gives half its time to each of the major and minor home chords. `home_key` treats one as whichever triad the song plays most on that root.
- [ ] **Step 4: Fingerings.** Extract from chords-db `lib/guitar.json` (lowest `baseFret`, as the module's docstring describes) all 12 roots, sharp and flat names, for `sus2`, `sus4`, `dim`, `5`, and every `/X` and `m/X` entry. If an entry's notes fail the tests above, take its next position; a slash entry with none that pass is left out. `get_chord_shape` returns None for the rest; Task 7 then uses the name without the bass.
- [ ] **Step 5: Run the tests again** — PASS, along with `tests/test_chord_diagram.py` and `tests/test_key_decision.py`. Commit: `Chord names: sus, diminished, power and slash chords`.

### Task 2: Everything that reads chord names

**Files:** Modify `lyricvideo/layout.py` (~304), `lyricvideo/youtube_playlists.py:337`, `lyricvideo/pipeline.py` (~2165, ~404), `lyricvideo/chord_gaps.py`. Test their existing test files.

**Interfaces — Consumes:** `simple_label`, `chord_bass`. **Produces:** `simplify_chord_track(track: ChordTrack) -> ChordTrack` in `chord_theory.py` (simple labels; events and times unchanged, equal neighbours NOT merged, so events still line up one for one).

- [ ] **Step 1: Write the failing tests**
  - `test_new_chord_reuses_its_simple_chords_picture`: a folder holding only D's instrumental picture fills "Dsus4" and "D/F#" with a copy, with no purchase; an exact match is still preferred.
  - `test_playlist_counts_simple_chords`: a song of G, G/B, C, Csus2, D counts as 3 chords.
  - `test_easy_version_uses_simple_shapes`: an Eb major song with "Eb/G", "Absus2" gives an EASY track of "D", "G", and `easy_variant_problem` reports no problem for it.
  - `test_legend_shows_new_names`: "Dsus4" and "D/F#" each draw a diagram.
- [ ] **Step 2: Run them** — FAIL.
- [ ] **Step 3: Implement.** `enharmonic_instrumental_captions` also returns the simple chord's captions, last. The playlist counts distinct `simple_label`s. `build_capo_variant` transposes `simplify_chord_track(song.chord_track)`, and both `capo_track_matches` calls compare against that same simplified track. `name_for_root` in `chord_gaps.py` returns the power chord ("E5") when the song never plays a triad on that root and neither third is clearly louder.
- [ ] **Step 4: Run** `tests/ -k "layout or playlist or easy or capo or gaps or legend or neck or thumbnail" -q` — PASS. Commit: `Pictures, playlists and EASY versions understand the new chord names`.

### Task 3: Four listens, each in its own process

**Files:** Create `lyricvideo/chord_listen.py`, `tests/test_chord_listen.py`. Modify `requirements.txt`.

**Interfaces — Produces:**
- `Listen = list[ChordEvent]`, labels in the app's own names (sharps), "N" for none.
- `LISTEN_NAMES = ("lv_mix", "crema_mix", "lv_stem", "crema_stem")`, in order of trust (the trial's ranking).
- `listen_all(mix: Path, stem: Path, include_sevenths: bool) -> dict[str, Listen]`: missing keys for listens that failed.
- `to_app_label(raw: str, include_sevenths: bool) -> str`: "D:maj/3" → "D/F#", "G:sus4(b7)" → "Gsus4", "B:hdim7" → "Bdim", "E:5" → "E5", "A:minmaj7" → "Am", "X" → "N".
- Child: `python -m lyricvideo.chord_listen <crema|lv|beats> <audio> <out.json>`.

- [ ] **Step 1: Write the failing tests:** a table test of `to_app_label` with the values above; `test_listens_run_one_at_a_time` (a fake runner records that no child starts before the last ended); `test_a_failed_listen_is_left_out` (child exits 1 → the other three are returned and the warning names the failed one); `test_child_is_killed_after_30_minutes` (timeout constant 1800); `test_gui_import_stays_light` extended with `lv_chordia` and `beat_this`.
- [ ] **Step 2: Run them** — FAIL.
- [ ] **Step 3: Install.** Add `lv-chordia==1.1.0` and `beat-this==1.1.0` to `requirements.txt` with a dated comment. The dry run on 2026-12-26 adds only those two, `pydub` and `rotary-embedding-torch`. After installing, confirm `pip list` differs only by those four. Read beat-this's own licence statement for its model weights; if it doesn't allow this use, stop and use librosa beats instead.
- [ ] **Step 4: Implement.** Children use `sys.executable` with 2 torch threads. lv-chordia: port the working `~/PlayAlongChordTrial/run_lv.py` with the `full` chord list. Its old weights need `torch.load(weights_only=False)`; first check the five files against sha256 values stored in the module, and refuse others. crema: today's `detect_chords` body, keeping its silence rule. Map quality with `_QUALITY_TO_TRIAD_OR_SEVENTH`, except sus2, sus4, dim and 5 keep their names.
- [ ] **Step 5: Run one real song** (`lane-four-at-dawn`): four listens, peak memory under 4 GB (`/usr/bin/time -v`), and the lv answers match the trial script's on the same file.
- [ ] **Step 6: Run the tests** — PASS. Commit: `Listen to each song's chords four ways, one process at a time`.

### Task 4: Beats and bar lines

**Files:** Create `lyricvideo/beat_grid.py`, `tests/test_beat_grid.py`.

**Interfaces — Produces:** `BeatGrid(beats: list[float], downbeats: list[float])` with `.bpm: float`, `.steady: bool`, `to_json()`, `from_json()`; `find_beats(mix: Path) -> BeatGrid | None`; `snap(events: list[ChordEvent], grid: BeatGrid | None) -> list[ChordEvent]`.

- [ ] **Step 1: Write the failing tests** on a 120 BPM grid (beats every 0.5 s):

```python
def test_snap_moves_only_near_changes():
    out = snap([ChordEvent(0, 2.1, "C"), ChordEvent(2.1, 3.25, "G"), ChordEvent(3.25, 5, "Am")], grid120)
    assert [(e.start, e.end) for e in out] == [(0, 2.0), (2.0, 3.25), (3.25, 5)]
```

  plus: no event ends up empty or reversed when two changes snap to one beat (the shorter is dropped); `grid=None` or `steady=False` returns the events unchanged; `.bpm` is 60 over the median gap; `.steady` is False when more than 20% of gaps differ from the median by over 15%.
- [ ] **Step 2: Run them** — FAIL. **Step 3: Implement** (`beats` child from Task 3, model `final0`, `dbn=False`, CPU). **Step 4: Run** — PASS. Commit: `Find each song's beats and bar lines`.

### Task 5: Look up published chords

**Files:** Create `lyricvideo/published_chords.py`, `tests/test_published_chords.py`.

**Interfaces — Produces:**
- `PublishedSection(first_line: int, last_line: int, chords: list[str], loops: bool)`: line numbers are ours, 0-based; `first_line == last_line + 1` means the instrumental before `first_line`.
- `PublishedChords(sections: list[PublishedSection], sources: list[str], capo: int, notes: str, cost_usd: float)`
- `look_up_chords(client, title, artist, lines: list[str], *, avoid_sites: list[str] = []) -> PublishedChords | None`
- `COST_CAP_USD = 0.10`

- [ ] **Step 1: Write the failing tests** with a fake client: a good reply parses; chords that `parse_chord_label` can't read drop their section only; line numbers outside the song or overlapping an earlier section are dropped; fewer than one cited source gives None; network error, blank reply and bad JSON give None and never raise; `avoid_sites` is passed as `blocked_domains`; `worst_case_cost() <= COST_CAP_USD`, worked out from the token limit, search limit and prices.
- [ ] **Step 2: Run them** — FAIL.
- [ ] **Step 3: Implement,** modelled on `key_research.py`. The prompt numbers our lyric lines and asks for each section's chords as they SOUND (capo and tuning worked in), never from memory, replying only with JSON that uses line numbers and quotes no lyrics. Before writing the call, load the `claude-api` skill for current model ids and prices.
- [ ] **Step 4: Choose the model on real songs.** Try the cheapest current model on Wonderwall, Karma Police, When I Come Around, The Scientist and Clocks. Keep it if at least 4 of 5 return sections matching the trial's key (`~/PlayAlongChordTrial/key.py`, `K`); otherwise use the next model up that fits the cap. Record the results in the module docstring.
- [ ] **Step 5: Run the tests** — PASS. Commit: `Look up each song's published chords`.

### Task 6: Fit published chords to the recording

**Files:** Create `lyricvideo/chord_fit.py`, `tests/test_chord_fit.py`.

**Interfaces — Consumes:** `PublishedSection`, `BeatGrid`. **Produces:** `fit_sections(chroma: np.ndarray, frames_per_second: float, sections: list[PublishedSection], line_times: list[tuple[float, float]], grid: BeatGrid | None) -> list[FittedSection]`; `FittedSection(start: float, end: float, events: list[ChordEvent], shift: int, margin: float)`; `MIN_MARGIN = 0.05`; `music_chroma(stem: Path) -> tuple[np.ndarray, float]`.

- [ ] **Step 1: Write the failing tests** on synthetic chroma built from known chords:
  - `test_right_progression_is_timed`: changes land within 0.2 s of the truth.
  - `test_wrong_key_chart_is_shifted`: a chart one semitone up fits with `shift == 11`.
  - `test_ambiguous_section_is_refused`: flat chroma (margin under 0.05) gives [].
  - `test_sections_must_share_one_shift`: three sections at shift 0 and one at 2 returns only the three; two against two returns [].
  - `test_non_looping_section_plays_once`.
- [ ] **Step 2: Run them** — FAIL.
- [ ] **Step 3: Implement** by porting `align()` and `music_chroma` from `~/PlayAlongChordTrial/key.py`. Try all 12 shifts. Chord templates come from `QUALITY_INTERVALS`, weights root 1, fifth 0.8, others 0.6. A section runs from its first word to the next section's first word, at most 4 s past its last word.
- [ ] **Step 4: Run** — PASS. Commit: `Line published chords up to the recording`.

### Task 7: Decide every chord

**Files:** Create `lyricvideo/chord_decide.py`, `lyricvideo/accurate_chords.py`, `tests/test_chord_decide.py`, `tests/test_accurate_chords.py`.

**Interfaces — Consumes:** Tasks 3–6. **Produces:**
- `decide(listens: dict[str, Listen], fitted: list[FittedSection], grid: BeatGrid | None, duration: float) -> list[Decided]`; `Decided(start, end, label, support: float, source: str)`, source being "published", "recording" or "vote".
- `settle_repeats(decided, sections: list[list[tuple[float, float]]]) -> list[Decided]`: each inner list holds the times of sections with the same words.
- `song_confidence(decided) -> float`: time-weighted mean support, 0 to 1, chord time only.
- `accurate_chord_track(work_dir, mix, stem, song, client, settings) -> tuple[ChordTrack, float] | None`: writes `chord_listens.json`, `published_chords.json`, `chord_evidence.json`; None when fewer than two listens worked.
- `METHOD_VERSION = 1`.

- [ ] **Step 1: Write the failing `decide` tests**
  - Four listens G, chart G → G, "published", support 1.0.
  - Three listens Em, chart G, lasting two beats → Em, "recording". The same for half a beat → G.
  - Two listens Em, chart G → G, "published".
  - No chart, listens G, G, Em, Em → `lv_mix`'s answer. No chart, 3 to 1 → the three.
  - Roots agree but types differ (Dsus4, D, D, D) → D; (Dsus4, Dsus4, D, D) → Dsus4. A sus, dim, 5 or slash name needs two listens or the chart.
  - "D/X" with no fingering → "D".
  - An "N" listen does not count as disagreeing with a chord; the result is N only if every listen that worked says N.
- [ ] **Step 2: Write the failing `settle_repeats` tests:** three choruses, one with a differing chord of lower support → changed; the odd one with higher support → left; sections whose lengths differ by over 10% are not compared.
- [ ] **Step 3: Write the failing `accurate_chord_track` tests** (children and client faked): the second call uses the saved files and starts nothing; a changed audio file (size or bytes), changed lyric words or a raised `METHOD_VERSION` starts again; client None or no chart found still returns a track; one listen left returns None; N over audible music is filled by `chord_gaps` for every song, silence stays N; the BPM comes from the grid when steady, else from today's librosa estimate; our own AI song never triggers a paid lookup (nothing is published), and `ai_song.json`'s requested chords are not used.
- [ ] **Step 4: Run them** — FAIL.
- [ ] **Step 5: Implement.** `decide` cuts time at every change point of the snapped listens and fitted sections, picks each piece, merges equal neighbours, then drops pieces under `settings.min_chord_seconds` into the previous one. Support is the share of the working listens plus the chart (counted as one) that agree on the root. Files are written with `atomic_write_text`.
- [ ] **Step 6: Run** — PASS. Commit: `Decide each chord from the recording and the published charts`.

### Task 8: The 20-song test (decides whether this ships)

**Files:** Create `scripts/score_chords.py`, `tests/test_score_chords.py`. Results: `reports/chord_test_<date>.md`, answer keys in `~/PlayAlongChordTrial/answers/`.

**Interfaces — Consumes:** `accurate_chord_track`, `look_up_chords(avoid_sites=...)`, `fit_sections`. **Produces:** `score(events, answer) -> Score(wrong_seconds, blank_seconds, total_seconds)`, comparing root and major/minor (sus and 5 count as right on root alone).

- [ ] **Step 1: Test and write `score`:** a hand-made 10 s example with 2 s wrong and 1 s blank gives exactly (2, 1, 10).
- [ ] **Step 2: Pick 20 finished songs,** at least 8 hard: Whole Lotta Love and Ain't Talkin' 'Bout Love (heavy), plus down-tuned, sus or slash, and key-change songs. Include two AI songs. List them in the report before scoring anything.
- [ ] **Step 3: Build the answer keys** from sources the app did not use: `avoid_sites` set to the app's own sources. Check each key by hand against a second source and drop a section where they disagree. AI songs have no published chart; report them separately as blanks and agreement only.
- [ ] **Step 4: Run it** in a visible Terminal tab, on copies of each song's saved files in `~/PlayAlongChordTrial`, never writing in `work/`. Report per song: today's and new wrong %, blank %, minutes taken, cost.
- [ ] **Step 5: Gate.** All three must hold: total wrong time at most half of today's; blanks over music 2% or less; no song worse by more than 1 point. If any fails, find the cause, fix it once with a new test, and re-run on all 20. If it still fails, STOP: give the owner the table and don't wire anything in.
- [ ] **Step 6: Set the floor.** `CONFIDENCE_FLOOR` in `accurate_chords.py`: the highest value that holds every song still more than 15% wrong while holding at most 2 of the others. Record how it was chosen. Commit: `Score the new chords on 20 songs`.

### Task 9: Wire it into the app

**Files:** Modify `lyricvideo/pipeline.py` (~1883 and ~1700), `lyricvideo/gui.py:4471` (concern wording), `deep_review/diagnosis.py:104`, `deep_review/runner.py:259`. Test `tests/test_accurate_chords_pipeline.py`.

**Interfaces — Consumes:** `accurate_chord_track`, `CONFIDENCE_FLOOR`. **Produces:** `CHORD_HOLD_PREFIX = "Chord check:"`; `MIN_FREE_GB = 5`.

- [ ] **Step 1: Write the failing tests**
  - `test_new_chords_are_used`, then `settle_song_key` respells them as before.
  - `test_falls_back_to_todays_chords`: None or an exception → today's `detect_chords` plus gap filling, a warning, and the run finishes.
  - `test_low_confidence_song_is_held_before_images`: held with a reason starting "Chord check:", chords saved, no picture bought; Render Anyway then makes the video without detecting again.
  - `test_render_only_keeps_saved_chords`: a start at images or render on an older song leaves its chords byte for byte the same.
  - `test_low_disk_stops_before_any_work`: 4.9 GB free raises a RuntimeError naming the free space.
  - `test_deep_review_skips_chord_holds`.
- [ ] **Step 2: Run them** — FAIL. **Step 3: Implement.** The hold follows `_hold_for_key`, after the key is settled, so the key check still runs. **Step 4: Run** — PASS.
- [ ] **Step 5: Make one real song** end to end into a scratch folder with `run_pipeline(settings=Settings.load())`. Look at frames with a sus, a slash and a power chord: legend, neck, chord bar and names over the lyrics must all be readable. Commit: `Use the accurate chords for every new video`.

### Task 10: Docs, full tests, release

- [ ] **Step 1:** Rewrite `CLAUDE.md`'s detect_chords paragraph within the 40,000-byte cap; put the test table and decisions in `docs/CLAUDE_HISTORY.md`.
- [ ] **Step 2:** Run the full suite in three parallel groups. Expected: 0 failed.
- [ ] **Step 3:** One fresh review of the whole change; fix what it finds and re-run the affected tests.
- [ ] **Step 4:** Commit, push, and cut the next release with `scripts/cut_release.sh`. Confirm Apply Update tells a Windows user about the changed `requirements.txt`.
- [ ] **Step 5:** Tell the owner the before and after numbers in plain words. Remaking songs waits for Part 2, as the spec says.
