# Song-matched gear links Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every video description gets up to 5 Amazon gear links matched to its song (plus an Amazon Music trial line), from one owner-approved list, with the paid-link disclosure right above them.

**Architecture:** A new `lyricvideo/gear_links.py` loads the list, picks the least-used products per group for a video, saves the picks in the video's folder, and builds the text block. One Claude (Sonnet) call per song, cached in its song_info.json, says which instrument carries it. `youtube_schedule` places the block between the song description/key note and the support template's bottom block; `schedule_upload` and `scripts/update_support_description.py` both use it.

**Tech Stack:** Python 3.11, anthropic SDK (faked in tests), pytest.

**Spec:** `docs/superpowers/specs/2026-12-12-gear-links-design.md`

## Global Constraints

- List file: `~/.playalongvideoproduction/gear_links.json`, `{"links": [{"group": ..., "label": ..., "url": ...}]}`.
- Groups exactly: `capo`, `acoustic`, `electric`, `keys`, `harmonica`, `everyone`, `music_trial`.
- A usable URL starts `https://www.amazon.com/` or `https://amazon.com/` and carries a `tag=` query parameter.
- Header line exactly: `🎸 Gear for playing along, picked for this song`, then the owner's why-line (`GEAR_INTRO`, ending with Amazon's required sentence).
- EASY capo label exactly: `Capo (this version uses one, on fret {n})`.
- At most 5 gear links per video, plus the `music_trial` line.
- Order in a description: template top, song description (with EASY line), 📌 key note, gear block, template bottom (Ko-fi, thank-you).
- YouTube's description limit: 5,000 bytes (UTF-8). Over it -> no gear block, with a warning.
- No list file / empty / unreadable -> no gear block anywhere; nothing else changes. A gear problem never fails an upload.
- `--dry-run` of the updater writes nothing (no picks, no song_info cache).
- Instrument model: `claude-sonnet-5` (was Haiku; changed after a live check), thinking off, via `youtube_metadata._ask_for_fields`.

## Review Focus

1. A corrupt or hand-mangled `gear_links.json` (not JSON, `links` not a list, an entry missing a field) -> warning, bad entries skipped, never a crash.
2. Running the updater twice -> the second run changes nothing (no duplicated gear block).
3. A video with a 📌 key note -> note stays right after the description, gear after it, Ko-fi last.
4. Claude failing (raises) for the instrument -> upload proceeds with the general list, nothing cached.
5. A song whose saved pick was removed from the list -> only that slot is refilled; the other links stay.

---

### Task 1: Gear list, picker and block (`gear_links.py`)

**Files:**
- Create: `lyricvideo/gear_links.py`
- Test: `tests/test_gear_links.py`

**Interfaces:**
- Produces:
  - `GEAR_LINKS_FILE: Path`, `PICKED_FILE = "gear_links_picked.json"`, `GEAR_HEADER`, `GROUPS`, `INSTRUMENT_GROUPS = ("acoustic", "electric", "keys")`, `MAX_LINKS = 5`
  - `@dataclass(frozen=True) class GearLink: group: str; label: str; url: str`
  - `load_gear_links(path: Path = GEAR_LINKS_FILE) -> list[GearLink]`
  - `usage_counts(work_root: Path) -> collections.Counter[str]` (url -> videos showing it; reads `*/PICKED_FILE` and `*/easychords/PICKED_FILE`)
  - `pick_links(links, *, instrument: str | None, harmonica: bool, easy: bool, usage: Counter, keep: list[GearLink] = ()) -> list[GearLink]`
  - `gear_block(picks: list[GearLink], trial: GearLink | None, capo_fret: int | None) -> str`
  - `split_gear_block(text: str) -> tuple[str, str]` ((block, text without it); block "" if none)

- [ ] **Step 1: Write the failing tests** in `tests/test_gear_links.py`:
  - `test_the_list_keeps_only_tagged_amazon_links_in_known_groups` -- file with a good entry, a non-Amazon URL, an untagged Amazon URL, group "drums", a missing label -> `[good]`.
  - `test_no_file_a_broken_file_or_a_wrong_shape_gives_no_links` -- missing path, `"not json"`, `{"links": 5}`, `[]` -> `[]` each.
  - `test_an_easy_video_gets_the_capo_first_then_its_instrument_then_everyday_gear` -- list: 2 capo, 3 acoustic, 1 harmonica, 4 everyone; `pick_links(..., instrument="acoustic", harmonica=True, easy=True, usage=Counter())` -> groups `["capo", "acoustic", "acoustic", "harmonica", "everyone"]`, all urls distinct.
  - `test_the_least_shown_product_is_picked_first_ties_go_to_list_order` -- usage gives acoustic A=3, B=0, C=0 -> the two acoustic picks are B, C.
  - `test_no_instrument_known_fills_with_everyday_gear_and_never_repeats` -- `instrument=None, harmonica=False, easy=False`, 3 everyone items -> those 3 only (fewer than 5 when the list is short).
  - `test_kept_picks_stay_and_only_the_missing_slot_is_filled` -- keep = [acoustic A, everyone X] with X's slot needing 3 more -> result keeps A and X, adds by least use.
  - `test_usage_counts_every_video_folder_including_easy_versions` -- two song folders + one `easychords` with picked files -> counts.
  - `test_the_block_has_the_disclosure_header_the_capo_fret_and_the_trial_last` -- exact text:
    ```
    🎸 Gear for playing along, picked for this song
    <GEAR_INTRO: why the links are there, ending with Amazon's required sentence>
    Capo (this version uses one, on fret 2): https://www.amazon.com/dp/C1?tag=t-20
    Clip-on tuner: https://www.amazon.com/dp/T1?tag=t-20
    Try Amazon Music Unlimited free: https://www.amazon.com/music/unlimited?tag=t-20
    ```
  - `test_no_picks_and_no_trial_is_no_block` -> `gear_block([], None, None) == ""`.
  - `test_split_gear_block_takes_out_only_the_gear_paragraph` -- "Desc\n\n📌 note\n\n<block>\n\n☕ Tips" -> (block, "Desc\n\n📌 note\n\n☕ Tips").

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_gear_links.py -q` -- Expected: FAIL (module missing).

- [ ] **Step 3: Implement** `lyricvideo/gear_links.py`. Quotas: capo 1 if `easy`; instrument group 2 if known; harmonica 1 if `harmonica`; `everyone` fills to `MAX_LINKS`. A kept pick counts toward its own group's quota; a kept pick of a group with no quota still stays. Within a group, choose by `(usage[url], list index)`, adding 1 to a local copy of usage per pick. Output order: capo, instrument, harmonica, everyone (kept ones in that order too). Warnings via `print(..., file=sys.stderr)`.

- [ ] **Step 4: Run** the same command -- Expected: PASS.

- [ ] **Step 5: Commit** (with Tasks 2-3, see Task 3).

### Task 2: The song's instrument, asked once (`classify_instrument`, `song_instrument`, `gear_block_for_video`)

**Files:**
- Modify: `lyricvideo/youtube_metadata.py` (add `classify_instrument` after `classify_genres`)
- Modify: `lyricvideo/gear_links.py`
- Test: `tests/test_gear_links.py`

**Interfaces:**
- Consumes: Task 1's names; `youtube_metadata._ask_for_fields`; `models.original_song_dir`, `models.atomic_write_text`; `chord_theory.load_easy_chord_capo_marker` (`capo_fret`).
- Produces:
  - `classify_instrument(anthropic_client, song_title: str, artist: str, style_hint: str = "", model: str = "claude-sonnet-5") -> tuple[str | None, bool]` -- reply lines `INSTRUMENT: acoustic guitar|electric guitar|piano` and `HARMONICA: yes|no`; maps to `"acoustic"/"electric"/"keys"`; an unrecognized answer or `MetadataGenError` -> `(None, False)`; API errors propagate.
  - `song_instrument(song_dir: Path, anthropic_client, *, save: bool = True) -> tuple[str | None, bool]` -- cached as `gear_group` / `harmonica` in song_info.json (written like `youtube_playlists._save_genres`: fresh read, only when it has a title, atomic); asks only when not cached and a client is given; any exception -> `(None, False)`, nothing cached. Style hint for our AI songs: `ai_song.json` `prompt` (else `style`).
  - `gear_block_for_video(work_dir: Path, anthropic_client, *, save: bool = True, links_path: Path = GEAR_LINKS_FILE) -> str` -- loads the list (empty -> ""), reads saved picks (urls) from `work_dir/PICKED_FILE` and keeps those still listed, picks the rest with `usage_counts(work root)`, saves the picks when `save` and they changed, returns `gear_block(...)`; never raises (warns and returns "").

- [ ] **Step 1: Write the failing tests:**
  - `test_the_instrument_is_asked_once_and_saved_with_the_song` -- fake client answering `INSTRUMENT: piano\nHARMONICA: no` -> `("keys", False)`; song_info gains `gear_group: "keys"`, keeps `title`; second call with a client that raises -> same answer, no call.
  - `test_a_failed_or_unclear_answer_is_not_saved` -- client raising `RuntimeError` -> `(None, False)` and song_info unchanged; answer `INSTRUMENT: banjo` -> `(None, False)`.
  - `test_an_easy_version_uses_its_songs_instrument_and_its_capo_fret` -- song folder with `gear_group: acoustic`, `easychords/easy_chord_capo.json` with `capo_fret: 2`, list file -> block starts with the header, then the capo line with fret 2, then 2 acoustic links.
  - `test_a_video_keeps_its_links_when_products_are_added_later` -- first call saves picks; add products to the list; second call -> same block.
  - `test_a_removed_product_is_replaced_and_the_others_stay` -- remove one picked url from the list -> only that line differs.
  - `test_dry_run_writes_no_picks_and_no_instrument` -- `save=False` -> no `PICKED_FILE`, song_info unchanged.
  - `test_no_list_means_no_block_and_no_claude_call` -- missing list, client that raises -> `""`.

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_gear_links.py -q` -- Expected: the new tests FAIL.

- [ ] **Step 3: Implement** `classify_instrument` (max_tokens 60) and the two functions in `gear_links.py`.

- [ ] **Step 4: Run** the same command -- Expected: PASS.

### Task 3: The block in every description (upload and updater)

**Files:**
- Modify: `lyricvideo/youtube_schedule.py` (`render_description`, `assemble_description`, `rerender_description`, `schedule_upload` ~line 573)
- Modify: `scripts/update_support_description.py` (`new_description`, `main`)
- Test: `tests/test_youtube_schedule.py`, `tests/test_update_support_description.py`

**Interfaces:**
- Consumes: `gear_links.gear_block_for_video`, `gear_links.split_gear_block`.
- Produces:
  - `render_description(template: str, description: str, gear: str = "") -> str`
  - `assemble_description(template: str, body: str, note: str = "", gear: str = "") -> str` -- parts `(top, body, note, gear, bottom)`; when the result is over 5,000 UTF-8 bytes, returns it without `gear` and prints a warning.
  - `rerender_description(...)` -- unchanged signature; keeps the description's existing gear block in its place.
  - `new_description(current, template, old_texts, *, anthropic_client=None, work_dir=None, ready_chars=READY_CHARS, gear: str = "")` -- drops any old gear block, puts `gear` in.

- [ ] **Step 1: Write the failing tests:**
  - `test_render_description_puts_the_gear_block_just_above_the_tip_line` (test_youtube_schedule.py) -- template `"{description}\n\n☕ Tips"`, gear "G" -> `"Desc\n\nG\n\n☕ Tips"`; blank template -> `"Desc\n\nG"`.
  - `test_assemble_description_order_is_description_note_gear_then_tips` -- -> `"Body\n\n📌 Song key: x\n\nG\n\n☕ Tips"`.
  - `test_a_gear_block_that_would_pass_5000_bytes_is_left_out` -- body of 4,950 bytes -> result has no "G".
  - `test_rerendering_keeps_the_gear_block_after_the_note` -- description "Body\n\nG-block\n\n☕ Tips" + key-note case -> gear stays after the note, once.
  - `test_schedule_upload_adds_the_songs_gear_block` -- an existing schedule_upload test's setup plus a list file in the throwaway HOME and `gear_group` in song_info -> uploaded description contains the header above the Ko-fi line.
  - `test_schedule_upload_still_uploads_when_the_gear_list_is_broken` -- list file `"not json"` -> upload happens, no header.
  - In test_update_support_description.py: `test_the_updater_swaps_the_gear_block_and_a_second_run_changes_nothing` -- current with an old block + `gear="NEW"` -> one "NEW", no old; feeding the result back with the same gear -> unchanged.

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_youtube_schedule.py tests/test_update_support_description.py -q` -- Expected: new tests FAIL.

- [ ] **Step 3: Implement.** In `schedule_upload`, after the EASY line: `gear = gear_block_for_video(work_dir, anthropic_client)` then `render_description(support_text, description, gear)` (blank template: `render_description("", description, gear)`). In the updater's `main`: per video `gear_block_for_video(work_dir, anthropic_client, save=not args.dry_run)`; `looks_clean` also refuses more than one gear header.

- [ ] **Step 4: Run** the same command -- Expected: PASS.

- [ ] **Step 5: Run the whole suite** `.venv/bin/python -m pytest tests/ -q` -- Expected: all pass.

- [ ] **Step 6: Docs and commit.** Add 2-3 lines to CLAUDE.md's YouTube section (gear_links.py, the list file, picks file, order), trimming elsewhere to stay <= 40,000 bytes; then
```bash
git add lyricvideo/gear_links.py lyricvideo/youtube_metadata.py lyricvideo/youtube_schedule.py scripts/update_support_description.py tests/test_gear_links.py tests/test_youtube_schedule.py tests/test_update_support_description.py CLAUDE.md docs/superpowers/specs/2026-12-12-gear-links-design.md docs/superpowers/plans/2026-12-12-gear-links.md
git commit   # message ends with the Co-Authored-By line
```
Then push and cut the release (`scripts/cut_release.sh v2.0.130 <notes>`).

## Owner-time steps (not code)

- When the owner's Associates tag and approved products arrive: write `gear_links.json`, set `support_overlay_text` to "Tips & gear links (paid) in description.", run the updater with `--dry-run`, then for real (2-3 days of quota).
