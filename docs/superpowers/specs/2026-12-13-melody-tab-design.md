# Melody tab strip — design

Owner approved 2026-12-13 ("Yes, build it") after three test clips (Wonderful Tonight lead, Heart of Gold and Same Old
Light sung melody), a switch clip (Wonderful Tonight 1:56–2:36: melody → solo → melody) and a layout picture
(`reports/tab_strip_layout_mockup.png`). Throwaway test code: `~/PlayAlongTabTest/`.

## Intent

A scrolling guitar-tab line at the bottom of every new video ("under the chords"): the **singer's melody** while words
are sung, the **lead guitar** in intros and solos. It teaches the tune, not just the chords. Owner: "i like it.. lets
do it from now on."

## Goals

- Every video rendered from now on (Generate, Batch, Create a Song, scheduled AI songs, Redo, Render Anyway, EASY
  rebuilds) shows the strip when the notes pass their checks.
- Wrong notes never reach a video unchecked: a failing part is left off, the video is still made (never held).
- Nothing else about a video changes when the strip is off or has nothing to show.

## Non-goals (for now)

- Videos already on YouTube (YouTube cannot replace a video's picture).
- String-bend marks: a bend shows as its steps (5-6-7).
- Real fingering positions: frets are a computer's choice, low positions preferred.
- Time signature and strumming patterns (owner, 2026-12-13: "we can look into those later").

## Anti-goals

- Showing strum or rhythm-guitar noise as "LEAD GUITAR" in a break played on harmonica, sax, piano, organ or horn.
- A failed melody check blocking an upload or holding a song.
- Changing the stems the timing check uses (`htdemucs/<stem>/vocals.wav` stays as it is).

## Layout (1920×1080; every number scales with frame size)

| Part | Today | With the strip |
|---|---|---|
| Chord bar (`chord_box`) | 0.665h–0.925h | 0.575h–0.800h (same widths; NOW/NEXT/lane boxes derived as today) |
| Lyrics centre | 0.5h | 0.42h |
| Tab strip | — | 0.815h to the bottom, panel colour/alpha like the chord bar |

Strip: six string lines (e B G D A E, high e on top), a "NOW" line at 22% of the width, 300 px per second at 1920 wide,
fret numbers in small boxes with a line for the note's length. Melody notes in the accent colour, lead notes orange
(255, 150, 50), upcoming lead notes tinted (255, 205, 160), past notes dim. Label at the left: SUNG MELODY / LEAD GUITAR
for the part at NOW. When the strip is off, or the song has no notes that passed, the frame is drawn exactly as today.

## Notes

- **Where**: `melody_tab.json` in the song folder, made by the render step before the video is assembled, reused while its
  inputs (vocal stem, audio copy, lyric word times) are unchanged. An EASY CHORD version reads its song's file
  (`models.original_song_dir`). Any error: a warning, and the video without the strip.
- **Melody**: Spotify Basic Pitch (Apache-2.0, ONNX model, CPU) on `vocals.wav`, notes inside sung stretches only; one
  note at a time (the stronger one where two overlap); an isolated octave jump is moved to its neighbours' octave.
  **Check, line by line** (changed 12-13 after the first whole-song run): librosa pYIN, a different pitch method,
  must hear the same note (rounded to a semitone) on ≥ 85% of the notes it can judge in a lyric line (at least 3
  judged); a line that passes shows only the notes pYIN agrees on; a line that fails shows none; fewer than 10
  notes in all → no melody. Why: over whole songs Same Old Light agreed 95%, Heart of Gold 86%, Wonderful Tonight
  only 73% -- its refrains have backing singers, two melodies in the voice track, and the two methods followed
  different ones. A whole-song bar dropped all of Wonderful Tonight and showed Heart of Gold's 34 disputed notes;
  line by line: Wonderful Tonight 10 of 25 lines, Heart of Gold 16 of 22, Same Old Light 44 of 51, no disputed
  note shown.
- **Sections**: sung stretches from the lyric word times (0.15 s before a word, 0.3 s after); a gap of 4 s or more with
  no singing is a lead section.
- **Lead**: each lead section is cut from the song audio and split by Demucs `htdemucs_6s` (one call for all sections,
  `separate.compute_device()`), Basic Pitch on its guitar stem (150–1400 Hz), the highest note at each moment, notes
  more than 9 semitones below / 12 above the section's median dropped. **Check**: the three tests in "Lead check" below.
  Fail → that section stays empty.
- **Frets**: chosen at render time from the MIDI notes (standard tuning, frets 0–15, least hand movement, low frets
  preferred, open strings free only near the nut). EASY versions count frets from the capo (a note below the capo is
  raised an octave).

## Settings

`show_melody_tab` (default True), a checkbox "Show melody tab (bottom)" under Chord bar. Off: nothing is computed and
the frame is today's.

## Install

`basic-pitch==0.4.0` in requirements.txt (dry run 2026-12-13: adds basic-pitch, mido, pretty_midi, resampy,
importlib_resources; TensorFlow 2.15 / NumPy / scikit-learn unchanged). Apply Update installs it. Imports stay inside
functions (`import lyricvideo.gui` loads no tensorflow/onnx). A missing package = no strip, one warning.

## Lead check

Measured 2026-12-13 on 18 real breaks from the owner's songs (`~/PlayAlongTabTest/leadset/`): 9 guitar solos
(Comfortably Numb, Black Hole Sun, While My Guitar Gently Weeps, Johnny B. Goode, Something, Let It Be, Wonderful
Tonight, Cocaine, Money for Nothing) and 9 other breaks (harmonica: Heart of Gold ×2, Blowin' in the Wind, Nebraska,
Like a Rolling Stone; sax: Jungleland, Born to Run; piano: Bennie and the Jets, After the Gold Rush). No single number
separated them (a note test alone let Jungleland's sax through). A break is shown as LEAD GUITAR only when ALL hold:

- **single notes, not strums**: under 50% of its notes start together with 2+ others (within 0.05 s);
- **a lead line on top**: the top line's notes (highest note at each moment) are on average at least 0.97× as strong
  as the notes under them;
- **the guitar is the loudest melodic part**: the separated guitar is louder (RMS) than the `other`, `piano` and
  `vocals` stems of that break;
- at least 6 top-line notes.

Result: 6 of 9 guitar solos shown (Black Hole Sun, Cocaine, Money for Nothing stay empty), 0 of 9 other breaks shown;
every other break fails at least one test. Margins are small (top-line test 0.944 vs 1.003), so a guitar solo is
sometimes left empty and a non-guitar break could rarely pass: an empty strip is the safe failure.

## Approaches considered

1. **Notes inside the app's own Python** (chosen): one install, works on Linux and Windows through Apply Update.
2. Notes in a separate Python folder (as the test did): avoids touching the app's packages, but needs its own setup on
   every computer; not needed since the dry run changed nothing the app relies on.
3. A new pipeline stage: cleaner resume semantics, but every stage list (resume notes, CLI, Batch, tests) would change
   for something that only the render needs. Rejected.

## Left to the builder

Exact drawing details within the above, the per-song cache key, test layout.
