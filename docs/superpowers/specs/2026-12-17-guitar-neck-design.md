# Guitar neck above the melody tab: design

The owner picked this on 2026-12-17 ("Whole neck") after three rounds of test clips: `reports/neck_test_wonderful-tonight.mp4`,
then `reports/neck_test2_full_wonderful-tonight.mp4` against `..._slide_...`. The throwaway test code is
`~/PlayAlongTabTest/neck_test2.py`.

## Intent

The owner saw a StrumForge Short, a fretboard over a scrolling tab, and liked "how the scrolling tabs correspond to the
note positions on the guitar neck". He wants that neck in our videos, not Shorts. His one change: mark only the notes
in the song's key, which "would make it look less complicated".

## Goals

- Every video rendered from now on that shows the melody tab also shows a guitar neck directly above it.
- The neck lights the note the tab is playing, at the same string and fret. Both use the same placed notes
  (`melody_tab.tab_notes`), so they always agree.
- The neck marks only the notes of the song's key.

## Non-goals

- Videos already made or on YouTube. YouTube can't replace a video's picture.
- A sliding 7-fret window. It was tested, and the owner chose the whole neck.
- Better fret positions. The neck shows the tab's own guesses, a known limit of the melody tab.
- Shorts.

## Anti-goals

- The neck and the tab ever showing different spots.
- Any change to a video when the neck is off or there's no tab to show. Such a frame must be exactly what is drawn today.

## Approaches considered

1. **Recommended, and the one taken: its own drawing module and its own switch.** `guitar_neck.py` is drawn by
   `assemble_video` together with the tab strip, and a new `Settings.show_guitar_neck` controls it (default on). Neck off
   gives today's tab layout untouched, so the owner can turn it off without losing the tab.
2. **Neck built into the tab strip, under the existing "Show melody tab" switch.** This means less code, but the neck
   and the tab can't be turned on and off separately, and every tab video changes at once.
3. **A 7-fret window that slides with the notes.** It was built and shown, and the owner chose the whole neck instead.
   At full width all 15 frets fit at about real-guitar proportions.

## Layout at 1920×1080 (every number scales with the frame)

| Part | Tab only (today, unchanged) | Tab + neck |
|---|---|---|
| Lyrics, count-in and support note centre | 0.42h | 0.415h |
| Chord bar | 0.575h–0.800h | 0.565h–0.725h |
| Neck panel | none | 786–951 px, strings 23 px apart |
| Tab strip | 880 px to the bottom (200 px) | 953 px to the bottom (127 px), with smaller numbers and closer strings |

Built with 0.38h / 0.555h first; the check on a song with two rows of chord charts (La Isla Bonita, 13 chords) showed the current line's chord names going under the second row for half of every line, so the lyrics stay nearly where today's tab videos have them. A shorter bar (from 0.575h) squeezed NEXT's "in 0.3s" into its chord name.

- The neck's strings and the tab's strings run across the same width (x 210–1885) and share one column of string names
  (e B G D A E, high e on top).
- The neck covers the open strings and frets 1 to 15. It has a nut, fret wires, inlay dots at 3, 5, 7, 9, 12 (double)
  and 15, and fret numbers under the neck. A "KEY OF G" label sits at the left, where the tab says LEAD GUITAR.
- **Key notes:** every spot whose note is in the key's scale (major, or natural minor for a minor key) gets a dot
  with its letter. The key's own note (the tonic) is red. No other spots are marked. The owner, on the second clip: the
  dots were "dull", so the circles should be bigger and the letters brighter. Now: 22 px circles (slate fill
  (62, 74, 98), light ring (165, 178, 202), near-white letter (245, 247, 252), 15 px bold); the tonic has a red fill
  (172, 42, 56), a ring (255, 120, 130) and a white letter. The playing note stays bigger (32 px) and coloured, so it
  still stands out.
- **Playing note:** a bigger dot with a white ring and the note's letter, at the tab note's string and fret. It's orange
  during guitar parts and the accent colour while singing, the same colours as the tab, and it fades over 0.3 s after
  the note ends. A note outside the key, such as a bend step, still lights at its spot.
- **Letters** are spelled the way the video spells its chords: the "Use flats in flat keys" setting decides.
- **EASY CHORD versions** count frets from the capo, as the tab already does. The capo is the neck's nut, and the dots
  and label use the shape key (`chord_track.key`), so they match the chord names. The label reads "G SHAPES".
- **Unknown key** (`chord_track.key` blank or unreadable): no key dots and no label. The playing note still lights.

## Chords while sung (owner, 2026-12-17, after v2.0.140)

Doug asked whether the neck shows the melody or the lead, and suggested: "when the song plays a full chord, the neck
displays that, and then when playing solo, notes are played". He saw a mock-up (`reports/neck_chord_idea.png`) and
picked "Show the chord".

- Inside a lead-guitar section of the tab, the neck lights the solo notes exactly as v2.0.140 does.
- Everywhere else (sung lines, the gaps between them), it shows the chord being played now: its shape from the chord
  charts (`chord_shapes.get_chord_shape`), each sounding string lit at its fret in the chord-name yellow
  (`lyric_chord_color`) with the note's letter, open strings lit at the open spot. It changes when the chord bar's NOW
  changes. N.C. or a chord with no shape: nothing lit.
- Trade-off he accepted: while the song is sung, the neck no longer matches the tab below it (the tab keeps the melody).
- My call, the count-in: what plays at the song's first moment decides. A song that opens with a solo section shows
  nothing until its first note; any other opening shows the first chord (what the chord bar shows as NOW).
- My call, muted strings: a small "×" at the open spot, covering that string's key dot (the mock-up drew it on top).
- EASY versions: the chord bar already shows capo shapes, and the neck counts frets from the capo, so the shapes line up.

## Settings

`show_guitar_neck: bool = True`, a checkbox "Show guitar neck" under "Show melody tab (bottom)". It only matters when the
tab shows. The Settings preview draws the neck when both are on.

## Builder's calls (made by me, not asked)

- The neck's still parts are drawn once per render (cached) and composited only over the band, never as a
  full-frame layer, so render time barely changes.
- The tab strip's smaller look is used only when the neck shows.
- Before release, check frames of a song whose chord charts take two rows (the lyrics now sit 4% higher) and frames of
  an EASY version.
