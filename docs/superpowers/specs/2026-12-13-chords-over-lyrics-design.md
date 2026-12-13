# Chord names over the lyrics (short design)

Approved by the owner 2026-12-13 ("on top is more accurate.. lets do this", then "Yes, build it" on the yellow mockup
`reports/chords_over_lyrics_yellow_full_frame.png`).

## Intent

A viewer asked for the chords in the lyrics. The NOW/NEXT chord bar stays; the chord names are ALSO printed above the
lyric words, like a printed chord sheet, so a player sees exactly which word each change lands on.

## Goals

- Chord names above the words of both lines on screen (current and next), smaller than the lyrics, yellow
  (`#ffd23f`), the lyrics' black outline.
- Placement from data the song already has (chord onsets, word times):
  - each line starts with the chord playing as its first word starts;
  - each change sits over the word whose start is within 0.35 s of it;
  - a change while a word is held sits partway along that word, by time ("evening": D at its start, C 70% along);
  - labels never overlap (a crowded one moves right); N.C. is never printed.
- Every line keeps the same room for its chord row, so lines never jump; a song with no chords at all gets no row.
- EASY CHORDS versions print their capo shapes (their saved chords are already the shapes).
- Settings: "Chord names over lyrics" box (on) and a "Chord names over lyrics" color (yellow).

## Non-goals

- Videos already on YouTube. Chords inline in parentheses (the owner chose on top). Syllable-level placement
  (we place by word and time within the word).

## Anti-goals

- Lyrics that jump or overlap the chord bar; a wrong chord over a word (placement only uses saved times).

## Approaches

- **On top, by word and time (chosen by the owner):** what guitarists know from songbooks; exact; lines keep their
  length. Costs a thin row of height per lyric line (fits: a normal pair of lines ends ~14 px above the raised chord
  bar; only 80 of 31,213 real lines wrap).
- Inline in parentheses: no extra height, but longer lines (more wrapping) and the chord lands before the word, not
  over it.

## Calls left to the builder (made in the plan)

Chord name size 0.72 x the lyric size; 6 px between chord and word; 10 px between two labels.
