# Accurate chords and the new screen — design

Status: the owner chose the screen with the guitar neck on 2026-12-26. Picture: `reports/new_screen_A_all_rows.png`
(chords and melody are the song's real ones; its lead, bass, strum arrows and bar lines are made-up examples).

## Intent

Owner, 2026-12-25: "some chords are not right, sometimes chords are missed all together ... now i want these to be
accurate"; "we are doing only 1 song a day.. we have that time to get the song the most accurate it can be"; "if its hard
to hear, or whatever use the other resourses." These videos teach people to play: a wrong chord teaches the wrong thing.

## What the owner asked for

1. Highly accurate chords, checked against published sources as well as the recording.
2. Lead guitar through the whole song, not only the solos.
3. The scrolling chord bar redone to work like the lead and melody strip.
4. Every NOW line lined up, straight down the screen.
5. A time signature.
6. A strum pattern.
7. The chord names above the lyrics stay as they are.
8. A scrolling bass tab.

## Non-goals

- Replacing videos already public on YouTube.
- Finger-perfect tabs: fret positions stay the computer's choice of an easy place to play the right note.
- Changing the lyrics, lyric timing, pictures or upload rules.

## Anti-goals

- Showing a guess as fact. A row that can't be trusted is left off, as the melody strip does today.
- A pile of songs waiting for the owner to judge chords or keys by ear. Research settles them wherever it can.
- Running out of memory (the app was shut down for that on 12-24 at 7 GB) or disk (14 GB free on 12-25).

## What the trial showed (2026-12-25, `~/PlayAlongChordTrial`)

Nine songs, about 10 minutes of repeating sections, scored against published progressions timed to the raw audio:

- Right root: today 89%, all detectors voting 95%. Whole Lotta Love is nearly all of the gain (53% to 100%); the other
  eight average 94% to 94.5%.
- Blanks: Ain't Talkin' 'Bout Love 41% to 5%.
- Voting does not fix wrong chord types (it read a G# minor riff as mostly G# major) and almost never reports sus chords.
- 32 of 34 published sections fitted the recording best in their published key, so lining a published progression up to
  the recording is practical. Its accuracy gain is NOT measured: the same progressions were the answer key.
- Tab sites (ukutabs, e-chords, guitartabs.cc) refuse automated reading. Web search answers work.

## Four parts, built and released in this order

Each part has its own plan, its own test on real songs, and ships only if it passes. A part that fails its test is
reported to the owner with the numbers, not shipped.

### Part 1: chords

1. **Listen four ways.** crema and lv-chordia (MIT), each on the music stem and the full mix. Keep every answer.
2. **Beat grid.** Beat This! (reported MIT; confirm its licence file on install) gives beats and bar lines. A chord change
   within a third of a beat of a beat moves onto it; others stay where they were heard.
3. **Look it up.** A Claude call with web search, like `key_research.py`, returns each section's chords, the sources, and
   any capo or tuning. For our AI songs, `ai_song.json`'s chords are only a hint: "Lane Four at Dawn" was asked for
   Em C G D and plays Em A Bm.
4. **Line it up.** Each published section is fitted to the recording in all 12 keys. It is used only if its best key
   beats every other key by at least 0.05 (the trial's margin) and is the same shift for the whole song.
5. **Decide, chord by chord.** A fitted published chord is used unless at least three of the four listens agree on a
   different root for a beat or more; then the recording wins. With nothing published, the listens vote.
6. **Repeats.** Sections with the same words or the same progression are compared; an odd one out changes only when its
   own evidence is the weaker.
7. **Blanks.** No N.C. over audible music: `chord_gaps.py`'s filling, now for every song. Real silence and drum-only
   breaks stay N.C.
8. **Real chord names.** Add sus2, sus4, diminished, power (5) and slash chords, with fingerings, spelling, the neck, the
   chord chart, capo shifts and picture names. EASY CHORD versions use the simple form (Dsus4 to D, D/F# to D).
9. **Confidence.** `chord_evidence.json` records each chord's support. Only a song below a floor set from the test songs is
   held, in Flagged with its reason, after the search has been tried.

**Test:** 20 songs, at least 8 of them hard (heavy guitar, down-tuned, sus or slash chords, key changes), scored on whole
songs where a source covers them. The answer key uses a different source from the one the app used, so it isn't marking
its own homework. **Ships if** it removes at least half of today's wrong time, leaves 2% or less blank over music, and
makes no song worse by more than 1 point.

### Part 2: the new screen and time signature

From the lyrics down, at 1920×1080 (everything scales):

| Row | y | What |
|---|---|---|
| Neck | 632–762 | the key's notes as quiet letters, only the chord's notes lit |
| Bar and beat numbers | 777 | "20 · 2 · 3 · 4" |
| Chords | 791–831 | flat blocks; the current one tinted, its name held just right of NOW |
| Strum | 834–858 | thin down and up arrows |
| Lead | 872–928 | six strings |
| Melody | 950–1006 | six strings |
| Bass | 1028–1061 | four strings (G D A E) |

**Look** (owner, 2026-12-25: "can these be more professional looking?"). Taken from what Songsterr and Soundslice have in
common, not copied from either:

- Fret numbers sit straight on the string with the line broken behind them; no boxes. Only the note being played gets a chip.
- Thin grey strings, one plain dark panel, no outlines. Each instrument has one soft colour, used for its marker and note
  lengths only.
- One white NOW line with a soft band behind it. Notes already played fade.
- Time signature stacked (4 over 4) in one badge with key and tempo.
- One clean font for the panel, badge and chord chart: Roboto, shipped with the app once its licence file is confirmed.
  Lyrics and the yellow chord names keep today's look.
- Those players show one instrument at a time, which is why they look calm. Here a row with nothing trustworthy in the
  song is left out and the others grow.

- **One NOW line** at x = 430 through all five scrolling rows, all at 300 px per second, so anything lined up vertically
  is played together.
- **Bar lines and bar numbers** run through every row; beats are marked only by their numbers.
- **The big NOW and NEXT boxes go.** The current chord is large at the NOW line, and the next ones are visible coming.
- **Unchanged:** lyrics, the yellow chord names above them, chord chart, CAPO badge, count-in and support note.
- **Small screens:** five rows are tight on a phone, so the owner checks the test clip on one before release.
- **Missing rows:** a row with nothing trustworthy in the whole song is left out and the other rows grow. Rows never
  appear or vanish in the middle of a song.
- **Time signature** joins the key and tempo badge. It is the most common number of beats per bar, shown only
  if at least 80% of bars agree and any published one matches; otherwise it is left off. 3/4 and 6/8 are easily confused,
  so they need a published match. The BPM comes from the same beats.
- **Settings:** one checkbox for the new screen (on), plus one each for strum, lead and bass. Off gives exactly today's screen.

**Test:** beats, bar lines and time signature on 20 songs, including 3/4 and 6/8 ones; then a one-minute clip for the
owner to watch before release.

### Part 3: bass, then lead guitar all the way through

**Bass** comes first, being the easier one, and can ship without lead:

- (12-28: replaced by our own finder, which reads the lowest line of the music without the voice; the splitter lost the bass of
  whole songs. See CLAUDE_HISTORY, Bass videos.)
- Standard four-string tuning, low frets preferred; a song tuned lower gets the tuning named in its label.
- Bass players don't use a capo, so an EASY CHORD version shows the same bass tab as its song.
- Part 1 also uses the bass notes: they help settle a chord's root and find slash chords.

**Bass ships if** at least 90% of the notes shown are right on ten songs. (12-27: not measurable; published bass tabs of
one song disagree with each other as much as with the app. See CLAUDE_HISTORY, Bass row.)

**Lead:**

- Split the guitar out of the whole song (`htdemucs_6s`, already used for solos), then lead from rhythm. The candidate is
  the Mel-Band RoFormer lead/rhythm model; its weights are under OpenRAIL++, whose terms must be read and allow this use
  first. Without it: the top line of the guitar stem.
- Notes from Basic Pitch, kept phrase by phrase only if a second pitch method agrees and today's lead check passes
  (single notes, a clear top line, guitar louder than other instruments).
- The lead row is empty where there is no lead guitar or it can't be trusted. Many songs have none under the singing.

**Test:** ten songs, compared with published tabs where search finds them, plus clips for the owner. **Ships if** at least
85% of the notes shown are right. This is the least certain part: hearing lead under a singer is hard, and it may end up
sparse.

### Part 4: strum pattern

- Strums heard in the rhythm guitar are placed on the beat grid and folded into one usual pattern per section.
- Direction can't be heard reliably, so arrows follow the normal hand motion: down on the beat, up between beats. A
  published pattern is used instead when it fits the strums heard. (Dropped 2026-12-27: lessons for the same song disagree with
  each other and search returns them without their timing, so the recording alone decides.)
- Songs built on picking or riffs get no strum row.

**Test:** ten songs. **Ships if** the strum timing matches at least 85% of the strums heard in the section.

## Rules for all four

- **Memory:** heavy models run one at a time, each in its own process that ends before the next starts.
- **Disk:** a song stops with a clear message before starting if less than 5 GB is free.
- **Results are saved** in the song's folder and reused until its audio, lyrics or method version changes.
- **A failure never stops a video,** except the chord hold above: without the new listens it falls back to today's.
- **Cost:** the search is capped at 10 cents a song and logged.
- `import lyricvideo.gui` still loads none of the heavy packages, and Windows installs must work through Apply Update.

## Remaking songs

1. After parts 1 and 2 pass, the owner picks three AI songs to remake and watch.
2. Then the 41 waiting AI songs, a few at a time. Their music is kept, and each is still watched before upload.
3. Scheduled band songs are remade only where the chords really change. Each needs a new upload and the scheduled copy
   deleted, and the owner approves each deletion.

Songs remade after part 2 won't have bass, lead-through or strums unless they are rendered again after parts 3 and 4. That later
render reuses the pictures and costs only time.

## Approaches considered

1. **Several listens plus published chords, the recording deciding** (recommended): fixes blanks and wrong chord types,
   and can fall back when nothing is published. More work, and depends on search quality.
2. **Several listens only:** simplest, but the trial shows it mostly fixes blanks; wrong chord types stay.
3. **Published chords first, audio only for timing:** right names on famous songs, but fan charts have mistakes, may be
   for another version, and don't exist for the AI songs.

For the screen, dropping the neck for bigger tab numbers was offered (`reports/new_screen_B_no_neck.png`); the owner kept
the neck. Keeping the NOW/NEXT boxes and only moving the lane was considered. It leaves no room for lead,
melody, bass and strums together.

## Left to the builder

Module names, cache formats, exact drawing details within the table, the confidence floor (set from the test songs), and
how repeated sections are found.

## Changed 2026-12-28 (the owner's choices after seeing it move)

The main video: chord names in the lyrics, a small row of charts (now and the next three), the chord row, strum arrows and ONE
guitar tab. No melody, neck or bass row (boxes in Settings, off). Pictures whole above the rows, never stretched. The bass gets a
video of its own later (his idea: main, EASY capo and bass videos of each song, spread out).
