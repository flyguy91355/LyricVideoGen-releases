# Published tabs built in, one song a day

Status: approved by the owner in chat on 2027-01-01 ("Build it").

**Why:** the owner called the two songs checked by hand against published tabs (Don't Stop Believin', Livin' on a Prayer) "next level" and wants
the program to do the same for one song a day: guitar, bass, and an EASY version if the key is hard.

## What it does
1. **Finds the tabs.** The song's folder in `~/PlayAlongVideoProductionTabs/<Title> - <Artist>/` first (printed PDFs, Guitar Pro files, text), then
   free sites whose robots rules and terms allow a visit. Never Songsterr or Ultimate Guitar: those only as files the owner puts in the folder.
   A file is matched by title AND artist; covers, acoustic and fingerstyle versions are dropped.
2. **Reads them** into bars of (place in the bar, string, fret, bend/slide/hammer-on). Text by a parser, Guitar Pro by a library, printed PDFs (the tab is
   a picture) by the shape of the printed digits (`tab_pdf.py`). A bar it is not sure of is left out.
3. **Lines them up** on the song's own bars (a partial first bar and short 2/4, 3/4 bars included) and lets them vote; the record decides ties.
   Strings, frets, bends, slides and hammer-ons come from the tab (`Note.place`, `Note.how`).
4. **Checks the chords** against the tab's: names (Eb, not D#) and changes put on the bars.
5. **Scores every section** and compares what the screen will draw with the checked notes: none may be lost.
6. **Holds the song** in Flagged, with what is missing ("needs one more guitar version"), when fewer than 3 versions agree on a part or a section scores low.
   Two complete versions that agree plus the record are enough for guitar; the reason says so, and the owner decides.
7. AI songs skip all of this.

## EASY version
As before: capo chord shapes, strum pattern, words and the lead tab. Only the chords use the capo; the lead keeps its normal frets, marked "no capo": whoever plays picks one or the other. (Owner, 2027-01-01: "only the capo and chords shapes would change".)

## One song a day
- One song = its guitar, bass and (hard key) EASY videos, published the same day at three times. The daily limit counts songs: 1 a day is up to 3 videos.
- A song is published only after the owner has watched it and pressed Mark Verified; its bass and EASY versions follow that one approval.
- Every third day stays an AI song, as now.
- The list of next songs is the owner's; the program says which ones lack tabs.

## Approaches
1. Built in, in steps, each tried on the two finished songs first (chosen): what was done by hand is the answer key.
2. Keep doing it by hand with Claude: best quality today, but every song needs a session.
3. Transcribe from the record alone: tried in December; not accurate enough for lead guitar.

## Order of work
a) The versions on the same day, one approval for all versions. b) The folder and the PDF reader, which must reproduce the two finished songs' tabs.
c) Lining up, voting, chords and the hold reasons. d) The free sites. Eye of the Tiger is the first song made with no help.

## Risk
Reading printed PDFs by program is untested. If it misreads too many bars, Guitar Pro files become the preferred download.
