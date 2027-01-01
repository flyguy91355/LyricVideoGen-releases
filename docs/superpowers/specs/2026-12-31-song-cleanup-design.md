# Clean-up after every song

Status: approved by the owner in chat on 2026-12-31 ("Build it").

**Why:** the root drive filled up; half of `work/` was Demucs stems nothing needed any more.

**What:** after a finished video (Generate, Redo, Batch, scheduled songs; EASY and bass versions included) the song's stems and old
temporary render files are removed. Anything that needs a stem later makes both again.

**Never removed:** stems of a run that failed or was held, stems whose recording is gone, `.previous.mp4` files, audio, lyrics, pictures.

**Cost:** redoing a finished song separates it again first. No API spend.

**Approaches**
1. After each video, stems made again on demand (chosen): frees the space at once and cannot touch a song being made.
2. A nightly sweep: needs its own check for songs in progress, and the drive can fill within a day.
3. Keep stems as FLAC: about half the space, but still grows with every song.
