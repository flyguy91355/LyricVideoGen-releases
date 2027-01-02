# Suno songs (owner, 2027-01-01: "Build it")

**Goal:** Create a Song makes its songs in Suno (the owner's Pro plan), keeps everything Suno knows about a song, and the videos use it. Spare songs are stored for later.

**How Suno is reached:** `claude -p` with the owner's own Suno connector (Pro plan, no API key), `--output-format stream-json`: the connector's raw answers are read from the stream, never what the model retypes. Only the named tools are allowed in each call. Never an unofficial Suno API.

**Rules**
- Credits and downloads are spent only by a button the owner presses, which names the cost (song 10 credits for two versions, split 50, one download). A spending call is never repeated by itself; each has an idempotency key.
- The owner listens to both versions and picks; only the picked one is split and downloaded.
- A song made on the free plan is a test only (`free_plan` in suno.json): never uploaded. A cover of it, made and downloaded on the paid plan, may be (help.suno.com 5663873).
- Nothing is uploaded before the owner has watched it (ai_song.json, as today).

**Kept in `<song>/suno/`:** `suno.json` (clip id, model, plan, lyrics), `words.json`, `analysis.json` (beats, key, tempo), `notes.json` (guitar, bass), `stems/*.flac`. No clean-up removes them.

**How the videos use it**
1. Voice / music and the six-part split come from Suno's parts (`stems`, `band_parts.split_song`) instead of Demucs.
2. Word times: Suno's are tried first; the timing gate still judges them against Whisper.
3. Beats: Suno's, when steady.
4. Guitar: a note is written only when our listening to the clean guitar part AND Suno's own notes have it (same pitch, within 0.08 s). Measured on Memorizing You: 309 such notes; Suno-only notes (649) are no better supported by the guitar part than the pitch beside them. Bars without enough of them show chords and strums. Bass: both agree on 74 of 86; ours confirmed, then voted as today.

**Files:** `lyricvideo/suno.py` (reaching Suno), `lyricvideo/suno_song.py` (the saved folder and what the pipeline reads), changes in `stems.py`, `separate` stage, `band_parts.py`, `by_ear.py`, `pipeline._align_lyrics`, `time_signature.py`/`accurate_chords.py` (beats), `song_maker.py`, `gui.py` (versions to pick, stored songs, downloads left), `youtube_schedule.py` (free-plan refusal).
