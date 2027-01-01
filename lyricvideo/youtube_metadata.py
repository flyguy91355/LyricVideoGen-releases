"""Claude-authored YouTube upload metadata and comment-reply drafts. See
docs/superpowers/specs/2026-09-10-youtube-upload-design.md."""

from __future__ import annotations

from .ai_generated import AI_OTHER, AI_OWN


class MetadataGenError(Exception):
    pass


_METADATA_ATTEMPTS = 3

# YouTube refuses a snippet.title over 100 characters or containing '<' or '>' (400 invalidTitle) -- a refusal that is
# not a quota stop, so without fitting the title first such a song failed on every retry, forever (issue #7 review, F142).
YOUTUBE_TITLE_MAX = 100
PLAY_ALONG_TITLE_SUFFIX = " - (Play Along Lyrics & Chords)"

# Owner, 2026-11-05: one simple, fixed genre list (no more minted "Singer-Songwriter / Folk Rock"-style names); a song goes
# in every genre it really fits, up to MAX_GENRE_PICKS, and every rock-family song also goes in Rock.
GENRES = [
    "Rock", "Classic Rock", "Hard Rock", "Soft Rock", "Country", "Country Rock", "Bluegrass", "Folk", "Blues",
    "R&B / Soul", "Pop", "Reggae", "Hip-Hop / Rap", "Metal", "Punk", "Alternative", "Southern Rock", "Gospel", "Jazz",
]
MAX_GENRE_PICKS = 3
ROCK_FAMILY = {"Classic Rock", "Hard Rock", "Soft Rock", "Country Rock", "Southern Rock", "Alternative", "Punk", "Metal"}
_GENRE_BY_LOWER = {g.lower(): g for g in GENRES}


# Owner, 2026-11-25. Reproduced: given only the YouTube title "Storm in my Heart-Elvis Presley - ..." and nothing about AI,
# the reply drafter answered "Not Elvis!! Probably just AI." with "This track is a real, lesser-known Elvis recording, not
# AI-generated" (2 of 2), and answered wrong-chord reports with "I'll get that Asus2 fixed". Every prompt that writes text
# viewers see is now given the facts: whether the song is AI (ai_generated.ai_song_kind) and that a video can't be changed.
VIDEO_CANT_BE_CHANGED = (
    "A video can't be changed once it is on YouTube. Never offer to fix, edit, update, switch, re-upload or take down "
    "this video (its title, credits, chords, lyrics, timing, pictures or sound), and never say any of that will happen. "
    # Owner, 2026-11-25, what a reply may say instead:
    "If someone points out a mistake, you may say we'll look into it, or that a correction can go in a note in the "
    # Live, 2026-11-25: "we'll look into getting that corrected" / "getting the title credits sorted out" slipped through.
    "video's description -- never that we'll look into getting the video, its title or credits corrected, fixed or "
    "sorted out. For a wrong chord or lyric, offer the right one as something to try (\"maybe try Asus2 "
    "there\"), never as a promised change. Never say the description was changed or has a note unless that note is "
    "quoted here."
)


# Owner, 2026-11-25 ("Yes, hold them"): Rockin' Jukebox's "Please remove the video" on Storm in My Heart was auto-posted
# 11-23 -- a draft counted as ordinary unless the comment reported a mistake in the video, and a takedown request is not
# one. A comment this question says YES to waits for the owner's Approve whatever youtube_auto_approve_replies says.
NEEDS_OWNER_QUESTION = (
    "does it ask for the video to be taken down or removed, raise copyright or claim ownership of the song, recording or "
    "video, or dispute or question the video's credits, artist or title (YES even when the commenter is right, e.g. "
    "\"that's not really <the artist named>\")?"
)


def _ai_song_facts(ai_song: str) -> str:
    """What every viewer-facing prompt must know about an AI song (ai_generated.ai_song_kind); "" for any other song."""
    if ai_song == AI_OWN:
        made = ("This song is an original the channel made with AI: AI-generated music and vocals under the channel's own "
                "band name, not a real band. Never invent history, members or albums for the band.")
    elif ai_song == AI_OTHER:
        made = ("This song is AI-generated: someone else made its music and vocals with AI; this channel did not make it. "
                "Any singer or band the title names did not sing or record it, so never call it their song.")
    else:
        return ""
    return (f"{made} The video carries YouTube's AI label. If anyone asks or says it is AI, agree plainly that it is. "
            "Never say or suggest it is not AI, or that a real singer or band recorded it.\n")


def _description_notes_fact(notes: str) -> str:
    if not notes.strip():
        return ""
    return ("The video's description already carries this correction note. If the comment is about what it corrects, "
            f"quote the note in the reply so they see it:\n{notes.strip()}\n")


def _extract_text(response) -> str:
    parts = [block.text for block in response.content if getattr(block, "type", None) == "text"]
    if not parts:
        raise MetadataGenError("Claude response contained no text content")
    return "".join(parts)


def _finished(response) -> bool:
    """Whether Claude finished its answer rather than being cut off (stop_reason "max_tokens") or refusing. A response
    object without a stop_reason (a test fake) counts as finished."""
    return getattr(response, "stop_reason", None) in (None, "end_turn", "stop_sequence")


def _ask_for_fields(anthropic_client, model: str, max_tokens: int, prompt: str, labels: list[str], required: list[str]):
    """Asks Claude (thinking OFF -- Sonnet 5's default adaptive thinking can spend the whole small budget and return no
    text at all; CLAUDE_HISTORY 2026-09-26) for a reply of labelled lines, retrying up to _METADATA_ATTEMPTS times until
    every `required` label came back non-empty in a finished answer. Returns the parsed fields; raises MetadataGenError
    after the last attempt -- never hands back a blank or cut-off field."""
    last_problem = ""
    for _attempt in range(_METADATA_ATTEMPTS):
        response = anthropic_client.messages.create(
            model=model,
            max_tokens=max_tokens,
            thinking={"type": "disabled"},
            messages=[{"role": "user", "content": prompt}],
        )
        try:
            text = _extract_text(response)
        except MetadataGenError as e:
            last_problem = str(e)
            continue
        if not _finished(response):
            last_problem = f"the reply was cut off (stop_reason={getattr(response, 'stop_reason', None)!r})"
            continue
        fields = _parse_labeled_fields(text, labels)
        missing = [label for label in required if not fields[label].strip()]
        if not missing:
            return fields
        last_problem = f"the reply had no usable {'/'.join(f'{m}:' for m in missing)} line ({text[:100]!r}...)"
    raise MetadataGenError(f"Claude did not return a usable answer after {_METADATA_ATTEMPTS} attempts: {last_problem}")


def _parse_labeled_fields(text: str, labels: list[str]) -> dict[str, str]:
    fields = {label: "" for label in labels}
    for line in text.splitlines():
        stripped = line.strip()
        for label in labels:
            prefix = f"{label}:"
            if stripped.upper().startswith(prefix):
                fields[label] = stripped[len(prefix):].strip()
    return fields


def _clean_title_part(text: str) -> str:
    """No '<' or '>' (YouTube rejects them in a title) and no stray runs of whitespace."""
    return " ".join((text or "").replace("<", "").replace(">", "").split())


def _fit_youtube_title(song_title: str, artist: str, suffix: str, limit: int = YOUTUBE_TITLE_MAX) -> str:
    """`"{title} - {artist}{suffix}"`, fitted to YouTube's title rules. The suffix always stays -- it is what keeps a
    play-along and its EASY CHORDS version apart (owner, 2026-09-23). Too long: the artist goes first, then the song
    title is shortened with an ellipsis. A title that already fits is returned exactly as before."""
    title, known_artist = _clean_title_part(song_title), _clean_title_part(artist)
    if known_artist:
        full = f"{title} - {known_artist}{suffix}"
        if len(full) <= limit:
            return full
    full = f"{title}{suffix}"
    if len(full) <= limit:
        return full
    room = max(0, limit - len(suffix) - 1)          # 1 for the ellipsis
    return f"{title[:room].rstrip()}…{suffix}"


def is_valid_youtube_title(title: str) -> bool:
    """YouTube's own rules for snippet.title: 1-100 characters, no '<' or '>'."""
    return 0 < len(title.strip()) <= YOUTUBE_TITLE_MAX and "<" not in title and ">" not in title


def build_play_along_title(song_title: str, artist: str) -> str:
    """Deterministic YouTube title -- replaces letting Claude phrase the
    title freely, which produced inconsistent wording across uploads (real
    owner complaint, 2026-09-14: "Play Along Lyric + Chord Video" on one
    song, "Lyrics & Chords Play Along" on another, "Play Along Lyrics &
    Chords" on a third -- confirmed by reading every work/*/youtube_state.json
    on disk). Every future upload now gets the exact same pattern, fitted to
    YouTube's 100-character limit (_fit_youtube_title)."""
    return _fit_youtube_title(song_title, artist, PLAY_ALONG_TITLE_SUFFIX)


def easy_chord_title_suffix(capo_fret: int) -> str:
    return f" - (EASY CHORDS Play Along - Capo {capo_fret})"


def build_easy_chord_title(song_title: str, artist: str, capo_fret: int) -> str:
    """Deterministic YouTube title for an EASY CHORD (capo) variant -- same "never Claude-authored" policy
    as build_play_along_title(), with the capo fret called out so this upload is never mistaken for the
    original hard-key one (owner, 2026-09-23: "it must have EASY CHORDS in the title... keeps the versions
    separate"). `song_title` must be the CLEAN original title, not the "EasyChords"-suffixed filename title."""
    return _fit_youtube_title(song_title, artist, easy_chord_title_suffix(capo_fret))


BASS_TITLE_SUFFIX = " - (BASS Play Along with Tabs & Lyrics)"


def build_bass_title(song_title: str, artist: str) -> str:
    """The bass version's title: its own fixed ending, so it is never mistaken for the song's other videos."""
    return _fit_youtube_title(song_title, artist, BASS_TITLE_SUFFIX)


def bass_description_line(strings: list[str], key: str) -> str:
    """The one fixed line under a bass video's description. `strings`: lowest first, as the video names them."""
    standard = strings in (["E", "A", "D", "G"], ["B", "E", "A", "D", "G"])
    half = strings in (["Eb", "Ab", "Db", "Gb"], ["Bb", "Eb", "Ab", "Db", "Gb"])
    tuning = "standard tuning" if standard else "tune down ½ step" if half else "tuned lower than standard, to reach the recording's notes"
    return (f"BASS with tabs -- a scrolling tab for {len(strings)}-string bass ({' '.join(strings)}, {tuning}), with the lyrics and the "
            f"chord names above them. Key: {key}.")


LEAD_GUITAR_LINE = ("Lead and rhythm guitar with tabs -- the riffs, fills and strummed chords scroll by as tab, with the strumming "
                    "pattern, the chord names over the lyrics and the chord charts.")        # owner, 2026-12-29


def easy_chords_line(capo_fret: int, shape_key: str, key: str, tabs: bool) -> str:
    """The one fixed line under an EASY CHORD video's description. `tabs`: the video shows the guitar tab."""
    return (f"Easy chords{' with tabs' if tabs else ''} -- Capo {capo_fret}, play it in {shape_key} shapes (original key: {key})."
            + (" The lead tab is for a second guitar without a capo." if tabs else ""))


def bass_tags(tags: list[str]) -> list[str]:
    """What bass players search for, first, then Claude's own tags."""
    fixed = ["bass tab", "bass play along", "bass cover with tabs"]
    return fixed + [t for t in tags if t.lower() not in fixed]


def generate_video_metadata(
    anthropic_client, song_title: str, artist: str, full_lyrics: str, model: str = "claude-sonnet-5", *,
    ai_song: str = "", bass: bool = False,
) -> tuple[str, str, list[str]]:
    # The artist is a known, already-resolved fact (identify.py), never
    # something Claude should have to guess -- stated explicitly when known,
    # and simply omitted (never a fabricated placeholder) when identify.py
    # itself couldn't resolve one.
    known_artist = artist.strip()
    artist_line = f'It is performed by "{known_artist}".\n' if known_artist else ""
    if ai_song == AI_OWN:   # the channel's own AI-made song (ai_generated.py): no real band history exists to describe
        artist_line = (f'It is an original song made for this channel{f" by its band {known_artist}" if known_artist else ""}. '
                       "Do not invent any history, albums, members or facts about the band.\n")
    elif ai_song == AI_OTHER:   # someone else's AI song: no performer to credit (its title may name a famous one)
        artist_line = _ai_song_facts(ai_song) + "Do not invent facts about who made it.\n"
    prompt = (
        f'A song titled "{song_title}" has these lyrics:\n\n{full_lyrics}\n\n'
        f"{artist_line}"
        "The lyrics come from an automatic lyrics service and may differ slightly from the recording, so do not "
        "comment on, correct, or question them -- just write the two lines below.\n"
        # Live, 2026-12-29: a description named the album "Cosswamp Evil Clearwater Revival Country".
        "Write about what the song says and how it feels. Never name an album, year, songwriter, chart position or award: nobody checks them.\n"
        f"Write YouTube upload metadata for a 'play along' {'bass tab video (for bass players)' if bass else 'lyric+chord video'} of "
        "this song. "
        + ("Write about the song and its bass line. Never call the tab exact, official, complete or note for note, and do not "
           "mention how it was made or how accurate it is. "
           if bass else "") +
        "Reply with EXACTLY two lines, each prefixed with its label "
        "and nothing else before or after:\n"
        # Owner, 2026-09-29: the description must read first in the upload (ahead of the tip/thank-you block), so it
        # has to carry its own weight -- at least a few sentences, comfortably past YouTube's ~150-character
        # "...more" cutoff on its own, not just barely past it.
        "DESCRIPTION: <a detailed, at least 3-4 sentence description of the song, at least 220 characters>\n"
        "TAGS: <5-8 relevant search tags, comma-separated>"
    )
    # Real incident, 2026-09-25 ("Blackbird" went up with no description and no tags): Claude sometimes answered
    # with a paragraph instead of the two labelled lines -- which parsed to "" and "" and was uploaded as-is -- and
    # Sonnet 5's default adaptive thinking could spend the whole 300-token budget and return no text at all. So:
    # thinking is off (this is a tiny formatted-output task), a reply without BOTH a description and at least one tag
    # is retried, and after _METADATA_ATTEMPTS the call raises -- a blank description is never handed back.
    last_problem = ""
    for _attempt in range(_METADATA_ATTEMPTS):
        response = anthropic_client.messages.create(
            model=model,
            max_tokens=400,               # a longer DESCRIPTION (owner, 2026-09-29) needs a little more room than before
            thinking={"type": "disabled"},
            messages=[{"role": "user", "content": prompt}],
        )
        try:
            text = _extract_text(response)
        except MetadataGenError as e:
            last_problem = str(e)
            continue
        if not _finished(response):
            last_problem = f"the reply was cut off (stop_reason={getattr(response, 'stop_reason', None)!r})"
            continue
        fields = _parse_labeled_fields(text, ["DESCRIPTION", "TAGS"])
        description = fields["DESCRIPTION"].strip()
        tags = [t.strip() for t in fields["TAGS"].split(",") if t.strip()]
        if description and tags:
            return build_play_along_title(song_title, artist), description, tags
        last_problem = f"the reply had no usable DESCRIPTION:/TAGS: lines ({text[:100]!r}...)"
    raise MetadataGenError(
        f"Claude did not return usable YouTube metadata for {song_title!r} after {_METADATA_ATTEMPTS} attempts: "
        f"{last_problem}"
    )


def draft_comment_reply(
    anthropic_client, comment_text: str, song_title: str, model: str = "claude-sonnet-5", context: str = "",
    ai_song: str = "", description_notes: str = "",
) -> tuple[str, bool, bool]:
    """(reply draft, looks like an error report, needs the owner). Needs the owner (NEEDS_OWNER_QUESTION; owner,
    2026-11-25: "Yes, hold them") is True unless Claude answered a plain NO, so such a draft never posts itself. `ai_song` is ai_generated.ai_song_kind of the video's song;
    `description_notes` the correction notes really in its live description (key_note.description_correction_notes),
    which a reply about what they correct quotes; the prompt always carries VIDEO_CANT_BE_CHANGED. Thinking off and retried like generate_video_metadata (issue #7
    review, F084: with default thinking this returned no text 5 of 6 times for one song); raises MetadataGenError --
    never returns a blank draft -- when every attempt fails, so the caller can skip just this comment."""
    opening = (
        f'Someone replied in a comment thread on a "{song_title}" play-along video.\n{context}\n\nTheir new reply:\n\n'
        if context else f'Someone left this comment on a "{song_title}" play-along video:\n\n'
    )
    prompt = (
        opening +
        f'"{comment_text}"\n\n'
        "Facts about this video -- the reply must never contradict them:\n"
        f"{_ai_song_facts(ai_song)}{_description_notes_fact(description_notes)}{VIDEO_CANT_BE_CHANGED}\n\n"
        "Reply with EXACTLY five lines, each prefixed with its label:\n"
        "IS_ERROR_REPORT: <YES or NO -- is this reporting a mistake in the video, "
        "like wrong chords, sync issues, or wrong lyrics?>\n"
        f"NEEDS_OWNER: <YES or NO -- {NEEDS_OWNER_QUESTION}>\n"
        "LANGUAGE: <the language the comment is written in, named in English>\n"
        "REPLY: <a short, friendly, genuine-sounding reply, written as the channel owner, always in English>\n"
        "TRANSLATION: <the same reply translated into the comment's language, or NONE if the comment is in English>"
    )
    labels = ["IS_ERROR_REPORT", "NEEDS_OWNER", "LANGUAGE", "REPLY", "TRANSLATION"]
    fields = _ask_for_fields(anthropic_client, model, 600, prompt, labels, ["REPLY"])
    is_error_report = fields["IS_ERROR_REPORT"].strip().upper().startswith("YES")
    needs_owner = not fields["NEEDS_OWNER"].strip().upper().startswith("NO")    # no clear answer: it waits for Approve
    return _english_with_translation(fields["REPLY"], fields["TRANSLATION"]), is_error_report, needs_owner


def _english_with_translation(reply: str, translation: str) -> str:
    """Owner, 2026-12-13: "respond in English and also add the response in their language under it ... i cant approve
    anything i cant read". The translation goes under the English, unless it is missing or only repeats it."""
    reply, translation = reply.strip(), translation.strip()
    if translation.rstrip(".").strip().upper() in {"", "NONE", "N/A", "NA"} or translation == reply:
        return reply
    return f"{reply}\n\n{translation}"


def classify_genres(
    anthropic_client, song_title: str, artist: str, full_lyrics: str, style_hint: str = "",
    model: str = "claude-sonnet-5",
) -> list[str]:
    """The genre playlists this song belongs in: names from GENRES only, best fit first, at most MAX_GENRE_PICKS of
    Claude's picks, plus "Rock" for any rock-family pick. `style_hint` is the style one of our own AI songs was made in.
    Returns [] -- never a guess or a cut-off name -- when no clean answer comes back; API errors still propagate."""
    known_artist = artist.strip()
    artist_line = f'It is performed by "{known_artist}".\n' if known_artist else ""
    style_line = f'It was made as a "{style_hint.strip()}" song.\n' if style_hint.strip() else ""
    genre_list = "".join(f"- {g}\n" for g in GENRES)
    prompt = (
        f'A song titled "{song_title}" has these lyrics:\n\n{full_lyrics}\n\n'
        f"{artist_line}{style_line}"
        "Which of these YouTube playlist genres does this song genuinely belong to?\n"
        f"{genre_list}\n"
        f"Pick 1 to {MAX_GENRE_PICKS}, best fit first, using the names exactly as written. Reply with EXACTLY one line:\n"
        "GENRES: <name>; <name>; <name>"
    )
    try:
        fields = _ask_for_fields(anthropic_client, model, 100, prompt, ["GENRES"], ["GENRES"])
    except MetadataGenError:
        return []
    picks: list[str] = []
    for name in fields["GENRES"].replace(",", ";").split(";"):
        genre = _GENRE_BY_LOWER.get(name.strip().strip(".").lower())
        if genre and genre not in picks:
            picks.append(genre)
    picks = picks[:MAX_GENRE_PICKS]
    if "Rock" not in picks and ROCK_FAMILY.intersection(picks):
        picks.append("Rock")
    return picks


_INSTRUMENT_ANSWERS = {"acoustic guitar": "acoustic", "electric guitar": "electric", "piano": "keys"}


def classify_instrument(
    anthropic_client, song_title: str, artist: str, style_hint: str = "", model: str = "claude-sonnet-5",
) -> tuple[str | None, bool]:
    """(the gear group of the instrument that carries the song -- "acoustic", "electric" or "keys" -- and whether it has a
    harmonica), for the song-matched gear links (gear_links.py). (None, False) when no clear answer came back; API
    errors still propagate. Sonnet, not Haiku: measured 2026-12-12 on 17 songs, Haiku heard a harmonica on Goodbye
    Yellow Brick Road, Against the Wind and Behind Blue Eyes; Sonnet with this strict question got all 17 right."""
    artist_line = f' by "{artist.strip()}"' if artist.strip() else ""
    style_line = f"It was made as: {style_hint.strip()}\n" if style_hint.strip() else ""
    prompt = (
        f'The song "{song_title}"{artist_line}.\n{style_line}'
        "1. Which instrument carries this song for someone playing along: acoustic guitar, electric guitar, or piano?\n"
        "2. Is a harmonica actually played on the original studio recording (an intro, solo or fills you are certain "
        "of)? Most songs have none: answer yes only when you are sure, otherwise no.\n"
        "Reply with EXACTLY two lines:\n"
        "INSTRUMENT: acoustic guitar | electric guitar | piano\n"
        "HARMONICA: yes | no"
    )
    try:
        fields = _ask_for_fields(anthropic_client, model, 60, prompt, ["INSTRUMENT", "HARMONICA"], ["INSTRUMENT"])
    except MetadataGenError:
        return None, False
    group = _INSTRUMENT_ANSWERS.get(fields["INSTRUMENT"].strip().strip(".").lower())
    if group is None:
        return None, False
    return group, fields["HARMONICA"].strip().lower().startswith("yes")


def draft_engagement_comment(
    anthropic_client, song_title: str, model: str = "claude-sonnet-5", ai_song: str = "",
) -> str:
    """The engagement comment draft, told the same facts as a reply (`ai_song`: ai_generated.ai_song_kind); thinking off
    and retried, raises MetadataGenError rather than returning ""."""
    prompt = (
        f'This is a "play along" lyric+chord tutorial video for the song "{song_title}".\n'
        "Facts about this video -- the comment must never contradict them:\n"
        f"{_ai_song_facts(ai_song)}{VIDEO_CANT_BE_CHANGED}\n"
        # Live, 2026-11-25: told the facts, every Storm draft volunteered "not performed by Elvis Presley" -- an
        # engagement comment answers no one, so it leaves who made the song alone.
        f"{'Do not bring up who made or sang the song. ' if ai_song else ''}\n\n"
        "Write a short, friendly comment, as the channel owner, to post on the video, "
        "inviting musicians to engage -- e.g. asking which instrument they're playing "
        "along with (guitar, piano, bass, etc.) or what song/chord progression they'd "
        "like to see covered next. Reply with EXACTLY one line:\n"
        "COMMENT: <the comment text>"
    )
    fields = _ask_for_fields(anthropic_client, model, 200, prompt, ["COMMENT"], ["COMMENT"])
    return fields["COMMENT"].strip()
