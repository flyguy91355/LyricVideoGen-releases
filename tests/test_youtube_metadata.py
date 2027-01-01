from lyricvideo.youtube_metadata import (
    build_easy_chord_title,
    build_play_along_title,
    GENRES,
    classify_genres,
    draft_comment_reply,
    draft_engagement_comment,
    generate_video_metadata,
)


class _FakeTextBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class _FakeResponse:
    def __init__(self, text):
        self.content = [_FakeTextBlock(text)]


class _FakeMessages:
    def __init__(self, text):
        self._text = text
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return _FakeResponse(self._text)

    def _prompt_text(self) -> str:
        return self.last_kwargs["messages"][0]["content"]


class _FakeAnthropicClient:
    def __init__(self, text):
        self.messages = _FakeMessages(text)


def test_build_play_along_title_with_known_artist():
    assert (
        build_play_along_title("November Rain", "Guns N' Roses")
        == "November Rain - Guns N' Roses - (Play Along Lyrics & Chords)"
    )


def test_build_play_along_title_without_artist():
    assert build_play_along_title("Some Song", "") == "Some Song - (Play Along Lyrics & Chords)"


def test_build_easy_chord_title_with_known_artist():
    assert (
        build_easy_chord_title("Bridge Over Troubled Water", "Simon and Garfunkel", 1)
        == "Bridge Over Troubled Water - Simon and Garfunkel - (EASY CHORDS Play Along - Capo 1)"
    )


def test_build_easy_chord_title_without_artist():
    assert build_easy_chord_title("Some Song", "", 2) == "Some Song - (EASY CHORDS Play Along - Capo 2)"


def test_generate_video_metadata_parses_description_and_tags():
    client = _FakeAnthropicClient(
        "DESCRIPTION: A wistful song about absence and longing.\n"
        "TAGS: pink floyd, play along, guitar chords, lyrics video"
    )

    title, description, tags = generate_video_metadata(
        client, "Wish You Were Here", artist="Pink Floyd", full_lyrics="lyrics here",
    )

    assert title == "Wish You Were Here - Pink Floyd - (Play Along Lyrics & Chords)"
    assert description == "A wistful song about absence and longing."
    assert tags == ["pink floyd", "play along", "guitar chords", "lyrics video"]


def test_generate_video_metadata_title_is_deterministic_not_claude_authored():
    # Even if Claude's reply included a TITLE line, it's ignored -- the real
    # title is always the fixed build_play_along_title() pattern now.
    client = _FakeAnthropicClient("TITLE: Some Claude-Written Title\nDESCRIPTION: Some description\nTAGS: tag1")

    title, _description, _tags = generate_video_metadata(client, "Original Title", artist="", full_lyrics="lyrics")

    assert title == "Original Title - (Play Along Lyrics & Chords)"


def test_generate_video_metadata_tolerates_reordered_labels():
    client = _FakeAnthropicClient("TAGS: a, b\nDESCRIPTION: My description")

    title, description, tags = generate_video_metadata(client, "fallback", artist="", full_lyrics="lyrics")

    assert title == "fallback - (Play Along Lyrics & Chords)"
    assert "My description" in description
    assert tags == ["a", "b"]


def test_generate_video_metadata_states_the_real_artist_in_the_prompt_when_known():
    client = _FakeAnthropicClient("DESCRIPTION: d\nTAGS: a")

    generate_video_metadata(client, "Wish You Were Here", artist="Pink Floyd", full_lyrics="lyrics here")

    assert "Pink Floyd" in client.messages._prompt_text()


def test_generate_video_metadata_never_invents_a_history_for_the_channels_own_ai_band():
    client = _FakeAnthropicClient("DESCRIPTION: d\nTAGS: a")

    generate_video_metadata(client, "Lantern in the Window", artist="Copperleaf", full_lyrics="lyrics", ai_song="own")

    prompt = client.messages._prompt_text()
    assert "original song made for this channel by its band Copperleaf" in prompt
    assert "Do not invent any history" in prompt


def test_generate_video_metadata_never_invents_an_artist_when_unknown():
    client = _FakeAnthropicClient("DESCRIPTION: d\nTAGS: a")

    generate_video_metadata(client, "Some Song", artist="", full_lyrics="lyrics here")

    assert "performed by" not in client.messages._prompt_text().lower()


def test_draft_comment_reply_detects_error_report():
    client = _FakeAnthropicClient(
        "IS_ERROR_REPORT: YES\nREPLY: Thanks for catching that, I'll take a look!"
    )

    reply, is_error_report, _needs_owner = draft_comment_reply(client, "the chord at 1:30 looks wrong", "My Song")

    assert is_error_report is True
    assert reply == "Thanks for catching that, I'll take a look!"


def test_draft_comment_reply_detects_non_error_comment():
    client = _FakeAnthropicClient("IS_ERROR_REPORT: NO\nREPLY: Glad you liked it!")

    reply, is_error_report, _needs_owner = draft_comment_reply(client, "great video!", "My Song")

    assert is_error_report is False
    assert reply == "Glad you liked it!"


def test_classify_genres_returns_the_fixed_list_names_it_picked_best_first():
    client = _FakeAnthropicClient("GENRES: Country Rock; country; Soft Rock")

    genres = classify_genres(client, "Take It Easy", "Eagles", "lyrics here")

    assert genres == ["Country Rock", "Country", "Soft Rock", "Rock"]      # every rock-family song is in Rock too


def test_classify_genres_offers_exactly_the_fixed_list_and_the_style_hint():
    client = _FakeAnthropicClient("GENRES: Bluegrass")

    classify_genres(client, "Some Song", "Some Band", "lyrics", style_hint="Acoustic")

    prompt = client.messages._prompt_text()
    assert all(f"- {g}\n" in prompt for g in GENRES)
    assert "Acoustic" in prompt


def test_classify_genres_drops_names_not_on_the_list_and_keeps_at_most_three_picks():
    client = _FakeAnthropicClient("GENRES: Space Polka, Blues, Jazz, Gospel, Pop, Blues")

    assert classify_genres(client, "Some Song", "Some Band", "lyrics") == ["Blues", "Jazz", "Gospel"]


def test_classify_genres_returns_nothing_when_no_name_is_on_the_list():
    client = _FakeAnthropicClient("GENRES: Space Polka")

    assert classify_genres(client, "Some Song", "Some Band", "lyrics") == []


def test_draft_engagement_comment_returns_the_parsed_text():
    client = _FakeAnthropicClient("COMMENT: Which instrument are you playing along with?")

    comment = draft_engagement_comment(client, "Free Bird")

    assert comment == "Which instrument are you playing along with?"


def test_draft_engagement_comment_mentions_the_song_title_in_the_prompt():
    client = _FakeAnthropicClient("COMMENT: Nice!")

    draft_engagement_comment(client, "Free Bird")

    assert "Free Bird" in client.messages._prompt_text()


# --- a reply that isn't the two labelled lines must never become a blank YouTube description ----------------
# Real incident, 2026-09-25: for "Blackbird" Claude sometimes answered with a paragraph ("I should clarify
# something important: the lyrics you've provided don't match...") instead of DESCRIPTION:/TAGS:, which parsed
# to "" and "" and was uploaded as a video with no description and no tags. Other times default adaptive thinking
# used the whole 300-token budget and returned no text block at all.

class _ScriptedMessages:
    """One scripted reply per call: a str is a plain text reply, a list is used as the response's content blocks."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self._replies.pop(0)
        if isinstance(reply, str):
            return _FakeResponse(reply)
        return type("Response", (), {"content": reply})()


class _ScriptedClient:
    def __init__(self, replies):
        self.messages = _ScriptedMessages(replies)


_PROSE = "I should clarify something important: the lyrics you've provided don't match the actual song..."
_GOOD = "DESCRIPTION: A gentle acoustic song about hope.\nTAGS: acoustic, beatles, fingerstyle"


def test_generate_video_metadata_retries_a_reply_with_no_labelled_fields():
    client = _ScriptedClient([_PROSE, _GOOD])

    title, description, tags = generate_video_metadata(client, "Blackbird", "The Beatles", "lyrics")

    assert description == "A gentle acoustic song about hope."
    assert tags == ["acoustic", "beatles", "fingerstyle"]
    assert len(client.messages.calls) == 2


def test_generate_video_metadata_retries_a_reply_with_a_description_but_no_tags():
    client = _ScriptedClient(["DESCRIPTION: Only half of it.", _GOOD])

    _title, description, tags = generate_video_metadata(client, "Blackbird", "The Beatles", "lyrics")

    assert description == "A gentle acoustic song about hope." and tags


def test_generate_video_metadata_retries_a_reply_with_no_text_block_at_all():
    thinking_only = [type("Block", (), {"type": "thinking", "thinking": ""})()]
    client = _ScriptedClient([thinking_only, _GOOD])

    _title, description, _tags = generate_video_metadata(client, "Blackbird", "The Beatles", "lyrics")

    assert description == "A gentle acoustic song about hope."
    assert len(client.messages.calls) == 2


def test_generate_video_metadata_raises_instead_of_returning_a_blank_description():
    import pytest

    from lyricvideo.youtube_metadata import MetadataGenError

    client = _ScriptedClient([_PROSE, _PROSE, _PROSE])

    with pytest.raises(MetadataGenError):
        generate_video_metadata(client, "Blackbird", "The Beatles", "lyrics")

    assert len(client.messages.calls) == 3      # tried three times, then gave up rather than guess


_THINKING_ONLY = [type("Block", (), {"type": "thinking", "thinking": ""})()]


class _CutOffResponse:
    stop_reason = "max_tokens"

    def __init__(self, text):
        self.content = [_FakeTextBlock(text)]


# --- comment replies, genres and engagement comments: thinking off, retried, never a blank or cut-off answer ----------
# Issue #7 review, F084/F085: with Sonnet 5's default adaptive thinking these small calls could return no text at all
# (a thinking-only reply), which aborted the whole comment scan / playlist organization, and the old genre call's 50-token
# budget could cut a genre in half ("Classic Ro") that then became a permanent public playlist.

def test_draft_comment_reply_turns_thinking_off():
    client = _ScriptedClient(["IS_ERROR_REPORT: NO\nREPLY: Thanks!"])

    draft_comment_reply(client, "nice video", "My Song")

    assert client.messages.calls[0]["thinking"] == {"type": "disabled"}


def test_draft_comment_reply_retries_a_reply_with_no_text():
    client = _ScriptedClient([_THINKING_ONLY, "IS_ERROR_REPORT: NO\nREPLY: Thanks for playing along!"])

    reply, is_error, _needs_owner = draft_comment_reply(client, "nice video", "My Song")

    assert reply == "Thanks for playing along!" and is_error is False
    assert len(client.messages.calls) == 2


def test_draft_comment_reply_raises_rather_than_returning_a_blank_draft():
    import pytest

    from lyricvideo.youtube_metadata import MetadataGenError

    client = _ScriptedClient([_THINKING_ONLY, "IS_ERROR_REPORT: NO\nREPLY:", _THINKING_ONLY])

    with pytest.raises(MetadataGenError):
        draft_comment_reply(client, "nice video", "My Song")
    assert len(client.messages.calls) == 3


def test_classify_genres_turns_thinking_off_with_room_to_answer():
    client = _ScriptedClient(["GENRES: Classic Rock"])

    classify_genres(client, "Some Song", "Some Band", "la la")

    call = client.messages.calls[0]
    assert call["thinking"] == {"type": "disabled"} and call["max_tokens"] >= 100


def test_classify_genres_returns_nothing_instead_of_raising_when_no_text_ever_comes_back():
    client = _ScriptedClient([_THINKING_ONLY] * 3)

    assert classify_genres(client, "Some Song", "Some Band", "la la") == []


def test_classify_genres_never_uses_a_cut_off_answer():
    class _Messages:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            return _CutOffResponse("GENRES: Classic Rock; Blu")

    client = type("Client", (), {"messages": _Messages()})()

    assert classify_genres(client, "Some Song", "Some Band", "la la") == []
    assert client.messages.calls == 3


def test_classify_genres_returns_nothing_for_a_reply_without_a_genres_line():
    client = _ScriptedClient(["I think it is rock.", "Hmm.", "Rock, probably."])

    assert classify_genres(client, "Some Song", "Some Band", "la la") == []


def test_draft_engagement_comment_turns_thinking_off_and_raises_rather_than_returning_blank():
    import pytest

    from lyricvideo.youtube_metadata import MetadataGenError

    client = _ScriptedClient([_THINKING_ONLY, "COMMENT:", "no label here"])

    with pytest.raises(MetadataGenError):
        draft_engagement_comment(client, "Some Song")
    assert all(call["thinking"] == {"type": "disabled"} for call in client.messages.calls)


# --- titles always fit YouTube's rules (issue #7 review, F142) ----------------------------------------------------------

_LONG_TITLE = "Everything Is Fine Except the Weather and the Neighbors and the Old Car in the Yard"


def test_a_long_play_along_title_is_fitted_to_100_characters_keeping_its_suffix():
    title = build_play_along_title(_LONG_TITLE, "The Made Up Band")

    assert len(title) <= 100
    assert title.endswith(" - (Play Along Lyrics & Chords)")


def test_a_long_easy_chord_title_is_fitted_and_keeps_its_capo_suffix():
    title = build_easy_chord_title(_LONG_TITLE, "The Made Up Band", 3)

    assert len(title) <= 100
    assert title.endswith("(EASY CHORDS Play Along - Capo 3)")


def test_the_artist_is_dropped_before_the_song_title_is_shortened():
    title = build_play_along_title("A" * 60, "B" * 30)

    assert title == "A" * 60 + " - (Play Along Lyrics & Chords)"


def test_a_150_character_title_is_shortened_with_an_ellipsis():
    title = build_play_along_title("x" * 150, "")

    assert len(title) == 100
    assert title.endswith("… - (Play Along Lyrics & Chords)")


def test_angle_brackets_are_taken_out_of_titles():
    title = build_play_along_title("<Song> Title", "Band >")

    assert "<" not in title and ">" not in title
    assert title == "Song Title - Band - (Play Along Lyrics & Chords)"


def test_short_titles_are_unchanged():
    assert build_play_along_title("November Rain", "Guns N' Roses") == (
        "November Rain - Guns N' Roses - (Play Along Lyrics & Chords)"
    )


def test_generate_video_metadata_turns_thinking_off_and_tells_claude_not_to_comment_on_the_lyrics():
    client = _ScriptedClient([_GOOD])

    generate_video_metadata(client, "Blackbird", "The Beatles", "lyrics")

    call = client.messages.calls[0]
    assert call["thinking"] == {"type": "disabled"}      # default adaptive thinking can spend the whole token budget
    assert "do not comment" in call["messages"][0]["content"].lower()
    assert call["max_tokens"] >= 300


def test_a_reply_in_a_thread_is_drafted_with_the_conversation():
    seen = {}

    class _Msgs:
        def create(self, **kw):
            seen["prompt"] = kw["messages"][0]["content"]
            from types import SimpleNamespace as N
            return N(content=[N(type="text", text="IS_ERROR_REPORT: NO\nREPLY: capo 2!")])

    from types import SimpleNamespace as N
    from lyricvideo.youtube_metadata import draft_comment_reply
    reply, err, _needs_owner = draft_comment_reply(N(messages=_Msgs()), "what capo?", "Song", context='Your reply: "thanks"')
    assert reply == "capo 2!" and not err
    assert "replied in a comment thread" in seen["prompt"] and 'Your reply: "thanks"' in seen["prompt"]


# --- what viewers are told (owner, 2026-11-25) ------------------------------------------------------------------------
# Reproduced: given only the YouTube title "Storm in my Heart-Elvis Presley - ..." and nothing about AI, the drafter
# answered "Not Elvis!! Probably just AI." with "This track is a real, lesser-known Elvis recording, not AI-generated"
# (2 of 2), and answered wrong-chord reports with "I'll get that Asus2 fixed" -- a video on YouTube can't be changed.

_STORM = "Storm in my Heart-Elvis Presley - Storm In My Heart - (Play Along Lyrics & Chords)"


def test_a_reply_on_an_ai_song_made_elsewhere_is_told_it_is_ai_and_never_to_deny_it():
    client = _FakeAnthropicClient("IS_ERROR_REPORT: NO\nREPLY: Yes, it's AI.")

    draft_comment_reply(client, "Not Elvis!!  Probably just AI.", _STORM, ai_song="other")

    prompt = client.messages._prompt_text()
    assert "This song is AI-generated" in prompt
    assert "did not sing or record it" in prompt
    assert "agree plainly that it is" in prompt
    assert "Never say or suggest it is not AI" in prompt


def test_a_reply_on_our_own_ai_song_is_told_it_is_ai_and_to_invent_no_band_history():
    client = _FakeAnthropicClient("IS_ERROR_REPORT: NO\nREPLY: Thanks!")

    draft_comment_reply(client, "who is this band?", "Quiet Pride - Steel Vanguard - (Play Along Lyrics & Chords)",
                        ai_song="own")

    prompt = client.messages._prompt_text()
    assert "made with AI" in prompt and "Never say or suggest it is not AI" in prompt
    assert "Never invent history" in prompt


def test_a_reply_on_an_ordinary_song_says_nothing_about_ai():
    client = _FakeAnthropicClient("IS_ERROR_REPORT: NO\nREPLY: Thanks!")

    draft_comment_reply(client, "great song", "Free Bird - Lynyrd Skynyrd - (Play Along Lyrics & Chords)")

    assert "AI" not in client.messages._prompt_text()


def test_every_reply_is_told_a_video_on_youtube_can_never_be_fixed_or_edited():
    from lyricvideo.youtube_metadata import VIDEO_CANT_BE_CHANGED

    for context in ("", 'Your reply: "thanks"'):
        client = _FakeAnthropicClient("IS_ERROR_REPORT: YES\nREPLY: Thanks, noted!")
        draft_comment_reply(client, "the A should be an Asus2", "New Kid In Town", context=context)
        prompt = client.messages._prompt_text()
        assert VIDEO_CANT_BE_CHANGED in prompt
    rule = VIDEO_CANT_BE_CHANGED
    assert "Never offer to fix, edit, update, switch, re-upload or take down this video" in rule
    # Owner, 2026-11-25: what a reply may say instead -- "we'll look into it", a note in the description, and for a wrong
    # chord or lyric the right one offered as something to try ("maybe try ..."), never as a promised change.
    assert "look into it" in rule and "note in the video's description" in rule and "maybe try" in rule
    assert "Never say the description was changed" in rule
    assert "never that we'll look into getting the video, its title or credits corrected" in rule


def test_an_engagement_comment_on_an_ai_song_made_elsewhere_never_calls_it_the_named_artists_song():
    from lyricvideo.youtube_metadata import VIDEO_CANT_BE_CHANGED

    client = _FakeAnthropicClient("COMMENT: What are you playing along on?")

    draft_engagement_comment(client, "Storm in my Heart-Elvis Presley", ai_song="other")

    prompt = client.messages._prompt_text()
    assert "This song is AI-generated" in prompt and "never call it their song" in prompt
    assert "Do not bring up who made or sang the song" in prompt     # it answers no one: no unasked disclaimer
    assert VIDEO_CANT_BE_CHANGED in prompt


def test_the_description_of_an_ai_song_made_elsewhere_never_credits_a_performer():
    client = _FakeAnthropicClient("DESCRIPTION: A storm of a song.\nTAGS: ai, ballad")

    generate_video_metadata(client, "Storm in my Heart-Elvis Presley", artist="Storm In My Heart", full_lyrics="lyrics",
                            ai_song="other")

    prompt = client.messages._prompt_text()
    assert "performed by" not in prompt.lower()
    assert "This song is AI-generated" in prompt and "Never say or suggest it is not AI" in prompt


def test_a_reply_is_shown_the_descriptions_real_correction_note_and_told_to_quote_it():
    """Owner, 2026-11-25: when a correction really was added to the description, the reply shows it to the commenter."""
    client = _FakeAnthropicClient("IS_ERROR_REPORT: YES\nREPLY: The description has it.")
    note = "📌 Correction: the chord at 1:30 is Asus2, not A."

    draft_comment_reply(client, "the A should be an Asus2", "New Kid In Town", description_notes=note)

    prompt = client.messages._prompt_text()
    assert note in prompt and "quote" in prompt.lower()


def test_a_reply_with_no_description_note_is_given_none_to_quote():
    client = _FakeAnthropicClient("IS_ERROR_REPORT: YES\nREPLY: Maybe try Asus2 there.")

    draft_comment_reply(client, "the A should be an Asus2", "New Kid In Town")

    prompt = client.messages._prompt_text()
    assert "correction note" not in prompt.split("Facts about this video")[1].split("A video can't")[0]
    assert "Never say the description was changed" in prompt


# --- a takedown, copyright or credit request is the owner's to answer (owner, 2026-11-25: "Yes, hold them") ------------
# Rockin' Jukebox's "Please remove the video" on Storm in My Heart was auto-posted 11-23: the draft was "ordinary" because
# the only question asked was whether the comment reported a mistake in the video (chords, sync, lyrics) -- it said NO.

_REMOVAL = ("Hi, your video uses my full song \u201cStorm in My Heart,\u201d originally released on Rockin\u2019 Jukebox "
            "Records. The title incorrectly credits the song to Elvis Presley. The vocals were generated with Suno.  "
            "Please remove the video.")


def test_a_reply_draft_is_asked_whether_the_comment_needs_the_owner():
    client = _FakeAnthropicClient("IS_ERROR_REPORT: NO\nNEEDS_OWNER: YES\nREPLY: Thanks for reaching out.")

    reply, is_error_report, needs_owner = draft_comment_reply(client, _REMOVAL, "Storm in My Heart", ai_song="other")

    assert (reply, is_error_report, needs_owner) == ("Thanks for reaching out.", False, True)
    prompt = client.messages._prompt_text()
    question = prompt[prompt.index("NEEDS_OWNER:"):].split("\n")[0]
    assert "taken down" in question and "copyright" in question and "ownership" in question
    assert "credits" in question and "artist" in question and "title" in question
    assert "YES even when the commenter is right" in question     # live: "Not Elvis!! Probably just AI." drew NO without it


def test_only_a_plain_no_makes_a_draft_one_that_may_post_itself():
    for answer, needs_owner in (("NEEDS_OWNER: NO\n", False), ("NEEDS_OWNER: YES\n", True), ("", True),
                                ("NEEDS_OWNER: maybe\n", True)):
        client = _FakeAnthropicClient(f"IS_ERROR_REPORT: NO\n{answer}REPLY: Thanks!")
        assert draft_comment_reply(client, "nice video", "My Song")[2] is needs_owner, answer


def test_classify_instrument_asks_sonnet_strictly_about_a_harmonica():
    """Measured 2026-12-12 on 17 songs: Haiku said a harmonica plays on Goodbye Yellow Brick Road, Against the Wind and
    Behind Blue Eyes; Sonnet with the strict question got all 17 right."""
    from types import SimpleNamespace

    from lyricvideo.youtube_metadata import classify_instrument

    sent = {}

    class _Messages:
        def create(self, **kwargs):
            sent.update(kwargs)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="INSTRUMENT: piano\nHARMONICA: no")],
                                   stop_reason="end_turn")

    assert classify_instrument(SimpleNamespace(messages=_Messages()), "Let It Be", "The Beatles") == ("keys", False)
    assert sent["model"] == "claude-sonnet-5"
    assert "answer yes only when you are sure" in sent["messages"][0]["content"]


# --- Replies are in English, with the commenter's language under it (owner, 2026-12-13: "i cant approve anything i
# cant read") ------------------------------------------------------------------------------------------------------

def test_a_reply_to_a_comment_in_another_language_is_english_with_a_translation_under_it():
    client = _FakeAnthropicClient(
        "IS_ERROR_REPORT: NO\nNEEDS_OWNER: NO\nLANGUAGE: Spanish\nREPLY: Thanks so much, glad it helps you learn it!\n"
        "TRANSLATION: ¡Muchas gracias, me alegra que te ayude a aprenderla!"
    )

    reply, _is_error, _needs_owner = draft_comment_reply(client, "¡Gracias por el video, me ayuda mucho!", "My Song")

    assert reply == "Thanks so much, glad it helps you learn it!\n\n¡Muchas gracias, me alegra que te ayude a aprenderla!"
    prompt = client.messages._prompt_text()
    assert "REPLY: <" in prompt and "in English" in prompt and "TRANSLATION: <" in prompt


def test_a_reply_to_an_english_comment_has_no_translation():
    client = _FakeAnthropicClient(
        "IS_ERROR_REPORT: NO\nNEEDS_OWNER: NO\nLANGUAGE: English\nREPLY: Glad you liked it!\nTRANSLATION: NONE"
    )

    reply, _is_error, _needs_owner = draft_comment_reply(client, "great video!", "My Song")

    assert reply == "Glad you liked it!"


def test_a_translation_that_only_repeats_the_english_is_left_off():
    for translation in ("Glad you liked it!", "", "none.", "N/A"):
        client = _FakeAnthropicClient(
            f"IS_ERROR_REPORT: NO\nNEEDS_OWNER: NO\nLANGUAGE: Portuguese\nREPLY: Glad you liked it!\nTRANSLATION: {translation}"
        )

        reply, _is_error, _needs_owner = draft_comment_reply(client, "ótimo vídeo!", "My Song")

        assert reply == "Glad you liked it!", translation


def test_a_description_is_told_to_name_nothing_nobody_checks():
    """Live, 2026-12-29: "their 1970 album Cosswamp Evil Clearwater Revival Country"."""
    client = _FakeAnthropicClient("DESCRIPTION: A song.\nTAGS: a")
    generate_video_metadata(client, "Who'll Stop The Rain", artist="Creedence Clearwater Revival", full_lyrics="x", bass=True)
    assert "Never name an album" in client.messages.last_kwargs["messages"][0]["content"]
