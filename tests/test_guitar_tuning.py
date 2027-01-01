"""The guitar's tuning is known in the video (owner, 2026-12-29: "if guitar is not standard tuning, that must be know in the video")."""
import json
from types import SimpleNamespace as NS

import pytest

import lyricvideo.guitar_tuning as gt
from lyricvideo.guitar_tuning import STANDARD, Tuning, decide, read_tuning, tuning_for_render
from lyricvideo.models import ChordEvent, ChordTrack

EB = "Eb Ab Db Gb Bb Eb"


def _pages(*said, shape="B"):
    return [(f"https://site{i}.com/x", t, shape) for i, t in enumerate(said)]


@pytest.mark.parametrize("text,offsets", [
    (EB, (-1,) * 6), ("D# G# C# F# A# D#", (-1,) * 6), ("E A D G B E", (0,) * 6), ("D A D G B E", (-2, 0, 0, 0, 0, 0)),
    ("Db Ab Db Gb Bb Eb", (-3, -1, -1, -1, -1, -1)), ("D G D G B D", (-2, -2, 0, 0, 0, -2)), ("", None),
    # as real pages put it (Red House, Sweet Child O' Mine, King of Pain)
    ("E♭ A♭ D♭ G♭ B♭ E♭", (-1,) * 6), ("1/2 Step Down", (-1,) * 6), ("half-step down", (-1,) * 6), ("Eb Standard", (-1,) * 6),
    ("EFlat", (-1,) * 6), ("E flat tuning", (-1,) * 6), ("actual tuning is Eb", (-1,) * 6), ("D standard", (-2,) * 6),
    ("E flat tuning (each string tuned down one semitone)", (-1,) * 6), ("whole step down", (-2,) * 6), ("E Standard", (0,) * 6),
    ("Standard Tuning (EADGBE)", (0,) * 6), ("standard", (0,) * 6), ("Drop D", (-2, 0, 0, 0, 0, 0)), ("unknown", None),
    ("capo 2", None), ("open tuning", None)])
def test_a_tuning_is_read_string_by_string(text, offsets):
    assert read_tuning(text) == offsets


def test_two_websites_must_agree_before_a_tuning_is_believed():
    assert decide(_pages(EB), "Ab major", 0) == STANDARD
    assert decide(_pages(EB, EB), "Bb major", 0) == Tuning((-1,) * 6, 1, 0)
    assert decide([(f"https://same.com/{i}", EB, "B") for i in range(3)], "Bb major", 0) == STANDARD     # one website
    assert decide(_pages(EB, EB, *["E A D G B E"] * 3), "Bb major", 0) == STANDARD


def test_red_house_is_a_half_step_down():
    """The record lies between B flat and B; the chords are named in B, as they are fingered, so no fret moves."""
    t = decide(_pages(EB, EB), "B major", -45)
    assert (t.shift, t.label, t.cents) == (0, "Tune down ½ step", 55)
    assert t.string_names == ["eb", "Bb", "Gb", "Db", "Ab", "Eb"]


def test_every_version_that_plays_the_same_frets_says_the_same_tuning():
    """Owner, 2026-12-29: published tabs say tune down 1/2 step, so why label it in cents?"""
    red_house = decide(_pages(EB, EB), "B major", -45)
    assert red_house.in_standard().label == red_house.label == "Tune down ½ step"
    assert red_house.lowered(["G", "D", "A", "E"]) == ["Gb", "Db", "Ab", "Eb"] and STANDARD.lowered(["G", "E"]) == ["G", "E"]
    assert Tuning((-1,) * 6, 1, 0).in_standard() == STANDARD


def test_a_website_with_many_tabs_has_one_vote_its_commonest():
    ug = [(f"https://tabs.ultimate-guitar.com/{i}", t, "") for i, t in enumerate(["E A D G B E", EB, EB])]
    assert decide(ug + [("https://b.com/x", "Eb Standard", "")], "Bb major", 0).label == "Tune down ½ step"


def test_labels():
    assert STANDARD.label == "" and Tuning((0,) * 6, 0, -30).label == "" and Tuning((0,) * 6, 0, 12).label == ""
    assert Tuning((-2, 0, 0, 0, 0, 0), 0, 0).label == "Record: Drop D" and Tuning((-2,) * 6, 2, 0).label == "Tune down 1 step"
    assert Tuning((-3, -1, -1, -1, -1, -1), 1, 0).label == "Record: Drop Db"
    assert Tuning((-2, -2, 0, 0, 0, -2), 0, 0).label == "Record: D G D G B D"


def test_the_description_explains_a_record_off_pitch_and_nothing_else():
    """Owner, 2026-12-29: "you can describe that in the description.. most all songs are not this way"."""
    note = decide(_pages(EB, EB), "B major", -45).description_note
    assert note.startswith("Tuning: tune down ½ step.") and "a little higher" in note and "bring every string up" in note
    low = Tuning(cents=-30).description_note
    assert "a little lower" in low and "ease every string down" in low and "½" not in low
    assert STANDARD.description_note == Tuning((-1,) * 6, 1, 0).description_note == Tuning(cents=12).description_note == ""


def test_a_lowered_guitars_chords_are_the_ones_it_fingers():
    track = ChordTrack([ChordEvent(0, 1, "Ab"), ChordEvent(1, 2, "N"), ChordEvent(2, 3, "Fm")], key="Ab major", bpm=100)
    played = Tuning((-1,) * 6, 1, 0).played(track)
    assert [e.label for e in played.events] == ["A", "N", "F#m"] and played.key == "A major"
    assert STANDARD.played(track) is track


def _song(tmp_path, ai=False):
    (tmp_path / "song_info.json").write_text(json.dumps({"title": "Red House", "artist": "Jimi Hendrix"}))
    (tmp_path / "a.mp3").write_bytes(b"x")
    if ai:
        (tmp_path / "AI_GENERATED.txt").write_text("")
    return tmp_path


def _client(text, asked, urls=("https://site0.com/x", "https://site1.com/x")):
    def create(**kw):
        asked.append(kw)
        return NS(stop_reason="end_turn", content=[
            NS(type="web_search_tool_result", content=[NS(url=u) for u in urls]), NS(type="text", text=text)])
    return NS(messages=NS(create=create))


def test_it_is_looked_up_once_and_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(gt, "_record_cents", lambda *_: -45.0)
    asked, reply = [], json.dumps({"pages": [{"source": u, "tuning": EB, "key_shape": "B"} for u in
                                             ("https://site0.com/x", "https://site1.com/x", "https://invented.com/x")]})
    first = tuning_for_render(_song(tmp_path), "a.mp3", "B major", _client(reply, asked))
    assert first.label == "Tune down ½ step" and len(asked) == 1
    assert tuning_for_render(tmp_path, "a.mp3", "B major", _client(reply, asked)) == first and len(asked) == 1


def test_a_page_the_search_never_returned_does_not_count(tmp_path, monkeypatch):
    monkeypatch.setattr(gt, "_record_cents", lambda *_: 0.0)
    reply = json.dumps({"pages": [{"source": u, "tuning": EB, "key_shape": "B"} for u in ("https://site0.com/x", "https://made.up/x")]})
    assert tuning_for_render(_song(tmp_path), "a.mp3", "Bb major", _client(reply, [])) == STANDARD


def test_our_own_songs_are_not_looked_up_and_a_failure_is_standard_and_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr(gt, "_record_cents", lambda *_: 0.0)
    asked = []
    assert tuning_for_render(_song(tmp_path, ai=True), "a.mp3", "A major", _client("{}", asked)) == STANDARD and not asked
    (tmp_path / "AI_GENERATED.txt").unlink()
    (tmp_path / gt.FILE).unlink()
    broken = NS(messages=NS(create=lambda **k: (_ for _ in ()).throw(OSError("offline"))))
    assert tuning_for_render(tmp_path, "a.mp3", "A major", broken) == STANDARD
    tuning_for_render(tmp_path, "a.mp3", "A major", _client('{"pages": []}', asked))
    assert len(asked) == 1
