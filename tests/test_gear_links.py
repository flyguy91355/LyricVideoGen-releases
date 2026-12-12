import json
from collections import Counter
from pathlib import Path

from lyricvideo.gear_links import (
    GEAR_HEADER, PICKED_FILE, GearLink, gear_block, load_gear_links, pick_links, split_gear_block, usage_counts,
)


def _url(code: str) -> str:
    return f"https://www.amazon.com/dp/{code}?tag=t-20"


def _link(group: str, code: str, label: str = "") -> GearLink:
    return GearLink(group, label or code, _url(code))


def _write_list(path: Path, links: list[GearLink]) -> Path:
    path.write_text(json.dumps({"links": [{"group": l.group, "label": l.label, "url": l.url} for l in links]}),
                    encoding="utf-8")
    return path


def test_the_list_keeps_only_tagged_amazon_links_in_known_groups(tmp_path):
    good = {"group": "everyone", "label": "Clip-on tuner", "url": _url("T1")}
    path = tmp_path / "gear_links.json"
    path.write_text(json.dumps({"links": [
        good,
        {"group": "everyone", "label": "Elsewhere", "url": "https://www.example.com/dp/X?tag=t-20"},
        {"group": "everyone", "label": "Untagged", "url": "https://www.amazon.com/dp/X"},
        {"group": "drums", "label": "Sticks", "url": _url("D1")},
        {"group": "capo", "url": _url("C1")},
    ]}), encoding="utf-8")

    assert load_gear_links(path) == [GearLink("everyone", "Clip-on tuner", _url("T1"))]


def test_no_file_a_broken_file_or_a_wrong_shape_gives_no_links(tmp_path):
    assert load_gear_links(tmp_path / "missing.json") == []
    for text in ("not json", json.dumps({"links": 5}), json.dumps([]), json.dumps({"links": ["x", 3]})):
        path = tmp_path / "gear_links.json"
        path.write_text(text, encoding="utf-8")
        assert load_gear_links(path) == []


LIST = [
    _link("capo", "C1"), _link("capo", "C2"),
    _link("acoustic", "A1"), _link("acoustic", "A2"), _link("acoustic", "A3"),
    _link("harmonica", "H1"),
    _link("everyone", "E1"), _link("everyone", "E2"), _link("everyone", "E3"), _link("everyone", "E4"),
    _link("music_trial", "M1"),
]


def test_an_easy_video_gets_the_capo_first_then_its_instrument_then_everyday_gear():
    picks = pick_links(LIST, instrument="acoustic", harmonica=True, easy=True, usage=Counter())

    assert [p.group for p in picks] == ["capo", "acoustic", "acoustic", "harmonica", "everyone"]
    assert len({p.url for p in picks}) == 5


def test_the_least_shown_product_is_picked_first_ties_go_to_list_order():
    usage = Counter({_url("A1"): 3, _url("E1"): 1})

    picks = pick_links(LIST, instrument="acoustic", harmonica=False, easy=False, usage=usage)

    assert [p.label for p in picks] == ["A2", "A3", "E2", "E3", "E4"]


def test_no_instrument_known_fills_with_everyday_gear_and_never_repeats():
    short = [_link("everyone", "E1"), _link("everyone", "E2"), _link("everyone", "E3"), _link("capo", "C1")]

    picks = pick_links(short, instrument=None, harmonica=False, easy=False, usage=Counter())

    assert [p.label for p in picks] == ["E1", "E2", "E3"]


def test_the_music_trial_is_never_one_of_the_five():
    picks = pick_links(LIST, instrument="keys", harmonica=False, easy=False, usage=Counter())

    assert "music_trial" not in {p.group for p in picks} and [p.label for p in picks] == ["E1", "E2", "E3", "E4"]


def test_kept_picks_stay_and_only_the_missing_slots_are_filled():
    keep = [_link("acoustic", "A3"), _link("everyone", "E4")]
    usage = Counter({_url("A1"): 2, _url("E1"): 2})

    picks = pick_links(LIST, instrument="acoustic", harmonica=False, easy=False, usage=usage, keep=keep)

    assert [p.label for p in picks] == ["A3", "A2", "E4", "E2", "E3"]


def test_usage_counts_every_video_folder_including_easy_versions(tmp_path):
    for folder, codes in (("one", ["A1", "E1"]), ("two", ["A1"]), ("two/easychords", ["C1", "A1"])):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
        (tmp_path / folder / PICKED_FILE).write_text(json.dumps([_url(c) for c in codes]), encoding="utf-8")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / PICKED_FILE).write_text("not json", encoding="utf-8")

    assert usage_counts(tmp_path) == Counter({_url("A1"): 3, _url("E1"): 1, _url("C1"): 1})


def test_the_block_has_the_disclosure_header_the_capo_fret_and_the_trial_last():
    picks = [GearLink("capo", "Capo", _url("C1")), GearLink("everyone", "Clip-on tuner", _url("T1"))]
    trial = GearLink("music_trial", "Try Amazon Music Unlimited free", "https://www.amazon.com/music/unlimited?tag=t-20")

    assert gear_block(picks, trial, 2) == (
        "🎸 Gear for playing along, picked for this song\n"
        "This channel doesn't earn anything from YouTube ads, so it runs on support from viewers like you. If you need "
        "any of this gear, buying it through these links costs you nothing extra, and the small commission I earn helps "
        "keep new play-alongs coming. As an Amazon Associate I earn from qualifying purchases.\n"
        "Capo (this version uses one, on fret 2): https://www.amazon.com/dp/C1?tag=t-20\n"
        "Clip-on tuner: https://www.amazon.com/dp/T1?tag=t-20\n"
        "Try Amazon Music Unlimited free: https://www.amazon.com/music/unlimited?tag=t-20"
    )
    assert gear_block(picks, None, None).splitlines()[2] == "Capo: https://www.amazon.com/dp/C1?tag=t-20"


def test_no_picks_and_no_trial_is_no_block():
    assert gear_block([], None, None) == ""


def test_split_gear_block_takes_out_only_the_gear_paragraph():
    block = gear_block([GearLink("everyone", "Picks", _url("P1"))], None, None)

    assert block.startswith(GEAR_HEADER)
    assert split_gear_block(f"Desc\n\n📌 note\n\n{block}\n\n☕ Tips") == (block, "Desc\n\n📌 note\n\n☕ Tips")
    assert split_gear_block("Desc\n\n☕ Tips") == ("", "Desc\n\n☕ Tips")


# --- Task 2: the song's instrument (asked once) and a video's block -------------------------------------------------

from types import SimpleNamespace

from lyricvideo.gear_links import gear_block_for_video, song_instrument


class _Claude:
    """A fake Anthropic client: each call returns the next reply (an Exception is raised instead)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0
        self.messages = self

    def create(self, **kwargs):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)], stop_reason="end_turn")


def _song(root: Path, name: str = "heart-of-gold", **info) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "song_info.json").write_text(json.dumps({"title": "Heart of Gold", "artist": "Neil Young", **info}),
                                           encoding="utf-8")
    return folder


def _info(folder: Path) -> dict:
    return json.loads((folder / "song_info.json").read_text(encoding="utf-8"))


GEAR = [
    _link("capo", "C1"),
    _link("acoustic", "A1"), _link("acoustic", "A2"), _link("acoustic", "A3"),
    _link("harmonica", "H1"),
    _link("everyone", "E1"), _link("everyone", "E2"), _link("everyone", "E3"),
    GearLink("music_trial", "Try Amazon Music Unlimited free", _url("M1")),
]


def test_the_instrument_is_asked_once_and_saved_with_the_song(tmp_path):
    song = _song(tmp_path)

    assert song_instrument(song, _Claude("INSTRUMENT: piano\nHARMONICA: no")) == ("keys", False)
    assert _info(song)["gear_group"] == "keys" and _info(song)["harmonica"] is False
    assert _info(song)["title"] == "Heart of Gold"
    never = _Claude(RuntimeError("must not be asked"))
    assert song_instrument(song, never) == ("keys", False) and never.calls == 0


def test_a_failed_or_unclear_answer_is_not_saved(tmp_path):
    song = _song(tmp_path)

    assert song_instrument(song, _Claude(RuntimeError("API down"))) == (None, False)
    assert song_instrument(song, _Claude("INSTRUMENT: banjo\nHARMONICA: no")) == (None, False)
    assert "gear_group" not in _info(song)


def test_an_easy_version_uses_its_songs_instrument_and_its_capo_fret(tmp_path):
    song = _song(tmp_path, gear_group="acoustic", harmonica=True)
    easy = song / "easychords"
    easy.mkdir()
    (easy / "easy_chord_capo.json").write_text(json.dumps({"capo_fret": 2, "shape_key": "C major",
                                                           "original_key": "D major", "original_title": "Heart of Gold"}),
                                               encoding="utf-8")
    links = _write_list(tmp_path / "gear_links.json", GEAR)

    block = gear_block_for_video(easy, None, links_path=links).splitlines()

    assert block[0] == GEAR_HEADER
    assert block[2] == f"Capo (this version uses one, on fret 2): {_url('C1')}"
    assert block[3:5] == [f"A1: {_url('A1')}", f"A2: {_url('A2')}"] and block[5] == f"H1: {_url('H1')}"
    assert block[-1] == f"Try Amazon Music Unlimited free: {_url('M1')}"


def test_a_video_keeps_its_links_when_products_are_added_later(tmp_path):
    song = _song(tmp_path, gear_group="acoustic", harmonica=False)
    links = _write_list(tmp_path / "gear_links.json", GEAR)
    first = gear_block_for_video(song, None, links_path=links)

    _write_list(links, [_link("acoustic", "A0"), _link("everyone", "E0"), *GEAR])

    assert gear_block_for_video(song, None, links_path=links) == first


def test_a_removed_product_is_replaced_and_the_others_stay(tmp_path):
    song = _song(tmp_path, gear_group="acoustic", harmonica=False)
    links = _write_list(tmp_path / "gear_links.json", GEAR)
    first = gear_block_for_video(song, None, links_path=links).splitlines()

    _write_list(links, [link for link in GEAR if link.label != "A1"])
    second = gear_block_for_video(song, None, links_path=links).splitlines()

    assert [line for line in first if line not in second] == [f"A1: {_url('A1')}"]
    assert [line for line in second if line not in first] == [f"A3: {_url('A3')}"]


def test_a_dry_run_writes_no_picks_and_no_instrument(tmp_path):
    song = _song(tmp_path)
    links = _write_list(tmp_path / "gear_links.json", GEAR)

    block = gear_block_for_video(song, _Claude("INSTRUMENT: acoustic guitar\nHARMONICA: yes"), save=False,
                                 links_path=links)

    assert f"H1: {_url('H1')}" in block and f"A1: {_url('A1')}" in block
    assert not (song / PICKED_FILE).exists() and "gear_group" not in _info(song)


def test_no_list_means_no_block_and_no_claude_call(tmp_path):
    song = _song(tmp_path)
    never = _Claude(RuntimeError("must not be asked"))

    assert gear_block_for_video(song, never, links_path=tmp_path / "missing.json") == ""
    assert never.calls == 0 and not (song / PICKED_FILE).exists()


def test_new_videos_get_the_products_shown_least(tmp_path):
    links = _write_list(tmp_path / "gear_links.json", GEAR)
    first = _song(tmp_path, "one", gear_group="acoustic", harmonica=False)
    second = _song(tmp_path, "two", gear_group="acoustic", harmonica=False)

    gear_block_for_video(first, None, links_path=links)
    block = gear_block_for_video(second, None, links_path=links)

    assert f"A3: {_url('A3')}" in block and f"A2: {_url('A2')}" not in block    # A3 unshown; A1 beats A2 on order


def test_without_claude_an_unknown_songs_picks_are_shown_but_not_saved_for_good(tmp_path):
    song = _song(tmp_path)
    links = _write_list(tmp_path / "gear_links.json", GEAR)

    block = gear_block_for_video(song, None, links_path=links)

    assert f"E1: {_url('E1')}" in block and not (song / PICKED_FILE).exists()
    later = gear_block_for_video(song, _Claude("INSTRUMENT: acoustic guitar\nHARMONICA: no"), links_path=links)
    assert f"A1: {_url('A1')}" in later and (song / PICKED_FILE).exists()


def test_a_label_youtube_would_refuse_is_skipped(tmp_path):
    path = _write_list(tmp_path / "gear_links.json", [_link("everyone", "P1", "Picks <3 pack"),
                                                       _link("everyone", "P2", "Picks -> 12 pack"),
                                                       _link("everyone", "T1", "Clip-on tuner")])

    assert [link.label for link in load_gear_links(path)] == ["Clip-on tuner"]


def test_one_video_gets_a_mix_of_kinds_before_any_kind_repeats():
    # Live dry run 12-12: four clip-on tuners on one video. Each video should get a tuner, picks, a strap...
    everyday = [GearLink("everyone", f"Tuner {n}", _url(f"T{n}"), kind="tuner") for n in (1, 2, 3)] + [
        GearLink("everyone", "Picks", _url("P1"), kind="picks"),
        GearLink("everyone", "Strap", _url("S1"), kind="strap"),
        GearLink("everyone", "Stand", _url("ST1"), kind="stand"),
    ]

    picks = pick_links(everyday, instrument=None, harmonica=False, easy=False, usage=Counter())

    assert [p.label for p in picks] == ["Tuner 1", "Picks", "Strap", "Stand", "Tuner 2"]


def test_an_instruments_two_products_are_of_different_kinds():
    acoustic = [GearLink("acoustic", "Guitar 1", _url("G1"), kind="guitar"),
                GearLink("acoustic", "Guitar 2", _url("G2"), kind="guitar"),
                GearLink("acoustic", "Strings", _url("S1"), kind="strings")]

    picks = pick_links(acoustic, instrument="acoustic", harmonica=False, easy=False, usage=Counter())

    assert [p.label for p in picks] == ["Guitar 1", "Strings"]


def test_a_products_kind_comes_from_the_list_else_from_its_label(tmp_path):
    path = tmp_path / "gear_links.json"
    path.write_text(json.dumps({"links": [
        {"group": "everyone", "label": "Clip-on tuner (Snark)", "url": _url("T1"), "kind": " Tuner "},
        {"group": "everyone", "label": "Picks (Dunlop Tortex)", "url": _url("P1")},
    ]}), encoding="utf-8")

    first, second = load_gear_links(path)

    assert (first.kind_key, second.kind_key) == ("tuner", "picks")
