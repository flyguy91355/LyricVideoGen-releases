import json
from types import SimpleNamespace as NS

import pytest

import lyricvideo.time_signature as ts
from lyricvideo.beat_grid import BeatGrid
from lyricvideo.time_signature import SongTime, decide, published_time_signature, song_time_for_render


def _grid(n, lines):
    return BeatGrid([i * 0.5 for i in range(n)], [i * 0.5 for i in lines])


FOUR, THREE, SIX = (_grid(96, range(0, 96, m)) for m in (4, 3, 6))
LOOSE_FOUR = _grid(96, sorted({*range(0, 96, 4), *range(1, 96, 8)}))


class Client:
    def __init__(self, text="4/4", searched=True, error=None):
        self.calls, self.text, self.searched, self.error = 0, text, searched, error
        self.messages = NS(create=self._create)

    def _create(self, **_kw):
        self.calls += 1
        if self.error:
            raise self.error
        found = [NS(type="web_search_tool_result", content=[NS(url="https://a.com")] if self.searched else [])]
        return NS(stop_reason="end_turn", content=[*found, NS(type="text", text=self.text)])


@pytest.mark.parametrize("grid, published, shown, per_bar", [
    (FOUR, None, "4/4", 4), (FOUR, "4/4", "4/4", 4), (FOUR, "12/8", "12/8", 4),
    (FOUR, "3/4", "", 4), (FOUR, "6/8", "", 4),
    (THREE, None, "", 3), (THREE, "3/4", "3/4", 3), (THREE, "4/4", "", 3), (THREE, "6/8", "6/8", 6),
    (SIX, None, "", 6), (SIX, "6/8", "6/8", 6), (SIX, "3/4", "3/4", 6),
])
def test_what_is_shown(grid, published, shown, per_bar):
    found = decide(grid, published)
    assert (found.signature, found.bars.per_bar) == (shown, per_bar)


def test_loose_bars_draw_no_lines_and_need_a_published_four():
    assert decide(LOOSE_FOUR, None) == SongTime(None, "")
    assert decide(LOOSE_FOUR, "4/4") == SongTime(None, "4/4")
    assert decide(LOOSE_FOUR, "3/4") == SongTime(None, "")
    assert decide(None, "4/4") == SongTime()


def test_the_lookup():
    assert published_time_signature(Client("6/8"), "T", "A") == "6/8"
    assert published_time_signature(Client("unknown"), "T", "A") == ""
    assert published_time_signature(Client("4/4 or 2/2"), "T", "A") == ""
    assert published_time_signature(Client("4/4", searched=False), "T", "A") == ""        # from memory
    assert published_time_signature(Client(error=OSError("down")), "T", "A") is None


@pytest.fixture
def song(tmp_path):
    folder = tmp_path / "song"
    folder.mkdir()
    (folder / "a.mp3").write_bytes(b"x")
    (folder / "song_info.json").write_text(json.dumps({"title": "T", "artist": "A"}))
    (folder / "chord_listens.json").write_text(json.dumps({"beats": THREE.to_json()}))
    return folder


def test_kept_in_the_folder_until_the_beats_change(song):
    client = Client("3/4")
    assert song_time_for_render(song, "a.mp3", client).signature == "3/4"
    assert song_time_for_render(song, "a.mp3", client).signature == "3/4" and client.calls == 1
    (song / "chord_listens.json").write_text(json.dumps({"beats": FOUR.to_json()}))
    assert song_time_for_render(song, "a.mp3", client).signature == "" and client.calls == 2


def test_a_lookup_that_failed_is_tried_again(song):
    assert song_time_for_render(song, "a.mp3", Client(error=OSError("down"))).signature == ""
    assert song_time_for_render(song, "a.mp3", Client("3/4")).signature == "3/4"


def test_an_easy_version_uses_its_songs(song):
    (song / "easychords").mkdir()
    (song / "easychords" / "a.mp3").write_bytes(b"x")
    found = song_time_for_render(song / "easychords", "a.mp3", Client("3/4"))
    assert found.signature == "3/4" and (song / ts.FILE).exists() and not (song / "easychords" / ts.FILE).exists()


def test_our_own_songs_are_never_looked_up(song):
    (song / "AI_GENERATED.txt").write_text("ours")
    client = Client("3/4")
    found = song_time_for_render(song, "a.mp3", client)
    assert client.calls == 0 and found.signature == "" and found.bars.per_bar == 3


def test_without_saved_beats_the_beat_finder_is_run(song, monkeypatch):
    (song / "chord_listens.json").unlink()
    monkeypatch.setattr(ts, "find_beats", lambda audio: FOUR)
    assert song_time_for_render(song, "a.mp3").signature == "4/4"
    monkeypatch.setattr(ts, "find_beats", lambda audio: None)
    (song / ts.FILE).unlink()
    assert song_time_for_render(song, "a.mp3") == SongTime()


def test_nothing_here_stops_a_video(tmp_path):
    assert song_time_for_render(tmp_path / "gone", "a.mp3") == SongTime()
