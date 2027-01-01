"""The guitar and bass parts: each kept in the song folder, and no video ever stopped by them."""
import json

import pytest

import lyricvideo.band_parts as band
from lyricvideo.band_parts import BASS_FILE, GUITAR_FILE, bass_part_for_render, guitar_part_for_render
from lyricvideo.bass_part import BassNote, BassPart
from lyricvideo.guitar_part import GuitarPart
from lyricvideo.melody_tab import Note

GUITAR = GuitarPart([Note(1, 1.4, 52, .8, "lead")], [2.0], [(1.5, 3.0)])
BASS = BassPart([BassNote(1.0, 1.5, 33)], [BassNote(2.0, 2.5, 35)])
BOTH = pytest.mark.parametrize("ask, file, part", [(guitar_part_for_render, GUITAR_FILE, GUITAR), (bass_part_for_render, BASS_FILE, BASS)])


@BOTH
def test_a_part_is_kept_reused_and_made_again_for_other_audio(tmp_path, capsys, ask, file, part):
    audio, made = tmp_path / "a.mp3", []

    def build(path):
        made.append(path)
        return part

    audio.write_bytes(b"one")
    assert ask(tmp_path, "a.mp3", build=build) == ask(tmp_path, "a.mp3", build=build) == part and len(made) == 1
    (tmp_path / file).write_text("{")
    assert ask(tmp_path, "a.mp3", build=build) == part and len(made) == 2
    audio.write_bytes(b"other")
    ask(tmp_path, "a.mp3", build=build)
    assert len(made) == 3 and json.loads((tmp_path / file).read_text())["part"] == part.to_json()
    (tmp_path / "easychords").mkdir()
    assert ask(tmp_path / "easychords", "a.mp3", build=build) == part and len(made) == 3    # an EASY version: its song's
    capsys.readouterr()


@BOTH
def test_a_failure_gives_none_with_one_warning_and_is_tried_again(tmp_path, capsys, ask, file, part):
    assert ask(tmp_path, "gone.mp3") is None
    (tmp_path / "a.mp3").write_bytes(b"x")
    assert ask(tmp_path, "a.mp3", build=lambda audio: 1 / 0) is None and not (tmp_path / file).exists()
    assert capsys.readouterr().err.count("WARNING") == 2
    assert ask(tmp_path, "a.mp3", build=lambda audio: part) == part


def test_the_guitar_comes_from_a_split_and_the_bass_from_the_music_without_the_voice(tmp_path, monkeypatch):
    heard = []
    monkeypatch.setattr(band, "split_song", lambda audio, tmp: tmp)
    monkeypatch.setattr(band, "listen_to_guitar", lambda stems: heard.append(stems.parent) or GUITAR)
    monkeypatch.setattr(band, "listen_to_bass", lambda music: heard.append(music) or BASS)
    (tmp_path / "a.mp3").write_bytes(b"x")
    (tmp_path / "htdemucs" / "a").mkdir(parents=True)
    (tmp_path / "htdemucs" / "a" / "no_vocals.wav").write_bytes(b"x")
    assert (guitar_part_for_render(tmp_path, "a.mp3"), bass_part_for_render(tmp_path, "a.mp3")) == (GUITAR, BASS)
    assert heard == [tmp_path, tmp_path / "htdemucs" / "a" / "no_vocals.wav"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.mp3", BASS_FILE, GUITAR_FILE, "htdemucs"]


def test_a_riff_named_as_picked_is_shown_as_notes_not_strums(tmp_path, capsys):
    """Who'll Stop the Rain (12-29): its picked intro lies over a strummed guitar and came out as strumming."""
    from lyricvideo.guitar_part import GuitarPart
    from lyricvideo.melody_tab import Note

    (tmp_path / "a.mp3").write_bytes(b"x")
    notes = [Note(1, 1.2, 55, .6, "lead"), Note(1.5, 1.7, 59, .42, "lead"), Note(15, 15.2, 59, .42, "lead")]
    heard = lambda _audio: GuitarPart(notes, [1.0, 1.5, 15.0], [(0.0, 20.0)])       # noqa: E731
    assert guitar_part_for_render(tmp_path, "a.mp3", build=heard).strummed == [(0.0, 20.0)]
    (tmp_path / "guitar_picked.json").write_text("[[0, 12], [18, 30]]")
    part = guitar_part_for_render(tmp_path, "a.mp3", build=heard)
    assert part.strummed == [(12.0, 18.0)] and part.strums == [15.0]
    assert [n.start for n in part.notes] == [1, 15]                                 # the faint note under the riff is left out
    (tmp_path / "guitar_picked.json").write_text("oops")
    assert guitar_part_for_render(tmp_path, "a.mp3", build=heard).strums == [1.0, 1.5, 15.0]
    assert "guitar_picked.json" in capsys.readouterr().err


def test_a_guitar_part_checked_against_published_tabs_is_never_covered_by_the_ears_own_solo(tmp_path):
    """Don't Stop Believin' (2027-01-01): the solo checked note by note was replaced on screen by what was heard unaided."""
    from lyricvideo.melody_tab import MelodyTab, Section

    sung, solo = Note(1, 2, 64, .8, "melody"), Note(5, 9, 68, .8, "lead")
    tab = MelodyTab([Section(0, 4, "melody"), Section(4, 9, "lead")], [sung, solo], 1, 0)
    assert band.without_ears_solo(tab, tmp_path) is tab and band.without_ears_solo(None, tmp_path) is None
    saved = {"made_from": [1], "part": GUITAR.to_json()}
    (tmp_path / GUITAR_FILE).write_text(json.dumps(saved))
    assert band.without_ears_solo(tab, tmp_path) is tab                                     # heard only: the solo stands
    (tmp_path / GUITAR_FILE).write_text(json.dumps({**saved, "checked_with": ["a tab"]}))
    (tmp_path / "easychords").mkdir()
    for folder in (tmp_path, tmp_path / "easychords"):
        assert band.without_ears_solo(tab, folder).notes == [sung]
