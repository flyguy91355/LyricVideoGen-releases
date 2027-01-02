"""An AI song's guitar, bass and chords, which no published tab can check (owner, 2027-01-01)."""
import json

import lyricvideo.band_parts as bp
import lyricvideo.by_ear as be
from lyricvideo.bars import Bars
from lyricvideo.bass_part import BassNote, BassPart
from lyricvideo.guitar_part import GuitarPart
from lyricvideo.models import ChordEvent, ChordTrack, Song, save_song
from lyricvideo.melody_tab import Note
from lyricvideo.time_signature import SongTime

BARS = Bars([(0.5 * i, i % 4 + 1) for i in range(41)], 4, 1.0)                       # ten bars of two seconds
TRACK = ChordTrack([ChordEvent(0, 20, "Em")], key="E minor", bpm=120)
RIFF = ((0.0, 40), (0.75, 38), (1.0, 40), (1.5, 43))


def _bass(skip=(), extra=()):
    notes = [BassNote(2.0 * b + t, 2.0 * b + t + 0.2, m) for b in range(10) for t, m in RIFF if (b, t) not in skip]
    return BassPart(sorted([*notes, *extra], key=lambda n: n.start))


def test_bars_that_go_alike_vote():
    got = be.vote_bass(_bass({(3, 0.75)}, [BassNote(8.25, 8.4, 46)]), TRACK, BARS)
    assert [(round(n.start, 2), n.midi) for n in got.notes] == [(n.start, n.midi) for n in _bass().notes]


def test_a_bar_of_its_own_and_a_song_without_bars_stay_as_heard():
    lone = [BassNote(20.0 - 2 + t, 20.0 - 2 + t + 0.2, m) for t, m in ((0.0, 45), (0.5, 47), (1.0, 48))]
    part = BassPart([n for n in _bass().notes if n.start < 18] + lone)
    assert be.vote_bass(part, TRACK, BARS).notes[-3:] == lone
    assert be.vote_bass(part, TRACK, None) is part


def _guitar(skip=(), extra=(), bars=range(10), riff=RIFF, strums=()):
    notes = [Note(2.0 * b + t, 2.0 * b + t + 0.2, m, 0.7, "lead") for b in bars for t, m in riff if (b, t) not in skip]
    return GuitarPart(sorted([*notes, *extra], key=lambda n: n.start), list(strums))


EMPTY = GuitarPart([], [])


def test_a_riff_that_comes_back_is_written_note_by_note():
    """Lane Four at Dawn, 2027-01-01: 461 notes heard, none shown ("doesnt have any lead guitar and barly shows rythem")."""
    stray = Note(8.25, 8.4, 46, 0.9, "lead")
    got = be.riff_and_strums(_guitar({(3, 0.75)}, [stray]), EMPTY, TRACK, BARS)
    assert [(round(n.start, 2), n.midi) for n in got.notes] == [(n.start, n.midi) for n in _guitar().notes]
    assert not got.strums and not got.strummed


def test_a_clear_high_note_heard_both_ways_is_the_leads_fill():
    fill = Note(8.5, 8.9, 67, 0.8, "lead")
    assert fill in be.riff_and_strums(_guitar(extra=[fill]), _guitar(extra=[fill]), TRACK, BARS).notes
    assert fill not in be.riff_and_strums(_guitar(extra=[fill]), EMPTY, TRACK, BARS).notes


def test_a_lead_figure_goes_on_over_other_low_notes_and_from_the_other_track():
    figure = ((0.25, 64), (0.625, 59), (1.0, 64), (1.75, 64))
    low = [Note(2.0 * b + k / 2, 2.0 * b + k / 2 + 0.2, 40 + (7 * b + 3 * k) % 11, 0.7, "lead") for b in range(10) for k in range(4)]
    got = be.riff_and_strums(EMPTY, _guitar(riff=figure, extra=low), TRACK, BARS)
    assert len(got.notes) == 40 and {n.midi for n in got.notes} == {59, 64}


def test_bars_without_a_riff_show_every_strum_and_a_stop_stays_a_stop():
    hits = [2.0 * b + t for b in range(10) for t in (0, 0.5, 0.75, 1.0, 1.5) if b != 6 and (b, t) != (2, 0.75)] + [12.0]
    got = be.riff_and_strums(EMPTY, _guitar(bars=(), strums=hits), TRACK, BARS)
    assert not got.notes and got.strummed == [(0.0, 20.0)]
    assert 4.75 in got.strums and [t for t in got.strums if 12 <= t < 14] == [12.0] and len(got.strums) == 46


def test_strums_keep_to_the_chords_and_a_song_without_bars_has_them_too():
    track = ChordTrack([ChordEvent(0, 5, "Em"), ChordEvent(5, 8, "A"), ChordEvent(8, 20, "N")], key="E minor", bpm=120)
    got = be.riff_and_strums(EMPTY, _guitar(bars=(), strums=[2.0, 2.5, 9.0]), track, BARS)
    assert got.strums == [0.0, 2.0, 2.5, 4.0, 5, 6.0]
    assert be.riff_and_strums(GuitarPart([], [2.5]), EMPTY, track, None).strums == [0, 2.5, 5]


def test_a_third_left_open_is_the_same_all_song_long():
    """Lane Four at Dawn: A in one verse, Am in the next, and the recording plays neither third."""
    track = ChordTrack([ChordEvent(0, 2, "A"), ChordEvent(2, 4, "Em"), ChordEvent(4, 6, "Am"), ChordEvent(6, 8, "B7"), ChordEvent(8, 10, "Bm"),
                        ChordEvent(10, 12, "B"), ChordEvent(12, 13, "E7"), ChordEvent(13, 14, "N"), ChordEvent(14, 15, "D/F#")], key="", bpm=120)
    thirds = [(.3, .3), (.5, .2), (.3, .35), (.3, .9), (.8, .3), (.3, .3), (.1, .1), (0, 0), (.9, .1)]
    got = [e.label for e in be.steady_thirds(track, thirds, "E minor").events]
    assert got == ["Am", "Em", "Am", "B7", "Bm", "Em", "N", "D/F#"]
    assert [e.label for e in be.steady_thirds(track, [(0, 0)] * 9).events] == [e.label for e in track.events]


def test_the_parts_are_settled_once_from_what_was_heard(tmp_path, monkeypatch):
    (tmp_path / "a.mp3").write_bytes(b"x")
    save_song(Song("S", str(tmp_path / "a.mp3"), "", "", [], TRACK), tmp_path / "lyrics_timed.json")
    monkeypatch.setattr("lyricvideo.time_signature.song_time_for_render", lambda *a: SongTime(BARS, "4/4"))
    listened = []
    monkeypatch.setattr(be, "listen_to_all", lambda a: listened.append("guitar") or (_guitar(), EMPTY))
    monkeypatch.setattr(bp, "build_bass", lambda a: listened.append("bass") or _bass({(3, 0.75)}))
    be.settle_by_ear(tmp_path, "a.mp3")
    be.settle_by_ear(tmp_path, "a.mp3")
    assert listened == ["guitar", "bass"]
    assert json.loads((tmp_path / bp.BASS_FILE).read_text())["heard"] == _bass({(3, 0.75)}).to_json()
    no = lambda audio: 1 / 0                                                        # noqa: E731
    assert len(bp.bass_part_for_render(tmp_path, "a.mp3", build=no).notes) == 40
    guitar = bp.guitar_part_for_render(tmp_path, "a.mp3", build=no)
    assert len(guitar.notes) == 40


def test_the_keys_own_chord_wins_every_time_and_a_moments_chord_is_not_judged_alone():
    """E minor has Bm and, as its dominant, B: which one came was chance, so one spot was B in one verse and Bm in the next."""
    track = ChordTrack([ChordEvent(0, 2, "B"), ChordEvent(2, 4, "Bm"), ChordEvent(4, 5, "B"), ChordEvent(5, 7, "Em")], key="", bpm=120)
    got = be.steady_thirds(track, [(.3, .3), (.3, .3), (.2, .9), (.5, .1)], "E minor").events
    assert [(e.start, e.label) for e in got] == [(0, "Bm"), (5, "Em")]


def test_a_suno_song_s_bass_is_heard_in_its_own_track(tmp_path, monkeypatch):
    from lyricvideo import suno_song
    heard = []
    monkeypatch.setattr(bp, "listen_to_bass", lambda path: heard.append(path.name) or BassPart([]))
    monkeypatch.setattr(bp, "stem_for", lambda *a: tmp_path / "no_vocals.wav")
    bp.build_bass(tmp_path / "song.mp3")
    monkeypatch.setattr(suno_song, "write_part", lambda song, name, to: name == "bass")
    bp.build_bass(tmp_path / "song.mp3")
    assert heard == ["no_vocals.wav", "bass.wav"]


def test_bars_are_written_from_the_notes_both_listeners_have():
    bars = Bars([(i * 0.5, i % 4 + 1) for i in range(17)], 4, 1.0)
    track = ChordTrack(events=[ChordEvent(0.0, 8.0, "G")])
    alone = GuitarPart([Note(t * 0.5, t * 0.5 + 0.4, 55 + t, 0.9, "lead") for t in range(8)], [4.0, 5.0, 6.0, 7.0])
    sure = alone.notes[:4]
    out = be.riff_and_strums(alone, alone, track, bars, sure)
    assert [n.midi for n in out.notes] == [55, 56, 57, 58]                 # the second bar's were heard by one only: strummed
    assert out.strums and min(out.strums) >= 2.0


def test_a_bass_note_only_one_listener_has():
    track = ChordTrack(events=[ChordEvent(0.0, 8.0, "G")])
    part = BassPart([BassNote(0.0, 1.0, 31), BassNote(2.0, 3.0, 38), BassNote(4.0, 5.0, 32)])
    out = be.bass_of_both(part, [(0.02, 1.0, 43), (6.0, 7.0, 35), (2.1, 2.9, 36)], track)
    assert [(n.start, n.midi) for n in out.notes] == [(0.0, 31), (2.0, 38), (6.0, 35)]


def test_the_third_that_was_played_wins_over_the_one_in_the_sound():
    track = ChordTrack(events=[ChordEvent(0, 2, "Bbm"), ChordEvent(2, 4, "Eb"), ChordEvent(4, 6, "Ebm7"), ChordEvent(6, 8, "Gm")])
    notes = [(0.1, 1, 62), (1.0, 2, 50), (0.1, 1, 65),                     # D twice in Bbm
             (2.1, 3, 67), (3.0, 4, 66),                                   # both thirds of Eb: left alone
             (4.1, 5, 67)]                                                 # one note is no proof
    assert [e.label for e in be.thirds_played(track, notes).events] == ["Bb", "Eb", "Ebm7", "Gm"]


def test_picked_chords_are_told_from_a_lead():
    bars = Bars([(i * 0.5, i % 4 + 1) for i in range(9)], 4, 1.0)
    track = ChordTrack(events=[ChordEvent(0.0, 4.0, "G")])
    picked = [Note(t * 0.5, t * 0.5 + 0.4, m, 0.9, "lead") for t, m in enumerate((43, 50, 55, 59))]
    lead = [Note(2 + t * 0.5, 2.4 + t * 0.5, m, 0.9, "lead") for t, m in enumerate((61, 64, 66, 68))]
    part = GuitarPart(picked + lead, [])
    out = GuitarPart.from_json(be.riff_and_strums(part, part, track, bars, part.notes).to_json())
    assert [out.picks(n.start) for n in out.notes] == [True] * 4 + [False] * 4
    from lyricvideo.guitar_part import lay_out_guitar
    shown, _strums = lay_out_guitar(out, track, bars.starts, capo=2, lead_capo=0)
    from lyricvideo.guitar_part import STRINGS
    assert [STRINGS[n.string] + n.fret + (2 if n.start < 2 else 0) for n in shown] == [43, 50, 55, 59, 61, 64, 66, 68]
