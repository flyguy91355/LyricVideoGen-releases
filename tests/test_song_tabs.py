import json
from fractions import Fraction
from pathlib import Path

import pytest

from lyricvideo import song_tabs as st
from lyricvideo.guitar_part import GuitarPart, lay_out_guitar
from lyricvideo.models import ChordEvent, ChordTrack
from lyricvideo.tab_folder import STANDARD, STANDARD_BASS, SavedPart, SavedTabs
from lyricvideo.tab_pdf import Bar, Strike, TabPart

BEATS = [(0.5 * i, i % 4 + 1) for i in range(33)]                # eight bars of two seconds
CHORDS = ["A", "C", "D", "E", "Bb", "C", "A", "D"]
ROOTS = [0, 3, 5, 7, 1, 3, 0, 5]                                # the bass's fret on the E string, bar by bar


def _bar(*strikes, **more):
    """strikes: (sixteenth, {string: fret})"""
    return Bar([Strike(Fraction(o), Fraction(4), {s: str(f) for s, f in frets.items()}, **more) for o, frets in strikes], Fraction(16), True)


def _saved(lead=None, rhythm=True, bass=True):
    parts = []
    if bass:
        parts.append(SavedPart(Path("bass.pdf"), "bass", TabPart(4, [_bar(*((o, {3: f}) for o in (0, 4, 8, 12))) for f in ROOTS]), STANDARD_BASS))
    if rhythm:
        bars = [_bar((0, {4: f, 5: f}), (8, {4: f, 5: f})) for f in ROOTS]
        parts.append(SavedPart(Path("rhythm.pdf"), "rhythm", TabPart(6, bars), STANDARD))
    if lead:
        parts.append(SavedPart(Path("lead.pdf"), "lead", TabPart(6, [lead.get(b, _bar()) for b in range(8)]), STANDARD))
    return SavedTabs(Path("folder"), parts, [])


def _hear(t):
    bar = min(7, int((t + .01) / 2))
    level = {m: 0.0 for m in range(28, 53)}
    level[28 + ROOTS[bar]] = 30.0
    return level, dict(level)


def test_the_lead_is_shown_where_it_plays_and_the_rhythm_guitar_elsewhere():
    lead = {2: _bar((0, {0: 12}), (4, {1: 13}), bends={0: 2}, how={1: "legato"})}
    got = st.from_tabs(_saved(lead), BEATS, _hear, lambda t, m: 1.0)
    assert got.problem == "" and got.bars == list(range(8)) and got.shares == {"guitar": 1.0, "bass": 1.0}
    solo = [n for n in got.guitar.notes if 4 <= n.start < 6]
    assert [(n.start, n.midi, n.place, n.how) for n in solo] == [(4.0, 78, (0, 12, 2), ""), (4.5, 72, (1, 13, 0), "legato")]
    assert got.guitar.rhythm == [(0.0, 4.0), (6.0, 16.0)]
    assert [n.midi for n in got.bass.notes[:5]] == [28, 28, 28, 28, 31]
    assert GuitarPart.from_json(got.guitar.to_json()).rhythm == got.guitar.rhythm


def test_one_held_lead_note_does_not_stop_the_rhythm_guitar():
    """Eye of the Tiger, bar 49: the chug went silent for a bar."""
    chug, note, fill = {0.0: [(48,)], 4.0: [(48,)]}, {0.0: [(63,)]}, {0.0: [(63,)], 4.0: [(65,)]}
    whose = lambda lead: [kind for kind, _bar in st.guitar_by_bar([("lead", lead), ("rhythm", [chug] * 4)], 4)]     # noqa: E731
    assert whose([{}, note, {}, {}]) == ["rhythm"] * 4
    assert whose([{}, fill, {}, {}]) == ["rhythm", "lead", "rhythm", "rhythm"]
    assert whose([{}, fill, note, {}]) == ["rhythm", "lead", "lead", "rhythm"]


@pytest.mark.parametrize("saved, hear, starts, words", [
    (_saved(bass=False), _hear, 1.0, "no printed tab of the bass"),
    (_saved(rhythm=False), _hear, 1.0, "no printed tab of a guitar"),
    (_saved(), lambda t: ({m: 10.0 for m in range(28, 53)},) * 2, 1.0, "does not fit this recording"),
    (_saved(), _hear, 0.0, "only 0% of the guitar tab's notes are on the record"),
])
def test_what_is_missing_or_wrong_is_said(saved, hear, starts, words):
    assert words in st.from_tabs(saved, BEATS, hear, lambda t, m: starts).problem


def test_the_bass_row_has_the_tabs_own_notes_strings_and_frets():
    """Eye of the Tiger: 16 quick notes were taken for slides, and 44 stood on another string than in the print."""
    from lyricvideo.bass_part import BassPart, bass_line, bass_strings, place_bass

    saved = _saved()
    saved.parts[0].tab.bars[1] = _bar((0, {3: 10}), (14, {3: 0}), (15, {3: 1}))             # high on the low string; two quick ones
    part = BassPart.from_json(st.from_tabs(saved, BEATS, _hear, lambda t, m: 1.0).bass.to_json())
    line = bass_line(part, ChordTrack([ChordEvent(0, 16, "F#")], key="F# major", bpm=120))
    assert [(round(n.start, 3), s, f) for n, s, f in place_bass(line, bass_strings(line)) if 2 <= n.start < 4] == [
        (2.0, 3, 10), (3.75, 3, 0), (3.875, 3, 1)]


def test_other_published_versions_back_a_part_or_it_needs_more_of_the_record():
    from lyricvideo.tab_sites import TextVersion

    low = [40 + f for f in ROOTS]
    same, other = TextVersion("a", [low], [[n - 12 for n in low]]), TextVersion("b", [[41, 43, 46, 50, 41, 46]], [])
    backed = st.from_tabs(_saved(), BEATS, _hear, lambda t, m: 1.0, [same, other])
    assert backed.backed == {"guitar": 1, "bass": 1} and backed.problem == ""
    alone = st.from_tabs(_saved(), BEATS, _hear, lambda t, m: float(t < 12), [other])      # 75% on the record
    assert alone.backed["guitar"] == 0 and "no other published version of the guitar was found" in alone.problem
    assert st.from_tabs(_saved(), BEATS, _hear, lambda t, m: float(t < 12), [same]).problem == ""


def test_a_note_past_a_bar_the_record_has_shorter_is_not_moved_into_the_next():
    clock = st.Clock([(0, 1), (1, 2), (2, 1), (3, 2), (4, 3), (5, 4), (6, 1)])
    assert clock(0, 4) == 1 and clock(0, 8) is None and clock(1, 2) == 2.5 and clock(9, 0) is None


def test_an_easy_version_strums_the_rhythm_guitars_chords_in_capo_shapes():
    """Owner, 2027-01-01: "only the capo and chords shapes would change"."""
    got = st.from_tabs(_saved({2: _bar((0, {0: 12}), (8, {0: 10}))}), BEATS, _hear, lambda t, m: 1.0).guitar
    track = ChordTrack([ChordEvent(0, 16, "G")], key="G major", bpm=120)
    notes, strums = lay_out_guitar(got, track, capo=2, lead_capo=0)
    assert [(n.start, n.fret) for n in notes] == [(4.0, 12), (5.0, 10)]
    assert [s.start for s in strums][:3] == [0.0, 1.0, 2.0] and strums[0].frets
    main, none = lay_out_guitar(got, track)
    assert len(main) == 2 * 2 * 7 + 2 and none == []


def test_chord_changes_go_onto_the_tabs_strikes_and_wrong_chords_show():
    track = ChordTrack([ChordEvent(0, 4.2, "G"), ChordEvent(4.2, 8.0, "C"), ChordEvent(8.0, 12, "D")], key="G major", bpm=120)
    strikes = [(t / 2, {0: 43, 1: 48, 2: 50}[int(t // 8)]) for t in range(24)]
    moved, share = st.chords_on_tab(track, strikes)
    assert [(e.start, e.end, e.label) for e in moved.events] == [(0, 4.0, "G"), (4.0, 8.0, "C"), (8.0, 12, "D")] and share == 1
    assert st.chords_on_tab(track, [(t, m + 1) for t, m in strikes])[1] < 0.5
    assert st.chords_on_tab(track, strikes[:5])[1] is None


def test_a_wrong_chord_gets_the_name_the_same_notes_have_elsewhere():
    """Eye of the Tiger: Cm Bb in two choruses, heard as Fm Bb in the third; a name seen once, or a chord that fits, changes nothing."""
    cm, bb, fm = (48, (0, 7), (0, 7)), (46, (5, 10), (5, 10)), (41, (0, 5, 8), (0, 5, 8))
    events, strikes, t = [], [], 0.0
    for names in (("Cm", "Bb", "Fm"), ("Cm", "Bb", "Fm"), ("Fm", "Bb", "Fm")):
        for name, strike in zip(names, (cm, bb, fm)):
            events.append(ChordEvent(t, t + 2, name))
            strikes.append((t, *strike))
            t += 2
    fixed = st.same_notes_same_chord(ChordTrack(events, key="C minor", bpm=120), strikes).events
    assert [e.label for e in fixed] == ["Cm", "Bb", "Fm"] * 3 and [e.start for e in fixed] == [2.0 * i for i in range(9)]
    held = ChordTrack([*events[:6], ChordEvent(12, 18, "Cm")], key="C minor", bpm=120)        # a quick Bb inside a long Cm
    got = st.same_notes_same_chord(held, [*strikes[:6], (12, *cm), (14, *bb), (14.5, *cm)]).events[6:]
    assert [(e.start, e.end, e.label) for e in got] == [(12, 14, "Cm"), (14, 14.5, "Bb"), (14.5, 18, "Cm")]
    once = st.same_notes_same_chord(ChordTrack(events[1:3] + events[6:], key="", bpm=120), [strikes[0], *strikes[6:]])
    assert [e.label for e in once.events] == ["Bb", "Fm", "Fm", "Bb", "Fm"]
    passing = [*strikes[:6], (12, 51, (3, 7), (3, 7, 10)), (13, 51, (3, 7), (3, 7, 10))]                # Eb and G over a Bb in the bass: still Cm
    assert [e.label for e in st.same_notes_same_chord(held, passing).events[6:]] == ["Cm"]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    import lyricvideo.band_parts
    import lyricvideo.published_tab
    import lyricvideo.stems
    import lyricvideo.tab_folder
    import lyricvideo.tab_sites
    import lyricvideo.time_signature
    from lyricvideo.bars import Bars
    from lyricvideo.models import Song, save_song
    from lyricvideo.time_signature import SongTime

    work, root = tmp_path / "work", tmp_path / "tabs"
    work.mkdir()
    (root / "Song - Band").mkdir(parents=True)
    (root / "Song - Band" / "bass.pdf").write_bytes(b"%PDF")
    (work / "a.mp3").write_bytes(b"music")
    save_song(Song(title="Song", audio_path="a.mp3", lines=[], chord_track=ChordTrack([ChordEvent(2 * b, 2 * b + 2, c) for b, c in enumerate(CHORDS)], key="G major", bpm=120)), work / "lyrics_timed.json")
    calls = []
    monkeypatch.setattr(lyricvideo.tab_sites, "versions_for", lambda *a: [])
    monkeypatch.setattr(lyricvideo.tab_folder, "read_saved_tabs", lambda *a: calls.append(a) or _saved())
    monkeypatch.setattr(lyricvideo.time_signature, "song_time_for_render", lambda *a: SongTime(Bars(BEATS, 4, 1.0), "4/4"))
    monkeypatch.setattr(lyricvideo.stems, "stem_for", lambda *a: work / "no_vocals.wav")
    monkeypatch.setattr(lyricvideo.band_parts, "split_song", lambda audio, tmp: tmp)
    monkeypatch.setattr(lyricvideo.published_tab, "bass_ears", lambda *a: (_hear, None))
    monkeypatch.setattr(lyricvideo.published_tab, "guitar_starts", lambda wav: lambda t, m: 1.0)
    return work, root, calls


def test_a_songs_parts_are_written_once_and_used_by_the_video(folder):
    from lyricvideo.band_parts import bass_part_for_render, guitar_part_for_render

    work, root, calls = folder
    settle = lambda: st.settle_from_tabs(work, "a.mp3", "Song", "Band", root=root)       # noqa: E731
    assert settle() == "" and settle() == "" and len(calls) == 1
    assert json.loads((work / "guitar_part.json").read_text())["checked_with"] == ["bass.pdf", "rhythm.pdf"]
    assert json.loads((work / "song_tabs.json").read_text())["chords"]
    no = lambda audio: pytest.fail("listened again")                                     # noqa: E731
    assert guitar_part_for_render(work, "a.mp3", build=no).rhythm and bass_part_for_render(work, "a.mp3", build=no).notes
    (root / "Song - Band" / "lead.pdf").write_bytes(b"%PDF more")                        # another part was printed
    assert settle() == "" and len(calls) == 2


def test_no_folder_is_said_and_a_song_settled_by_hand_stays(folder):
    work, root, calls = folder
    assert "no folder of printed tabs for Song - Other" in st.settle_from_tabs(work, "a.mp3", "Song", "Other", root=root)
    (work / "guitar_part.json").write_text(json.dumps({"checked_with": ["by hand"], "part": {}}))
    assert st.settle_from_tabs(work, "a.mp3", "Song", "Band", root=root) == "" and not calls
