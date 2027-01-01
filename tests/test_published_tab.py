"""A published tab is checked against the record: its notes are used where they are heard, and the record wins where they differ."""
import json

from lyricvideo.band_parts import GUITAR_FILE, guitar_part_for_render
from lyricvideo.bass_part import BassNote, BassPart
from lyricvideo.guitar_part import GuitarPart
from lyricvideo.melody_tab import Note
from lyricvideo.published_tab import agreed_bass, agreed_guitar, agreed_strums, checked_bass, checked_guitar, checked_strums, lay_on_bars, move_short_bars, read_bars

BEATS = [(1 + .5 * i, i % 4 + 1) for i in range(17)]            # bars at 1, 3, 5, 7


def test_published_bars_land_on_the_songs_own_beats():
    notes = read_bars(["0:55 2:59 6:55,67", "", "4:40"], BEATS)
    assert [(n.time, n.midi, n.bar) for n in notes] == [(1, 55, 0), (1.25, 59, 0), (1.75, 55, 0), (1.75, 67, 0), (5.5, 40, 2)]
    assert [n.time for n in read_bars(["0:55"], BEATS, first=2)] == [5]
    assert read_bars(["0:55"] * 9, BEATS)[-1].bar == 3                                  # past the song's end: left out


def test_the_riff_on_the_record_stands_and_a_bar_that_is_not_there_does_not():
    notes = read_bars(["0:55 2:59 4:55 6:67", "", "", "0:70 4:72"], BEATS)
    heard = {(1, 55), (1.25, 59), (1.5, 55)}                                            # three of four: the bar is right
    part = GuitarPart([Note(1.1, 1.3, 43, .6, "lead"), Note(7, 7.2, 50, .6, "lead")], [1.0, 4.0, 7.0], [(0, 9)])
    got = checked_guitar(part, notes, lambda t, m: .6 if (t, m) in heard else .1, 2.0)
    assert [(n.start, n.midi) for n in got.notes] == [(1, 55), (1.25, 59), (1.5, 55), (1.75, 67), (7, 50)]
    assert got.strums == [4.0, 7.0] and got.strummed[0][1] < 1 and got.strummed[1][0] < 3


def _record(plays):
    """hear(t) of a record that plays plays[t] (31 = G1 where nothing is said)."""
    def hear(t):
        m = plays.get(t, 31)
        return ({k: 95.0 if k == m else 70.0 + k / 10 for k in range(28, 53)}, {k: 30.0 if k == m else 0.0 for k in range(28, 53)})
    return hear


def test_the_record_corrects_a_figure_only_when_every_repeat_says_so():
    """The tab says G E G E; the record plays G D G D each time it comes round."""
    bars = ["0:31 4:28 8:31 12:28"] * 3
    notes, g = read_bars(bars, BEATS), lambda t: {7, 11, 2}
    always = {n.time: 38 for n in notes if n.midi == 28}
    old = BassPart([BassNote(1, 1.2, 43), BassNote(8, 8.5, 33)], [BassNote(1.5, 1.8, 40)])
    got, changed = checked_bass(old, notes, bars, _record(always), g)
    assert [n.midi for n in got.notes] == [31, 38, 31, 38] * 3 + [33] and changed == 6
    assert got.faint == [] and got.notes[0].end == got.notes[1].start
    got, changed = checked_bass(old, read_bars(bars[:2], BEATS), bars[:2], _record(always), g)
    assert changed == 0 and [n.midi for n in got.notes][:4] == [31, 28, 31, 28]                # twice is not enough
    once = {**{n.time: 28 for n in notes if n.midi == 28}, 1.5: 38}
    assert checked_bass(old, notes, bars, _record(once), g)[1] == 0                             # a guitar drowned it once


def test_another_versions_tab_is_not_used():
    bars = ["0:29 4:30 8:32 12:29"] * 3
    old = BassPart([BassNote(1, 1.2, 43)], [])
    assert checked_bass(old, read_bars(bars, BEATS), bars, _record({}), lambda t: {7, 11, 2}) == (old, 0)


def test_a_tab_with_a_lead_in_and_an_extra_bar_is_laid_on_the_right_bars():
    beats = [(.5 * i, i % 4 + 1) for i in range(25)]                                    # six bars of 2 s
    plays = [31, 36, 33, 38, 28, 31]
    hear = lambda t: ({m: 95.0 if m == plays[min(5, int(t / 2 + .01))] else 60.0 for m in range(28, 53)}, {})    # noqa: E731
    bar = lambda m: f"0:{m} 8:{m}"                                                    # noqa: E731
    assert lay_on_bars(["", bar(31), bar(36), bar(33), bar(29), bar(38), bar(28)], beats, hear)[0][1:] == [0, 1, 2, None, 3, 4]


def test_most_tabs_and_the_record_overrule_one_wrong_tab():
    """Songsterr's most used version has the riff backwards in every other bar."""
    right, wrong = ["0:55 2:59 4:55 6:67"], ["2:55 4:59 6:67"]
    three = [([wrong], [0]), ([right], [0]), ([right], [0])]
    assert agreed_guitar(three, 1, lambda b, o, m: .5) == right
    tie = [([["2:62"]], [0]), ([["2:59"]], [0])]
    assert agreed_guitar(tie, 1, lambda b, o, m: .7 if m == 59 else .2) == ["2:59"]
    riff = [([["2:59"] * 2 + ["2:55"]], [0, 1, 2]), ([["2:59"] * 3], [0, 1, 2])]                   # as it went before, tied or not
    assert agreed_guitar(riff, 3, lambda b, o, m: .7 if m == 55 else .4) == ["2:59"] * 3


def test_a_part_only_one_tab_has_needs_the_record_to_say_so():
    strum = " ".join(f"{o}:43,47,50,55,59,67" for o in range(0, 16, 2))
    others = [([[""] * 3, [strum] * 3], [0, 1, 2]), ([[strum] * 3], [0, 1, 2])]
    fill, picked = "4:62 6:71", "0:55 2:59 4:55 6:67"                                    # B4 is in no strummed chord; the other could be it
    heard = lambda b, o, m: .8                                                          # noqa: E731
    assert agreed_guitar([([[fill, picked, ""]], [0, 1, 2]), *others], 3, heard) == [fill, "", ""]
    assert agreed_guitar([([[fill, picked, ""]], [0, 1, 2]), *others], 3, lambda b, o, m: .1) == ["", "", ""]
    agreed = [([[picked, picked]], [0, 1]), ([[picked]], [0]), ([[strum] * 2], [0, 1])]
    assert agreed_guitar(agreed, 2, heard) == [picked, picked]                                 # the riff goes on into the fade-out


def test_the_bass_most_tabs_play():
    tabs = [(["0:31 6:31 8:38"], [0]), (["0:31 6:31 8:38 12:42"], [0]), (["0:43 6:31 8:31"], [0])]
    line, given = agreed_bass(tabs, 2)
    assert line == ["0:31 6:31 8:38", ""] and given[0, 8] == {2, 7} and given[0, 12] == {6}


def _strum(*at):
    return " ".join(f"{o}:43,47,50,55,59,67" for o in at)


def test_the_tabs_vote_on_each_strum_and_the_record_settles_a_split():
    """Owner, 2026-12-29: "Add the check" (the strumming was only heard, never compared)."""
    lead, at = "2:59 4:55", [0, 1]
    tabs = [([[lead] * 2, [_strum(0, 4, 6, 8)] * 2], at), ([[_strum(0, 2, 4, 6)] * 2], at),
            ([["", ""], [_strum(0, 4, 6, 8)] * 2], at), ([[lead] * 2, [_strum(0, 4, 6, 7)] * 2], at)]
    heard = lambda b, o: (b, o) in {(0, 8), (0, 2), (0, 7), (1, 12)}                    # noqa: E731
    # 0, 4, 6: most have them. 8: half do, and only bar 0 has it on the record. 2 and 7: one version each. 12: none.
    assert agreed_strums(tabs, 3, heard)[0] == [{0, 4, 6, 8}, {0, 4, 6}, None]
    assert {(0, 10), (0, 12), (1, 14)} <= agreed_strums(tabs, 3, heard)[1] and (0, 2) not in agreed_strums(tabs, 3, heard)[1]
    assert agreed_strums(tabs[:2], 2, heard) == ([None, None], set())                                # too few versions: as heard


def test_agreed_strums_take_the_place_of_the_heard_ones_in_their_bars_only():
    part = GuitarPart([], [1.0, 1.52, 2.6, 3.1, 5.2], [(0, 9)])
    got = checked_strums(part, [{0, 4, 8}, None, set()], {(0, 12)}, BEATS)
    assert got.strums == [1.0, 1.52, 2.0, 3.1] and got.strummed == part.strummed and got.rests == [2.5]            # 1.52: where it was heard, not on the grid


def test_a_power_chord_is_a_strum_but_a_two_note_lick_is_not():
    """Just What I Needed: the rhythm guitar is two-note power chords, which left its bars without a single strum."""
    power = ([["0:40,47 2:40,47 4:45,52 6:45,50"]], [0])
    lick = ([["0:40,47 2:40,47 4:45,52 6:45,50 8:64,67"]], [0])
    assert agreed_strums([power, power, lick], 1, lambda b, o: True)[0] == [{0, 2, 4, 6}]


def test_a_chord_hit_the_lead_guitar_leaves_to_the_other_one_is_shown():
    """Just What I Needed's chorus: the E hit that starts each bar was blank, for the lead's track only has the answer after it."""
    hit, answer = "0:52,59 6:47,54 14:45,52", "8:64 10:63 12:61"
    two = [([[answer], [hit]], [0])] * 3
    assert agreed_guitar(two, 1, lambda b, o, m: .5) == ["0:52,59 6:47,54 8:64 10:63 12:61 14:45,52"]
    solo = [([[answer], [" ".join(f"{o}:52,59" for o in range(0, 16, 2))]], [0])] * 3         # strumming on under a solo: the solo alone
    assert agreed_guitar(solo, 1, lambda b, o, m: .5) == [answer]


def test_a_short_bar_goes_where_most_published_versions_have_it():
    """Just What I Needed: its 2/4 bars end the choruses; the beat finder had them six bars early, and every fill between was half a bar off."""
    places = lambda *bars: [(i * .5, p + 1) for i, p in enumerate(p for n in bars for p in range(n))]      # noqa: E731
    heard, right = places(4, 2, 4, 4, 4, 1), places(4, 4, 4, 2, 4, 1)
    at, later = [0, 1, 2, 3, 4], [None, 0, 1, 2, 3, 4]                                                   # one has an empty bar in front
    assert move_short_bars(heard, [({3: 2}, at), ({3: 2}, at), ({4: 2}, later)]) == right
    assert move_short_bars(heard, [({3: 2}, at), ({2: 2}, at), ({1: 2}, at)]) == heard                 # they don't agree
    assert move_short_bars(heard, [({3: 2}, at), ({3: 2}, at)]) == heard                                 # too few versions
    assert move_short_bars(heard, [({2: 2, 3: 2}, at)] * 3) == heard                                     # not the same number of beats


def test_a_break_keeps_its_own_rhythm_inside_a_steady_section():
    """Who'll Stop the Rain's break: no version strums on three or the last "and", yet the verse's pattern was drawn over it."""
    from lyricvideo.bars import Bars
    from lyricvideo.strum_pattern import find_strumming

    beats = [(.5 * i, i % 4 + 1) for i in range(49)]                                        # twelve bars of 2 s
    all_eighths = [.25 * i for i in range(96)]
    rests = [13.0, 13.75]                                                                # bar 6: beat 3 and the last "and"
    part = GuitarPart([], [t for t in all_eighths if t not in rests], [(0, 24)], rests)
    shown = {round(s.time, 2) for s in find_strumming(part, Bars(beats, 4, 1.0)).strokes}
    assert shown == set(all_eighths) - set(rests)
    assert GuitarPart.from_json(part.to_json()) == part


def test_a_checked_part_outlives_a_new_way_of_listening_but_not_other_audio(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"x")
    old, new = GuitarPart([], [1.0], []), GuitarPart([], [2.0], [])
    st = (tmp_path / "a.mp3").stat()
    save = lambda **more: (tmp_path / GUITAR_FILE).write_text(json.dumps(          # noqa: E731
        {"made_from": [0, st.st_size, st.st_mtime_ns], "part": old.to_json(), **more}))
    save()
    assert guitar_part_for_render(tmp_path, "a.mp3", build=lambda a: new) == new
    save(checked_with="a tab")
    assert guitar_part_for_render(tmp_path, "a.mp3", build=lambda a: new) == old
    (tmp_path / "a.mp3").write_bytes(b"other")
    assert guitar_part_for_render(tmp_path, "a.mp3", build=lambda a: new) == new
