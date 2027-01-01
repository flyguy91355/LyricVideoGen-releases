import json
from dataclasses import replace

import numpy as np
import pytest

from lyricvideo.guitar_part import (GuitarPart, find_part, find_strikes,
                                    join_repeats, lay_out_guitar, place_picked, strummed_stretches, without_overtones)
from lyricvideo.melody_tab import STRINGS, Note
from lyricvideo.models import ChordEvent, ChordTrack
from lyricvideo.play_screen import chord_spots
from lyricvideo.tab_strip import TabNote

TRACK = ChordTrack([ChordEvent(0, 4, "C"), ChordEvent(4, 8, "F"), ChordEvent(8, 12, "N")], key="C major", bpm=120)
MY_GIRL = [48, 50, 52, 55, 57, 60]                          # C D E G A C, the riff under the verse


def _n(start, midi, strength=.7, long=.25):
    return Note(start, start + long, midi, strength, "lead")


def test_a_riff_sits_in_open_position_in_its_chords_shape():
    placed = place_picked([_n(.3 * i, m) for i, m in enumerate(MY_GIRL)], lambda t: set(chord_spots("C")))
    assert [(s, f) for _n_, s, f in placed] == [(4, 3), (3, 0), (3, 2), (2, 0), (2, 2), (1, 1)]


@pytest.mark.parametrize("capo", [0, 3])
def test_every_placed_note_is_the_note_heard_one_to_a_string(capo):
    rng = np.random.default_rng(1)
    notes = [_n(.3 * i, int(m)) for i in range(60) for m in rng.choice(np.arange(45, 80), 3, replace=False)]
    placed = place_picked(notes, lambda t: set(), capo)
    assert placed and all(STRINGS[s] + capo + f == n.midi and f >= 0 for n, s, f in placed)
    for t in {n.start for n, _s, _f in placed}:
        strings = [s for n, s, _f in placed if n.start == t]
        assert len(strings) == len(set(strings))
    assert place_picked([], lambda t: set()) == []


def test_overtones_go_and_a_real_octave_that_is_louder_stays():
    assert without_overtones([_n(0, 48, .7), _n(0, 60, .4), _n(0, 55, .5)]) == [_n(0, 48, .7), _n(0, 55, .5)]
    assert len(without_overtones([_n(0, 48, .5), _n(0, 60, .7)])) == 2


def test_a_note_heard_in_two_pieces_is_one():
    assert join_repeats([_n(0, 50, long=.1), _n(.11, 50, .8, .2)]) == [Note(0, pytest.approx(.31), 50, .8, "lead")]
    assert len(join_repeats([_n(0, 50, long=.3), _n(.31, 50)])) == 2         # really struck twice


def test_strikes_are_the_moments_notes_start():
    times, onsets = np.arange(400) * .0116, np.zeros((400, 45))
    assert find_strikes(times, onsets) == []
    onsets[100, :12] = onsets[200, :12] = onsets[300, 12:24] = .9
    assert [(round(t, 2), round(k, 2)) for t, k in find_strikes(times, onsets)] == [(1.16, 1), (2.32, 1), (3.48, 0)]
    assert find_strikes(times[:2], onsets[:2]) == []


def test_strummed_and_picked_stretches_and_blinks():
    strikes = [(.25 * i, .9 if i < 120 or i >= 240 else .7) for i in range(360)]
    a, b = strummed_stretches(strikes, 90)
    assert a[0] == 0 and abs(a[1] - 30) <= 1 and abs(b[0] - 60) <= 1
    assert strummed_stretches([(.25 * i, .7) for i in range(100)], 25) == [] == strummed_stretches([], 25)
    assert len(strummed_stretches([(.25 * i, .7 if 40 <= i < 43 else .9) for i in range(100)], 25)) == 1


def test_a_strummed_stretch_gives_strums_and_a_picked_one_notes_and_silence_nothing():
    strikes = [(.25 * i, .9 if i < 80 else .7) for i in range(160)]
    notes = [_n(t, 55) for t, _k in strikes]
    part = find_part(notes, strikes, lambda t: t < 35, 40)
    edge = part.strummed[0][1]
    assert max(part.strums) < edge and max(n.start for n in part.notes) < 35
    shown, strums = lay_out_guitar(part, ChordTrack([ChordEvent(0, 40, "C")], key="C major", bpm=120))
    assert strums[-1].start < edge <= shown[0].start            # never both at once
    assert find_part(notes[:5], strikes[:5], lambda t: True, 40) == GuitarPart([], [])       # crumbs


def test_a_strummed_chord_is_written_at_its_change_and_each_bar_and_ticked_between():
    part = GuitarPart([], [.5 * i for i in range(20)], [(0, 10)])
    notes, strums = lay_out_guitar(part, TRACK, bar_starts=[0, 2, 4, 6, 8])
    assert notes == [] and [s.start for s in strums] == [.5 * i for i in range(16)]        # none where no chord is known
    written = [s.start for s in strums if s.frets]
    assert written == [0, 2, 4, 6]
    assert set(strums[0].frets) == {s for s in chord_spots("C") if s[1] >= 0}
    assert strums[8].frets != strums[0].frets and all(s.end > s.start for s in strums)
    assert len([s for s in lay_out_guitar(part, TRACK)[1] if s.frets]) == 4                  # without bars: every 2 s


def test_a_checked_solo_replaces_what_was_heard_there():
    solo = TabNote(5.0, 5.5, 0, 12, "lead")
    part = GuitarPart([_n(1, 48), _n(5, 53)], [4.5, 5.5, 7.5], [(4, 8)])
    notes, strums = lay_out_guitar(part, TRACK, solos=[(4.2, 7)], solo_notes=[solo])
    assert solo in notes and [n.start for n in notes] == [1, 5.0] and [s.start for s in strums] == [7.5]


def test_a_faint_note_outside_the_chord_is_left_out():
    part = GuitarPart([_n(1, 52, .42), _n(2, 54, .42), _n(3, 54, .8)], [])
    assert [n.start for n in lay_out_guitar(part, TRACK)[0]] == [1, 3]


def test_ripples_between_strums_are_not_strums():
    times, onsets = np.arange(1200) * .0116, np.zeros((1200, 45))
    onsets[::50, :14] = .9                                   # real strums
    onsets[25::50, :14] = .06                                # the strings ringing on between them
    assert len(find_strikes(times, onsets)) == 23


def test_a_chord_about_to_change_is_not_written_again():
    part = GuitarPart([], [0, 1, 2, 3, 3.8, 4.0, 5], [(0, 10)])
    assert [s.start for s in lay_out_guitar(part, TRACK, bar_starts=[0, 3.85])[1] if s.frets] == [0, 4.0]


def test_strummed_with_no_known_chord_shows_the_notes_heard():
    part = GuitarPart([_n(1, 48), _n(9, 40)], [1, 9], [(0, 12)])
    notes, strums = lay_out_guitar(part, TRACK)
    assert [n.start for n in notes] == [9] and [s.start for s in strums] == [1]


def test_a_chord_written_just_before_the_bar_line_is_not_written_again_on_the_bars_second_strum():
    """King of Pain, 2026-12-28: D came in on beat 4, so bar 84 showed its frets one strum after the line -- out of step."""
    track = ChordTrack([ChordEvent(0.0, 1.5, "G"), ChordEvent(1.5, 8.0, "D")], key="", bpm=120)
    strums = [i * 0.12 for i in range(60)]
    part = GuitarPart([], strums, [(0.0, 8.0)])
    written = [round(x.start, 2) for x in lay_out_guitar(part, track, bar_starts=[0, 1.92, 3.84, 5.76])[1] if x.frets]
    assert written == [0.0, 1.44, 3.84, 5.76]


LEAD_LINE = [_n(1.0 + i * .3, m, .7) for i, m in enumerate((71, 74, 76, 74, 71, 69))]       # over a strummed G: B D E D B A up high


def test_a_lead_line_over_strumming_is_shown_and_the_strums_make_way_for_it():
    """Red House, 2026-12-29: one guitar strums, the other plays lead; the row showed the strums only."""
    track = ChordTrack([ChordEvent(0.0, 8.0, "G")], key="", bpm=120)
    chord = [_n(t, m, .6) for t in (0.2, 3.5, 5.0) for m in (43, 47, 50, 55, 59)]
    part = GuitarPart(sorted(LEAD_LINE + chord, key=lambda n: n.start), [i * .5 for i in range(16)], [(0.0, 8.0)])
    notes, strums = lay_out_guitar(part, track)
    assert [STRINGS[n.string] + n.fret for n in notes] == [71, 74, 76, 74, 71, 69]
    assert not [s for s in strums if 1.0 <= s.start < 2.7] and [s for s in strums if s.start < 1.0 or s.start > 2.9]


@pytest.mark.parametrize("over", [
    [_n(1.0 + i * .3, m) for i, m in enumerate((55, 59, 67, 59, 55, 67))],                    # the chord's own notes
    LEAD_LINE[:3], [_n(1.0 + i * .3, 76) for i in range(6)], [_n(n.start, n.midi, .4) for n in LEAD_LINE],
    [_n(1.0 + i * 1.6, m) for i, m in enumerate((71, 74, 76, 69))]])
def test_strumming_with_stray_notes_stays_strumming(over):
    track = ChordTrack([ChordEvent(0.0, 8.0, "G")], key="", bpm=120)
    notes, strums = lay_out_guitar(GuitarPart(over, [i * .5 for i in range(16)], [(0.0, 8.0)]), track)
    assert notes == [] and len(strums) == 16


def test_a_bass_line_played_on_a_guitar_is_left_to_the_bass_player():
    from lyricvideo.bass_part import BassNote
    from lyricvideo.guitar_part import without_bass_line

    lead = [_n(i, 71 + i % 3) for i in range(6)]
    low = [_n(i + .02, 47) for i in range(6)]
    part = GuitarPart(sorted(lead + low, key=lambda n: n.start), [1.0], [])
    assert without_bass_line(part, [BassNote(i, i + .5, 47) for i in range(6)]).notes == lead
    assert without_bass_line(part, [BassNote(i, i + .5, 47 if i == 0 else 35) for i in range(6)]) is part    # a real bass
    assert without_bass_line(part, []) is part


def test_a_checked_chord_keeps_all_its_strings():
    c = [40, 48, 52, 55, 60, 64]
    assert len(place_picked([_n(1, m) for m in c], lambda t: set())) == 4
    assert sorted(n.midi for n, _s, _f in place_picked([_n(1, m, 1.0) for m in c], lambda t: set(chord_spots("C")))) == c


def test_a_checked_solo_note_high_up_the_neck_is_written_and_one_only_heard_is_not():
    """Don't Stop Believin's solo sits on fret 16 and ends on fret 23 (2027-01-01); every one of those notes was left out."""
    assert [(s, f) for _n1, s, f in place_picked([_n(1, 80, 1.0), _n(2, 78, 1.0), _n(3, 87, 1.0)], lambda t: set())] == [(0, 16), (0, 14), (0, 23)]
    assert place_picked([_n(1, 80, .9)], lambda t: set()) == []                              # an overtone, far more often
    assert place_picked([_n(1, 89, 1.0)], lambda t: set()) == []                             # on no guitar


def test_a_note_with_a_published_place_is_written_there_and_its_bend_drawn():
    """Livin' on a Prayer (2027-01-01): power chords came out as open strings, and a bent 14 as a plain 12 a string higher."""
    chord = [replace(_n(1, 48, 1.0), place=(4, 3, 0)), replace(_n(1, 55, 1.0), place=(3, 5, 0))]
    bent = replace(_n(2, 71, 1.0), place=(2, 14, 2))
    part = GuitarPart([*chord, bent], [])
    assert GuitarPart.from_json(part.to_json()) == part
    track = ChordTrack([ChordEvent(0, 4, "C")], key="C major", bpm=100)
    shown, _ = lay_out_guitar(part, track)
    assert [(n.string, n.fret, n.how, n.bend) for n in shown] == [(3, 5, "", 0), (4, 3, "", 0), (2, 14, "", 0), (2, 14, "bend", 2)]
    assert shown[3].from_start == 2 and 2 < shown[3].start < shown[3].end == bent.end
    assert [(s, f) for _x, s, f in place_picked(chord, lambda t: set(), 2)] == [(3, 3), (4, 1)]          # counted from a capo
    assert all(f >= 0 for _x, _s, f in place_picked(chord, lambda t: set(), 4))                         # no such place: its own


def test_published_slides_and_hammer_ons_are_drawn_from_the_note_before_on_their_string():
    """Don't Stop Believin' (2027-01-01): the solo's run is hammered and its last note slid up to; the tab showed every note picked."""
    notes = [replace(_n(1, 73, 1.0), place=(2, 18, 0)), replace(_n(1.2, 76, 1.0), place=(1, 17, 0)),
             replace(_n(1.4, 71, 1.0), place=(2, 16, 0), how="legato"), replace(_n(2, 83, 1.0), place=(0, 19, 0), how="slide")]
    part = GuitarPart(notes, [])
    assert GuitarPart.from_json(part.to_json()) == part
    shown, _ = lay_out_guitar(part, ChordTrack([ChordEvent(0, 4, "C")], key="C major", bpm=100))
    assert [(n.fret, n.how, n.from_start) for n in shown] == [(18, "", 0), (17, "", 0), (16, "legato", 1), (19, "", 0)]   # nothing to slide from


def test_with_a_capo_only_the_chord_shapes_change_and_the_lead_keeps_its_frets():
    """Owner, 2027-01-01: "you can have lead work properly.  only the capo and chords shapes would change"."""
    lead = [Note(0.0, 0.5, 76, 1.0, place=(1, 15, 2)), Note(0.5, 1.0, 69, 1.0)]
    part = GuitarPart(lead, [4.0, 4.5], [(4.0, 6.0)])
    shapes = ChordTrack([ChordEvent(0, 8, "G")], key="G major", bpm=120)            # sounds as A with the capo on 2
    notes, strums = lay_out_guitar(part, shapes, capo=2, lead_capo=0)
    plain, _ = lay_out_guitar(part, ChordTrack([ChordEvent(0, 8, "A")], key="A major", bpm=120))
    assert [(n.string, n.fret, n.bend) for n in notes] == [(n.string, n.fret, n.bend) for n in plain]
    assert (notes[0].string, notes[0].fret) == (1, 15)
    assert dict(strums[0].frets)[5] == 3                                             # the G shape's low string
