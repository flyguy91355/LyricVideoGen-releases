import numpy as np
import pytest

from lyricvideo.melody_tab import STRINGS, MelodyTab, Note, Section, tab_notes
from lyricvideo.solo_line import SoloFrames, best_line, follow_solo, join_repeats, mark_joined, place_solo

STEP = 0.01


def lead(start, end, midi, strength=0.7, how=""):
    return Note(start, end, midi, strength, "lead", how)


def guitar(seconds, pitch_at, picks):
    """Frames of a guitar whose pitch is pitch_at(t), picked at `picks` and dying away after each."""
    times = np.arange(0, seconds, STEP)
    fine = np.zeros((len(times), 264))
    loud = np.zeros(len(times))
    for i, t in enumerate(times):
        place = (pitch_at(t) - 21) * 3
        low = int(place)
        fine[i, low], fine[i, low + 1] = 1 - (place - low), place - low
        last = max((p for p in picks if p <= t), default=None)
        loud[i] = 0.0 if last is None else np.exp(-1.5 * (t - last))
    return SoloFrames(times, fine, loud)


def test_the_line_leaves_out_a_faint_chord_note_far_below():
    solo = [lead(i * 0.3, i * 0.3 + 0.28, m) for i, m in enumerate([69, 72, 74, 72, 69])]
    chord_note = lead(0.45, 0.6, 52, 0.4)

    assert best_line(solo + [chord_note]) == solo


def test_the_line_never_sounds_two_notes_at_once():
    line = best_line([lead(0.0, 1.0, 69), lead(0.5, 1.5, 72), lead(1.4, 2.0, 74)])

    assert [n.midi for n in line] == [69, 72, 74]
    assert all(a.end <= b.start for a, b in zip(line, line[1:]))


def test_no_notes_is_no_solo():
    assert best_line([]) == [] and place_solo([]) == []
    assert follow_solo([], guitar(1, lambda t: 60, [0])) == []


def test_vibrato_heard_as_repeats_is_one_note_but_a_picked_repeat_is_two():
    line = [lead(0.1, 0.5, 69), lead(0.5, 1.0, 69), lead(1.0, 1.4, 69)]

    joined = join_repeats(line, guitar(2, lambda t: 69, picks=[0.1, 1.0]))

    assert [(n.start, n.end) for n in joined] == [(0.1, 1.0), (1.0, 1.4)]


@pytest.mark.parametrize("seconds,how", [(0.10, "bend"), (0.04, "slide"), (0.0, "legato")])
def test_an_unpicked_note_is_named_by_how_long_the_pitch_took(seconds, how):
    def pitch(t):
        return 69 + 2 * (min(1.0, max(0.0, (t - 0.5) / seconds)) if seconds else float(t >= 0.5))

    marked = mark_joined([lead(0.1, 0.52, 69), lead(0.52, 1.2, 71)], guitar(1.5, pitch, picks=[0.1]))

    assert [n.how for n in marked] == ["", how]


def test_a_picked_note_has_no_mark():
    marked = mark_joined([lead(0.1, 0.5, 69), lead(0.5, 1.2, 71)],
                         guitar(1.5, lambda t: 71 if t >= 0.5 else 69, picks=[0.1, 0.5]))

    assert [n.how for n in marked] == ["", ""]


def test_the_hand_stays_in_place_and_off_the_open_strings():
    midis = [69, 72, 74, 76, 74, 72, 69, 64, 67, 69]          # A minor pentatonic at the fifth fret

    places = place_solo([lead(i * 0.2, i * 0.2 + 0.2, m) for i, m in enumerate(midis)])

    assert [STRINGS[s] + f for s, f in places] == midis
    frets = [f for _s, f in places]
    assert min(frets) > 0 and max(frets) - min(frets) <= 4


def test_a_slide_stays_on_its_string():
    places = place_solo([lead(0, 0.3, 62), lead(0.3, 0.6, 64, how="slide"), lead(0.6, 0.9, 67)])

    assert places[0][0] == places[1][0]


def test_frets_are_counted_from_the_capo_and_far_notes_moved_by_octaves():
    line = [lead(0, 0.3, 69), lead(0.3, 0.6, 30), lead(0.6, 0.9, 100)]

    for n, (s, f) in zip(line, place_solo(line, capo=3)):
        assert 0 <= f <= 15 and (STRINGS[s] + 3 + f - n.midi) % 12 == 0


def solo_tab(notes):
    return MelodyTab([Section(0, 9, "lead")], notes, 1, 0)


def test_a_bend_is_drawn_at_the_fret_it_starts_from():
    first, bent = tab_notes(solo_tab([lead(0, 0.3, 72), lead(0.3, 0.8, 74, how="bend")]))

    assert (bent.string, bent.fret, bent.bend, bent.how, bent.from_start) == (first.string, first.fret, 2, "bend", 0)


def test_the_marks_survive_the_saved_file_and_old_files_still_load():
    tab = solo_tab([lead(0, 0.3, 72), lead(0.3, 0.8, 74, how="slide")])
    assert MelodyTab.from_json(tab.to_json()) == tab

    old = tab.to_json()
    old["notes"] = [row[:5] for row in old["notes"]]
    assert [n.how for n in MelodyTab.from_json(old).notes] == ["", ""]
