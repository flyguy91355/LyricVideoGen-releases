"""The bass line of the play-along screen (spec 2026-12-25, part 3)."""
import json

import numpy as np

from lyricvideo.bass_part import (
    BassFrames, BassNote, BassPart, bass_line, bass_strings, build_bass_frames, find_bass, follow_bass, place_bass,
)

STEP = 0.0116


def _frames(notes, seconds=20.0, *, octave_up=(), unheard=(), loud=None):
    """`notes`: (start, end, midi). Those in `octave_up` sound strongest an octave up; pYIN hears none of `unheard`."""
    n = int(seconds / STEP)
    t = np.arange(n) * STEP
    strength, onset, pitch, level = np.zeros((n, 88)), np.zeros((n, 88)), np.full(n, np.nan), np.full(n, .001)
    for i, (a, b, m) in enumerate(notes):
        on = (t >= a) & (t < b)
        heard = m + 12 if i in octave_up else m
        strength[on, heard - 21] = .8
        strength[on, m + 12 - 21] = np.maximum(strength[on, m + 12 - 21], .4)
        onset[np.flatnonzero(on)[:3], heard - 21] = .9
        if i not in unheard:
            pitch[on] = m + .05
        level[on] = np.linspace(1, .6, on.sum()) * (.2 if loud is None else loud)          # a pluck dies away
    return BassFrames(t, strength, onset, pitch, level)


def _heard(notes):
    return [(round(n.start, 1), n.midi) for n in notes]


def test_a_line_is_followed_note_by_note():
    line = [(1, 1.5, 28), (1.5, 2, 33), (2, 3, 35), (4, 4.4, 40)]
    notes = follow_bass(_frames(line)).notes
    assert _heard(notes) == [(1, 28), (1.5, 33), (2, 35), (4, 40)]
    assert all(abs(n.end - e) < .08 for n, (_a, e, _m) in zip(notes, line))


def test_the_same_note_plucked_again_is_written_again():
    notes = follow_bass(_frames([(1 + .25 * i, 1.25 + .25 * i, 33) for i in range(8)])).notes
    assert len(notes) == 8 and all(abs(n.start - 1 - .25 * i) < .03 and n.midi == 33 for i, n in enumerate(notes))


def test_an_octave_too_high_is_put_right_by_the_second_method():
    assert _heard(follow_bass(_frames([(1, 2, 28), (2, 3, 31)], octave_up={0, 1})).notes) == [(1, 28), (2, 31)]


def test_a_note_only_one_method_hears_is_faint():
    part = follow_bass(_frames([(1, 2, 28), (3, 4, 33), (5, 6, 35)], unheard={1}))
    assert _heard(part.notes) == [(1, 28), (5, 35)] and _heard(part.faint) == [(3, 33)]


def test_a_song_without_bass_has_no_part():
    assert find_bass(_frames([(1, 1.3, 33), (9, 9.3, 34)])) == BassPart([])                  # a few crumbs
    line = [(.5 * i, .5 * i + .45, 33) for i in range(40)]
    assert len(find_bass(_frames(line)).notes) == 40
    assert find_bass(_frames([(a, b, 45) for a, b, _m in line])) == BassPart([])             # the lowest line is a guitar's
    assert find_bass(_frames([])) == BassPart([])


def test_a_bass_nobody_tuned_down_is_not_heard_an_octave_too_low():
    """Who'll Stop the Rain (12-29): a third of its notes came out under a bass's lowest string, on a fifth string that Creedence
    did not have. Such a note itself hardly sounds; on a bass really tuned down it does."""
    line = [(.5 * i, .5 * i + .45, 24 if i % 3 == 0 else 31) for i in range(40)]
    for level, lowest in ((-22, 31), (-10, 24)):
        frames = _frames(line)
        frames.own = np.full((len(frames.times), 88), float(level))
        heard = find_bass(frames).notes
        assert len(heard) == 40 and min(n.midi for n in heard) == lowest and sum(n.midi == 36 for n in heard) == (14 if lowest == 31 else 0)


def _bass(*midis):
    return [BassNote(.5 * i, .5 * i + .4, m) for i, m in enumerate(midis)]


def test_strings_follow_how_low_the_song_goes():
    assert [n for n, _m in bass_strings(_bass(28, 33, 40, 28))] == ["G", "D", "A", "E"]
    assert [n for n, _m in bass_strings(_bass(27, 27, 27, 34, 39))] == ["Gb", "Db", "Ab", "Eb"]
    assert [n for n, _m in bass_strings(_bass(26, 26, 26, 33, 38))] == ["G", "D", "A", "D"]
    assert [n for n, _m in bass_strings(_bass(23, 24, 23, 28, 33))] == ["G", "D", "A", "E", "B"]
    assert [n for n, _m in bass_strings(_bass(*[33] * 200, 26))] == ["G", "D", "A", "E"]     # one stray is no tuning


def test_notes_sit_low_on_the_neck_and_the_hand_stays_put():
    standard = bass_strings([])
    spots = [(standard[s][0], f) for _n, s, f in place_bass(_bass(28, 31, 33, 35, 36, 38, 43), standard)]
    assert spots == [("E", 0), ("E", 3), ("A", 0), ("A", 2), ("A", 3), ("D", 0), ("G", 0)]
    high = [f for _n, _s, f in place_bass(_bass(50, 52, 50, 45, 50, 52), standard)]
    assert max(high) - min(high) <= 5
    assert place_bass(_bass(12, 90), standard) == []
    assert [(standard[s][0], f) for _n, s, f in place_bass(_bass(23), standard)] == [("A", 2)]     # an octave too low: B on A


def test_part_survives_its_file():
    part = BassPart(_bass(28, 33), _bass(35))
    assert BassPart.from_json(json.loads(json.dumps(part.to_json()))) == part


def test_a_held_note_that_only_wavers_is_one_note():
    f = _frames([(1, 3, 33)])
    f.onset[int(1.8 / STEP), 33 - 21] = .9                          # seems to start again; the sound does not
    assert _heard(follow_bass(f).notes) == [(1, 33)]


def _track(label="G", seconds=60):
    from lyricvideo.models import ChordEvent, ChordTrack

    return ChordTrack([ChordEvent(2 * i, 2 * i + 2, label) for i in range(seconds // 2)], key="G major", bpm=120)


def _held(midi=31, but=()):
    return [BassNote(2.0 * i, 2.0 * i + 1, midi) for i in range(30) if i not in but]


def test_a_gap_is_filled_with_a_faint_note_the_chord_has():
    faint = [BassNote(4, 5, 35), BassNote(8, 9, 32), BassNote(12, 12.1, 31), BassNote(2.5, 3.5, 31)]    # B, G#, a crumb, no gap
    line = bass_line(BassPart(_held(but={2, 4, 6}), faint), _track())
    assert [n for n in line if n not in _held()] == [faint[0]]
    # the chords of an EASY version sound `capo` higher
    assert BassNote(4, 5, 35) in bass_line(BassPart(_held(but={2}), faint), _track("E"), capo=3)


def test_a_few_notes_under_the_lowest_string_go_up_an_octave():
    few = [*_held(but={3}), BassNote(6, 7, 26)]
    assert BassNote(6, 7, 38) in bass_line(BassPart(sorted(few, key=lambda n: n.start)), _track())
    many = [BassNote(n.start, n.end, 26 if i % 3 == 0 else 31) for i, n in enumerate(_held())]
    assert sum(n.midi == 26 for n in bass_line(BassPart(many), _track("G"))) == 10           # a bass tuned down


def test_a_slide_is_part_of_the_note_it_leads_to_or_leaves():
    into = [*_held(but={1}), BassNote(1.9, 2.0, 30), BassNote(2.0, 3.0, 31)]
    away = [*_held(), BassNote(3.0, 3.1, 30)]
    for notes, start, end in ((into, 1.9, 3.0), (away, 2.0, 3.1)):
        line = bass_line(BassPart(sorted(notes, key=lambda n: n.start)), _track())
        assert len(line) == 30 and line[1] == BassNote(start, end, 31)


def test_a_line_at_odds_with_the_chords_is_no_line():
    wrong = [BassNote(n.start, n.end, n.midi + (i % 3)) for i, n in enumerate(_held())]
    assert bass_line(BassPart(wrong), _track()) == [] == bass_line(BassPart([]), _track())
    assert bass_line(BassPart(wrong), _track(seconds=20))                                   # too few chords to tell by


def test_a_record_between_two_keys_is_written_in_the_chords_key():
    """Paint It Black: 8% of the notes went with the chords; one half step down, 74%."""
    faint = [BassNote(4, 5, 36)]
    line = bass_line(BassPart(_held(32, but={2}), faint), _track())
    assert [n.midi for n in line] == [31, 31, 35, *[31] * 27]


def test_the_lowest_line_is_heard_under_a_louder_chord(tmp_path):
    """Real sound: a bass under a louder, higher chord, on a record tuned a fifth of a half step flat."""
    import soundfile

    rate, t = 22050, np.arange(22050) / 22050
    tone = lambda midi, loud: loud * np.exp(-1.5 * t) * sum(                               # noqa: E731
        np.sin(2 * np.pi * k * 440 * 2 ** ((midi - .2 - 69) / 12) * t) / k for k in range(1, 6))
    bass = [31, 35, 38, 33, 36, 28, 31, 38]
    y = np.concatenate([tone(m, .3) + sum(tone(m + i, .3) for i in (24, 28, 31)) for m in bass])
    soundfile.write(tmp_path / "music.wav", .3 * y / np.abs(y).max(), rate)
    part = follow_bass(build_bass_frames(tmp_path / "music.wav"))
    heard = [next((n.midi for n in part.notes if abs(n.start - i) < .15), None) for i in range(8)]
    assert sum(a == b for a, b in zip(heard, bass)) >= 7
    soundfile.write(tmp_path / "quiet.wav", np.zeros(rate), rate)
    assert find_bass(build_bass_frames(tmp_path / "quiet.wav")) == BassPart([])


def test_two_notes_played_together_are_not_the_low_note_nobody_played(tmp_path):
    """Red House, 2026-12-29: B and F# on a guitar's low strings sound like a B an octave lower; the line was written there."""
    import soundfile

    rate, t = 22050, np.arange(22050) / 22050
    tone = lambda midi: np.exp(-1.2 * t) * sum(                                             # noqa: E731
        np.sin(2 * np.pi * k * 440 * 2 ** ((midi - 69) / 12) * t) / k for k in range(1, 6))
    roots = [47, 45, 47, 40, 45, 47, 40, 45, 47, 42, 47, 45]
    soundfile.write(tmp_path / "pairs.wav", .1 * np.concatenate([tone(m) + tone(m + 7) for m in roots]), rate)
    notes = find_bass(build_bass_frames(tmp_path / "pairs.wav")).notes
    assert notes and all(n.midi >= 40 for n in notes)
    assert sum(n.midi == roots[int(n.start + .1)] for n in notes) >= .8 * len(notes)
