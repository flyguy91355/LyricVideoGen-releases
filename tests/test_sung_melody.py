import numpy as np
import pytest

from lyricvideo.models import LyricLine, Word
from lyricvideo.sung_melody import HIGHEST, LOWEST, VoiceFrames, follow_melody, tuning_offset

STEP = 0.0116


def line(*words):
    return LyricLine(words=[Word("la", a, b) for a, b in words], start_time=words[0][0], end_time=words[-1][1])


def voice(*sung, seconds=6.0, loud=0.1):
    """sung: (start, end, note Basic Pitch hears or None, pitch pYIN hears or None[, strength])."""
    times = np.arange(0, seconds, STEP)
    strength = np.zeros((len(times), HIGHEST - LOWEST + 1))
    pitch, loudness = np.full(len(times), np.nan), np.zeros(len(times))
    for a, b, note, heard, *strong in sung:
        at = (times >= a) & (times < b)
        loudness[at] = loud
        if note is not None:
            strength[at, note - LOWEST] = strong[0] if strong else 0.6
        if heard is not None:
            pitch[at] = heard
    return VoiceFrames(times, strength, pitch, loudness)


def midis(lines, frames):
    return [n[2] for n in follow_melody(lines, frames)]


def test_every_sung_word_gets_its_note_when_only_one_hearing_has_it():
    """Pinball Wizard (12-27): 72% of the singing showed nothing, as both had to hear a note."""
    words = line((1.0, 1.4), (1.4, 1.8), (1.8, 2.2))
    assert midis([words], voice((1.0, 1.4, 60, None), (1.4, 1.8, None, 62.0), (1.8, 2.2, 64, 64.1))) == [60, 62, 64]


def test_a_line_where_the_hearings_differ_still_shows_a_melody():
    """A backing singer a third above: the stronger voice is followed, the line is not blank."""
    assert midis([line((1.0, 1.6), (1.6, 2.2))], voice((1.0, 1.6, 60, 64.0, 0.9), (1.6, 2.2, 62, 65.0, 0.9))) == [60, 62]


def test_the_same_note_on_two_words_is_two_notes():
    assert midis([line((1.0, 1.4), (1.4, 1.8))], voice((1.0, 1.8, 60, 60.0))) == [60, 60]


def test_a_word_held_over_two_notes_has_both():
    assert midis([line((1.0, 2.0))], voice((1.0, 1.5, 64, 64.0), (1.5, 2.0, 62, 62.0))) == [64, 62]


def test_a_short_slide_joins_the_note_it_leads_to():
    [note] = follow_melody([line((1.0, 1.8))], voice((1.0, 1.1, 59, 59.0, 0.9), (1.1, 1.8, 60, 60.0, 0.9)))
    assert note[2] == 60 and note[0] == pytest.approx(1.0, abs=0.03) and note[1] == pytest.approx(1.8, abs=0.03)


def test_a_moment_an_octave_off_does_not_jump():
    frames = voice((1.0, 1.4, 60, 60.0), (1.4, 1.45, 72, 72.0), (1.45, 1.9, 60, 60.0))
    assert midis([line((1.0, 1.9))], frames) == [60]


def test_silence_and_breaks_have_no_notes():
    frames = voice((1.0, 1.5, 60, 60.0), (3.0, 4.0, 67, 67.0))      # 3-4 s: between the lines
    frames.strength[:, 5] += 0.3                                      # a hum too quiet to be singing
    assert midis([line((1.0, 1.5), (2.0, 2.5))], frames) == [60]
    assert follow_melody([], frames) == [] and follow_melody([LyricLine(words=[Word("la")])], frames) == []


def test_tuning_offset_reads_a_song_recorded_between_keys():
    assert tuning_offset(np.array([60.3, 62.3, np.nan, 57.3])) == pytest.approx(0.3)
    assert tuning_offset(np.array([np.nan])) == 0.0
