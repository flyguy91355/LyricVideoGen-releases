"""A record cut between two keys (Red House, 45 cents flat) is brought in tune before its notes are listened for."""
from pathlib import Path

import numpy as np
import pytest
import soundfile

from lyricvideo.in_tune import cents_off, in_tune
from lyricvideo.melody_tab import Note, build_melody_tab

SR = 22050


def _record(path, cents, midis=(57, 60, 64, 69, 62, 65), each=1.5):
    t = np.arange(int(SR * each)) / SR
    notes = [sum(np.sin(2 * np.pi * 440 * 2 ** ((m + cents / 100 - 69) / 12) * k * t) / k for k in (1, 2, 3)) * np.exp(-t)
             for m in midis]
    soundfile.write(str(path), np.concatenate(notes) * 0.2, SR)
    return path


@pytest.mark.parametrize("cents", [-45, -20, 0, 30])
def test_how_far_a_record_is_off_is_measured(tmp_path, cents):
    assert cents_off(_record(tmp_path / "a.wav", cents)) == pytest.approx(cents, abs=5)


def test_noise_and_silence_have_no_tuning(tmp_path):
    soundfile.write(str(tmp_path / "n.wav"), np.random.default_rng(1).normal(0, .1, SR * 8), SR)
    soundfile.write(str(tmp_path / "s.wav"), np.zeros(SR * 8), SR)
    assert cents_off(tmp_path / "n.wav") == 0 and cents_off(tmp_path / "s.wav") == 0


def test_an_off_record_is_brought_in_tune_and_its_times_can_be_put_back(tmp_path):
    source = _record(tmp_path / "a.wav", -45)
    tuned = in_tune(source, tmp_path / "b.wav", -45)
    assert abs(cents_off(tuned.wav)) < 5
    info = soundfile.info(str(tuned.wav))
    assert info.duration * tuned.slower == pytest.approx(soundfile.info(str(source)).duration, abs=.01)
    note = tuned.back(Note(1.0, 2.0, 60, .7, "lead", "bend"))
    assert (note.start, note.end) == pytest.approx((tuned.slower, 2 * tuned.slower)) and note.how == "bend"


def test_a_record_in_tune_is_left_alone(tmp_path):
    source = _record(tmp_path / "a.wav", 4)
    tuned = in_tune(source, tmp_path / "b.wav", 4)
    assert tuned.wav == source and tuned.slower == 1.0 and not (tmp_path / "b.wav").exists()


def test_the_guitar_of_an_off_pitch_record_is_heard_in_tune(tmp_path):
    """45 cents flat, Basic Pitch loses or misplaces the notes; the part must hold the notes really played, on time."""
    from lyricvideo.guitar_part import listen_to_guitar

    midis = (64, 67, 69, 71, 69, 67, 64, 62, 59, 62, 64, 67) * 2
    _record(tmp_path / "guitar.wav", -45, midis, each=.5)
    length = soundfile.info(str(tmp_path / "guitar.wav")).frames
    for name in ("other", "piano"):
        soundfile.write(str(tmp_path / f"{name}.wav"), np.zeros(length), SR)
    part = listen_to_guitar(tmp_path)
    found = sum(any(n.midi == m and abs(n.start - i * .5) < .08 for n in part.notes) for i, m in enumerate(midis))
    assert found >= 22


def test_the_breaks_of_an_off_pitch_record_are_heard_in_tune(tmp_path):
    source = _record(tmp_path / "guitar.wav", -45)
    heard = []

    def notes_in(wav, _lo, _hi):
        heard.append(cents_off(wav))
        return [Note(i * .4, i * .4 + .3, 66 + i % 3, .7) for i in range(12)]

    tab = build_melody_tab([], source, source, tmp_path, song_end=9.0, notes_in=notes_in, hear_solo=lambda wav: None,
                           separate_breaks=lambda _a, breaks, _t: [(breaks[0], Path(source), {"guitar": 1.0})])
    slower = 2 ** (45 / 1200)
    assert abs(heard[0]) < 5
    assert [n.start for n in tab.notes[:3]] == pytest.approx([0, .4 * slower, .8 * slower], abs=.002)
