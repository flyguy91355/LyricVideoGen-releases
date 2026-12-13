import numpy as np
import pytest

from lyricvideo.melody_tab import (
    STRINGS,
    Note,
    Section,
    fix_octave_jumps,
    lead_section_passes,
    melody_agreement,
    one_line,
    place_on_neck,
    song_sections,
    trim_to_lead_range,
)


def _parts(sections):
    return [(round(s.start, 2), round(s.end, 2), s.part) for s in sections]


def test_sections_split_on_a_four_second_gap_without_singing():
    words = [(1.0, 2.0), (2.2, 3.0), (9.0, 10.0)]

    sections = song_sections(words, song_end=20.0)

    assert _parts(sections) == [
        (0.0, 3.3, "melody"),       # the 0.85 s before the first word is too short to be a break: it joins the singing
        (3.3, 8.85, "lead"),
        (8.85, 10.3, "melody"),
        (10.3, 20.0, "lead"),
    ]


def test_a_short_gap_between_words_stays_part_of_the_singing():
    sections = song_sections([(1.0, 2.0), (5.0, 6.0)], song_end=6.5)

    assert _parts(sections) == [(0.0, 6.5, "melody")]


def test_a_song_with_no_words_is_one_lead_section():
    assert _parts(song_sections([], song_end=95.0)) == [(0.0, 95.0, "lead")]


def test_one_line_keeps_the_stronger_of_two_overlapping_notes():
    weak = Note(0.0, 1.0, 60, 0.3)
    strong = Note(0.5, 1.5, 64, 0.6)

    line = one_line([strong, weak])

    assert [(n.start, n.end, n.midi) for n in line] == [(0.0, 0.5, 60), (0.5, 1.5, 64)]


def test_one_line_drops_notes_shorter_than_90_ms():
    line = one_line([Note(0.0, 0.05, 60, 0.9), Note(1.0, 1.5, 62, 0.5)])

    assert [n.midi for n in line] == [62]


def test_an_isolated_octave_jump_is_moved_back():
    notes = [Note(0.0, 0.4, 60, 0.5), Note(0.5, 0.9, 74, 0.5), Note(1.0, 1.4, 61, 0.5)]

    assert [n.midi for n in fix_octave_jumps(notes)] == [60, 62, 61]


def test_a_real_octave_leap_that_stays_is_kept():
    notes = [Note(0.0, 0.4, 60, 0.5), Note(0.5, 0.9, 72, 0.5), Note(1.0, 1.4, 72, 0.5)]

    assert [n.midi for n in fix_octave_jumps(notes)] == [60, 72, 72]


def test_a_jump_next_to_a_long_pause_is_not_moved():
    notes = [Note(0.0, 0.4, 60, 0.5), Note(3.0, 3.4, 74, 0.5), Note(3.5, 3.9, 61, 0.5)]

    assert [n.midi for n in fix_octave_jumps(notes)] == [60, 74, 61]


def test_agreement_counts_only_judgeable_notes():
    times = np.arange(0.0, 3.0, 0.01)
    f0 = np.full(times.shape, np.nan)
    f0[(times >= 0.0) & (times < 1.0)] = 60.2         # heard: the same note
    f0[(times >= 1.0) & (times < 2.0)] = 65.0         # heard: a different note
    notes = [Note(0.0, 1.0, 60, 0.5), Note(1.0, 2.0, 62, 0.5), Note(2.0, 3.0, 64, 0.5)]   # the third: nothing voiced

    share, judged = melody_agreement(notes, times, f0)

    assert judged == 2
    assert share == pytest.approx(0.5)


def test_lead_notes_far_outside_the_solo_range_are_dropped():
    solo = [Note(i * 0.3, i * 0.3 + 0.2, 69 + (i % 5), 0.5, "lead") for i in range(20)]
    stray_low = Note(10.0, 10.2, 52, 0.5, "lead")        # rhythm guitar showing through
    stray_high = Note(11.0, 11.2, 95, 0.5, "lead")       # an overtone

    kept = trim_to_lead_range(solo + [stray_low, stray_high])

    assert stray_low not in kept and stray_high not in kept
    assert len(kept) == 20


def test_low_notes_prefer_low_frets_on_one_string():
    assert place_on_neck([64, 66, 67, 69]) == [(0, 0), (0, 2), (0, 3), (0, 5)]


def test_every_place_plays_the_right_note_and_stays_on_the_neck():
    midis = [40, 45, 52, 57, 62, 67, 71, 76, 79, 84, 88, 30, 100]

    for (string, fret), midi in zip(place_on_neck(midis), midis):
        assert 0 <= fret <= 15
        assert (STRINGS[string] + fret - midi) % 12 == 0


def test_frets_count_from_the_capo_and_never_go_negative():
    midis = [64, 40, 66, 59]

    places = place_on_neck(midis, capo=2)

    for (string, fret), midi in zip(places, midis):
        assert 0 <= fret <= 15
        assert (STRINGS[string] + 2 + fret - midi) % 12 == 0


_GUITAR_LOUDEST = {"guitar": 0.05, "other": 0.02, "piano": 0.01, "vocals": 0.0}


def _solo(n=12):
    """A lead line of single notes with quieter accompaniment notes under some of them."""
    notes = []
    for i in range(n):
        notes.append(Note(i * 0.4, i * 0.4 + 0.3, 70 + (i % 4), 0.6, "lead"))
        if i % 3 == 0:
            notes.append(Note(i * 0.4 + 0.1, i * 0.4 + 0.3, 55, 0.4, "lead"))
    return notes


def test_a_guitar_solo_passes_the_lead_check():
    assert lead_section_passes(_solo(), _GUITAR_LOUDEST) is True


def test_strummed_chords_fail_the_lead_check():
    strums = [Note(i * 0.5, i * 0.5 + 0.4, p, 0.5, "lead") for i in range(12) for p in (55, 59, 62, 67)]

    assert lead_section_passes(strums, _GUITAR_LOUDEST) is False


def test_a_break_where_another_instrument_is_louder_fails_the_lead_check():
    sax_louder = {"guitar": 0.02, "other": 0.03, "piano": 0.0, "vocals": 0.0}

    assert lead_section_passes(_solo(), sax_louder) is False


def test_a_top_line_weaker_than_the_notes_under_it_fails_the_lead_check():
    notes = []
    for i in range(12):
        notes.append(Note(i * 0.4, i * 0.4 + 0.3, 70, 0.3, "lead"))
        notes.append(Note(i * 0.4 + 0.1, i * 0.4 + 0.3, 55, 0.6, "lead"))

    assert lead_section_passes(notes, _GUITAR_LOUDEST) is False


def test_a_break_with_too_few_notes_fails_the_lead_check():
    assert lead_section_passes(_solo(4), _GUITAR_LOUDEST) is False


# ---- finding a song's notes (the heavy parts are stand-ins here) ----

from pathlib import Path  # noqa: E402

from lyricvideo.melody_tab import MELODY_TAB_FILE, MelodyTab, build_melody_tab, melody_tab_for_render  # noqa: E402
from lyricvideo.models import LyricLine, Word  # noqa: E402


def _lines(*spans):
    return [LyricLine(words=[Word(word="la", start_time=a, end_time=b)], start_time=a, end_time=b) for a, b in spans]


def _sung_melody(start=0.9, count=12):
    return [Note(start + i * 0.2, start + i * 0.2 + 0.18, 60 + (i % 3), 0.5) for i in range(count)]


def _agreeing_pitch(notes):
    """A second opinion that hears exactly these notes."""
    times = np.arange(0.0, 30.0, 0.01)
    f0 = np.full(times.shape, np.nan)
    for n in notes:
        f0[(times >= n.start) & (times < n.end)] = n.midi
    return lambda wav: (times, f0)


class _Fakes:
    def __init__(self, vocal_notes, guitar_notes=(), rms=None, pitch=None):
        self.vocal_notes, self.guitar_notes = list(vocal_notes), list(guitar_notes)
        self.rms = rms or {"guitar": 0.05, "other": 0.01, "piano": 0.0, "vocals": 0.0}
        self.pitch = pitch or _agreeing_pitch(self.vocal_notes)
        self.breaks_asked = []

    def notes_in(self, wav, lo_hz, hi_hz):
        return self.vocal_notes if Path(wav).name == "vocals.wav" else self.guitar_notes

    def separate_breaks(self, audio_path, sections, tmp_dir):
        self.breaks_asked.append(list(sections))
        return [(s, Path(tmp_dir) / f"break_{i}" / "guitar.wav", dict(self.rms)) for i, s in enumerate(sections)]

    def build(self, lines, vocals, audio, tmp_parent, song_end=None):
        return build_melody_tab(lines, vocals, audio, tmp_parent, song_end=song_end or 10.0, notes_in=self.notes_in,
                                pitch_track=self.pitch, separate_breaks=self.separate_breaks)


def test_melody_notes_outside_the_singing_are_left_out(tmp_path):
    fakes = _Fakes(_sung_melody() + [Note(6.0, 6.3, 64, 0.9)])          # 6.0 s is in the break after the singing

    tab = fakes.build(_lines((1.0, 2.0), (2.2, 3.0)), tmp_path / "vocals.wav", tmp_path / "song.mp3", tmp_path)

    melody = [n for n in tab.notes if n.part == "melody"]
    assert len(melody) == 12 and all(n.start < 3.3 for n in melody)


def test_a_melody_the_second_opinion_disagrees_with_is_left_out_entirely(tmp_path):
    sung = _sung_melody()
    wrong = [Note(n.start, n.end, n.midi + 5, n.strength) for n in sung]
    fakes = _Fakes(sung, pitch=_agreeing_pitch(wrong))

    tab = fakes.build(_lines((1.0, 2.0), (2.2, 3.0)), tmp_path / "vocals.wav", tmp_path / "song.mp3", tmp_path)

    assert [n for n in tab.notes if n.part == "melody"] == []
    assert tab.melody_agreement == 0.0


def _three_sung_lines():
    """Three lyric lines, 8 sung notes in each."""
    lines = _lines((1.0, 2.4), (3.0, 4.4), (5.0, 6.4))
    notes = [Note(a + i * 0.18, a + i * 0.18 + 0.16, 60 + (i % 4), 0.5) for a in (1.0, 3.0, 5.0) for i in range(8)]
    return lines, notes


def test_a_line_the_second_opinion_disputes_is_left_out_and_the_others_shown(tmp_path):
    """Wonderful Tonight (12-13): backing singers on the refrain lines put two melodies in the voice track, and the two
    methods followed different ones -- those lines are left out, the solo-voice verses still shown."""
    lines, sung = _three_sung_lines()
    heard = [Note(n.start, n.end, n.midi + (5 if 3.0 <= n.start < 4.5 else 0), n.strength) for n in sung]
    fakes = _Fakes(sung, pitch=_agreeing_pitch(heard))

    tab = fakes.build(lines, tmp_path / "vocals.wav", tmp_path / "song.mp3", tmp_path)

    shown = [n for n in tab.notes if n.part == "melody"]
    assert len(shown) == 16
    assert not any(3.0 <= n.start < 4.5 for n in shown)


def _pitch_heard_off_by(notes, offsets):
    """A second opinion that hears each note `offsets.get(index, 0)` semitones off what Basic Pitch heard."""
    times = np.arange(0.0, 30.0, 0.01)
    f0 = np.full(times.shape, np.nan)
    for i, n in enumerate(notes):
        f0[(times >= n.start) & (times < n.end)] = n.midi + offsets.get(i, 0.0)
    return lambda wav: (times, f0)


def test_a_line_whose_only_misses_are_slides_is_still_shown(tmp_path):
    """Wonderful Tonight (12-13): "It's time to go home now", Clapton alone, was hidden because the singer slid into two
    notes (the second opinion 0.6 of a semitone off). A slide is the same voice, not a second melody: the line is shown,
    with only the notes both methods agree on."""
    lines, sung = _three_sung_lines()
    fakes = _Fakes(sung, pitch=_pitch_heard_off_by(sung, {9: 0.6, 13: -0.7}))

    tab = fakes.build(lines, tmp_path / "vocals.wav", tmp_path / "song.mp3", tmp_path)

    shown = [(n.start, n.midi) for n in tab.notes if n.part == "melody"]
    assert len(shown) == 22
    assert (sung[9].start, sung[9].midi) not in shown and (sung[13].start, sung[13].midi) not in shown


def test_a_line_with_big_misses_is_still_left_out(tmp_path):
    """Two of eight notes heard two semitones apart: another voice, not a slide -- the line stays out."""
    lines, sung = _three_sung_lines()
    fakes = _Fakes(sung, pitch=_pitch_heard_off_by(sung, {9: 2.0, 13: -2.0}))

    tab = fakes.build(lines, tmp_path / "vocals.wav", tmp_path / "song.mp3", tmp_path)

    shown = [n for n in tab.notes if n.part == "melody"]
    assert len(shown) == 16
    assert not any(3.0 <= n.start < 4.5 for n in shown)


def test_a_note_the_second_opinion_hears_differently_or_not_at_all_is_left_out(tmp_path):
    """In a line that passes, only the notes both methods agree on are shown."""
    lines, sung = _three_sung_lines()
    disputed, unheard = sung[2], sung[12]
    heard = [Note(n.start, n.end, n.midi + 2, n.strength) if n is disputed else n for n in sung if n is not unheard]
    fakes = _Fakes(sung, pitch=_agreeing_pitch(heard))

    tab = fakes.build(lines, tmp_path / "vocals.wav", tmp_path / "song.mp3", tmp_path)

    shown = [(n.start, n.midi) for n in tab.notes if n.part == "melody"]
    assert len(shown) == 22
    assert (disputed.start, disputed.midi) not in shown and (unheard.start, unheard.midi) not in shown


def test_too_few_agreed_notes_leave_the_melody_out(tmp_path):
    fakes = _Fakes(_sung_melody(count=7))

    tab = fakes.build(_lines((1.0, 2.0)), tmp_path / "vocals.wav", tmp_path / "song.mp3", tmp_path)

    assert [n for n in tab.notes if n.part == "melody"] == []


def test_a_guitar_solo_in_a_break_is_shown_at_song_time(tmp_path):
    fakes = _Fakes(_sung_melody(), guitar_notes=_solo())

    tab = fakes.build(_lines((1.0, 2.0), (2.2, 3.0)), tmp_path / "vocals.wav", tmp_path / "song.mp3", tmp_path)

    lead = [n for n in tab.notes if n.part == "lead"]
    assert lead and all(3.3 <= n.start < 10.0 for n in lead)
    assert fakes.breaks_asked == [[Section(3.3, 10.0, "lead")]]
    assert (tab.lead_shown, tab.lead_empty) == (1, 0)


def test_a_break_that_fails_the_lead_check_stays_empty(tmp_path):
    fakes = _Fakes(_sung_melody(), guitar_notes=_solo(), rms={"guitar": 0.02, "other": 0.04, "piano": 0, "vocals": 0})

    tab = fakes.build(_lines((1.0, 2.0), (2.2, 3.0)), tmp_path / "vocals.wav", tmp_path / "song.mp3", tmp_path)

    assert [n for n in tab.notes if n.part == "lead"] == []
    assert (tab.lead_shown, tab.lead_empty) == (0, 1)


def _song_folder(tmp_path, audio_name="song.mp3"):
    song = tmp_path / "my-song"
    stem = song / "htdemucs" / Path(audio_name).stem
    stem.mkdir(parents=True)
    (stem / "vocals.wav").write_bytes(b"vocals")
    (song / audio_name).write_bytes(b"audio")
    return song


class _CountingBuild:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, lines, vocals, audio, tmp_parent, song_end=None):
        self.calls.append((Path(vocals), Path(audio), Path(tmp_parent)))
        if self.fail:
            raise RuntimeError("note finder broke")
        return MelodyTab(sections=[Section(0.0, 3.0, "melody")], notes=[Note(1.0, 1.5, 62, 0.5)],
                         melody_agreement=0.9, lead_shown=0, lead_empty=0)


def test_the_tab_is_kept_and_reused_while_its_inputs_are_unchanged(tmp_path):
    song, build = _song_folder(tmp_path), _CountingBuild()
    lines = _lines((1.0, 2.0))

    first = melody_tab_for_render(song, lines, "song.mp3", build=build)
    again = melody_tab_for_render(song, lines, "song.mp3", build=build)

    assert len(build.calls) == 1
    assert (song / MELODY_TAB_FILE).exists()
    assert first.notes == again.notes == [Note(1.0, 1.5, 62, 0.5)]


def test_changed_word_times_find_the_notes_again(tmp_path):
    song, build = _song_folder(tmp_path), _CountingBuild()

    melody_tab_for_render(song, _lines((1.0, 2.0)), "song.mp3", build=build)
    melody_tab_for_render(song, _lines((1.2, 2.0)), "song.mp3", build=build)

    assert len(build.calls) == 2


def test_a_damaged_tab_file_is_made_again(tmp_path):
    song, build = _song_folder(tmp_path), _CountingBuild()
    (song / MELODY_TAB_FILE).write_text("{not json")

    tab = melody_tab_for_render(song, _lines((1.0, 2.0)), "song.mp3", build=build)

    assert tab is not None and len(build.calls) == 1


def test_an_easy_version_uses_its_songs_stems_and_tab(tmp_path):
    song, build = _song_folder(tmp_path), _CountingBuild()
    easy = song / "easychords"
    easy.mkdir()
    lines = _lines((1.0, 2.0))

    melody_tab_for_render(easy, lines, "song.mp3", build=build)
    melody_tab_for_render(song, lines, "song.mp3", build=build)

    assert build.calls == [(song / "htdemucs" / "song" / "vocals.wav", song / "song.mp3", song)]
    assert not (easy / MELODY_TAB_FILE).exists()


def test_a_missing_vocal_stem_gives_no_tab_and_does_not_raise(tmp_path, capsys):
    song, build = _song_folder(tmp_path), _CountingBuild()
    (song / "htdemucs" / "song" / "vocals.wav").unlink()

    assert melody_tab_for_render(song, _lines((1.0, 2.0)), "song.mp3", build=build) is None
    assert build.calls == []
    assert "melody tab" in capsys.readouterr().err.lower()


def test_any_error_while_finding_notes_gives_no_tab(tmp_path, capsys):
    song = _song_folder(tmp_path)

    assert melody_tab_for_render(song, _lines((1.0, 2.0)), "song.mp3", build=_CountingBuild(fail=True)) is None
    assert "note finder broke" in capsys.readouterr().err


def _tone(path, midi, seconds=1.5, sr=22050):
    import soundfile

    t = np.arange(int(seconds * sr)) / sr
    hz = 440.0 * 2 ** ((midi - 69) / 12)
    soundfile.write(str(path), 0.4 * np.sin(2 * np.pi * hz * t), sr)
    return path


def test_basic_pitch_hears_a_played_note(tmp_path):
    pytest.importorskip("basic_pitch")
    from lyricvideo.melody_tab import basic_pitch_notes

    notes = basic_pitch_notes(_tone(tmp_path / "a.wav", 69), *(150.0, 1400.0))

    assert 69 in {n.midi for n in notes}


def test_the_second_opinion_hears_the_same_note(tmp_path):
    from lyricvideo.melody_tab import pyin_track

    times, midi = pyin_track(_tone(tmp_path / "g.wav", 67))

    voiced = midi[~np.isnan(midi)]
    assert len(voiced) > 20 and round(float(np.median(voiced))) == 67


def test_tab_notes_place_each_part_and_count_frets_from_the_capo():
    from lyricvideo.melody_tab import tab_notes

    tab = MelodyTab(sections=[Section(0.0, 2.0, "melody"), Section(2.0, 9.0, "lead")],
                    notes=[Note(0.5, 0.9, 64, 0.5), Note(1.0, 1.4, 66, 0.5), Note(3.0, 3.3, 76, 0.6, "lead")],
                    melody_agreement=0.9, lead_shown=1, lead_empty=0)

    plain, capo2 = tab_notes(tab), tab_notes(tab, capo=2)

    assert [(n.part, n.start) for n in plain] == [("melody", 0.5), ("melody", 1.0), ("lead", 3.0)]
    for notes, capo in ((plain, 0), (capo2, 2)):
        for n, src in zip(notes, tab.notes):
            assert 0 <= n.fret <= 15
            assert (STRINGS[n.string] + capo + n.fret - src.midi) % 12 == 0


def test_loading_the_note_finder_prints_no_alarming_warnings():
    """Basic Pitch warns at import that CoreML and TFLite (model formats the app never uses) are not installed; in the
    owner's log that read like a broken install."""
    import subprocess
    import sys

    pytest.importorskip("basic_pitch")
    result = subprocess.run([sys.executable, "-c", "from lyricvideo.melody_tab import _load_basic_pitch; _load_basic_pitch()"],
                            capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent, timeout=300)

    assert result.returncode == 0, result.stderr
    assert "not installed" not in result.stderr + result.stdout
