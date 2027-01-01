import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from lyricvideo import accurate_chords as ac
from lyricvideo import chord_fit as ac_fit
from lyricvideo.ai_generated import mark_ai_generated
from lyricvideo.models import ChordEvent, LyricLine, Song, Word
from lyricvideo.published_chords import PublishedChords, PublishedSection
from lyricvideo.settings import Settings


def line(text, start):
    words = [Word(w, start + i, start + i + 0.8) for i, w in enumerate(text.split())]
    return LyricLine(words, start, start + len(words))


@pytest.fixture
def world(monkeypatch, tmp_path):
    work = tmp_path / "song"
    work.mkdir()
    (work / "song_info.json").write_text(json.dumps({"title": "Paper Lanterns", "artist": "Nobody"}))
    mix, stem = work / "song.mp3", work / "no_vocals.wav"
    mix.write_bytes(b"mix one"), stem.write_bytes(b"stem one")
    raw = [[0.0, 4.0, "E:min"], [4.0, 8.0, "D:maj/3"], [8.0, 12.0, "N"]]
    w = NS(work=work, mix=mix, stem=stem, listens=[], beats=[], lookups=[], raw={n: raw for n in ac.LISTEN_NAMES},
           beat_answer={"beats": [i * 0.5 for i in range(24)], "downbeats": [0, 2, 4, 6, 8, 10]}, published=[], loud=False,
           song=Song("Paper Lanterns", str(mix), lines=[line("amber lanterns drift slowly", 1.0)]), settings=Settings())
    monkeypatch.setattr(ac, "raw_listens", lambda m, s: w.listens.append(1) or w.raw)
    monkeypatch.setattr(ac, "raw_beats", lambda m: w.beats.append(1) or w.beat_answer)
    monkeypatch.setattr(ac, "look_up_charts", lambda *a, **k: w.lookups.append(a) or w.published)
    monkeypatch.setattr(ac, "music_chroma", lambda s: (np.ones((12, 120)), 10.0))
    monkeypatch.setattr(ac, "recording_tuning", lambda s: 0.0)
    monkeypatch.setattr(ac, "_song_seconds", lambda p: 12.0)
    monkeypatch.setattr(ac, "_librosa_bpm", lambda p: 77.0)
    monkeypatch.setattr(ac, "_stem_level_db", lambda p: lambda a, b: 0.0 if w.loud else -60.0)
    power_a = np.array([0.1, 0.1, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1, 0.1, 1.0, 0.1, 0.1])
    monkeypatch.setattr(ac, "_stem_bar_chroma", lambda p: lambda a, b: power_a)
    w.run = lambda client="client": ac.accurate_chord_track(w.work, w.mix, w.stem, w.song, client, w.settings)
    return w


def labels(track):
    return [e.label for e in track.events]


def test_a_song_with_no_chart_is_decided_by_the_listens(world):
    track, confidence = world.run()
    assert labels(track) == ["Em", "D/F#", "N"] and track.key == "" and track.bpm == 120.0
    assert confidence == pytest.approx(1.0)
    evidence = json.loads((world.work / "chord_evidence.json").read_text())
    assert evidence["pieces"][0]["label"] == "Em" and evidence["pieces"][0]["source"] == "vote"


def test_the_second_run_reuses_everything_saved(world):
    world.published = [PublishedChords([PublishedSection(0, 0, ["Em", "D"], True)], f"https://{x}.example") for x in "xy"]
    first = world.run()
    assert world.run() == first
    assert (len(world.listens), len(world.beats), len(world.lookups)) == (1, 1, 1)


@pytest.mark.parametrize("change,listens,lookups", [("audio", 2, 1), ("same size audio", 2, 1), ("words", 1, 2), ("method", 2, 2)])
def test_only_what_changed_is_done_again(world, monkeypatch, change, listens, lookups):
    world.published = [PublishedChords([PublishedSection(0, 0, ["Em", "D"], True)], f"https://{x}.example") for x in "xy"]
    world.run()
    if change == "audio":
        world.mix.write_bytes(b"a longer mix")
    elif change == "same size audio":
        world.mix.write_bytes(b"mix two")
    elif change == "words":
        world.song.lines = [line("amber lanterns drift away", 1.0)]
    else:
        monkeypatch.setattr(ac, "METHOD_VERSION", ac.METHOD_VERSION + 1)
    world.run()
    assert (len(world.listens), len(world.lookups)) == (listens, lookups)


def test_a_damaged_saved_file_is_made_again(world):
    world.run()
    (world.work / "chord_listens.json").write_text("{ cut off")
    assert labels(world.run()[0]) == ["Em", "D/F#", "N"] and len(world.listens) == 2


def test_no_client_still_gives_a_track_and_never_looks_up(world):
    assert labels(world.run(client=None)[0]) == ["Em", "D/F#", "N"] and world.lookups == []


def test_our_own_ai_song_is_never_looked_up(world):
    mark_ai_generated(world.work)
    (world.work / "ai_song.json").write_text(json.dumps({"chords": "A B C"}))
    assert labels(world.run()[0]) == ["Em", "D/F#", "N"] and world.lookups == []


def test_one_listen_is_not_enough(world):
    world.raw = {"lv_mix": world.raw["lv_mix"]}
    assert world.run() is None
    world.raw = {n: world.raw["lv_mix"] for n in ac.LISTEN_NAMES}        # a poor run is not kept: the next one tries again
    assert world.run() is not None


def test_no_chord_over_music_is_filled_and_lowers_the_confidence(world):
    world.loud = True
    track, confidence = world.run()
    assert labels(track) == ["Em", "D/F#", "A5"] and confidence < 0.8


def test_the_tempo_without_a_steady_beat_is_todays(world):
    world.beat_answer = None
    assert world.run()[0].bpm == 77.0


def test_sevenths_follow_the_setting(world):
    world.raw = {n: [[0.0, 12.0, "A:min7"]] for n in ac.LISTEN_NAMES}
    assert labels(world.run()[0]) == ["Am"]
    world.settings.include_seventh_chords = True
    assert labels(world.run()[0]) == ["Am7"] and len(world.listens) == 1


def test_repeated_sections_are_found_by_their_words():
    lines = [line(t, i * 10.0) for i, t in enumerate(["one two", "high tide", "low tide", "three four", "High tide,", "low tide", "five six", "high tide", "low tide"])]
    assert ac.repeated_sections(lines) == [[pytest.approx((a, a + 15.8)) for a in (10.0, 40.0, 70.0)]]


def test_a_line_timed_far_too_long_ends_where_it_plausibly_does():
    """2026-12-27, Wish You Were Here: the last word was timed 79 s long, over the whole outro."""
    song = line("so long now", 10.0)
    song.words[-1].end_time = song.end_time = 91.0
    [(start, end)] = ac._line_times([song])
    assert start == 10.0 and end <= 16.0
    assert ac._line_times([LyricLine([Word("x")])]) == [(None, None)]


def test_every_websites_chart_is_weighed_and_recorded(world, monkeypatch):
    world.published = [PublishedChords([PublishedSection(0, 0, [c], True)], f"https://{c.lower()}.example") for c in ("E", "Em", "Em/G", "C")]
    fits = lambda chroma, fps, sections, times, grid, tuning: [] if sections[0].chords == ["C"] else [
        ac_fit.FittedSection(0.0, 4.0, [ChordEvent(0.0, 4.0, sections[0].chords[0])], 0, 0.2)]
    monkeypatch.setattr(ac, "fit_sections", fits)
    assert labels(world.run()[0]) == ["Em", "D/F#", "N"]
    evidence = json.loads((world.work / "chord_evidence.json").read_text())
    assert evidence["charts_found"] == 4 and [c["source"] for c in evidence["charts"]] == ["https://e.example", "https://em.example", "https://em/g.example"]
    assert [c["copy_group"] for c in evidence["charts"]] == [0, 1, 1]


def test_two_charts_of_one_website_are_one_vote_the_better_fitting(world, monkeypatch):
    urls = {"C": "https://tabs.x.example/1", "Em": "https://www.tabs.x.example/2", "D": "https://y.example/1"}
    world.published = [PublishedChords([PublishedSection(0, 0, [c], True)], u) for c, u in urls.items()]
    ends = {"C": 2.0, "Em": 4.0, "D": 4.0}
    monkeypatch.setattr(ac, "fit_sections", lambda chroma, fps, sections, times, grid, tuning: [
        ac_fit.FittedSection(0.0, ends[sections[0].chords[0]], [ChordEvent(0.0, 4.0, sections[0].chords[0])], 0, 0.2)])
    world.run()
    evidence = json.loads((world.work / "chord_evidence.json").read_text())
    assert [c["source"] for c in evidence["charts"]] == ["https://www.tabs.x.example/2", "https://y.example/1"]
