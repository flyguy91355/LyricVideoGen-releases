"""The singer's melody, followed through every sung word (owner, 2026-12-27: "lots of time they're singing and nothing in
the melody line").

Until then only notes two finders agreed on were shown, and whole lines were left out: on 12 songs 25-75% of the singing had
a note (Pinball Wizard 28%). Here the two hearings are evidence, not judges: how strongly Basic Pitch hears each note, and
pYIN's pitch, are added up moment by moment, and the best path of notes through a lyric line is its melody. 91-98% of the
singing in the same songs now has a note, and repeated lines match each other as well as before.

Pure logic; numpy is imported by whoever makes a video, never by the GUI's start."""
from __future__ import annotations

from dataclasses import dataclass

LOWEST, HIGHEST = 40, 80           # MIDI E2..G#5: the range a singer's note is looked for in
PITCH_WEIGHT = 0.6                 # pYIN's pitch beside Basic Pitch's strength (0..1)
OUT_OF_KEY_COST = 0.15             # a slide between two notes of the scale must not win on a hair
CHANGE_COST, LEAP_COST = 1.6, 0.12 # a new note must be heard for a moment, a far one longer
QUIET_SHARE = 0.06                 # of the loud singing's level: below it nobody sings
MIN_EVIDENCE = 0.15
MIN_NOTE_SECONDS = 0.09
SLIDE_SECONDS = 0.12               # a note shorter than this, a semitone from its longer neighbour in the word: a slide
LINE_LEAD_IN, LINE_TAIL = 0.05, 0.15
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)


@dataclass
class VoiceFrames:
    """The vocal stem moment by moment, evenly spaced."""
    times: "object"                # seconds
    strength: "object"             # frames x (HIGHEST - LOWEST + 1): how strongly each note is heard, 0..1
    pitch: "object"                # MIDI, relative to the song's own tuning; NaN where no pitch is heard
    loudness: "object"             # RMS


def tuning_offset(pitch) -> float:
    """How far (semitones, -0.5..0.5) the song is tuned from concert pitch, from its sung pitches."""
    import numpy as np

    heard = pitch[~np.isnan(pitch)]
    return float(np.angle(np.mean(np.exp(2j * np.pi * heard))) / (2 * np.pi)) if len(heard) else 0.0


def _best_path(evidence):
    """The note index at each frame: the path with the most evidence after the cost of its changes (Viterbi)."""
    import numpy as np

    n = evidence.shape[1]
    far = np.abs(np.arange(n)[:, None] - np.arange(n)[None])
    cost = np.where(far == 0, 0.0, CHANGE_COST + LEAP_COST * far)
    score, back = evidence[0].copy(), []
    for row in evidence[1:]:
        options = score[None] - cost
        best = options.argmax(1)
        back.append(best)
        score = row + options[np.arange(n), best]
    path = [int(score.argmax())]
    for best in reversed(back):
        path.append(int(best[path[-1]]))
    return np.array(path[::-1])


def _scale_cost(evidence, sung):
    """OUT_OF_KEY_COST for the notes outside the scale that holds most of the singing."""
    import numpy as np

    classes = (np.arange(evidence.shape[1]) + LOWEST) % 12
    weight = np.bincount(classes[evidence[sung].argmax(1)], minlength=12) if sung.any() else np.zeros(12)
    root = max(range(12), key=lambda k: sum(weight[(k + step) % 12] for step in MAJOR_SCALE))
    return OUT_OF_KEY_COST * ~np.isin((classes - root) % 12, MAJOR_SCALE)


def _join_slides(runs, step):
    """[first frame, end frame, word, note] runs with each slide taken into the longer note beside it in its word."""
    joined = True
    while joined:
        joined = False
        for i, (a, b, word, note) in enumerate(runs):
            if (b - a) * step >= SLIDE_SECONDS:
                continue
            beside = [r for r in runs[max(0, i - 1):i] + runs[i + 1:i + 2]
                      if r[2] == word and abs(r[3] - note) <= 1 and r[1] - r[0] > b - a
                      and min(abs(r[1] - a), abs(b - r[0])) * step < 0.07]
            if beside:
                into = max(beside, key=lambda r: r[1] - r[0])
                into[0], into[1] = min(a, into[0]), max(b, into[1])
                del runs[i]
                joined = True
                break
    return runs


def follow_melody(lines, voice: VoiceFrames) -> list[tuple[float, float, int, float]]:
    """(start, end, MIDI note, strength) through every sung line. Each word starts its own note; a word sung over several
    notes has several; a moment too quiet or without any pitch has none."""
    import numpy as np

    times, loudness = voice.times, voice.loudness
    if len(times) < 2:
        return []
    step = float(times[1] - times[0])
    notes = np.arange(LOWEST, HIGHEST + 1)
    evidence = np.array(voice.strength, dtype=float)
    heard = ~np.isnan(voice.pitch)
    evidence[heard] += PITCH_WEIGHT * np.exp(-0.5 * ((voice.pitch[heard][:, None] - notes[None]) / 0.5) ** 2)

    in_words = np.zeros(len(times), bool)
    timed = [[w for w in line.words if w.start_time is not None and w.end_time is not None] for line in lines]
    for words in timed:
        for w in words:
            in_words |= (times >= w.start_time) & (times < w.end_time)
    if not in_words.any():
        return []
    sounding = (loudness > QUIET_SHARE * np.percentile(loudness[in_words], 90)) & (evidence.max(1) > MIN_EVIDENCE)
    evidence -= _scale_cost(evidence, in_words & sounding)[None]

    melody = []
    for words in timed:
        if not words:
            continue
        at = np.flatnonzero((times >= words[0].start_time - LINE_LEAD_IN) & (times < words[-1].end_time + LINE_TAIL))
        if len(at) < 2:
            continue
        path = _best_path(evidence[at])
        word_at = np.maximum(0, np.searchsorted([w.start_time for w in words], times[at], side="right") - 1)
        runs, last = [], None
        for k, frame in enumerate(at):
            here = (int(word_at[k]), int(path[k])) if sounding[frame] else None
            if here and here == last:
                runs[-1][1] = k + 1
            elif here:
                runs.append([k, k + 1, *here])
            last = here
        kept = []
        for run in _join_slides(runs, step):
            near = kept and (run[0] - kept[-1][1]) * step < 0.05 and kept[-1][2] == run[2]
            if near and (kept[-1][3] == run[3] or (run[1] - run[0]) * step < MIN_NOTE_SECONDS):
                kept[-1][1] = run[1]                # the same note after a blink, or a crumb at its end
            elif (run[1] - run[0]) * step >= MIN_NOTE_SECONDS:
                kept.append(run)
        for a, b, _word, note in kept:
            melody.append((float(times[at[a]]), float(times[at[b - 1]]) + step, LOWEST + note,
                           float(min(1.0, evidence[at[a:b], note].mean()))))
    return sorted(melody)


def voice_frames(vocals) -> VoiceFrames:
    """Listens to the vocal stem: Basic Pitch's note strengths (Apache-2.0, ONNX on the CPU), pYIN's pitch, loudness."""
    import numpy as np
    import soundfile

    from .melody_tab import basic_pitch_frames, pyin_track

    at, strong, fine = basic_pitch_frames(vocals)
    pitch_at, pitch = pyin_track(vocals)
    tuning = tuning_offset(pitch)
    y, sr = soundfile.read(str(vocals), always_2d=True)
    y = y.mean(axis=1)
    hop = int(sr * 0.0116)
    frames = len(y) // hop
    loudness = np.sqrt((y[:frames * hop].reshape(frames, hop) ** 2).mean(axis=1))
    times = np.arange(frames) * hop / sr
    i = np.searchsorted(at, times).clip(0, len(at) - 1)
    # Basic Pitch: 88 notes from A0 (MIDI 21), and three finer bins per note, the first ON the note.
    first = [(n - 21) * 3 + round(tuning * 3) for n in range(LOWEST, HIGHEST + 1)]
    strength = np.stack([(strong[i, n - 21] + fine[i, b - 1:b + 2].max(axis=1)) / 2
                         for n, b in zip(range(LOWEST, HIGHEST + 1), first)], axis=1)
    j = np.searchsorted(pitch_at, times).clip(0, len(pitch) - 1)
    return VoiceFrames(times, strength, pitch[j] - tuning, loudness)
