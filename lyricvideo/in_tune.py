"""Records that are not at concert pitch (owner, 2026-12-28, Red House: "massive amount of lead is missed").

Red House plays 45 cents flat, so each of its notes lies between two of the notes Basic Pitch listens for: most were lost, and
the rest smeared into their neighbours until a solo looked like strumming. One song in six is more than 20 cents off. Such a
recording is played at the speed that puts it in tune before its notes are looked for, and their times are put back after.

numpy and librosa are imported by whoever makes a video, never by the GUI's start."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

FEW_CENTS = 10                     # nearer than this to concert pitch: left as it is
SURE = 0.25                        # how well the notes agree on one tuning (0..1); noise and drums hardly do
RATE = 22050


@dataclass(frozen=True)
class Tuned:
    wav: Path
    slower: float = 1.0            # the real recording's seconds in one of `wav`'s

    def back(self, note):
        """A note heard in `wav`, at its time in the real recording."""
        return replace(note, start=note.start * self.slower, end=note.end * self.slower)


def cents_off(wav: Path) -> float:
    """How far the notes lie from concert pitch, -50 to 50 cents; 0 when they do not agree."""
    import librosa
    import numpy as np

    y, _sr = librosa.load(str(wav), sr=RATE, mono=True)
    if len(y) < RATE or not np.abs(y).max() > 1e-4:
        return 0.0
    turn = 0j
    weight = 0.0
    for block in np.array_split(y, max(1, len(y) // (30 * RATE))):          # a long song in pieces: flat memory
        pitch, level = librosa.piptrack(y=block, sr=RATE, n_fft=8192, hop_length=2048, fmin=100, fmax=1600)
        if not (level > 0).any():
            continue
        loud = level > np.percentile(level[level > 0], 97)
        turn += (level[loud] * np.exp(2j * np.pi * librosa.hz_to_midi(pitch[loud]))).sum()
        weight += float(level[loud].sum())
    return float(np.angle(turn) / (2 * np.pi) * 100) if weight and abs(turn) / weight >= SURE else 0.0


def in_tune(wav: Path, out: Path, cents: float) -> Tuned:
    """`wav` itself, or `out` written with it played faster or slower so that `cents` off becomes none."""
    import librosa
    import soundfile

    if abs(cents) < FEW_CENTS:
        return Tuned(wav)
    faster = 2 ** (-cents / 1200)
    y, _sr = librosa.load(str(wav), sr=RATE, mono=True)
    soundfile.write(str(out), librosa.resample(y, orig_sr=RATE * faster, target_sr=RATE), RATE)
    return Tuned(out, faster)
