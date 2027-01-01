"""Four independent chord listens of one song: two trained models, each on the full mix and on the music without vocals.

One listen, on one file, is what made wrong and missing chords unnoticeable (owner, 2026-12-25). In the 2026-12-25 trial
crema alone named the right root 89% of the time and all four listens together 95%; a distorted riff (Whole Lotta Love)
went from 53% to 100%. The models:
  * crema -- detect_chords.py's detector, its raw answer kept;
  * lv-chordia 1.1.0 (MIT) -- five networks averaged, a much larger chord list (sus, power, slash chords).
Beats come from beat-this 1.1.0 (code and weights MIT). Each model runs in its own process (`python -m
lyricvideo.chord_listen <crema|lv|beats> <audio.wav> <out.json>`), one at a time, so its memory is given back before the
next starts and a crash in one never takes the app down."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .chord_theory import NOTES_FLAT, NOTES_SHARP, QUALITY_SUFFIX
from .models import ChordEvent

log = logging.getLogger("playalongvideoproduction")

Listen = list[ChordEvent]
LISTEN_NAMES = ("lv_mix", "crema_mix", "lv_stem", "crema_stem")      # most trusted first (the trial's ranking)
TIMEOUT_SECONDS = 1800
SAMPLE_RATE = 44100
SILENCE_RMS = 1e-4          # digital silence; crema guesses a chord for it (see detect_chords._ABSOLUTE_SILENCE_RMS)

# lv-chordia's five weight files are old-format pickles, which torch only opens with weights_only=False -- so only these
# exact files (checked 2026-12-25: tensors and nothing else) are ever opened that way.
_LV_WEIGHTS = {
    "921b42d5d1cf9ce1c0c0e45a74d409b8066e0acec46058ef74e24ee0fb540761",
    "bcb75859e0efa256696cf5da396b320093317b9b1d9560c304f46c25fe1f8b17",
    "acddf85c3fff29954c4877021177d72e2cba9f729ce80c1010f054c477bf3f61",
    "65d81a3ab73435aaaade586981b4cabdf57b8953d76052703e6968c32ef8421c",
    "5ff6b0ec85640e17a09a9b3de68c93fdd45adc24488e8fa9be5715c28d561122",
}


class ListenFailed(RuntimeError):
    pass


# --- chord names -----------------------------------------------------------------------------------------------------

_DEGREE = {"1": 0, "2": 2, "3": 4, "4": 5, "5": 7, "6": 9, "7": 11, "9": 2, "11": 5, "13": 9}
_KEEP = ("sus2", "sus4", "5")


def _bass_interval(degree: str) -> int | None:
    number = degree.lstrip("#b")
    if number not in _DEGREE:
        return None
    signs = degree[:len(degree) - len(number)]
    return (_DEGREE[number] + signs.count("#") - signs.count("b")) % 12


def _quality(text: str) -> str:
    """One of chord_theory's qualities for a raw quality like "sus4(b7)", "min11", "maj(*3)" or "(1,b3,b5)"."""
    from .detect_chords import _QUALITY_TO_TRIAD_OR_SEVENTH
    name, _, rest = text.partition("(")
    changes = rest.rstrip(")").split(",") if rest else []
    if not name:
        if text:            # a bare list of notes
            return "dim" if {"b3", "b5"} <= set(changes) else "min" if "b3" in changes else "maj" if "3" in changes else "5"
        return "maj"
    if name in _KEEP or name in ("maj", "min") and ("*3" in changes or "*b3" in changes):
        return name if name in _KEEP else "5"
    if name == "1":
        return "5"
    if name in ("dim", "dim7", "hdim7") or name.startswith("min") and "b5" in changes:
        return "dim"
    known = _QUALITY_TO_TRIAD_OR_SEVENTH.get(name)
    return known or ("min7" if name.startswith("min") else "maj7" if name.startswith("maj") else "maj")


def to_app_label(raw: str, include_sevenths: bool) -> str:
    """A model's label ("D:maj/3") as the app names it ("D/F#"), spelled with sharps; "N" for no chord or an unreadable one."""
    root_name, _, rest = raw.partition(":")
    names = NOTES_SHARP if root_name in NOTES_SHARP else NOTES_FLAT
    if root_name not in names:
        return "N"
    root = names.index(root_name)
    quality_text, _, degree = rest.partition("/")
    quality = _quality(quality_text)
    if not include_sevenths:
        quality = {"7": "maj", "maj7": "maj", "min7": "min"}.get(quality, quality)
    bass = _bass_interval(degree) if degree else None
    slash = "/" + NOTES_SHARP[(root + bass) % 12] if bass else ""
    return NOTES_SHARP[root] + QUALITY_SUFFIX[quality] + slash


def to_listen(raw: list, include_sevenths: bool) -> Listen:
    """Raw [start, end, label] rows as events in the app's names, equal neighbours joined."""
    events: Listen = []
    for start, end, text in raw:
        label = to_app_label(text, include_sevenths)
        if events and events[-1].label == label and start - events[-1].end < 0.05:
            events[-1].end = float(end)
        elif end > start:
            events.append(ChordEvent(float(start), float(end), label))
    return events


# --- running the children --------------------------------------------------------------------------------------------

def _run_child(kind: str, audio: Path, out: Path) -> None:
    """Run one model on one wav in its own process; ListenFailed (with its last line) when it does not finish."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "TF_CPP_MIN_LOG_LEVEL": "3", "PYTHONUTF8": "1"}
    try:
        done = subprocess.run(
            [sys.executable, "-m", "lyricvideo.chord_listen", kind, str(audio), str(out)], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=TIMEOUT_SECONDS, env=env, cwd=Path(__file__).resolve().parent.parent,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        raise ListenFailed("it was still going after 30 minutes") from None
    except OSError as e:
        raise ListenFailed(str(e)) from e
    if done.returncode != 0 or not out.is_file():
        lines = [line for line in done.stderr.splitlines() if line.strip()]
        raise ListenFailed(lines[-1] if lines else f"exit {done.returncode}")


def _write_wav(source: Path, target: Path) -> None:
    import soundfile
    from .audio_decode import decode_audio
    soundfile.write(str(target), decode_audio(source, SAMPLE_RATE), SAMPLE_RATE, subtype="PCM_16")


def raw_listens(mix: Path, stem: Path) -> dict[str, list]:
    """{listen name: raw [start, end, label] rows}, one model at a time; a listen that failed is left out, with a warning."""
    found: dict[str, list] = {}
    with tempfile.TemporaryDirectory(prefix="chord_listen_") as folder:
        wavs = {"mix": Path(folder) / "mix.wav", "stem": Path(folder) / "stem.wav"}
        for part, source in (("mix", mix), ("stem", stem)):
            _write_wav(Path(source), wavs[part])
        for name in LISTEN_NAMES:
            kind, _, part = name.partition("_")
            out = Path(folder) / f"{name}.json"
            try:
                _run_child(kind, wavs[part], out)
                found[name] = json.loads(out.read_text(encoding="utf-8"))
            except (ListenFailed, ValueError, OSError) as e:
                log.warning("Chords: the %s listen failed and is left out (%s).", name, e)
    return found


def listen_all(mix: Path, stem: Path, include_sevenths: bool) -> dict[str, Listen]:
    return {name: to_listen(raw, include_sevenths) for name, raw in raw_listens(mix, stem).items()}


def raw_beats(mix: Path) -> dict | None:
    """{"beats": [s...], "downbeats": [s...]}; None, with a warning, when the beat model could not run."""
    with tempfile.TemporaryDirectory(prefix="chord_beats_") as folder:
        wav, out = Path(folder) / "mix.wav", Path(folder) / "beats.json"
        try:
            _write_wav(Path(mix), wav)
            _run_child("beats", wav, out)
            return json.loads(out.read_text(encoding="utf-8"))
        except (ListenFailed, ValueError, OSError) as e:
            log.warning("Chords: the beat finder failed; chord changes stay where they were heard (%s).", e)
            return None


# --- the children themselves ----------------------------------------------------------------------------------------

def _check_lv_weights(folder: Path) -> None:
    files = sorted(Path(folder).glob("*.sdict"))
    if len(files) != len(_LV_WEIGHTS) or {hashlib.sha256(f.read_bytes()).hexdigest() for f in files} != _LV_WEIGHTS:
        raise RuntimeError(f"the lv-chordia model files in {folder} are not the ones that were checked; not opening them")


def _silence_to_n(rows: list, wav: Path) -> list:
    import numpy as np
    import soundfile
    audio, sr = soundfile.read(str(wav), dtype="float32")

    def silent(start: float, end: float) -> bool:
        part = audio[int(start * sr):int(end * sr)]
        return part.size > 0 and float(np.sqrt(np.mean(part ** 2))) < SILENCE_RMS
    return [[a, b, "N" if silent(a, b) else label] for a, b, label in rows]


def _lv(wav: Path) -> list:
    import importlib
    import importlib.resources
    import numpy as np
    import torch
    torch.set_num_threads(2)
    # by name: the package replaces its own `chord_recognition` attribute with a function
    lv = importlib.import_module("lv_chordia.chord_recognition")
    from lv_chordia.mir.common import CACHE_DATA_PATH
    _check_lv_weights(Path(CACHE_DATA_PATH))
    load = torch.load
    torch.load = lambda *a, **k: load(*a, **{**k, "weights_only": False})
    entry = lv.DataEntry()
    entry.prop.set("sr", lv.DEFAULT_SR)
    entry.prop.set("hop_length", lv.DEFAULT_HOP_LENGTH)
    entry.append_file(str(wav), lv.io.MusicIO, "music")
    entry.append_extractor(lv.CQTV2, "cqt")
    answers = [lv.NetworkInterface(lv.ChordNet(None), name, load_checkpoint=False).inference(entry.cqt) for name in lv.MODEL_NAMES]
    average = [np.mean([answer[i] for answer in answers], axis=0) for i in range(len(answers[0]))]
    with importlib.resources.as_file(importlib.resources.files("lv_chordia.data") / "full_chord_list.txt") as template:
        decoder = lv.XHMMDecoder(template_file=str(template))
    return [[float(a), float(b), str(c)] for a, b, c in decoder.decode_to_chordlab(entry, average, False)]


def _crema(wav: Path) -> list:
    from crema.analyze import analyze
    data = analyze(filename=str(wav)).annotations["chord", 0].data
    return [[float(o.time), float(o.time + o.duration), str(o.value)] for o in data]


def _beats(wav: Path) -> dict:
    import torch
    torch.set_num_threads(2)
    from beat_this.inference import File2Beats
    beats, downbeats = File2Beats(checkpoint_path="final0", device="cpu", dbn=False)(str(wav))
    return {"beats": [round(float(t), 3) for t in beats], "downbeats": [round(float(t), 3) for t in downbeats]}


def main(argv: list[str]) -> int:
    kind, wav, out = argv[0], Path(argv[1]), Path(argv[2])
    if kind == "beats":
        answer = _beats(wav)
    else:
        answer = _silence_to_n({"crema": _crema, "lv": _lv}[kind](wav), wav)
    out.write_text(json.dumps(answer), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
