"""The 20-song chord test: today's single listen against the new method, scored on hand-checked answers.

Works only on copies in ~/PlayAlongChordTrial, never in work/.
  python scripts/score_chords.py run <song> ...       listens, looks the charts up and decides (slow, once per song)
  python scripts/score_chords.py answers <song> ...   drafts answers from OTHER web sources, to be checked by hand
  python scripts/score_chords.py report [song ...]    scores every song with a checked answer
An answer is answers/<song>.json: {"checked": true, "sections": [{first_line, last_line, chords, loops}], "sources": [...]};
its chords are timed by lining them up to the recording (chord_fit), so a section that does not fit is not scored,
nor is a chord listed in its "unsure"."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lyricvideo.chord_theory import parse_chord_label          # noqa: E402
from lyricvideo.models import ChordEvent                       # noqa: E402

TRIAL = Path.home() / "PlayAlongChordTrial"
WORK = Path.home() / "PlayAlongVideoProduction" / "work"
EDGE = 0.25                 # a change this close to the answer's own is not a mistake: the answer's timing is no finer
_THIRD = {"maj": "maj", "7": "maj", "maj7": "maj", "min": "min", "min7": "min", "dim": "min"}


@dataclass
class Score:
    wrong_seconds: float
    blank_seconds: float
    total_seconds: float


def _same(heard: str, answer: str) -> bool:
    """Same root, and major against minor where both say which (a sus or power chord does not)."""
    a, b = parse_chord_label(heard), parse_chord_label(answer)
    if a is None or b is None or a[0] != b[0]:
        return False
    thirds = {_THIRD[q] for q in (a[1], b[1]) if q in _THIRD}
    return len(thirds) < 2


def score(events: list[ChordEvent], answer: list[ChordEvent]) -> Score:
    wrong = blank = total = 0.0
    for want in answer:
        total += want.duration
        covered = 0.0
        for e in events:
            overlap = min(e.end, want.end) - max(e.start, want.start)
            if overlap <= 0 or parse_chord_label(e.label) is None:
                continue
            covered += overlap
            if not _same(e.label, want.label):
                wrong += overlap
        blank += want.duration - covered
    return Score(wrong, blank, total)


def passes(today: dict[str, Score], new: dict[str, Score]) -> list[str]:
    """Why the new chords may not ship; [] when they may."""
    why = []
    before, after = sum(s.wrong_seconds for s in today.values()), sum(s.wrong_seconds for s in new.values())
    if after > before / 2:
        why.append(f"wrong time is {after:.0f} s, more than half of today's {before:.0f} s")
    blank = sum(s.blank_seconds for s in new.values()) / sum(s.total_seconds for s in new.values())
    if blank > 0.02:
        why.append(f"{100 * blank:.1f}% is without a chord")
    for name, s in new.items():
        old = today[name]
        worse = 100 * ((s.wrong_seconds + s.blank_seconds) / s.total_seconds - (old.wrong_seconds + old.blank_seconds) / old.total_seconds)
        if worse > 1:
            why.append(f"{name} is {worse:.1f} points worse")
    return why


def _client():
    import anthropic
    from dotenv import load_dotenv
    load_dotenv(WORK.parent / ".env")
    return anthropic.Anthropic()


def _inputs(name: str):
    """(trial folder, mix, stem, song) -- the folder holds copies of the small files; audio is only read."""
    from lyricvideo.models import load_song
    from lyricvideo.pipeline import load_redo_inputs
    source, folder = WORK / name, TRIAL / "songs" / name
    folder.mkdir(parents=True, exist_ok=True)
    for small in ("lyrics_timed.json", "song_info.json", "AI_GENERATED.txt"):
        if (source / small).is_file():
            shutil.copy2(source / small, folder / small)
    mix, _title = load_redo_inputs(source)
    return folder, Path(mix), next(source.glob("htdemucs/*/no_vocals.wav")), load_song(folder / "lyrics_timed.json")


def _todays(raw: list, settings) -> list[ChordEvent]:
    """What the app shows today: crema on the music stem, in its five simple qualities."""
    from lyricvideo.detect_chords import _merge_short_events, _simplify_chord_label
    events: list[ChordEvent] = []
    for start, end, text in raw:
        label = _simplify_chord_label(text, settings.include_seventh_chords, False)
        if events and events[-1].label == label:
            events[-1].end = end
        else:
            events.append(ChordEvent(start, end, label))
    return _merge_short_events(events, settings.min_chord_seconds)


def run(names: list[str]) -> None:
    from lyricvideo.accurate_chords import accurate_chord_track
    from lyricvideo.settings import Settings
    client, settings = _client(), Settings.load()
    for i, name in enumerate(names, 1):
        began = time.time()
        print(f"[{i}/{len(names)}] {name}: listening...", flush=True)
        try:
            folder, mix, stem, song = _inputs(name)
            result = accurate_chord_track(folder, mix, stem, song, client, settings)
        except Exception as e:
            print(f"   FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        minutes = (time.time() - began) / 60
        print(f"   done in {minutes:.1f} min, " + ("no result" if result is None else f"confidence {result[1]:.2f}"), flush=True)


def answers(names: list[str]) -> None:
    """Drafts from websites the app did not use. Never overwrites a draft that is there."""
    from dataclasses import asdict
    from urllib.parse import urlparse
    from lyricvideo.published_chords import look_up_charts
    client = _client()
    (TRIAL / "answers").mkdir(exist_ok=True)
    for name in names:
        path = TRIAL / "answers" / f"{name}.json"
        if path.is_file():
            continue
        folder, _mix, _stem, song = _inputs(name)
        info = json.loads((folder / "song_info.json").read_text(encoding="utf-8"))
        try:
            used = json.loads((folder / "published_chords.json").read_text(encoding="utf-8"))["charts"]
        except (OSError, ValueError, KeyError):
            used = []
        avoid = sorted({urlparse(c["source"]).netloc.removeprefix("www.") for c in used} - {""})
        found = look_up_charts(client, info["title"], info.get("artist", ""), [l.text for l in song.lines], avoid_sites=avoid)
        print(name, "avoiding", len(avoid), "sites ->", [c.source for c in found], flush=True)
        if found:
            path.write_text(json.dumps({"checked": False, "sections": [], "drafts": [asdict(c) for c in found]}, indent=1), encoding="utf-8")


def _score_song(name: str):
    """(name, the line to print, None or (today, new, listens only))."""
    import warnings
    warnings.filterwarnings("ignore")
    from lyricvideo.accurate_chords import _heard, _line_times, _stem_level_db
    from lyricvideo.chord_decide import decide
    from lyricvideo.chord_fit import fit_sections, music_chroma, recording_tuning
    from lyricvideo.chord_listen import to_listen
    from lyricvideo.published_chords import PublishedSection
    from lyricvideo.settings import Settings
    settings = Settings.load()
    folder, mix, stem, song = _inputs(name)
    data = json.loads((folder / "chord_evidence.json").read_text(encoding="utf-8"))
    chosen = [ChordEvent(p["start"], p["end"], p["label"]) for p in data["pieces"]]
    raw, grid = _heard(folder, mix, stem)
    old = _todays(raw["crema_stem"], settings)
    level = _stem_level_db(stem)

    def blank(events):
        seconds = sum(e.duration for e in events if e.label == "N" and level(e.start, e.end) > -30)
        return 100 * seconds / (events[-1].end or 1)
    tail = f"{blank(old):10.1f} ->{blank(chosen):5.1f}{data['confidence']:7.2f}  {len(data['charts'])}/{data['charts_found']} charts"
    path = TRIAL / "answers" / f"{name}.json"
    answer = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if not answer.get("checked"):
        return name, f"{name:32}{'no answer':>9}{'':55}{tail}", None
    chroma, fps = music_chroma(stem)
    sections = [PublishedSection(**s) for s in answer["sections"]]
    fitted = fit_sections(chroma, fps, sections, _line_times(song.lines), None, recording_tuning(stem))
    truth = [ChordEvent(e.start + EDGE, e.end - EDGE, e.label) for f in fitted for e in f.events
             if e.duration > 2 * EDGE and e.label not in answer.get("unsure", [])]
    if not truth:
        return name, f"{name:32}{'no fit':>9}", None
    listens = decide({n: to_listen(r, settings.include_seventh_chords) for n, r in raw.items()}, [], grid, chosen[-1].end,
                     settings.min_chord_seconds)
    scores = score(old, truth), score(chosen, truth), score([ChordEvent(d.start, d.end, d.label) for d in listens], truth)

    def pct(s):
        return f"{100 * s.wrong_seconds / s.total_seconds:.1f} / {100 * s.blank_seconds / s.total_seconds:.1f}"
    return name, (f"{name:32}{scores[1].total_seconds:9.0f}{pct(scores[0]):>21}{pct(scores[1]):>20}{pct(scores[2]):>14}{tail}  "
                  f"{len(fitted)}/{len(sections)} sections"), scores


def report(names: list[str]) -> None:
    from concurrent.futures import ProcessPoolExecutor
    names = names or sorted(p.parent.name for p in (TRIAL / "songs").glob("*/chord_evidence.json"))
    print(f"{'song':32}{'answer s':>9}{'today wrong/blank %':>21}{'new wrong/blank %':>20}{'listens only':>14}{'whole-song blank %':>20}{'conf':>6}")
    scored = {}
    with ProcessPoolExecutor(3) as pool:
        for name, line, scores in pool.map(_score_song, names):
            print(line, flush=True)
            if scores:
                scored[name] = scores
    if scored:
        for i, label in enumerate(("today", "new", "listens only")):
            total = sum(s[i].total_seconds for s in scored.values())
            print(f"{label:14} wrong {100 * sum(s[i].wrong_seconds for s in scored.values()) / total:.1f}%  "
                  f"blank {100 * sum(s[i].blank_seconds for s in scored.values()) / total:.1f}%  of {total:.0f} s")
        why = passes({n: s[0] for n, s in scored.items()}, {n: s[1] for n, s in scored.items()})
        print("PASSES" if not why else "DOES NOT PASS: " + "; ".join(why))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("run", "answers", "report"))
    parser.add_argument("songs", nargs="*")
    args = parser.parse_args()
    {"run": lambda: run(args.songs), "answers": lambda: answers(args.songs), "report": lambda: report(args.songs)}[args.what]()
