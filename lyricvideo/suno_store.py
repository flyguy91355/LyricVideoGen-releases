"""The owner's Suno songs before they become videos (2027-01-01: "use that 20 a month and store away for later what we dont use").

~/PlayAlongVideoProductionSuno/<song>/ goes through three states: "pick" (Suno made two versions, the owner listens and keeps one),
"stored" (the kept one is split, downloaded and saved whole, suno_song.py) and, when its turn comes, the folder moves into work/ and
the pipeline makes its video. Pictures are bought only then."""
from __future__ import annotations

import json
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import suno, suno_song
from .ai_generated import AI_SONG_FILE, mark_ai_generated
from .models import atomic_write_text
from .song_maker import ROSTER_PATH, STYLES, CreatedSong, SongPlan, new_song_folder, plan_song, save_roster, sung_lines

STORE = Path.home() / "PlayAlongVideoProductionSuno"
PICK, STORED, FREE = "pick", "stored", "free"
MAX_STYLE_CHARS = 1000


@dataclass
class StoredSong:
    folder: Path
    title: str
    band: str
    state: str
    versions: list[str]                # Suno's ids of the versions to choose from
    kept: str = ""

    def listen_url(self, version: int) -> str:
        return f"https://suno.com/song/{self.versions[version]}"


def suno_style(voice: str, style: str, band: dict, plan: SongPlan) -> str:
    """What Suno is told of the sound; what the videos depend on comes first, since Suno reads only so much."""
    vocal = band.get("vocal", "") if band.get("voice") in (voice.lower(), "mixed") else ""
    return (f"{style}, {voice.lower()} lead vocal, every word easy to understand. {plan.bpm} BPM, {plan.key}, chords {', '.join(plan.chords)}. "
            f"Guitar clear and up front. {vocal} {band.get('sound') or STYLES.get(style, '')}").strip()[:MAX_STYLE_CHARS]


def _record(folder: Path) -> dict:
    return json.loads((folder / AI_SONG_FILE).read_text(encoding="utf-8"))


def _save(folder: Path, record: dict) -> None:
    atomic_write_text(folder / AI_SONG_FILE, json.dumps(record, indent=2, ensure_ascii=False) + "\n")


def list_songs(store: Path | None = None) -> list[StoredSong]:
    """Oldest first; a folder that can't be read is left out."""
    found = []
    for path in Path(store or STORE).glob(f"*/{AI_SONG_FILE}"):
        try:
            r = _record(path.parent)
            s = r["suno"]
            found.append((str(r.get("created", "")), StoredSong(path.parent, r["title"], r["band"], s["state"], list(s.get("versions") or []), s.get("kept", ""))))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return [song for _made, song in sorted(found, key=lambda x: (x[0], x[1].folder.name))]


def free_songs(work_root: Path) -> list[StoredSong]:
    """Songs in work/ that were made on Suno's free plan: tests only, until a new version of them is made on the paid one."""
    found = []
    for path in sorted(Path(work_root).glob(f"*/{suno_song.FOLDER}/{suno_song.INFO}")):
        folder = path.parent.parent
        theirs = suno_song.info(folder)
        if theirs.get("free_plan"):
            try:
                r = _record(folder)
                found.append(StoredSong(folder, r["title"], r["band"], FREE, [theirs["id"]], theirs["id"]))
            except (OSError, ValueError, KeyError):
                continue
    return found


def _make(folder: Path, record: dict) -> StoredSong:
    """Starts the song in Suno and waits for both versions. It is on disk, with its key, before Suno is asked: whatever goes wrong, it
    stays in the list and finish_making asks again under the same key, which Suno does not charge twice."""
    folder.mkdir(parents=True)
    _save(folder, record)
    return _start(folder, record)


def _start(folder: Path, record: dict) -> StoredSong:
    title, lyrics, style, key = record["title"], record["lyrics"], record["prompt"], record["suno"]["key"]
    if not record["suno"]["versions"]:
        source = record.get("remake_of")
        record["suno"]["versions"] = (suno.make_cover(source, title, style, lyrics, key) if source else
                                      suno.make_song(title, style, lyrics, record["voice"], key))
        _save(folder, record)
    print("Suno is making two versions (a minute or two)...")
    suno.wait_for(record["suno"]["versions"])
    return StoredSong(folder, record["title"], record["band"], PICK, record["suno"]["versions"])


def finish_making(song: StoredSong) -> StoredSong:
    """A song whose making was cut off (no versions yet)."""
    return _start(song.folder, _record(song.folder))


def _new_record(title: str, band: str, lyrics: str, prompt: str, **more) -> dict:
    return {"title": title, "band": band, "lyrics": lyrics, "prompt": prompt, "generator": f"Suno {suno.MODEL}",
            "created": datetime.now().astimezone().isoformat(timespec="seconds"), **more,
            "suno": {"state": PICK, "key": f"playalong-{uuid.uuid4()}", "versions": []}}


def create_song(work_root: Path, voice: str, style: str, about: str, band_name: str, anthropic_client, *, store: Path | None = None,
                roster_path: Path = ROSTER_PATH, **planning) -> StoredSong:
    """Claude writes the song, Suno makes two versions of it (song credits; no download)."""
    account = suno.account()                                     # before anything is written or spent
    if not account.paid:
        raise suno.SunoUnavailable("Your Suno plan is the free one: its songs may not earn money, so none are made here")
    if account.credits < suno.SONG_CREDITS:
        raise suno.SunoUnavailable(f"Only {account.credits} Suno credits are left until {account.renews_on}")
    store = Path(store or STORE)
    roster, band, plan = plan_song(work_root, voice, style, about, band_name, anthropic_client, roster_path=roster_path,
                                   also_taken=[s.title for s in list_songs(store)], **planning)
    prompt = suno_style(voice, style, band, plan)
    print(f'"{plan.title}" -- {plan.key}, {plan.bpm} BPM, chords {", ".join(plan.chords)}.')
    record = _new_record(plan.title, band["name"], plan.lyrics, prompt, voice=voice, style=style, about=about.strip(), key=plan.key,
                         bpm=plan.bpm, chords=plan.chords)
    song = _make(new_song_folder(store, plan.title), record)
    band["status"] = "active"
    band.setdefault("songs", []).append({"title": plan.title, "about": about.strip(), "prompt": prompt, "generator": record["generator"],
                                         "created": record["created"]})
    save_roster(roster, roster_path)
    return song


def remake(song_dir: Path, store: Path | None = None) -> StoredSong:
    """A close new version of one of the owner's Suno songs, made on the paid plan: a song first made on the free plan may then earn
    money once it is downloaded with a paid download (help.suno.com, Remix FAQ)."""
    if not suno.account().paid:
        raise suno.SunoUnavailable("A new version has to be made on a paid Suno plan")
    old, theirs = _record(Path(song_dir)), suno_song.info(song_dir)
    about = (theirs.get("clip") or {}).get("metadata") or {}
    lyrics, prompt = about.get("lyrics") or old["lyrics"], about.get("style") or old.get("prompt", "")
    more = {k: old[k] for k in ("voice", "style", "about", "key") if k in old}
    record = _new_record(old["title"], old["band"], lyrics, prompt, remake_of=theirs["id"], **more)
    return _make(new_song_folder(Path(store or STORE), old["title"]), record)


def keep(song: StoredSong, version: int) -> StoredSong:
    """Splits, downloads and saves the version the owner picked (split credits and one download). Taken up again where it stopped."""
    record = _record(song.folder)
    clip_id = record["suno"]["versions"][version]
    if record["suno"].get("kept") not in (None, "", clip_id):
        raise ValueError("The other version was already kept")
    record["suno"]["kept"] = clip_id
    _save(song.folder, record)
    suno_song.fetch_song(clip_id, song.folder, spend=True)
    stem = re.sub(r'[<>:"/\\|?*]', "", record["title"]).strip() or song.folder.name
    audio = suno_song.write_audio(song.folder, song.folder / f"{stem}.mp3", record["title"], record["band"])
    sung = ((suno_song.info(song.folder).get("clip") or {}).get("metadata") or {}).get("lyrics") or record["lyrics"]
    audio.with_suffix(".txt").write_text("\n".join(sung_lines(sung)) + "\n", encoding="utf-8")
    mark_ai_generated(song.folder, f"Original AI song by {record['band']}: music and vocals made with Suno, lyrics written by Claude.")
    record["suno"]["state"] = STORED
    _save(song.folder, record)
    return StoredSong(song.folder, record["title"], record["band"], STORED, record["suno"]["versions"], clip_id)


def take_for_video(song: StoredSong, work_root: Path) -> CreatedSong:
    """Moves a stored song into work/, where the pipeline makes its video."""
    if song.state != STORED:
        raise ValueError("Keep one of its two versions first")
    folder = new_song_folder(Path(work_root), song.title)
    shutil.move(str(song.folder), str(folder))
    audio = next(p for p in sorted(folder.glob("*.mp3")))
    return CreatedSong(title=song.title, band=song.band, work_dir=folder, audio_path=audio)
