"""Create a Song (owner, 2026-10-31: "create a song thru the program ... female-male, country, rock, and write a short
sentence of what the song is about.. then have it automatically created").

Claude writes a title, key, tempo, chords and section-tagged lyrics from the owner's sentence; MiniMax Music 2.6 on
Replicate (about $0.15-0.20 a song) sings them in the band's sound. The song gets its own work folder holding the audio
(tagged with title and band), its plain lyrics beside it (fetch_lyrics' sidecar), AI_GENERATED.txt and ai_song.json; the
GUI then runs the normal pipeline on it. Every act is a BAND from the roster (~/PlayAlongVideoProductionArtists/
roster.json): MiniMax cannot repeat a voice, so a band name makes a different singer sound like another member. The band is
the roster's pick for the voice and style (owner: "Auto-pick, can change"), a new name the owner types ("I want to be able
to pick the band name as well"; the GUI asks first when MusicBrainz knows it), or a new name from Claude that MusicBrainz
does not know."""

from __future__ import annotations

import json
import random
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import httpx

from .ai_generated import AI_SONG_FILE, mark_ai_generated
from .key_estimate import parse_key
from .models import atomic_write_text

ROSTER_PATH = Path.home() / "PlayAlongVideoProductionArtists" / "roster.json"
SCHEDULE_FILE = Path.home() / ".playalongvideoproduction" / "scheduled_songs.json"   # today's scheduled songs
MAX_SCHEDULED_FAILURES = 3             # a day's scheduled songs stop after this many failed tries (no endless spend)
MUSIC_MODEL = "minimax/music-2.6"
MUSIC_TIMEOUT_SECONDS = 900.0          # a song took about 150 s (2026-10-30)
MAX_LYRICS_CHARS = 3500                # MiniMax's own limits (Replicate's input schema, 2026-10-31)
MAX_PROMPT_CHARS = 2000
NEW_BAND = "New band (Claude names it)"
VOICES = ("Female", "Male")
# Each style's sound, for a band that has none of its own (a new one Claude names gets its own as well).
STYLES = {
    "Acoustic": "Acoustic guitar-led song, warm and intimate, light percussion.",
    "Folk": "Folk song, strummed and fingerpicked acoustic guitars, soft harmonies.",
    "Soft rock": "Soft rock, clean electric and acoustic guitars, smooth and melodic.",
    "Country": "Country song, acoustic and electric guitars, steel guitar, warm and heartfelt.",
    "Country rock": "Country rock, twangy electric guitars, driving drums, big singalong chorus.",
    "Southern rock": "Southern rock, gritty electric guitars, swaggering groove.",
    "Classic rock": "Classic rock, crunchy electric guitars, steady driving beat.",
    "Hard rock": "Hard rock, crunchy overdriven guitars strumming full chords and power chords, hard-hitting drums.",
    "Blues rock": "Blues rock, gritty electric guitar, shuffle groove.",
    "Pop rock": "Pop rock, bright guitars, catchy hook, upbeat.",
    "Alternative rock": "Alternative rock, layered electric guitars, dynamic verses and big choruses.",
    "80s arena rock": "1980s arena rock, big drums, soaring guitars, anthemic chorus.",
    "Bluegrass": "Bluegrass and Americana: acoustic guitar, banjo, mandolin, fiddle, upright bass.",
    "Indie pop": "Indie pop, jangly guitars, bright and catchy.",
}
_ATTEMPTS = 3
_SECTION = re.compile(r"\[[^\]]*\]")


@dataclass
class SongPlan:
    title: str
    key: str
    bpm: int
    chords: list[str]
    lyrics: str                        # with [Verse]/[Chorus]... tags, as MiniMax takes them


@dataclass
class CreatedSong:
    title: str
    band: str
    work_dir: Path
    audio_path: Path


# ---------------------------------------------------------------- roster

def load_roster(path: Path = ROSTER_PATH) -> dict:
    try:
        roster = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"artists": []}
    if not isinstance(roster, dict) or not isinstance(roster.get("artists"), list):
        raise ValueError(f"{path} is not a band roster (no 'artists' list)")
    return roster


def save_roster(roster: dict, path: Path = ROSTER_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(Path(path), json.dumps(roster, indent=2, ensure_ascii=False) + "\n")


def bands_for(roster: dict, voice: str, style: str) -> list[str]:
    """Roster bands of this style that sing with this voice: a band of this very voice before a mixed-voice one, then active
    before proposed."""
    voice = voice.lower()
    fitting = [a for a in roster["artists"] if a.get("style") == style and a.get("voice") in (voice, "mixed")]
    fitting.sort(key=lambda a: (a.get("voice") != voice, a.get("status") != "active"))
    return [a["name"] for a in fitting]


def band_choices(roster: dict, voice: str, style: str) -> list[str]:
    """The Band dropdown: the fitting bands (the first is the pick), a new band, then every other band."""
    fitting = bands_for(roster, voice, style)
    return fitting + [NEW_BAND] + sorted(a["name"] for a in roster["artists"] if a["name"] not in fitting)


def find_band(roster: dict, name: str) -> dict | None:
    return next((a for a in roster["artists"] if a["name"].lower() == name.lower()), None)


def named_band(name: str, voice: str, style: str) -> dict:
    """A new roster entry for a name the owner typed: the style's sound and the chosen voice."""
    return {
        "name": name, "genre": f"{style} ({voice.lower()} lead)", "style": style, "voice": voice.lower(), "status": "active",
        "kind": "band", "sound": STYLES.get(style, style), "vocal": f"{voice} lead vocal.", "songs": [],
    }


def musicbrainz_has_artist(name: str, http_get=httpx.get, sleep=time.sleep) -> bool:
    """True when MusicBrainz knows an artist by exactly this name (any case). Raises when it cannot be asked: a name is
    never used unchecked."""
    from .identify import HTTP_HEADERS
    last: Exception | None = None
    for attempt in range(3):
        if attempt:
            sleep(2.0)                      # MusicBrainz answers 503 to more than one request a second
        try:
            response = http_get(
                "https://musicbrainz.org/ws/2/artist/", params={"query": f'artist:"{name}"', "fmt": "json", "limit": 25},
                headers=HTTP_HEADERS, timeout=20.0,
            )
            response.raise_for_status()
            return any(a.get("name", "").lower() == name.lower() for a in response.json().get("artists", []))
        except (httpx.HTTPError, ValueError) as e:
            last = e
    raise RuntimeError(f"could not check the band name {name!r} with MusicBrainz: {type(last).__name__}: {last}")


# ---------------------------------------------------------------- Claude

def _ask_json(anthropic_client, prompt: str, max_tokens: int, model: str) -> dict | None:
    response = anthropic_client.messages.create(
        model=model, max_tokens=max_tokens, thinking={"type": "disabled"},
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(getattr(block, "text", "") for block in response.content)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def name_new_band(
    anthropic_client, voice: str, style: str, roster: dict, *, is_taken: Callable[[str], bool] = musicbrainz_has_artist,
    model: str = "claude-sonnet-5",
) -> dict:
    """A new roster entry for this voice and style, named by Claude: the first suggestion that is neither on the roster
    nor a real act MusicBrainz knows."""
    known = ", ".join(a["name"] for a in roster["artists"]) or "none"
    prompt = (
        f"Invent a name for a new {style} band with a {voice.lower()} lead singer. It must be a BAND name (not a person's "
        "name), easy to say, and must not be the name of any real band or artist. Our bands already are: "
        f"{known}.\n\nAlso describe the band's sound (instruments, feel; one or two sentences, with guitar chords a "
        "guitarist can play along with) and its lead vocal (one sentence).\n\n"
        'Reply with ONLY JSON: {"names": [8 suggestions, best first], "sound": "...", "vocal": "..."}'
    )
    for _attempt in range(_ATTEMPTS):
        data = _ask_json(anthropic_client, prompt, 600, model)
        names = data.get("names") if data else None
        if not isinstance(names, list):
            continue
        for name in names:
            name = str(name).strip().strip('"')
            if name and find_band(roster, name) is None and not is_taken(name):
                return {
                    "name": name, "genre": f"{style} ({voice.lower()} lead)", "style": style, "voice": voice.lower(),
                    "status": "active", "kind": "band",
                    "sound": str(data.get("sound") or STYLES.get(style, style)).strip(),
                    "vocal": str(data.get("vocal") or f"{voice} lead vocal.").strip(),
                    "songs": [],
                }
    raise RuntimeError(f"Claude suggested no free band name for a {voice.lower()} {style} band; try again.")


def sung_lines(tagged_lyrics: str) -> list[str]:
    """The lyric lines without the section tags: the sidecar the lyrics check and the video use."""
    return [line.strip() for line in tagged_lyrics.splitlines() if line.strip() and not _SECTION.fullmatch(line.strip())]


def section_line_ranges(tagged_lyrics: str) -> list[tuple[int, int]]:
    """(first, end) indexes into sung_lines() -- end exclusive -- of each tagged section that has sung lines, in order;
    lines before the first tag are a section too. MiniMax sometimes sings a section again (lyric_audio_match.
    add_sung_repeats copies whole sections, never part of one)."""
    ranges: list[tuple[int, int]] = []
    start = count = 0
    for raw in tagged_lyrics.splitlines():
        line = raw.strip()
        if _SECTION.fullmatch(line):
            if count > start:
                ranges.append((start, count))
            start = count
        elif line:
            count += 1
    if count > start:
        ranges.append((start, count))
    return ranges


def _plan_problem(data: dict | None) -> str:
    if not data:
        return "no JSON"
    if not str(data.get("title") or "").strip():
        return "no title"
    if parse_key(str(data.get("key") or "")) is None:
        return f"not a key: {data.get('key')!r}"
    if not isinstance(data.get("bpm"), (int, float)) or not 60 <= data["bpm"] <= 200:
        return f"tempo {data.get('bpm')!r}"
    if not isinstance(data.get("chords"), list) or not data["chords"]:
        return "no chords"
    lyrics = str(data.get("lyrics") or "")
    if len(lyrics) > MAX_LYRICS_CHARS:
        return f"lyrics {len(lyrics)} characters long"
    if len(sung_lines(lyrics)) < 8:
        return "too few lyric lines"
    return ""


# What a scheduled song is about is drawn from here, not left to Claude (owner, 2026-12-28: "the theme of the songs are a lot
# alike .. need to change it with something brand new"): asked only for something "everyday and relatable", it gave 91 of 96
# songs as one lonely person doing a chore, often with a dead relative's things, "realizing" a gentle lesson.
THEMES = (
    "falling for someone at first sight", "a couple who can't stop laughing together", "flirting that goes hilariously wrong",
    "being madly in love after many years", "a jealous lover who knows they are being ridiculous", "a cheater getting caught",
    "wanting someone you can never have", "a lover who is pure trouble, and going back anyway", "a goodbye with no regrets at all",
    "sweet revenge", "a con artist or card sharp at work", "a bank robbery or a getaway", "an outlaw's last night of freedom",
    "a deal with the devil", "a ghost or haunted house story", "a curse, a fortune teller or bad luck", "a wild party that gets out of hand",
    "Saturday night dancing", "a town character everybody tells stories about", "a legend of the sea, sailors or a shipwreck",
    "a storm, a flood or a wildfire coming", "outer space, the moon or a visitor from the stars", "the end of the world, sung with a grin",
    "a dream so strange it won't let go", "time travel, or meeting your younger self", "a rebel standing up to a crooked boss",
    "anger at greed and lies in high places", "a soldier or sailor writing to a sweetheart", "winning big, or losing it all, on one bet",
    "a boxer, racer or ball player's biggest night", "fame, money and what they do to a person", "an island, a beach and nowhere to be",
    "summer when you were seventeen", "an animal with more sense than its owner", "a big city at two in the morning",
    "an insomniac's racing mind", "a secret somebody is dying to tell", "a friendship between two complete opposites",
    "pure joy for no reason", "a stubborn feud between neighbors or brothers",
)
TELLINGS = (
    "sung straight to one person ('you')", "a story with a beginning, a twist and an ending", "a boast, with a wink",
    "a warning to a friend", "a playful argument between two people", "a confession", "a celebration everyone can shout along to",
    "a plea that gets more desperate each verse", "a string of vivid pictures and feelings, no story", "funny and a little sarcastic",
)
THEMES_USED_FILE = Path.home() / ".playalongvideoproduction" / "song_themes.json"


def next_theme(rng=random, path: Path | None = None) -> str:
    """A subject not used by a scheduled song until most of the others have been."""
    path = Path(path or THEMES_USED_FILE)
    try:
        used = [t for t in json.loads(path.read_text(encoding="utf-8")) if t in THEMES]
    except (OSError, ValueError, TypeError):
        used = []
    used = used[-(len(THEMES) - 8):]
    theme = rng.choice([t for t in THEMES if t not in used])
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps([*used, theme]))
    return theme


def write_about(
    anthropic_client, voice: str, style: str, recent: list[str], model: str = "claude-sonnet-5", *, theme: str = "", telling: str = "",
) -> str:
    """One sentence about a new song (a scheduled song has no owner's sentence) on `theme`, told as `telling`."""
    used = "\n".join(f"- {a}" for a in recent[-20:]) or "- (none yet)"
    prompt = (
        f"Give the idea for a new original {style} song with a {voice.lower()} lead singer, in one sentence.\n"
        f"Its subject: {theme or 'your choice'}.\nHow it is told: {telling or 'your choice'}.\n"
        "Make it surprising but simple enough to follow in a three-minute song, under 35 words: who is in it and what happens, "
        "not what anyone learns from it. Not cruel or grim: nobody is drugged, poisoned or killed for fun. Cards and betting "
        "only when that is the subject.\n"
        f"Never about a real person, place name or brand. These earlier songs are all far too alike; share nothing with them -- "
        f"not their people, places, objects, mood or sentence pattern:\n{used}\n\n"
        'Reply with ONLY JSON: {"about": "..."}'
    )
    for _attempt in range(_ATTEMPTS):
        data = _ask_json(anthropic_client, prompt, 300, model)
        about = str((data or {}).get("about") or "").strip()
        if about and len(about) <= 400:
            return about
    raise RuntimeError("Claude did not suggest what the song is about; try again.")


def allowed_styles(setting: str) -> list[str]:
    """The STYLES a new AI song may use: Settings.ai_song_styles, comma-separated, any case (owner, 2026-12-11: "way too
    many songs that are country . i want only rock, soft rock, blues rock ... till i change it again"). Blank -- or
    nothing usable in it -- means every style; a name that is not a style is skipped, and said."""
    by_name = {name.lower(): name for name in STYLES}
    chosen: list[str] = []
    for part in (setting or "").split(","):
        name = part.strip()
        if not name:
            continue
        style = by_name.get(name.lower())
        if style is None:
            print(f"AI song styles: '{name}' is not one of the styles ({', '.join(STYLES)}); skipped.")
        elif style not in chosen:
            chosen.append(style)
    return chosen or list(STYLES)


def plan_scheduled_song(anthropic_client, roster: dict, rng=random, styles: list[str] | None = None) -> tuple[str, str, str, str]:
    """(voice, style, band, about) for a scheduled song (owner, 2026-10-31: random, "we want to add new bands as well"):
    a random style (of `styles`, allowed_styles' answer; None = every style) and voice, then one of its roster bands or a
    new band, each equally likely -- so a style with no band gets one, and new bands come less often as it fills up."""
    style, voice = rng.choice(list(styles or STYLES)), rng.choice(VOICES)
    band = rng.choice(bands_for(roster, voice, style) + [NEW_BAND])
    recent = [s.get("about", "") for a in roster["artists"] for s in a.get("songs", []) if s.get("about")]
    return voice, style, band, write_about(anthropic_client, voice, style, recent, theme=next_theme(rng), telling=rng.choice(TELLINGS))


def _schedule_state(path: Path, today: str) -> dict:
    try:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    if not isinstance(state, dict) or state.get("date") != today:
        state = {"date": today, "made": 0, "failed": 0}
    return state


def scheduled_song_due(per_day: int, today: str | None = None, path: Path | None = None) -> bool:
    """True while today has made fewer than `per_day` scheduled songs and has not failed MAX_SCHEDULED_FAILURES times."""
    if per_day <= 0:
        return False
    state = _schedule_state(path or SCHEDULE_FILE, today or datetime.now().date().isoformat())
    return state.get("made", 0) < per_day and state.get("failed", 0) < MAX_SCHEDULED_FAILURES


def record_scheduled_song(made: bool, today: str | None = None, path: Path | None = None) -> None:
    path = Path(path or SCHEDULE_FILE)
    state = _schedule_state(path, today or datetime.now().date().isoformat())
    state["made" if made else "failed"] = state.get("made" if made else "failed", 0) + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(state))


def title_key(title: str) -> str:
    """A title as it is compared for being already used: case, punctuation, a leading "The" and a plural 's' do not count
    (owner, 2026-12-11: scheduled songs "Same Old Light" and "Same Old Lights" -- "one of them needs a name change")."""
    words = re.findall(r"[a-z0-9]+", title.lower())
    if words[:1] == ["the"] and len(words) > 1:
        words = words[1:]
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words)


def taken_titles(work_root: Path, roster: dict) -> list[str]:
    """Every title a new song must not repeat: the roster's songs and every song folder's song_info.json title."""
    titles = {str(s.get("title") or "").strip() for a in roster.get("artists", []) for s in a.get("songs", [])}
    for info in Path(work_root).glob("*/song_info.json"):
        try:
            titles.add(str(json.loads(info.read_text(encoding="utf-8")).get("title") or "").strip())
        except (OSError, ValueError, AttributeError):
            continue
    return sorted(t for t in titles if t)


def write_song(
    anthropic_client, voice: str, style: str, about: str, band: dict, model: str = "claude-sonnet-5", *,
    taken: list[str] | tuple[str, ...] = (),
) -> SongPlan:
    """`taken` (taken_titles): titles already used; a plan whose title is one of them, by title_key, is asked again."""
    taken_keys = {title_key(t) for t in taken}
    avoid = f"- The title must not be any of these, or nearly one of them: {'; '.join(taken)}.\n" if taken else ""
    prompt = (
        f"Write an original {style} song for the band {band['name']}, sung by a {voice.lower()} lead singer.\n"
        f"What it is about: {about.strip()}\n\n"
        "Rules:\n"
        # Never "chords a guitarist can play along with" here (2026-11-05): with those words Claude wrote the chords as
        # lyric lines under [Intro]/[Solo] in 18 of 36 test replies (0 of 54 without), and MiniMax sang them.
        "- A fresh title, and a key, tempo and 3-5 chords (a common guitar key).\n"
        f"{avoid}"
        "- Lyrics with section tags on their own lines: [Intro], [Verse], [Pre Chorus], [Chorus], [Bridge], [Interlude], "
        "[Solo], [Outro]. Shape: Intro, Verse, Chorus, Verse, Chorus, Bridge, Chorus, Outro (a Pre Chorus is fine). An "
        "instrumental section is just its tag. About 3 minutes long.\n"
        "- Tell it with pictures that belong to this story alone, and let the ending be a moment, not a lesson. Leave out the "
        "stock ones (porch lights, gravel, headlights, neon, whiskey, dust, old trucks, shaking hands) unless the story is about them.\n"
        "- Short lines (at most 9 words), plain words that are easy to sing and to understand.\n"
        "- Write every repeat out in full: never '(x2)', 'Repeat chorus' or lines in parentheses (no backing vocals).\n"
        f"- Under 2,500 characters in all. Never name a real artist, song or brand, never copy real lyrics.\n\n"
        'Reply with ONLY JSON: {"title": "...", "key": "E minor", "bpm": 120, "chords": ["Em", "C", "G", "D"], '
        '"lyrics": "[Intro]\\n\\n[Verse]\\n..."}'
    )
    problem = ""
    for _attempt in range(_ATTEMPTS):
        data = _ask_json(anthropic_client, prompt, 3000, model)
        problem = _plan_problem(data)
        if not problem and title_key(str(data["title"])) in taken_keys:
            problem = f"the title '{str(data['title']).strip()}' is already used"
        if not problem:
            return SongPlan(
                title=str(data["title"]).strip().strip('"'), key=str(data["key"]).strip(), bpm=int(round(data["bpm"])),
                chords=[str(c).strip() for c in data["chords"]], lyrics=str(data["lyrics"]).strip(),
            )
    raise RuntimeError(f"Claude's song did not come back usable ({problem}); try again.")


def music_prompt(voice: str, style: str, band: dict, plan: SongPlan) -> str:
    """MiniMax's style prompt: the band's own vocal and sound, the plan's tempo, key and chords."""
    band_voice = band.get("voice", "")
    if band_voice == voice.lower():
        vocal = band.get("vocal") or f"{voice} lead vocal."
    elif band_voice == "mixed":
        vocal = f"{band.get('vocal', '')} {voice} lead.".strip()
    else:
        vocal = f"{voice} lead vocal."                 # the owner chose a band of the other voice for this song
    sound = band.get("sound") or STYLES.get(style, style)
    prompt = (
        f"{style} song by a {voice.lower()}-fronted band. {vocal} {sound} Tempo around {plan.bpm} BPM, key of {plan.key}, "
        f"simple chord progression ({', '.join(plan.chords)}) that a guitarist can play along with. Every sung word easy "
        "to understand."
    )
    return prompt[:MAX_PROMPT_CHARS]


# ---------------------------------------------------------------- music

def generate_music(prompt: str, tagged_lyrics: str, out_path: Path, replicate_token: str, http_client=httpx) -> Path:
    from .imagery import _atomic_write_bytes, _create_prediction, _download_output, _poll_prediction
    data = _create_prediction(http_client, replicate_token, MUSIC_MODEL, prompt, inputs={
        "prompt": prompt, "lyrics": tagged_lyrics, "audio_format": "mp3", "sample_rate": 44100, "bitrate": 256000,
    })
    urls = data.get("urls") or {}
    status, output = _poll_prediction(
        http_client, replicate_token, urls["get"], data["status"], data.get("output"), urls.get("cancel"),
        timeout_seconds=MUSIC_TIMEOUT_SECONDS,
    )
    if status != "succeeded":
        raise RuntimeError(f"MiniMax could not make the song (Replicate status {status!r}).")
    url = output[0] if isinstance(output, list) else output
    _atomic_write_bytes(out_path, _download_output(http_client, str(url), what="song"))
    return out_path


def _tag_audio(path: Path, title: str, band: str) -> None:
    from mutagen.easyid3 import EasyID3
    from mutagen.id3 import ID3NoHeaderError
    from mutagen.mp3 import MP3
    try:
        tags = EasyID3(path)
    except ID3NoHeaderError:
        audio = MP3(path)
        audio.add_tags()
        audio.save()
        tags = EasyID3(path)
    tags["title"] = title
    tags["artist"] = band
    tags.save()


def new_song_folder(work_root: Path, title: str) -> Path:
    from .pipeline import slugify
    base = slugify(title)
    folder, n = Path(work_root) / base, 2
    while folder.exists():
        folder, n = Path(work_root) / f"{base}-{n}", n + 1
    return folder


def plan_song(work_root: Path, voice: str, style: str, about: str, band_name: str, anthropic_client, *, roster_path: Path = ROSTER_PATH,
              is_taken: Callable[[str], bool] = musicbrainz_has_artist, also_taken=()) -> tuple[dict, dict, SongPlan]:
    """(the roster with the song's band in it, the band, the written song). Nothing is made or saved yet."""
    if not about.strip():
        raise ValueError("Say in a sentence what the song is about.")
    band_name = band_name.strip()
    if not band_name:
        raise ValueError("Pick a band or type a band name.")
    roster = load_roster(roster_path)
    band = None if band_name == NEW_BAND else find_band(roster, band_name)
    if band is None:
        if band_name == NEW_BAND:
            band = name_new_band(anthropic_client, voice, style, roster, is_taken=is_taken)
        else:
            band = named_band(band_name, voice, style)
        roster["artists"].append(band)
        print(f"New band: {band['name']} ({band['genre']}).")
    print(f"Writing the song for {band['name']}...")
    plan = write_song(anthropic_client, voice, style, about, band, taken=[*taken_titles(work_root, roster), *also_taken])
    return roster, band, plan


def create_song(
    work_root: Path, voice: str, style: str, about: str, band_name: str, anthropic_client, replicate_token: str, *,
    roster_path: Path = ROSTER_PATH, is_taken: Callable[[str], bool] = musicbrainz_has_artist, http_client=httpx,
    scheduled: bool = False,
) -> CreatedSong:
    """Writes and makes the song into a new work folder (nothing rendered yet). The folder is removed again if the song
    could not be made. The roster records the band (a new one is added) and the song."""
    if not replicate_token:
        raise RuntimeError("REPLICATE_API_TOKEN is not set -- add it to the .env file at the repo root.")
    roster, band, plan = plan_song(work_root, voice, style, about, band_name, anthropic_client, roster_path=roster_path, is_taken=is_taken)
    prompt = music_prompt(voice, style, band, plan)
    print(f'"{plan.title}" -- {plan.key}, {plan.bpm} BPM, chords {", ".join(plan.chords)}.')

    work_dir = new_song_folder(work_root, plan.title)
    work_dir.mkdir(parents=True)
    try:
        # The record comes first: from now on the song waits for the owner to watch it (ai_generated.created_song).
        record = {
            "title": plan.title, "band": band["name"], "voice": voice, "style": style, "about": about.strip(),
            "key": plan.key, "bpm": plan.bpm, "chords": plan.chords, "prompt": prompt, "lyrics": plan.lyrics,
            "generator": f"{MUSIC_MODEL} (Replicate)", "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "scheduled": scheduled,
        }
        atomic_write_text(work_dir / AI_SONG_FILE, json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        mark_ai_generated(
            work_dir, f"Original AI song by {band['name']}: music and vocals made with MiniMax Music 2.6 (Replicate), "
            "lyrics written by Claude.",
        )
        file_stem = re.sub(r'[<>:"/\\|?*]', "", plan.title).strip() or work_dir.name
        audio_path = work_dir / f"{file_stem}.mp3"
        audio_path.with_suffix(".txt").write_text("\n".join(sung_lines(plan.lyrics)) + "\n", encoding="utf-8")
        print("MiniMax is making the song (about 2-3 minutes)...")
        generate_music(prompt, plan.lyrics, audio_path, replicate_token, http_client=http_client)
        _tag_audio(audio_path, plan.title, band["name"])
    except BaseException:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    band["status"] = "active"
    band.setdefault("songs", []).append({
        "title": plan.title, "work_dir": f"work/{work_dir.name}", "about": about.strip(), "prompt": prompt,
        "generator": f"{MUSIC_MODEL} (Replicate)", "created": record["created"], "scheduled": scheduled,
    })
    save_roster(roster, roster_path)
    print(f"Song made: {audio_path}")
    return CreatedSong(title=plan.title, band=band["name"], work_dir=work_dir, audio_path=audio_path)
