"""Amazon gear links in video descriptions, matched to each song (owner, 2026-12-12: "Match each song"; design
docs/superpowers/specs/2026-12-12-gear-links-design.md).

The owner keeps one list (GEAR_LINKS_FILE) of products he'd stand behind, each made with his Associates tag. A video
shows up to MAX_LINKS of them: an EASY CHORDS video the capo first, then products for the instrument that carries the
song, a harmonica when it has one, then everyday gear -- each pick the product in its group shown on the FEWEST videos
so far, so every product gets shown about equally. A video's picks are saved in its own folder (PICKED_FILE) and kept
for good; a product taken off the list is replaced on the next description update. No list, no block."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .models import VERSION_DIRS, atomic_write_text

CREDENTIALS_DIR = Path.home() / ".playalongvideoproduction"
GEAR_LINKS_FILE = CREDENTIALS_DIR / "gear_links.json"
PICKED_FILE = "gear_links_picked.json"
GEAR_HEADER = "🎸 Gear for playing along, picked for this song"      # also how split_gear_block finds the paragraph
# Owner, 2026-12-12: say why the links are there. The commission is stated plainly (FTC) and Amazon's required sentence
# is kept word for word; nothing implies Amazon endorses the channel or claims a price (Associates policies).
GEAR_INTRO = (
    "This channel doesn't earn anything from YouTube ads, so it runs on support from viewers like you. If you need any "
    "of this gear, buying it through these links costs you nothing extra, and the small commission I earn helps keep "
    "new play-alongs coming. As an Amazon Associate I earn from qualifying purchases."
)
GROUPS = ("capo", "acoustic", "electric", "keys", "harmonica", "everyone", "music_trial")
INSTRUMENT_GROUPS = ("acoustic", "electric", "keys")
MAX_LINKS = 5
_INSTRUMENT_SLOTS = 2
_AMAZON_HOSTS = ("www.amazon.com", "amazon.com")
_ORDER = ("capo", *INSTRUMENT_GROUPS, "harmonica", "everyone")


@dataclass(frozen=True)
class GearLink:
    group: str
    label: str
    url: str
    kind: str = ""      # e.g. "tuner": one video gets one of each kind before any kind repeats

    @property
    def kind_key(self) -> str:
        """The list's own kind, else the label's name before any '(' ("Picks (Dunlop Tortex)" -> "picks")."""
        return (self.kind.strip() or self.label.split("(")[0].strip()).lower()


def _warn(message: str) -> None:
    print(f"Gear links: {message}", file=sys.stderr)


def _usable_url(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.netloc.lower() in _AMAZON_HOSTS and bool(parse_qs(parts.query).get("tag"))


def load_gear_links(path: Path | None = None) -> list[GearLink]:
    """The owner's list. A missing file is no links (the feature is off); an unreadable file or a bad entry (unknown
    group, no label, not an amazon.com link carrying his tag=) is skipped with a warning, never an error."""
    path = Path(path) if path is not None else GEAR_LINKS_FILE
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        _warn(f"{path} could not be read ({type(e).__name__}); no gear links are used.")
        return []
    entries = data.get("links") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        _warn(f"{path} has no list of links; no gear links are used.")
        return []
    links: list[GearLink] = []
    for entry in entries:
        if not isinstance(entry, dict):
            _warn(f"skipped an entry that is not a link: {entry!r}")
            continue
        group, label, url = (str(entry.get(k) or "").strip() for k in ("group", "label", "url"))
        if group not in GROUPS or not label or not _usable_url(url) or any(c in label + url for c in "<>"):
            # YouTube refuses a description with '<' or '>' in it: one such label would fail every upload.
            _warn(f"skipped {entry!r} (needs a known group, a label without < or >, and an amazon.com link with tag=)")
            continue
        links.append(GearLink(group, label, url, str(entry.get("kind") or "").strip()))
    return links


def _read_picked(path: Path) -> list[str]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(u) for u in data if isinstance(u, str)] if isinstance(data, list) else []


def usage_counts(work_root: Path) -> Counter:
    """url -> how many videos (song folders and their EASY CHORDS versions) show that product now."""
    counts: Counter = Counter()
    root = Path(work_root)
    for path in (*root.glob(f"*/{PICKED_FILE}"), *(p for name in VERSION_DIRS for p in root.glob(f"*/{name}/{PICKED_FILE}"))):
        counts.update(_read_picked(path))
    return counts


def pick_links(
    links: list[GearLink], *, instrument: str | None, harmonica: bool, easy: bool, usage: Counter,
    keep: list[GearLink] | tuple[GearLink, ...] = (),
) -> list[GearLink]:
    """Up to MAX_LINKS products for one video, `keep` (its earlier picks still on the list) first in each group.
    Quotas: the capo when `easy`, two for `instrument`, a harmonica when `harmonica`, everyday gear for the rest; a
    group short of products leaves its slots to everyday gear. Within a group a kind the video doesn't have yet wins
    (a live dry run gave one video four tuners), then the least-shown product, ties to the list's order. Never the
    music-trial line (gear_block adds that)."""
    usage = Counter(usage)
    chosen: dict[str, list[GearLink]] = {group: [] for group in _ORDER}
    for link in keep:
        if link.group in chosen:
            chosen[link.group].append(link)
    taken = {link.url for link in keep}
    kinds = {link.kind_key for link in keep}

    def take(group: str, count: int) -> None:
        for _ in range(max(count, 0)):      # one at a time: each pick changes which kinds the video already has
            candidates = [(link.kind_key in kinds, usage[link.url], index, link) for index, link in enumerate(links)
                          if link.group == group and link.url not in taken]
            if not candidates:
                return
            link = min(candidates, key=lambda c: c[:3])[3]
            chosen[group].append(link)
            taken.add(link.url)
            kinds.add(link.kind_key)
            usage[link.url] += 1

    if easy:
        take("capo", 1 - len(chosen["capo"]))
    if instrument in INSTRUMENT_GROUPS:
        take(instrument, _INSTRUMENT_SLOTS - len(chosen[instrument]))
    if harmonica:
        take("harmonica", 1 - len(chosen["harmonica"]))
    take("everyone", MAX_LINKS - sum(len(v) for v in chosen.values()))
    return [link for group in _ORDER for link in chosen[group]][:MAX_LINKS]


def gear_block(picks: list[GearLink], trial: GearLink | None, capo_fret: int | None) -> str:
    """The description paragraph: the header, the why-and-disclosure line (GEAR_INTRO), one 'Label: link' line per
    product (an EASY CHORDS video's capo says which fret), then the music-trial line. "" when there is nothing to show."""
    lines = []
    for link in picks:
        label = f"Capo (this version uses one, on fret {capo_fret})" if link.group == "capo" and capo_fret else link.label
        lines.append(f"{label}: {link.url}")
    if trial is not None:
        lines.append(f"{trial.label}: {trial.url}")
    return "\n".join([GEAR_HEADER, GEAR_INTRO, *lines]) if lines else ""


def split_gear_block(text: str) -> tuple[str, str]:
    """(the gear paragraph, the text without it). ("", text) when it has none."""
    paragraphs = (text or "").split("\n\n")
    for index, paragraph in enumerate(paragraphs):
        if paragraph.strip().startswith(GEAR_HEADER):
            rest = paragraphs[:index] + paragraphs[index + 1:]
            return paragraph.strip(), "\n\n".join(rest)
    return "", text


def _read_info(song_dir: Path) -> dict | None:
    try:
        data = json.loads((Path(song_dir) / "song_info.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _style_hint(song_dir: Path) -> str:
    """How one of our own AI songs was made (ai_song.json's music prompt, else its style); "" for any other song."""
    from .ai_generated import AI_SONG_FILE

    try:
        data = json.loads((Path(song_dir) / AI_SONG_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return str(data.get("prompt") or data.get("style") or "") if isinstance(data, dict) else ""


def song_instrument(song_dir: Path, anthropic_client, *, save: bool = True) -> tuple[str | None, bool]:
    """(gear group, has a harmonica) for the song in `song_dir`: cached in its song_info.json ("gear_group",
    "harmonica"), else asked of Claude once and cached (when `save`, and only into a song_info.json that reads cleanly
    and has a title, merged into a fresh read, atomically). (None, False) -- nothing cached -- with no client, no clear
    answer or any error: the video then shows everyday gear."""
    info = _read_info(song_dir) or {}
    if info.get("gear_group") in INSTRUMENT_GROUPS:
        return info["gear_group"], bool(info.get("harmonica"))
    if anthropic_client is None:
        return None, False
    from .youtube_metadata import classify_instrument

    try:
        group, harmonica = classify_instrument(anthropic_client, str(info.get("title") or Path(song_dir).name),
                                               str(info.get("artist") or ""), _style_hint(song_dir))
    except Exception as e:      # never let a gear question stop an upload
        _warn(f"could not ask which instrument carries {Path(song_dir).name} ({type(e).__name__}: {e}).")
        return None, False
    if group is None:
        return None, False
    if save:
        fresh = _read_info(song_dir)
        if fresh is not None and fresh.get("title"):
            fresh["gear_group"], fresh["harmonica"] = group, harmonica
            atomic_write_text(Path(song_dir) / "song_info.json", json.dumps(fresh))
    return group, harmonica


def _in_order(links: list[GearLink]) -> list[GearLink]:
    return sorted(links, key=lambda link: _ORDER.index(link.group) if link.group in _ORDER else len(_ORDER))


def gear_block_for_video(
    work_dir: Path, anthropic_client, *, save: bool = True, links_path: Path | None = None,
) -> str:
    """The gear paragraph for the video made in `work_dir` (a song folder or its `easychords`). Its saved picks are
    kept while they are on the list; only removed ones are replaced, by the least-shown products. A new video is
    picked from scratch. `save=False` (a dry run) writes nothing. Never raises: any problem is a warning and ""."""
    from .chord_theory import load_easy_chord_capo_marker
    from .models import BASS_DIR, original_song_dir

    try:
        links = load_gear_links(links_path)
        if not links:
            return ""
        work_dir = Path(work_dir)
        song_dir = Path(original_song_dir(work_dir))
        capo = load_easy_chord_capo_marker(work_dir) if work_dir != song_dir else None
        capo_fret = int(capo["capo_fret"]) if capo and capo.get("capo_fret") else None
        by_url = {link.url: link for link in links if link.group != "music_trial"}
        saved = _read_picked(work_dir / PICKED_FILE)
        kept = [by_url[url] for url in saved if url in by_url]
        if saved and len(kept) == len(saved):
            picks = kept
        else:
            bass = work_dir.name == BASS_DIR        # a bass player needs no guitar strings: everyday gear only
            instrument, harmonica = (None, False) if bass else song_instrument(song_dir, anthropic_client, save=save)
            fresh = pick_links(links, instrument=instrument, harmonica=harmonica, easy=capo_fret is not None,
                               usage=usage_counts(song_dir.parent), keep=kept)
            if saved:       # only the removed ones are replaced: never more links than the video had
                added = [link for link in fresh if link not in kept][:len(saved) - len(kept)]
                fresh = _in_order(kept + added)
            picks = fresh
            # No Claude to ask (e.g. the updater's --no-regenerate) and the instrument unknown: show everyday gear
            # now, but don't save it for good -- a later run that can ask picks the song's own instrument too.
            settled = bass or instrument is not None or anthropic_client is not None
            if save and settled and [link.url for link in picks] != saved:
                atomic_write_text(work_dir / PICKED_FILE, json.dumps([link.url for link in picks]))
        trial = next((link for link in links if link.group == "music_trial"), None)
        return gear_block(picks, trial, capo_fret)
    except Exception as e:
        _warn(f"no gear links for {Path(work_dir).name} ({type(e).__name__}: {e}).")
        return ""
