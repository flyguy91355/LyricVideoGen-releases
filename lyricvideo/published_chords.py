"""Looks up a song's published chords (chord charts, songbooks) on the web: each website's chart by itself.

Every chart is one witness (owner, 2026-12-27: "your using 1 website? when there are probably hundreds"): chord_fit.py
lines it up to the recording and refuses it when it does not fit, and chord_decide.py lets the charts and listens vote. They
are never blended here, or one site's mistake could not be outvoted. So this module only has to bring back what the sources say, never
what a model remembers: a reply that names no page the search really returned is thrown away. Never raises.

Model, chosen 2026-12-27: Haiku 4.5's successor, Haiku 5.5, returned the right sounding progressions for all 5 of
Wonderwall, Karma Police, When I Come Around, The Scientist and Clocks (capo and half-step-down tuning worked in), at 4 to 5
cents a song, nearly all of it the searches."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from urllib.parse import urlparse

from .chord_theory import parse_chord_label

log = logging.getLogger("playalongvideoproduction")

COST_CAP_USD = 0.30                 # a song, all looks together (owner, 2026-12-27)
_CHART_START = re.compile(r'\{\s*"(?:source|capo|notes|sections)"\s*:')
MAX_LOOKS = 3                       # each look leaves out the websites already read
ENOUGH_CHARTS = 8
MODEL = "claude-haiku-5-5"
MAX_SEARCHES = 4
MAX_OUTPUT_TOKENS = 16_000          # one chart alone ran to 8,251 (2026-12-27)
MAX_INPUT_TOKENS = 60_000           # the most four searches brought back in the lookups measured was 56,154
# $ per token, at the model's dearer over-100K rate, plus $0.01 per search
_INPUT_PRICE = 0.50 / 1_000_000
_OUTPUT_PRICE = 2.50 / 1_000_000
_SEARCH_PRICE = 0.01


@dataclass(frozen=True)
class PublishedSection:
    """`chords` as they sound, over our lyric lines first_line..last_line (0-based, inclusive). first_line == last_line + 1
    is the instrumental just before first_line. `loops`: the list repeats until the section ends."""
    first_line: int
    last_line: int
    chords: list[str]
    loops: bool


@dataclass(frozen=True)
class PublishedChords:
    """One website's chart."""
    sections: list[PublishedSection]
    source: str
    capo: int = 0
    notes: str = ""


def worst_case_cost() -> float:
    return MAX_SEARCHES * _SEARCH_PRICE + MAX_OUTPUT_TOKENS * _OUTPUT_PRICE + MAX_INPUT_TOKENS * _INPUT_PRICE


def build_prompt(title: str, artist: str, lines: list[str]) -> str:
    by = f" by {artist.strip()}" if artist and artist.strip() else ""
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(lines))
    return (
        f'Find the published guitar chords of the original studio recording of "{title}"{by}.\n\n'
        "Search the web for chord charts, tabs and songbooks of this song, and write down up to 4 DIFFERENT websites' "
        "charts. Keep each chart separate: copy what that one page says, even where the pages disagree. Never blend two "
        "pages, never correct one by another, and never fill a gap from memory. For each chart read off the chords of "
        "every section it gives: intro, verse, pre-chorus, chorus, bridge, solo, outro. Prefer charts of this recording "
        "over covers, live versions and simplified ones.\n\n"
        "Give the chords as they SOUND on the recording. If a chart uses a capo or a lower tuning, move its chords "
        "yourself: capo 2 with G shapes sounds as A.\n\n"
        "These are the song's sung lines, numbered:\n"
        f"{numbered}\n\n"
        "Match each section to the lines it covers. A section sung several times gets one entry each time. An "
        "instrumental part (intro, solo, break) that comes just before line N has first_line N and last_line N-1. "
        "List each section's chords in the order they are played, once through; loops is true when that list repeats "
        "until the section ends. Leave out any section that page does not give.\n\n"
        "Chord names: a root (C, F#, Bb), then nothing, m, 7, m7, maj7, sus2, sus4, dim or 5, and optionally a bass note "
        "such as /F#. Write anything richer as the nearest of these.\n\n"
        "Reply with ONLY this JSON. Quote no lyrics in it:\n"
        '{"charts": [{"source": "<URL of that page>", "capo": 0, "notes": "<a few words>", '
        '"sections": [{"first_line": 0, "last_line": 3, "chords": ["Em", "G"], "loops": true}]}]}'
    )


def _hosts_found(response) -> set[str]:
    hosts = set()
    for block in response.content:
        results = getattr(block, "content", None)
        if getattr(block, "type", "") == "web_search_tool_result" and isinstance(results, list):
            hosts |= {urlparse(getattr(r, "url", "") or "").netloc.lower().removeprefix("www.") for r in results}
    return hosts - {""}


def website(source: str) -> str:
    """"https://www.a.com/x" -> "a.com"."""
    return urlparse(source if "//" in source else f"//{source}").netloc.lower().removeprefix("www.")


_PLAIN = {"Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}


def _plain_spelling(chord):
    """"Cbm7/Fb" -> "Bm7/E": the right spelling in some keys, but names the rest of the app does not use."""
    if not isinstance(chord, str):
        return chord
    return "/".join(_PLAIN.get(part[:2], part[:2]) + part[2:] for part in chord.split("/"))


def _section(raw, line_count: int) -> PublishedSection | None:
    if not isinstance(raw, dict):
        return None
    first, last, chords = raw.get("first_line"), raw.get("last_line"), raw.get("chords")
    if not all(isinstance(n, int) and not isinstance(n, bool) for n in (first, last)) or not isinstance(chords, list):
        return None
    chords = [_plain_spelling(c) for c in chords]
    if not (0 <= first <= line_count and first - 1 <= last < line_count) or not chords:
        return None
    if not all(isinstance(c, str) and parse_chord_label(c) for c in chords):
        return None
    return PublishedSection(first, last, list(chords), bool(raw.get("loops", True)))


def _chart(raw, line_count: int, hosts: set[str]) -> PublishedChords | None:
    if not isinstance(raw, dict) or not isinstance(raw.get("sections"), list):
        return None
    source = raw.get("source")
    if not isinstance(source, str) or website(source) not in hosts:       # not a page the search returned: from memory
        return None
    sections, taken = [], set()
    for item in raw["sections"]:
        section = _section(item, line_count)
        if section is None:
            log.info("A section of %s could not be read: %.120s", source, item)
            continue
        covers = set(range(section.first_line, section.last_line + 1)) or {f"before {section.first_line}"}
        if covers & taken:
            continue
        taken |= covers
        sections.append(section)
    capo = raw.get("capo")
    return PublishedChords(sections, source, capo if isinstance(capo, int) else 0, str(raw.get("notes", ""))[:300]) if sections else None


def parse_reply(text: str, line_count: int, hosts: set[str]) -> list[PublishedChords]:
    """Every readable chart. Each is read by itself: one stray bracket, or a reply cut short, must not lose the others."""
    raws, at, decoder = [], 0, json.JSONDecoder()
    while (start := _CHART_START.search(text, at)) is not None:
        try:
            raw, at = decoder.raw_decode(text, start.start())
            raws.append(raw)
        except ValueError:
            at = start.end()
    charts = [_chart(raw, line_count, hosts) for raw in raws]
    return [c for c in charts if c is not None]


def _cost(usage) -> float:
    try:
        searches = getattr(getattr(usage, "server_tool_use", None), "web_search_requests", 0) or 0
        return usage.input_tokens * _INPUT_PRICE + usage.output_tokens * _OUTPUT_PRICE + searches * _SEARCH_PRICE
    except (AttributeError, TypeError):
        return 0.0


def look_up_charts(
    client, title: str, artist: str, lines: list[str], *, avoid_sites: list[str] = [], model: str = MODEL,
) -> list[PublishedChords]:
    """The song's published charts, one per website; [] when none was found or the web is out of reach (said in the log)."""
    charts: list[PublishedChords] = []
    spent = 0.0
    for look in range(MAX_LOOKS):
        if len({website(c.source) for c in charts}) >= ENOUGH_CHARTS or spent + worst_case_cost() > COST_CAP_USD:
            break
        read = {website(c.source) for c in charts}
        tool = {"type": "web_search_20250305", "name": "web_search", "max_uses": MAX_SEARCHES}
        if blocked := sorted(read | set(avoid_sites)):
            tool["blocked_domains"] = blocked
        try:
            response = client.messages.create(
                model=model, max_tokens=MAX_OUTPUT_TOKENS, tools=[tool], output_config={"effort": "low"},
                messages=[{"role": "user", "content": build_prompt(title, artist, lines)}],
            )
            spent += _cost(getattr(response, "usage", None))
            text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
            found = parse_reply(text, len(lines), _hosts_found(response)) if response.stop_reason in ("end_turn", "max_tokens") else []
        except Exception as e:      # network, quota, an unexpected reply...: go on with what there is
            log.warning("Published chords for %r could not be looked up (%s: %s).", title, type(e).__name__, e)
            break
        new = [c for c in found if website(c.source) not in read]
        log.info("Published chords for %r, look %d: %d new charts (%s).", title, look + 1, len(new), response.stop_reason)
        if not new:
            log.info("That look's reply: %.300s", text)
            if charts or look:          # an empty first look is often just a bad reply: it gets one more try
                break
        charts += new
    log.info("Published chords for %r: %d charts, $%.3f.", title, len(charts), spent)
    if not charts:
        log.warning("There is no published chart to check the chords of %r against; they rest on listening alone.", title)
    return charts
