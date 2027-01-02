"""Suno, run for the owner through his own Suno connector (2027-01-01: "research suno for remote operation by you").

The app starts Claude Code (`claude -p`, his Pro plan, never the paid API), which may call only the one tool named. The answer is
read from Claude Code's event stream exactly as Suno gave it, never as the model retells it. Suno's official connector only: the
unofficial "Suno APIs" can get the account closed.

Two things cost him something: a song or a split (song credits) and unlocking a download. make_song, make_cover and split take a
`key`: Suno answers a second call with the same key with the first result, so a retry is never paid twice. download_url spends a
download credit only with spend=True. The GUI asks before each."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

MODEL = "v6.1"
CLAUDE_MODEL = "sonnet"
PREFIX = "mcp__claude_ai_Suno__"
SONG_CREDITS, SPLIT_CREDITS = 10, 50          # what one call costs: two versions of a song; the twelve-part split
NOTE_SECONDS = 45.0                           # notes are asked for this much of a song at a time
_CALL_SECONDS = 240
_SLOW_DOWN = (4, 10, 20, 40)                  # seconds to wait each time Suno says a call came too fast
_sleep = time.sleep
_TRIES = 40                                   # asks while Suno is still at work


class SunoUnavailable(RuntimeError):
    """Suno could not be reached, or refused; the message says why."""


class NeedsDownloadCredit(SunoUnavailable):
    """The song is not unlocked yet: downloading it would spend one of the month's downloads."""


@dataclass(frozen=True)
class Account:
    plan: str
    credits: int
    downloads: int
    renews_on: str

    @property
    def paid(self) -> bool:
        return any(name in self.plan.lower() for name in ("pro", "premier"))


def _run_claude(args: list[str]) -> str:
    """Runs Claude Code and returns its stdout. Tests replace this one function."""
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    result = subprocess.run(args, env=env, cwd=Path.home(), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                            timeout=_CALL_SECONDS)
    return result.stdout


def _answers(stream: str, tool: str):
    """(what the tool was called with, its answer's text, whether it is an error) for every finished call of `tool`."""
    asked = {}
    for line in stream.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        content = (event.get("message") or {}).get("content") if isinstance(event, dict) else None
        for part in content if isinstance(content, list) else []:
            if part.get("type") == "tool_use" and part.get("name") == PREFIX + tool:
                asked[part["id"]] = part.get("input") or {}
            elif part.get("type") == "tool_result" and part.get("tool_use_id") in asked:
                body = part.get("content")
                text = body if isinstance(body, str) else "".join(x.get("text", "") for x in body or [])
                yield asked[part["tool_use_id"]], text, bool(part.get("is_error"))


class _TooFast(SunoUnavailable):
    """Suno asked to slow down; the call did nothing."""


def call(tool: str, **arguments) -> dict:
    """One call of one Suno tool with exactly these arguments; its answer. Made again only when Suno says it came too fast."""
    for wait in _SLOW_DOWN:
        try:
            return _call(tool, arguments)
        except _TooFast:
            _sleep(wait)
    return _call(tool, arguments)


def _call(tool: str, arguments: dict) -> dict:
    from .picture_check import _claude_executable

    claude = _claude_executable()
    if claude is None:
        raise SunoUnavailable("Claude Code is not installed (no `claude` command), and Suno is reached through it")
    prompt = (f"Load the tool {PREFIX}{tool} with ToolSearch and call it exactly once, with exactly the arguments in this JSON, every "
              f"text copied character for character:\n{json.dumps(arguments, ensure_ascii=False)}\n"
              "Never call it a second time, whatever it answers. Then reply only: done.")
    args = [claude, "-p", prompt, "--model", CLAUDE_MODEL, "--output-format", "stream-json", "--verbose", "--no-session-persistence",
            "--allowedTools", f"ToolSearch,{PREFIX}{tool}"]
    try:
        answers = list(_answers(_run_claude(args), tool))
    except subprocess.TimeoutExpired:
        raise SunoUnavailable(f"Suno did not answer within {_CALL_SECONDS} s ({tool})") from None
    except OSError as e:
        raise SunoUnavailable(f"Claude Code could not be run ({type(e).__name__}: {e})") from None
    if not answers:
        raise SunoUnavailable(f"Suno was not reached ({tool}). Check that Suno is still connected to Claude (claude.ai, Connectors).")
    asked, text, failed = answers[0]
    if failed and '"rate_limited"' in text:
        raise _TooFast(f"Suno is being asked too fast ({tool}); try again in a minute")
    if failed:
        raise SunoUnavailable(f"Suno refused ({tool}): {text.strip()[:300]}")
    for name in ("id", "confirm", "idempotency_key"):
        if asked.get(name) != arguments.get(name):
            raise SunoUnavailable(f"Suno was asked for something else than it should have been ({tool}, {name}); see your Suno account before trying again")
    try:
        return json.JSONDecoder().raw_decode(text.lstrip())[0]       # some answers have a sentence after the JSON
    except ValueError:
        raise SunoUnavailable(f"Suno's answer could not be read ({tool}): {text.strip()[:200]}") from None


def _when_done(tool: str, sleep=time.sleep, **arguments) -> dict:
    for _ in range(_TRIES):
        answer = call(tool, **arguments)
        if answer.get("status") == "complete":
            return answer
        if answer.get("status") in ("error", "failed"):
            raise SunoUnavailable(f"Suno could not do it ({tool}): {answer.get('error') or 'no reason given'}")
        sleep(6)
    raise SunoUnavailable(f"Suno was still working on it after {_TRIES} tries ({tool}); try again later")


def account() -> Account:
    a = call("account-usage").get("suno_account") or {}
    return Account(str((a.get("plan") or {}).get("name") or "Free"), int(a.get("credits_remaining") or 0),
                   int(a.get("download_credits_remaining") or 0), str(a.get("renews_on") or "")[:10])


def _new_clips(answer: dict) -> list[str]:
    ids = [str(i) for i in answer.get("clip_ids") or [answer.get("id")] if i]
    if not ids:
        raise SunoUnavailable("Suno did not say which songs it is making")
    return ids


def make_song(title: str, style: str, lyrics: str, voice: str, key: str) -> list[str]:
    """Starts a song (two versions); their ids."""
    return _new_clips(call("audio-create", title=title, style=style[:1000], lyrics=lyrics, vocal_gender=voice.lower(), model=MODEL,
                           idempotency_key=key))


def make_cover(clip_id: str, title: str, style: str, lyrics: str, key: str, closeness: float = 0.9) -> list[str]:
    """Starts a close new version of one of the owner's own songs (two versions); their ids."""
    return _new_clips(call("audio-covers-create", id=clip_id, title=title, style=style[:1000], lyrics=lyrics, model=MODEL,
                           controls={"audio_influence": closeness}, idempotency_key=key))


def clip(clip_id: str) -> dict:
    return call("audio-retrieve", id=clip_id)


def wait_for(clip_ids: list[str], sleep=time.sleep) -> list[dict]:
    """The finished songs, in the order asked for."""
    for _ in range(_TRIES):
        found = {c.get("id"): c for c in call("audio-wait", ids=list(clip_ids), until="complete").get("clips") or []}
        for c in found.values():
            if c.get("error") or c.get("status") in ("error", "failed"):
                raise SunoUnavailable(f"Suno could not make the song: {c.get('error') or 'no reason given'}")
        if all((found.get(i) or {}).get("status") == "complete" for i in clip_ids):
            return [found[i] for i in clip_ids]
        sleep(6)
    raise SunoUnavailable("Suno was still making the song; try again in a few minutes")


def split(clip_id: str, sleep=time.sleep) -> dict[str, str]:
    """{part: its id}, the first take of each of the twelve parts. Asked again for the same song it costs nothing more that day."""
    group = call("audio-stems-create", id=clip_id, mode="twelve", idempotency_key=f"playalong-stems-{clip_id}")
    if group.get("status") != "complete":
        group = _when_done("audio-stems-retrieve", sleep=sleep, id=clip_id, group_id=group["id"])
    parts: dict[str, str] = {}
    for stem in group.get("stems") or []:
        if stem.get("status") == "complete":
            parts.setdefault(str(stem["name"]), str(stem["audio_id"]))
    return parts


def download_url(clip_id: str, spend: bool = False) -> str:
    """Where the song or part can be fetched from for the next hour."""
    spent = False
    for _ in range(_TRIES):
        answer = call("audio-download", id=clip_id, format="wav")
        if answer.get("status") == "requires_credit" and not spent:
            if not spend:
                raise NeedsDownloadCredit("This song has not been downloaded yet; that uses one of this month's Suno downloads.")
            spent = True                                    # asked for once, whatever it answers
            answer = call("audio-download", id=clip_id, format="wav", confirm=True)
        if answer.get("status") == "ok" or not (spent or "prepar" in str(answer.get("message")).lower()):
            break
        _sleep(5)                                           # the file is being prepared, or the unlock has not come through yet
    url = str(answer.get("url") or "")
    if answer.get("status") != "ok" or not re.match(r"https://[a-z0-9.-]+\.(amazonaws\.com|suno\.com|suno\.ai|cloudfront\.net)/", url):
        raise SunoUnavailable(f"Suno gave no download: {answer.get('message') or answer.get('status')}")
    return url


def analysis(clip_id: str, sleep=time.sleep) -> dict:
    """Beats with their place in the bar, tempo, key and sections."""
    return _when_done("audio-analysis", sleep=sleep, id=clip_id)


def words(clip_id: str, sleep=time.sleep) -> list[dict]:
    return _when_done("audio-lyrics-alignment", sleep=sleep, id=clip_id).get("words") or []


def notes(clip_id: str, instrument: str, seconds: float, sleep=time.sleep) -> list[list[float]]:
    """[start, end, midi, velocity] of every note Suno's own listener has for the instrument. Free."""
    out, start = set(), 0.0
    while start < seconds:
        out |= _notes_between(clip_id, instrument, start, min(start + NOTE_SECONDS, seconds), sleep)
        start += NOTE_SECONDS
    return [list(n) for n in sorted(out)]


def _notes_between(clip_id: str, instrument: str, start: float, end: float, sleep) -> set[tuple]:
    question = (f"Give the MIDI notes of the {instrument} from {start:g} to {end:g} seconds as JSON with pitch, start and end in seconds.")
    asked = call("audio-listen", id=clip_id, question=question)
    answer = str(_when_done("audio-listen-wait", sleep=sleep, id=asked["id"]).get("answer") or "")
    block = re.search(r"```json\s*(.*?)```", answer, re.S)
    if block is None:
        raise SunoUnavailable(f"Suno gave no notes for the {instrument}: {answer[:200]}")
    found = json.loads(block[1])
    if found.get("truncated") and end - start > 5:
        middle = (start + end) / 2
        return _notes_between(clip_id, instrument, start, middle, sleep) | _notes_between(clip_id, instrument, middle, end, sleep)
    return {(float(n["start_s"]), float(n["end_s"]), int(n["pitch"]), int(n.get("velocity", 60)))
            for track in found.get("tracks") or [] if instrument in (track.get("role"), *str(track.get("name")).lower().split()) for n in track.get("notes") or []}
