"""Finds other published versions of a song's tab on the free sites that let programs visit (their robots rules are asked each time). Never
Songsterr or Ultimate Guitar. Only which notes come in which order is kept, in the song's folder, never the page."""
from __future__ import annotations

import html
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

from .text_clean import normalize
from .text_tabs import read_text_tab

log = logging.getLogger(__name__)
FILE, VERSION = "text_tabs.json", 1
AGENT = "Mozilla/5.0 (compatible; tab-reader)"
MOST_PAGES, PAUSE = 24, 1.0             # of one song; seconds between two pages of a site
FEWEST_NOTES = 12                       # fewer are a snippet, not a version


@dataclass
class TextVersion:
    source: str
    guitar: list[list[int]]
    bass: list[list[int]]


def _slugs(name: str, join: str) -> list[str]:
    """How a site may write a name in an address: with and without its apostrophes' letters apart, and a leading "The"."""
    words = normalize(re.sub(r"['\u2018\u2019`]", "", name)).split()
    both = [words, words[1:]] if words[:1] == ["the"] and len(words) > 1 else [words]
    return [join.join(w) for w in both if w]


def _lists(artist: str) -> list[str]:
    out = []
    for act in _slugs(artist, "_"):
        out += [f"https://www.guitartabs.cc/tabs/{act[0]}/{act}/", f"https://www.bigbasstabs.com/{act}_bass_tabs/"]
    return out


class Visitor:
    def __init__(self, get=None, wait=time.sleep):
        if get is None:
            import requests

            session = requests.Session()
            session.headers["User-Agent"] = AGENT
            get = lambda url: session.get(url, timeout=15)              # noqa: E731
        self.get, self.wait, self.rules, self.last = get, wait, {}, {}

    def allowed(self, url: str) -> bool:
        """What the site's robots.txt says; a site that can't be asked is left alone."""
        site = "{0.scheme}://{0.netloc}".format(urlsplit(url))
        if site not in self.rules:
            rules = RobotFileParser()
            try:
                answer = self.get(site + "/robots.txt")
                rules.parse(answer.text.splitlines() if answer.status_code == 200 else
                            ["User-agent: *", "Disallow:" if answer.status_code == 404 else "Disallow: /"])
            except Exception as e:
                log.info("%s could not be asked for its rules (%s).", site, type(e).__name__)
                rules.parse(["User-agent: *", "Disallow: /"])
            self.rules[site] = rules
        return self.rules[site].can_fetch(AGENT, url)

    def page(self, url: str) -> str:
        """The page, or "" when it is not there or not for programs."""
        if not self.allowed(url):
            return ""
        site = urlsplit(url).netloc
        pause = PAUSE - (time.monotonic() - self.last.get(site, -PAUSE))
        if pause > 0:
            self.wait(pause)
        try:
            answer = self.get(url)
            return answer.text if answer.status_code == 200 else ""
        except Exception as e:
            log.info("%s could not be read (%s).", url, type(e).__name__)
            return ""
        finally:
            self.last[site] = time.monotonic()


def _versions(page: str, base: str, title: str) -> list[str]:
    """The addresses of this very song's tabs on an artist's list; chord sheets and other songs with a longer name are not."""
    names = "|".join(re.escape(s) for s in _slugs(title, "_"))
    found = re.findall(rf'href="([^"]*/(?:{names})(?:_tab|_btab)?(?:_ver_\d+)?\.html)"', page, re.I)
    return list(dict.fromkeys(urljoin(base, u) for u in found))


def find_versions(title: str, artist: str, visitor: Visitor | None = None) -> list[TextVersion]:
    if not _slugs(title, "_") or not _slugs(artist, "_"):
        return []
    visitor = visitor or Visitor()
    urls = [u for base in _lists(artist) for u in _versions(visitor.page(base), base, title)]
    urls += [f"https://www.guitartabsexplorer.com/{a}/{t}-tab" for a in _slugs(artist, "-") for t in _slugs(title, "-")]
    out: list[TextVersion] = []
    for url in list(dict.fromkeys(urls))[:MOST_PAGES]:
        typed = "\n".join(re.findall(r"<pre[^>]*>(.*?)</pre>", visitor.page(url), re.S | re.I))
        read = read_text_tab(html.unescape(re.sub(r"<br\s*/?>", "\n", typed, flags=re.I) if "\n" not in typed else re.sub(r"<[^>]+>", "", typed)))
        if sum(map(len, read["guitar"] + read["bass"])) < FEWEST_NOTES:
            continue
        if all((v.guitar, v.bass) != (read["guitar"], read["bass"]) for v in out):      # the same one put up twice is one opinion
            out.append(TextVersion(url, read["guitar"], read["bass"]))
    return out


def versions_for(work_dir: Path, title: str, artist: str, visitor: Visitor | None = None) -> list[TextVersion]:
    """find_versions, looked up once per song. Nothing found is not kept: a site may have been down. Never raises."""
    from .models import atomic_write_text

    path = Path(work_dir) / FILE
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["made_from"] == [VERSION, title, artist]:
            return [TextVersion(**v) for v in saved["versions"]]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        found = find_versions(title, artist, visitor)
    except Exception as e:
        log.warning("Other versions of the tab could not be looked up (%s: %s).", type(e).__name__, e)
        return []
    if found:
        atomic_write_text(path, json.dumps({"made_from": [VERSION, title, artist], "versions": [vars(v) for v in found]}))
    return found
