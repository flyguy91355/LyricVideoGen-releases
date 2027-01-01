from types import SimpleNamespace

from lyricvideo import tab_sites as ts
from lyricvideo.text_tabs import agreement, read_text_tab, systems

GUITAR = """
Intro:  (x4)
e|-----------------|
B|-----------------|
G|--5-5--3-5-------|
D|--5-5--3-5--10---|
A|--3-3--1-3--8h9--|
E|-----------------|
play it loud - really loud
"""
BASS = """
|-----------|
|-----------|
|-3-3--1--3-|
|---------4-|
  1 2 3 4
"""


def test_a_typed_tab_gives_the_lowest_note_of_every_strike():
    read = read_text_tab(GUITAR + BASS)
    assert read["guitar"] == [[48, 48, 46, 48, 53, 54]]
    assert read["bass"] == [[36, 36, 34, 32]]
    assert len(systems(GUITAR.replace("-", "\u2014"))) == 1 and systems("just - some - words\n") == []


def test_agreement_is_the_same_notes_in_the_same_order_however_often_repeated():
    part = [(bar, n) for bar, n in enumerate([36, 36, 34, 36, 32, 31, 36, 29])]
    assert agreement(part, [[36, 34, 34, 36, 32, 31, 36, 29]])[0] == 1
    share, bars = agreement(part, [[48, 46, 48, 44], [60, 61, 62]])                 # another octave is the same note
    assert share == 4 / 7 and bars == {0, 2, 3, 4}
    assert agreement(part, [[30, 31, 32, 33]]) == (0, set()) and agreement([], [[1]]) == (0, set())


def _site(pages, robots=""):
    asked = []

    def get(url):
        asked.append(url)
        if url.endswith("robots.txt"):
            return SimpleNamespace(status_code=200, text=robots)
        return SimpleNamespace(status_code=200 if url in pages else 404, text=pages.get(url, ""))

    return ts.Visitor(get, lambda s: None), asked


LIST = "https://www.guitartabs.cc/tabs/b/band/"
PAGES = {
    LIST: '<a href="/tabs/b/band/my_song_tab.html"> <a href="/tabs/b/band/my_song_btab_ver_2.html"> <a href="/tabs/b/band/my_song_crd.html">'
          '<a href="/tabs/b/band/my_song_two_tab.html">',
    "https://www.guitartabs.cc/tabs/b/band/my_song_tab.html": f"<pre>{GUITAR * 2}</pre>",
    "https://www.guitartabs.cc/tabs/b/band/my_song_btab_ver_2.html": f"<pre>{BASS * 3}</pre>",
    "https://www.guitartabsexplorer.com/band/my-song-tab": f"<pre>{GUITAR * 2}</pre>",
}


def test_every_version_of_the_song_is_found_and_a_copy_counts_once():
    visitor, asked = _site(PAGES)
    found = ts.find_versions("My Song", "The Band", visitor)
    assert [v.source.rsplit("/", 1)[1] for v in found] == ["my_song_tab.html", "my_song_btab_ver_2.html"]
    assert not any("crd" in u or "two" in u for u in asked)


def test_a_site_that_says_no_is_not_visited():
    visitor, asked = _site(PAGES, "User-agent: *\nDisallow: /")
    assert ts.find_versions("My Song", "Band", visitor) == [] and all(u.endswith("robots.txt") for u in asked)


def test_looked_up_once_and_a_failure_stops_nothing(tmp_path):
    visitor, asked = _site(PAGES)
    first = ts.versions_for(tmp_path, "My Song", "Band", visitor)
    count = len(asked)
    assert ts.versions_for(tmp_path, "My Song", "Band", visitor) == first and len(asked) == count
    assert "loud" not in (tmp_path / ts.FILE).read_text()                               # the notes only, never the page
    assert ts.versions_for(tmp_path, "Other", "Band", ts.Visitor(lambda u: 1 / 0, lambda s: None)) == []
