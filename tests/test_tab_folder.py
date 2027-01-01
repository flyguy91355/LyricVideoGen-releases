from pathlib import Path

import pytest

from lyricvideo import tab_folder as tf
from lyricvideo.tab_pdf import Bar, TabPart, TabPdfError


def _head(title, artist, tuning="E A D G B E"):
    return f"Firefox      https://example.org/tab\n\n          {title}\n            {artist}\n     Tuning: {tuning}\n1 of 3    1/1/27\n"


def test_the_printed_page_says_its_song_artist_and_tuning():
    head = tf.parse_head(_head("Seven Nation Army", "The White Stripes", "E A E A C\u266f E"))
    assert (head.title, head.artist) == ("Seven Nation Army", "The White Stripes")
    assert head.tuning == (64, 61, 57, 52, 45, 40)
    assert tf.parse_head("Some other PDF\nwith words\n") is None


@pytest.mark.parametrize("names, notes", [
    ("E A D G B E", (64, 59, 55, 50, 45, 40)), ("E A D G", (43, 38, 33, 28)), ("Eb Ab Db Gb Bb Eb", (63, 58, 54, 49, 44, 39)),
    ("D A D G B E", (64, 59, 55, 50, 45, 38)), ("B E A D G", (43, 38, 33, 28, 23)), ("B E A D G B E", ()),
])
def test_open_strings(names, notes):
    assert tf.open_strings(names.split()) == notes


def test_the_folder_is_found_by_title_and_artist_however_typed(tmp_path):
    for name in ("Don't Stop - Fleetwood Mac", "Don't Stop Believin' - Journey", "Seven Nation Army - The White Stripes", "loose"):
        (tmp_path / name).mkdir()
    find = lambda t, a: getattr(tf.find_folder(t, a, tmp_path), "name", None)          # noqa: E731
    assert find("Dont Stop Believin'", "Journey") == "Don't Stop Believin' - Journey"
    assert find("Don\u2019t Stop", "Fleetwood Mac") == "Don't Stop - Fleetwood Mac"
    assert find("Seven Nation Army", "White Stripes") == "Seven Nation Army - The White Stripes"
    assert find("Don't Stop", "Journey") is None and find("", "") is None
    assert tf.find_folder("Don't Stop", "Journey", tmp_path / "nowhere") is None


def test_only_this_song_by_this_artist_is_used_and_each_part_once(tmp_path, monkeypatch):
    folder = tmp_path / "My Song - My Band"
    folder.mkdir()
    part = lambda strings, n: TabPart(strings, [Bar([], n, True)])                     # noqa: E731
    files = {"a.pdf": ("My Song", "My Band", part(6, 16)), "b solo.pdf": ("My Song", "My Band", part(6, 12)),
             "c Rythem.pdf": ("My Song", "My Band", part(6, 16)), "d.pdf": ("My Song", "My Band", part(4, 16)),
             "cover.pdf": ("My Song", "Somebody Duo", part(6, 8)), "chords.pdf": None, "piano.pdf": ("My Song", "My Band", None)}
    for name in files:
        (folder / name).write_bytes(b"%PDF")
    monkeypatch.setattr(tf, "read_head", lambda f: tf.PdfHead(*files[f.name][:2]) if files[Path(f).name] else None)

    def read(f):
        if files[f.name][2] is None:
            raise TabPdfError("no tab lines in it")
        return files[f.name][2]

    monkeypatch.setattr(tf, "read_pdf", read)
    got = tf.read_saved_tabs("My Song", "My Band", tmp_path)
    assert {p.file.name: p.kind for p in got.parts} == {"a.pdf": "rhythm", "b solo.pdf": "lead", "d.pdf": "bass"}
    assert got.parts[-1].tuning == tf.STANDARD_BASS
    why = " | ".join(got.skipped)
    assert "My Song by Somebody Duo" in why and "same part as a.pdf" in why and "no tab lines" in why and "chords.pdf" in why
