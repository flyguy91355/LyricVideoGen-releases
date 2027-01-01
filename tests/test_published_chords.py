import json
from types import SimpleNamespace as NS

import pytest

from lyricvideo import published_chords
from lyricvideo.published_chords import COST_CAP_USD, PublishedSection, look_up_charts, worst_case_cost

LINES = [f"invented line number {i}" for i in range(10)]
VERSE = {"first_line": 0, "last_line": 3, "chords": ["Em", "D/F#", "Gsus4"], "loops": True}
ONE, TWO, THREE = "https://www.chords.example/song", "https://two.example/song", "https://three.example/a"


def chart(*sections, source=ONE, **extra):
    return {"source": source, "capo": 2, "notes": "capo worked in", "sections": list(sections), **extra}


class Client:
    """Gives `replies` one after another, then empty ones; every page named in them counts as found by the search."""
    def __init__(self, *replies, error=None, urls=(ONE, TWO, THREE), stop="end_turn", tokens=(20_000, 1_000)):
        self.calls, self.error, self.replies = [], error, list(replies)
        self.urls, self.stop, self.tokens = urls, stop, tokens
        self.messages = NS(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error and not self.replies:
            raise self.error
        reply = self.replies.pop(0) if self.replies else {"charts": []}
        text = reply if isinstance(reply, str) else json.dumps(reply)
        results = NS(type="web_search_tool_result", content=[NS(type="web_search_result", url=u) for u in self.urls])
        return NS(content=[results, NS(type="text", text=text)], stop_reason=self.stop,
                  usage=NS(input_tokens=self.tokens[0], output_tokens=self.tokens[1], server_tool_use=NS(web_search_requests=2)))


def reply(*charts):
    return {"charts": list(charts)}


def look(client, **kwargs):
    return look_up_charts(client, "Paper Lanterns", "Nobody", LINES, **kwargs)


def test_each_websites_chart_is_kept_apart():
    client = Client(reply(chart(VERSE, {"first_line": 4, "last_line": 3, "chords": ["C", "G"], "loops": False}),
                          chart({**VERSE, "chords": ["Em", "D"]}, source=TWO)))
    first, second = look(client)
    assert first.sections == [PublishedSection(0, 3, ["Em", "D/F#", "Gsus4"], True), PublishedSection(4, 3, ["C", "G"], False)]
    assert first.source == ONE and first.capo == 2 and second.source == TWO and second.sections[0].chords == ["Em", "D"]
    prompt = client.calls[0]["messages"][0]["content"]
    assert "0: invented line number 0" in prompt and "Paper Lanterns" in prompt


def test_it_goes_on_looking_on_other_websites():
    client = Client(reply(chart(VERSE)), reply(chart(VERSE, source=TWO)), reply(chart(VERSE, source=THREE)))
    assert [c.source for c in look(client, avoid_sites=["mine.example"])] == [ONE, TWO, THREE]
    assert [c["tools"][0]["blocked_domains"] for c in client.calls] == [
        ["mine.example"], ["chords.example", "mine.example"], ["chords.example", "mine.example", "two.example"]]


def test_it_stops_when_a_look_brings_nothing_new_or_enough_are_found():
    client = Client(reply(chart(VERSE)), reply(chart(VERSE)))
    assert len(look(client)) == 1 and len(client.calls) == 2
    urls = [f"https://s{i}.example/x" for i in range(published_chords.ENOUGH_CHARTS)]
    client = Client(reply(*[chart(VERSE, source=u) for u in urls]), urls=urls)
    assert len(look(client)) == len(urls) and len(client.calls) == 1


def test_the_cost_of_all_looks_stays_under_the_cap():
    urls = [f"https://s{i}.example/x" for i in range(9)]
    client = Client(*[reply(chart(VERSE, source=u)) for u in urls], urls=urls, tokens=(60_000, 12_000))
    look(client)
    per_look = 60_000 * 0.5e-6 + 12_000 * 2.5e-6 + 0.02
    assert COST_CAP_USD == 0.30 and len(client.calls) * per_look <= COST_CAP_USD
    assert per_look * len(client.calls) + worst_case_cost() > COST_CAP_USD


def test_a_later_look_failing_keeps_the_earlier_charts():
    assert [c.source for c in look(Client(reply(chart(VERSE)), error=OSError("offline")))] == [ONE]


def test_json_inside_other_text_is_found():
    assert len(look(Client("Here it is:\n```json\n" + json.dumps(reply(chart(VERSE))) + "\n```"))) == 1


@pytest.mark.parametrize("bad", [
    {"first_line": 4, "last_line": 6, "chords": ["Em", "H7"], "loops": True},          # not a chord
    {"first_line": 4, "last_line": 12, "chords": ["Em"], "loops": True},               # past the song
    {"first_line": -1, "last_line": 2, "chords": ["Em"], "loops": True},
    {"first_line": 2, "last_line": 5, "chords": ["Em"], "loops": True},                # overlaps the verse
    {"first_line": 4, "last_line": 6, "chords": [], "loops": True},
    {"first_line": "x", "last_line": 6, "chords": ["Em"], "loops": True},
    "nonsense"])
def test_a_bad_section_is_dropped_and_the_rest_kept(bad):
    [found] = look(Client(reply(chart(VERSE, bad))))
    assert [s.first_line for s in found.sections] == [0]


@pytest.mark.parametrize("client", [
    Client(reply(chart(VERSE, source=""))), Client(reply(chart(VERSE, source="https://made-up.example/x"))),
    Client(reply(chart())), Client(reply("nonsense")), Client(""), Client("no idea"), Client('{"charts": 3}'), Client("[1, 2]"),
    Client(reply(chart(VERSE)), stop="refusal"), Client(error=OSError("offline"))])
def test_no_usable_answer_is_an_empty_list(client):
    assert look(client) == []


def test_a_search_error_does_not_raise():
    client = Client(reply(chart(VERSE)))
    client.messages = NS(create=lambda **k: NS(content=[NS(type="web_search_tool_result", content=NS(error_code="unavailable")),
                                                        NS(type="text", text=json.dumps(reply(chart(VERSE))))],
                                               stop_reason="end_turn", usage=None))
    assert look(client) == []


def test_no_site_is_blocked_on_the_first_look_unless_asked():
    client = Client(reply(chart(VERSE)))
    look(client)
    assert "blocked_domains" not in client.calls[0]["tools"][0]


def test_a_long_reply_has_room_to_finish():
    """2026-12-27: whole replies of real songs ran to 8,251 tokens for ONE chart; a cut-off reply loses them all."""
    assert published_chords.MAX_OUTPUT_TOKENS >= 16_000


def test_a_garbled_or_cut_off_reply_keeps_its_readable_charts():
    whole, cut = json.dumps(reply(chart(VERSE), chart(VERSE, source=TWO))), json.dumps(chart(VERSE, source=TWO))
    assert [c.source for c in look(Client(whole.replace('}]}, {"source"', '}]}] {"source"')))] == [ONE, TWO]
    client = Client('{"charts": [' + json.dumps(chart(VERSE)) + ", " + cut[:-20], stop="max_tokens")
    assert [c.source for c in look(client)] == [ONE]


def test_an_empty_first_look_is_tried_again(caplog):
    """2026-12-27: the first real run got nothing from its one look, when five charts had been found the day before."""
    with caplog.at_level("INFO", logger="playalongvideoproduction"):
        assert [c.source for c in look(Client("Sorry, no JSON today", reply(chart(VERSE))))] == [ONE]
    assert "Sorry, no JSON today" in caplog.text


def test_a_song_left_without_charts_is_warned_about(caplog):
    client = Client()
    assert look(client) == [] and len(client.calls) == 2
    assert [r.levelname for r in caplog.records if "no published chart" in r.message] == ["WARNING"]


def test_flat_spellings_of_plain_notes_are_read(caplog):
    """Em C G D tuned a half step down is properly Ebm Cb Gb Db: the section must not be lost for its spelling."""
    [found] = look(Client(reply(chart({**VERSE, "chords": ["Ebm", "Cb", "Gb/Fb", "E#m7", "B#"]}))))
    assert found.sections[0].chords == ["Ebm", "B", "Gb/E", "Fm7", "C"]
