"""suno.py and suno_song.py: Suno through the owner's own connector, and what the videos take from a Suno song."""
import json
import subprocess

import pytest

from lyricvideo import banned, suno, suno_song
from lyricvideo.melody_tab import Note


def _stream(tool, given, answer, error=False):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return "\n".join(json.dumps(x) for x in (
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": suno.PREFIX + tool, "input": given}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "is_error": error,
                                                  "content": [{"type": "text", "text": text}]}]}},
        {"type": "result", "result": "the model's own words, never read"}))


@pytest.fixture
def claude(monkeypatch):
    """Answers by tool name; every call is kept in .calls."""
    class Fake:
        calls, answers = [], {}

        def __call__(self, args):
            tool = args[args.index("--allowedTools") + 1].split(suno.PREFIX)[1]
            given = json.loads(args[2].split("\n")[1])
            self.calls.append((tool, given))
            answer = self.answers[tool]
            answer = answer(given) if callable(answer) else answer
            return _stream(tool, given, answer)

    fake = Fake()
    fake.calls, fake.answers = [], {}
    monkeypatch.setattr(suno, "_run_claude", fake)
    monkeypatch.setattr("lyricvideo.picture_check._claude_executable", lambda: "claude")
    return fake


def test_the_answer_is_suno_s_own_even_with_a_sentence_after_it(claude):
    claude.answers["audio-create"] = json.dumps({"clip_ids": ["a", "b"], "id": "a"}) + " This made 2 songs."
    assert suno.make_song("T", "rock", "[Verse]\nhello", "Female", "k1") == ["a", "b"]
    tool, given = claude.calls[0]
    assert given["lyrics"] == "[Verse]\nhello" and given["idempotency_key"] == "k1" and given["vocal_gender"] == "female"


def test_only_the_named_tool_is_allowed_and_no_api_key_is_used(monkeypatch):
    seen = {}

    def run(args, **kw):
        seen.update(args=args, env=kw["env"])
        return subprocess.CompletedProcess(args, 0, _stream("account-usage", {}, {"suno_account": {
            "plan": {"name": "Pro Plan"}, "credits_remaining": 2440, "download_credits_remaining": 19, "renews_on": "2027-02-01T23:06:53Z"}}), "")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr("lyricvideo.picture_check._claude_executable", lambda: "claude")
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(suno, "_run_claude", _REAL)
    a = suno.account()
    assert (a.credits, a.downloads, a.renews_on, a.paid) == (2440, 19, "2027-02-01", True)
    assert seen["args"][seen["args"].index("--allowedTools") + 1] == f"ToolSearch,{suno.PREFIX}account-usage"
    assert "ANTHROPIC_API_KEY" not in seen["env"]


_REAL = suno._run_claude


def test_not_reached_refused_or_asked_for_another_song(claude, monkeypatch):
    monkeypatch.setattr(suno, "_run_claude", lambda args: "")
    with pytest.raises(suno.SunoUnavailable, match="still connected"):
        suno.account()
    monkeypatch.setattr(suno, "_run_claude", lambda args: _stream("audio-retrieve", {"id": "a"}, "no such song", error=True))
    with pytest.raises(suno.SunoUnavailable, match="no such song"):
        suno.clip("a")
    monkeypatch.setattr(suno, "_run_claude", lambda args: _stream("audio-retrieve", {"id": "other"}, {"id": "other"}))
    with pytest.raises(suno.SunoUnavailable, match="something else"):
        suno.clip("a")


def test_a_call_that_came_too_fast_is_made_again(monkeypatch):
    answers, waits = iter([True, True, False]), []
    monkeypatch.setattr("lyricvideo.picture_check._claude_executable", lambda: "claude")
    monkeypatch.setattr(suno, "_sleep", waits.append)
    monkeypatch.setattr(suno, "_run_claude", lambda args: _stream("audio-retrieve", {"id": "a"}, *(
        ({"code": "rate_limited", "reason": "rate_limited"}, True) if next(answers) else ({"id": "a"}, False))))
    assert suno.clip("a") == {"id": "a"} and waits == [4, 10]


def test_a_download_is_spent_only_when_the_owner_agreed(claude):
    claude.answers["audio-download"] = lambda g: {"status": "ok", "url": "https://x.s3.amazonaws.com/a.wav"} if g.get("confirm") else {"status": "requires_credit"}
    with pytest.raises(suno.NeedsDownloadCredit):
        suno.download_url("a")
    assert [g.get("confirm") for _t, g in claude.calls] == [None]
    assert suno.download_url("a", spend=True).endswith("a.wav")


def test_a_file_being_prepared_is_waited_for_and_never_paid_twice(claude, monkeypatch):
    monkeypatch.setattr(suno, "_sleep", lambda s: None)
    answers = iter([{"status": "requires_credit"}, {"status": "processing", "message": "the file is being prepared; call again in a few seconds"},
                    {"status": "requires_credit"}, {"status": "ok", "url": "https://x.s3.amazonaws.com/a.wav"}])
    claude.answers["audio-download"] = lambda g: next(answers)
    assert suno.download_url("a", spend=True).endswith("a.wav")
    assert [g.get("confirm") for _t, g in claude.calls] == [None, True, None, None]


def test_a_download_from_anywhere_else_is_refused(claude):
    claude.answers["audio-download"] = {"status": "ok", "url": "https://amazonaws.com.evil.example/a.wav"}
    with pytest.raises(suno.SunoUnavailable):
        suno.download_url("a")


def test_the_split_is_keyed_to_the_song_and_waited_for(claude):
    states = iter(["pending", "complete"])
    stems = lambda s: [{"name": "guitar", "audio_id": "g1", "take": 1, "status": s}, {"name": "guitar", "audio_id": "g2", "take": 2, "status": s}]  # noqa: E731
    claude.answers["audio-stems-create"] = {"id": "grp", "status": "pending", "stems": stems("pending")}
    claude.answers["audio-stems-retrieve"] = lambda g: (lambda s: {"id": "grp", "status": s, "stems": stems(s)})(next(states))
    assert suno.split("a", sleep=lambda s: None) == {"guitar": "g1"}
    assert claude.calls[0][1]["idempotency_key"] == "playalong-stems-a"
    assert [t for t, _g in claude.calls].count("audio-stems-create") == 1


def test_a_cut_short_list_of_notes_is_asked_for_in_halves(claude):
    asked = []

    def listen(given):
        asked.append(given["question"])
        return {"id": str(len(asked) - 1), "status": "processing"}

    def answer(given):
        a, b = [float(x) for x in asked[int(given["id"])].split(" from ")[1].split(" seconds")[0].split(" to ")]
        data = {"truncated": b - a > 30, "tracks": [{"name": "guitar", "notes": [{"start_s": a + 1, "end_s": a + 2, "pitch": 60}]},
                                                    {"name": "bass", "notes": [{"start_s": a, "end_s": a + 1, "pitch": 30}]}]}
        return {"status": "complete", "answer": f"Here:\n```json\n{json.dumps(data)}\n```"}

    claude.answers.update({"audio-listen": listen, "audio-listen-wait": answer})
    assert suno.notes("a", "guitar", 40, sleep=lambda s: None) == [[1, 2, 60, 60], [21, 22, 60, 60]]


def _song(tmp_path, **files):
    folder = tmp_path / "song" / "suno"
    folder.mkdir(parents=True)
    for name, data in files.items():
        (folder / f"{name}.json").write_text(json.dumps(data))
    return tmp_path / "song"


def _piece(word, start, end):
    return {"word": word, "start_s": start, "end_s": end, "success": True}


def test_words_in_pieces_are_put_together(tmp_path):
    song = _song(tmp_path, words=[_piece("There", 1, 1.1), _piece("'", 1.1, 1.2), _piece("s", 1.2, 1.3), _piece(" cre", 2, 2.1), _piece("ase", 2.1, 2.9),
                                  _piece(")\nMemor", 4, 4.5), _piece("izing", 4.5, 5)])
    assert suno_song.word_times(song, ["There\u2019s", "crease", "Memorizing"]) == [(1, 1.3), (2, 2.9), (4, 5)]


def test_word_times_need_nearly_every_word(tmp_path):
    words = [f"w{i}" for i in range(40)]
    song = _song(tmp_path, words=[_piece(f" {w}", i, i + 0.5) for i, w in enumerate(words) if i != 7])
    times = suno_song.word_times(song, words)
    assert times[6] == (6, 6.5) and times[7] == (6.5, 8) and len(times) == 40
    assert suno_song.word_times(song, words[:20] + ["other"] * 20) is None
    assert suno_song.word_times(tmp_path, words) is None


def test_beats_in_the_program_s_own_form(tmp_path):
    song = _song(tmp_path, analysis={"beats": [{"time_s": i * 0.5, "bar_position": i % 4 + 1} for i in range(12)]})
    assert suno_song.beats(song)["downbeats"] == [0, 2, 4]
    assert suno_song.beats(tmp_path) is None


def test_a_note_counts_when_both_have_it_once():
    ours = [Note(1.0, 1.5, 60, 0.9, "lead"), Note(1.02, 1.5, 60, 0.9, "lead"), Note(2.0, 2.5, 62, 0.9, "lead"), Note(3.0, 3.5, 64, 0.9, "lead")]
    assert [n.start for n in suno_song.heard_by_both(ours, [(1.05, 1.4, 60), (2.2, 2.5, 62), (3.0, 3.1, 65)])] == [1.0]


def test_a_free_plan_song_is_never_uploaded(tmp_path):
    assert banned.is_banned(_song(tmp_path, suno={"id": "a", "free_plan": True}))
    assert not banned.is_banned(_song(tmp_path / "b", suno={"id": "a", "free_plan": False}))


def test_fetching_takes_up_where_it_stopped_and_pays_once(tmp_path, monkeypatch):
    song, log = tmp_path / "song", []
    monkeypatch.setattr(suno, "clip", lambda i: {"id": i, "metadata": {"duration": 10}})
    monkeypatch.setattr(suno, "split", lambda i: log.append("split") or {"guitar": "g", "vocals": "v"})
    monkeypatch.setattr(suno, "download_url", lambda i, spend=False: f"{i}:{spend}")
    monkeypatch.setattr(suno, "words", lambda i: [])
    monkeypatch.setattr(suno, "analysis", lambda i: {})

    def notes(i, instrument, seconds):
        if "notes failed" not in log:
            log.append("notes failed")
            raise suno.SunoUnavailable("x")
        return []

    monkeypatch.setattr(suno, "notes", notes)
    monkeypatch.setattr(suno_song, "_fetch", lambda url, to: (log.append(url), to.write_bytes(b"x")))
    with pytest.raises(suno.SunoUnavailable):
        suno_song.fetch_song("a", song, spend=True, say=lambda s: None)
    suno_song.fetch_song("a", song, spend=True, say=lambda s: None)
    assert sorted(log) == sorted(["split", "a:True", "g:False", "v:False", "notes failed"])
    assert set(suno_song.parts(song)) == {"guitar", "vocals"}
    with pytest.raises(ValueError):
        suno_song.fetch_song("b", song, spend=True, say=lambda s: None)


def test_strings_struck_together_get_one_moment():
    ours = [Note(1.0, 1.4, 60, 0.9, "lead"), Note(1.059, 1.5, 64, 0.9, "lead")]       # heard a little apart
    both = suno_song.heard_by_both(ours, [(1.02, 1.4, 60), (1.02, 1.4, 64)], their_time=True)
    assert [(n.start, n.midi) for n in both] == [(1.02, 60), (1.02, 64)]
