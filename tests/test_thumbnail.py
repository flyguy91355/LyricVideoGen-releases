import json
from types import SimpleNamespace

from PIL import Image

from lyricvideo import thumbnail as th
from lyricvideo.render import FRAME_SIZE


def solid(color, size=(1280, 720)):
    return Image.new("RGB", size, color)


def test_score_prefers_bright_contrasty_colourful_right_side():
    dark = solid((10, 10, 14))
    bright = Image.new("RGB", (1280, 720), (230, 150, 40))
    for x in range(0, 1280, 40):
        for y in range(0, 720, 40):
            if (x // 40 + y // 40) % 2:
                bright.paste((20, 30, 70), (x, y, x + 40, y + 40))
    assert th.background_score(bright) > th.background_score(dark) + 0.3


def test_dark_pictures_are_lifted_and_bright_ones_left_alone():
    dark = solid((30, 30, 40))
    lifted = th.lift_if_dark(dark)
    assert lifted.getpixel((900, 300))[0] > 30
    bright = solid((200, 180, 150))
    assert th.lift_if_dark(bright).getpixel((900, 300)) == (200, 180, 150)


def test_compose_makes_a_1280x720_jpeg_under_the_limit_with_a_clear_corner(tmp_path):
    bg = solid((200, 120, 60))
    out = th.compose_thumbnail(bg, "Stairway to Heaven", "Led Zeppelin", tmp_path / "t.jpg")
    assert out.stat().st_size < th.MAX_BYTES
    with Image.open(out) as img:
        assert img.size == (1280, 720) and img.format == "JPEG"
        corner = img.crop((1140, 650, 1280, 720))                   # YouTube's duration badge: nothing of ours there
        assert corner.getpixel((70, 35))[0] > 150                  # still the picture, not text/outline
        left, right = img.getpixel((60, 80)), img.getpixel((685, 80))   # the channel's tag, blue to pink (owner, 2026-12-28)
        assert left[2] > 200 and left[0] < 80 and right[0] > 200 and right[1] < 110


def test_the_channel_tag_never_runs_under_the_chord_charts():
    for n in (1, 4, 6, 12):
        edge = th.chord_panel_geometry(n)[5] - 16
        img = solid((0, 200, 0))
        th.draw_tag(img, "PLAY ALONG VIDEOS", edge, None)
        painted = [x for x in range(1280) if img.getpixel((x, 82)) != (0, 200, 0)]
        assert 40 < painted[0] < 50 and 400 < painted[-1] <= edge


def test_a_long_title_is_shown_whole_in_a_narrow_font(tmp_path):
    from PIL import ImageDraw
    out = th.compose_thumbnail(solid((90, 90, 120)), "Sorry Seems to Be the Hardest Word", "Elton John", tmp_path / "t.jpg")
    assert out.exists()
    draw = ImageDraw.Draw(solid((0, 0, 0)))
    font, lines, size = th._fit_title(draw, "SORRY SEEMS TO BE THE HARDEST WORD", 780, 390, None)
    assert " ".join(lines) == "SORRY SEEMS TO BE THE HARDEST WORD" and len(lines) <= 3     # nothing dropped
    assert 80 <= size <= th.TITLE_MAX_SIZE                                                      # modest, never above the cap


class Claude:
    def __init__(self, text="A guitar glowing in a forest"):
        self.text, self.calls, self.messages = text, [], self

    def create(self, **kw):
        self.calls.append(kw)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)], usage=usage)


def test_the_prompt_asks_for_one_guitar_no_people_no_text_and_a_clear_bottom():
    p = th.build_prompt_request("Blackbird", "The Beatles", "blackbird singing in the dead of night")
    for needle in ("ONE GUITAR", "No people or faces", "no piano", "no text", "bottom edge", "CENTRAL IMAGE", "LITERALLY"):
        assert needle in p


def test_generate_buys_two_candidates_keeps_the_better_and_cleans_up(tmp_path, monkeypatch):
    colours = iter([(10, 10, 14), (230, 150, 40)])                 # the second is brighter, so it wins

    def fake_generate(token, prompt, out_path, **kw):
        Image.new("RGB", (1280, 720), next(colours)).save(out_path)
        return out_path

    monkeypatch.setattr(th, "generate_line_image", fake_generate)
    claude = Claude()
    result = th.generate_thumbnail(tmp_path, claude, "tok", title="Blackbird", artist="The Beatles", lyrics="x", candidates=2)
    assert result.path == tmp_path / th.THUMBNAIL_FILE and result.path.exists()
    assert claude.calls[0]["model"] == "claude-sonnet-5" and claude.calls[0]["thinking"] == {"type": "disabled"}
    assert abs(result.cost_usd - (0.002 + 0.001 + 2 * 0.003)) < 1e-9
    with Image.open(tmp_path / th.THUMBNAIL_BG_FILE) as bg:
        assert bg.getpixel((900, 300)) == (230, 150, 40)
    assert not list(tmp_path.glob("thumbnail_candidate_*"))


def test_one_failed_candidate_is_survivable_but_none_raises(tmp_path, monkeypatch):
    calls = {"n": 0}

    def flaky(token, prompt, out_path, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("replicate down")
        Image.new("RGB", (1280, 720), (120, 120, 120)).save(out_path)

    monkeypatch.setattr(th, "generate_line_image", flaky)
    assert th.generate_thumbnail(tmp_path, Claude(), "tok", title="t", artist="a", lyrics="x").path.exists()
    monkeypatch.setattr(th, "generate_line_image", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    import pytest
    with pytest.raises(RuntimeError):
        th.generate_thumbnail(tmp_path / "x", Claude(), "tok", title="t", artist="a", lyrics="x") if (tmp_path / "x").mkdir() is None else None


def test_empty_prompt_raises(tmp_path):
    import pytest
    with pytest.raises(RuntimeError):
        th.write_background_prompt(Claude(text=""), "t", "a", "x")


def test_easy_version_reuses_its_songs_picture_with_its_own_tag(tmp_path):
    song, easy = tmp_path / "song", tmp_path / "song" / "easychords"
    easy.mkdir(parents=True)
    assert th.compose_from_saved_background(easy, song, title="T", artist="A", sub_tag="EASY CHORDS") is None
    solid((200, 120, 60)).save(song / th.THUMBNAIL_BG_FILE)
    out = th.compose_from_saved_background(easy, song, title="T", artist="A", sub_tag="EASY CHORDS")
    assert out == easy / th.THUMBNAIL_FILE and out.exists()


def test_the_subject_is_moved_to_the_right_away_from_the_title():
    left = Image.new("RGB", (1280, 720), (8, 8, 12))
    for x in range(120, 260):
        for y in range(300, 420):
            left.putpixel((x, y), (255, 160, 30))                  # a lit subject on the LEFT
    assert th.subject_centre(left)[0] < 0.3
    moved = th.reframe_subject_right(left)
    assert 0.55 < th.subject_centre(moved)[0] < 0.9               # now on the right


def test_a_picture_with_nothing_standing_out_is_just_zoomed():
    plain = solid((90, 90, 90))
    out = th.reframe_subject_right(plain)
    assert out.size[0] < 1280 and abs(out.size[0] / out.size[1] - 16 / 9) < 0.02


def test_chord_panel_is_drawn_before_the_title_so_the_title_is_in_front(tmp_path, monkeypatch):
    seen = {}
    real = th.draw_chord_panel

    def spy(canvas, labels, font_path):
        region = canvas.crop((50, 170, 700, 420))                 # where the big title will be drawn
        seen["white_before_title"] = sum(1 for px in region.getdata() if min(px) > 245)
        return real(canvas, labels, font_path)

    monkeypatch.setattr(th, "draw_chord_panel", spy)
    th.compose_thumbnail(solid((90, 90, 120)), "See Emily Play", "Pink Floyd", tmp_path / "t.jpg", chord_labels=["Am", "D", "G", "Em"])
    assert seen["white_before_title"] == 0                         # the title had not been drawn yet


def test_chord_panel_paints_the_top_right_and_none_without_chords(tmp_path):
    base = solid((60, 60, 60))
    plain = th.draw_chord_panel(base, [], None)
    assert plain is base
    out = th.draw_chord_panel(base, ["C", "G", "Am", "F"], None)
    box = out.crop((680, 36, 1240, 200))
    assert any(px != (60, 60, 60) for px in box.getdata())
    assert out.crop((0, 400, 600, 720)).getpixel((300, 300)) == (60, 60, 60)      # nothing elsewhere


def test_many_chords_fit_in_the_panel_region():
    labels = ["Gm7", "Em7", "Eb", "Gm", "Cm", "Am7", "D7", "Cm7", "F", "Bb", "Dm7", "F#", "Bbmaj7", "Ebmaj7", "D"]
    out = th.draw_chord_panel(solid((10, 10, 10)), labels, None)
    changed = [(x, y) for y in range(0, 720, 4) for x in range(0, 1280, 4) if out.getpixel((x, y)) != (10, 10, 10)]
    assert changed and min(x for x, _ in changed) >= 600 and max(y for _, y in changed) <= 400 and max(x for x, _ in changed) <= 1245


def test_unknown_chords_are_skipped_not_fatal(tmp_path):
    th.compose_thumbnail(solid((90, 90, 120)), "T", "A", tmp_path / "t.jpg", chord_labels=["N.C.", "Zzz"])      # no diagrams, no crash
    assert (tmp_path / "t.jpg").exists()


def test_a_short_title_is_capped_not_blown_up(tmp_path):
    from PIL import ImageDraw
    font, lines, size = th._fit_title(ImageDraw.Draw(solid((0, 0, 0))), "DEAD FLOWERS", 600, 390, None)
    assert size == th.TITLE_MAX_SIZE == 100


def test_the_title_stays_left_of_the_chord_panel(tmp_path):
    out = th.compose_thumbnail(solid((60, 60, 60)), "See Emily Play", "Pink Floyd", tmp_path / "t.jpg", chord_labels=["Am", "D", "G", "Em", "C"])
    from PIL import Image as _I
    with _I.open(out) as img:
        # no near-white title pixels in the panel columns below the tag (the diagrams' own lines are grey, not pure white)
        white = sum(1 for y in range(170, 330, 3) for x in range(700, 1240, 3) if min(img.getpixel((x, y))) > 250)
    assert white < 15


def _draw():
    from PIL import ImageDraw
    return ImageDraw.Draw(solid((0, 0, 0)))


def test_a_one_word_title_grows_to_fill_the_area():
    font, lines, size = th.layout_title(_draw(), "DREAMS", 600, 390, None)
    assert lines == ["DREAMS"] and th.TITLE_MAX_SIZE < size <= th.ONE_WORD_MAX_SIZE
    _f, _l, long_word = th.layout_title(_draw(), "SUPERCALIFRAGILISTICEXPIALIDOCIOUS", 600, 390, None)
    assert long_word <= th.ONE_WORD_MAX_SIZE                               # never overflows the width


def test_a_short_multi_word_title_stacks_on_two_lines():
    font, lines, size = th.layout_title(_draw(), "FREE BIRD", 600, 390, None)
    assert lines == ["FREE", "BIRD"] and size == th.TITLE_MAX_SIZE
    font, lines, size = th.layout_title(_draw(), "DEAD FLOWERS", 600, 390, None)
    assert lines == ["DEAD", "FLOWERS"]


def test_a_long_artist_keeps_the_full_size_on_two_lines():
    # owner, 2026-11-15: "Bob Seger & The Silver Bullet Band" had shrunk to 44 px on one line -- same size as the rest
    font, lines = th.layout_artist(_draw(), "BOB SEGER & THE SILVER BULLET BAND", 400, None)
    assert font.size == th.ARTIST_SIZE and lines == ["BOB SEGER & THE", "SILVER BULLET BAND"]
    assert all(_draw().textlength(l, font=font) <= th.ARTIST_MAX_WIDTH for l in lines)


def test_a_short_artist_stays_on_one_line_at_full_size():
    font, lines = th.layout_artist(_draw(), "NEIL YOUNG", 400, None)
    assert font.size == th.ARTIST_SIZE and lines == ["NEIL YOUNG"]


def test_the_artist_never_runs_off_the_bottom():
    top = 600                                                    # under a three-line title: two full-size lines won't fit
    font, lines = th.layout_artist(_draw(), "BOB SEGER & THE SILVER BULLET BAND", top, None)
    assert top + len(lines) * int(font.size * 1.05) <= th.ARTIST_BOTTOM
    assert all(_draw().textlength(l, font=font) <= th.ARTIST_MAX_WIDTH for l in lines)


def test_one_very_long_word_still_shrinks_to_fit():
    font, lines = th.layout_artist(_draw(), "SUPERCALIFRAGILISTICEXPIALIDOCIOUSBAND", 400, None)
    assert lines == ["SUPERCALIFRAGILISTICEXPIALIDOCIOUSBAND"] and font.size < th.ARTIST_SIZE
    assert _draw().textlength(lines[0], font=font) <= th.ARTIST_MAX_WIDTH


def test_compose_draws_a_long_artist_on_two_lines(tmp_path, monkeypatch):
    drawn = []
    real = th.ImageDraw.ImageDraw.text

    def spy(self, xy, text, *a, **kw):
        drawn.append((text, kw.get("font").size if kw.get("font") else None))
        return real(self, xy, text, *a, **kw)

    monkeypatch.setattr(th.ImageDraw.ImageDraw, "text", spy)
    th.compose_thumbnail(solid((90, 90, 120)), "Against the Wind", "Bob Seger & The Silver Bullet Band", tmp_path / "t.jpg")
    assert ("BOB SEGER & THE", th.ARTIST_SIZE) in drawn and ("SILVER BULLET BAND", th.ARTIST_SIZE) in drawn


def test_long_titles_still_wrap_and_shrink_unchanged():
    font, lines, size = th.layout_title(_draw(), "SORRY SEEMS TO BE THE HARDEST WORD", 600, 390, None)
    assert " ".join(lines) == "SORRY SEEMS TO BE THE HARDEST WORD" and size <= th.TITLE_MAX_SIZE


def test_chord_panel_geometry_and_the_title_stopping_short_of_it():
    assert th.chord_panel_geometry(9)[5] == 640 and th.chord_panel_geometry(5)[5] == 722      # left edges
    assert th.chord_panel_geometry(3)[0] == 3 and th.chord_panel_geometry(15)[0] == 5          # columns


def test_the_title_never_runs_into_a_dense_panel(tmp_path):
    out = th.compose_thumbnail(solid((40, 40, 40)), "Blackbird", "The Beatles", tmp_path / "t.jpg",
                               chord_labels=["G", "C", "Cm", "A", "A7", "G7", "Em", "D", "F"])
    with Image.open(out) as img:
        x0 = th.chord_panel_geometry(9)[5]
        white = sum(1 for y in range(160, 260, 2) for x in range(x0 - 20, x0 + 40, 2) if min(img.getpixel((x, y))) > 250)
    assert white == 0


def _song_images(folder, n=5, size=(1280, 720)):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", size, (40 + 30 * i, 60 + 20 * i, 90)).save(folder / f"img{i}.png")
    return folder


class Eyes(Claude):
    def create(self, **kw):
        self.calls.append(kw)
        usage = SimpleNamespace(input_tokens=2000, output_tokens=8)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)], usage=usage)









def _answer(count, pick, overrides=None):
    """Claude's compact answer: for each flag the list of pictures that show it. overrides = {picture number: {flag: True}}."""
    import json as _json
    flagged = {f: [] for f in th._FLAGS}
    for n, flags in (overrides or {}).items():
        for flag, on in flags.items():
            if on:
                flagged[flag].append(n)
    return _json.dumps({**flagged, "pick": pick})


def test_pick_song_image_shows_claude_the_grid_and_the_checklist(tmp_path):
    folder = _song_images(tmp_path / "images", 5)
    claude = Eyes(_answer(5, 1))
    picked, cost = th.pick_song_image(claude, "Blackbird", "The Beatles", "blackbird singing", folder)
    assert picked is not None and cost > 0
    sent = claude.calls[0]["messages"][0]["content"]
    assert sent[0]["type"] == "image"
    for needle in ("alcohol", "drugs", "weapon", "nudity", "readable words", "neon", "piano", "not a guitar", "too dark", "THUMBNAIL", "does NOT have to match"):
        assert needle in sent[1]["text"]
    assert "no alcohol, drugs, smoking or weapons" in th.build_prompt_request("T", "A", "x")


def test_the_code_drops_every_flagged_picture_even_if_claude_picked_it(tmp_path):
    folder = _song_images(tmp_path / "images", 5)
    ranked = sorted(th._usable_song_images(folder), key=lambda p: -th.background_score(Image.open(p)))
    # Claude picks 0 but flags it as having a piano: the code must not use it
    picked, _ = th.pick_song_image(Eyes(_answer(5, 0, {0: {"non_guitar_instrument": True}})), "T", "A", "x", folder)
    assert picked == ranked[1]
    for flag in ("alcohol_or_drink", "readable_text_or_signs", "drugs_or_smoking", "weapon_or_violence", "nudity", "dark_or_murky"):
        picked, _ = th.pick_song_image(Eyes(_answer(5, 2, {2: {flag: True}})), "T", "A", "x", folder)
        assert picked != ranked[2], flag


def test_no_clean_picture_unreadable_answer_or_failed_call_all_mean_generate_a_new_one(tmp_path):
    folder = _song_images(tmp_path / "images", 3)
    all_flagged = {n: {"readable_text_or_signs": True} for n in range(3)}
    assert th.pick_song_image(Eyes(_answer(3, 0, all_flagged)), "T", "A", "x", folder)[0] is None
    assert th.pick_song_image(Eyes("no idea"), "T", "A", "x", folder)[0] is None
    assert th.pick_song_image(Eyes('{"pick": 0}'), "T", "A", "x", folder)[0] is None            # no flags object: not trusted

    class Down:
        messages = None

        def __init__(self):
            self.messages = self

        def create(self, **kw):
            raise RuntimeError("down")

    assert th.pick_song_image(Down(), "T", "A", "x", folder) == (None, 0.0)


def test_a_song_with_one_picture_has_it_checked_too_and_no_pictures_means_no_call(tmp_path):
    one = _song_images(tmp_path / "one", 1)
    claude = Eyes(_answer(1, 0))
    assert th.pick_song_image(claude, "T", "A", "x", one)[0] is not None and len(claude.calls) == 1
    assert th.pick_song_image(Eyes(_answer(1, 0, {0: {"alcohol_or_drink": True}})), "T", "A", "x", one)[0] is None
    assert th.pick_song_image(claude, "T", "A", "x", tmp_path / "missing") == (None, 0.0) and len(claude.calls) == 1
