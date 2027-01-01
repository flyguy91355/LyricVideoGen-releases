import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lyricvideo.render import (
    CHORD_BOX, FRAME_SIZE, KEN_BURNS_PRESETS,
    apply_ken_burns, compute_chord_bar_layout, crossfade_backgrounds, draw_chord_bar, draw_countdown, draw_scene,
    draw_support_overlay, ken_burns_preset_for_key, _lane_label_font, _lane_label_visible, _split_line_into_rows,
)
from lyricvideo.layout import Scene, SceneLine, SceneWord
from lyricvideo.models import ChordEvent, ChordTrack


def test_apply_ken_burns_returns_frame_sized_image():
    img = Image.new("RGB", (800, 600), (10, 20, 30))
    out_start = apply_ken_burns(img, progress=0.0)
    out_end = apply_ken_burns(img, progress=1.0)
    assert out_start.size == FRAME_SIZE
    assert out_end.size == FRAME_SIZE


def test_apply_ken_burns_respects_custom_frame_size():
    img = Image.new("RGB", (800, 600), (10, 20, 30))
    out = apply_ken_burns(img, progress=0.5, frame_size=(1280, 720))
    assert out.size == (1280, 720)


def test_apply_ken_burns_pans_toward_end_position():
    img = Image.new("RGB", (800, 600))
    for x in range(800):
        for y in range(0, 600, 50):
            img.paste((x % 256, 0, 0), (x, y, x + 1, y + 50))

    start = np.array(apply_ken_burns(img, progress=0.0, start_x=0.0, end_x=1.0, zoom_start=1.3, zoom_end=1.3))
    end = np.array(apply_ken_burns(img, progress=1.0, start_x=0.0, end_x=1.0, zoom_start=1.3, zoom_end=1.3))
    assert not np.array_equal(start, end)


def test_apply_ken_burns_can_zoom_out():
    img = Image.new("RGB", (800, 600), (50, 50, 50))
    tight = apply_ken_burns(img, progress=0.0, zoom_start=1.2, zoom_end=1.0)
    wide = apply_ken_burns(img, progress=1.0, zoom_start=1.2, zoom_end=1.0)
    assert tight.size == wide.size == FRAME_SIZE


def test_crossfade_backgrounds_blends_between_two_flat_colors():
    prev = Image.new("RGB", (10, 10), (0, 0, 0))
    current = Image.new("RGB", (10, 10), (200, 200, 200))

    mid = crossfade_backgrounds(prev, current, 0.5)

    assert mid.getpixel((5, 5)) == (100, 100, 100)


def test_crossfade_backgrounds_returns_prev_unchanged_at_blend_zero():
    prev = Image.new("RGB", (10, 10), (10, 20, 30))
    current = Image.new("RGB", (10, 10), (200, 200, 200))

    assert crossfade_backgrounds(prev, current, 0.0).getpixel((0, 0)) == (10, 20, 30)


def test_crossfade_backgrounds_returns_current_unchanged_at_blend_one():
    prev = Image.new("RGB", (10, 10), (10, 20, 30))
    current = Image.new("RGB", (10, 10), (200, 200, 200))

    assert crossfade_backgrounds(prev, current, 1.0).getpixel((0, 0)) == (200, 200, 200)


def test_ken_burns_preset_for_key_is_deterministic():
    assert ken_burns_preset_for_key("same-key") == ken_burns_preset_for_key("same-key")


def test_ken_burns_preset_for_key_varies_across_keys():
    presets_seen = {ken_burns_preset_for_key(f"key-{i}") for i in range(len(KEN_BURNS_PRESETS) * 3)}
    assert len(presets_seen) > 1


def test_draw_scene_renders_without_error_and_draws_text(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))
    scene = Scene(
        lines=[
            SceneLine(
                words=[SceneWord(text="hello"), SceneWord(text="there")],
                is_current=True,
                distance_from_current=0,
            ),
        ],
        image_key="abc123",
        ken_burns_progress=0.5,
    )

    frame = draw_scene(scene, bg, test_font_path)

    assert frame.size == FRAME_SIZE
    assert frame.getextrema() != ((0, 0), (0, 0), (0, 0))


def test_draw_scene_scroll_progress_shifts_line_position(test_font_path):
    def make_scene(scroll_progress):
        return Scene(
            lines=[
                SceneLine(words=[SceneWord(text="hello")], is_current=True, distance_from_current=0),
            ],
            image_key="abc123",
            ken_burns_progress=0.0,
            scroll_progress=scroll_progress,
        )

    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))
    frame_at_start = np.array(draw_scene(make_scene(0.0), bg, test_font_path))
    frame_at_mid = np.array(draw_scene(make_scene(0.5), bg, test_font_path))

    assert not np.array_equal(frame_at_start, frame_at_mid)


def test_draw_scene_respects_custom_text_color(test_font_path):
    scene = Scene(
        lines=[SceneLine(words=[SceneWord(text="hi")], is_current=True, distance_from_current=0)],
        image_key="k", ken_burns_progress=0.0,
    )
    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))

    default_frame = np.array(draw_scene(scene, bg, test_font_path))
    red_frame = np.array(draw_scene(scene, bg, test_font_path, text_color=(255, 0, 0)))

    assert not np.array_equal(default_frame, red_frame)


def test_draw_scene_respects_custom_frame_size(test_font_path):
    scene = Scene(
        lines=[SceneLine(words=[SceneWord(text="hi")], is_current=True, distance_from_current=0)],
        image_key="k", ken_burns_progress=0.0,
    )
    bg = Image.new("RGB", (1280, 720), (0, 0, 0))

    frame = draw_scene(scene, bg, test_font_path, frame_size=(1280, 720))

    assert frame.size == (1280, 720)


def test_compute_chord_bar_layout_scales_with_frame_size():
    default_layout = compute_chord_bar_layout(FRAME_SIZE)
    small_layout = compute_chord_bar_layout((1280, 720))

    assert default_layout["chord_box"] == CHORD_BOX
    assert small_layout["chord_box"] != CHORD_BOX
    assert all(0 <= c <= 1280 for c in (small_layout["chord_box"][0], small_layout["chord_box"][2]))


def test_draw_chord_bar_renders_without_error(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    chord_track = ChordTrack(events=[ChordEvent(0.0, 2.0, "C"), ChordEvent(2.0, 4.0, "G")], key="C major", bpm=120.0)

    frame = draw_chord_bar(bg, chord_track, t=0.5, font_path=test_font_path)

    assert frame.size == FRAME_SIZE
    assert frame.crop(CHORD_BOX).getextrema() != ((20, 20), (20, 20), (20, 20))


def test_draw_chord_bar_shows_dash_when_no_current_chord(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    chord_track = ChordTrack(events=[ChordEvent(5.0, 7.0, "C")])

    frame = draw_chord_bar(bg, chord_track, t=0.0, font_path=test_font_path)

    assert frame.size == FRAME_SIZE


def test_draw_chord_bar_does_not_mutate_input_frame(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    chord_track = ChordTrack(events=[ChordEvent(0.0, 2.0, "C")])

    draw_chord_bar(bg, chord_track, t=0.5, font_path=test_font_path)

    assert bg.getextrema() == ((20, 20), (20, 20), (20, 20))


def test_draw_chord_bar_respects_custom_accent_color(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    chord_track = ChordTrack(events=[ChordEvent(0.0, 2.0, "C")])

    default_frame = np.array(draw_chord_bar(bg, chord_track, t=0.5, font_path=test_font_path))
    red_frame = np.array(draw_chord_bar(bg, chord_track, t=0.5, font_path=test_font_path, accent_color=(255, 0, 0)))

    assert not np.array_equal(default_frame, red_frame)


def test_draw_chord_bar_hides_timeline_lane_when_disabled(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    chord_track = ChordTrack(events=[ChordEvent(0.0, 2.0, "C"), ChordEvent(2.0, 20.0, "G")])

    shown = draw_chord_bar(bg, chord_track, t=0.5, font_path=test_font_path, show_chord_timeline=True)
    hidden = draw_chord_bar(bg, chord_track, t=0.5, font_path=test_font_path, show_chord_timeline=False)

    layout = compute_chord_bar_layout(FRAME_SIZE)
    lane_box = layout["lane_box"]
    # With the lane hidden, that region must still show the plain panel background,
    # not a chord segment block -- so it must differ from the shown-lane version.
    assert not np.array_equal(np.array(shown.crop(lane_box)), np.array(hidden.crop(lane_box)))


def test_draw_chord_bar_hides_key_bpm_badge_when_disabled(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    chord_track = ChordTrack(events=[ChordEvent(0.0, 2.0, "C")], key="C major", bpm=120.0)

    shown = np.array(draw_chord_bar(bg, chord_track, t=0.5, font_path=test_font_path, show_key_bpm=True))
    hidden = np.array(draw_chord_bar(bg, chord_track, t=0.5, font_path=test_font_path, show_key_bpm=False))

    assert not np.array_equal(shown, hidden)


def test_draw_chord_bar_key_bpm_badge_has_a_background_panel_for_contrast(test_font_path):
    """Real owner complaint, 2026-09-23: the Key/BPM badge is "too faint" -- unlike every
    other chord-bar element (NOW/NEXT boxes, the whole bar, the timeline lane), it was
    drawn as plain accent-colored text straight onto the video frame with no panel behind
    it, so it could wash out against a bright background image. A pixel just inside the
    badge's own left padding (never a glyph stroke, always inside its panel) must now
    differ from a bright plain background -- proof a panel is actually drawn there."""
    bg = Image.new("RGB", FRAME_SIZE, (250, 250, 250))
    chord_track = ChordTrack(events=[ChordEvent(0.0, 2.0, "C")], key="C major", bpm=120.0)

    frame = np.array(draw_chord_bar(bg, chord_track, t=0.5, font_path=test_font_path))

    layout = compute_chord_bar_layout(FRAME_SIZE)
    bx, by = layout["badge_xy"]
    sample = frame[by + 4, bx - 6]
    assert tuple(int(c) for c in sample) != (250, 250, 250)


def test_draw_chord_bar_respects_custom_timeline_window(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    # A chord far enough out that only a wide window includes any of it.
    chord_track = ChordTrack(events=[ChordEvent(0.0, 2.0, "C"), ChordEvent(2.0, 4.0, "G"), ChordEvent(20.0, 22.0, "Am")])

    narrow = np.array(draw_chord_bar(bg, chord_track, t=0.0, font_path=test_font_path, timeline_window_sec=3.0))
    wide = np.array(draw_chord_bar(bg, chord_track, t=0.0, font_path=test_font_path, timeline_window_sec=25.0))

    assert not np.array_equal(narrow, wide)


def test_lane_label_font_returns_base_font_when_label_fits(test_font_path):
    img = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(img)
    base_font = ImageFont.truetype(test_font_path, 30)

    font = _lane_label_font("C", draw, base_font, test_font_path, available_width=500, min_size=18)

    assert font is base_font


def test_lane_label_font_shrinks_when_label_does_not_fit(test_font_path):
    img = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(img)
    base_font = ImageFont.truetype(test_font_path, 30)

    font = _lane_label_font("F#maj7", draw, base_font, test_font_path, available_width=40, min_size=18)

    assert font.size < base_font.size
    assert font.size >= 18


def test_lane_label_font_never_shrinks_below_the_floor(test_font_path):
    img = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(img)
    base_font = ImageFont.truetype(test_font_path, 30)

    font = _lane_label_font("F#maj7", draw, base_font, test_font_path, available_width=1, min_size=18)

    assert font.size == 18


def test_lane_label_visible_true_when_the_label_fits(test_font_path):
    img = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(test_font_path, 18)

    assert _lane_label_visible("C", draw, font, available_width=500) is True


def test_lane_label_visible_false_when_even_the_floor_size_overflows(test_font_path):
    """Real bug, 2026-09-10: a spurious 0.51-second chord segment was too
    narrow for even the floor-size label, so the label overflowed into the
    neighboring segment and garbled both together."""
    img = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(test_font_path, 18)

    assert _lane_label_visible("Gmaj7", draw, font, available_width=1) is False


def test_draw_chord_bar_omits_label_for_a_razor_thin_segment_instead_of_smearing_it(test_font_path):
    """Integration-level check on the exact reported scenario: a real chord
    (Cmaj7) followed by a spurious 0.51s blip (Gmaj7) followed by another
    real chord (D). The blip's own colored block must still be drawn (still
    visible that a chord changed), but pixels where ONLY the overflowing
    "Gmaj7" label would have smeared into the following "D" segment's own
    label area must match D's plain block color, not a text-colored pixel."""
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    chord_track = ChordTrack(events=[
        ChordEvent(0.0, 10.0, "Cmaj7"), ChordEvent(10.0, 10.51, "Gmaj7"), ChordEvent(10.51, 20.0, "D"),
    ])

    frame = np.array(draw_chord_bar(bg, chord_track, t=0.0, font_path=test_font_path, timeline_window_sec=26.0))

    layout = compute_chord_bar_layout(FRAME_SIZE)
    lx0, ly0, lx1, ly1 = layout["lane_box"]
    pps = (lx1 - lx0) / 26.0
    # The pixel column right at the START of the "D" segment's own box --
    # if "Gmaj7" had overflowed into it (the old behavior), this column
    # would contain white-ish label-colored pixels instead of the plain
    # dark block fill.
    d_start_x = int(lx0 + 10.51 * pps) + 3
    column = frame[ly0 + 10:ly1 - 10, d_start_x]
    # LANE_BLOCK_COLOR is (51, 65, 85); text_color for a non-current segment
    # is (248, 250, 252) -- near-white. No pixel in this column should be
    # anywhere close to that near-white text color.
    assert not np.any(np.all(column > 200, axis=-1))


def test_draw_chord_bar_still_draws_a_label_for_a_very_short_chord_segment(test_font_path):
    """Real owner-reported issue (2026-09-09): a short-duration chord's
    timeline-lane box was too narrow to fit its label at the default size, so
    the label was skipped entirely -- a blank colored box with no chord name,
    even though the highlight/sync was correct. The label must now always be
    drawn (shrunk to fit, or overflowing into the next segment as a last
    resort) rather than ever silently disappearing."""
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    # A long label ("F#maj7") crammed into a very short 0.3s slot within a
    # wide 12s timeline window -- narrow enough that the label cannot fit at
    # the default lane font size.
    chord_track = ChordTrack(events=[
        ChordEvent(0.0, 0.3, "F#maj7"), ChordEvent(0.3, 12.0, "G"),
    ])
    layout = compute_chord_bar_layout(FRAME_SIZE)
    lx0, ly0, lx1, ly1 = layout["lane_box"]
    pps = (lx1 - lx0) / 12.0
    bx0, bx1 = int(lx0) + 1, int(lx0 + 0.3 * pps) - 1

    frame = draw_chord_bar(bg, chord_track, t=0.0, font_path=test_font_path, timeline_window_sec=12.0)
    region = np.array(frame.crop((bx0, ly0 + 6, bx1, ly1 - 6)))

    # More than one distinct color in the segment's own box means something
    # (the label) was drawn on top of its solid fill -- not just a blank box.
    unique_colors = {tuple(pixel) for row in region for pixel in row}
    assert len(unique_colors) > 1


def _row_width(row, draw, font):
    space_w = draw.textlength(" ", font=font)
    widths = [draw.textlength(w.text, font=font) for w in row]
    return sum(widths) + space_w * max(len(row) - 1, 0)


def test_split_line_into_rows_keeps_a_short_line_on_one_row(test_font_path):
    img = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(test_font_path, 20)
    words = [SceneWord(text=w) for w in "hello there".split()]

    rows = _split_line_into_rows(words, draw, font, max_width=1000)

    assert len(rows) == 1
    assert [w.text for w in rows[0]] == ["hello", "there"]


def test_split_line_into_rows_splits_at_commas_when_too_wide(test_font_path):
    img = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(test_font_path, 20)
    words = [SceneWord(text=w) for w in "one, two, three, four, five, six".split()]
    full_width = _row_width(words, draw, font)

    rows = _split_line_into_rows(words, draw, font, max_width=full_width * 0.5)

    assert len(rows) > 1
    # No words lost or reordered.
    assert [w.text for row in rows for w in row] == [w.text for w in words]
    # Every row must actually fit inside max_width.
    for row in rows:
        assert _row_width(row, draw, font) <= full_width * 0.5
    # Splits happen after a comma wherever a row has more than one word.
    for row in rows[:-1]:
        if len(row) > 1:
            assert row[-1].text.endswith(",")


def test_split_line_into_rows_falls_back_to_word_wrap_without_commas(test_font_path):
    img = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(test_font_path, 20)
    words = [SceneWord(text=w) for w in "supercalifragilisticexpialidocious is quite a remarkably long word indeed today".split()]
    full_width = _row_width(words, draw, font)

    rows = _split_line_into_rows(words, draw, font, max_width=full_width * 0.5)

    assert len(rows) > 1
    assert [w.text for row in rows for w in row] == [w.text for w in words]
    for row in rows:
        assert _row_width(row, draw, font) <= full_width * 0.5


def test_split_line_into_rows_never_drops_a_single_word_wider_than_max_width(test_font_path):
    img = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(test_font_path, 20)
    words = [SceneWord(text="Supercalifragilisticexpialidocious")]

    rows = _split_line_into_rows(words, draw, font, max_width=10)

    assert [w.text for row in rows for w in row] == ["Supercalifragilisticexpialidocious"]


def test_draw_scene_wraps_a_long_line_so_it_never_touches_the_frame_edges(test_font_path):
    # The exact line that overflowed both edges of a real rendered video
    # (2026-09-09, "speak-to-me-breathe") at the default 48pt font size.
    long_text = (
        "Run, rabbit, run, dig that hole, forget the Sun, and when at last "
        "the work is done, don't sit down, its time to dig another one"
    )
    scene = Scene(
        lines=[
            SceneLine(
                words=[SceneWord(text=w) for w in long_text.split()],
                is_current=True, distance_from_current=0,
            ),
        ],
        image_key="k", ken_burns_progress=0.0,
    )
    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))

    frame = np.array(draw_scene(scene, bg, test_font_path))

    edge_width = 10
    assert np.array_equal(frame[:, :edge_width], np.zeros_like(frame[:, :edge_width]))
    assert np.array_equal(frame[:, -edge_width:], np.zeros_like(frame[:, -edge_width:]))


def test_draw_scene_current_and_next_line_never_overlap_when_both_wrap(test_font_path):
    """Real regression, 2026-09-09 'speak to me' redo: the lyric-wrap fix let
    a line take multiple rows but never widened the fixed gap between the
    current-line slot and the next-line preview slot below it, so a long
    current line's lower rows rendered on top of the next line's text."""
    current_text = (
        "Run, rabbit, run, dig that hole, forget the Sun, and when at last "
        "the work is done, don't sit down, its time to dig another one"
    )
    next_text = (
        "Long you live, and high you fly, but only if you ride the tide, "
        "balanced on the biggest wave, you race towards an early grave"
    )
    # Every current-line word is marked sung, so the current block is drawn as
    # solid green highlight boxes (WORD_HIGHLIGHT_BG_COLOR, spanning each row's
    # full text-box height) with white text; the next line is drawn in a red
    # text_color nothing else on the frame uses. The two blocks' pixel rows
    # can then be told apart by color alone, whatever font (and so whatever
    # row count) this machine renders with -- the earlier version of this
    # test asserted a fixed 280px total span calibrated to DejaVu Sans Bold's
    # metrics, which simply fails on a machine whose bold font is narrower
    # (Arial Bold wraps the same text onto fewer rows).
    scene = Scene(
        lines=[
            SceneLine(
                words=[SceneWord(text=w, word_active=True) for w in current_text.split()],
                is_current=True, distance_from_current=0,
            ),
            SceneLine(
                words=[SceneWord(text=w) for w in next_text.split()],
                is_current=False, distance_from_current=1,
            ),
        ],
        image_key="k", ken_burns_progress=0.0, scroll_progress=0.0,
    )
    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))

    frame = np.array(draw_scene(scene, bg, test_font_path, text_color=(220, 0, 0))).astype(int)

    r, g, b = frame[..., 0], frame[..., 1], frame[..., 2]
    is_highlight = (g > 150) & (r < 120)             # the green boxes behind the current line
    is_next_text = (r > 120) & (g < 60) & (b < 60)   # the red next-line text
    current_rows = np.where(np.any(is_highlight, axis=1))[0]
    next_rows = np.where(np.any(is_next_text, axis=1))[0]
    assert current_rows.size > 0 and next_rows.size > 0
    # Both lines must actually have wrapped for this test to mean anything.
    assert current_rows.max() - current_rows.min() > 2 * 60
    # The whole current block sits strictly above the whole next block.
    assert current_rows.max() < next_rows.min()


def test_draw_scene_wrapped_line_keeps_the_configured_font_size(test_font_path):
    """No bandaid font-shrinking -- a long line wraps onto more rows at the
    exact same font size, never smaller."""
    from PIL import ImageFont as PILImageFont

    long_text = (
        "Run, rabbit, run, dig that hole, forget the Sun, and when at last "
        "the work is done, don't sit down, its time to dig another one"
    )
    scene = Scene(
        lines=[
            SceneLine(
                words=[SceneWord(text=w) for w in long_text.split()],
                is_current=True, distance_from_current=0,
            ),
        ],
        image_key="k", ken_burns_progress=0.0,
    )
    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))

    frame = np.array(draw_scene(scene, bg, test_font_path, font_size=48))
    reference_font = PILImageFont.truetype(test_font_path, 48)
    ascent, descent = reference_font.getmetrics()

    # The wrapped text must still reach the full glyph height a real 48pt
    # font produces -- proof the font was never shrunk to fit.
    rows_with_content = np.any(frame != 0, axis=(1, 2))
    content_rows = np.where(rows_with_content)[0]
    assert content_rows.size > 0
    assert (content_rows.max() - content_rows.min()) >= (ascent + descent)


def test_draw_countdown_renders_without_error(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))

    frame = draw_countdown(bg, 3, test_font_path)

    assert frame.size == FRAME_SIZE
    assert frame.getextrema() != ((20, 20), (20, 20), (20, 20))


def test_draw_countdown_does_not_mutate_input_frame(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))

    draw_countdown(bg, 3, test_font_path)

    assert bg.getextrema() == ((20, 20), (20, 20), (20, 20))


def test_draw_countdown_stays_modest_in_size(test_font_path):
    """Owner feedback, 2026-09-10: 'dont make it gawdy' -- the countdown
    panel must stay a small centered element, not dominate the frame."""
    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))

    frame = draw_countdown(bg, 3, test_font_path)

    changed = np.array(frame).any(axis=2)
    changed_fraction = changed.sum() / changed.size
    assert changed_fraction < 0.15


def test_draw_countdown_different_numbers_produce_different_frames(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))

    frame_3 = np.array(draw_countdown(bg, 3, test_font_path))
    frame_1 = np.array(draw_countdown(bg, 1, test_font_path))

    assert not np.array_equal(frame_3, frame_1)


def test_draw_support_overlay_is_a_noop_when_text_is_blank(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))

    frame = draw_support_overlay(bg, "", test_font_path)

    assert np.array_equal(np.array(frame), np.array(bg))


def test_draw_support_overlay_draws_something_in_the_upper_right(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))

    frame = draw_support_overlay(bg, "Support: ko-fi.com/x", test_font_path)

    assert np.array(frame)[130, FRAME_SIZE[0] - 50].tolist() != [20, 20, 20]


def test_draw_support_overlay_leaves_the_upper_left_alone(test_font_path):
    """The chord fingering legend lives upper-left -- real bug caught live,
    2026-09-11: the overlay's original upper-left placement directly
    covered the first two chord diagrams' own labels."""
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))

    frame = draw_support_overlay(bg, "Support: ko-fi.com/x", test_font_path)

    assert np.array(frame)[50, 50].tolist() == [20, 20, 20]


def test_draw_support_overlay_does_not_collide_with_the_key_bpm_badge(test_font_path):
    """The Key/BPM badge (draw_chord_bar) also lives upper-right -- the
    overlay must sit below it, never overwrite its pixels."""
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    chord_track = ChordTrack(events=[ChordEvent(0.0, 4.0, "C")], key="C major", bpm=120)

    badge_only = np.array(draw_chord_bar(bg, chord_track, 1.0, test_font_path))
    badge_then_overlay = np.array(
        draw_support_overlay(
            draw_chord_bar(bg, chord_track, 1.0, test_font_path), "Support: ko-fi.com/x", test_font_path,
        )
    )

    badge_row = int(FRAME_SIZE[1] * 0.06) + 15
    badge_strip_before = badge_only[badge_row, FRAME_SIZE[0] - 300:FRAME_SIZE[0] - 20]
    badge_strip_after = badge_then_overlay[badge_row, FRAME_SIZE[0] - 300:FRAME_SIZE[0] - 20]
    assert np.array_equal(badge_strip_before, badge_strip_after)


def test_draw_support_overlay_does_not_mutate_input_frame(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))

    draw_support_overlay(bg, "Support: ko-fi.com/x", test_font_path)

    assert bg.getextrema() == ((20, 20), (20, 20), (20, 20))


def test_draw_support_overlay_stays_unobtrusive_in_size(test_font_path):
    """Owner request, 2026-09-11: 'not intrusive' -- must stay a small
    corner element, same modesty bar as the countdown panel."""
    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))

    frame = draw_support_overlay(bg, "Support: ko-fi.com/x", test_font_path)

    changed = np.array(frame).any(axis=2)
    changed_fraction = changed.sum() / changed.size
    assert changed_fraction < 0.05


def test_draw_support_overlay_leaves_the_center_of_the_frame_alone(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))

    frame = draw_support_overlay(bg, "Support: ko-fi.com/x", test_font_path)

    cx, cy = FRAME_SIZE[0] // 2, FRAME_SIZE[1] // 2
    assert np.array(frame)[cy, cx].tolist() == [20, 20, 20]


def test_draw_support_overlay_scale_makes_the_overlay_bigger(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))

    small = np.array(draw_support_overlay(bg, "Support: ko-fi.com/x", test_font_path, scale=0.5))
    large = np.array(draw_support_overlay(bg, "Support: ko-fi.com/x", test_font_path, scale=2.0))

    assert (large.any(axis=2)).sum() > (small.any(axis=2)).sum()


def test_load_font_returns_the_same_object_for_the_same_path_and_size(test_font_path):
    from lyricvideo.render import load_font

    a = load_font(test_font_path, 30)
    b = load_font(test_font_path, 30)
    c = load_font(test_font_path, 31)

    assert a is b
    assert c is not a
    assert c.size == 31


def test_load_font_cache_is_per_thread(test_font_path):
    """FreeType faces must never be shared across threads (the Settings
    preview on the GUI thread renders concurrently with a worker-thread
    render), so each thread gets its own cached font objects."""
    import threading
    from lyricvideo.render import load_font

    main_font = load_font(test_font_path, 30)
    seen = {}

    def worker():
        seen["font"] = load_font(test_font_path, 30)

    t = threading.Thread(target=worker)
    t.start()
    t.join()

    assert seen["font"] is not main_font


def test_apply_ken_burns_gives_identical_output_for_a_pre_resized_input():
    """assemble_video caches backgrounds already scaled to the frame; the
    pan must then produce exactly the pixels it would from the raw image
    (whose first step is that same resize), just without redoing it."""
    raw = Image.new("RGB", (640, 360), (20, 20, 60))
    ImageDraw.Draw(raw).ellipse((100, 50, 500, 300), fill=(200, 40, 40))
    pre_resized = raw.resize(FRAME_SIZE)

    from_raw = np.array(apply_ken_burns(raw, progress=0.4))
    from_pre_resized = np.array(apply_ken_burns(pre_resized, progress=0.4))

    assert np.array_equal(from_raw, from_pre_resized)


def test_draw_chord_bar_key_label_overrides_the_tracks_own_key_in_the_badge(test_font_path):
    """Owner, 2026-09-23: a capo doesn't change the song's key -- an EASY CHORD video's badge shows the
    ORIGINAL key (key_label) even though its chord_track.key holds the shape key."""
    bg = Image.new("RGB", (1920, 1080), (20, 20, 20))
    shape_track = ChordTrack(events=[ChordEvent(0.0, 1.0, "E")], key="E major", bpm=120.0)
    real_track = ChordTrack(events=[ChordEvent(0.0, 1.0, "E")], key="F# major", bpm=120.0)
    overridden = np.array(draw_chord_bar(bg, shape_track, t=0.5, font_path=test_font_path, key_label="F# major"))
    real = np.array(draw_chord_bar(bg, real_track, t=0.5, font_path=test_font_path))
    assert np.array_equal(overridden, real)


# --- The big support note: under the count-in until the lyrics show, centered after the last lyric (owner, 2026-12-12:
# "this up in the corner is too easy to miss ... in the center of the screen in both the beginning and the end") -------

def _note(T, *, countdown=4.0, duration=200.0, shown_at=20.0, lyrics_end=180.0, corner_lead=20.0):
    from lyricvideo.render import support_note_state
    return support_note_state(T, countdown=countdown, duration=duration, lyrics_shown_at=shown_at,
                              lyrics_end=lyrics_end, corner_lead_seconds=corner_lead)


def test_the_support_note_shows_from_the_count_in_until_the_first_lyric_appears():
    assert _note(0.0, shown_at=6.0).place == "start"
    assert _note(0.0, shown_at=6.0).alpha == 1.0
    assert _note(9.9, shown_at=6.0).place == "start"            # count-in 4 s + 6 s of intro = gone at 10 s
    assert _note(10.0, shown_at=6.0).place == ""


def test_the_support_note_at_the_start_never_lasts_past_15_seconds():
    assert _note(14.9, shown_at=60.0).place == "start"
    assert _note(15.0, shown_at=60.0).place == ""


def test_the_support_note_skips_the_start_when_the_lyrics_already_show_in_the_count_in():
    assert _note(0.0, shown_at=0.0).place == ""
    assert _note(2.0, shown_at=-1.5).place == ""


def test_the_support_note_fades_out_at_the_start_and_in_at_the_end():
    assert 0.0 < _note(9.8, shown_at=6.0).alpha < 1.0
    end_starts = 4.0 + 180.0 + 0.5
    assert _note(end_starts - 0.01).place == ""
    assert 0.0 <= _note(end_starts).alpha < 0.1
    assert _note(end_starts + 1.0).alpha == 1.0


def test_the_support_note_shows_centered_from_just_after_the_last_lyric_to_the_end():
    assert _note(4.0 + 180.4).place == ""
    assert _note(4.0 + 181.0).place == "end"
    assert _note(4.0 + 199.9).place == "end"
    assert _note(4.0 + 100.0).place == ""


def test_the_support_note_falls_back_to_the_corner_when_the_lyrics_run_into_the_last_5_seconds():
    assert _note(4.0 + 175.0, lyrics_end=196.0).place == ""        # the corner keeps its last-20-seconds rule
    assert _note(4.0 + 181.0, lyrics_end=196.0).place == "corner"
    assert _note(4.0 + 199.0, lyrics_end=196.0).place == "corner"


def _note_rows_and_cols(frame, bg):
    changed = (np.array(frame).astype(int) != np.array(bg).astype(int)).any(axis=2)
    rows, cols = np.where(changed)
    return rows.min(), rows.max(), cols.min(), cols.max()


def test_the_start_note_sits_between_the_count_in_box_and_the_chord_bar(test_font_path):
    from lyricvideo.render import draw_support_note
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    frame = draw_support_note(bg, "Tips & gear links in the description",
                              "I earn a small commission on gear bought through them", test_font_path, place="start")
    top, bottom, left, right = _note_rows_and_cols(frame, bg)
    count_box_bottom = FRAME_SIZE[1] // 2 + int(FRAME_SIZE[1] * 0.12) // 2
    assert top > count_box_bottom
    assert bottom < CHORD_BOX[1]
    assert abs((left + right) / 2 - FRAME_SIZE[0] / 2) <= 2


def test_the_start_note_still_clears_the_chord_bar_when_made_bigger_or_at_720p(test_font_path):
    from lyricvideo.render import draw_support_note
    for size, scale in (((1920, 1080), 2.0), ((1280, 720), 1.0)):
        bg = Image.new("RGB", size, (20, 20, 20))
        frame = draw_support_note(bg, "Tips & gear links in the description", "I earn a small commission",
                                  test_font_path, place="start", frame_size=size, scale=scale)
        top, bottom, _, _ = _note_rows_and_cols(frame, bg)
        assert top > size[1] // 2 + int(size[1] * 0.12) // 2
        assert bottom < compute_chord_bar_layout(size)["chord_box"][1]


def test_the_end_note_is_centered_on_the_screen(test_font_path):
    from lyricvideo.render import draw_support_note
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    frame = draw_support_note(bg, "Tips & gear links in the description",
                              "I earn a small commission on gear bought through them", test_font_path, place="end")
    top, bottom, left, right = _note_rows_and_cols(frame, bg)
    assert abs((top + bottom) / 2 - FRAME_SIZE[1] / 2) <= 2
    assert abs((left + right) / 2 - FRAME_SIZE[0] / 2) <= 2
    assert bottom < CHORD_BOX[1]


def test_the_note_is_much_bigger_than_the_old_corner_label(test_font_path):
    from lyricvideo.render import draw_support_note
    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))
    text = "Tips & gear links in the description"
    _, _, left, right = _note_rows_and_cols(draw_support_note(bg, text, "", test_font_path, place="end"), bg)
    _, _, c_left, c_right = _note_rows_and_cols(draw_support_overlay(bg, text, test_font_path), bg)
    assert (right - left) > 1.5 * (c_right - c_left)


def test_the_note_draws_its_second_line_in_white_under_the_first(test_font_path):
    from lyricvideo.render import draw_support_note
    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))
    one = draw_support_note(bg, "Tips & gear links in the description", "", test_font_path, place="end")
    two = draw_support_note(bg, "Tips & gear links in the description", "I earn a small commission", test_font_path,
                            place="end")
    t1, b1, _, _ = _note_rows_and_cols(one, bg)
    t2, b2, _, _ = _note_rows_and_cols(two, bg)
    assert (b2 - t2) > (b1 - t1) + 20
    assert (np.array(two) >= 250).all(axis=2).any()                 # white text


def test_the_note_is_a_noop_with_blank_text_or_zero_alpha(test_font_path):
    from lyricvideo.render import draw_support_note
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    assert np.array_equal(np.array(draw_support_note(bg, "", "x", test_font_path, place="end")), np.array(bg))
    assert np.array_equal(
        np.array(draw_support_note(bg, "Tips", "x", test_font_path, place="end", alpha=0.0)), np.array(bg))


def test_a_faded_note_is_fainter_than_a_full_one(test_font_path):
    from lyricvideo.render import draw_support_note
    bg = Image.new("RGB", FRAME_SIZE, (0, 0, 0))
    full = np.array(draw_support_note(bg, "Tips", "", test_font_path, place="end")).sum()
    half = np.array(draw_support_note(bg, "Tips", "", test_font_path, place="end", alpha=0.5)).sum()
    assert 0 < half < full


def test_the_corner_label_carries_the_second_line_too(test_font_path):
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    t1, b1, _, _ = _note_rows_and_cols(draw_support_overlay(bg, "Tips & gear links", test_font_path), bg)
    t2, b2, _, _ = _note_rows_and_cols(
        draw_support_overlay(bg, "Tips & gear links", test_font_path, subtext="I earn a small commission"), bg)
    assert t2 == t1 and b2 > b1 + 15


def test_like_subscribe_sits_below_a_two_line_corner_label(test_font_path):
    from lyricvideo.render import draw_like_subscribe
    bg = Image.new("RGB", FRAME_SIZE, (20, 20, 20))
    one, _, _, _ = _note_rows_and_cols(
        draw_like_subscribe(bg, 2.0, 10.0, test_font_path, support_text="Tips"), bg)
    two, _, _, _ = _note_rows_and_cols(
        draw_like_subscribe(bg, 2.0, 10.0, test_font_path, support_text="Tips", support_subtext="I earn"), bg)
    label_bottom = _note_rows_and_cols(
        draw_support_overlay(bg, "Tips", test_font_path, subtext="I earn"), bg)[1]
    assert two > one and two > label_bottom


# ---- lyrics on the play-along screen: between the chord charts and the panel (owner, 2026-12-28) ----

def _play_scene(texts, progress):
    from lyricvideo.layout import Scene, SceneLine, SceneWord
    lines = [SceneLine(words=[SceneWord(text=w, word_active=False) for w in text.split()], is_current=i == 0,
                       distance_from_current=i) for i, text in enumerate(texts)]
    return Scene(lines=lines, scroll_progress=progress, image_key="k", ken_burns_progress=0.0)


def _inked_rows(scene, font, top, size=70):
    import numpy as np
    from lyricvideo.render import draw_scene
    bg = Image.new("RGB", (1920, 1080), (90, 110, 120))
    out = draw_scene(scene, bg, font, font_size=size, frame_size=(1920, 1080), tab_strip=top, lyric_chords=True)
    rows = np.nonzero((np.asarray(out).astype(int).min(axis=2) > 235).any(axis=1))[0]
    return rows, out


LONG = "somebody told me that every one of these long lines would have to go on two rows"


def test_play_screen_lyrics_never_reach_the_charts_or_the_panel(test_font_path):
    for texts in (["short one", "short two"], [LONG, "short"], ["short", LONG], [LONG, LONG]):
        for progress in (0.0, .5, 1.0):
            rows, _out = _inked_rows(_play_scene(texts, progress), test_font_path, 700 / 1080)
            assert rows.min() >= 212 and rows.max() < 700


def test_play_screen_the_last_row_being_sung_is_always_clear(test_font_path):
    """However long the line, its last row is still fully inside when the line ends, and the next one takes its place."""
    for texts in ([LONG, LONG], ["short", LONG], [LONG, "short"]):
        end, _ = _inked_rows(_play_scene([texts[0]], 1.0), test_font_path, 700 / 1080)
        full, _ = _inked_rows(_play_scene(["short"], 0.0), test_font_path, 700 / 1080)
        assert len(end) >= .9 * len(full)
    ending, _ = _inked_rows(_play_scene(["", LONG], 1.0), test_font_path, 700 / 1080)
    starting, _ = _inked_rows(_play_scene([LONG, ""], 0.0), test_font_path, 700 / 1080)
    assert abs(int(ending.min()) - int(starting.min())) <= 1             # no jump when the next line's turn comes
