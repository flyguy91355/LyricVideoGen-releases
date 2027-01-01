"""A live, synthetic preview of what the current Settings will actually look like
in a rendered frame -- no real song, no network, no AI image. Rendered at the
owner's chosen output resolution (so absolute pixel sizes like chord_now_size stay
proportionally correct) and then downscaled to a small on-screen thumbnail."""

from __future__ import annotations

import customtkinter as ctk
from PIL import Image

from .chord_diagram import draw_chord_legend
from .bars import Bars
from .layout import ChordMark, Scene, SceneLine, SceneWord
from .models import ChordEvent, ChordTrack, current_chord_at
from .pipeline import ordered_unique_chords, resolve_font
from .melody_tab import Section
from .bass_part import BassNote, BassPart
from .guitar_part import GuitarPart
from .guitar_neck import draw_guitar_neck, neck_shows_lead
from .chord_cards import ChordCards
from .play_screen import PlayScreen, font_file, solo_spans
from .render import WITH_NECK, draw_chord_bar, draw_scene
from .settings import Settings
from .tab_strip import TabNote, draw_tab_strip
from .time_signature import SongTime

PREVIEW_FRAME_SIZE = (480, 270)  # 16:9, matches every RESOLUTIONS option's aspect

_PREVIEW_SCENE = Scene(
    lines=[
        SceneLine(
            words=[SceneWord(text="Sample", word_active=True), SceneWord(text="lyric", word_active=False)],
            is_current=True,
            distance_from_current=0,
            chords=[ChordMark(0, 0.0, "G"), ChordMark(1, 0.0, "D")],    # drawn only with the chord-names box on
        ),
    ],
    image_key="settings-preview",
    ken_burns_progress=0.3,
)

_PREVIEW_CHORD_TRACK = ChordTrack(
    events=[ChordEvent(0.0, 4.0, "G"), ChordEvent(4.0, 8.0, "D"), ChordEvent(8.0, 12.0, "Am")],
    key="G major",
    bpm=120.0,
)
_PREVIEW_TIME = 1.0  # inside the first event -- NOW=G, NEXT=D
# A few sample notes for the melody tab strip, around _PREVIEW_TIME (G-major melody on the high strings).
_PREVIEW_TAB_SECTIONS = [Section(0.0, 12.0, "melody")]
_PREVIEW_TAB_NOTES = [TabNote(0.4 + 0.5 * i, 0.8 + 0.5 * i, string, fret, "melody")
                      for i, (string, fret) in enumerate([(1, 3), (0, 0), (0, 3), (0, 2), (1, 3), (1, 1), (2, 0), (1, 0)])]
_PREVIEW_SONG_TIME = SongTime(Bars([(0.5 * i, i % 4 + 1) for i in range(41)], 4, 1.0), "4/4")
_PREVIEW_BASS = BassPart([BassNote(0.5 * i, 0.5 * i + 0.45, midi) for i, midi in enumerate([31, 31, 38, 31, 35, 31, 38, 31] * 2)])
# down, down-up, up, down-up: enough bars of it to count as a pattern
_PREVIEW_GUITAR = GuitarPart([], [2.0 * bar + s for bar in range(10) for s in (0, .5, .75, 1.25, 1.5, 1.75)], [(0.0, 20.0)])


def render_preview_frame(settings: Settings, preview_size: tuple[int, int] = PREVIEW_FRAME_SIZE) -> Image.Image:
    """Draws the synthetic sample scene/chord track at the resolution `settings`
    actually specifies (so font/box sizes are proportionally correct), then
    downscales to `preview_size` for on-screen display."""
    render_kwargs = settings.render_kwargs()
    frame_size = render_kwargs["frame_size"]
    font_path = resolve_font(settings.font_path)       # exactly the font a real render uses; a moved font never raises here

    background = Image.new("RGB", frame_size, (30, 30, 40))  # same fallback color assemble.py uses
    tab_strip = settings.show_melody_tab
    neck = tab_strip and settings.show_guitar_neck
    play = settings.show_play_screen
    layout = WITH_NECK if neck else tab_strip
    if play:
        notes = _PREVIEW_TAB_NOTES
        screen = PlayScreen(
            _PREVIEW_CHORD_TRACK, notes, _PREVIEW_SONG_TIME, font_path,
            prefer_flats=settings.prefer_flats, show_neck=settings.show_neck_row,
            show_badge=render_kwargs["show_key_bpm"], frame_size=frame_size, accent_color=render_kwargs["accent_color"],
            panel_color=render_kwargs["panel_color"], lead_times=solo_spans(notes), guitar=_PREVIEW_GUITAR,
            show_strums=settings.show_strum_pattern, bass=_PREVIEW_BASS if settings.show_bass_tab else None,
            show_guitar=settings.show_guitar_tab, show_melody=settings.show_melody_row,
        )
        layout = screen.top_frac
    frame = draw_scene(
        _PREVIEW_SCENE, background, font_path,
        font_size=render_kwargs["play_lyric_size" if play else "lyric_size"], text_color=render_kwargs["text_color"], frame_size=frame_size,
        tab_strip=layout, lyric_chords=render_kwargs["show_lyric_chords"],
        lyric_chord_color=render_kwargs["lyric_chord_color"],
    )
    current = current_chord_at(_PREVIEW_CHORD_TRACK, _PREVIEW_TIME)
    if play:
        frame = screen.draw(frame, _PREVIEW_TIME, current.label if current else None)
        if render_kwargs["show_chord_legend"]:
            frame = ChordCards(
                _PREVIEW_CHORD_TRACK, font_file("Medium", font_path), frame_size=frame_size,
                accent_color=render_kwargs["accent_color"], panel_color=render_kwargs["panel_color"],
                panel_alpha=render_kwargs["chord_diagram_panel_alpha"], scale=render_kwargs["chord_legend_scale"],
            ).draw(frame, _PREVIEW_TIME)
        tab_strip = neck = False
    else:
        frame = draw_chord_bar(
            frame, _PREVIEW_CHORD_TRACK, _PREVIEW_TIME, font_path,
            frame_size=frame_size, accent_color=render_kwargs["accent_color"],
            dim_text_color=render_kwargs["dim_text_color"], panel_color=render_kwargs["panel_color"],
            panel_alpha=render_kwargs["panel_alpha"], chord_now_size=render_kwargs["chord_now_size"],
            chord_next_size=render_kwargs["chord_next_size"], show_chord_timeline=render_kwargs["show_chord_timeline"],
            show_key_bpm=render_kwargs["show_key_bpm"], timeline_window_sec=render_kwargs["timeline_window_sec"],
            tab_strip=layout,
        )
    if not play:
        frame = draw_chord_legend(
            frame, ordered_unique_chords(_PREVIEW_CHORD_TRACK), current.label if current is not None else None,
            font_path, frame_size=frame_size, show_chord_legend=render_kwargs["show_chord_legend"],
            size_scale=render_kwargs["chord_legend_scale"],
            accent_color=render_kwargs["accent_color"], text_color=render_kwargs["text_color"],
            dim_text_color=render_kwargs["dim_text_color"], panel_color=render_kwargs["panel_color"],
            panel_alpha=render_kwargs["chord_diagram_panel_alpha"],
        )
    if tab_strip:
        frame = draw_tab_strip(frame, _PREVIEW_TAB_NOTES, _PREVIEW_TAB_SECTIONS, _PREVIEW_TIME, font_path,
                               frame_size=frame_size, accent_color=render_kwargs["accent_color"],
                               panel_color=render_kwargs["panel_color"], slim=neck)
    if neck:                   # as in a video: the chord while sung, a solo's notes (assemble.py)
        chord = None if neck_shows_lead(_PREVIEW_TAB_SECTIONS, _PREVIEW_TIME) else (current.label if current else None)
        frame = draw_guitar_neck(frame, [n for n in _PREVIEW_TAB_NOTES if n.part == "lead"], _PREVIEW_TIME, font_path,
                                 key=_PREVIEW_CHORD_TRACK.key, prefer_flats=settings.prefer_flats,
                                 frame_size=frame_size, accent_color=render_kwargs["accent_color"],
                                 panel_color=render_kwargs["panel_color"], chord=chord,
                                 chord_color=render_kwargs["lyric_chord_color"])
    if frame.size != preview_size:
        frame = frame.resize(preview_size, Image.LANCZOS)
    return frame


class SettingsPreviewFrame(ctk.CTkFrame):
    """Fixed-size pane showing the live preview frame. Widget construction stays
    manually/visually verified (this project's existing testing-constraint
    precedent for GUI code) -- render_preview_frame() above carries the real,
    unit-tested logic."""

    def __init__(self, master, settings: Settings, **kwargs):
        super().__init__(master, **kwargs)
        self._image_label = ctk.CTkLabel(self, text="")
        self._image_label.pack(padx=8, pady=8)
        self._current_image: ctk.CTkImage | None = None  # kept alive -- CTkLabel holds no reference of its own
        self.update_preview(settings)

    def update_preview(self, settings: Settings) -> None:
        frame = render_preview_frame(settings)
        self._current_image = ctk.CTkImage(light_image=frame, dark_image=frame, size=frame.size)
        self._image_label.configure(image=self._current_image)
