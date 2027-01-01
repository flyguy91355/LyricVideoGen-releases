"""CustomTkinter Settings panel, styled after LyricChord's own, bound to a Settings
object. Widget construction stays manually/visually verified (this project's
existing testing-constraint precedent for GUI code); values_to_settings() below is
the one piece of real logic here and is unit-tested directly."""

from __future__ import annotations

import re
import tkinter as tk
from pathlib import Path
from collections.abc import Callable
from dataclasses import asdict
from tkinter import colorchooser, filedialog, messagebox
from typing import Optional

import customtkinter as ctk

from .settings import ENCODERS, FPS_OPTIONS, RESOLUTIONS, Settings, hex_to_rgb
from .youtube_schedule import evenly_spaced_upload_times, format_upload_times

# A leading dot (".5") and a decimal comma ("0,5") both count: the old pattern needed a digit before the point, so ".3"
# read as 3 and clamped to the slider's maximum (issue #7 review).
_NUMBER_RE = re.compile(r"-?(?:\d+(?:[.,]\d*)?|[.,]\d+)")


def _parse_clamped_float(text: str, lo: float, hi: float) -> float:
    """Pulls a number out of user-typed entry-box text -- tolerating a stray
    unit suffix like '%' or 's' -- and clamps it into [lo, hi]. Falls back to
    lo on completely unparseable input rather than raising: a typo in the
    box must never crash the GUI."""
    match = _NUMBER_RE.search(text)
    if not match:
        return lo
    return min(max(float(match.group().replace(",", ".")), lo), hi)


def _parse_percent_of_255(text: str) -> float:
    """The two 0-255 opacity sliders SHOW a percent ("58%"), so a typed number is a percent too: 80 -> 204."""
    return float(round(_parse_clamped_float(text, 0, 100) * 255 / 100))

_INT_FIELDS = {
    "fps", "crf", "countdown_beats", "lyric_size", "chord_now_size", "chord_next_size", "panel_alpha",
    "chord_legend_size", "chord_diagram_panel_alpha", "youtube_uploads_per_day",
    "youtube_max_uploads_per_day", "youtube_quota_retry_hours", "support_overlay_size", "timing_pass_percent",
    "scheduled_songs_per_day", "youtube_ai_every_days",
}

_YOUTUBE_CATEGORY_IDS = {"Howto & Style": "26", "Education": "27", "Music": "10"}
_YOUTUBE_CATEGORY_LABELS = {v: k for k, v in _YOUTUBE_CATEGORY_IDS.items()}


def values_to_settings(raw: dict) -> Settings:
    """Turn a flat dict of raw widget values (as SettingsPanel.collect() gathers
    them straight from its Tk variables) into a real Settings object, coercing the
    fields CustomTkinter's slider/dropdown variables always hand back as str/float
    even though Settings itself declares them as int."""
    coerced = dict(raw)
    for name in _INT_FIELDS:
        if name in coerced:
            coerced[name] = int(float(coerced[name]))
    if "youtube_category_id" in coerced:
        coerced["youtube_category_id"] = _YOUTUBE_CATEGORY_IDS.get(
            coerced["youtube_category_id"], coerced["youtube_category_id"],
        )
    if "image_library_min_score" in coerced:
        # a slider drag hands back float noise like 0.30000000000000004 -- keep settings.json and the
        # itemized Save confirm readable
        coerced["image_library_min_score"] = round(float(coerced["image_library_min_score"]), 3)
    return Settings.from_dict(coerced)


def _contrast_text(hex_color: str) -> str:
    r, g, b = hex_to_rgb(hex_color)
    return "#000000" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#ffffff"


class ColorButton(ctk.CTkButton):
    """Button that shows a colour swatch and opens the system colour chooser."""

    def __init__(self, master, variable: tk.StringVar, **kwargs):
        super().__init__(master, text="", width=100, command=self._pick, **kwargs)
        self.var = variable
        self.var.trace_add("write", lambda *_: self._refresh())
        self._refresh()

    def _refresh(self) -> None:
        color = self.var.get().strip() or "#000000"
        try:
            self.configure(fg_color=color, hover_color=color, text=color, text_color=_contrast_text(color))
        except tk.TclError:
            pass

    def _pick(self) -> None:
        result = colorchooser.askcolor(color=self.var.get() or None, parent=self)
        if result and result[1]:
            self.var.set(result[1])


def _font_button_text(font_path: str) -> str:
    """The Font button's text: the chosen file's name (shortened), or the browse prompt while the font is automatic."""
    name = Path(font_path).name if font_path and font_path.strip() else ""
    if not name:
        return "Browse font..."
    return name if len(name) <= 28 else name[:25] + "..."


class SettingsPanel(ctk.CTkScrollableFrame):
    """Sectioned, scrollable settings controls bound to a Settings object."""

    def __init__(self, master, settings: Settings, on_change: Optional[Callable[[], None]] = None, **kwargs):
        super().__init__(master, label_text="Settings", **kwargs)
        self.on_change = on_change
        self.vars: dict[str, tk.Variable] = {}
        self._row = 0
        self._suppress_change = False
        # The settings actually on disk right now -- NOT necessarily what the
        # widgets currently show. Everything below is dirty-tracking against
        # this baseline; it only moves forward on an explicit Save (or a
        # Discard, which just reloads it). Nothing else in this class writes
        # to disk. See "Save Settings" below: an accidental slider drag must
        # never become permanent on its own (real owner incident, 2026-09-10).
        self._baseline = settings
        self._field_labels: dict[str, str] = {}
        self._field_widgets: dict[str, ctk.CTkBaseClass] = {}
        self._field_default_color: dict[str, object] = {}
        self._field_default_font: dict[str, object] = {}
        self._field_formatters: dict[str, Callable] = {}
        self._slider_entries: dict[str, ctk.CTkEntry] = {}   # each slider's typed-value box ...
        self._slider_commits: dict[str, Callable] = {}       # ... and what its <Return>/<FocusOut> runs
        self._shown_dirty: set[str] | None = None  # the dirty marks currently drawn (None: none drawn yet)
        self._bold_font = None
        self._buttons_state = None
        self.grid_columnconfigure(1, weight=1)
        self._build()
        self.load_from(settings)

    def _var(self, name: str, kind) -> tk.Variable:
        v = kind()
        v.trace_add("write", lambda *_: self._changed())
        self.vars[name] = v
        return v

    def _changed(self) -> None:
        if self._suppress_change:
            return
        self._refresh_dirty_indicators()
        if self.on_change is not None:
            self.on_change()

    def _section(self, title: str) -> None:
        ctk.CTkLabel(self, text=title, font=ctk.CTkFont(weight="bold")).grid(
            row=self._row, column=0, columnspan=3, sticky="w", padx=6, pady=(14, 4))
        self._row += 1

    def _default_text(self, name: str) -> str:
        return f"default: {self._format_value(name, getattr(Settings(), name))}"

    def _add_default_label(self, name: str, row: int) -> None:
        ctk.CTkLabel(
            self, text=self._default_text(name), text_color="gray50", anchor="w", font=ctk.CTkFont(size=11),
        ).grid(row=row, column=2, sticky="w", padx=(8, 6), pady=3)

    def _add(self, name: str, label: str, widget) -> None:
        # Keep `label` short (well under ~40 chars, matching every existing
        # field here) -- real bug found live, 2026-09-11: a long label on
        # ONE field made grid_columnconfigure's shared column-0 width blow
        # out for the WHOLE panel (Tkinter grid computes one width per
        # column across every row sharing it), squeezing columns 1/2 to
        # nothing for every OTHER field too, not just the long-labeled one.
        # Verified by rendering an actual composite before/after -- a code
        # read alone would never have caught this.
        lbl = ctk.CTkLabel(self, text=label, anchor="w")
        lbl.grid(row=self._row, column=0, sticky="w", padx=(6, 10), pady=3)
        widget.grid(row=self._row, column=1, sticky="ew", pady=3)
        self._add_default_label(name, self._row)
        self._row += 1
        self._register_field_label(name, label, lbl)

    def _register_field_label(self, name: str, label: str, widget) -> None:
        self._field_labels[name] = label
        self._field_widgets[name] = widget
        self._field_default_color[name] = widget.cget("text_color")
        self._field_default_font[name] = widget.cget("font")

    def _option(self, name: str, label: str, values: list) -> None:
        var = self._var(name, tk.StringVar)
        menu = ctk.CTkOptionMenu(self, values=[str(v) for v in values], variable=var)
        self._add(name, label, menu)

    def _check(self, name: str, label: str) -> None:
        var = self._var(name, tk.BooleanVar)
        check = ctk.CTkCheckBox(self, text=label, variable=var)
        check.grid(row=self._row, column=0, columnspan=2, sticky="w", padx=6, pady=3)
        self._add_default_label(name, self._row)
        self._row += 1
        self._register_field_label(name, label, check)

    def _slider(
        self, name: str, label: str, lo: float, hi: float, steps: int, fmt, on_value_change=None, parse=None,
    ) -> None:
        """`parse` turns typed box text back into the slider's value -- needed when `fmt` shows something else than the
        raw value (the opacity sliders show a percent of 0-255); default: the number typed, clamped to [lo, hi]."""
        # Registered before _add() below so _default_text() can already use
        # this field's real formatter (e.g. "2.0s") instead of a plain str().
        self._field_formatters[name] = fmt
        var = self._var(name, tk.DoubleVar)
        frame = ctk.CTkFrame(self, fg_color="transparent")
        entry_var = tk.StringVar()

        def _refresh_entry_text(*_args) -> None:
            entry_var.set(fmt(float(var.get())))

        # A trace on the VARIABLE itself, not CTkSlider's own `command=` --
        # command only fires from a live mouse drag (confirmed by reading
        # CTkSlider's source: its variable-change path calls plain set(),
        # never self._command), so relying on it left the entry box showing
        # 0/off instead of the real loaded value the instant this panel
        # opened (found via an actual screenshot). A variable trace instead
        # covers every path that can change the value -- a drag, load_from()
        # on open, Reset to Defaults, AND the typed-entry commit below --
        # through the one mechanism, rather than needing each path to
        # remember to refresh the display itself.
        var.trace_add("write", _refresh_entry_text)
        # Fires on every path that changes this slider's value (drag, typed
        # entry, load_from(), Reset to Defaults) -- guarded the same way
        # _changed() is, so it only actually acts on a real owner edit, never
        # while a saved/default value is being programmatically loaded in.
        # Only on a real CHANGE of value, though (issue #7 review): a no-op write -- e.g. leaving the typed box without
        # editing it -- used to re-run on_value_change too, and for "Maximum publish per day" that reset the owner's
        # hand-edited publish times.
        if on_value_change is not None:
            last = {"value": None}

            def _value_written(*_args) -> None:
                value = var.get()
                if self._suppress_change:
                    last["value"] = value
                    return
                if value != last["value"]:
                    last["value"] = value
                    on_value_change(value)

            var.trace_add("write", _value_written)

        def _on_entry_commit(_event=None) -> None:
            # Typing an exact value (owner request) -- tolerates a stray unit
            # suffix like '%'/'s' and clamps into this slider's own range,
            # then re-formats the box so a sloppy typed value (e.g. "500")
            # visibly snaps to what actually took effect (e.g. "100%").
            # Bound to <FocusOut> as well as <Return>, so it runs on almost any click after the box was used: text the
            # owner did not edit is left alone (issue #7 review -- re-parsing the ROUNDED display, e.g. an opacity's "58%"
            # read back as 58 of 255, shrank the value on every focus-out).
            text = entry_var.get().strip()
            current = float(var.get())
            if text == fmt(current):
                return
            value = parse(text) if parse is not None else _parse_clamped_float(text, lo, hi)
            if value != current:
                var.set(value)
            else:
                _refresh_entry_text()

        # The fixed-width entry must be packed FIRST, pinned to the right --
        # packing the expand=True slider first claims the whole frame before
        # the entry is ever considered, squeezing it to zero width (also
        # found via screenshot: the entry existed in the widget tree but
        # never appeared on screen).
        entry = ctk.CTkEntry(frame, textvariable=entry_var, width=64, justify="right")
        entry.bind("<Return>", _on_entry_commit)
        entry.bind("<FocusOut>", _on_entry_commit)
        self._slider_entries[name] = entry
        self._slider_commits[name] = _on_entry_commit
        entry.pack(side="right")
        slider = ctk.CTkSlider(frame, from_=lo, to=hi, number_of_steps=steps, variable=var)
        slider.pack(side="left", fill="x", expand=True, padx=(0, 8))
        _refresh_entry_text()
        self._add(name, label, frame)

    def _regenerate_upload_times(self, count: float) -> None:
        # Owner request, 2026-09-17: moving the "Maximum publish per day" slider
        # fills the times box with that many sensible defaults spread
        # across the day, which the owner can then hand-edit further (e.g.
        # nudge one to 9:30) -- that edit sticks until the slider moves
        # again. The slider is purely a default-generator; the times text
        # itself is what schedule_upload() actually reads.
        self.vars["youtube_upload_times"].set(format_upload_times(evenly_spaced_upload_times(int(count))))

    def _color(self, name: str, label: str) -> None:
        var = self._var(name, tk.StringVar)
        self._add(name, label, ColorButton(self, var))

    def _text(self, name: str, label: str) -> None:
        var = self._var(name, tk.StringVar)
        entry = ctk.CTkEntry(self, textvariable=var)
        self._add(name, label, entry)

    def _multiline_text(self, name: str, label: str, height: int = 100) -> None:
        """A several-line text box for a field whose value has line breaks (the YouTube support block). A
        CTkEntry is one line only -- it would show the breaks as junk and lose them on edit. The Tk variable
        stays the single source of truth (collect()/load_from() and the dirty tracking all go through it); the
        box mirrors it both ways, and `syncing` stops the two writes from echoing each other."""
        var = self._var(name, tk.StringVar)
        box = ctk.CTkTextbox(self, height=height, wrap="word")
        syncing = {"on": False}

        def _box_to_var(_event=None) -> None:
            if syncing["on"]:
                return
            text = box.get("1.0", "end-1c")
            if text != var.get():
                var.set(text)

        def _var_to_box(*_args) -> None:
            text = var.get()
            if box.get("1.0", "end-1c") == text:
                return
            syncing["on"] = True
            try:
                box.delete("1.0", "end")
                box.insert("1.0", text)
            finally:
                syncing["on"] = False

        for event in ("<KeyRelease>", "<FocusOut>", "<<Paste>>", "<<Cut>>"):
            box.bind(event, lambda e: box.after(1, _box_to_var))
        var.trace_add("write", _var_to_box)
        self._add(name, label, box)

    def _browse_font(self) -> None:
        f = filedialog.askopenfilename(parent=self, title="Choose a font",
                                       filetypes=[("Fonts", "*.ttf *.otf *.ttc"), ("All files", "*.*")])
        if f:
            self.vars["font_path"].set(f)

    def _browse_youtube_secrets(self) -> None:
        f = filedialog.askopenfilename(
            parent=self, title="Choose your client_secret_*.json file",
            filetypes=[("JSON", "*.json"), ("All files", "*.*")],
        )
        if f:
            self.vars["youtube_client_secrets_path"].set(f)

    def _error(self, title: str, message: str) -> None:
        """showerror parented to this panel's own window, for the same reason as _confirm."""
        try:
            parent = self.winfo_toplevel()
        except (tk.TclError, AttributeError):
            parent = None
        messagebox.showerror(title, message, **({"parent": parent} if parent is not None else {}))

    def _confirm(self, title: str, message: str) -> bool:
        """askyesno parented to this panel's own window and raised above it: a parentless one asked from the Settings
        popup (transient + grab_set) can open BEHIND it on some Linux window managers, leaving the popup looking hung --
        the bug HISTORY 9-10 fixed for the Apply Update dialog (issue #7 review)."""
        top = self.winfo_toplevel()
        raised = False
        try:
            top.attributes("-topmost", True)
            raised = True
        except (tk.TclError, AttributeError):
            pass
        try:
            return messagebox.askyesno(title, message, parent=top)
        finally:
            if raised:
                try:
                    top.attributes("-topmost", False)
                except tk.TclError:
                    pass

    def _on_reset_clicked(self) -> None:
        if self._confirm(
            "Reset settings",
            "Reset all settings to their defaults? This cannot be undone.",
        ):
            self.load_from(Settings())

    def _format_value(self, name: str, value) -> str:
        if name == "youtube_category_id":
            return _YOUTUBE_CATEGORY_LABELS.get(value, str(value))
        if isinstance(value, bool):
            return "On" if value else "Off"
        if name in self._field_formatters:
            return self._field_formatters[name](value)
        if isinstance(value, str) and not value.strip():
            return "(none)"
        if isinstance(value, str) and "\n" in value:
            return value.replace("\n", " ⏎ ")     # a multi-line value shown inside the one-line Save confirmation
        return str(value)

    def _dirty_fields(self) -> dict:
        """Every field where the live widgets disagree with the settings
        actually on disk (self._baseline) -- name -> (old, new) raw values."""
        baseline = asdict(self._baseline)
        current = asdict(self.collect())
        return {name: (baseline[name], current[name]) for name in current if current[name] != baseline[name]}

    def has_unsaved_changes(self) -> bool:
        """Whether anything differs from the settings actually on disk right
        now -- used by the popup window's own close handler to decide
        whether closing needs a discard confirmation."""
        return bool(self._dirty_fields())

    def _refresh_dirty_indicators(self) -> None:
        """Marks each changed field's own label/checkbox with a small bold,
        colored dot so a stray slider move is visible just by scrolling past
        it -- the first of two chances to notice, the second being the
        itemized confirmation Save Settings shows before writing anything to
        disk."""
        dirty = set(self._dirty_fields())
        shown = self._shown_dirty
        for name, widget in self._field_widgets.items():
            # Only a label whose state FLIPPED is touched (issue #7 review): reconfiguring all ~44 labels -- each a
            # re-layout -- on every slider step or keystroke cost ~75 ms per event here.
            if shown is not None and (name in dirty) == (name in shown):
                continue
            base_text = self._field_labels[name]
            if name in dirty:
                if self._bold_font is None:
                    self._bold_font = ctk.CTkFont(weight="bold")
                widget.configure(text=f"● {base_text}", text_color="#f0a339", font=self._bold_font)
            else:
                widget.configure(
                    text=base_text, text_color=self._field_default_color[name],
                    font=self._field_default_font[name],
                )
        self._shown_dirty = dirty
        state = "normal" if dirty else "disabled"
        if state != self._buttons_state:
            self.save_button.configure(state=state)
            self.discard_button.configure(state=state)
            self._buttons_state = state

    def _on_save_clicked(self) -> None:
        dirty = self._dirty_fields()
        if not dirty:
            return
        lines = [
            f"{self._field_labels.get(name, name)}: "
            f"{self._format_value(name, old)} → {self._format_value(name, new)}"
            for name, (old, new) in dirty.items()
        ]
        if not self._confirm("Save settings", "Save these changes?\n\n" + "\n".join(lines)):
            return
        settings = self.collect()
        try:
            settings.save()
        except OSError as exc:
            # A failed write (disk full, no permission) must never look like a save: the dirty markers and Save/Discard
            # stay on, so the owner can try again (Settings.save() raises instead of failing silently; wave-1 misc-a).
            self._error("Save settings", f"Could not save settings -- nothing was changed on disk.\n\n{exc}")
            return
        self._baseline = settings
        self._refresh_dirty_indicators()

    def _on_discard_clicked(self) -> None:
        if not self._dirty_fields():
            return
        if self._confirm("Discard changes", "Discard all unsaved changes and reload the last saved settings?"):
            self.load_from(self._baseline)

    def _build(self) -> None:
        self._section("Output")
        save_row = ctk.CTkFrame(self, fg_color="transparent")
        save_row.grid(row=self._row, column=0, columnspan=3, sticky="ew", padx=6, pady=(0, 4))
        save_row.grid_columnconfigure(0, weight=1)
        save_row.grid_columnconfigure(1, weight=1)
        self.save_button = ctk.CTkButton(save_row, text="Save Settings", command=self._on_save_clicked, state="disabled")
        self.save_button.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.discard_button = ctk.CTkButton(
            save_row, text="Discard changes", command=self._on_discard_clicked, state="disabled",
            fg_color="gray30", hover_color="gray20",
        )
        self.discard_button.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        self._row += 1
        ctk.CTkButton(
            self, text="Reset to Defaults", command=self._on_reset_clicked, fg_color="gray30", hover_color="gray20",
        ).grid(row=self._row, column=0, columnspan=3, sticky="ew", padx=6, pady=(0, 10))
        self._row += 1
        self._option("resolution", "Resolution", list(RESOLUTIONS))
        self._option("fps", "Frame rate", FPS_OPTIONS)
        self._option("encoder", "Encoder", ENCODERS)
        self._slider("crf", "Quality (CRF, lower = better)", 14, 32, 18, lambda v: f"{int(v)}")
        self._slider("countdown_beats", "Countdown beats (0 = no countdown)", 0, 8, 8,
                     lambda v: "off" if int(v) == 0 else f"{int(v)} beats")
        self._slider("countdown_seconds", "Countdown minimum length (0 = beats)", 0.0, 8.0, 16,
                     lambda v: "fixed beats" if v < 0.25 else f"{v:.1f}s")

        self._section("Typography & colors")
        self.vars["font_path"] = tk.StringVar()
        self.vars["font_path"].trace_add("write", lambda *_: self._changed())
        # The chosen font's file name shows on the button (a path chosen long ago was invisible); "Auto" clears it back to
        # the default font (issue #7 review, F065).
        font_row = ctk.CTkFrame(self, fg_color="transparent")
        font_button = ctk.CTkButton(font_row, text="Browse font...", command=self._browse_font)
        font_button.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(font_row, text="Auto", width=52, command=lambda: self.vars["font_path"].set("")).pack(
            side="left", padx=(6, 0))
        self.vars["font_path"].trace_add(
            "write", lambda *_: font_button.configure(text=_font_button_text(self.vars["font_path"].get())))
        self._add("font_path", "Font (blank = auto)", font_row)
        self._slider("lyric_size", "Lyric size", 30, 100, 70, lambda v: f"{int(v)}")
        self._slider("chord_now_size", "Chord (NOW) size", 40, 120, 80, lambda v: f"{int(v)}")
        self._slider("chord_next_size", "Chord (NEXT) size", 20, 60, 40, lambda v: f"{int(v)}")
        self._color("accent_color", "Accent (current chord)")
        self._color("text_color", "Lyric text")
        self._color("lyric_chord_color", "Chord names over lyrics")
        self._color("dim_text_color", "Dim labels")
        self._color("panel_color", "Panel background")
        self._slider("panel_alpha", "Panel opacity", 0, 255, 51, lambda v: f"{int(v / 255 * 100)}%",
                     parse=_parse_percent_of_255)

        self._section("Chord bar")
        self._check("show_chord_timeline", "Show scrolling chord timeline")
        self._check("show_key_bpm", "Show key and BPM")
        self._slider("timeline_window_sec", "Timeline look-ahead", 4, 30, 26, lambda v: f"{v:.0f}s")
        self._check("show_chord_legend", "Show chord fingering chart (upper-left)")
        self._slider("chord_legend_size", "Chord chart size", 40, 150, 22, lambda v: f"{int(v)}%")
        self._slider("chord_diagram_panel_alpha", "Chord chart background opacity", 0, 255, 51,
                     lambda v: f"{int(v / 255 * 100)}%", parse=_parse_percent_of_255)
        self._check("show_play_screen", "New play-along screen")
        self._slider("play_lyric_size", "New screen: lyric size", 40, 90, 50, lambda v: f"{int(v)}px")
        self._check("show_strum_pattern", "New screen: strum pattern")
        self._check("hold_without_tabs", "Hold a new song until it has tabs")
        self._check("show_guitar_tab", "New screen: guitar tab")
        self._check("show_bass_tab", "New screen: bass tab")
        self._check("show_melody_row", "New screen: melody tab")
        self._check("show_neck_row", "New screen: guitar neck")
        self._check("show_melody_tab", "Old screen: melody tab")
        self._check("show_guitar_neck", "Old screen: guitar neck")
        self._check("show_lyric_chords", "Chord names over lyrics")

        self._section("AI songs")
        # Owner, 2026-10-31: "confusing, probably needs a wording change" -- every label says what it controls.
        self._slider("scheduled_songs_per_day", "New AI songs to make per day", 0, 3, 3,
                     lambda v: f"{int(v)}/day" if int(v) else "off")
        self._text("ai_song_styles", "AI song styles (blank = all)")

        self._section("EASY CHORD (capo) videos")
        self._check("generate_easy_chord_versions",
                     "Also generate an EASY CHORD (capo) version for hard-key songs")

        self._section("Bass videos")
        self._check("generate_bass_videos", "Also make a bass player's video")

        self._section("Image pacing")
        self._slider("image_min_hold_seconds", "Minimum image hold (instrumental sections)", 0.5, 8.0, 15,
                     lambda v: f"{v:.1f}s")
        self._slider("image_transition_seconds", "Crossfade length", 0.0, 1.5, 30, lambda v: f"{v:.2f}s")
        self._slider("lyric_preview_lead_seconds", "Lyric preview lead-in", 0.0, 10.0, 20,
                     lambda v: f"{v:.1f}s")

        self._section("Image library")
        self._check("use_image_library", "Reuse images from the library")
        self._slider("image_library_min_score", "Library match strictness", 0.15, 0.45, 30, lambda v: f"{v:.2f}")

        self._section("Support overlay & description")
        self._text("support_overlay_text", "Overlay text (blank = off)")
        self._text("support_overlay_subtext", "Overlay 2nd line")
        self._slider("support_overlay_size", "Overlay size", 50, 200, 30, lambda v: f"{int(v)}%")
        self._slider("support_overlay_lead_seconds", "Show during the last...", 5, 60, 55, lambda v: f"{int(v)}s")
        self._multiline_text("support_description_text", "Description layout (blank = off)")

        self._section("Like & Subscribe")
        self._check("generate_thumbnails", "Make a custom YouTube thumbnail for each video")
        self._check("thumbnail_use_song_images", "Use one of the song's own pictures for it")
        self._check("thumbnail_show_chords", "Show the song's chord diagrams on the thumbnail")
        self._check("show_like_subscribe", "Show Like / Subscribe buttons")
        self._check("like_subscribe_on_countdown", "Also show during the count-in")
        self._slider("like_subscribe_lead_seconds", "Show during the last...", 3, 30, 27, lambda v: f"{int(v)}s")
        self._text("like_subscribe_text", "Line under the buttons (blank = none)")

        self._section("Chord detection")
        self._check("snap_chords_to_key", "Bias detected chords toward the song key")
        self._check("prefer_flats", "Use flats in flat keys (Bb instead of A#)")
        self._check("include_seventh_chords", "Detect 7th chords (7, m7, maj7)")
        self._slider("min_chord_seconds", "Minimum chord length", 0.2, 2.0, 18, lambda v: f"{v:.1f}s")

        self._section("Quality check")
        self._slider("timing_pass_percent", "Timing pass mark", 50, 100, 50, lambda v: f"{int(v)}%")

        self._section("YouTube")
        self.vars["youtube_client_secrets_path"] = tk.StringVar()
        self.vars["youtube_client_secrets_path"].trace_add("write", lambda *_: self._changed())
        self._add("youtube_client_secrets_path", "Client secrets file",
                   ctk.CTkButton(self, text="Browse client secrets file...", command=self._browse_youtube_secrets))
        self._check("youtube_auto_upload", "Auto-upload finished videos to YouTube")
        self._check("youtube_auto_approve_replies", "Auto-post comment replies (no Approve)")
        self._slider("youtube_auto_reply_delay_hours", "Auto-reply wait (hours)", 0.0, 24.0, 48, lambda v: f"{v:.1f}h")
        self._option("youtube_privacy", "Privacy", ["public", "unlisted", "private"])
        self._option("youtube_category_id", "Category", list(_YOUTUBE_CATEGORY_IDS.keys()))
        self._check("youtube_made_for_kids", "Made for kids")
        self._text("youtube_upload_times", "Real-band publish times (HH:MM,...)")
        self._text("youtube_ai_upload_times", "My AI song publish times (HH:MM)")
        self._text("youtube_version_upload_times", "Bass and EASY publish times, same day")
        self._slider(
            "youtube_uploads_per_day", "Real-band videos published per day", 1, 10, 9, lambda v: f"{int(v)}/day",
            on_value_change=self._regenerate_upload_times,
        )
        self._slider("youtube_ai_every_days", "AI song every N days", 0, 7, 7,
                     lambda v: "off" if int(v) < 2 else f"every {int(v)} days")
        self._slider("youtube_max_uploads_per_day", "Songs uploaded per day (with versions)", 1, 10, 9, lambda v: f"{int(v)}/day")
        self._slider("youtube_quota_retry_hours", "Retry wait after quota exceeded", 1, 48, 47,
                     lambda v: f"{int(v)}h")

    def load_from(self, settings: Settings) -> None:
        # Suppressed while populating every var individually -- each .set() below
        # fires its own trace_add callback, so without this a 20-field load (the
        # initial load AND the Reset-to-Defaults button) would fire on_change
        # (a save + a preview redraw) once per field instead of once total.
        self._suppress_change = True
        try:
            for name, value in asdict(settings).items():
                if name == "youtube_category_id":
                    value = _YOUTUBE_CATEGORY_LABELS.get(value, value)
                if name in self.vars:
                    self.vars[name].set(value)
        finally:
            self._suppress_change = False
        self._changed()

    def collect(self) -> Settings:
        raw = {name: var.get() for name, var in self.vars.items()}
        return values_to_settings(raw)
