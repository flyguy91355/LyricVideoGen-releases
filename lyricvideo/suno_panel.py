"""The My Suno Songs section of the main window: listen to a new song's two versions, keep one, store it, make its video when its turn
comes (suno_store.py). Suno is asked on a worker thread, one thing at a time; whatever costs credits or a download asks first."""
from __future__ import annotations

import sys
import threading
import webbrowser
from tkinter import messagebox

import customtkinter as ctk

from . import suno, suno_store

KEEP_COST = f"{suno.SPLIT_CREDITS} song credits and 1 of this month's downloads"
MAKE_COST = f"about {suno.SONG_CREDITS} song credits"
STATES = {suno_store.PICK: "listen and pick", suno_store.STORED: "stored, ready for a video",
          suno_store.FREE: "free plan, test only"}


def choices_of(song: suno_store.StoredSong | None, busy: bool) -> dict[str, bool]:
    """Which buttons the highlighted song can use."""
    picking = song is not None and song.state == suno_store.PICK
    ready = picking and len(song.versions) > 1
    can_keep = lambda i: ready and not busy and song.kept in ("", song.versions[i])          # noqa: E731
    return {"listen1": bool(song and song.versions), "listen2": bool(song and len(song.versions) > 1), "keep1": can_keep(0), "keep2": can_keep(1),
            "finish": picking and not song.versions and not busy, "video": song is not None and song.state == suno_store.STORED and not busy,
            "remake": song is not None and song.state == suno_store.FREE and not busy}


class SunoSongs:
    def __init__(self, gui, parent, make_view, work_root):
        """`make_view(parent, on_select)` gives the song list (gui._SongListView)."""
        self.gui, self.work_root, self.busy, self.songs = gui, work_root, False, {}
        self.view = make_view(parent, lambda _slug: self._show())
        self.view.pack(fill="x", padx=8, pady=(4, 4))
        self.buttons: dict[str, ctk.CTkButton] = {}
        row1, row2 = ctk.CTkFrame(parent, fg_color="transparent"), ctk.CTkFrame(parent, fg_color="transparent")
        for row, key, text, width, action in (
                (row1, "listen1", "Listen to 1", 95, lambda: self._listen(0)), (row1, "listen2", "Listen to 2", 95, lambda: self._listen(1)),
                (row1, "keep1", "Keep 1", 75, lambda: self._keep(0)), (row1, "keep2", "Keep 2", 75, lambda: self._keep(1)),
                (row2, "video", "Make Video", 100, self._make_video), (row2, "finish", "Finish Making", 110, self._finish),
                (row2, "remake", "New Version", 100, self._remake)):
            self.buttons[key] = ctk.CTkButton(row, text=text, width=width, command=action)
            self.buttons[key].pack(side="left", padx=(0, 6))
        ctk.CTkButton(row2, text="Refresh", width=80, command=self.refresh, fg_color="gray30", hover_color="gray20").pack(side="left")
        for row in (row1, row2):
            row.pack(fill="x", padx=8, pady=(0, 4))
        self.status = ctk.CTkLabel(parent, text="", anchor="w", justify="left", wraplength=440, text_color="gray60")
        self.status.pack(fill="x", padx=8, pady=(0, 8))
        self.refresh()

    def _list(self) -> None:
        self.songs = {f"{s.state == suno_store.FREE and 'work/' or ''}{s.folder.name}": s for s in [*suno_store.list_songs(), *suno_store.free_songs(self.work_root)]}
        self.view.set_songs(list(self.songs), labels={k: f"{s.title} - {s.band}" for k, s in self.songs.items()},
                            extras={k: STATES.get(s.state, s.state) if s.versions else "not finished" for k, s in self.songs.items()})
        self._show()

    def refresh(self) -> None:
        self._list()
        if not self.busy:
            self.work("Asking Suno what is left this month...", suno.account, self._show_account)

    def _show_account(self, a: suno.Account) -> None:
        self.status.configure(text=f"{a.plan}: {a.downloads} downloads and {a.credits} song credits left until {a.renews_on}.")

    def _selected(self):
        return self.songs.get(self.view.selected() or "")

    def _show(self) -> None:
        for key, on in choices_of(self._selected(), self.busy).items():
            self.buttons[key].configure(state="normal" if on else "disabled")

    def work(self, doing: str, job, done) -> bool:
        """Runs `job` off the Tk thread, then `done(its result)` on it. False when something is already being done."""
        if self.busy:
            messagebox.showinfo("Suno is busy", "Suno is still working on the last thing you asked. Try again when it is finished.")
            return False
        self.busy = True
        self.status.configure(text=doing)
        self._show()

        def run() -> None:
            try:
                result, problem = job(), ""
            except Exception as e:
                result, problem = None, str(e) if isinstance(e, suno.SunoUnavailable) else f"{type(e).__name__}: {e}"
                print(f"WARNING: Suno: {problem}", file=sys.stderr)
            self.gui.root.after(0, lambda: finish(result, problem))

        def finish(result, problem: str) -> None:
            self.busy = False
            self.status.configure(text=f"Suno: {problem}" if problem else "")
            self._list()
            if not problem:
                done(result)

        threading.Thread(target=run, daemon=True).start()
        return True

    def _made(self, song: suno_store.StoredSong) -> None:
        self.status.configure(text=f'Suno made two versions of "{song.title}". Listen to both, then keep the better one.')

    def create(self, voice: str, style: str, band: str, about: str, work_root) -> bool:
        """Create a Song's own button. The button names the cost, so it does not ask again."""
        def job():
            import anthropic
            return suno_store.create_song(work_root, voice, style, about, band, anthropic.Anthropic())
        return self.work("Claude is writing the song, then Suno makes two versions (about 3 minutes)...", job, self._made)

    def _remake(self) -> None:
        song = self._selected()
        if song and messagebox.askyesno(
                "New version", f'"{song.title}" was made on Suno\'s free plan, so it can\'t earn money. Suno will make two close new versions '
                f"of it ({MAKE_COST}); the one you keep can. Go ahead?"):
            self.work("Suno is making two new versions...", lambda: suno_store.remake(song.folder), self._made)

    def _listen(self, version: int) -> None:
        song = self._selected()
        if song and len(song.versions) > version:
            webbrowser.open(song.listen_url(version))

    def _finish(self) -> None:
        song = self._selected()
        if song:
            self.work("Suno is finishing the song...", lambda: suno_store.finish_making(song), self._made)

    def _keep(self, version: int) -> None:
        song = self._selected()
        if song is None or not messagebox.askyesno(
                "Keep this version", f'Keep version {version + 1} of "{song.title}"?\n\nThis uses {KEEP_COST}. Its guitar, bass and other '
                "parts, notes, chords and word times are saved with it. The other version stays in your Suno library."):
            return
        self.work(f'Saving "{song.title}" (about 3 minutes)...', lambda: suno_store.keep(song, version), lambda kept: self.status.configure(
            text=f'"{kept.title}" is stored. Press Make Video when you want it.'))

    def _make_video(self) -> None:
        song = self._selected()
        if song and self.gui._start_suno_video(song):
            self._list()
