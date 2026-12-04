"""
Sezione Video: si apre un video, lo si scorre fotogramma per fotogramma, si provano
i filtri video sul fotogramma corrente, si salva un fotogramma (con la sua
provenienza) per lavorarci nell'enhancement e si esporta il video intero filtrato.

Il video non viene mai modificato. Apertura, anteprima ed esportazione girano in
thread separati: l'interfaccia resta reattiva anche con video lunghi.

Filtri video = filtri la cui categoria contiene "Video" (es. "9. Video"). Con
"Mostra tutti i filtri" si può usare qualunque filtro, applicato a ogni fotogramma.
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from core import Pipeline, from_uint8
from core.imageio import OverwriteOriginalError
from core.video import EXPORT_FORMATS, VIDEO_EXT, VideoCancelled, VideoReader, export_video, save_frame

from .paramform import build_param_form
from .sistema import MOD_LABEL, SANS, bind_wheel, wheel_step
from .viewer import ImageViewer

TITLE = "Video"
VIDEO_CATEGORY = "Video"
NAV_FOCUS_SKIP = ("Entry", "TEntry", "Spinbox", "TSpinbox", "TCombobox", "TScale", "Treeview", "Text")


class VideoLab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.reader: VideoReader | None = None
        self.path: str | None = None
        self.index = 0
        self.frame8 = None              # fotogramma originale mostrato (RGB uint8)
        self.result = None              # lo stesso con i filtri video (float), None se nessun filtro
        self.pipeline = Pipeline(app.registry)
        self._q: queue.Queue = queue.Queue()
        self._want = None               # ultima anteprima richiesta: (reader, indice, passi)
        self._want_lock = threading.Lock()
        self._previewing = False
        self._opening: threading.Event | None = None
        self._exporting: threading.Event | None = None
        self._fit_next = True
        self._moving_slider = False
        self._build()
        self._bind_nav()
        self._poll()

    # ================================================================ UI
    def _build(self):
        top = ttk.Frame(self, padding=(6, 4))
        top.pack(fill="x")
        ttk.Button(top, text="Apri video…", command=self.open_dialog).pack(side="left")
        ttk.Button(top, text="ℹ Dettagli", command=self.show_details).pack(side="left", padx=4)
        self.video_info = tk.StringVar(value="Nessun video: aprine uno o trascinalo qui.")
        ttk.Label(top, textvariable=self.video_info, foreground="#444").pack(side="left", padx=10)

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True)

        # --- sinistra: filtri video
        left = ttk.Frame(paned, padding=4)
        ttk.Label(left, text="Filtri video", font=(SANS, 10, "bold")).pack(anchor="w")
        self.all_filters = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="Mostra tutti i filtri", variable=self.all_filters,
                        command=self.refresh_library).pack(anchor="w")
        self.lib = ttk.Treeview(left, show="tree", selectmode="browse", height=6)
        self.lib.pack(fill="x")
        self.lib.bind("<Double-1>", lambda e: self.add_filter())
        ttk.Button(left, text="Aggiungi alla catena  ↓", command=self.add_filter).pack(fill="x", pady=2)

        ttk.Label(left, text="Catena (applicata a ogni fotogramma)", font=(SANS, 10, "bold")).pack(
            anchor="w", pady=(8, 0))
        self.chain = ttk.Treeview(left, columns=("on",), show="tree headings", height=4, selectmode="browse")
        self.chain.heading("#0", text="Filtro")
        self.chain.heading("on", text="Attivo")
        self.chain.column("#0", width=200)
        self.chain.column("on", width=50, anchor="center")
        self.chain.pack(fill="x")
        self.chain.bind("<<TreeviewSelect>>", lambda e: self._build_params())
        self.chain.bind("<Delete>", lambda e: self.remove_step())
        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=2)
        for txt, cmd in (("▲", lambda: self.move_step(-1)), ("▼", lambda: self.move_step(1)),
                         ("On/Off", self.toggle_step), ("Rimuovi", self.remove_step)):
            ttk.Button(btns, text=txt, command=cmd, width=8).pack(side="left", padx=1)
        ttk.Button(left, text="ℹ  Descrizione del filtro", command=self.describe_step).pack(fill="x")

        ttk.Separator(left).pack(fill="x", pady=6)
        self.param_title = ttk.Label(left, text="Parametri", font=(SANS, 10, "bold"))
        self.param_title.pack(anchor="w")
        holder = ttk.Frame(left)
        holder.pack(fill="both", expand=True)
        self._pcanvas = tk.Canvas(holder, highlightthickness=0, borderwidth=0, width=300)
        psb = ttk.Scrollbar(holder, orient="vertical", command=self._pcanvas.yview)
        self._pcanvas.configure(yscrollcommand=psb.set)
        psb.pack(side="right", fill="y")
        self._pcanvas.pack(side="left", fill="both", expand=True)
        self.param_frame = ttk.Frame(self._pcanvas)
        win_id = self._pcanvas.create_window(0, 0, window=self.param_frame, anchor="nw")
        self.param_frame.bind("<Configure>", lambda e: self._pcanvas.configure(
            scrollregion=self._pcanvas.bbox("all")))
        self._pcanvas.bind("<Configure>", lambda e: self._pcanvas.itemconfigure(win_id, width=e.width))

        def _wheel(e):
            w = self._pcanvas.winfo_containing(e.x_root, e.y_root)
            if w is not None and str(w).startswith(str(self._pcanvas)):
                self._pcanvas.yview_scroll(-wheel_step(e), "units")
        bind_wheel(self, _wheel, all_widgets=True)
        paned.add(left, weight=0)

        # --- destra: visualizzatore, scorrimento, azioni
        right = ttk.Frame(paned)
        bar = ttk.Frame(right, padding=(4, 2))
        bar.pack(fill="x")
        self.show_orig = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Mostra originale (senza filtri)", variable=self.show_orig,
                        command=self._show).pack(side="left")
        ttk.Button(bar, text="Adatta", command=lambda: self.viewer.fit()).pack(side="right")
        ttk.Button(bar, text="100%", command=lambda: self.viewer.set_zoom(1.0)).pack(side="right")
        self.pixel = tk.StringVar()
        ttk.Label(bar, textvariable=self.pixel, foreground="#555").pack(side="right", padx=8)

        actions = ttk.Frame(right, padding=(4, 2))
        actions.pack(side="bottom", fill="x")
        ttk.Button(actions, text="💾  Salva fotogramma…", command=self.save_current_frame).pack(side="left")
        self.save_mode = tk.StringVar(value="original")
        ttk.Radiobutton(actions, text="originale", value="original", variable=self.save_mode).pack(
            side="left", padx=(6, 0))
        ttk.Radiobutton(actions, text="con i filtri video", value="filtered",
                        variable=self.save_mode).pack(side="left")
        self.open_after = tk.BooleanVar(value=True)
        ttk.Checkbutton(actions, text="poi apri nell'enhancement", variable=self.open_after).pack(
            side="left", padx=(6, 0))
        self.cancel_btn = ttk.Button(actions, text="Annulla", command=self.cancel_export, state="disabled")
        self.cancel_btn.pack(side="right")
        self.progress = ttk.Progressbar(actions, length=160, mode="determinate")
        self.progress.pack(side="right", padx=4)
        self.export_btn = ttk.Button(actions, text="🎞  Esporta video con i filtri…", command=self.export)
        self.export_btn.pack(side="right")

        nav = ttk.Frame(right, padding=(4, 2))
        nav.pack(side="bottom", fill="x")
        for txt, d in (("|◀", None), ("◀◀", -10), ("◀", -1)):
            ttk.Button(nav, text=txt, width=4,
                       command=(lambda: self.go(0)) if d is None else (lambda d=d: self.step(d))).pack(side="left")
        self.slider = ttk.Scale(nav, from_=0, to=0, command=self._on_slider)
        self.slider.pack(side="left", fill="x", expand=True, padx=4)
        for txt, d in (("▶", 1), ("▶▶", 10), ("▶|", None)):
            ttk.Button(nav, text=txt, width=4,
                       command=(lambda: self.go(10 ** 12)) if d is None else (lambda d=d: self.step(d))).pack(side="left")
        self.pos = tk.StringVar(value="Fotogramma – di –")
        ttk.Label(nav, textvariable=self.pos, width=34, anchor="center").pack(side="left", padx=6)
        ttk.Label(nav, text="Vai a").pack(side="left")
        self.goto = tk.StringVar()
        ent = ttk.Entry(nav, textvariable=self.goto, width=7)
        ent.pack(side="left", padx=2)
        ent.bind("<Return>", lambda e: self._goto())

        self.viewer = ImageViewer(right, on_hover=self._on_hover)
        self.viewer.empty_text = f"Sezione Video: apri o trascina un video ({MOD_LABEL}O)"
        self.viewer.pack(fill="both", expand=True)
        paned.add(right, weight=1)
        ttk.Label(right, foreground="#888", padding=(4, 0),
                  text="← / → un fotogramma, Maiusc + ← / → dieci, Inizio / Fine. "
                       "L'audio non viene esportato.").pack(side="bottom", anchor="w", before=nav)
        self.refresh_library()

    def _bind_nav(self):
        for seq, act in (("<Left>", lambda: self.step(-1)), ("<Right>", lambda: self.step(1)),
                         ("<Shift-Left>", lambda: self.step(-10)), ("<Shift-Right>", lambda: self.step(10)),
                         ("<Home>", lambda: self.go(0)), ("<End>", lambda: self.go(10 ** 12))):
            self.app.bind(seq, lambda e, a=act: self._nav_key(a), add="+")

    def _nav_key(self, action):
        if not self.app._in_video() or self.reader is None:
            return None
        w = self.app.focus_get()
        if w is not None and w.winfo_class() in NAV_FOCUS_SKIP:
            return None
        action()
        return "break"

    # ============================================================= coda
    def _poll(self):
        try:
            while True:
                msg = self._q.get_nowait()
                getattr(self, "_on_" + msg[0])(*msg[1:])
        except queue.Empty:
            pass
        self.after(30, self._poll)

    # ========================================================== apertura
    def open_dialog(self):
        pats = " ".join(f"*{e} *{e.upper()}" for e in VIDEO_EXT)
        path = filedialog.askopenfilename(title="Apri video",
                                          filetypes=[("Video", pats), ("Tutti i file", "*.*")])
        if path:
            self.load(path)

    def load(self, path):
        if self._exporting is not None:
            messagebox.showinfo(TITLE, "È in corso un'esportazione: attendi la fine o annullala.")
            return
        if self._opening is not None:
            self._opening.set()                 # annulla l'apertura precedente
        cancel = threading.Event()
        self._opening = cancel
        name = Path(path).name
        self.app.status.set(f"Apertura di {name}: conteggio dei fotogrammi e calcolo dello SHA-256…")
        self.progress.configure(mode="indeterminate")
        self.progress.start(15)

        def work():
            try:
                r = VideoReader(path, cancel=cancel,
                                progress=lambda d, t: self._q.put(("open_progress", cancel, name, d, t)))
            except VideoCancelled:
                return
            except Exception as exc:            # formato non supportato, file illeggibile…
                self._q.put(("open_failed", cancel, str(exc)))
                return
            self._q.put(("opened", cancel, r))

        threading.Thread(target=work, daemon=True).start()

    def _stop_progress(self):
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0)

    def _on_open_progress(self, cancel, name, done, total):
        if cancel is self._opening:
            self.app.status.set(f"Apertura di {name}: {done} fotogrammi letti…")

    def _on_open_failed(self, cancel, msg):
        if cancel is not self._opening:
            return
        self._opening = None
        self._stop_progress()
        self.app.status.set("Apertura del video non riuscita")
        messagebox.showerror(TITLE, msg)

    def _on_opened(self, cancel, reader):
        if cancel is not self._opening:
            reader.close()
            return
        self._opening = None
        self._stop_progress()
        if self.reader is not None:
            self.reader.close()
        self.reader, self.path = reader, reader.path
        self.frame8 = self.result = None
        self._fit_next = True
        i = reader.info
        self.slider.configure(to=max(reader.frames - 1, 0))
        self.video_info.set(f"{Path(i['path']).name} – {i['width']}x{i['height']} px – {i['frames']} fotogrammi "
                            f"– {i['fps']:.3f} fps – {i['duration']}"
                            + (f" – {i['codec']}" if i["codec"] else "")
                            + f" – SHA-256 {i['sha256'][:16]}…")
        notes = []
        if i["declared_frames"] != i["frames"]:
            notes.append(f"l'intestazione dichiara {i['declared_frames']} fotogrammi, contati {i['frames']}")
        if not i["fps_source"].startswith("dichiarata"):
            notes.append(f"frequenza {i['fps_source']}")
        self.app.status.set(f"Aperto {Path(i['path']).name}" + ("  –  ⚠ " + "; ".join(notes) if notes else ""))
        self.go(0)

    def show_details(self):
        if not self._need_video():
            return
        i = self.reader.info
        messagebox.showinfo(TITLE, (
            f"File: {i['path']}\nSHA-256: {i['sha256']}\nDimensione: {i['size_bytes']} byte\n\n"
            f"Risoluzione: {i['width']} x {i['height']} px\nCodec: {i['codec'] or '-'}\n"
            f"Fotogrammi contati: {i['frames']} (dichiarati nell'intestazione: {i['declared_frames']})\n"
            f"Frequenza: {i['fps']:.3f} fotogrammi/s ({i['fps_source']})\nDurata: {i['duration']}\n\n"
            "Il video è aperto in sola lettura. I fotogrammi sono decodificati in sequenza, "
            "quindi il numero del fotogramma è esatto."))

    def _need_video(self) -> bool:
        if self.reader is None:
            messagebox.showinfo(TITLE, "Apri prima un video.")
            return False
        return True

    def confirm_discard(self, action: str) -> bool:
        """Esportazione in corso: chiede se interromperla. True = si può procedere."""
        if self._exporting is None:
            return True
        if not messagebox.askyesno(TITLE, f"È in corso l'esportazione di un video.\n\n"
                                          f"Interromperla per {action}?", icon="warning"):
            return False
        self._exporting.set()
        return True

    # ======================================================= navigazione
    def go(self, index):
        if self.reader is None:
            return
        self.index = max(0, min(int(index), self.reader.frames - 1))
        self._moving_slider = True
        self.slider.set(self.index)
        self._moving_slider = False
        self.pos.set(f"Fotogramma {self.index + 1} di {self.reader.frames}  ·  {self.reader.time_of(self.index)}")
        self._request()

    def step(self, delta):
        self.go(self.index + delta)

    def _on_slider(self, value):
        if self._moving_slider or self.reader is None:
            return
        i = int(round(float(value)))
        if i != self.index:
            self.go(i)

    def _goto(self):
        try:
            n = int(self.goto.get())
        except ValueError:
            return
        self.go(n - 1)

    # ========================================================== anteprima
    def _request(self):
        """Chiede il fotogramma corrente con i filtri; il thread elabora solo l'ultima richiesta."""
        if self.reader is None:
            return
        with self._want_lock:
            self._want = (self.reader, self.index, self.pipeline.snapshot())
            if self._previewing:
                return
            self._previewing = True
        threading.Thread(target=self._preview_worker, daemon=True).start()

    def _preview_worker(self):
        last = None             # (reader, indice, originale float): riusato se cambiano solo i parametri
        while True:
            with self._want_lock:
                want, self._want = self._want, None
                if want is None:
                    self._previewing = False
                    return
            reader, index, steps = want
            try:
                frame8 = reader.frame(index)
                if last is None or last[0] is not reader or last[1] != index:
                    self.pipeline.invalidate()      # nuovo originale: la cache della catena non vale
                    last = (reader, index, from_uint8(frame8))
                out, errors = None, []
                if any(s.enabled for s in steps):
                    out = self.pipeline.process(last[2], steps)
                    errors = [f"{r.step.filter_id}: {r.error}" for r in self.pipeline.last_results if r.error]
                self._q.put(("frame", reader, index, frame8, out, errors))
            except Exception as exc:
                self._q.put(("preview_failed", reader, f"Fotogramma {index + 1}: {exc}"))

    def _on_frame(self, reader, index, frame8, out, errors):
        if reader is not self.reader:
            return
        self.frame8, self.result = frame8, out
        self._show()
        if errors:
            self.app.status.set("⚠ Errore dei filtri video: " + "; ".join(errors))

    def _on_preview_failed(self, reader, msg):
        if reader is self.reader:
            self.app.status.set("⚠ " + msg)

    def _show(self):
        if self.frame8 is None:
            self.viewer.set_image(None)
            return
        orig = self.show_orig.get() or self.result is None
        self.viewer.badge = "ORIGINALE" if (self.show_orig.get() and self.result is not None) else ""
        self.viewer.set_image(from_uint8(self.frame8) if orig else self.result, keep_view=not self._fit_next)
        self._fit_next = False

    def _on_hover(self, x, y, rgb):
        self.pixel.set("" if x is None else f"x={x}  y={y}   RGB={rgb}   zoom {self.viewer.zoom * 100:.0f}%")

    # ============================================================ catena
    def refresh_library(self):
        """Riempie la libreria (anche dopo Ricarica plug-in) e aggiorna la catena."""
        self.lib.delete(*self.lib.get_children())
        for cat, filters in self.app.registry.by_category().items():
            if not self.all_filters.get() and VIDEO_CATEGORY.lower() not in cat.lower():
                continue
            node = self.lib.insert("", "end", text=cat, open=True)
            for f in filters:
                self.lib.insert(node, "end", iid=f"f:{f.id}", text=f.name)
        if not self.lib.get_children():
            self.lib.insert("", "end", text="(nessun filtro video: usa «Mostra tutti i filtri»)")
        self.pipeline.invalidate()
        self._fill_chain(self._selected())
        self._request()

    def add_filter(self):
        sel = self.lib.selection()
        if not sel or not sel[0].startswith("f:"):
            messagebox.showinfo(TITLE, "Seleziona un filtro nella libreria.")
            return
        self.pipeline.add(sel[0][2:])
        self._fill_chain(len(self.pipeline.steps) - 1)
        self._request()

    def _fill_chain(self, select=None):
        self.chain.delete(*self.chain.get_children())
        for k, s in enumerate(self.pipeline.steps):
            f = self.app.registry.get(s.filter_id)
            self.chain.insert("", "end", iid=str(k), text=f"{k + 1}. {f.name if f else s.filter_id + ' (mancante)'}",
                              values=("✔" if s.enabled else "✘",))
        if select is not None and 0 <= select < len(self.pipeline.steps):
            self.chain.selection_set(str(select))
        self._build_params()

    def _selected(self):
        sel = self.chain.selection()
        return int(sel[0]) if sel else None

    def move_step(self, delta):
        i = self._selected()
        if i is not None:
            self._fill_chain(self.pipeline.move(i, delta))
            self._request()

    def toggle_step(self):
        i = self._selected()
        if i is not None:
            self.pipeline.steps[i].enabled = not self.pipeline.steps[i].enabled
            self._fill_chain(i)
            self._request()

    def remove_step(self):
        i = self._selected()
        if i is not None:
            self.pipeline.remove(i)
            n = len(self.pipeline.steps)
            self._fill_chain(min(i, n - 1) if n else None)
            self._request()

    def describe_step(self):
        i = self._selected()
        if i is not None:
            step = self.pipeline.steps[i]
            self.app.describe_filter(self.app.registry.get(step.filter_id), step, i)
            return
        sel = self.lib.selection()
        if sel and sel[0].startswith("f:"):
            self.app.describe_filter(self.app.registry.get(sel[0][2:]))
        else:
            messagebox.showinfo(TITLE, "Seleziona un filtro nella catena o nella libreria.")

    def _build_params(self):
        for w in self.param_frame.winfo_children():
            w.destroy()
        self._pcanvas.yview_moveto(0)
        i = self._selected()
        f = self.app.registry.get(self.pipeline.steps[i].filter_id) if i is not None else None
        if f is None:
            self.param_title.config(text="Parametri")
            return
        self.param_title.config(text=f"Parametri – {f.name}")
        ttk.Label(self.param_frame, text=f.description, wraplength=280, foreground="#555",
                  justify="left").pack(anchor="w", pady=(0, 6))
        build_param_form(self.param_frame, f, self.pipeline.steps[i].params, self._request)
        if f.point_params:
            ttk.Label(self.param_frame, foreground="#a15c00", wraplength=280, justify="left",
                      text="Qui i punti si impostano solo con i valori numerici.").pack(anchor="w")

    # ======================================================== salvataggio
    def save_current_frame(self):
        if not self._need_video():
            return
        steps = self.pipeline.snapshot()
        filtered = self.save_mode.get() == "filtered" and any(s.enabled for s in steps)
        if self.save_mode.get() == "filtered" and not filtered:
            if not messagebox.askyesno(TITLE, "Nessun filtro video attivo: salvare il fotogramma originale?"):
                return
        video = Path(self.path)
        name = f"{video.stem}_fotogramma_{self.index + 1:06d}{'_filtrato' if filtered else ''}.png"
        dst = filedialog.asksaveasfilename(title="Salva fotogramma", initialfile=name,
                                           initialdir=str(video.parent), defaultextension=".png",
                                           filetypes=[("PNG (senza perdita)", "*.png"), ("TIFF", "*.tif")])
        if not dst:
            return
        try:
            frame8 = self.reader.frame(self.index)
            img = frame8
            if filtered:
                pipe = Pipeline(self.app.registry)
                img = pipe.process(from_uint8(frame8), steps)
                errors = [f"{r.step.filter_id}: {r.error}" for r in pipe.last_results if r.error]
                if errors:
                    raise ValueError("Errore dei filtri video: " + "; ".join(errors))
            res = save_frame(self.reader, self.index, img, dst, steps if filtered else None,
                             protect=self.app.protected_paths())
        except (OverwriteOriginalError, ValueError, OSError) as exc:
            messagebox.showerror(TITLE, str(exc))
            return
        self.app.status.set(f"Fotogramma {self.index + 1} salvato: {res['path']}  –  SHA-256 {res['sha256'][:16]}…")
        if self.open_after.get() and self.app.open_image(res["path"]):
            self.app.sections.select(0)

    # ======================================================= esportazione
    def export(self):
        if not self._need_video() or self._exporting is not None:
            return
        steps = self.pipeline.snapshot()
        if not any(s.enabled for s in steps) and not messagebox.askyesno(
                TITLE, "Nessun filtro video attivo: esportare comunque una copia del video (senza audio)?"):
            return
        video = Path(self.path)
        dst = filedialog.asksaveasfilename(
            title="Esporta video", initialfile=f"{video.stem}_elaborato.mkv", initialdir=str(video.parent),
            defaultextension=".mkv",
            filetypes=[(EXPORT_FORMATS[".mkv"][1], "*.mkv"), (EXPORT_FORMATS[".mp4"][1], "*.mp4")])
        if not dst:
            return
        if Path(dst).suffix.lower() not in EXPORT_FORMATS:
            messagebox.showerror(TITLE, "Scegli un nome che finisca con .mkv (senza perdita) o .mp4.")
            return
        cancel = threading.Event()
        self._exporting = cancel
        self.export_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress.configure(mode="determinate", maximum=self.reader.frames, value=0)
        info, registry, protect = dict(self.reader.info), self.app.registry, self.app.protected_paths()
        self.app.status.set(f"Esportazione di {Path(dst).name}…")

        def progress(n, total):
            if n % 5 == 0 or n == total:
                self._q.put(("export_progress", n, total))

        def work():
            try:
                res = export_video(info, dst, steps, registry, progress=progress, cancel=cancel, protect=protect)
            except VideoCancelled:
                self._q.put(("export_end", None, None))
            except Exception as exc:
                self._q.put(("export_end", None, str(exc)))
            else:
                self._q.put(("export_end", res, None))

        threading.Thread(target=work, daemon=True).start()

    def cancel_export(self):
        if self._exporting is not None:
            self._exporting.set()
            self.app.status.set("Annullamento dell'esportazione…")

    def _on_export_progress(self, n, total):
        if self._exporting is not None:
            self.progress.configure(value=n)
            self.app.status.set(f"Esportazione: fotogramma {n} di {total}")

    def _on_export_end(self, res, error):
        self._exporting = None
        self.export_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        self.progress.configure(value=0)
        if error:
            self.app.status.set("Esportazione non riuscita")
            messagebox.showerror(TITLE, f"Esportazione non riuscita:\n{error}")
        elif res is None:
            self.app.status.set("Esportazione annullata: nessun file creato")
        else:
            self.app.status.set(f"Video esportato: {res['path']}  –  SHA-256 {res['sha256'][:16]}…")
            messagebox.showinfo(TITLE, f"Video esportato:\n{res['path']}\n\nFotogrammi: {res['frames']}\n"
                                       f"SHA-256: {res['sha256']}\n\nRegistro dell'elaborazione:\n{res['log']}\n\n"
                                       + "\n".join(res["notes"]))
