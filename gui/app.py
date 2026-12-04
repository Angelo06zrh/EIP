"""Finestra principale di EIP – Enjoying Image Processing (Tkinter)."""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from core import Pipeline, Registry, Step, to_uint8
from core.region import describe_region, normalize_region
from core.video import VIDEO_EXT
from core.imageio import (APP_FULLNAME, APP_NAME, APP_VERSION, READ_EXT, OverwriteOriginalError,
                          build_report, check_not_original, load_image, save_image, sha256_file,
                          verify_original)

from .histogram import HistogramPanel
from .impostazioni import FILE_NAME as SETTINGS_FILE, load_settings, save_settings
from .stegolab import StegoLab
from .videolab import VideoLab
from .sistema import (CONTEXT_EVENTS, MOD_LABEL, MONO, SANS, bind_shortcut, bind_wheel, config_dir, open_path,
                      wheel_step)
from .viewer import ImageViewer

# Drag & drop dei file: richiede il pacchetto opzionale tkinterdnd2.
# Senza, il programma funziona lo stesso (si apre solo da menu).
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _BaseTk = TkinterDnD.Tk
except Exception:          # pacchetto assente o libreria tkdnd non caricabile
    DND_FILES, _BaseTk = None, tk.Tk

DEBOUNCE_MS = 120
SPACE_RELEASE_MS = 60  # attesa prima di considerare rilasciato Spazio (autorepeat X11)
UNDO_LIMIT = 200          # passi di annullamento conservati
UNDO_MERGE_S = 1.0       # modifiche allo stesso parametro più ravvicinate = un solo passo


class App(_BaseTk):
    def __init__(self, root_dir: Path):
        super().__init__()
        self.root_dir = root_dir
        self.title(f"{APP_NAME} – {APP_FULLNAME} {APP_VERSION}")
        self._set_icon(root_dir / "logo")
        self.geometry("1400x850")
        self.minsize(1000, 600)

        self.registry = Registry([root_dir / "filters", root_dir / "plugins"])
        self.registry.load()
        self.pipeline = Pipeline(self.registry)

        self.original = None
        self.result = None
        self.info: dict | None = None
        self.project_path: Path | None = None

        self._job = None
        self._space_held = False
        self._space_job = None
        self._menu = None          # menu contestuale aperto (tasto destro)
        self._busy = False
        self._pending = False
        self._param_vars: dict = {}
        self._param_scales: dict = {}
        self.view_upto: int | None = None   # se valorizzato: mostra l'ingresso del passo view_upto
        self.edit_mode = None               # None | ("region", i) | ("points", i)
        self._done_q: queue.Queue = queue.Queue()   # risultati dal thread di lavoro
        # annulla / ripeti: istantanee della catena (non dell'immagine, che non cambia mai)
        self._undo: list[str] = []
        self._redo: list[str] = []
        self._chain_now = self._chain_state()
        self._saved_chain = self._chain_now      # stato della catena all'ultimo salvataggio/apertura
        self._undo_key = None
        self._undo_t = 0.0
        self._tour = None                                   # tour guidato in corso
        self.settings_path = config_dir() / SETTINGS_FILE   # sostituibile (test)

        self._build_menu()
        self._build_layout()
        self._fill_library()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self.quit_app)    # X della finestra
        self._enable_drop()
        if self.registry.errors:
            self.after(300, self.show_plugin_errors)
        self._poll()

    # ================================================================ UI
    def _set_icon(self, folder: Path):
        """Icona della finestra (e della barra delle applicazioni) dal logo, se presente."""
        try:
            if os.name == "nt" and (folder / "eip.ico").exists():
                self.iconbitmap(default=str(folder / "eip.ico"))
            self._icons = [tk.PhotoImage(file=str(folder / f"logo_{n}.png")) for n in (256, 64)
                           if (folder / f"logo_{n}.png").exists()]
            if self._icons:
                self.iconphoto(True, *self._icons)
        except tk.TclError:
            pass                      # senza logo il programma funziona lo stesso

    def _build_menu(self):
        m = tk.Menu(self)
        f = tk.Menu(m, tearoff=False)
        f.add_command(label="Apri immagine…", accelerator=MOD_LABEL + "O", command=self.open_image)
        f.add_command(label="Apri video…", command=self.open_video)
        f.add_separator()
        f.add_command(label="Apri progetto…", command=self.open_project)
        f.add_command(label="Salva progetto…", accelerator=MOD_LABEL + "S", command=self.save_project)
        f.add_separator()
        f.add_command(label="Esporta immagine elaborata…", accelerator=MOD_LABEL + "E", command=self.export_image)
        f.add_command(label="Esporta report HTML…", accelerator=MOD_LABEL + "R", command=self.export_report)
        f.add_separator()
        f.add_command(label="Esci", command=self.quit_app)
        m.add_cascade(label="File", menu=f)

        e = tk.Menu(m, tearoff=False)
        e.add_command(label="Annulla", accelerator=MOD_LABEL + "Z", command=self.undo)
        e.add_command(label="Ripeti", accelerator=MOD_LABEL + "Y", command=self.redo)
        m.add_cascade(label="Modifica", menu=e)

        p = tk.Menu(m, tearoff=False)
        p.add_command(label="Ricarica plug-in", accelerator="F5", command=self.reload_plugins)
        p.add_command(label="Apri cartella plug-in", command=self.open_plugin_folder)
        p.add_command(label="Errori di caricamento…", command=self.show_plugin_errors)
        m.add_cascade(label="Plug-in", menu=p)

        h = tk.Menu(m, tearoff=False)
        h.add_command(label="Tour guidato", command=self.start_tour)
        h.add_separator()
        h.add_command(label="Informazioni", command=lambda: messagebox.showinfo(
            APP_NAME, f"{APP_NAME} – {APP_FULLNAME} {APP_VERSION}\nSoftware minimale di image enhancement "
                      f"per la digital forensics.\n\nFiltri caricati: {len(self.registry.filters)}"))
        m.add_cascade(label="?", menu=h)
        self.config(menu=m)

    def _build_layout(self):
        # due sezioni: enhancement e laboratorio di steganalisi/steganografia
        self.sections = ttk.Notebook(self)
        self.sections.pack(fill="both", expand=True)
        self.sections.bind("<<NotebookTabChanged>>", lambda e: self._close_popup(), add="+")
        paned = ttk.PanedWindow(self.sections, orient="horizontal")
        self.sections.add(paned, text="  Image enhancement  ")
        self.video = VideoLab(self.sections, self)
        self.sections.add(self.video, text="  Video  ")
        self.lab = StegoLab(self.sections, self)
        self.sections.add(self.lab, text="  Laboratorio di steganalisi e steganografia  ")

        # --- sinistra: libreria filtri
        left = ttk.Frame(paned, padding=4)
        ttk.Label(left, text="Filtri disponibili", font=(SANS, 10, "bold")).pack(anchor="w")
        self.lib = ttk.Treeview(left, show="tree", selectmode="browse")
        self.lib.pack(fill="both", expand=True)
        self.lib.bind("<Double-1>", lambda e: self.add_selected_filter())
        self.lib.bind("<<TreeviewSelect>>", lambda e: self._show_lib_description())
        for ev in CONTEXT_EVENTS:
            self.lib.bind(ev, self._lib_menu)
        self.lib_desc = ttk.Label(left, wraplength=230, justify="left", foreground="#555")
        self.lib_desc.pack(fill="x", pady=4)
        ttk.Button(left, text="Aggiungi alla catena  →", command=self.add_selected_filter).pack(fill="x")
        ttk.Label(left, text="Tasto destro su un filtro: descrizione", foreground="#888").pack(anchor="w")
        paned.add(left, weight=0)

        # --- centro: visualizzatore
        center = ttk.Frame(paned)
        bar = ttk.Frame(center, padding=(4, 2))
        bar.pack(fill="x")
        self.show_orig = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Mostra originale (tieni premuto Spazio)", variable=self.show_orig,
                        command=self._refresh_view).pack(side="left")
        self.show_hist = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Istogramma (H)", variable=self.show_hist,
                        command=self._toggle_hist).pack(side="left", padx=12)
        ttk.Button(bar, text="Adatta", command=lambda: self.viewer.fit()).pack(side="right")
        ttk.Button(bar, text="100%", command=lambda: self.viewer.set_zoom(1.0)).pack(side="right")
        self.viewer = ImageViewer(center, on_hover=self._on_hover)
        self.viewer.pack(fill="both", expand=True)
        self.hist = HistogramPanel(center, padding=(4, 2))
        self.hist.pack(side="bottom", fill="x", before=self.viewer)
        self._orig8 = None
        paned.add(center, weight=1)

        # --- destra: catena + parametri
        right = ttk.Frame(paned, padding=4)
        ttk.Label(right, text="Catena di elaborazione", font=(SANS, 10, "bold")).pack(anchor="w")
        self.chain = ttk.Treeview(right, columns=("on",), show="tree headings", height=10,
                                  selectmode="browse")
        self.chain.heading("#0", text="Filtro")
        self.chain.heading("on", text="Attivo")
        self.chain.column("#0", width=200)
        self.chain.column("on", width=50, anchor="center")
        self.chain.pack(fill="x")
        self.chain.bind("<<TreeviewSelect>>", lambda e: (self._set_desc_source("chain"), self._build_params()))
        for ev in CONTEXT_EVENTS:
            self.chain.bind(ev, self._chain_menu)
        self.chain.bind("<Delete>", lambda e: self.remove_step())
        btns = ttk.Frame(right)
        btns.pack(fill="x", pady=2)
        for txt, cmd in (("▲", lambda: self.move_step(-1)), ("▼", lambda: self.move_step(1)),
                         ("On/Off", self.toggle_step), ("Rimuovi", self.remove_step)):
            ttk.Button(btns, text=txt, command=cmd, width=8).pack(side="left", padx=1)
        ttk.Button(right, text="ℹ  Descrizione (F1)",
                   command=self.describe_selected_step).pack(fill="x", pady=(2, 0))

        area = ttk.LabelFrame(right, text="Area di applicazione del passo", padding=4)
        area.pack(fill="x", pady=(8, 0))
        self.area_box = area
        self.area_label = ttk.Label(area, text="Seleziona un passo", wraplength=290,
                                    foreground="#555", justify="left")
        self.area_label.pack(anchor="w")
        ab = ttk.Frame(area)
        ab.pack(fill="x", pady=2)
        self._area_widgets = []          # disattivati per i filtri che agiscono su tutta l'immagine
        for txt, tool in (("▭ Rettangolo", "rect"), ("◯ Ellisse", "ellipse"), ("⬠ Poligono", "polygon")):
            b = ttk.Button(ab, text=txt, command=lambda t=tool: self.start_region(t))
            b.pack(side="left", padx=1, fill="x", expand=True)
            self._area_widgets.append(b)
        b = ttk.Button(ab, text="Tutta", command=self.clear_region, width=6)
        b.pack(side="left", padx=1)
        self._area_widgets.append(b)
        ar = ttk.Frame(area)
        ar.pack(fill="x")
        ttk.Label(ar, text="Sfumatura bordo (px)").pack(side="left")
        self.feather_var = tk.DoubleVar(value=8.0)
        fs = ttk.Spinbox(ar, from_=0, to=200, increment=1, width=5, textvariable=self.feather_var,
                         command=self._region_options_changed)
        fs.pack(side="left", padx=4)
        self._area_widgets.append(fs)
        fs.bind("<Return>", lambda e: self._region_options_changed())
        fs.bind("<FocusOut>", lambda e: self._region_options_changed())
        self.invert_var = tk.BooleanVar(value=False)
        cb = ttk.Checkbutton(ar, text="Inverti (fuori dall'area)", variable=self.invert_var,
                             command=self._region_options_changed)
        cb.pack(side="left", padx=(8, 0))
        self._area_widgets.append(cb)

        ttk.Separator(right).pack(fill="x", pady=6)
        self.param_title = ttk.Label(right, text="Parametri", font=(SANS, 10, "bold"))
        self.param_title.pack(anchor="w")
        # pannello parametri scorrevole (alcuni filtri hanno molti parametri)
        holder = ttk.Frame(right)
        holder.pack(fill="both", expand=True)
        self.param_box = holder
        self._pcanvas = tk.Canvas(holder, highlightthickness=0, borderwidth=0)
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
            if self._pcanvas.winfo_containing(e.x_root, e.y_root) is not None and                str(self._pcanvas.winfo_containing(e.x_root, e.y_root)).startswith(str(self._pcanvas)):
                self._pcanvas.yview_scroll(-wheel_step(e), "units")
        bind_wheel(self, _wheel, all_widgets=True)
        paned.add(right, weight=0)

        # --- barra di stato
        self.status = tk.StringVar(value="Pronto")
        self.pixel = tk.StringVar()
        sb = ttk.Frame(self, relief="sunken", padding=(6, 2))
        sb.pack(fill="x", side="bottom")
        ttk.Label(sb, textvariable=self.status).pack(side="left")
        ttk.Label(sb, textvariable=self.pixel).pack(side="right")

    def _bind_keys(self):
        bind_shortcut(self, "o", lambda e: self.lab.open_dialog() if self._in_lab()
                      else self.video.open_dialog() if self._in_video() else self.open_image())
        bind_shortcut(self, "s", lambda e: None if self._in_side() else self.save_project())
        bind_shortcut(self, "e", lambda e: None if self._in_side() else self.export_image())
        bind_shortcut(self, "r", lambda e: None if self._in_side() else self.export_report())
        self.bind("<F5>", lambda e: self.reload_plugins())
        bind_shortcut(self, "z", lambda e: self._key_undo())
        bind_shortcut(self, "y", lambda e: self._key_redo())
        bind_shortcut(self, "Shift-Z", lambda e: self._key_redo())
        self.bind("<BackSpace>", lambda e: self._key_backspace())
        self.bind("<F1>", lambda e: None if self._in_side() else self.describe_selected_step())
        self.bind("<KeyPress-h>", lambda e: self._key_toggle_hist())
        self.bind("<KeyPress-space>", lambda e: self._space_press())
        self.bind("<KeyRelease-space>", lambda e: self._space_release())
        self.bind("<FocusOut>", self._space_focus_out)
        # Spazio è riservato al confronto con l'originale: per default Tk lo usa
        # anche per "premere" il pulsante, la casella o il nodo che ha il fuoco
        # (es. un secondo "Aggiungi alla catena"). Nel laboratorio resta il comportamento standard.
        for cls in ("TButton", "TCheckbutton", "TRadiobutton", "Treeview"):
            default = self.bind_class(cls, "<Key-space>")
            self.bind_class(cls, "<Key-space>",
                            lambda e, script=default: self._space_on_widget(e, script))

    # ======================================================== tour guidato
    def start_tour(self):
        """Avvia (o riavvia dall'inizio) il tour guidato dell'interfaccia."""
        from .tour import Tour
        if self._tour is not None:
            self._tour.close()
        self._close_popup()
        self._tour = Tour(self)
        self._tour.start()

    def maybe_first_tour(self):
        """Al primo avvio mostra il tour. Viene segnato come visto subito, così non
        ricompare anche se il programma viene chiuso a metà. Un problema qui non deve
        mai impedire di usare il programma."""
        try:
            settings = load_settings(self.settings_path)
            if settings.get("tour_visto"):
                return
            settings["tour_visto"] = True
            save_settings(self.settings_path, settings)
            self.start_tour()
        except Exception:
            pass

    # ========================================================== libreria
    def _fill_library(self):
        self.lib.delete(*self.lib.get_children())
        for cat, filters in self.registry.by_category().items():
            node = self.lib.insert("", "end", text=cat, open=True)
            for f in filters:
                plugin = "  [plug-in]" if Path(f.source).parent.name == "plugins" else ""
                self.lib.insert(node, "end", iid=f"f:{f.id}", text=f.name + plugin)

    def _selected_lib_filter(self):
        sel = self.lib.selection()
        if sel and sel[0].startswith("f:"):
            return self.registry.get(sel[0][2:])
        return None

    def _show_lib_description(self):
        f = self._selected_lib_filter()
        self.lib_desc.config(text=f.description if f else "")
        if f is not None:
            self._set_desc_source("lib")

    def _set_desc_source(self, which):
        """Ricorda l'ultima lista cliccata: il pulsante Descrizione (e F1) descrive quella."""
        self._desc_source = which

    def _popup(self, event, items):
        self._close_popup()
        menu = tk.Menu(self, tearoff=False)
        for label, cmd in items:
            if label is None:
                menu.add_separator()
            else:
                menu.add_command(label=label, command=cmd)
        self._menu = menu
        # Niente grab_release() dopo tk_popup: su Linux tk_popup ritorna subito e,
        # togliendo il grab, il menu non si chiude più cliccando altrove.
        menu.tk_popup(event.x_root, event.y_root)

    def _close_popup(self):
        """Chiude e distrugge il menu contestuale, se ce n'è uno aperto."""
        menu, self._menu = self._menu, None
        if menu is not None and menu.winfo_exists():
            menu.unpost()
            menu.destroy()

    def _lib_menu(self, event):
        row = self.lib.identify_row(event.y)
        if not row.startswith("f:"):
            return
        self.lib.selection_set(row)
        self.lib.focus(row)
        f = self.registry.get(row[2:])
        self._popup(event, [("ℹ  Descrizione", lambda: self.describe_filter(f)),
                            ("Aggiungi alla catena", self.add_selected_filter)])

    def _chain_menu(self, event):
        row = self.chain.identify_row(event.y)
        if not row:
            return
        self.chain.selection_set(row)
        self.chain.focus(row)
        self.update_idletasks()
        self._popup(event, [("ℹ  Descrizione", self.describe_selected_step), (None, None),
                            ("Attiva / disattiva", self.toggle_step), ("Rimuovi", self.remove_step)])

    def add_selected_filter(self):
        f = self._selected_lib_filter()
        if f is None:
            return
        self.pipeline.add(f.id)
        self._fill_chain(select=len(self.pipeline.steps) - 1)
        self.schedule_process()

    # ============================================================= catena
    def _fill_chain(self, select: int | None = None):
        self.chain.delete(*self.chain.get_children())
        for i, s in enumerate(self.pipeline.steps):
            f = self.registry.get(s.filter_id)
            name = f.name if f else f"⚠ {s.filter_id} (mancante)"
            self.chain.insert("", "end", iid=str(i),
                              text=f"{i + 1}. {name}" + ("   ◩ area" if s.region else ""),
                              values=("✔" if s.enabled else "—",))
        if select is not None and 0 <= select < len(self.pipeline.steps):
            self.chain.selection_set(str(select))
            self.chain.see(str(select))
        else:
            self._build_params()

    def _selected_index(self):
        sel = self.chain.selection()
        return int(sel[0]) if sel else None

    def move_step(self, delta):
        i = self._selected_index()
        if i is not None:
            self._fill_chain(select=self.pipeline.move(i, delta))
            self.schedule_process()

    def toggle_step(self):
        i = self._selected_index()
        if i is not None:
            self.pipeline.steps[i].enabled = not self.pipeline.steps[i].enabled
            self._fill_chain(select=i)
            self.schedule_process()

    def remove_step(self):
        i = self._selected_index()
        if i is not None:
            self.pipeline.remove(i)
            self._fill_chain(select=min(i, len(self.pipeline.steps) - 1))
            self.schedule_process()

    # ========================================================== parametri
    def _build_params(self):
        for w in self.param_frame.winfo_children():
            w.destroy()
        self._pcanvas.yview_moveto(0)
        self._param_vars = {}
        self._param_scales = {}
        i = self._selected_index()
        keep_points = self.edit_mode == ("points", i)
        if self.edit_mode and not keep_points:
            self._end_edit()
        self._update_area_panel()
        if i is None:
            self.param_title.config(text="Parametri")
            return
        step = self.pipeline.steps[i]
        f = self.registry.get(step.filter_id)
        if f is None:
            self.param_title.config(text="Filtro non disponibile")
            return
        self.param_title.config(text=f"Parametri – {f.name}")
        ttk.Label(self.param_frame, text=f.description, wraplength=280, foreground="#555",
                  justify="left").pack(anchor="w", pady=(0, 6))
        if not f.params:
            ttk.Label(self.param_frame, text="(nessun parametro)").pack(anchor="w")
        if f.point_params:
            box = ttk.Frame(self.param_frame)
            box.pack(fill="x", pady=(0, 6))
            if keep_points:
                ttk.Button(box, text="✔  Fine selezione punti", command=self.stop_points).pack(
                    side="left", fill="x", expand=True)
                ttk.Button(box, text="Azzera", command=self.reset_points).pack(side="left", padx=2)
                ttk.Label(self.param_frame, foreground="#a15c00", wraplength=280, justify="left",
                          text=f.point_hint or
                          f"Clicca fino a {len(f.point_params)} punti sull'immagine oppure trascina quelli "
                          "esistenti. Tasto destro = sposta la vista.").pack(anchor="w")
            else:
                ttk.Button(box, text="📐  Scegli i punti sull'immagine",
                           command=lambda: self.start_points(i)).pack(fill="x")

        for p in f.params:
            row = ttk.Frame(self.param_frame)
            row.pack(fill="x", pady=3)
            value = step.params.get(p.name, p.default)

            def commit(name=p.name, param=p, idx=i):
                var = self._param_vars[name]
                try:
                    v = param.coerce(var.get())
                except (tk.TclError, ValueError):
                    return
                if self.pipeline.steps[idx].params.get(name) != v:
                    self.pipeline.steps[idx].params[name] = v
                    self.schedule_process()

            if p.kind in ("int", "float"):
                ttk.Label(row, text=p.label).pack(anchor="w")
                var = tk.DoubleVar(value=value) if p.kind == "float" else tk.IntVar(value=value)
                inner = ttk.Frame(row)
                inner.pack(fill="x")
                step_size = p.step or (1 if p.kind == "int" else 0.01)

                def on_scale(_v, var=var, param=p, st=step_size, c=commit):
                    raw = float(_v)
                    snapped = round(round(raw / st) * st, 6)
                    var.set(int(snapped) if param.kind == "int" else snapped)
                    c()

                scale = ttk.Scale(inner, from_=p.min, to=p.max, value=value, command=on_scale)
                scale.pack(side="left", fill="x", expand=True)
                self._param_scales[p.name] = scale
                spin = ttk.Spinbox(inner, from_=p.min, to=p.max, increment=step_size,
                                   textvariable=var, width=8,
                                   command=lambda s=scale, v=var, c=commit: (s.set(v.get()), c()))
                spin.pack(side="right", padx=(4, 0))
                spin.bind("<Return>", lambda e, s=scale, v=var, c=commit: (s.set(v.get()), c()))
                spin.bind("<FocusOut>", lambda e, c=commit: c())
            elif p.kind == "bool":
                var = tk.BooleanVar(value=value)
                ttk.Checkbutton(row, text=p.label, variable=var, command=commit).pack(anchor="w")
            else:
                ttk.Label(row, text=p.label).pack(anchor="w")
                var = tk.StringVar(value=value)
                cb = ttk.Combobox(row, values=list(p.choices), textvariable=var, state="readonly")
                cb.pack(fill="x")
                cb.bind("<<ComboboxSelected>>", lambda e, c=commit: c())
            if p.help:
                ttk.Label(row, text=p.help, foreground="#777", wraplength=280).pack(anchor="w")
            self._param_vars[p.name] = var

        ttk.Button(self.param_frame, text="Ripristina valori predefiniti",
                   command=lambda: self._reset_params(i)).pack(anchor="w", pady=8)

    def _reset_params(self, i):
        f = self.registry.get(self.pipeline.steps[i].filter_id)
        self.pipeline.steps[i].params = f.defaults()
        self._build_params()
        self.schedule_process()

    # ===================================================== annulla / ripeti
    def _chain_state(self) -> str:
        return json.dumps([[s.filter_id, s.params, s.enabled, s.region, s.uid]
                           for s in self.pipeline.steps], sort_keys=True)

    @staticmethod
    def _change_key(old: str, new: str):
        """Chiave per unire modifiche ravvicinate: ("param", uid, nome) se è cambiato un
        solo parametro di un solo passo (es. trascinando un cursore), altrimenti None."""
        a, b = json.loads(old), json.loads(new)
        if len(a) != len(b):
            return None
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        if len(diff) != 1:
            return None
        (fa, pa, ea, ra, ua), (fb, pb, eb, rb, ub) = diff[0]
        if (fa, ea, ra, ua) != (fb, eb, rb, ub):
            return None
        names = sorted(k for k in set(pa) | set(pb) if pa.get(k) != pb.get(k))
        return ("param", ua, tuple(names))

    def _record_undo(self):
        """Confronta la catena con l'ultima istantanea e, se è cambiata, la memorizza."""
        if getattr(self, "_suspend_undo", False):
            return
        now = self._chain_state()
        if now == self._chain_now:
            return
        key = self._change_key(self._chain_now, now)
        t = time.monotonic()
        merge = key is not None and key == self._undo_key and t - self._undo_t < UNDO_MERGE_S
        if not merge:
            self._undo.append(self._chain_now)
            del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self._chain_now, self._undo_key, self._undo_t = now, key, t

    def _restore_chain(self, state: str):
        sel = self._selected_index()
        self._end_edit()
        self.pipeline.steps = [Step(fid, params, enabled, region, uid)
                               for fid, params, enabled, region, uid in json.loads(state)]
        self._chain_now, self._undo_key = state, None
        n = len(self.pipeline.steps)
        self._fill_chain(select=None if not n else min(sel if sel is not None else n - 1, n - 1))
        self.schedule_process()

    def undo(self):
        if self.viewer.undo_vertex():          # mentre si disegna un poligono
            return
        self._record_undo()
        if not self._undo:
            self.status.set("Niente da annullare")
            return
        self._redo.append(self._chain_now)
        self._restore_chain(self._undo.pop())
        self.status.set(f"Annullato ({len(self._undo)} passi ancora annullabili)")

    def redo(self):
        self._record_undo()
        if not self._redo:
            self.status.set("Niente da ripetere")
            return
        redo = self._redo[:]
        self._undo.append(self._chain_now)
        self._restore_chain(redo.pop())
        self._redo = redo
        self.status.set("Ripetuto")

    def _key_undo(self):
        if not self._typing():
            self.undo()

    def _key_redo(self):
        if not self._typing():
            self.redo()

    def _key_backspace(self):
        if not self._typing():
            self.viewer.undo_vertex()

    # ========================================================= elaborazione
    def schedule_process(self):
        self._record_undo()
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(DEBOUNCE_MS, self._start_process)

    def _start_process(self):
        self._job = None
        if self.original is None:
            return
        if self._busy:                 # c'è già un'elaborazione: rifai al termine
            self._pending = True
            return
        self._busy = True
        self.status.set("Elaborazione…")
        steps = self.pipeline.snapshot()
        if self.view_upto is not None:
            steps = steps[:self.view_upto]
        original = self.original

        def work():
            try:
                (out, results), err = self.pipeline.process_with_results(original, steps), None
            except Exception as exc:          # pragma: no cover
                out, err, results = None, exc, []
            self._done_q.put((out, err, results))     # Tk non è thread-safe: niente after() qui

        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                self._done(*self._done_q.get_nowait())
        except queue.Empty:
            pass
        self.after(30, self._poll)

    def _done(self, out, err, results):
        self._busy = False
        if err is not None:
            messagebox.showerror(APP_NAME, f"Errore di elaborazione:\n{err}")
        elif out is not None:
            self.result = out
            self._refresh_view()
            total = sum(r.seconds for r in results)
            errors = [(i + 1, r.error) for i, r in enumerate(results) if r.error]
            msg = f"Elaborato in {total * 1000:.0f} ms – {out.shape[1]}x{out.shape[0]} px"
            if self.view_upto is not None:
                msg = (f"VISTA: immagine in ingresso al passo {self.view_upto + 1} – "
                       + self._edit_hint() + "   |   " + msg)
            if errors:
                msg += "   ⚠ " + "; ".join(f"passo {i}: {e}" for i, e in errors)
            self.status.set(msg)
        if self._pending:
            self._pending = False
            self._start_process()

    def _refresh_view(self):
        showing_orig = self.show_orig.get() and self.result is not None
        img = self.original if self.show_orig.get() or self.result is None else self.result
        self.viewer.badge = "ORIGINALE (senza filtri)" if showing_orig and self.pipeline.steps else ""
        self.viewer.set_image(img)
        self._update_hist()

    def _update_hist(self):
        if not self.show_hist.get() or self.viewer.img8 is None:
            return
        i = self._selected_index()
        region = self.pipeline.steps[i].region if i is not None else None
        showing_orig = self.show_orig.get() or self.result is None
        self.hist.set_images(self.viewer.img8, self._orig8, region, showing_original=showing_orig)

    def _toggle_hist(self):
        if self.show_hist.get():
            self.hist.pack(side="bottom", fill="x", before=self.viewer)
            self._update_hist()
        else:
            self.hist.pack_forget()

    def _in_lab(self) -> bool:
        return self.sections.select() == str(self.lab)

    def _in_video(self) -> bool:
        return self.sections.select() == str(self.video)

    def _in_side(self) -> bool:
        """Sezioni diverse dall'enhancement (laboratorio, video): hanno comandi propri."""
        return self._in_lab() or self._in_video()

    def _typing(self) -> bool:
        """True se il fuoco è in un campo di testo o la sezione attiva non è l'enhancement."""
        w = self.focus_get()
        cls = w.winfo_class() if w is not None else ""
        return self._in_side() or cls in ("Entry", "TEntry", "Text", "Spinbox", "TSpinbox",
                                         "TCombobox", "Listbox")

    def _key_toggle_hist(self):
        if self._typing():
            return
        self.show_hist.set(not self.show_hist.get())
        self._toggle_hist()

    def _space_on_widget(self, event, default_script):
        """Spazio su pulsanti/caselle/alberi: azione standard solo fuori dall'enhancement."""
        if self._in_side() and default_script:
            self.tk.eval(default_script.replace("%W", str(event.widget)))
        # Altrimenti niente: l'evento prosegue fino al binding della finestra (_space_press).

    def _space_press(self):
        # Su X11 (Linux) l'autorepeat genera coppie rilascio+pressione mentre il tasto
        # è tenuto giù: annullando il rilascio in sospeso la vista non sfarfalla.
        if self._space_job is not None:
            self.after_cancel(self._space_job)
            self._space_job = None
        if self._space_held or self._typing():
            return
        self._space_held = True
        self._hold_original(True)

    def _space_release(self):
        if not self._space_held:
            return
        if self._space_job is not None:
            self.after_cancel(self._space_job)
        self._space_job = self.after(SPACE_RELEASE_MS, self._space_really_released)

    def _space_really_released(self):
        self._space_job = None
        self._space_held = False
        self._hold_original(False)

    def _space_focus_out(self, event):
        # Se la finestra perde il fuoco con Spazio premuto il rilascio non arriva:
        # si torna comunque all'immagine elaborata. L'evento arriva dal widget che aveva
        # il fuoco (non dalla finestra), quindi si controlla poco dopo se il programma
        # ha ancora il fuoco: se è solo passato a un altro widget, Spazio resta premuto.
        if self._space_held:
            self.after(SPACE_RELEASE_MS, self._space_check_focus)

    def _space_check_focus(self):
        if self._space_held and self.focus_get() is None:
            self._space_release()

    def _hold_original(self, on):
        if self.show_orig.get() != on:
            self.show_orig.set(on)
            self._refresh_view()

    def _on_hover(self, x, y, rgb):
        self.pixel.set("" if x is None else f"x={x}  y={y}   RGB={rgb}   zoom {self.viewer.zoom * 100:.0f}%")

    # ============================================ aree di applicazione
    def _update_area_panel(self):
        i = self._selected_index()
        if i is None:
            self.area_label.config(text="Seleziona un passo della catena")
            self.viewer.overlay_region = None
            for w in self._area_widgets:
                w.state(["!disabled"])
        else:
            step = self.pipeline.steps[i]
            f = self.registry.get(step.filter_id)
            whole = bool(f and f.whole_image)
            for w in self._area_widgets:
                w.state(["disabled"] if whole else ["!disabled"])
            if whole and step.region:
                # area rimasta da prima (o da un vecchio progetto): non ha senso, si toglie
                step.region = None
                self.chain.item(str(i), text=f"{i + 1}. {f.name}")
                self.status.set(f"Area rimossa: «{f.name}» agisce sempre sull'intera immagine")
                self.schedule_process()
            if whole:
                self.area_label.config(text=f"«{f.name}» agisce sempre sull'intera immagine: "
                                            "non si può limitare a un'area.")
            else:
                self.area_label.config(text="Applicato a: " + describe_region(step.region))
            self.viewer.overlay_region = step.region
            if step.region:
                self.feather_var.set(step.region["feather"])
                self.invert_var.set(step.region["invert"])
        self.viewer.redraw()
        self._update_hist()

    def _edit_hint(self):
        if not self.edit_mode:
            return ""
        if self.edit_mode[0] == "points":
            return "scegli/trascina i punti, poi 'Fine selezione punti'"
        if self.viewer.tool == "polygon":
            return (f"clic = vertice, Backspace/{MOD_LABEL}Z = togli l'ultimo, "
                    "doppio clic o Invio = chiudi, Esc = annulla")
        return "trascina per disegnare l'area (Esc = annulla)"

    def _begin_view_of_step(self, i):
        self.view_upto = i
        self.schedule_process()

    def _end_edit(self):
        self.edit_mode = None
        self.viewer.set_tool(None)
        self.viewer.points = []
        restore = getattr(self, "_preview_restore", None)
        if restore:                               # fine anteprima: parametri originali
            self._preview_restore = None
            uid, saved = restore
            for s in self.pipeline.steps:
                if s.uid == uid:
                    s.params.update(saved)
            self._suspend_undo = False
            self.schedule_process()              # registra in Annulla solo il risultato finale
        if self.view_upto is not None:
            self.view_upto = None
            self.schedule_process()

    def start_region(self, tool):
        i = self._selected_index()
        if i is not None and getattr(self.registry.get(self.pipeline.steps[i].filter_id), "whole_image", False):
            return
        if i is None or self.original is None:
            messagebox.showinfo(APP_NAME, "Apri un'immagine e seleziona un passo della catena.")
            return
        self._end_edit()
        self.edit_mode = ("region", i)
        self.viewer.on_region_done = self._region_done
        self.viewer.set_tool(tool)
        self._begin_view_of_step(i)
        self.status.set(self._edit_hint())

    def _region_done(self, region):
        if not self.edit_mode or self.edit_mode[0] != "region":
            return
        i = self.edit_mode[1]
        try:
            feather = float(self.feather_var.get())
        except (tk.TclError, ValueError):
            feather = 0.0
        region.update(feather=feather, invert=bool(self.invert_var.get()))
        self.pipeline.steps[i].region = normalize_region(region)
        self._end_edit()
        self._fill_chain(select=i)
        self.schedule_process()

    def clear_region(self):
        i = self._selected_index()
        if i is None:
            return
        self._end_edit()
        self.pipeline.steps[i].region = None
        self._fill_chain(select=i)
        self.schedule_process()

    def _region_options_changed(self):
        i = self._selected_index()
        if i is None or not self.pipeline.steps[i].region:
            return
        try:
            feather = max(0.0, float(self.feather_var.get()))
        except (tk.TclError, ValueError):
            return
        r = dict(self.pipeline.steps[i].region, feather=feather, invert=bool(self.invert_var.get()))
        if r != self.pipeline.steps[i].region:
            self.pipeline.steps[i].region = r
            self._update_area_panel()
            self.schedule_process()

    # ========================================== punti (es. prospettiva)
    def _step_points(self, i):
        step = self.pipeline.steps[i]
        f = self.registry.get(step.filter_id)
        return [[step.params[x] / 100.0, step.params[y] / 100.0] for x, y in f.point_params]

    def start_points(self, i):
        if self.original is None:
            messagebox.showinfo(APP_NAME, "Apri prima un'immagine.")
            return
        self._end_edit()
        step = self.pipeline.steps[i]
        f = self.registry.get(step.filter_id)
        if f.points_preview:
            # es. notch: si clicca sullo spettro, cioè sull'USCITA del passo in modalità anteprima.
            # Le modifiche temporanee non finiscono nella storia di Annulla.
            self._record_undo()
            self._suspend_undo = True
            self._preview_restore = (step.uid, {k: step.params.get(k) for k in f.points_preview})
            step.params.update(f.points_preview)
        self.edit_mode = ("points", i)
        self.viewer.max_points = len(f.point_params)
        self.viewer.point_labels = [f"P{k + 1}" for k in range(len(f.point_params))]
        self.viewer.points = self._step_points(i)
        self._last_npts = len(self.viewer.points)
        self.viewer.on_points_changed = self._points_changed
        self.viewer.set_tool("points")
        self._begin_view_of_step(i + 1 if f.points_preview else i)
        self._build_params()

    def reset_points(self):
        self._last_npts = 0
        self.viewer.points = []
        self.viewer.redraw()
        self._points_changed([], final=False)     # es. notch: nessun punto = nessun notch attivo

    def stop_points(self):
        i = self.edit_mode[1] if self.edit_mode else None
        self._end_edit()
        if i is not None:
            self._fill_chain(select=i)

    @staticmethod
    def _order_quad(pts):
        """Ordina 4 punti: alto-sx, alto-dx, basso-dx, basso-sx."""
        import math
        cx = sum(p[0] for p in pts) / 4
        cy = sum(p[1] for p in pts) / 4
        pts = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))   # senso orario (y in giù)
        start = min(range(4), key=lambda k: pts[k][0] + pts[k][1])
        return pts[start:] + pts[:start]

    def _points_changed(self, pts, final):
        if not self.edit_mode or self.edit_mode[0] != "points":
            return
        i = self.edit_mode[1]
        step = self.pipeline.steps[i]
        f = self.registry.get(step.filter_id)
        if f.points_as_quad and not final:       # la prospettiva serve con tutti e 4 i punti
            return
        if f.points_count_param:
            step.params[f.points_count_param] = len(pts)
            if f.points_count_param in self._param_vars:
                self._param_vars[f.points_count_param].set(len(pts))
            if f.points_count_param in self._param_scales:
                self._param_scales[f.points_count_param].set(len(pts))
        if f.points_as_quad and len(pts) == 4 and getattr(self, "_last_npts", 4) < 4:
            pts = self._order_quad(pts)          # appena completati i 4 clic
            self.viewer.points = [list(p) for p in pts]
            self.viewer.redraw()
        self._last_npts = len(pts)
        for (px, py), (nx, ny) in zip(pts, f.point_params):
            for name, val in ((nx, px), (ny, py)):
                v = round(val * 100.0, 2)
                step.params[name] = v
                if name in self._param_vars:
                    self._param_vars[name].set(v)
                if name in self._param_scales:
                    self._param_scales[name].set(v)
        # la vista resta sull'ingresso del passo: ricalcolo solo per aggiornare la cache
        self.schedule_process()

    # ====================================================== drag & drop
    def _enable_drop(self):
        if DND_FILES is None:
            return
        try:
            self.drop_target_register(DND_FILES)
            self.dnd_bind("<<Drop>>", self._on_drop)
            self.viewer.empty_text = f"Trascina qui un'immagine  oppure  File > Apri immagine… ({MOD_LABEL}O)"
            self.viewer.redraw()
        except Exception:
            pass

    def _on_drop(self, event):
        files = self.tk.splitlist(event.data)          # gestisce percorsi con spazi {…}
        if not files:
            return
        path = files[0]
        if self._in_video():
            if path.lower().endswith(VIDEO_EXT):
                self.video.load(path)
            else:
                messagebox.showwarning(APP_NAME, "Formato video non supportato: " + Path(path).name)
            return
        if path.lower().endswith(VIDEO_EXT):            # un video trascinato altrove: va nella sezione Video
            self.open_video(path)
            return
        if self._in_lab():
            if path.lower().endswith(READ_EXT):
                self.lab.load(path)
            else:
                messagebox.showwarning(APP_NAME, "Formato non supportato: " + Path(path).name)
            return
        if path.lower().endswith((".json",)):
            self.open_project(path)
        elif path.lower().endswith(READ_EXT):
            self.open_image(path)
        else:
            messagebox.showwarning(APP_NAME, f"Formato non supportato:\n{Path(path).name}")
        if len(files) > 1:
            self.status.set(self.status.get() + f"   (aperto solo il primo di {len(files)} file)")

    # ======================================================== descrizioni
    def describe_selected_step(self):
        i = self._selected_index()
        if getattr(self, "_desc_source", "chain") == "lib" and self._selected_lib_filter() is not None:
            return self.describe_filter(self._selected_lib_filter())
        if i is None:
            f = self._selected_lib_filter()
            if f is None:
                messagebox.showinfo(APP_NAME, "Seleziona un filtro nella catena o nella libreria.")
                return
            return self.describe_filter(f)
        step = self.pipeline.steps[i]
        self.describe_filter(self.registry.get(step.filter_id), step, i)

    def describe_filter(self, f, step=None, index=None):
        if f is None:
            return
        win = tk.Toplevel(self)
        win.title(f"Descrizione – {f.name}")
        win.transient(self)
        win.geometry("560x520")
        txt = tk.Text(win, wrap="word", font=(SANS, 10), padx=12, pady=10,
                      relief="flat", background="#fafafa")
        sb = ttk.Scrollbar(win, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        ttk.Button(win, text="Chiudi", command=win.destroy).pack(side="bottom", pady=6)
        sb.pack(side="right", fill="y")
        txt.pack(fill="both", expand=True)
        txt.tag_configure("h1", font=(SANS, 14, "bold"))
        txt.tag_configure("h2", font=(SANS, 10, "bold"), spacing1=10)
        txt.tag_configure("muted", foreground="#666")
        txt.tag_configure("warn", foreground="#a15c00")

        txt.insert("end", f.name + "\n", "h1")
        origin = "plug-in" if Path(f.source).parent.name == "plugins" else "filtro integrato"
        txt.insert("end", f"{f.category}  ·  {origin}  ·  id {f.id}  ·  v{f.version}\n", "muted")
        txt.insert("end", "\nIn breve\n", "h2")
        txt.insert("end", f.description + "\n")
        info = (f.info or "").strip()
        if info:
            for block in info.split("\n\n"):
                block = block.strip()
                title, _, body = block.partition(":")
                if title in ("Come funziona", "Quando usarlo", "Attenzione"):
                    txt.insert("end", "\n" + title + "\n", "h2")
                    body = " ".join(body.split())
                    txt.insert("end", body[:1].upper() + body[1:] + "\n",
                               "warn" if title == "Attenzione" else ())
                else:
                    txt.insert("end", "\n" + " ".join(block.split()) + "\n")
        if f.params:
            current = step.params if step else f.defaults()
            head = (f"Parametri usati nel passo {index + 1}" if step else "Parametri (valori predefiniti)")
            txt.insert("end", "\n" + head + "\n", "h2")
            for p in f.params:
                line = f"•  {p.label}: {current.get(p.name, p.default)}"
                if step and current.get(p.name) != p.default:
                    line += f"   (predefinito {p.default})"
                txt.insert("end", line + "\n")
        if step:
            txt.insert("end", "\nArea di applicazione\n", "h2")
            txt.insert("end", describe_region(step.region).capitalize() + "\n")
        if step and not step.enabled:
            txt.insert("end", "\nQuesto passo è DISATTIVATO e non viene applicato.\n", "warn")
        txt.config(state="disabled")

    # ================================================================ file
    # ================================================== lavoro non salvato
    def has_unsaved_work(self) -> bool:
        """C'è un'immagine con una catena di filtri modificata dopo l'ultimo salvataggio."""
        return (self.original is not None and bool(self.pipeline.steps)
                and self._chain_state() != self._saved_chain)

    def confirm_discard(self, action: str) -> bool:
        """Chiede se salvare prima di `action`. True = si può procedere."""
        if not self.has_unsaved_work():
            return True
        name = Path(self.info["path"]).name if self.info else "immagine"
        n = len(self.pipeline.steps)
        ans = messagebox.askyesnocancel(
            APP_NAME,
            f"Il lavoro su «{name}» ({n} {'filtro' if n == 1 else 'filtri'} nella catena) non è stato "
            f"salvato.\n\nSalvare il progetto prima di {action}?\n\n"
            "Sì = salva il progetto    No = scarta le modifiche    Annulla = torna indietro",
            icon="warning", default="cancel")
        if ans is None:
            return False
        if ans:
            return self.save_project()
        return True

    def quit_app(self):
        if (self.confirm_discard("uscire") and self.lab.confirm_discard("uscire")
                and self.video.confirm_discard("uscire")):
            self.destroy()

    def open_image(self, path=None, keep_chain=False):
        """Apre un'immagine. Una nuova immagine è un nuovo lavoro: la catena riparte vuota
        (keep_chain=True solo quando l'immagine viene aperta da un progetto)."""
        if not keep_chain and not self.confirm_discard("aprire un'altra immagine"):
            return False
        path = path or filedialog.askopenfilename(
            title="Apri immagine",
            filetypes=[("Immagini", " ".join("*" + e for e in READ_EXT)), ("Tutti i file", "*.*")])
        if not path:
            return False
        try:
            self.original, self.info = load_image(path)
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc))
            return False
        self.result = None
        self._orig8 = to_uint8(self.original)
        self._end_edit()
        if not keep_chain and self.pipeline.steps:
            self._record_undo()
            self.pipeline.steps = []           # Ctrl+Z la riporta, se serve
            self._fill_chain()
            self._saved_chain = self._chain_state()
        self.pipeline.invalidate()
        self.title(f"{APP_NAME} – {Path(path).name}")
        self.viewer.set_image(self.original, keep_view=False)
        self.status.set(f"Aperta {Path(path).name}  –  SHA-256 {self.info['sha256'][:16]}…")
        self.schedule_process()
        return True

    def save_project(self):
        path = filedialog.asksaveasfilename(title="Salva progetto", defaultextension=".eip.json",
                                            filetypes=[("Progetto EIP", "*.json")])
        if not path:
            return False
        try:
            check_not_original(path, *self.protected_paths())
        except OverwriteOriginalError as exc:
            messagebox.showerror(APP_NAME, str(exc))
            return False
        data = self.pipeline.to_dict()
        data["app"] = f"{APP_NAME} {APP_VERSION}"
        if self.info:
            data["source"] = {"path": self.info["path"], "sha256": self.info["sha256"]}
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        self._saved_chain = self._chain_state()
        self.status.set(f"Progetto salvato: {path}")
        return True

    def protected_paths(self) -> tuple:
        """File originali aperti (enhancement, video, laboratorio): mai sovrascrivibili."""
        return tuple(p for p in ((self.info or {}).get("path"), self.lab.path, self.video.path) if p)

    def open_project(self, path=None):
        if not self.confirm_discard("aprire un altro progetto"):
            return
        path = path or filedialog.askopenfilename(title="Apri progetto",
                                          filetypes=[("Progetto EIP", "*.json")])
        if not path:
            return
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        warnings = self.pipeline.load_dict(data)
        self._saved_chain = self._chain_state()
        src = data.get("source")
        if src and self.original is None and Path(src["path"]).exists():
            self.open_image(src["path"], keep_chain=True)
        if src and self.info and self.info["sha256"] != src["sha256"]:
            warnings.append("L'immagine aperta NON corrisponde (SHA-256 diverso) a quella "
                            "con cui il progetto è stato creato.")
        self._fill_chain(select=0 if self.pipeline.steps else None)
        self.schedule_process()
        if warnings:
            messagebox.showwarning(APP_NAME, "\n\n".join(warnings))

    def _need_result(self):
        if self.original is None:
            messagebox.showinfo(APP_NAME, "Apri prima un'immagine.")
            return None
        return self.pipeline.process_with_results(self.original)      # sincrono: risultato aggiornato

    def export_image(self):
        done = self._need_result()
        if done is None:
            return
        out, _ = done
        path = filedialog.asksaveasfilename(
            title="Esporta immagine", defaultextension=".png",
            filetypes=[("PNG (senza perdita)", "*.png"), ("TIFF 16 bit", "*.tif"),
                       ("JPEG (con perdita!)", "*.jpg"), ("BMP", "*.bmp")])
        if not path:
            return
        try:
            save_image(out, path, bits16=path.lower().endswith((".tif", ".tiff")),
                       protect=self.protected_paths())
        except OverwriteOriginalError as exc:
            messagebox.showerror(APP_NAME, str(exc))
            return
        self.status.set(f"Esportata {path}  –  SHA-256 {sha256_file(path)[:16]}…")

    def export_report(self):
        done = self._need_result()
        if done is None:
            return
        out, results = done
        operator = simpledialog.askstring(APP_NAME, "Operatore (nome e cognome):", parent=self) or ""
        notes = simpledialog.askstring(APP_NAME, "Note (facoltative):", parent=self) or ""
        path = filedialog.asksaveasfilename(title="Esporta report", defaultextension=".html",
                                            filetypes=[("Report HTML", "*.html")])
        if not path:
            return
        try:
            check_not_original(path, *self.protected_paths())
        except OverwriteOriginalError as exc:
            messagebox.showerror(APP_NAME, str(exc))
            return
        ver = verify_original(self.info)
        html = build_report(self.info, self.original, out, self.pipeline, self.registry, operator, notes,
                            verification=ver, results=results)
        Path(path).write_text(html, encoding="utf-8")
        if ver["status"] != "ok":
            messagebox.showwarning(APP_NAME, "Report salvato, ma la verifica di integrità dell'originale "
                                   "NON è riuscita (file cambiato o non trovato dopo l'apertura): "
                                   "l'avviso è riportato nel report.")
        question = ("Report salvato. Integrità dell'originale verificata (SHA-256 invariato).\n\n"
                    "Aprirlo ora?" if ver["status"] == "ok" else "Aprire il report ora?")
        if messagebox.askyesno(APP_NAME, question):
            open_path(path)

    # ============================================================ plug-in
    def reload_plugins(self):
        self.registry.load()
        self.pipeline.invalidate()
        self._fill_library()
        self.video.refresh_library()
        self._fill_chain(select=self._selected_index())
        self.schedule_process()
        n_err = len(self.registry.errors)
        self.status.set(f"Plug-in ricaricati: {len(self.registry.filters)} filtri"
                        + (f", {n_err} errori" if n_err else ""))
        if n_err:
            self.show_plugin_errors()

    def open_video(self, path=None):
        self.sections.select(self.video)
        if path:
            self.video.load(path)
        else:
            self.video.open_dialog()

    def open_plugin_folder(self):
        open_path(self.root_dir / "plugins")

    def show_plugin_errors(self):
        if not self.registry.errors:
            messagebox.showinfo(APP_NAME, "Nessun errore di caricamento.")
            return
        win = tk.Toplevel(self)
        win.title("Errori di caricamento plug-in")
        txt = tk.Text(win, width=100, height=30, font=(MONO, 9))
        txt.pack(fill="both", expand=True)
        for path, tb in self.registry.errors:
            txt.insert("end", f"=== {path}\n{tb}\n\n")
        txt.config(state="disabled")
