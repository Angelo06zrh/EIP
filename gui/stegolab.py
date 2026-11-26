"""Laboratorio di steganalisi e steganografia (seconda sezione della finestra).

Lavora su immagini uint8 lette direttamente dal file (non sulla pipeline di
enhancement) e non modifica mai il file aperto: l'immagine con il messaggio
viene salvata come NUOVO file in formato senza perdita.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from core import stego
from core.imageio import READ_EXT, OverwriteOriginalError, check_not_original

from .viewer import ImageViewer
from .sistema import MONO, SANS

BIT_CHANNELS = {"Tutti (a colori)": "RGB", "Rosso": "R", "Verde": "G", "Blu": "B"}


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class StegoLab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.img: np.ndarray | None = None      # immagine in analisi / copertina
        self.path: str | None = None
        self.stego_img: np.ndarray | None = None
        self.change_map: np.ndarray | None = None
        self.plane: np.ndarray | None = None
        self.file_payload: tuple[str, bytes] | None = None
        self.extracted: stego.Extracted | None = None
        self.stego_saved = True                  # l'immagine stego corrente è stata salvata?
        self._build()

    # ================================================================ UI
    def _build(self):
        top = ttk.Frame(self, padding=(6, 4))
        top.pack(fill="x")
        ttk.Button(top, text="Apri immagine…", command=self.open_dialog).pack(side="left")
        ttk.Button(top, text="Usa l'immagine aperta nell'enhancement",
                   command=self.use_main_image).pack(side="left", padx=4)
        self.img_info = tk.StringVar(value="Nessuna immagine: aprine una o trascinala qui.")
        ttk.Label(top, textvariable=self.img_info, foreground="#444").pack(side="left", padx=10)

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True)

        left = ttk.Frame(paned, padding=4)
        self.tabs = ttk.Notebook(left)
        self.tabs.pack(fill="both", expand=True)
        self.tabs.add(self._build_embed_tab(self.tabs), text="① Steganografia")
        self.tabs.add(self._build_analysis_tab(self.tabs), text="② Steganalisi ed estrazione")
        paned.add(left, weight=0)

        right = ttk.Frame(paned)
        bar = ttk.Frame(right, padding=(4, 2))
        bar.pack(fill="x")
        # selettore della vista: compare solo quando c'è più di una cosa da mostrare
        # (piano di bit, immagine stego, mappa delle modifiche)
        self.view_box = ttk.Frame(bar)
        ttk.Label(self.view_box, text="Vista:").pack(side="left")
        self.view_var = tk.StringVar(value="Immagine")
        self.view_cb = ttk.Combobox(self.view_box, textvariable=self.view_var, state="readonly", width=34)
        self.view_cb.pack(side="left", padx=4)
        self.view_cb.bind("<<ComboboxSelected>>", lambda e: self._show())
        ttk.Button(bar, text="Adatta", command=lambda: self.viewer.fit()).pack(side="right")
        ttk.Button(bar, text="100%", command=lambda: self.viewer.set_zoom(1.0)).pack(side="right")
        self.pixel = tk.StringVar()
        ttk.Label(bar, textvariable=self.pixel, foreground="#555").pack(side="right", padx=8)

        self.chart = tk.Canvas(right, height=150, background="#1e1e1e", highlightthickness=0)
        self.chart.pack(side="bottom", fill="x")
        self.chart.bind("<Configure>", lambda e: self._draw_chart())
        self._chart_data = None
        self.viewer = ImageViewer(right, on_hover=self._on_hover)
        self.viewer.empty_text = "Laboratorio: apri o trascina un'immagine (PNG/BMP/TIFF consigliati)"
        self.viewer.pack(fill="both", expand=True)
        paned.add(right, weight=1)

    def _build_embed_tab(self, parent):
        f = ttk.Frame(parent, padding=6)
        ttk.Label(f, wraplength=330, foreground="#555", justify="left",
                  text="Nasconde un testo o un file negli ultimi bit dei pixel. Il file aperto "
                       "non viene modificato: il risultato si salva come nuovo file PNG/BMP/TIFF."
                  ).pack(anchor="w", pady=(0, 6))
        ttk.Label(f, text="Messaggio di testo").pack(anchor="w")
        self.msg = tk.Text(f, height=7, width=40, wrap="word", font=(SANS, 10))
        self.msg.pack(fill="x")
        self.msg.bind("<KeyRelease>", lambda e: self._update_capacity())
        fr = ttk.Frame(f)
        fr.pack(fill="x", pady=4)
        ttk.Label(fr, text="oppure un file:").pack(side="left")
        ttk.Button(fr, text="Scegli file…", command=self.choose_file).pack(side="left", padx=4)
        ttk.Button(fr, text="✕", width=3, command=self.clear_file).pack(side="left")
        self.file_label = ttk.Label(f, text="", foreground="#555")
        self.file_label.pack(anchor="w")

        opt = ttk.LabelFrame(f, text="Opzioni", padding=4)
        opt.pack(fill="x", pady=6)
        pw = ttk.Frame(opt)
        pw.pack(fill="x")
        ttk.Label(pw, text="Password").pack(side="left")
        self.pw_embed = ttk.Entry(pw, show="•", width=22)
        self.pw_embed.pack(side="left", padx=4)
        self.random_var = tk.BooleanVar(value=False)
        self.encrypt_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opt, text="Posizioni casuali (derivate dalla password)",
                        variable=self.random_var).pack(anchor="w")
        ttk.Checkbutton(opt, text="Cifra il messaggio (con la password)",
                        variable=self.encrypt_var).pack(anchor="w")
        row = ttk.Frame(opt)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="Metodo").pack(side="left")
        self.method_var = tk.StringVar(value=stego.METHODS[0])
        ttk.Combobox(row, values=stego.METHODS, textvariable=self.method_var, state="readonly",
                     width=20).pack(side="left", padx=4)
        ttk.Label(row, text="Bit/canale").pack(side="left", padx=(6, 0))
        self.bits_var = tk.StringVar(value="1")
        cb = ttk.Combobox(row, values=["1", "2"], textvariable=self.bits_var, state="readonly", width=3)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self._update_capacity())

        self.cap_label = ttk.Label(f, text="", foreground="#555", wraplength=330, justify="left")
        self.cap_label.pack(anchor="w")
        ttk.Button(f, text="Inserisci il messaggio", command=self.do_embed).pack(fill="x", pady=(6, 2))
        self.save_btn = ttk.Button(f, text="Salva immagine stego…", command=self.save_stego,
                                   state="disabled")
        self.save_btn.pack(fill="x")
        self.embed_stats = ttk.Label(f, text="", wraplength=330, justify="left", font=(MONO, 9))
        self.embed_stats.pack(anchor="w", pady=6)
        return f

    def _build_analysis_tab(self, parent):
        f = ttk.Frame(parent, padding=6)
        ttk.Label(f, wraplength=330, foreground="#555", justify="left",
                  text="Analizza l'immagine in alto. Per verificare un inserimento, salva "
                       "l'immagine stego e riaprila: si analizza il file vero, non la copia in memoria."
                  ).pack(anchor="w", pady=(0, 6))

        bp = ttk.LabelFrame(f, text="Piani di bit", padding=4)
        bp.pack(fill="x")
        row = ttk.Frame(bp)
        row.pack(fill="x")
        self.plane_ch = tk.StringVar(value="Tutti (a colori)")
        ttk.Combobox(row, values=list(BIT_CHANNELS), textvariable=self.plane_ch, state="readonly",
                     width=15).pack(side="left")
        ttk.Label(row, text="bit").pack(side="left", padx=(6, 2))
        self.plane_bit = tk.IntVar(value=0)
        ttk.Spinbox(row, from_=0, to=7, textvariable=self.plane_bit, width=3,
                    command=self.show_plane).pack(side="left")
        ttk.Button(row, text="Mostra", command=self.show_plane).pack(side="left", padx=4)
        ttk.Label(bp, text="bit 0 = meno significativo: in una foto normale sembra rumore; "
                           "zone con struttura diversa possono contenere dati.",
                  foreground="#777", wraplength=320).pack(anchor="w")

        st = ttk.LabelFrame(f, text="Test statistici", padding=4)
        st.pack(fill="x", pady=6)
        ttk.Button(st, text="Attacco chi-quadro (Westfeld-Pfitzmann)",
                   command=self.run_chi2).pack(fill="x")
        ttk.Button(st, text="Statistiche LSB per canale", command=self.run_stats).pack(fill="x", pady=2)

        ex = ttk.LabelFrame(f, text="Estrazione", padding=4)
        ex.pack(fill="x")
        row = ttk.Frame(ex)
        row.pack(fill="x")
        ttk.Label(row, text="Password (se usata)").pack(side="left")
        self.pw_extract = ttk.Entry(row, show="•", width=18)
        self.pw_extract.pack(side="left", padx=4)
        ttk.Button(ex, text="Estrai messaggio", command=self.do_extract).pack(fill="x", pady=2)
        self.save_extracted_btn = ttk.Button(ex, text="Salva il contenuto estratto…",
                                             command=self.save_extracted, state="disabled")
        self.save_extracted_btn.pack(fill="x")
        ttk.Label(ex, text="Le opzioni (bit, posizioni, cifratura) vengono riconosciute da sole.",
                  foreground="#777", wraplength=320).pack(anchor="w")

        ttk.Label(f, text="Risultati", font=(SANS, 9, "bold")).pack(anchor="w", pady=(8, 0))
        self.out = tk.Text(f, height=12, width=40, wrap="word", font=(MONO, 9),
                           background="#fafafa", relief="flat")
        self.out.pack(fill="both", expand=True)
        self.out.config(state="disabled")
        return f

    # =========================================================== helpers
    def _log(self, text: str, clear=True):
        self.out.config(state="normal")
        if clear:
            self.out.delete("1.0", "end")
        self.out.insert("end", text + "\n")
        self.out.config(state="disabled")

    def _need_image(self) -> bool:
        if self.img is None:
            messagebox.showinfo("Laboratorio", "Apri prima un'immagine nel laboratorio.")
            return False
        return True

    def _set_views(self, select=None):
        views = []
        if self.img is not None:
            views.append("Immagine")
        if self.plane is not None:
            views.append("Piano di bit")
        if self.stego_img is not None:
            views += ["Immagine stego (non salvata)", "Mappa delle modifiche (bianco = cambiato)"]
        self.view_cb.config(values=views)
        if len(views) > 1:
            self.view_box.pack(side="left")
        else:
            self.view_box.pack_forget()
        if select in views:
            self.view_var.set(select)
        elif self.view_var.get() not in views:
            self.view_var.set(views[0] if views else "")
        self._show()

    def _show(self):
        v = self.view_var.get()
        img = {"Immagine": self.img, "Piano di bit": self.plane,
               "Immagine stego (non salvata)": self.stego_img,
               "Mappa delle modifiche (bianco = cambiato)": self.change_map}.get(v)
        self.viewer.set_image(None if img is None else img.astype(np.float32) / 255.0)

    def _on_hover(self, x, y, rgb):
        if x is None:
            self.pixel.set("")
            return
        # valori esatti dell'immagine (non della vista), con i bit meno significativi
        v = self.view_var.get()
        src = self.stego_img if v.startswith("Immagine stego") else self.img
        if src is None or y >= src.shape[0] or x >= src.shape[1]:
            self.pixel.set(f"x={x} y={y}")
            return
        px = src[y, x]
        bits = " ".join(f"{int(c):08b}" for c in px)
        self.pixel.set(f"x={x} y={y}  RGB={tuple(int(c) for c in px)}  bit: {bits}")

    # ============================================================ apertura
    def open_dialog(self):
        path = filedialog.askopenfilename(
            title="Apri immagine nel laboratorio",
            filetypes=[("Immagini", " ".join("*" + e for e in READ_EXT)), ("Tutti i file", "*.*")])
        if path:
            self.load(path)

    def confirm_discard(self, action: str) -> bool:
        """Se c'è un'immagine stego non salvata chiede cosa fare. True = si può procedere."""
        if self.stego_img is None or self.stego_saved:
            return True
        ans = messagebox.askyesnocancel(
            "Laboratorio",
            f"L'immagine con il messaggio nascosto non è stata salvata.\n\nSalvarla prima di {action}?\n\n"
            "Sì = salva    No = scarta    Annulla = torna indietro",
            icon="warning", default="cancel")
        if ans is None:
            return False
        return self.save_stego(reopen=False) if ans else True

    def use_main_image(self):
        info = self.app.info
        if not info:
            messagebox.showinfo("Laboratorio", "Nessuna immagine aperta nella sezione di enhancement.")
            return
        self.load(info["path"])

    def load(self, path, ask=True):
        if ask and not self.confirm_discard("aprire un'altra immagine"):
            return
        try:
            img, warnings = stego.load_uint8(path)
        except Exception as exc:
            messagebox.showerror("Laboratorio", str(exc))
            return
        self.img, self.path = img, str(path)
        self.stego_img = self.change_map = self.plane = None
        self.stego_saved = True
        self.extracted = None
        self.save_btn.config(state="disabled")
        self.save_extracted_btn.config(state="disabled")
        self._chart_data = None
        self._draw_chart()
        h, w = img.shape[:2]
        self.img_info.set(f"{Path(path).name} – {w}x{h} px – SHA-256 {_sha256(path)[:16]}…")
        self._log(f"Aperta: {path}\nSHA-256: {_sha256(path)}"
                  + "".join(f"\nAvviso: {x}" for x in warnings))
        self._update_capacity()
        self._set_views("Immagine")
        self.viewer.fit()

    # ========================================================= inserimento
    def choose_file(self):
        path = filedialog.askopenfilename(title="File da nascondere")
        if not path:
            return
        data = Path(path).read_bytes()
        self.file_payload = (Path(path).name, data)
        self.file_label.config(text=f"File: {Path(path).name} ({len(data)} byte) – sostituisce il testo")
        self._update_capacity()

    def clear_file(self):
        self.file_payload = None
        self.file_label.config(text="")
        self._update_capacity()

    def _payload(self):
        if self.file_payload:
            name, data = self.file_payload
            return data, name, True
        return self.msg.get("1.0", "end-1c").encode("utf-8"), "", False

    def _update_capacity(self):
        if self.img is None:
            self.cap_label.config(text="")
            return
        bits = int(self.bits_var.get())
        cap = stego.capacity_bytes(self.img.shape, bits)
        data, name, _ = self._payload()
        need = len(data) + len(name.encode("utf-8"))
        pct = 100.0 * need / max(cap, 1)
        self.cap_label.config(
            text=f"Capacità con {bits} bit/canale: {cap:,} byte. Messaggio: {need:,} byte "
                 f"({pct:.2f}%)".replace(",", "."),
            foreground="#b00020" if need > cap else "#555")

    def do_embed(self):
        if not self._need_image():
            return
        data, name, is_file = self._payload()
        if not data:
            messagebox.showinfo("Laboratorio", "Scrivi un messaggio o scegli un file.")
            return
        password = self.pw_embed.get()
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            out, rep = stego.embed(self.img, data, name=name, is_file=is_file, password=password,
                                   randomize=self.random_var.get(), encrypt=self.encrypt_var.get(),
                                   method=self.method_var.get(), bits=int(self.bits_var.get()))
        except stego.StegoError as exc:
            messagebox.showerror("Laboratorio", str(exc))
            return
        finally:
            self.config(cursor="")
        self.stego_img = out
        self.stego_saved = False
        self.change_map = stego.lsb_change_map(self.img, out)
        self.save_btn.config(state="normal")
        psnr = "∞" if rep.psnr == float("inf") else f"{rep.psnr:.2f} dB"
        self.embed_stats.config(text=(
            f"Byte nascosti (con intestazione): {rep.stream_bytes}\n"
            f"Slot usati: {rep.slots_used} ({rep.percent:.2f}% della capacità)\n"
            f"Valori modificati: {rep.values_changed}\n"
            f"Pixel modificati:  {rep.pixels_changed}\n"
            f"PSNR rispetto all'originale: {psnr}\n"
            "Nota: in media cambia solo metà dei bit scritti."))
        self._set_views("Mappa delle modifiche (bianco = cambiato)")

    def save_stego(self, reopen=True) -> bool:
        if self.stego_img is None:
            return False
        stem = Path(self.path).stem if self.path else "immagine"
        path = filedialog.asksaveasfilename(
            title="Salva immagine stego", defaultextension=".png", initialfile=f"{stem}_stego.png",
            filetypes=[("PNG (senza perdita)", "*.png"), ("BMP", "*.bmp"), ("TIFF", "*.tif")])
        if not path:
            return False
        try:
            stego.save_uint8(self.stego_img, path, protect=self.app.protected_paths())
        except (stego.StegoError, OverwriteOriginalError) as exc:
            messagebox.showerror("Laboratorio", str(exc))
            return False
        self.stego_saved = True
        if not reopen:
            return True
        if messagebox.askyesno("Laboratorio", f"Salvata:\n{path}\n\nSHA-256 {_sha256(path)}\n\n"
                                              "Aprirla ora nel laboratorio per analizzarla?"):
            self.load(path, ask=False)
            self.tabs.select(1)
        return True

    # ========================================================== steganalisi
    def show_plane(self):
        if not self._need_image():
            return
        try:
            bit = int(self.plane_bit.get())
        except (tk.TclError, ValueError):
            return
        self.plane = stego.bit_plane(self.img, BIT_CHANNELS[self.plane_ch.get()], max(0, min(7, bit)))
        self._set_views("Piano di bit")

    def run_chi2(self):
        if not self._need_image():
            return
        fr, p = stego.chi_square_scan(self.img)
        est = stego.chi_square_estimate(fr, p, self.img.size)
        self._chart_data = (fr, p, est)
        self._draw_chart()
        if np.isnan(est):
            verdict = "Immagine troppo piccola: dati insufficienti per un verdetto affidabile."
        elif est > 0:
            verdict = (f"INSERIMENTO LSB SEQUENZIALE PROBABILE nel primo ~{est:.0f}% "
                       "dell'immagine (stima tendenzialmente per eccesso).")
        else:
            verdict = "Nessun inserimento sequenziale rilevato."
        self._log("Attacco chi-quadro\n" + verdict + "\n\n"
                  "Come leggerlo: la curva è la probabilità che le coppie di valori (2k, 2k+1) "
                  "siano state equalizzate, calcolata su porzioni crescenti dell'immagine "
                  "nell'ordine di scrittura (riga per riga). Conta un plateau vicino a 1 "
                  "dall'inizio, non i picchi isolati.\n\n"
                  "Limiti: non rileva messaggi corti (sotto qualche % della capacità), "
                  "l'LSB matching (±1) e, se non a capacità quasi piena, le posizioni casuali; "
                  "su immagini con istogramma molto liscio può dare valori alti sparsi.")

    def run_stats(self):
        if not self._need_image():
            return
        s = stego.lsb_stats(self.img)
        lines = ["Statistiche LSB per canale",
                 "canale  LSB=1 %  squilibrio coppie  p chi-quadro (intera immagine)"]
        for c, d in s.items():
            p = "n/d" if np.isnan(d["p_chi2"]) else f"{d['p_chi2']:.3f}"
            lines.append(f"  {c}     {d['ones']:6.2f}      {d['pair_imbalance']:.4f}          {p}")
        lines.append("\nSqualibrio coppie = media di |n(2k) - n(2k+1)| / (n(2k) + n(2k+1)). "
                     "Valori vicini a 0 indicano coppie equalizzate (tipico della sostituzione LSB "
                     "su tutta l'immagine), ma anche di immagini rumorose o molto lisce.")
        self._log("\n".join(lines))

    def _draw_chart(self):
        c = self.chart
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 50:
            return
        l, r, t, b = 40, 10, 20, 22
        c.create_text(l, 2, anchor="nw", fill="#bbb", font=(SANS, 8),
                      text="Chi-quadro: probabilità di inserimento vs % di immagine analizzata")
        c.create_rectangle(l, t, w - r, h - b, outline="#555")
        for v in (0, 0.5, 0.95, 1):
            y = h - b - v * (h - b - t)
            c.create_line(l, y, w - r, y, fill="#ffd400" if v == 0.95 else "#333",
                          dash=(3, 2) if v == 0.95 else ())
            c.create_text(l - 4, y, text=f"{v:g}", anchor="e", fill="#999", font=(SANS, 8))
        for v in (0, 25, 50, 75, 100):
            x = l + v / 100 * (w - l - r)
            c.create_text(x, h - b + 4, text=f"{v}%", anchor="n", fill="#999", font=(SANS, 8))
        if not self._chart_data:
            c.create_text(w / 2, h / 2, text="(esegui l'attacco chi-quadro)", fill="#777")
            return
        fr, p, est = self._chart_data
        if est > 0 and not np.isnan(est):
            xe = l + est / 100 * (w - l - r)
            c.create_rectangle(l, t, xe, h - b, fill="#5a1d1d", outline="")
        pts = []
        for x, y in zip(fr, np.nan_to_num(p)):
            pts += [l + x / 100 * (w - l - r), h - b - y * (h - b - t)]
        if len(pts) >= 4:
            c.create_line(*pts, fill="#ff6b6b", width=2)

    # ============================================================ estrazione
    def do_extract(self):
        if not self._need_image():
            return
        self.extracted = None
        self.save_extracted_btn.config(state="disabled")
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            res = stego.extract(self.img, self.pw_extract.get())
        except stego.StegoError as exc:
            self._log(f"Estrazione: {exc}")
            return
        finally:
            self.config(cursor="")
        self.extracted = res
        self.save_extracted_btn.config(state="normal")
        opts = (f"{res.bits} bit/canale, posizioni {'casuali' if res.randomized else 'sequenziali'}, "
                f"{'cifrato' if res.encrypted else 'non cifrato'}")
        text = res.text()
        if text is not None:
            self._log(f"Messaggio trovato ({len(res.payload)} byte; {opts}), CRC corretto:\n\n{text}")
        else:
            self._log(f"File nascosto trovato: '{res.name or 'senza nome'}' ({len(res.payload)} byte; "
                      f"{opts}), CRC corretto.\nSHA-256 {hashlib.sha256(res.payload).hexdigest()}\n"
                      "Usa 'Salva il contenuto estratto…'.")

    def save_extracted(self):
        if not self.extracted:
            return
        res = self.extracted
        default = res.name or ("messaggio.txt" if not res.is_file else "estratto.bin")
        path = filedialog.asksaveasfilename(title="Salva contenuto estratto", initialfile=default)
        if path:
            try:
                check_not_original(path, *self.app.protected_paths())
            except OverwriteOriginalError as exc:
                messagebox.showerror("Laboratorio", str(exc))
                return
            Path(path).write_bytes(res.payload)
            self._log(f"Salvato: {path}\nSHA-256 {hashlib.sha256(res.payload).hexdigest()}", clear=False)
