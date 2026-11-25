"""Pannello istogramma: luminanza o canali RGB, scala lineare/logaritmica,
confronto con l'originale, statistiche e lettura del valore sotto il mouse."""
import tkinter as tk
from tkinter import ttk

import numpy as np

from core.region import make_mask, normalize_region

from .sistema import MONO, SANS

COLORS = {"L": "#d0d0d0", "R": "#ff4d4d", "G": "#3ccf4e", "B": "#4d8dff"}
MODES = ["Luminanza", "RGB", "Rosso", "Verde", "Blu"]


def histograms(img8: np.ndarray, mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Istogrammi a 256 livelli dei canali R, G, B e della luminanza BT.601."""
    if mask is not None:
        sel = mask > 0.5
        px = img8[sel]
    else:
        px = img8.reshape(-1, 3)
    if px.size == 0:
        return {k: np.zeros(256, np.int64) for k in "LRGB"}
    lum = (0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2] + 0.5).astype(np.uint8)
    out = {"L": np.bincount(lum, minlength=256)}
    for k, c in zip("RGB", range(3)):
        out[k] = np.bincount(px[:, c], minlength=256)
    return out


def stats(h: np.ndarray) -> dict:
    n = int(h.sum())
    if n == 0:
        return {"n": 0}
    v = np.arange(256)
    mean = float((h * v).sum() / n)
    std = float(np.sqrt((h * (v - mean) ** 2).sum() / n))
    cdf = np.cumsum(h)
    nz = np.nonzero(h)[0]
    return {"n": n, "min": int(nz[0]), "max": int(nz[-1]), "mean": mean, "std": std,
            "median": int(np.searchsorted(cdf, n / 2)),
            "black": 100.0 * h[0] / n, "white": 100.0 * h[255] / n,
            "levels": int((h > 0).sum())}


class HistogramPanel(ttk.Frame):
    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Istogramma", font=(SANS, 9, "bold")).pack(side="left")
        self.mode = tk.StringVar(value="Luminanza")
        cb = ttk.Combobox(bar, values=MODES, textvariable=self.mode, state="readonly", width=10)
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        self.log = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Scala log", variable=self.log, command=self.redraw).pack(side="left")
        self.compare = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Confronta con originale", variable=self.compare,
                        command=self.redraw).pack(side="left", padx=6)
        self.only_area = tk.BooleanVar(value=False)
        self.area_check = ttk.Checkbutton(bar, text="Solo area del passo", variable=self.only_area,
                                          command=self._area_toggled)
        self.area_check.pack(side="left")
        self.info = tk.StringVar()
        ttk.Label(self, textvariable=self.info, font=(MONO, 9), foreground="#444").pack(
            side="bottom", fill="x")
        self.canvas = tk.Canvas(self, height=130, background="#1e1e1e", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<Motion>", self._hover)
        self.canvas.bind("<Leave>", lambda e: self._show_stats())

        self._img8 = None
        self._orig8 = None
        self._region = None
        self._h = self._ho = None

    # ------------------------------------------------------------------
    def set_images(self, shown8, original8, region=None, showing_original=False):
        """shown8: immagine visualizzata (uint8); original8: originale (uint8) per il confronto."""
        self._img8 = shown8
        self._orig8 = None if showing_original else original8
        self._region = normalize_region(region)
        self._compute()
        self.redraw()

    def _area_toggled(self):
        self._compute()
        self.redraw()

    def _mask_for(self, img8):
        if not (self.only_area.get() and self._region and img8 is not None):
            return None
        return make_mask(img8.shape[0], img8.shape[1], dict(self._region, feather=0.0))

    def _compute(self):
        self._h = histograms(self._img8, self._mask_for(self._img8)) if self._img8 is not None else None
        self._ho = (histograms(self._orig8, self._mask_for(self._orig8))
                    if self._orig8 is not None else None)
        self.area_check.state(["!disabled"] if self._region else ["disabled"])

    def _channels(self):
        m = self.mode.get()
        return {"Luminanza": ["L"], "RGB": ["R", "G", "B"], "Rosso": ["R"],
                "Verde": ["G"], "Blu": ["B"]}[m]

    # ------------------------------------------------------------------
    def redraw(self):
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if self._h is None or w < 20 or h < 20:
            self.info.set("")
            return
        pad = 4
        chans = self._channels()
        series = [self._h[k] for k in chans]
        if self.compare.get() and self._ho is not None:
            series += [self._ho[k] for k in chans]
        tf = (lambda a: np.log1p(a)) if self.log.get() else (lambda a: a.astype(np.float64))
        peak = max(float(tf(s).max()) for s in series) or 1.0

        def coords(hist):
            y = tf(hist) / peak
            xs = pad + np.arange(256) * (w - 2 * pad) / 255.0
            ys = h - pad - y * (h - 2 * pad)
            return xs, ys

        # griglia ai quarti
        for q in (64, 128, 192):
            x = pad + q * (w - 2 * pad) / 255.0
            c.create_line(x, 0, x, h, fill="#333")
        # istogramma attuale: area piena
        stipple = "gray50" if len(chans) > 1 else ""
        for k in chans:
            xs, ys = coords(self._h[k])
            poly = [pad, h - pad] + [v for xy in zip(xs, ys) for v in xy] + [w - pad, h - pad]
            c.create_polygon(*poly, fill=COLORS[k], outline="", stipple=stipple)
        # originale: solo contorno tratteggiato
        if self.compare.get() and self._ho is not None:
            for k in chans:
                xs, ys = coords(self._ho[k])
                c.create_line(*[v for xy in zip(xs, ys) for v in xy], fill="#ffd400",
                              width=1, dash=(3, 2))
        self._cursor_id = None
        self._show_stats()

    def _show_stats(self):
        if self._h is None:
            return
        k = self._channels()[0] if len(self._channels()) == 1 else "L"
        s = stats(self._h[k])
        if not s["n"]:
            self.info.set("nessun pixel")
            return
        name = {"L": "Lum", "R": "R", "G": "G", "B": "B"}[k]
        txt = (f"{name}: min {s['min']}  max {s['max']}  media {s['mean']:.1f}  dev.std {s['std']:.1f}  "
               f"mediana {s['median']}  livelli usati {s['levels']}/256  "
               f"saturati: nero {s['black']:.2f}%  bianco {s['white']:.2f}%")
        if self.compare.get() and self._ho is not None:
            txt += "   (giallo tratteggiato = originale)"
        if self.only_area.get() and self._region:
            txt += "   [solo area]"
        self.info.set(txt)

    def _hover(self, e):
        if self._h is None:
            return
        w = self.canvas.winfo_width()
        level = int(round((e.x - 4) / max(w - 8, 1) * 255))
        if not 0 <= level <= 255:
            return
        self.canvas.delete("cursor")
        self.canvas.create_line(e.x, 0, e.x, self.canvas.winfo_height(), fill="#ffffff",
                                dash=(2, 2), tags="cursor")
        parts = [f"{k}={int(self._h[k][level])}" for k in self._channels()]
        txt = f"livello {level}:  " + "  ".join(parts)
        if self.compare.get() and self._ho is not None:
            txt += "   originale: " + "  ".join(f"{k}={int(self._ho[k][level])}" for k in self._channels())
        self.info.set(txt)
