"""Visualizzatore con zoom (rotella), pan (trascinamento), lettura del pixel
e strumenti per disegnare aree e scegliere punti.

Viene renderizzata solo la porzione visibile dell'immagine, così lo zoom resta
fluido anche su immagini grandi. Oltre il 100% si usa l'interpolazione
"nearest" per vedere i pixel reali (nessun dettaglio "inventato").

Strumenti (attributo ``tool``):
  None       tasto sinistro = pan
  "rect"     trascina per disegnare un rettangolo
  "ellipse"  trascina per disegnare un'ellisse
  "polygon"  clic = vertice, Backspace / Ctrl+Z (⌘Z su macOS) = togli l'ultimo vertice,
             doppio clic / Invio = chiudi, Esc = annulla
  "points"   clic = nuovo punto (fino a max_points), trascina un punto per spostarlo
Il tasto destro fa sempre il pan. Le coordinate passate ai callback sono
normalizzate (0..1) rispetto all'immagine visualizzata.
"""
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from core import to_uint8

from .sistema import MOD_LABEL, PAN_BUTTONS, SANS, bind_wheel, wheel_step

REGION_COLOR = "#ffd400"
POINT_COLOR = "#00e5ff"
HANDLE = 6


class ImageViewer(tk.Canvas):
    def __init__(self, master, on_hover=None, **kw):
        super().__init__(master, background="#2b2b2b", highlightthickness=0, **kw)
        self.on_hover = on_hover
        self.img8 = None             # uint8 HxWx3
        self.zoom = 1.0
        self.ox = self.oy = 0.0      # coordinate immagine del pixel in alto a sinistra del canvas
        self._tk = None
        self._drag = None
        self.empty_text = f"File > Apri immagine…  ({MOD_LABEL}O)"

        # strumenti e sovrapposizioni
        self.tool = None
        self.on_region_done = None   # callback(region_dict)
        self.on_points_changed = None  # callback(list di [x, y]), final: bool
        self.max_points = 4
        self.overlay_region = None   # regione da mostrare (normalizzata)
        self.badge = ""              # etichetta in alto a sinistra (es. "ORIGINALE")
        self.points: list[list[float]] = []
        self.point_labels: list[str] = []
        self._draft = None           # disegno in corso: lista di punti normalizzati
        self._mouse = None
        self._moving_point = None

        self.bind("<Configure>", lambda e: self.redraw())
        bind_wheel(self, self._wheel)
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._motion)
        self.bind("<ButtonRelease-1>", self._release)
        for b in PAN_BUTTONS:                      # destro (e centrale) = sposta la vista
            self.bind(f"<ButtonPress-{b}>", self._pan_start)
            self.bind(f"<B{b}-Motion>", self._pan_move)
        self.bind("<Motion>", self._hover)
        self.bind("<Double-Button-1>", self._double)
        self.bind("<Return>", lambda e: self._finish_polygon())
        self.bind("<Escape>", lambda e: self.cancel_draft())

    # ------------------------------------------------------------------
    def set_image(self, img: np.ndarray | None, keep_view=True):
        first = self.img8 is None or not keep_view or (
            img is not None and self.img8.shape[:2] != img.shape[:2])
        self.img8 = None if img is None else to_uint8(img)
        if first:
            self.fit()
        else:
            self.redraw()

    def fit(self):
        if self.img8 is None:
            self.redraw()
            return
        h, w = self.img8.shape[:2]
        cw, ch = max(self.winfo_width(), 1), max(self.winfo_height(), 1)
        self.zoom = min(cw / w, ch / h, 1.0) if (cw > 1 and ch > 1) else 1.0
        self.ox = (w - cw / self.zoom) / 2
        self.oy = (h - ch / self.zoom) / 2
        self.redraw()

    def set_zoom(self, z, cx=None, cy=None):
        cw, ch = self.winfo_width(), self.winfo_height()
        cx = cw / 2 if cx is None else cx
        cy = ch / 2 if cy is None else cy
        ix, iy = self.ox + cx / self.zoom, self.oy + cy / self.zoom   # pixel sotto il cursore
        self.zoom = float(np.clip(z, 0.02, 64))
        self.ox, self.oy = ix - cx / self.zoom, iy - cy / self.zoom
        self.redraw()

    def set_tool(self, tool):
        self.tool = tool
        self._draft = None
        self.config(cursor="crosshair" if tool else "")
        if tool:
            self.focus_set()
        self.redraw()

    def cancel_draft(self):
        self._draft = None
        self.redraw()

    def undo_vertex(self) -> bool:
        """Toglie l'ultimo vertice del poligono in corso. False se non c'è nulla da togliere."""
        if self.tool != "polygon" or not self._draft:
            return False
        self._draft = self._draft[:-1] or None
        self.redraw()
        return True

    # --- conversioni ---------------------------------------------------
    def _to_norm(self, x, y):
        h, w = self.img8.shape[:2]
        ix, iy = self.ox + x / self.zoom, self.oy + y / self.zoom
        return [float(np.clip(ix / w, 0, 1)), float(np.clip(iy / h, 0, 1))]

    def _to_canvas(self, nx, ny):
        h, w = self.img8.shape[:2]
        return (nx * w - self.ox) * self.zoom, (ny * h - self.oy) * self.zoom

    # ------------------------------------------------------------------
    def redraw(self):
        self.delete("all")
        if self.img8 is None:
            self.create_text(self.winfo_width() / 2, self.winfo_height() / 2, fill="#888",
                             text=self.empty_text, font=(SANS, 12))
            return
        h, w = self.img8.shape[:2]
        cw, ch = self.winfo_width(), self.winfo_height()
        z = self.zoom
        # regione visibile in coordinate immagine (intere, con margine)
        x0, y0 = max(int(np.floor(self.ox)), 0), max(int(np.floor(self.oy)), 0)
        x1 = min(int(np.ceil(self.ox + cw / z)) + 1, w)
        y1 = min(int(np.ceil(self.oy + ch / z)) + 1, h)
        if x1 > x0 and y1 > y0:
            crop = Image.fromarray(self.img8[y0:y1, x0:x1])
            tw, th = max(1, int(round((x1 - x0) * z))), max(1, int(round((y1 - y0) * z)))
            resample = Image.NEAREST if z >= 1 else Image.BILINEAR
            crop = crop.resize((tw, th), resample)
            self._tk = ImageTk.PhotoImage(crop)
            self.create_image((x0 - self.ox) * z, (y0 - self.oy) * z, image=self._tk, anchor="nw")
        self._draw_overlays()
        if self.badge:
            t = self.create_text(12, 10, text=self.badge, anchor="nw", fill="#1e1e1e",
                                 font=(SANS, 10, "bold"))
            x0b, y0b, x1b, y1b = self.bbox(t)
            r = self.create_rectangle(x0b - 6, y0b - 3, x1b + 6, y1b + 3, fill="#ffd54a", outline="")
            self.tag_lower(r, t)

    def _draw_shape(self, shape, pts, dash=(6, 4), color=REGION_COLOR, closed=True):
        cpts = [self._to_canvas(*p) for p in pts]
        if shape in ("rect", "ellipse") and len(cpts) >= 2:
            (ax, ay), (bx, by) = cpts[0], cpts[1]
            fn = self.create_rectangle if shape == "rect" else self.create_oval
            fn(ax, ay, bx, by, outline="black", width=3)
            fn(ax, ay, bx, by, outline=color, width=1.5, dash=dash)
        elif len(cpts) >= 2:
            flat = [c for p in cpts for c in p]
            if closed and len(cpts) >= 3:
                self.create_polygon(*flat, outline="black", fill="", width=3)
                self.create_polygon(*flat, outline=color, fill="", width=1.5, dash=dash)
            else:
                self.create_line(*flat, fill="black", width=3)
                self.create_line(*flat, fill=color, width=1.5, dash=dash)

    def _draw_overlays(self):
        r = self.overlay_region
        if r and not self._draft:
            self._draw_shape(r["shape"], r["points"])
            if r.get("invert"):
                cx, cy = self._to_canvas(*r["points"][0])
                self.create_text(cx + 4, cy - 10, text="invertita", fill=REGION_COLOR, anchor="w")
        if self._draft:
            pts = list(self._draft)
            if self.tool == "polygon" and self._mouse:
                pts = pts + [self._mouse]
            self._draw_shape(self.tool, pts, dash=(), closed=False)
            for p in self._draft if self.tool == "polygon" else ():
                x, y = self._to_canvas(*p)
                self.create_rectangle(x - 3, y - 3, x + 3, y + 3, fill=REGION_COLOR)
        if self.points:
            if len(self.points) >= 2:
                self._draw_shape("polygon", self.points, dash=(), color=POINT_COLOR,
                                 closed=len(self.points) == self.max_points)
            for i, p in enumerate(self.points):
                x, y = self._to_canvas(*p)
                self.create_oval(x - HANDLE, y - HANDLE, x + HANDLE, y + HANDLE,
                                 outline="black", width=3)
                self.create_oval(x - HANDLE, y - HANDLE, x + HANDLE, y + HANDLE,
                                 outline=POINT_COLOR, width=2)
                label = self.point_labels[i] if i < len(self.point_labels) else str(i + 1)
                self.create_text(x + 10, y - 10, text=label, fill=POINT_COLOR, anchor="w",
                                 font=(SANS, 10, "bold"))

    # --- eventi --------------------------------------------------------
    def _wheel(self, e):
        factor = 1.25 if wheel_step(e) > 0 else 0.8
        self.set_zoom(self.zoom * factor, e.x, e.y)

    def _pan_start(self, e):
        self._drag = (e.x, e.y, self.ox, self.oy)

    def _pan_move(self, e):
        if self._drag:
            x, y, ox, oy = self._drag
            self.ox = ox - (e.x - x) / self.zoom
            self.oy = oy - (e.y - y) / self.zoom
            self.redraw()

    def _press(self, e):
        if self.img8 is None or self.tool is None:
            return self._pan_start(e)
        p = self._to_norm(e.x, e.y)
        if self.tool in ("rect", "ellipse"):
            self._draft = [p, p]
        elif self.tool == "polygon":
            self._draft = (self._draft or []) + [p]
            self.redraw()
        elif self.tool == "points":
            self._moving_point = None
            for i, q in enumerate(self.points):
                qx, qy = self._to_canvas(*q)
                if abs(qx - e.x) <= HANDLE + 3 and abs(qy - e.y) <= HANDLE + 3:
                    self._moving_point = i
                    break
            if self._moving_point is None and len(self.points) < self.max_points:
                self.points.append(p)
                self._moving_point = len(self.points) - 1
                self._points_changed(final=len(self.points) == self.max_points)
            self.redraw()

    def _motion(self, e):
        if self.tool is None or self.img8 is None:
            return self._pan_move(e)
        p = self._to_norm(e.x, e.y)
        if self.tool in ("rect", "ellipse") and self._draft:
            self._draft[1] = p
            self.redraw()
        elif self.tool == "points" and self._moving_point is not None:
            self.points[self._moving_point] = p
            self.redraw()

    def _release(self, e):
        self._drag = None
        if self.tool in ("rect", "ellipse") and self._draft:
            (ax, ay), (bx, by) = self._draft
            h, w = self.img8.shape[:2]
            draft, self._draft = self._draft, None
            if abs(ax - bx) * w >= 2 and abs(ay - by) * h >= 2 and self.on_region_done:
                self.on_region_done({"shape": self.tool, "points": draft})
            self.redraw()
        elif self.tool == "points" and self._moving_point is not None:
            self._moving_point = None
            self._points_changed(final=len(self.points) == self.max_points)

    def _points_changed(self, final):
        if self.on_points_changed:
            self.on_points_changed([list(p) for p in self.points], final)

    def _double(self, e):
        if self.tool == "polygon":
            self._finish_polygon()
        elif self.tool is None:
            self.fit()

    def _finish_polygon(self):
        if self.tool != "polygon" or not self._draft:
            return
        pts = self._draft
        # elimina vertici duplicati consecutivi (il doppio clic ne aggiunge uno)
        clean = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]
        self._draft = None
        if len(clean) >= 3 and self.on_region_done:
            self.on_region_done({"shape": "polygon", "points": clean})
        self.redraw()

    def _hover(self, e):
        if self.img8 is None:
            return
        if self.tool == "polygon" and self._draft:
            self._mouse = self._to_norm(e.x, e.y)
            self.redraw()
        if self.on_hover is None:
            return
        ix, iy = int(self.ox + e.x / self.zoom), int(self.oy + e.y / self.zoom)
        h, w = self.img8.shape[:2]
        if 0 <= ix < w and 0 <= iy < h:
            self.on_hover(ix, iy, tuple(int(v) for v in self.img8[iy, ix]))
        else:
            self.on_hover(None, None, None)
