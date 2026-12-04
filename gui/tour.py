"""Tour guidato: spiega le basi dell'interfaccia un passo alla volta.

Ogni passo mette in evidenza una parte della finestra con un bordo colorato e mostra
accanto un riquadro con la spiegazione e i pulsanti Indietro / Avanti / Salta.
Tutto è disegnato DENTRO la finestra principale (frame posizionati con place), così
il tour si sposta e si riduce a icona insieme alla finestra, allo stesso modo su
Windows, macOS e Linux. Il tour non tocca la catena, i parametri né la storia di
annullamento: cambia solo la scheda visibile, e alla fine rimette quella di partenza.

Il calcolo della posizione del riquadro (place_callout) non usa Tk ed è testato
a parte.
"""
from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk
from typing import Callable

from .sistema import MOD_LABEL, SANS

ACCENT = "#e08a00"          # colore del bordo che evidenzia la parte spiegata
BORDER = 3                  # spessore del bordo (px)
GAP = 14                    # distanza fra la parte evidenziata e il riquadro
MARGIN = 8                  # distanza minima dai bordi della finestra
TEXT_WIDTH = 360            # larghezza del testo del riquadro (px)

Rect = tuple[int, int, int, int]          # x, y, larghezza, altezza


@dataclass(frozen=True)
class TourStep:
    section: str                                   # "enhancement" | "video" | "lab"
    title: str
    text: str
    target: Callable | None = None                 # app -> widget da evidenziare (None = nessuno)


def _fits(x: int, y: int, size: tuple[int, int], bounds: tuple[int, int]) -> bool:
    w, h = size
    return x >= MARGIN and y >= MARGIN and x + w <= bounds[0] - MARGIN and y + h <= bounds[1] - MARGIN


def _clamp(x: int, y: int, size: tuple[int, int], bounds: tuple[int, int]) -> tuple[int, int]:
    w, h = size
    x = max(MARGIN, min(x, bounds[0] - MARGIN - w))
    y = max(MARGIN, min(y, bounds[1] - MARGIN - h))
    return x, y


def place_callout(target: Rect | None, size: tuple[int, int], bounds: tuple[int, int],
                  gap: int = GAP) -> tuple[int, int]:
    """Posizione (x, y) del riquadro di dimensioni `size` in una finestra `bounds`.

    Senza parte da evidenziare: al centro. Altrimenti, nel primo posto in cui ci sta
    per intero: a destra, a sinistra, sotto, sopra la parte evidenziata. Se la parte
    è troppo grande (es. una scheda intera), dentro di essa in alto a destra.
    Il risultato è sempre dentro la finestra (se il riquadro ci sta)."""
    w, h = size
    if target is None:
        return _clamp((bounds[0] - w) // 2, (bounds[1] - h) // 2, size, bounds)
    tx, ty, tw, th = target
    cy = ty + (th - h) // 2 if th < h else ty       # centrato sulla parte, o allineato in alto se è alta
    cx = tx + tw // 2 - w // 2
    candidates = [
        (tx + tw + gap, cy),            # a destra
        (tx - gap - w, cy),             # a sinistra
        (cx, ty + th + gap),            # sotto
        (cx, ty - gap - h),             # sopra
    ]
    for x, y in candidates:
        x2, y2 = _clamp(x, y, size, bounds)
        # si accetta un piccolo spostamento per restare nella finestra, purché il
        # riquadro non copra la parte evidenziata
        overlap = not (x2 >= tx + tw or x2 + w <= tx or y2 >= ty + th or y2 + h <= ty)
        if _fits(x2, y2, size, bounds) and not overlap:
            return x2, y2
    return _clamp(tx + tw - w - 2 * gap, ty + 2 * gap, size, bounds)


def default_steps() -> list[TourStep]:
    m = MOD_LABEL
    return [
        TourStep("enhancement", "Benvenuto in EIP",
                 "EIP migliora le immagini per l'analisi senza mai modificare il file originale: lavora "
                 "su una copia e registra ogni passaggio.\n\n"
                 f"Per iniziare apri un'immagine da File › Apri immagine ({m}O) oppure trascinala qui. "
                 "Rotella: zoom. Trascinando con il tasto destro: spostamento. "
                 "Tenendo premuto Spazio: confronto con l'originale.",
                 lambda app: app.viewer),
        TourStep("enhancement", "Filtri disponibili",
                 "Doppio clic su un filtro (o «Aggiungi alla catena») per applicarlo all'immagine.\n\n"
                 "Con il tasto destro su un filtro leggi come funziona, quando usarlo e a cosa fare "
                 "attenzione.",
                 lambda app: app.lib),
        TourStep("enhancement", "Catena di elaborazione",
                 "I filtri si applicano dall'alto verso il basso, sempre a partire dall'originale.\n\n"
                 "Con ▲ ▼ cambi l'ordine, con On/Off disattivi un passo senza perderlo, con Rimuovi lo "
                 f"togli. {m}Z annulla l'ultima modifica, {m}Y la ripete.",
                 lambda app: app.chain),
        TourStep("enhancement", "Parametri",
                 "Qui regoli il passo selezionato nella catena: l'anteprima si aggiorna subito.\n\n"
                 "«Ripristina valori predefiniti» riporta il filtro ai valori iniziali.",
                 lambda app: app.param_box),
        TourStep("enhancement", "Area di applicazione",
                 "Un passo può agire solo su una parte dell'immagine: un rettangolo, un'ellisse o un "
                 "poligono disegnati sull'immagine, con il bordo sfumato.\n\n"
                 "I filtri geometrici e alcuni filtri video lavorano sempre sull'intera immagine: per "
                 "loro questi comandi sono disattivati.",
                 lambda app: app.area_box),
        TourStep("enhancement", "Salvare il lavoro",
                 "Dal menu File:\n"
                 f"•  Salva progetto ({m}S): conserva la catena, per riaprirla o riapplicarla;\n"
                 f"•  Esporta immagine elaborata ({m}E): salva il risultato;\n"
                 f"•  Esporta report HTML ({m}R): documenta passi, parametri e impronte SHA-256.\n\n"
                 "Il file originale non può essere sovrascritto."),
        TourStep("video", "Video",
                 "Apri un video in sola lettura e scorri i fotogrammi esatti.\n\n"
                 "Puoi applicare filtri video (deinterlacciamento, riduzione dei blocchi, Retinex), "
                 "salvare un fotogramma con la sua provenienza o esportare il video elaborato.",
                 lambda app: app.video),
        TourStep("lab", "Laboratorio di steganografia",
                 "Nascondi un messaggio in un'immagine, oppure analizza un'immagine sospetta con i piani "
                 "di bit e l'attacco chi-quadro ed estrai il contenuto.\n\n"
                 "Puoi rivedere questo tour quando vuoi dal menu ? › Tour guidato.",
                 lambda app: app.lab),
    ]


class Tour:
    """Tour sopra la finestra `app` (gui.app.App)."""

    def __init__(self, app, steps: list[TourStep] | None = None):
        self.app = app
        self.steps = steps or default_steps()
        self.index = 0
        self.active = False
        self._bars: list[tk.Frame] = []
        self._box: tk.Frame | None = None
        self._prev_tab = None
        self._job = None

    # ------------------------------------------------------------ avvio/fine
    def start(self) -> None:
        app = self.app
        self._prev_tab = app.sections.select()
        self._bars = [tk.Frame(app, background=ACCENT) for _ in range(4)]
        self._build_box()
        if not getattr(app, "_tour_events", False):        # una sola volta per finestra
            app._tour_events = True
            app.bind("<Configure>", lambda e: e.widget is app and app._tour is not None and app._tour._later(),
                     add="+")
            app.bind("<Escape>", lambda e: app._tour is not None and app._tour.close(), add="+")
            app.sections.bind("<<NotebookTabChanged>>",
                              lambda e: app._tour is not None and app._tour._later(), add="+")
        self.active = True
        self.show(0)

    def close(self) -> None:
        if not self.active:
            return
        self.active = False
        if self._job is not None:
            self.app.after_cancel(self._job)
            self._job = None
        for w in self._bars + [self._box]:
            if w is not None and w.winfo_exists():
                w.destroy()
        self._bars, self._box = [], None
        if self._prev_tab:
            try:
                self.app.sections.select(self._prev_tab)
            except tk.TclError:
                pass
        if getattr(self.app, "_tour", None) is self:
            self.app._tour = None

    # ------------------------------------------------------------ navigazione
    def next(self) -> None:
        if self.index + 1 < len(self.steps):
            self.show(self.index + 1)
        else:
            self.close()

    def back(self) -> None:
        if self.index > 0:
            self.show(self.index - 1)

    def show(self, index: int) -> None:
        self.index = index
        step = self.steps[index]
        tab = {"enhancement": self.app.sections.tabs()[0], "video": str(self.app.video),
               "lab": str(self.app.lab)}[step.section]
        if self.app.sections.select() != tab:
            self.app.sections.select(tab)
        self._counter.config(text=f"Passo {index + 1} di {len(self.steps)}")
        self._title.config(text=step.title)
        self._text.config(text=step.text)
        self._back_btn.state(["disabled"] if index == 0 else ["!disabled"])
        self._next_btn.config(text="Fine" if index == len(self.steps) - 1 else "Avanti  ▶")
        self.reposition()

    # ------------------------------------------------------------ disegno
    def _build_box(self) -> None:
        app = self.app
        box = tk.Frame(app, highlightthickness=2, highlightbackground=ACCENT, highlightcolor=ACCENT)
        inner = ttk.Frame(box, padding=(14, 10))
        inner.pack(fill="both", expand=True)
        self._counter = ttk.Label(inner, foreground="#777")
        self._counter.pack(anchor="w")
        self._title = ttk.Label(inner, font=(SANS, 12, "bold"))
        self._title.pack(anchor="w", pady=(2, 6))
        self._text = ttk.Label(inner, wraplength=TEXT_WIDTH, justify="left")
        self._text.pack(anchor="w")
        row = ttk.Frame(inner)
        row.pack(fill="x", pady=(12, 0))
        # takefocus=False: Spazio è riservato al confronto con l'originale e non deve
        # "premere" i pulsanti del tour
        ttk.Button(row, text="Salta il tour", command=self.close, takefocus=False).pack(side="left")
        self._next_btn = ttk.Button(row, text="Avanti  ▶", command=self.next, takefocus=False)
        self._next_btn.pack(side="right")
        self._back_btn = ttk.Button(row, text="◀  Indietro", command=self.back, takefocus=False)
        self._back_btn.pack(side="right", padx=(0, 6))
        self._box = box

    def _later(self) -> None:
        """Ridisegna appena la finestra ha finito di cambiare (ridimensionamento, scheda)."""
        if self.active and self._job is None:
            self._job = self.app.after(30, self._run_later)

    def _run_later(self) -> None:
        self._job = None
        self.reposition()

    def target_rect(self) -> Rect | None:
        """Parte da evidenziare, in coordinate della finestra; None se non c'è o non è visibile."""
        step = self.steps[self.index]
        if step.target is None:
            return None
        widget = step.target(self.app)
        self.app.update_idletasks()
        if widget is None or not widget.winfo_viewable() or widget.winfo_width() <= 1:
            return None
        return (widget.winfo_rootx() - self.app.winfo_rootx(), widget.winfo_rooty() - self.app.winfo_rooty(),
                widget.winfo_width(), widget.winfo_height())

    def box_rect(self) -> Rect | None:
        if self._box is None or not self._box.winfo_ismapped():
            return None
        self.app.update_idletasks()
        return (self._box.winfo_x(), self._box.winfo_y(), self._box.winfo_width(), self._box.winfo_height())

    def reposition(self) -> None:
        if not self.active or self._box is None:
            return
        app = self.app
        app.update_idletasks()
        bounds = (app.winfo_width(), app.winfo_height())
        rect = self.target_rect()
        if rect is None:
            for b in self._bars:
                b.place_forget()
        else:
            x, y, w, h = rect
            # bordo appena fuori dalla parte evidenziata, senza uscire dalla finestra
            x0, y0 = max(0, x - BORDER), max(0, y - BORDER)
            x1, y1 = min(bounds[0], x + w + BORDER), min(bounds[1], y + h + BORDER)
            for bar, geo in zip(self._bars, ((x0, y0, x1 - x0, BORDER), (x0, y1 - BORDER, x1 - x0, BORDER),
                                             (x0, y0, BORDER, y1 - y0), (x1 - BORDER, y0, BORDER, y1 - y0))):
                bar.place(x=geo[0], y=geo[1], width=geo[2], height=geo[3])
                bar.lift()
        size = (self._box.winfo_reqwidth(), self._box.winfo_reqheight())
        bx, by = place_callout(rect, size, bounds)
        self._box.place(x=bx, y=by)
        self._box.lift()
