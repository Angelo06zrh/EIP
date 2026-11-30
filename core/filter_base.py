"""
API dei filtri: tutto ciò che serve per scrivere un filtro (built-in o plug-in).

Convenzione sulle immagini
--------------------------
Ogni filtro riceve e restituisce un ``numpy.ndarray`` con:
  * shape  (H, W, 3)   -> sempre 3 canali RGB (le immagini in scala di grigi
                          hanno i 3 canali uguali)
  * dtype  float32
  * valori nell'intervallo [0, 1]

Lavorare sempre in float evita perdite di precisione quando si concatenano
più filtri (importante in ambito forense: si quantizza a 8/16 bit solo al
momento del salvataggio).

Per scrivere un filtro basta creare una sottoclasse di ``Filter``, dichiarare
i parametri in ``params`` e implementare ``apply``. Vedi ``plugins/_template.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class Param:
    """Descrizione di un parametro: la GUI genera automaticamente il widget."""

    name: str                      # nome usato come keyword argument di apply()
    label: str                     # etichetta mostrata all'utente
    kind: str                      # "int" | "float" | "bool" | "choice"
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: Sequence[str] = field(default_factory=tuple)
    help: str = ""

    # --- costruttori di comodo -------------------------------------------
    @staticmethod
    def int(name, label, min, max, default, step=1, help=""):
        return Param(name, label, "int", int(default), min, max, step, help=help)

    @staticmethod
    def float(name, label, min, max, default, step=0.01, help=""):
        return Param(name, label, "float", float(default), min, max, step, help=help)

    @staticmethod
    def bool(name, label, default=False, help=""):
        return Param(name, label, "bool", bool(default), help=help)

    @staticmethod
    def choice(name, label, choices, default=None, help=""):
        choices = tuple(choices)
        return Param(name, label, "choice", default if default is not None else choices[0],
                     choices=choices, help=help)

    def coerce(self, value: Any) -> Any:
        """Converte e limita un valore (es. letto da JSON) al tipo del parametro."""
        if self.kind == "int":
            v = int(round(float(value)))
        elif self.kind == "float":
            v = float(value)
        elif self.kind == "bool":
            return bool(value)
        elif self.kind == "choice":
            return value if value in self.choices else self.default
        else:
            return value
        if self.min is not None:
            v = max(v, type(v)(self.min))
        if self.max is not None:
            v = min(v, type(v)(self.max))
        return v


class Filter:
    """Classe base di ogni filtro.

    Attributi di classe da definire nelle sottoclassi:
      id          identificativo univoco e stabile (finisce nei file di progetto)
      name        nome leggibile
      category    categoria per raggruppare i filtri nella GUI
      description descrizione breve (finisce anche nel report)
      params      lista di Param
      version     versione del filtro (finisce nel report)
    """

    id: str = ""
    name: str = ""
    category: str = "Altro"
    description: str = ""
    # descrizione estesa (facoltativa) mostrata dal pulsante "Descrizione".
    # Blocchi separati da una riga vuota; i blocchi che iniziano con
    # "Come funziona:", "Quando usarlo:" o "Attenzione:" diventano sezioni.
    info: str = ""
    params: Sequence[Param] = ()
    # coppie di parametri (x%, y%) che rappresentano punti sull'immagine:
    # la GUI mostra un pulsante per sceglierli cliccando sull'immagine.
    # Es.: point_params = [("x1", "y1"), ("x2", "y2")]
    point_params: Sequence[tuple[str, str]] = ()
    # opzioni della scelta dei punti (tutte facoltative):
    point_hint: str = ""                 # istruzioni mostrate mentre si cliccano i punti
    points_as_quad: bool = False         # 4 punti riordinati come quadrilatero (prospettiva)
    points_count_param: str = ""         # parametro che riceve il numero di punti cliccati
    # parametri usati SOLO mentre si scelgono i punti; in quel momento la vista mostra
    # l'USCITA del passo invece dell'ingresso (es. cliccare sullo spettro di Fourier)
    points_preview: dict = {}
    # True per i filtri che agiscono sempre sull'intera immagine (es. geometrici:
    # ritaglio, ridimensiona, rotazione…): la GUI non permette di limitarli a un'area.
    whole_image: bool = False
    # per i filtri che calcolano statistiche (percentili, medie, istogrammi): come
    # limitarle all'area scelta quando il passo è applicato a un'area.
    #   ""      il filtro non usa statistiche: riceve l'area più un margine di contesto
    #   "mask"  apply() riceve anche area=maschera booleana (H, W), o None = tutta l'immagine
    #   "box"   il filtro riceve solo il riquadro che contiene l'area, senza margine
    area_stats: str = ""
    version: str = "1.0"

    # valorizzato dal loader: da quale file proviene il filtro
    source: str = ""

    def apply(self, img: np.ndarray, **params) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    # ------------------------------------------------------------------
    @classmethod
    def defaults(cls) -> dict[str, Any]:
        return {p.name: p.default for p in cls.params}

    @classmethod
    def normalize_params(cls, values: dict[str, Any] | None) -> dict[str, Any]:
        """Completa con i default e valida i valori forniti."""
        values = values or {}
        return {p.name: p.coerce(values.get(p.name, p.default)) for p in cls.params}

    def run(self, img: np.ndarray, params: dict[str, Any],
            area: np.ndarray | None = None) -> np.ndarray:
        """Esegue il filtro garantendo la convenzione su shape/dtype/range.

        `area` (maschera booleana) arriva ad apply() solo se area_stats == "mask"."""
        extra = {"area": area} if self.area_stats == "mask" else {}
        out = self.apply(img.copy(), **self.normalize_params(params), **extra)
        return ensure_rgb_float(out)


# ----------------------------------------------------------------------
# Helper per gli autori di filtri
# ----------------------------------------------------------------------
def ensure_rgb_float(img: np.ndarray) -> np.ndarray:
    """Riporta qualunque array alla convenzione (H, W, 3) float32 in [0, 1]."""
    img = np.asarray(img)
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    else:
        img = img.astype(np.float32, copy=False)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    return np.ascontiguousarray(np.clip(img, 0.0, 1.0))


def to_uint8(img: np.ndarray) -> np.ndarray:
    """float [0,1] -> uint8 [0,255] (per usare funzioni OpenCV che lo richiedono)."""
    return (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def from_uint8(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def luminance(img: np.ndarray) -> np.ndarray:
    """Luminanza ITU-R BT.601 (H, W)."""
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)
