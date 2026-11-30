"""Operazioni sull'istogramma: stretching, equalizzazione, CLAHE.

Le operazioni lavorano sulla luminanza (canale L di Lab) per non alterare
le tinte, a meno che non si scelga la modalità "per canale".
"""
import cv2
import numpy as np

from core import Filter, Param


def _on_lightness(img, fn):
    """Applica fn (float [0,1] -> float [0,1]) al canale L* preservando a*, b*."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)
    lab[..., 0] = np.clip(fn(lab[..., 0] / 100.0), 0, 1) * 100.0
    return cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)


def _u16(x):
    return (np.clip(x, 0, 1) * 65535 + 0.5).astype(np.uint16)


class AutoStretch(Filter):
    id = "auto_stretch"
    name = "Stretching automatico"
    category = "2. Istogramma"
    version = "1.1"                 # 1.1: su un'area, statistiche calcolate solo sull'area
    area_stats = "mask"
    description = "Stira l'istogramma fra i percentili scelti (contrast stretching)."
    info = """Come funziona: trova i valori ai percentili scelti (es. 0,5% e 99,5%) e li mappa su nero e bianco, stirando l'istogramma. Ignorare una piccola percentuale evita che pochi pixel estremi (riflessi, pixel caldi) blocchino lo stretching.

Quando usarlo: miglioramento automatico del contrasto, spesso utile come passo dopo un deblur o un denoise.

Attenzione: in modalità "per canale" cambia anche il bilanciamento del colore."""
    params = [
        Param.float("low", "Percentile basso %", 0.0, 20.0, 0.5, step=0.1),
        Param.float("high", "Percentile alto %", 80.0, 100.0, 99.5, step=0.1),
        Param.bool("per_channel", "Per canale (corregge anche il colore)", False),
    ]

    def apply(self, img, low, high, per_channel, area=None):
        def stretch(x):
            lo, hi = np.percentile(x if area is None else x[area], [low, high])
            return (x - lo) / max(hi - lo, 1e-6)
        if per_channel:
            return np.dstack([stretch(img[..., c]) for c in range(3)])
        return _on_lightness(img, stretch)


class Equalize(Filter):
    id = "hist_equalize"
    name = "Equalizzazione istogramma"
    category = "2. Istogramma"
    version = "1.1"                 # 1.1: su un'area, statistiche calcolate solo sull'area
    area_stats = "mask"
    description = "Equalizzazione globale dell'istogramma della luminanza (65536 livelli)."
    info = """Come funziona: ridistribuisce i livelli di luminanza in modo che l'istogramma risultante sia il più uniforme possibile (trasformazione basata sulla funzione di distribuzione cumulativa). Lavora sulla luminanza L*, i colori restano invariati.

Quando usarlo: immagini a basso contrasto dove si vuole massimizzare la separazione dei livelli.

Attenzione: è globale: può peggiorare zone già ben esposte e amplifica molto il rumore. Spesso CLAHE dà risultati migliori."""

    def apply(self, img, area=None):
        def eq(x):
            hist, _ = np.histogram(x if area is None else x[area], bins=65536, range=(0, 1))
            cdf = hist.cumsum().astype(np.float64)
            cdf = (cdf - cdf[cdf > 0].min()) / max(cdf[-1] - cdf[cdf > 0].min(), 1)
            return np.clip(cdf[_u16(x)], 0, 1).astype(np.float32)
        return _on_lightness(img, eq)


class Clahe(Filter):
    id = "clahe"
    name = "CLAHE (equalizzazione adattiva)"
    category = "2. Istogramma"
    version = "1.1"                 # 1.1: su un'area, zone calcolate solo sul suo riquadro
    area_stats = "box"              # lavora per zone rettangolari: serve un riquadro
    description = ("Contrast Limited Adaptive Histogram Equalization: equalizza per zone, "
                   "fa emergere dettagli in aree molto scure o molto chiare.")
    info = """Come funziona: divide l'immagine in una griglia di zone, equalizza l'istogramma di ognuna limitando l'amplificazione (limite di contrasto) e raccorda le zone con interpolazione bilineare.

Quando usarlo: scene con forti differenze di illuminazione (controluce, fari, zone in ombra e al sole), per far emergere dettagli locali come volti o targhe.

Attenzione: un limite alto amplifica rumore e blocchi JPEG; griglie fitte possono creare aloni."""
    params = [
        Param.float("clip", "Limite di contrasto", 0.5, 20.0, 2.0, step=0.1),
        Param.int("tiles", "Griglia (zone per lato)", 1, 32, 8),
    ]

    def apply(self, img, clip, tiles):
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
        return _on_lightness(img, lambda x: clahe.apply(_u16(x)).astype(np.float32) / 65535.0)
