"""
Aree di applicazione (regioni di interesse) di un passo della catena.

Una regione è un dizionario serializzabile in JSON:

    {"shape": "rect" | "ellipse" | "polygon",
     "points": [[x, y], ...],     # coordinate NORMALIZZATE (0..1) rispetto
                                  # all'immagine in ingresso al passo
     "feather": 8.0,              # sfumatura del bordo in pixel
     "invert": False}             # True = applica FUORI dall'area

rect / ellipse: 2 punti (angoli opposti del rettangolo che le contiene).
polygon: almeno 3 vertici.

Il filtro viene eseguito solo sul riquadro che contiene l'area (più un
margine, così i filtri di vicinato hanno contesto) e il risultato viene
fuso con l'immagine tramite la maschera. I filtri "statistici" (stretching,
equalizzazione…) ricevono anche la maschera dell'area (Filter.area_stats) e
calcolano le statistiche SOLO sui suoi pixel, mai sul margine: è proprio ciò
che serve per migliorare un dettaglio locale. Il bordo sfumato non conta.
"""
from __future__ import annotations

import cv2
import numpy as np

SHAPE_NAMES = {"rect": "rettangolo", "ellipse": "ellisse", "polygon": "poligono"}


def normalize_region(region: dict | None) -> dict | None:
    if not region or region.get("shape") not in SHAPE_NAMES:
        return None
    pts = [[float(np.clip(x, 0, 1)), float(np.clip(y, 0, 1))] for x, y in region.get("points", [])]
    need = 3 if region["shape"] == "polygon" else 2
    if len(pts) < need:
        return None
    return {"shape": region["shape"], "points": pts,
            "feather": float(max(0.0, region.get("feather", 0.0))),
            "invert": bool(region.get("invert", False))}


def describe_region(region: dict | None) -> str:
    region = normalize_region(region)
    if region is None:
        return "tutta l'immagine"
    pts = region["points"]
    xs, ys = [p[0] * 100 for p in pts], [p[1] * 100 for p in pts]
    txt = (f"{SHAPE_NAMES[region['shape']]}"
           + (f" ({len(pts)} vertici)" if region["shape"] == "polygon" else "")
           + f", x {min(xs):.1f}–{max(xs):.1f}%, y {min(ys):.1f}–{max(ys):.1f}%")
    if region["feather"]:
        txt += f", sfumatura {region['feather']:g} px"
    if region["invert"]:
        txt += ", INVERTITA (applicato fuori dall'area)"
    return txt


def make_mask(height: int, width: int, region: dict) -> np.ndarray:
    """Maschera float32 (H, W) in [0, 1]: 1 = applica il filtro."""
    mask = np.zeros((height, width), np.uint8)
    pts = np.array([[x * (width - 1), y * (height - 1)] for x, y in region["points"]], np.float64)
    shape = region["shape"]
    if shape == "rect":
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        mask[int(round(y0)):int(round(y1)) + 1, int(round(x0)):int(round(x1)) + 1] = 255
    elif shape == "ellipse":
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        center = (int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2)))
        axes = (max(1, int(round((x1 - x0) / 2))), max(1, int(round((y1 - y0) / 2))))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
    else:
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255, cv2.LINE_AA)
    m = mask.astype(np.float32) / 255.0
    if region["feather"] > 0:
        m = cv2.GaussianBlur(m, (0, 0), region["feather"] / 2.0)
    if region["invert"]:
        m = 1.0 - m
    return m


def apply_in_region(flt, img: np.ndarray, params: dict, region: dict) -> np.ndarray:
    """Applica il filtro solo nell'area indicata e fonde il risultato con l'immagine."""
    region = normalize_region(region)
    if region is None:
        return flt.run(img, params)
    if getattr(flt, "whole_image", False):
        raise ValueError(f"«{flt.name}» agisce sempre sull'intera immagine: "
                         "non può essere limitato a un'area")
    h, w = img.shape[:2]
    mask = make_mask(h, w, region)
    ys, xs = np.nonzero(mask > 1e-3)
    if len(xs) == 0:
        return img
    margin = 0 if flt.area_stats == "box" else int(max(32, region["feather"] * 2))
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, w)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, h)
    crop = img[y0:y1, x0:x1]
    area = None
    if flt.area_stats == "mask":
        sharp = make_mask(h, w, {**region, "feather": 0.0})[y0:y1, x0:x1] >= 0.5
        area = sharp if sharp.any() else mask[y0:y1, x0:x1] > 1e-3
    out = flt.run(crop, params, area=area)
    if out.shape != crop.shape:
        raise ValueError("questo filtro cambia le dimensioni dell'immagine: "
                         "non può essere limitato a un'area")
    m = mask[y0:y1, x0:x1, None]
    result = img.copy()
    result[y0:y1, x0:x1] = crop * (1.0 - m) + out * m
    return result
