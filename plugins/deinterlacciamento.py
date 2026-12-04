"""
Plug-in: deinterlacciamento di fotogrammi estratti da video interlacciati.

Nel video interlacciato (telecamere analogiche, molti DVR di videosorveglianza,
TV SD) ogni fotogramma è formato da due SEMIQUADRI ripresi in istanti diversi
(circa 1/50 s di distanza nei sistemi europei): le righe pari e le righe dispari.
Se qualcosa si muove, le due posizioni si alternano riga per riga e i bordi
appaiono "a pettine".

Metodi:
* Interpolazione: si tiene un semiquadro e le righe dell'altro si ricostruiscono
  come media della riga sopra e di quella sotto.
* Adattivo: come l'interpolazione, ma solo dove si vede il pettine; altrove i
  pixel restano quelli originali (piena risoluzione verticale nelle zone ferme).
* Fusione dei semiquadri: media verticale pesata (1-2-1); il pettine diventa un
  "fantasma" sfumato, nessuna riga viene scartata.
* Estrai il semiquadro: restituisce solo le righe di un semiquadro (altezza
  dimezzata), senza inventare nulla: è un'immagine di un solo istante.

Il filtro lavora sempre sull'intera immagine: su un'area ritagliata a partire da
una riga dispari le righe pari e dispari si scambierebbero.
"""
import cv2
import numpy as np

from core import Filter, Param, luminance

METHODS = ("Interpolazione", "Adattivo (solo dove c'è il pettine)",
           "Fusione dei semiquadri", "Estrai il semiquadro (metà altezza)")
FIELDS = ("Pari (righe 0, 2, 4…)", "Dispari (righe 1, 3, 5…)")


def _neighbours(h: int, keep: int):
    """Righe del semiquadro scartato e, per ognuna, la riga sopra e quella sotto
    (entrambe del semiquadro mantenuto; al bordo si usa l'unica disponibile)."""
    rows = np.arange(1 - keep, h, 2)
    up, down = rows - 1, rows + 1
    up = np.where(up < 0, down, up)
    down = np.where(down >= h, up, down)
    return rows, up, down


def interpolate(img: np.ndarray, keep: int) -> np.ndarray:
    rows, up, down = _neighbours(img.shape[0], keep)
    out = img.copy()
    out[rows] = (img[up] + img[down]) * 0.5
    return out


def comb_mask(img: np.ndarray, keep: int, threshold: float) -> np.ndarray:
    """True dove una riga del semiquadro scartato è più chiara (o più scura) di
    ENTRAMBE le righe vicine di almeno `threshold`: è la firma del pettine. Un bordo
    normale (sfumatura che sale o scende) non viene segnalato."""
    lum = luminance(img)
    rows, up, down = _neighbours(img.shape[0], keep)
    p, a, b = lum[rows], lum[up], lum[down]
    mask = np.zeros(lum.shape, np.uint8)
    mask[rows] = ((p - a) * (p - b) > threshold ** 2).astype(np.uint8)
    # allarga di 2 px a destra e a sinistra, sulla stessa riga: copre le frange del pettine
    mask = cv2.dilate(mask, np.ones((1, 5), np.uint8))
    return mask.astype(bool)


def blend(img: np.ndarray) -> np.ndarray:
    pad = np.pad(img, ((1, 1), (0, 0), (0, 0)), mode="edge")
    return (pad[:-2] + 2.0 * pad[1:-1] + pad[2:]) * 0.25


class Deinterlace(Filter):
    id = "deinterlace"
    name = "Deinterlacciamento"
    category = "9. Video"
    description = ("Elimina l'effetto pettine dei fotogrammi di video interlacciati "
                   "(due semiquadri ripresi in istanti diversi).")
    info = """Come funziona: un fotogramma interlacciato contiene due semiquadri, le righe pari e quelle dispari, ripresi a circa 1/50 di secondo di distanza. Se il soggetto si muove, le righe si alternano fra due posizioni (pettine). Il filtro tiene un semiquadro e ricostruisce l'altro (Interpolazione), lo fa solo dove vede il pettine (Adattivo), fonde i due semiquadri (Fusione) oppure restituisce solo le righe di un semiquadro (Estrai, altezza dimezzata).

Quando usarlo: fotogrammi di videosorveglianza o di telecamere analogiche con bordi seghettati sugli oggetti in movimento (veicoli, persone, targhe). Va messo come PRIMO passo, prima di ridimensionare, ruotare o raddrizzare: dopo queste operazioni le righe pari e dispari non sono più separate. Provare entrambi i semiquadri: possono mostrare il soggetto in due posizioni e uno può essere più nitido dell'altro.

Attenzione: l'interpolazione inventa metà delle righe (la media delle vicine) e dimezza la risoluzione verticale reale; il metodo adattivo lo fa solo nelle zone segnalate (si vedono con "Mostra le zone corrette"), ma può scambiare per pettine righe sottili e orizzontali vere. "Estrai il semiquadro" usa solo pixel originali di un unico istante: è la scelta più prudente, ma l'immagine risulta schiacciata in verticale. Se il video è stato ridimensionato o ricompresso dopo la ripresa, le righe dei due semiquadri possono essere già mescolate e il filtro funziona male."""
    version = "1.0"
    whole_image = True              # la parità delle righe conta: niente aree
    params = [
        Param.choice("method", "Metodo", METHODS),
        Param.choice("field", "Semiquadro da mantenere", FIELDS,
                     help="Non usato dalla fusione"),
        Param.float("threshold", "Soglia del pettine (adattivo)", 0.0, 0.5, 0.05,
                    help="Differenza minima di luminanza (0-1) fra una riga e le due vicine"),
        Param.bool("show_mask", "Mostra le zone corrette (adattivo)", False),
    ]

    def apply(self, img, method, field, threshold, show_mask):
        if img.shape[0] < 2:                 # una sola riga: non c'è nulla da separare
            return img
        keep = FIELDS.index(field)
        if method == METHODS[0]:
            return interpolate(img, keep)
        if method == METHODS[1]:
            mask = comb_mask(img, keep, threshold)
            if show_mask:
                gray = 0.3 + 0.4 * luminance(img)
                out = np.repeat(gray[:, :, None], 3, axis=2)
                out[mask] = (1.0, 0.15, 0.15)
                return out
            out = img.copy()
            out[mask] = interpolate(img, keep)[mask]
            return out
        if method == METHODS[2]:
            return blend(img)
        return img[keep::2]
