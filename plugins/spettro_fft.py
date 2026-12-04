"""
Plug-in: dominio della frequenza (trasformata di Fourier 2D).

* Spettro FFT: modulo (log) o fase della trasformata; picchi isolati rivelano
  rumore periodico (retini di stampa, interferenze, moiré), strisce parallele il mosso.
* Filtro in frequenza: passa-basso, passa-alto, passa-banda, elimina-banda con
  profilo ideale, gaussiano o Butterworth.
* Notch manuale: si cliccano sullo spettro i picchi da eliminare.
* Notch automatico: trova da solo i picchi più forti e li elimina.

Convenzioni: lo spettro è "centrato" (fftshift): la frequenza zero (componente
continua, luminosità media) è al centro dell'immagine, le frequenze alte ai bordi.
"""
import cv2
import numpy as np

from core import Filter, Param, luminance

CATEGORY = "10. Frequenza (Fourier)"


# ------------------------------------------------------------------ helper
# FFT con OpenCV (float32, multi-thread): non richiede librerie in più e su foto
# grandi è più veloce di numpy.fft. Il risultato è lo stesso (vedi i test).
def fft2(x):
    c = cv2.dft(np.ascontiguousarray(x, dtype=np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
    return c[..., 0] + 1j * c[..., 1]


def ifft2_real(F):
    c = np.dstack([F.real, F.imag]).astype(np.float32)
    return cv2.idft(c, flags=cv2.DFT_SCALE | cv2.DFT_COMPLEX_OUTPUT)[..., 0]


def _log_magnitude(F_shifted):
    """Modulo in scala logaritmica normalizzato in [0, 1] (per la visualizzazione)."""
    mag = np.log1p(np.abs(F_shifted))
    return mag / (mag.max() + 1e-9)


def _norm_radius(h, w, shifted=False):
    """Distanza dalla frequenza zero, normalizzata: 1.0 = frequenza di Nyquist lungo
    ciascun asse (così il taglio è lo stesso in orizzontale e in verticale)."""
    fy = np.fft.fftfreq(h)[:, None] / 0.5
    fx = np.fft.fftfreq(w)[None, :] / 0.5
    if shifted:
        fy, fx = np.fft.fftshift(fy), np.fft.fftshift(fx)
    return np.hypot(fy, fx)


def _low_pass(r, d, profile, order):
    d = max(d, 1e-6)
    if profile == "Ideale":
        return (r <= d).astype(np.float64)
    if profile == "Gaussiano":
        return np.exp(-(r ** 2) / (2 * d ** 2))
    return 1.0 / (1.0 + (r / d) ** (2 * order))              # Butterworth


def transfer_function(r, kind, profile, d0, d1, order):
    """Funzione di trasferimento H(u, v) in [0, 1] per il filtro scelto."""
    lo = _low_pass(r, d0, profile, order)
    if kind == "Passa-basso":
        return lo
    if kind == "Passa-alto":
        return 1.0 - lo
    hi_cut = _low_pass(r, max(d1, d0), profile, order)
    band = np.clip(hi_cut - lo, 0.0, 1.0)                     # tra d0 e d1
    return band if kind == "Passa-banda" else 1.0 - band       # elimina-banda


def _filter_channels(img, H_fn, pad_frac=0.125):
    """Applica H a ogni canale. Bordi estesi per riflessione prima della FFT:
    la FFT tratta l'immagine come periodica e senza estensione i bordi opposti
    'si toccano', creando artefatti."""
    h, w = img.shape[:2]
    p = max(8, int(min(h, w) * pad_frac))
    # dimensioni "comode" per la FFT (prodotti di 2, 3, 5): molto più veloce
    ph, pw = cv2.getOptimalDFTSize(h + 2 * p), cv2.getOptimalDFTSize(w + 2 * p)
    padded = cv2.copyMakeBorder(np.ascontiguousarray(img, dtype=np.float32), p, ph - h - p, p, pw - w - p,
                                cv2.BORDER_REFLECT_101)
    H = H_fn(ph, pw).astype(np.float32)
    out = np.empty((h, w, img.shape[2]), np.float32)
    for c in range(img.shape[2]):
        out[..., c] = ifft2_real(fft2(padded[..., c]) * H)[p:p + h, p:p + w]
    return out


# ------------------------------------------------------------------ filtri
class FftSpectrum(Filter):
    id = "fft_spectrum"
    name = "Spettro FFT (modulo / fase)"
    category = CATEGORY
    version = "1.1"
    description = "Modulo (log) o fase della trasformata di Fourier 2D della luminanza, centrata."
    info = """Come funziona: calcola la trasformata di Fourier 2D della luminanza. Ogni punto dello spettro è una "onda" (un'oscillazione di luminosità) con una certa frequenza e direzione: al centro le frequenze basse (zone uniformi, luminosità media), verso i bordi quelle alte (dettagli fini, bordi, rumore). Il modulo dice quanto è forte ogni onda ed è mostrato in scala logaritmica, perché il valore al centro è enormemente più grande degli altri. La fase dice dove si trovano le onde: sembra rumore, ma contiene la maggior parte della struttura dell'immagine.

Come leggerlo: punti luminosi isolati e simmetrici rispetto al centro = rumore periodico (retino di stampa, trame, interferenze, moiré): si eliminano con il Notch. Strisce scure parallele = mosso: sono perpendicolari alla direzione del movimento e la loro distanza dipende dalla lunghezza del mosso. Una croce che attraversa il centro nasce dai bordi dell'immagine (la FFT la considera periodica): la finestra di Hann la attenua.

Quando usarlo: prima del Notch, del Filtro in frequenza o del Deblur, per capire cosa c'è nell'immagine.

Attenzione: è un'immagine di analisi, non va usata come risultato finale. Va messo in fondo alla catena: i filtri successivi lavorerebbero sullo spettro, non sulla foto."""
    params = [
        Param.choice("show", "Mostra", ["Modulo (log)", "Fase"]),
        Param.bool("window", "Finestra di Hann (attenua la croce dovuta ai bordi)", False),
    ]

    def apply(self, img, show="Modulo (log)", window=False):
        g = luminance(img).astype(np.float64)
        if window:
            g = (g - g.mean()) * np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1])) + g.mean()
        F = np.fft.fftshift(fft2(g))
        if show == "Fase":
            return ((np.angle(F) + np.pi) / (2 * np.pi)).astype(np.float32)
        return _log_magnitude(F).astype(np.float32)


class FrequencyFilter(Filter):
    id = "freq_filter"
    name = "Filtro in frequenza (passa-basso/alto/banda)"
    category = CATEGORY
    description = ("Moltiplica lo spettro di Fourier per una maschera (passa-basso, passa-alto, "
                   "passa-banda, elimina-banda) e torna all'immagine con la trasformata inversa.")
    info = """Come funziona: 1) trasformata di Fourier di ogni canale; 2) moltiplicazione per la funzione di trasferimento H, che vale 1 per le frequenze da tenere e 0 per quelle da eliminare; 3) trasformata inversa. Moltiplicare nel dominio della frequenza equivale a una convoluzione nel dominio spaziale (teorema della convoluzione).

Tipi: passa-basso = tiene le frequenze basse, l'immagine diventa più morbida (riduce rumore fine e dettagli); passa-alto = tiene solo le frequenze alte, cioè bordi e dettagli (con "grigio medio" il risultato è centrato sul grigio, altrimenti sarebbe quasi nero); passa-banda = tiene un anello di frequenze tra i due tagli (es. una trama di una certa finezza); elimina-banda = toglie quell'anello.

Profili: Ideale = taglio netto, produce il "ringing" (aloni/onde vicino ai bordi, fenomeno di Gibbs): utile per vederlo, sconsigliato nell'uso reale; Gaussiano = transizione morbida, nessun ringing; Butterworth = via di mezzo, l'ordine regola quanto è netto il taglio (ordine alto ≈ ideale).

Taglio: percentuale della frequenza massima (Nyquist). Con "Vista" si possono mostrare lo spettro già filtrato o la funzione di trasferimento H (bianco = frequenze tenute).

Attenzione: il passa-alto e il passa-banda tolgono la luminosità media; per l'analisi di bordi e trame è normale. I bordi dell'immagine vengono estesi per riflessione prima della FFT per evitare artefatti."""
    params = [
        Param.choice("kind", "Tipo", ["Passa-basso", "Passa-alto", "Passa-banda", "Elimina-banda"]),
        Param.choice("profile", "Profilo", ["Gaussiano", "Butterworth", "Ideale"]),
        Param.float("cutoff", "Taglio (% di Nyquist)", 0.5, 100.0, 15.0, step=0.5),
        Param.float("cutoff2", "Taglio superiore (solo banda, %)", 0.5, 100.0, 40.0, step=0.5),
        Param.int("order", "Ordine (solo Butterworth)", 1, 10, 2),
        Param.bool("offset", "Grigio medio (passa-alto / passa-banda)", True),
        Param.choice("view", "Vista", ["Immagine filtrata", "Spettro filtrato", "Funzione di trasferimento"]),
    ]

    def apply(self, img, kind, profile, cutoff, cutoff2, order, offset, view):
        d0, d1 = cutoff / 100.0, cutoff2 / 100.0
        h, w = img.shape[:2]
        if view == "Funzione di trasferimento":
            return transfer_function(_norm_radius(h, w, shifted=True), kind, profile, d0, d1, order).astype(np.float32)
        if view == "Spettro filtrato":
            H = transfer_function(_norm_radius(h, w, shifted=True), kind, profile, d0, d1, order)
            F = np.fft.fftshift(fft2(luminance(img)))
            return _log_magnitude(F * H).astype(np.float32)
        out = _filter_channels(img, lambda hh, ww: transfer_function(_norm_radius(hh, ww), kind, profile,
                                                                     d0, d1, order))
        if offset and kind in ("Passa-alto", "Passa-banda"):
            out = out + 0.5
        return out


N_NOTCH = 6


def _notch_mask(h, w, centers, radius):
    """Maschera (spettro centrato) con un buco gaussiano su ogni centro e sul suo simmetrico.
    La gaussiana è calcolata solo vicino al centro del buco (oltre 6 raggi vale ~1)."""
    cy, cx = h // 2, w // 2
    mask = np.ones((h, w), np.float32)
    k = int(np.ceil(6 * radius))
    for (qx, qy) in centers:
        for (px, py) in ((qx, qy), (2 * cx - qx, 2 * cy - qy)):     # lo spettro è simmetrico
            y0, y1 = max(int(py) - k, 0), min(int(py) + k + 1, h)
            x0, x1 = max(int(px) - k, 0), min(int(px) + k + 1, w)
            if y0 >= y1 or x0 >= x1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            mask[y0:y1, x0:x1] *= 1 - np.exp(-((yy - py) ** 2 + (xx - px) ** 2) / (2 * radius ** 2))
    return mask


def _apply_mask_shifted(img, mask):
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        F = np.fft.fftshift(fft2(img[..., c])) * mask
        out[..., c] = ifft2_real(np.fft.ifftshift(F))
    return out


class ManualNotch(Filter):
    id = "notch_manual"
    name = "Notch manuale (clic sullo spettro)"
    category = CATEGORY
    description = ("Elimina le frequenze scelte cliccando sui picchi dello spettro di Fourier "
                   "(rumore periodico, retini, moiré).")
    info = """Come funziona: si scelgono sullo spettro di Fourier i picchi da eliminare (fino a 6). Ogni picco viene "spento" con un buco gaussiano, insieme al suo simmetrico rispetto al centro (lo spettro di un'immagine reale è sempre simmetrico), poi si torna all'immagine con la trasformata inversa.

Come si usa: premere "Scegli i punti sull'immagine": la vista mostra lo spettro con i buchi già applicati. Cliccare sui punti luminosi isolati (non sul centro, che contiene l'immagine vera), trascinarli per rifinire, "Azzera" per ricominciare, poi "Fine selezione punti" per vedere la foto filtrata. Il raggio regola la larghezza dei buchi.

Quando usarlo: pattern regolari sovrapposti all'immagine (retino di stampa, trame di tessuti, interferenze elettriche, moiré da schermo rifotografato), quando il notch automatico sceglie picchi sbagliati. La scelta manuale è più controllabile e documentabile: le posizioni dei picchi finiscono nel progetto e nel report.

Attenzione: eliminare picchi vicini al centro altera il contenuto reale dell'immagine. Se nella scena ci sono strutture davvero periodiche (griglie, recinzioni) vengono attenuate anche quelle."""
    params = ([Param.int("count", "Notch attivi", 0, N_NOTCH, 0)]
              + [p for k in range(1, N_NOTCH + 1)
                 for p in (Param.float(f"x{k}", f"Notch {k}  X %", 0, 100, 50, step=0.1),
                           Param.float(f"y{k}", f"Notch {k}  Y %", 0, 100, 50, step=0.1))]
              + [Param.float("radius", "Raggio dei buchi (px)", 1.0, 40.0, 4.0, step=0.5),
                 Param.choice("view", "Vista", ["Immagine filtrata", "Spettro con i notch"])])
    point_params = [(f"x{k}", f"y{k}") for k in range(1, N_NOTCH + 1)]
    points_count_param = "count"
    points_preview = {"view": "Spettro con i notch"}
    point_hint = ("La vista mostra lo spettro di Fourier: clicca sui punti luminosi isolati da "
                  "eliminare (fino a 6; il simmetrico viene tolto da solo), trascinali per rifinire. "
                  "Tasto destro = sposta la vista.")

    def apply(self, img, count, radius, view, **p):
        h, w = img.shape[:2]
        centers = [(p[f"x{k}"] / 100.0 * w, p[f"y{k}"] / 100.0 * h) for k in range(1, int(count) + 1)]
        mask = _notch_mask(h, w, centers, radius)
        if view == "Spettro con i notch":
            return _log_magnitude(np.fft.fftshift(fft2(luminance(img))) * mask).astype(np.float32)
        if not centers:
            return img
        return _apply_mask_shifted(img, mask)


class PeriodicNoiseRemoval(Filter):
    id = "notch_periodic"
    name = "Notch automatico (rumore periodico)"
    category = CATEGORY
    description = ("Trova automaticamente i picchi più forti dello spettro (escluse le basse "
                   "frequenze) e li attenua con notch gaussiani.")
    info = """Come funziona: calcola la trasformata di Fourier, trova i picchi più forti (escluse le basse frequenze, che contengono il contenuto dell'immagine) e li attenua con "buchi" gaussiani, poi torna nel dominio spaziale.

Quando usarlo: pattern regolari sovrapposti all'immagine: retino di stampa, trame di tessuti, interferenze elettriche, moiré da schermo rifotografato.

Attenzione: controllare prima lo spettro FFT; se l'immagine contiene strutture davvero periodiche (griglie, recinzioni) vengono attenuate anche quelle. Se sceglie picchi sbagliati usare il Notch manuale."""
    params = [
        Param.int("peaks", "Numero di picchi", 1, 40, 6),
        Param.float("protect", "Raggio protetto al centro (%)", 1.0, 30.0, 5.0, step=0.5),
        Param.float("width", "Larghezza notch (px)", 1.0, 20.0, 3.0, step=0.5),
    ]

    def apply(self, img, peaks, protect, width):
        h, w = img.shape[:2]
        cy, cx = h // 2, w // 2
        mag = np.log1p(np.abs(np.fft.fftshift(fft2(luminance(img)))))
        rp = int(protect / 100 * min(h, w))
        yy, xx = np.ogrid[-rp:rp + 1, -rp:rp + 1]
        win = mag[max(cy - rp, 0):cy + rp + 1, max(cx - rp, 0):cx + rp + 1]
        win[(yy ** 2 + xx ** 2 < rp ** 2)[:win.shape[0], :win.shape[1]]] = 0   # centro protetto
        centers, k = [], int(np.ceil(3 * width))
        for _ in range(peaks):
            py, px = np.unravel_index(np.argmax(mag), mag.shape)
            centers.append((px, py))
            for (qy, qx) in ((py, px), (2 * cy - py, 2 * cx - px)):  # azzera il picco già scelto
                mag[max(qy - k, 0):qy + k + 1, max(qx - k, 0):qx + k + 1] = 0
        return _apply_mask_shifted(img, _notch_mask(h, w, centers, width))
