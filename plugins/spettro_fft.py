"""
Plug-in di esempio: analisi in frequenza.

* Spettro FFT: mostra il modulo (log) della trasformata di Fourier; picchi
  isolati rivelano rumore periodico (retini di stampa, interferenze, moiré).
* Filtro notch: attenua le frequenze periodiche più forti, eliminando quel rumore.
"""
import numpy as np

from core import Filter, Param, luminance


class FftSpectrum(Filter):
    id = "fft_spectrum"
    name = "Spettro FFT (log)"
    category = "8. Analisi"
    description = "Modulo logaritmico della FFT 2D della luminanza (centrato)."
    info = """Come funziona: calcola la trasformata di Fourier 2D della luminanza e ne mostra il modulo in scala logaritmica, con le basse frequenze al centro.

Quando usarlo: individuare rumore periodico (punti luminosi isolati e simmetrici), direzione del mosso (strisce scure parallele), ricampionamenti e ingrandimenti.

Attenzione: è un'immagine di analisi; non va usata come risultato finale."""

    def apply(self, img):
        F = np.fft.fftshift(np.fft.fft2(luminance(img)))
        mag = np.log1p(np.abs(F))
        return mag / (mag.max() + 1e-9)


class PeriodicNoiseRemoval(Filter):
    id = "notch_periodic"
    name = "Rimozione rumore periodico (notch)"
    category = "3. Riduzione rumore"
    description = ("Trova automaticamente i picchi più forti dello spettro (escluse le basse "
                   "frequenze) e li attenua con notch gaussiani.")
    info = """Come funziona: calcola la trasformata di Fourier, trova i picchi più forti (escluse le basse frequenze, che contengono il contenuto dell'immagine) e li attenua con "buchi" gaussiani, poi torna nel dominio spaziale.

Quando usarlo: pattern regolari sovrapposti all'immagine: retino di stampa, trame di tessuti, interferenze elettriche, moiré da schermo rifotografato.

Attenzione: controllare prima lo spettro FFT; se l'immagine contiene strutture davvero periodiche (griglie, recinzioni) vengono attenuate anche quelle."""
    params = [
        Param.int("peaks", "Numero di picchi", 1, 40, 6),
        Param.float("protect", "Raggio protetto al centro (%)", 1.0, 30.0, 5.0, step=0.5),
        Param.float("width", "Larghezza notch (px)", 1.0, 20.0, 3.0, step=0.5),
    ]

    def apply(self, img, peaks, protect, width):
        h, w = img.shape[:2]
        yy, xx = np.mgrid[:h, :w]
        cy, cx = h // 2, w // 2
        F_lum = np.fft.fftshift(np.fft.fft2(luminance(img)))
        mag = np.log1p(np.abs(F_lum))
        r = np.hypot(yy - cy, xx - cx)
        mag[r < protect / 100 * min(h, w)] = 0
        mask = np.ones((h, w), np.float32)
        for _ in range(peaks):
            py, px = np.unravel_index(np.argmax(mag), mag.shape)
            for (qy, qx) in ((py, px), (2 * cy - py, 2 * cx - px)):   # punto simmetrico
                d2 = (yy - qy) ** 2 + (xx - qx) ** 2
                mask *= 1 - np.exp(-d2 / (2 * width ** 2))
                mag[d2 < (3 * width) ** 2] = 0
        out = np.empty_like(img)
        for c in range(3):
            F = np.fft.fftshift(np.fft.fft2(img[..., c])) * mask
            out[..., c] = np.real(np.fft.ifft2(np.fft.ifftshift(F)))
        return out
