"""Filtri spaziali: riduzione rumore, nitidezza, deblur, bordi."""
import cv2
import numpy as np

from core import Filter, Param, luminance, to_uint8, from_uint8


def _odd(k):
    k = int(k)
    return k if k % 2 == 1 else k + 1


# --------------------------------------------------------------------- rumore
class GaussianBlur(Filter):
    id = "gaussian_blur"
    name = "Sfocatura gaussiana"
    category = "3. Riduzione rumore"
    description = "Filtro passa-basso gaussiano."
    info = """Come funziona: media pesata dei pixel vicini con pesi a campana (gaussiana). È un filtro passa-basso: attenua le alte frequenze, quindi il rumore ma anche i dettagli fini.

Quando usarlo: ridurre rumore leggero, o prima di un'altra elaborazione (es. bordi) per renderla più stabile.

Attenzione: sfoca anche i bordi. Per il rumore "sale e pepe" usare il mediano."""
    params = [Param.float("sigma", "Sigma (px)", 0.1, 30.0, 1.0, step=0.1)]

    def apply(self, img, sigma):
        return cv2.GaussianBlur(img, (0, 0), sigma)


class Median(Filter):
    id = "median"
    name = "Filtro mediano"
    category = "3. Riduzione rumore"
    description = "Rimuove il rumore impulsivo (sale e pepe) preservando i bordi."
    info = """Come funziona: sostituisce ogni pixel con il valore mediano dei pixel nella finestra. I valori anomali isolati vengono scartati invece che mediati.

Quando usarlo: rumore impulsivo (pixel bianchi/neri isolati), graffi sottili, rumore di trasmissione.

Attenzione: kernel grandi cancellano linee sottili e piccoli dettagli (es. caratteri piccoli)."""
    params = [Param.int("ksize", "Dimensione kernel (dispari)", 3, 15, 3, step=2)]

    def apply(self, img, ksize):
        k = _odd(ksize)
        if k <= 5:                                   # su float32 OpenCV accetta solo 3 e 5
            return cv2.medianBlur(img, k)
        return from_uint8(cv2.medianBlur(to_uint8(img), k))


class Bilateral(Filter):
    id = "bilateral"
    name = "Filtro bilaterale"
    category = "3. Riduzione rumore"
    description = "Smussa le aree uniformi preservando i bordi."
    info = """Come funziona: come una media gaussiana, ma ogni vicino pesa anche in base a quanto il suo colore è simile al pixel centrale: i pixel oltre un bordo contano poco, quindi i bordi restano netti.

Quando usarlo: ridurre il rumore in aree uniformi (cielo, carrozzerie, pareti) preservando i contorni.

Attenzione: con sigma colore alto si ottiene un effetto "cartone animato" che appiattisce le texture."""
    params = [
        Param.int("diameter", "Diametro (px)", 1, 25, 9),
        Param.float("sigma_color", "Sigma colore", 0.01, 1.0, 0.1),
        Param.float("sigma_space", "Sigma spazio (px)", 1.0, 50.0, 5.0, step=0.5),
    ]

    def apply(self, img, diameter, sigma_color, sigma_space):
        return cv2.bilateralFilter(img, diameter, sigma_color, sigma_space)


class NonLocalMeans(Filter):
    id = "nl_means"
    name = "Non-Local Means"
    category = "3. Riduzione rumore"
    description = "Denoising Non-Local Means (OpenCV fastNlMeansDenoisingColored). Lento su immagini grandi."
    info = """Come funziona: per ogni pixel cerca nella finestra di ricerca altre piccole zone simili e le media; sfrutta la ripetitività dell'immagine invece della sola vicinanza.

Quando usarlo: rumore forte (sensore in poca luce, ISO alti) dove gli altri filtri sfocano troppo.

Attenzione: è lento; con intensità alta può "inventare" texture lisce e cancellare dettagli reali poco contrastati."""
    params = [
        Param.float("h", "Intensità (luminanza)", 1.0, 30.0, 6.0, step=0.5),
        Param.float("h_color", "Intensità (colore)", 0.0, 30.0, 6.0, step=0.5),
        Param.int("search", "Finestra di ricerca", 7, 35, 21, step=2),
    ]

    def apply(self, img, h, h_color, search):
        out = cv2.fastNlMeansDenoisingColored(to_uint8(img), None, h, h_color, 7, _odd(search))
        return from_uint8(out)


# ---------------------------------------------------------------- nitidezza
class UnsharpMask(Filter):
    id = "unsharp_mask"
    name = "Maschera di contrasto (unsharp)"
    category = "4. Nitidezza"
    description = "out = in + quantità * (in - gauss(in, raggio)), solo se |differenza| > soglia."
    info = """Come funziona: calcola una versione sfocata, la sottrae all'originale per isolare i dettagli (alte frequenze) e li somma di nuovo amplificati. La soglia esclude le piccole variazioni (rumore).

Quando usarlo: aumentare la nitidezza percepita di contorni e testi, tipicamente come ultimo passo.

Attenzione: NON recupera dettagli persi; crea aloni chiari/scuri ai bordi con quantità alte e amplifica rumore e artefatti JPEG."""
    params = [
        Param.float("amount", "Quantità", 0.0, 5.0, 1.0, step=0.05),
        Param.float("radius", "Raggio (sigma px)", 0.1, 20.0, 1.5, step=0.1),
        Param.float("threshold", "Soglia", 0.0, 0.2, 0.0, step=0.005),
    ]

    def apply(self, img, amount, radius, threshold):
        blur = cv2.GaussianBlur(img, (0, 0), radius)
        detail = img - blur
        if threshold > 0:
            detail = np.where(np.abs(detail) > threshold, detail, 0)
        return img + amount * detail


class LaplacianSharpen(Filter):
    id = "laplacian_sharpen"
    name = "Nitidezza laplaciana"
    category = "4. Nitidezza"
    description = "out = in - k * laplaciano(in)."
    info = """Come funziona: sottrae all'immagine il suo laplaciano (derivata seconda), che è grande in corrispondenza delle variazioni brusche: i bordi vengono accentuati.

Quando usarlo: accentuazione rapida dei contorni fini.

Attenzione: molto sensibile al rumore; spesso è meglio la maschera di contrasto."""
    params = [Param.float("strength", "Intensità", 0.0, 3.0, 0.5, step=0.05)]

    def apply(self, img, strength):
        lap = cv2.Laplacian(img, cv2.CV_32F, ksize=1)
        return img - strength * lap


# -------------------------------------------------------------------- deblur
def _wiener(img, psf, snr):
    """Deconvoluzione di Wiener nel dominio delle frequenze, canale per canale."""
    h, w = img.shape[:2]
    # padding riflesso per ridurre gli artefatti ai bordi
    pad = max(psf.shape) * 2
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    H, W = padded.shape[:2]
    kernel = np.zeros((H, W), np.float32)
    kh, kw = psf.shape
    kernel[:kh, :kw] = psf / psf.sum()
    kernel = np.roll(kernel, (-(kh // 2), -(kw // 2)), axis=(0, 1))   # centra la PSF in (0,0)
    K = np.fft.rfft2(kernel)
    G = np.conj(K) / (np.abs(K) ** 2 + 1.0 / snr)
    out = np.empty_like(padded)
    for c in range(3):
        out[..., c] = np.fft.irfft2(np.fft.rfft2(padded[..., c]) * G, s=(H, W))
    return out[pad:pad + h, pad:pad + w]


class MotionDeblur(Filter):
    id = "motion_deblur"
    name = "Deblur da movimento (Wiener)"
    category = "5. Deblur"
    description = ("Deconvoluzione di Wiener con PSF lineare (mosso). Tipico uso: targhe "
                   "fotografate da veicoli in movimento. Lunghezza e angolo vanno stimati dalla scia.")
    info = """Come funziona: modella il mosso come convoluzione con una linea (PSF) di data lunghezza e angolo e la inverte con il filtro di Wiener nel dominio delle frequenze; il parametro SNR evita di amplificare il rumore all'infinito.

Quando usarlo: soggetto o fotocamera in movimento lineare durante l'esposizione, es. targa di un veicolo in transito. Stimare lunghezza e angolo dalla scia di un punto luminoso o di un bordo netto.

Attenzione: parametri sbagliati producono aloni e "fantasmi" che possono sembrare dettagli. Il risultato va interpretato con cautela e il procedimento documentato (report)."""
    params = [
        Param.int("length", "Lunghezza scia (px)", 1, 100, 10),
        Param.float("angle", "Angolo (gradi)", -90.0, 90.0, 0.0, step=0.5),
        Param.float("snr", "Rapporto segnale/rumore", 1.0, 1000.0, 100.0, step=1.0),
    ]

    def apply(self, img, length, angle, snr):
        if length <= 1:
            return img
        size = _odd(length + 2)
        psf = np.zeros((size, size), np.float32)
        c = size // 2
        dx, dy = np.cos(np.deg2rad(angle)) * length / 2, -np.sin(np.deg2rad(angle)) * length / 2
        cv2.line(psf, (int(round(c - dx)), int(round(c - dy))),
                 (int(round(c + dx)), int(round(c + dy))), 1.0, 1, cv2.LINE_AA)
        return _wiener(img, psf, snr)


class DefocusDeblur(Filter):
    id = "defocus_deblur"
    name = "Deblur da fuori fuoco (Wiener)"
    category = "5. Deblur"
    description = "Deconvoluzione di Wiener con PSF a disco (sfocatura ottica)."
    info = """Come funziona: modella la sfocatura ottica come convoluzione con un disco di dato raggio e la inverte con il filtro di Wiener.

Quando usarlo: soggetto fuori fuoco (messa a fuoco sbagliata, profondità di campo ridotta).

Attenzione: come per ogni deconvoluzione, con raggio errato o SNR troppo alto compaiono anelli e rumore amplificato."""
    params = [
        Param.float("radius", "Raggio (px)", 0.5, 30.0, 3.0, step=0.1),
        Param.float("snr", "Rapporto segnale/rumore", 1.0, 1000.0, 100.0, step=1.0),
    ]

    def apply(self, img, radius, snr):
        size = _odd(int(np.ceil(radius)) * 2 + 3)
        yy, xx = np.mgrid[:size, :size] - size // 2
        psf = (xx ** 2 + yy ** 2 <= radius ** 2).astype(np.float32)
        return _wiener(img, psf, snr)


# --------------------------------------------------------------------- bordi
class Sobel(Filter):
    id = "sobel"
    name = "Bordi (Sobel)"
    category = "6. Bordi"
    version = "1.2"                 # 1.1: su un'area, massimo calcolato solo sull'area
                                    # 1.2: esclusi i pixel il cui kernel esce dall'area
    area_stats = "mask"
    description = "Modulo del gradiente di Sobel sulla luminanza."
    info = """Come funziona: stima le derivate orizzontale e verticale della luminanza con i kernel di Sobel e ne mostra il modulo: chiaro dove l'intensità cambia rapidamente.

Quando usarlo: evidenziare contorni e strutture, verificare allineamenti, analizzare la nitidezza.

Attenzione: è un'immagine di analisi, non un miglioramento dell'immagine."""
    params = [
        Param.int("ksize", "Kernel (dispari)", 1, 7, 3, step=2),
        Param.float("gain", "Guadagno", 0.1, 10.0, 1.0, step=0.1),
    ]

    def apply(self, img, ksize, gain, area=None):
        y = luminance(img)
        k = _odd(ksize)
        gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=k)
        gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=k)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        if area is not None:
            # sul bordo dell'area il kernel legge i pixel esterni: non contano per il massimo
            # (i lati dell'immagine non sono un bordo dell'area)
            side = max(k, 3)
            inner = cv2.erode(area.astype(np.uint8), np.ones((side, side), np.uint8)) > 0
            if inner.any():             # area più piccola del kernel: si usa tutta
                area = inner
        return mag * gain / ((mag if area is None else mag[area]).max() + 1e-6)


class Canny(Filter):
    id = "canny"
    name = "Bordi (Canny)"
    category = "6. Bordi"
    description = "Rilevatore di bordi di Canny (output binario)."
    info = """Come funziona: algoritmo in più fasi (smoothing, gradiente, soppressione dei non-massimi, isteresi con due soglie) che produce bordi sottili di un pixel, in bianco e nero.

Quando usarlo: estrarre contorni puliti, es. per confrontare forme o allineare due immagini.

Attenzione: output binario; le soglie influiscono molto sul risultato."""
    params = [
        Param.int("low", "Soglia bassa", 0, 255, 50),
        Param.int("high", "Soglia alta", 0, 255, 150),
    ]

    def apply(self, img, low, high):
        return cv2.Canny(to_uint8(luminance(img)), low, high)
