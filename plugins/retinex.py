"""
Plug-in: Retinex multiscala, per scene buie o con luce non uniforme.

L'idea di Retinex (Land, 1977; versione multiscala di Jobson, Rahman e Woodell, 1997):
un'immagine è il prodotto fra la LUCE che arriva sulla scena, che varia lentamente
(un lampione, l'ombra di un edificio), e la RIFLETTANZA degli oggetti, che contiene i
dettagli. La luce si stima con una forte sfocatura gaussiana; nel dominio dei
logaritmi il prodotto diventa una somma, quindi

    R = log(immagine) - log(sfocatura dell'immagine)

toglie la luce e lascia i dettagli. La versione multiscala fa la media di tre
sfocature (piccola, media, grande) per conservare sia i dettagli fini sia il
contrasto fra le zone. R non ha una scala propria: va riportato fra 0 e 1, con i
percentili dell'immagine oppure con una scala fissa (stabile in un video).
"""
import cv2
import numpy as np

from core import Filter, Param, luminance

METHODS = ("Multiscala (MSR)", "Scala singola (SSR)")
CHANNELS = ("Luminanza (colori fedeli)", "Ogni canale (toglie anche le dominanti di colore)")
NORMS = ("Fissa (stabile nei video)", "Percentili (per singola immagine)")
EPS = 1.0 / 255.0


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Sfocatura gaussiana; per sigma grandi si lavora su una copia rimpicciolita
    (stesso risultato a meno di differenze minime, ma molto più veloce sui video)."""
    if sigma <= 6:
        return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    h, w = x.shape[:2]
    f = sigma / 3.0
    sw, sh = max(1, int(round(w / f))), max(1, int(round(h / f)))
    small = cv2.resize(x, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma * sw / w, sigma * sh / h,
                             borderType=cv2.BORDER_REFLECT)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def scales(method: str, scale: float) -> tuple[float, ...]:
    return (scale,) if method == METHODS[1] else (scale / 12.0, scale / 3.0, scale)


def retinex_log(x: np.ndarray, sigmas) -> np.ndarray:
    """R medio sulle scale indicate (stessa forma di x)."""
    lx = np.log(x + EPS)
    return sum(lx - np.log(_blur(x, s) + EPS) for s in sigmas) / len(sigmas)


def to_unit(r: np.ndarray, norm: str, clip: float, contrast: float) -> np.ndarray:
    if norm == NORMS[1]:
        lo, hi = np.percentile(r, (clip, 100.0 - clip))
        if hi - lo < 1e-6:
            return np.full_like(r, 0.5)
        return np.clip((r - lo) / (hi - lo), 0.0, 1.0)
    return np.clip(0.5 + 0.25 * contrast * r, 0.0, 1.0)


class Retinex(Filter):
    id = "retinex"
    name = "Retinex (luce non uniforme)"
    category = "9. Video"
    description = ("Toglie le differenze di illuminazione e recupera i dettagli nelle zone "
                   "buie o controluce (Retinex multiscala).")
    info = """Come funziona: un'immagine è il prodotto fra la luce che illumina la scena, che cambia lentamente da una zona all'altra, e gli oggetti, che contengono i dettagli. Retinex stima la luce con una forte sfocatura e la toglie (nel dominio dei logaritmi). La versione multiscala usa tre sfocature, da "Scala" diviso 12 fino a "Scala", per tenere sia i dettagli fini sia un po' di contrasto fra le zone. Il risultato si riporta fra 0 e 1 con i percentili dell'immagine o con una scala fissa.

Quando usarlo: riprese notturne con lampioni o fari, scene controluce, interni con una finestra, fotogrammi in cui una parte è molto più scura dell'altra e un semplice aumento di luminosità brucia le zone chiare. "Luminanza" conserva le proporzioni fra i colori (nelle zone quasi nere tendono al grigio); "Ogni canale" corregge anche una luce colorata (per esempio i lampioni al sodio arancioni), ma cambia i colori. Per esportare un video usare la normalizzazione "Fissa": con i percentili ogni fotogramma ha una scala diversa e la luminosità sfarfalla. Con un'area di applicazione la luce si stima solo dentro il riquadro dell'area (con ellissi e poligoni entrano anche gli angoli del riquadro).

Attenzione: Retinex cambia volutamente i rapporti di luminosità fra le zone: non usarlo per valutare colori, ombre o l'ora del giorno. Nelle zone quasi nere amplifica molto il rumore e la compressione: conviene ridurre prima il rumore (per esempio Non-Local Means) e la griglia dei blocchi. Vicino ai bordi molto contrastati può comparire un alone; "Scala" più grande lo riduce, "Intensità" più bassa mescola il risultato con l'originale."""
    version = "1.0"
    area_stats = "box"              # la luce si stima solo dentro il riquadro dell'area
    params = [
        Param.choice("method", "Metodo", METHODS),
        Param.float("scale", "Scala (px)", 5.0, 500.0, 200.0, step=1.0,
                    help="Sfocatura più grande usata per stimare la luce"),
        Param.choice("channels", "Applica a", CHANNELS),
        Param.choice("norm", "Normalizzazione", NORMS),
        Param.float("clip", "Taglio agli estremi (percentili, %)", 0.0, 10.0, 1.0, step=0.1,
                    help="Percentuale di pixel più chiari e più scuri saturati; solo con i percentili"),
        Param.float("contrast", "Contrasto (normalizzazione fissa)", 0.1, 4.0, 1.0, step=0.05),
        Param.float("amount", "Intensità", 0.0, 1.0, 1.0,
                    help="0 = immagine originale, 1 = solo Retinex"),
    ]

    def apply(self, img, method, scale, channels, norm, clip, contrast, amount):
        sig = scales(method, scale)
        if channels == CHANNELS[0]:
            lum = luminance(img)
            lr = to_unit(retinex_log(lum, sig), norm, clip, contrast)
            # stessa luminanza lr, stesse proporzioni fra R, G e B dell'originale;
            # EPS evita divisioni per zero: i pixel quasi neri diventano grigi
            out = (img + EPS) * (lr / (lum + EPS))[:, :, None]
            peak = out.max(axis=2, keepdims=True)
            out = out / np.maximum(peak, 1.0)           # niente canali oltre 1: tinta conservata
        else:
            r = retinex_log(img, sig)
            out = to_unit(r, norm, clip, contrast)
        return (1.0 - amount) * img + amount * out
