"""Regolazioni di base: luminosità, contrasto, gamma, livelli, canali."""
import cv2
import numpy as np

from core import Filter, Param, luminance


class BrightnessContrast(Filter):
    id = "brightness_contrast"
    name = "Luminosità / Contrasto"
    category = "1. Regolazioni"
    description = "out = (in - 0.5) * contrasto + 0.5 + luminosità"
    info = """Come funziona: sposta tutti i valori verso l'alto o il basso (luminosità) e li allontana o avvicina al grigio medio (contrasto). È un'operazione puntuale: ogni pixel dipende solo da se stesso.

Quando usarlo: immagini globalmente troppo scure, chiare o "slavate", come primo aggiustamento grossolano.

Attenzione: valori estremi saturano a nero o bianco: i dettagli in quelle zone vanno persi nel risultato (non nell'originale)."""
    params = [
        Param.float("brightness", "Luminosità", -1.0, 1.0, 0.0),
        Param.float("contrast", "Contrasto", 0.0, 4.0, 1.0),
    ]

    def apply(self, img, brightness, contrast):
        return (img - 0.5) * contrast + 0.5 + brightness


class Gamma(Filter):
    id = "gamma"
    name = "Correzione gamma"
    category = "1. Regolazioni"
    description = "out = in ^ (1/gamma): gamma > 1 schiarisce le ombre."
    info = """Come funziona: applica la curva out = in^(1/gamma). Con gamma > 1 le ombre si schiariscono molto più delle luci; con gamma < 1 avviene il contrario. Nero e bianco puri restano invariati.

Quando usarlo: dettagli nascosti nelle ombre (riprese notturne, interni bui) senza bruciare le zone chiare.

Attenzione: schiarendo molto le ombre si amplificano anche il rumore e gli artefatti di compressione."""
    params = [Param.float("gamma", "Gamma", 0.1, 5.0, 1.0)]

    def apply(self, img, gamma):
        return np.power(np.clip(img, 0, 1), 1.0 / gamma)


class Levels(Filter):
    id = "levels"
    name = "Livelli"
    category = "1. Regolazioni"
    description = "Rimappa l'intervallo [nero, bianco] su [0, 1] con gamma dei mezzitoni."
    info = """Come funziona: tutto ciò che è sotto il punto del nero diventa nero, tutto ciò che è sopra il punto del bianco diventa bianco, e l'intervallo intermedio viene stirato su tutta la gamma; la gamma regola i mezzitoni.

Quando usarlo: quando l'istogramma occupa solo una parte della gamma (immagine poco contrastata), con controllo manuale preciso.

Attenzione: i valori tagliati fuori dall'intervallo vengono appiattiti."""
    params = [
        Param.float("black", "Punto del nero", 0.0, 1.0, 0.0),
        Param.float("white", "Punto del bianco", 0.0, 1.0, 1.0),
        Param.float("gamma", "Gamma mezzitoni", 0.1, 5.0, 1.0),
    ]

    def apply(self, img, black, white, gamma):
        span = max(white - black, 1e-4)
        out = np.clip((img - black) / span, 0, 1)
        return np.power(out, 1.0 / gamma)


class Invert(Filter):
    id = "invert"
    name = "Negativo"
    category = "1. Regolazioni"
    description = "Inverte i valori: out = 1 - in."
    info = """Come funziona: out = 1 - in, produce il negativo.

Quando usarlo: alcuni dettagli (scritte chiare su fondo scuro, impronte, negativi fotografici) sono più leggibili invertiti; l'occhio distingue meglio sfumature scure su fondo chiaro.

Attenzione: nessuna perdita di informazione, è completamente reversibile."""

    def apply(self, img):
        return 1.0 - img


class ExtractChannel(Filter):
    id = "extract_channel"
    name = "Estrai canale / Scala di grigi"
    category = "1. Regolazioni"
    version = "1.1"
    description = ("Mostra un singolo canale come immagine in scala di grigi, con un numero "
                   "scelto di livelli di grigio (2–256). Utile perché un dettaglio può essere "
                   "più leggibile in un solo canale.")
    info = """Come funziona: mostra un solo canale dell'immagine (R, G, B, oppure componenti di altri spazi colore: H/S/V, L*a*b*) come immagine in scala di grigi.

Quando usarlo: un dettaglio può avere poco contrasto in luminanza ma molto in un canale specifico (es. scritta rossa su fondo grigio, inchiostri diversi, macchie). Il canale blu è di solito il più rumoroso nelle fotocamere.

Livelli di grigio: quante tonalità di grigio usare, da 2 (solo bianco e nero) a 256 (tutte, nessuna riduzione). Il valore v in [0,1] diventa round(v·(N−1))/(N−1), cioè viene portato al più vicino degli N grigi equispaziati tra nero e bianco (posterizzazione). Con pochi livelli si vedono le "curve di livello" dell'intensità e le zone di valore simile, utile per evidenziare contorni sfumati o confrontare aree.

Attenzione: nei JPEG i canali di crominanza sono sottocampionati, quindi a* e b* hanno meno risoluzione della luminanza. Ridurre i livelli elimina informazione: per l'analisi tenere 256 e usare valori bassi solo come visualizzazione."""
    params = [Param.choice("channel", "Canale",
                           ["Luminanza (BT.601)", "Media RGB", "Rosso", "Verde", "Blu",
                            "Tonalità (H)", "Saturazione (S)", "Valore (V)",
                            "L* (Lab)", "a* (Lab)", "b* (Lab)"]),
              Param.int("levels", "Livelli di grigio (2–256)", 2, 256, 256)]

    @staticmethod
    def quantize(g, levels):
        """Porta ogni valore al più vicino di `levels` grigi equispaziati in [0, 1]."""
        levels = int(levels)
        if levels >= 256:
            return g
        n = levels - 1
        return np.round(np.clip(g, 0.0, 1.0) * n) / n

    def apply(self, img, channel, levels=256):
        return self.quantize(self._channel(img, channel), levels)

    @staticmethod
    def _channel(img, channel):
        if channel.startswith("Luminanza"):
            g = luminance(img)
        elif channel == "Media RGB":
            g = img.mean(axis=2)
        elif channel in ("Rosso", "Verde", "Blu"):
            g = img[..., ("Rosso", "Verde", "Blu").index(channel)]
        elif channel.endswith("(H)") or channel.endswith("(S)") or channel.endswith("(V)"):
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)       # float: H in [0,360]
            k = "HSV".index(channel[-2])
            g = hsv[..., k] / (360.0 if k == 0 else 1.0)
        else:
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)       # L [0,100], a/b ~[-127,127]
            k = ["L*", "a*", "b*"].index(channel.split()[0])
            g = lab[..., 0] / 100.0 if k == 0 else (lab[..., k] + 128.0) / 255.0
        return g


class ColorBalance(Filter):
    id = "color_balance"
    name = "Bilanciamento colore"
    category = "1. Regolazioni"
    version = "1.1"                 # 1.1: su un'area, media calcolata solo sull'area
    area_stats = "mask"
    description = "Moltiplica ciascun canale per un guadagno (correzione dominante)."
    info = """Come funziona: moltiplica ciascun canale per un guadagno. In modalità automatica ("gray world") assume che la scena in media sia grigia e calcola i guadagni che rendono neutra la media.

Quando usarlo: dominanti di colore dovute all'illuminazione (lampade al sodio, neon, luce calda) per valutare meglio il colore di veicoli o vestiti.

Attenzione: il colore "reale" di un oggetto non è ricostruibile con certezza; il gray world sbaglia se la scena è dominata da un solo colore."""
    params = [
        Param.float("r", "Guadagno R", 0.0, 3.0, 1.0),
        Param.float("g", "Guadagno G", 0.0, 3.0, 1.0),
        Param.float("b", "Guadagno B", 0.0, 3.0, 1.0),
        Param.bool("gray_world", "Automatico (gray world)", False,
                   help="Ignora i guadagni e rende neutra la media dell'immagine"),
    ]

    def apply(self, img, r, g, b, gray_world, area=None):
        if gray_world:
            m = (img.reshape(-1, 3) if area is None else img[area]).mean(axis=0) + 1e-6
            gains = m.mean() / m
        else:
            gains = np.array([r, g, b], np.float32)
        return img * gains[None, None, :]
