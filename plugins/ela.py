"""
Plug-in di esempio: Error Level Analysis (ELA).

L'immagine viene ricompressa in JPEG a qualità nota e si calcola la differenza
assoluta con l'originale, amplificata. Zone con livello di errore molto diverso
dal resto possono indicare manipolazioni (o semplicemente texture diverse:
l'ELA è un indizio, non una prova!).

Va applicata come PRIMO passo, direttamente sull'originale.
"""
import cv2
import numpy as np

from core import Filter, Param, to_uint8, from_uint8


class ErrorLevelAnalysis(Filter):
    id = "ela"
    name = "Error Level Analysis (ELA)"
    category = "8. Analisi"
    description = "Differenza fra l'immagine e la sua ricompressione JPEG, amplificata."
    info = """Come funziona: ricomprime l'immagine in JPEG a qualità nota e mostra la differenza amplificata con l'originale. Zone già compresse più volte cambiano poco; zone incollate o ritoccate possono avere un livello di errore diverso.

Quando usarlo: analisi preliminare di autenticità di un JPEG. Va messo come PRIMO passo, sull'originale.

Attenzione: è un indizio, non una prova: bordi, texture e zone uniformi hanno naturalmente livelli di errore diversi. Su PNG o immagini già elaborate non è significativo."""
    version = "1.0"
    params = [
        Param.int("quality", "Qualità JPEG di ricompressione", 50, 100, 90),
        Param.float("scale", "Amplificazione", 1.0, 100.0, 20.0, step=1.0),
        Param.bool("gray", "Mostra in scala di grigi", False),
    ]

    def apply(self, img, quality, scale, gray):
        src = cv2.cvtColor(to_uint8(img), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", src, [cv2.IMWRITE_JPEG_QUALITY, quality])
        recompressed = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        diff = np.abs(src.astype(np.float32) - recompressed.astype(np.float32)) / 255.0
        diff = cv2.cvtColor(diff, cv2.COLOR_BGR2RGB) * scale
        if gray:
            diff = diff.max(axis=2)
        return diff
