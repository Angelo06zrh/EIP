"""Trasformazioni geometriche: traslazione, rotazione, riflessione, scala, ritaglio."""
import cv2
import numpy as np

from core import Filter, Param

INTERP = {
    "Nearest (nessuna interpolazione)": cv2.INTER_NEAREST,
    "Bilineare": cv2.INTER_LINEAR,
    "Bicubica": cv2.INTER_CUBIC,
    "Lanczos": cv2.INTER_LANCZOS4,
}
INTERP_NAMES = list(INTERP)
BORDERS = {"Nero": cv2.BORDER_CONSTANT, "Replica bordo": cv2.BORDER_REPLICATE,
           "Rifletti": cv2.BORDER_REFLECT}


class Translate(Filter):
    id = "translate"
    whole_image = True        # agisce sempre sull'intera immagine
    name = "Traslazione"
    category = "7. Geometria"
    description = "Sposta l'immagine di (dx, dy) pixel; consente spostamenti sub-pixel."
    info = """Come funziona: sposta l'immagine di dx, dy pixel con una trasformazione affine; valori frazionari danno spostamenti sub-pixel tramite interpolazione. Le zone scoperte sono riempite secondo l'opzione "Bordo".

Quando usarlo: allineare immagini o fotogrammi per confrontarli, centrare una regione di interesse.

Attenzione: con interpolazione diversa da "nearest" i valori dei pixel vengono ricalcolati."""
    params = [
        Param.float("dx", "dx (px)", -2000, 2000, 0.0, step=0.5),
        Param.float("dy", "dy (px)", -2000, 2000, 0.0, step=0.5),
        Param.choice("interp", "Interpolazione", INTERP_NAMES, "Bilineare"),
        Param.choice("border", "Bordo", list(BORDERS)),
    ]

    def apply(self, img, dx, dy, interp, border):
        h, w = img.shape[:2]
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(img, m, (w, h), flags=INTERP[interp], borderMode=BORDERS[border])


class Rotate(Filter):
    id = "rotate"
    whole_image = True        # agisce sempre sull'intera immagine
    name = "Rotazione"
    category = "7. Geometria"
    description = "Ruota attorno al centro (angolo positivo = antiorario)."
    info = """Come funziona: ruota attorno al centro con interpolazione; "Allarga la tela" evita di tagliare gli angoli.

Quando usarlo: raddrizzare orizzonti, testi o targhe inclinate per facilitarne la lettura.

Attenzione: ogni rotazione non multipla di 90° interpola e ammorbidisce leggermente l'immagine."""
    params = [
        Param.float("angle", "Angolo (gradi)", -180.0, 180.0, 0.0, step=0.1),
        Param.bool("expand", "Allarga la tela per non tagliare", True),
        Param.choice("interp", "Interpolazione", INTERP_NAMES, "Bicubica"),
    ]

    def apply(self, img, angle, expand, interp):
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        if expand:
            cos, sin = abs(m[0, 0]), abs(m[0, 1])
            nw, nh = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
            m[0, 2] += nw / 2 - w / 2
            m[1, 2] += nh / 2 - h / 2
            w, h = nw, nh
        return cv2.warpAffine(img, m, (w, h), flags=INTERP[interp], borderMode=cv2.BORDER_CONSTANT)


class Flip(Filter):
    id = "flip"
    whole_image = True        # agisce sempre sull'intera immagine
    name = "Rifletti"
    category = "7. Geometria"
    description = "Specchia l'immagine (es. riflessa da uno specchio o vetrina)."
    info = """Come funziona: specchia l'immagine orizzontalmente, verticalmente o in entrambe le direzioni. Nessuna interpolazione, nessuna perdita.

Quando usarlo: leggere scritte viste allo specchio o attraverso riflessi (vetrine, specchietti, superfici lucide).

Attenzione: documentare sempre l'uso, per non presentare per errore un'immagine specchiata come originale."""
    params = [Param.choice("axis", "Direzione", ["Orizzontale", "Verticale", "Entrambe"])]

    def apply(self, img, axis):
        code = {"Orizzontale": 1, "Verticale": 0, "Entrambe": -1}[axis]
        return cv2.flip(img, code)


class Resize(Filter):
    id = "resize"
    whole_image = True        # agisce sempre sull'intera immagine
    name = "Ridimensiona"
    category = "7. Geometria"
    description = ("Cambia la risoluzione. Attenzione: l'ingrandimento NON aggiunge informazione, "
                   "interpola soltanto quella esistente.")
    info = """Come funziona: cambia il numero di pixel interpolando (nearest, bilineare, bicubica, Lanczos). In riduzione si usa la media per area per evitare aliasing.

Fattore di scala: 2 raddoppia larghezza e altezza, 0.5 le dimezza. La vista si adatta alla finestra, quindi l'immagine può sembrare uguale: le nuove dimensioni si leggono nella barra di stato in basso (es. "1472x2208 px") e con lo zoom al 100%.

Quando usarlo: ingrandire una regione per presentarla, uniformare la scala di due immagini.

Attenzione: l'ingrandimento NON aggiunge informazione: interpolazioni "morbide" possono dare l'impressione di dettagli che non esistono. Per l'analisi usare lo zoom del visualizzatore (pixel reali)."""
    params = [
        Param.float("scale", "Fattore di scala", 0.05, 8.0, 2.0, step=0.05),
        Param.choice("interp", "Interpolazione", INTERP_NAMES, "Bicubica"),
    ]

    def apply(self, img, scale, interp):
        h, w = img.shape[:2]
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        flag = INTERP[interp]
        if scale < 1 and flag != cv2.INTER_NEAREST:
            flag = cv2.INTER_AREA                     # riduzione senza aliasing
        return cv2.resize(img, size, interpolation=flag)


class Crop(Filter):
    id = "crop"
    whole_image = True        # agisce sempre sull'intera immagine
    name = "Ritaglio"
    category = "7. Geometria"
    description = "Ritaglia rimuovendo una percentuale dai quattro lati."
    info = """Come funziona: ogni cursore indica quanta parte dell'immagine eliminare da quel lato, in percentuale della larghezza (Sinistra, Destra) o dell'altezza (Alto, Basso). Esempio: Sinistra 30% e Destra 20% tengono la fascia centrale larga il 50%. Con tutti i valori a 0 l'immagine resta intera.

Quando usarlo: isolare la regione di interesse prima di altri filtri (gli stretching automatici e le equalizzazioni lavorano meglio senza zone irrilevanti).

Attenzione: il ritaglio cambia le statistiche dell'immagine e quindi il risultato dei filtri automatici successivi."""
    params = [
        Param.float("left", "Sinistra %", 0, 99, 0, step=0.1),
        Param.float("top", "Alto %", 0, 99, 0, step=0.1),
        Param.float("right", "Destra %", 0, 99, 0, step=0.1),
        Param.float("bottom", "Basso %", 0, 99, 0, step=0.1),
    ]

    def apply(self, img, left, top, right, bottom):
        h, w = img.shape[:2]
        x0, x1 = int(w * left / 100), int(w * (1 - right / 100))
        y0, y1 = int(h * top / 100), int(h * (1 - bottom / 100))
        if x1 - x0 < 1 or y1 - y0 < 1:
            return img
        return img[y0:y1, x0:x1]


MAX_SIDE = 8000          # limite di sicurezza sulle dimensioni dell'uscita


class Perspective(Filter):
    id = "perspective"
    whole_image = True        # agisce sempre sull'intera immagine
    points_as_quad = True
    point_hint = ("Clicca 4 punti sull'immagine (alto-sx, alto-dx, basso-dx, basso-sx: l'ordine "
                  "viene comunque sistemato) oppure trascina quelli esistenti. Tasto destro = sposta la vista.")
    name = "Trasformazione proiettiva (prospettiva)"
    category = "7. Geometria"
    description = ("Raddrizza un quadrilatero visto in prospettiva (targa, documento, insegna, "
                   "facciata) trasformandolo in un rettangolo.")
    info = """Come funziona: dai 4 punti scelti (angoli di un oggetto che nella realtà è rettangolare) si calcola l'omografia, una matrice 3x3 che mappa il quadrilatero su un rettangolo; ogni pixel di uscita viene preso dalla posizione corrispondente dell'immagine con interpolazione. Le proporzioni del rettangolo si stimano dai lati o si impongono da misure reali (es. targa italiana 52 x 11 cm).

Quando usarlo: leggere targhe, documenti, cartelli o schermi ripresi di sbieco; preparare un'immagine per misure su un piano (con proporzioni reali note).

Attenzione: è valida solo per oggetti PIANI: ciò che sporge dal piano risulta deformato. Le parti lontane dalla fotocamera hanno meno pixel e vengono "stirate": la risoluzione apparente non aumenta. Con "Immagine intera" zone vicine all'orizzonte possono diventare enormi."""
    point_params = [("x1", "y1"), ("x2", "y2"), ("x3", "y3"), ("x4", "y4")]
    params = [
        Param.float("x1", "P1 alto-sinistra  X %", 0, 100, 20, step=0.1),
        Param.float("y1", "P1 alto-sinistra  Y %", 0, 100, 20, step=0.1),
        Param.float("x2", "P2 alto-destra  X %", 0, 100, 80, step=0.1),
        Param.float("y2", "P2 alto-destra  Y %", 0, 100, 20, step=0.1),
        Param.float("x3", "P3 basso-destra  X %", 0, 100, 80, step=0.1),
        Param.float("y3", "P3 basso-destra  Y %", 0, 100, 80, step=0.1),
        Param.float("x4", "P4 basso-sinistra  X %", 0, 100, 20, step=0.1),
        Param.float("y4", "P4 basso-sinistra  Y %", 0, 100, 80, step=0.1),
        Param.choice("output", "Uscita", ["Solo area rettificata", "Immagine intera"]),
        Param.choice("aspect", "Proporzioni", ["Automatiche (dai lati)", "Misure reali"]),
        Param.float("real_w", "Larghezza reale", 0.1, 10000, 52, step=0.1,
                    help="Usata con 'Misure reali' (qualsiasi unità, es. cm)"),
        Param.float("real_h", "Altezza reale", 0.1, 10000, 11, step=0.1),
        Param.float("scale", "Scala dell'uscita", 0.1, 4.0, 1.0, step=0.05),
        Param.choice("interp", "Interpolazione", INTERP_NAMES, "Bicubica"),
    ]

    @staticmethod
    def homography(img_shape, x1, y1, x2, y2, x3, y3, x4, y4, output, aspect,
                   real_w, real_h, scale, **_):
        """Restituisce (matrice 3x3, (larghezza, altezza)) dell'uscita."""
        h, w = img_shape[:2]
        src = np.float32([[x1, y1], [x2, y2], [x3, y3], [x4, y4]]) / 100.0 * np.float32([w, h])
        top, bottom = np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])
        left, right = np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1])
        W, H = max(top, bottom), max(left, right)
        if W < 2 or H < 2:
            raise ValueError("i 4 punti sono troppo vicini o allineati")
        if aspect == "Misure reali":
            r = real_w / real_h
            W = max(W, H * r)
            H = W / r
        W, H = W * scale, H * scale
        k = min(1.0, MAX_SIDE / max(W, H))
        W, H = max(2, int(round(W * k))), max(2, int(round(H * k)))
        dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
        M = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
        if not np.isfinite(M).all() or abs(np.linalg.det(M)) < 1e-12:
            raise ValueError("trasformazione degenere: controllare l'ordine dei punti")
        if output == "Immagine intera":
            corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], np.float64).T
            proj = M @ corners
            if (proj[2] <= 1e-9).any():
                raise ValueError("con questi punti parte dell'immagine finisce 'oltre l'orizzonte': "
                                 "usare 'Solo area rettificata'")
            pts = proj[:2] / proj[2]
            x0, y0 = pts.min(axis=1)
            x1_, y1_ = pts.max(axis=1)
            s = min(1.0, MAX_SIDE / max(x1_ - x0, y1_ - y0))
            T = np.array([[s, 0, -x0 * s], [0, s, -y0 * s], [0, 0, 1]])
            M = T @ M
            W, H = max(2, int(np.ceil((x1_ - x0) * s))), max(2, int(np.ceil((y1_ - y0) * s)))
        return M, (W, H)

    def apply(self, img, interp, **p):
        M, size = self.homography(img.shape, **p)
        return cv2.warpPerspective(img, M, size, flags=INTERP[interp],
                                   borderMode=cv2.BORDER_CONSTANT)
