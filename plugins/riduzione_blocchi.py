"""
Plug-in: riduzione dei blocchi di compressione (deblocking).

JPEG, MJPEG, MPEG-1/2 e MPEG-4 comprimono l'immagine a blocchi di 8×8 pixel (H.264 e
H.265 anche a 4×4). Con una compressione forte ogni blocco perde i dettagli fini e,
ai suoi confini, la luminosità "salta": si vede una griglia di quadretti.

Il filtro cerca questi salti SOLO sulle linee della griglia e li attenua con una
rampa di pochi pixel per lato, ma solo dove entrambi i lati del confine sono piatti
e il salto è piccolo: un bordo vero (salto grande, o zona con dettagli) resta intatto.
Prima corregge i confini verticali, poi quelli orizzontali, come fa H.264.

La posizione della griglia si trova da sola (la fase con i salti medi più forti) o si
imposta a mano. Il filtro lavora sempre sull'intera immagine: un ritaglio o un
ridimensionamento sposterebbe la griglia.
"""
import numpy as np

from core import Filter, Param, luminance

BLOCKS = ("8 px (JPEG, MJPEG, MPEG-1/2/4)", "16 px (macroblocchi)", "4 px (H.264/H.265)")
BLOCK_SIZE = {BLOCKS[0]: 8, BLOCKS[1]: 16, BLOCKS[2]: 4}
GRIDS = ("Automatica", "Manuale")


def grid_phase(lum: np.ndarray, block: int) -> int:
    """Fase della griglia lungo le colonne: il confine sta fra le colonne c-1 e c con
    c % block == fase. Si sceglie la fase con la differenza media più alta fra colonne
    vicine; senza griglia visibile (o immagine troppo stretta) si torna a 0."""
    w = lum.shape[1]
    if w < 2 * block:
        return 0
    d = np.abs(np.diff(lum, axis=1)).mean(axis=0)        # d[c-1] = salto fra c-1 e c
    cols = np.arange(1, w)
    scores = np.array([d[cols % block == ph].mean() for ph in range(block)])
    best = int(np.argmax(scores))
    others = np.delete(scores, best)
    return best if scores[best] > others.mean() * 1.02 + 1e-6 else 0


def _boundaries(w: int, block: int, phase: int, n: int) -> np.ndarray:
    cs = np.arange(phase if phase > 0 else block, w, block)
    m = max(n, 2)                                         # servono 2 pixel per lato per il controllo
    return cs[(cs - m >= 0) & (cs + m <= w)]


def deblock_columns(img, block, phase, threshold, width, strength):
    """Corregge i confini verticali (fra colonne). Restituisce l'immagine e la maschera
    (H, W) dei pixel modificati."""
    h, w = img.shape[:2]
    n = max(1, min(width, block // 2))                    # le rampe di due confini non si toccano
    out = img.copy()
    touched = np.zeros((h, w), bool)
    cs = _boundaries(w, block, phase, n)
    if len(cs) == 0 or n < 1:
        return out, touched
    lum = luminance(img)
    p0, q0 = lum[:, cs - 1], lum[:, cs]
    step = np.abs(q0 - p0)
    ok = (step > 1e-6) & (step < threshold)
    p1, q1 = lum[:, cs - 2], lum[:, cs + 1]                # i due lati devono essere piatti
    ok &= (np.abs(p0 - p1) < threshold / 2) & (np.abs(q1 - q0) < threshold / 2)
    delta = (img[:, cs] - img[:, cs - 1]) * (strength * ok)[:, :, None]
    for k in range(n):
        wk = (n - k) / (2.0 * n)                          # rampa: metà salto sul confine, poi a scendere
        out[:, cs - 1 - k] += wk * delta
        out[:, cs + k] -= wk * delta
        touched[:, cs - 1 - k] |= ok
        touched[:, cs + k] |= ok
    return out, touched


class Deblock(Filter):
    id = "deblock"
    name = "Riduzione dei blocchi"
    category = "8. Video"
    description = ("Attenua la griglia di quadretti lasciata dalla compressione (JPEG, MPEG, "
                   "H.264), senza toccare i bordi veri.")
    info = """Come funziona: JPEG e la maggior parte dei formati video comprimono l'immagine a blocchi (di solito 8×8 pixel). Con una compressione forte, ai confini dei blocchi la luminosità salta e compare una griglia di quadretti. Il filtro guarda SOLO le linee della griglia: dove entrambi i lati sono piatti e il salto è più piccolo della soglia, lo sostituisce con una rampa graduale su pochi pixel per lato. Prima i confini verticali, poi quelli orizzontali. La griglia si trova da sola (Automatica) oppure si sposta a mano.

Quando usarlo: fotogrammi di videosorveglianza o di video molto compressi, JPEG di bassa qualità (per esempio inoltrati più volte nelle chat) con quadretti visibili nel cielo, sui muri o sulla pelle. Va messo come PRIMO passo, prima di ridimensionare, ruotare o ritagliare, che spostano la griglia, e prima di aumentare la nitidezza, che renderebbe i quadretti più evidenti. Con "Mostra le correzioni" i pixel modificati sono in rosso e la griglia usata in blu: se il blu non cade sui quadretti, la griglia è sbagliata.

Attenzione: il filtro non recupera i dettagli persi dentro i blocchi, li nasconde solo meglio: il risultato è più gradevole, ma non più informativo. Una soglia troppo alta sfuma anche bordi veri che cadono sulla griglia (per esempio il contorno di una cifra di una targa). Se l'immagine è stata ridimensionata dopo la compressione, la griglia non è più regolare e il filtro non serve. Non è adatto all'analisi della doppia compressione JPEG, perché cancella proprio le tracce della griglia."""
    version = "1.0"
    whole_image = True              # la posizione della griglia conta: niente aree
    params = [
        Param.choice("block", "Dimensione dei blocchi", BLOCKS),
        Param.choice("grid", "Posizione della griglia", GRIDS),
        Param.int("offset_x", "Spostamento orizzontale (manuale, px)", 0, 15, 0,
                  help="Colonna da cui inizia il primo blocco; si usa il resto della divisione per la dimensione"),
        Param.int("offset_y", "Spostamento verticale (manuale, px)", 0, 15, 0),
        Param.float("threshold", "Soglia dei bordi veri", 0.0, 0.3, 0.08,
                    help="Salto massimo di luminanza (0-1) da attenuare: i salti più grandi sono bordi veri"),
        Param.int("width", "Pixel corretti per lato", 1, 8, 3,
                  help="Larghezza della rampa; al massimo metà blocco"),
        Param.float("strength", "Intensità", 0.0, 1.0, 1.0),
        Param.bool("show", "Mostra le correzioni", False),
    ]

    def apply(self, img, block, grid, offset_x, offset_y, threshold, width, strength, show):
        b = BLOCK_SIZE[block]
        if grid == GRIDS[0]:
            lum = luminance(img)
            px, py = grid_phase(lum, b), grid_phase(lum.T, b)
        else:
            px, py = offset_x % b, offset_y % b
        out, t_cols = deblock_columns(img, b, px, threshold, width, strength)
        out_t, t_rows = deblock_columns(np.ascontiguousarray(out.transpose(1, 0, 2)), b, py,
                                        threshold, width, strength)
        out = out_t.transpose(1, 0, 2)
        if not show:
            return out
        touched = t_cols | t_rows.T
        gray = 0.3 + 0.4 * luminance(img)
        view = np.repeat(gray[:, :, None], 3, axis=2)
        h, w = gray.shape
        view[:, (np.arange(w) % b) == px] = (0.2, 0.45, 1.0)     # griglia usata
        view[(np.arange(h) % b) == py, :] = (0.2, 0.45, 1.0)
        view[touched] = (1.0, 0.15, 0.15)                         # pixel corretti
        return view
