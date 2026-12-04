"""
TEMPLATE PER UN NUOVO PLUG-IN
=============================
1. Copia questo file in plugins/ con un nome che NON inizi con "_"
   (es. plugins/soglia.py). I file che iniziano con "_" vengono ignorati.
2. Cambia id / name / category / params e scrivi apply().
3. Nel programma: menu Plug-in > Ricarica plug-in (F5). Non serve riavviare.

Regole:
* apply(img, **parametri) riceve un array NumPy float32 (H, W, 3) in [0, 1]
  e restituisce un array. Va bene anche (H, W) in scala di grigi, uint8,
  valori fuori range: il programma lo riporta alla convenzione (clip a [0,1]).
* I parametri arrivano come keyword argument con lo stesso nome dichiarato
  in Param.xxx("nome", ...). La GUI crea da sola cursori, caselle e menu.
* Non modificare variabili globali e non leggere file esterni: lo stesso
  input con gli stessi parametri deve dare SEMPRE lo stesso output
  (ripetibilità, fondamentale per il report forense).
* "id" deve essere univoco e stabile: viene salvato nei progetti.
* Un file può contenere più filtri (più classi).
* "info" (facoltativo) è la descrizione estesa mostrata dal pulsante
  "Descrizione": blocchi "Come funziona:", "Quando usarlo:", "Attenzione:".
* "point_params" (facoltativo): coppie di parametri (x%, y%) che la GUI
  fa scegliere cliccando sull'immagine, es. [("x1", "y1"), ("x2", "y2")].
* Ogni filtro può essere limitato a un'area dalla GUI: non serve fare nulla,
  basta che apply() restituisca un'immagine delle stesse dimensioni.

Tipi di parametro:
  Param.int(nome, etichetta, min, max, default, step=1)
  Param.float(nome, etichetta, min, max, default, step=0.01)
  Param.bool(nome, etichetta, default)
  Param.choice(nome, etichetta, ["opz1", "opz2"], default)

Helper disponibili in core: to_uint8, from_uint8, luminance, ensure_rgb_float
"""
import numpy as np

from core import Filter, Param, luminance


class Threshold(Filter):
    id = "threshold_example"          # univoco!
    name = "Soglia (esempio)"
    category = "11. I miei filtri"
    description = "Binarizza la luminanza: bianco se > soglia, altrimenti nero."
    info = """Come funziona: i pixel con luminanza sopra la soglia diventano bianchi, gli altri neri.

Quando usarlo: esempio didattico di plug-in; utile per isolare scritte su sfondo uniforme."""
    version = "1.0"
    params = [
        Param.float("level", "Soglia", 0.0, 1.0, 0.5),
        Param.bool("invert", "Inverti", False),
    ]

    def apply(self, img, level, invert):
        mask = luminance(img) > level
        if invert:
            mask = ~mask
        return mask.astype(np.float32)
