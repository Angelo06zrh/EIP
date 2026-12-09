"""Costruisce la documentazione PDF. Uso: python build_pdf.py <progetto> <assets> <output.pdf>"""
import hashlib
import struct
import sys
import unittest
import zlib
from pathlib import Path

PROJ, ASSETS, OUTPUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(PROJ))

import numpy as np
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from core import Registry, stego

# ------------------------------------------------------------------ font
F = "C:/Windows/Fonts/"
pdfmetrics.registerFont(TTFont("UI", F + "segoeui.ttf"))
pdfmetrics.registerFont(TTFont("UI-B", F + "segoeuib.ttf"))
pdfmetrics.registerFont(TTFont("UI-I", F + "segoeuii.ttf"))
pdfmetrics.registerFont(TTFont("Mono", F + "consola.ttf"))
pdfmetrics.registerFont(TTFont("Mono-B", F + "consolab.ttf"))
pdfmetrics.registerFontFamily("UI", normal="UI", bold="UI-B", italic="UI-I", boldItalic="UI-B")
pdfmetrics.registerFontFamily("Mono", normal="Mono", bold="Mono-B", italic="Mono", boldItalic="Mono-B")

INK = colors.HexColor("#1f2933")
ACCENT = colors.HexColor("#1d4e89")
SOFT = colors.HexColor("#eef3f9")
GRID = colors.HexColor("#c9d3df")
WARN = colors.HexColor("#8a4b00")

S = {
    "title": ParagraphStyle("title", fontName="UI-B", fontSize=26, leading=32, textColor=ACCENT,
                            alignment=TA_CENTER),
    "subtitle": ParagraphStyle("subtitle", fontName="UI", fontSize=13, leading=18, textColor=INK,
                               alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="UI-B", fontSize=17, leading=22, textColor=ACCENT,
                         spaceBefore=6, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="UI-B", fontSize=12.5, leading=16, textColor=INK,
                         spaceBefore=10, spaceAfter=4),
    "h3": ParagraphStyle("h3", fontName="UI-B", fontSize=10.5, leading=14, textColor=ACCENT,
                         spaceBefore=6, spaceAfter=2),
    "body": ParagraphStyle("body", fontName="UI", fontSize=10, leading=14.5, textColor=INK,
                           alignment=TA_JUSTIFY, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", fontName="UI", fontSize=10, leading=14, textColor=INK,
                             leftIndent=14, bulletIndent=4, spaceAfter=2),
    "caption": ParagraphStyle("caption", fontName="UI-I", fontSize=8.5, leading=11,
                              textColor=colors.HexColor("#52606d"), alignment=TA_CENTER, spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="UI", fontSize=8.5, leading=11, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="UI-B", fontSize=8.5, leading=11, textColor=INK),
    "mono": ParagraphStyle("mono", fontName="Mono", fontSize=8.3, leading=11, textColor=INK),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8.2, leading=10.6, textColor=INK,
                           backColor=colors.HexColor("#f5f7fa"), borderPadding=6, leftIndent=6,
                           rightIndent=6, spaceBefore=4, spaceAfter=8),
    "note": ParagraphStyle("note", fontName="UI", fontSize=9.3, leading=13, textColor=WARN,
                           backColor=colors.HexColor("#fff6e5"), borderPadding=6, leftIndent=6,
                           rightIndent=6, spaceBefore=4, spaceAfter=8),
    "toc1": ParagraphStyle("toc1", fontName="UI-B", fontSize=10.5, leading=12.5, leftIndent=0),
    "toc2": ParagraphStyle("toc2", fontName="UI", fontSize=9.5, leading=11, leftIndent=16),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


def B(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def code(text):
    return Preformatted(text.strip("\n"), S["code"])


def img(name, width_cm, caption=None):
    path = ASSETS / name
    from PIL import Image as PI
    w, h = PI.open(path).size
    im = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    out = [im]
    if caption:
        out.append(P(caption, "caption"))
    return KeepTogether(out)


def table(rows, widths, header=True, mono_cols=(), zebra=True, font_size=None):
    data = []
    for r, row in enumerate(rows):
        cells = []
        for c, v in enumerate(row):
            st = "cellb" if (header and r == 0) else ("mono" if c in mono_cols else "cell")
            cells.append(Paragraph(str(v), S[st]))
        data.append(cells)
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, GRID), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), SOFT))
    if zebra:
        for r in range(2 if header else 1, len(rows), 2):
            style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fafbfc")))
    t.setStyle(TableStyle(style))
    t.spaceAfter = 6
    return t


# --------------------------------------------------------- diagrammi
def box(d, x, y, w, h, text, fill=SOFT, stroke=ACCENT, size=8.5, bold=False):
    d.add(Rect(x, y, w, h, rx=4, ry=4, fillColor=fill, strokeColor=stroke, strokeWidth=0.8))
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        yy = y + h / 2 + (len(lines) / 2 - i - 0.75) * (size + 2)
        d.add(String(x + w / 2, yy, ln, fontName="UI-B" if (bold and i == 0) else "UI",
                     fontSize=size, fillColor=INK, textAnchor="middle"))


def arrow(d, x1, y1, x2, y2, color=ACCENT):
    d.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=1))
    import math
    a = math.atan2(y2 - y1, x2 - x1)
    s = 5
    d.add(Polygon([x2, y2, x2 - s * math.cos(a - 0.4), y2 - s * math.sin(a - 0.4),
                   x2 - s * math.cos(a + 0.4), y2 - s * math.sin(a + 0.4)],
                  fillColor=color, strokeColor=color))


def diagram_architecture():
    d = Drawing(17 * cm, 7.2 * cm)
    W = 17 * cm
    box(d, 0.2 * cm, 5.6 * cm, W - 0.4 * cm, 1.3 * cm,
        "Interfaccia (gui/)\napp.py · viewer.py · histogram.py · stegolab.py · videolab.py · tour.py", bold=True,
        fill=colors.HexColor("#e3ecf7"))
    box(d, 0.2 * cm, 2.9 * cm, 3.9 * cm, 1.9 * cm, "filter_base.py\nFilter, Param, helper", bold=True)
    box(d, 4.4 * cm, 2.9 * cm, 3.9 * cm, 1.9 * cm, "registry.py\ncaricamento dinamico", bold=True)
    box(d, 8.6 * cm, 2.9 * cm, 3.9 * cm, 1.9 * cm, "pipeline.py + region.py\ncatena, cache, aree", bold=True)
    box(d, 12.8 * cm, 2.9 * cm, 4.0 * cm, 1.9 * cm, "imageio.py · stego.py\nvideo.py · I/O, hash,\nreport, steganografia", bold=True)
    box(d, 0.2 * cm, 0.2 * cm, 8.1 * cm, 1.8 * cm, "filters/  (filtri integrati)\nregolazioni · istogramma · spaziali · geometria",
        fill=colors.HexColor("#f2f7ee"), stroke=colors.HexColor("#4f7a28"), bold=True)
    box(d, 8.6 * cm, 0.2 * cm, 8.2 * cm, 1.8 * cm, "plugins/  (filtri esterni)\nela · spettro_fft · deinterlacciamento\nriduzione_blocchi · retinex",
        fill=colors.HexColor("#fdf3e7"), stroke=colors.HexColor("#b06d1b"), bold=True)
    d.add(String(0.3 * cm, 5.05 * cm, "core/ — logica senza interfaccia (testabile)", fontName="UI-I",
                 fontSize=8, fillColor=colors.grey))
    for x in (2.1, 6.3, 10.5, 14.8):
        arrow(d, x * cm, 5.6 * cm, x * cm, 4.85 * cm)
    arrow(d, 4.25 * cm, 2.0 * cm, 6.3 * cm, 2.85 * cm, colors.HexColor("#4f7a28"))
    arrow(d, 12.7 * cm, 2.0 * cm, 6.5 * cm, 2.85 * cm, colors.HexColor("#b06d1b"))
    arrow(d, 8.3 * cm, 3.85 * cm, 8.6 * cm, 3.85 * cm)
    return d


def diagram_pipeline():
    d = Drawing(17 * cm, 3.0 * cm)
    xs = [0.1, 3.5, 6.9, 10.3, 13.7]
    labels = ["Originale\n(sola lettura, SHA-256)", "Passo 1\nfiltro + parametri", "Passo 2\n(con area/maschera)",
              "Passo n\n…", "Risultato\n(export + report)"]
    for x, t in zip(xs, labels):
        box(d, x * cm, 0.9 * cm, 3.1 * cm, 1.5 * cm, t, size=8)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(d, (a + 3.1) * cm, 1.65 * cm, b * cm, 1.65 * cm)
    d.add(String(8.5 * cm, 0.25 * cm, "cache: (firma cumulativa dei passi → immagine intermedia)",
                 fontName="UI-I", fontSize=8, fillColor=colors.grey, textAnchor="middle"))
    return d


def diagram_crypto():
    d = Drawing(17 * cm, 9.0 * cm)
    g = colors.HexColor("#f2f7ee")
    o = colors.HexColor("#fdf3e7")
    # riga 1: derivazione della chiave
    box(d, 0.1 * cm, 7.6 * cm, 2.9 * cm, 1.2 * cm, "Password", bold=True, fill=o)
    box(d, 3.6 * cm, 7.6 * cm, 5.0 * cm, 1.2 * cm, "PBKDF2-HMAC-SHA256\nsale fisso · 100.000 iterazioni", size=8)
    box(d, 9.2 * cm, 7.6 * cm, 2.2 * cm, 1.2 * cm, "Chiave K\n32 byte", size=8, bold=True)
    box(d, 12.0 * cm, 7.6 * cm, 4.9 * cm, 1.2 * cm, "SHA-256(K ‖ i)\ni = 0, 1, 2, …", size=8)
    arrow(d, 3.0 * cm, 8.2 * cm, 3.6 * cm, 8.2 * cm)
    arrow(d, 8.6 * cm, 8.2 * cm, 9.2 * cm, 8.2 * cm)
    arrow(d, 11.4 * cm, 8.2 * cm, 12.0 * cm, 8.2 * cm)
    # riga 2: XOR
    box(d, 0.1 * cm, 5.7 * cm, 4.3 * cm, 1.2 * cm, "Flusso in chiaro P\nintestazione + messaggio", size=8, fill=g)
    box(d, 5.2 * cm, 5.7 * cm, 1.6 * cm, 1.2 * cm, "XOR", bold=True, size=10)
    box(d, 12.0 * cm, 5.7 * cm, 4.9 * cm, 1.2 * cm, "Keystream KS (n byte)", size=8.5, bold=True)
    arrow(d, 14.45 * cm, 7.6 * cm, 14.45 * cm, 6.9 * cm)
    arrow(d, 4.4 * cm, 6.3 * cm, 5.2 * cm, 6.3 * cm)
    arrow(d, 12.0 * cm, 6.3 * cm, 6.8 * cm, 6.3 * cm)
    # riga 3: cifrato
    box(d, 4.85 * cm, 4.0 * cm, 2.3 * cm, 1.0 * cm, "Cifrato C", bold=True, size=8.5)
    arrow(d, 6.0 * cm, 5.7 * cm, 6.0 * cm, 5.0 * cm)
    d.add(String(7.6 * cm, 4.4 * cm, "CIFRATURA:  C[j] = P[j] XOR KS[j]", fontName="Mono-B", fontSize=8.5,
                 fillColor=ACCENT))
    # riga 4: posizioni
    box(d, 0.1 * cm, 2.0 * cm, 4.6 * cm, 1.2 * cm, "SHA-256(\"OEST-pos:\" ‖ password)\n→ seme (8 × uint32)", size=7.6, fill=o)
    box(d, 5.4 * cm, 2.0 * cm, 5.0 * cm, 1.2 * cm, "RandomState(seme).permutation\n→ ordine dei pixel", size=7.6)
    box(d, 11.2 * cm, 2.0 * cm, 5.7 * cm, 1.2 * cm, "Bit di C scritti negli LSB\ndei canali, in quell'ordine", size=8, bold=True, fill=g)
    arrow(d, 4.7 * cm, 2.6 * cm, 5.4 * cm, 2.6 * cm)
    arrow(d, 10.4 * cm, 2.6 * cm, 11.2 * cm, 2.6 * cm)
    arrow(d, 7.15 * cm, 4.2 * cm, 13.0 * cm, 3.2 * cm)
    # decifratura
    box(d, 0.1 * cm, 0.1 * cm, 16.8 * cm, 1.4 * cm,
        "DECIFRATURA: stessa password → stessa K → stesso KS → P[j] = C[j] XOR KS[j]\n"
        "(XOR è l'inverso di se stesso: (P XOR KS) XOR KS = P)", size=8.5, bold=True,
        fill=colors.HexColor("#e3ecf7"))
    return d


def hexrows(data: bytes, per_row=10):
    return " ".join(f"{b:02x}" for b in data)


# ------------------------------------------------------------ dati reali
reg = Registry([PROJ / "filters", PROJ / "plugins"])
reg.load()
filters = [f for fs in reg.by_category().values() for f in fs]   # stesso ordine della libreria
suite = unittest.defaultTestLoader.discover(str(PROJ / "tests"))


def iter_tests(s):
    for t in s:
        if isinstance(t, unittest.TestSuite):
            yield from iter_tests(t)
        else:
            yield t


tests = sorted(iter_tests(suite), key=lambda t: t.id())
chi_rows = np.load(ASSETS / "chi_table.npy", allow_pickle=True).tolist()

PW = "segreta"
MSG = "CIAO".encode()
plain = (stego.MAGIC + bytes([stego.VERSION, stego.FLAG_ENCRYPTED, 0])
         + struct.pack(">II", len(MSG), zlib.crc32(MSG)) + MSG)
key = hashlib.pbkdf2_hmac("sha256", PW.encode(), b"OpenEnhance-stego", 100_000)
ks = stego._keystream(PW, len(plain)).tobytes()
cipher = stego._xor(plain, PW)
assert stego._xor(cipher, PW) == plain
seed_words = np.frombuffer(hashlib.sha256(b"OEST-pos:" + PW.encode()).digest(), np.uint32).tolist()
cover, _ = stego.load_uint8(PROJ / "esempi" / "lab_copertina.png")
H, W = cover.shape[:2]
order = stego._pixel_order(H * W, PW, True)
plain_noenc = plain[:5] + bytes([0]) + plain[6:]          # stesso flusso, flag = 0 (non cifrato)

# esempio: verifica che l'inserimento reale produca quello che mostriamo
stego_enc, _ = stego.embed(cover, MSG, password=PW, randomize=True, encrypt=True)
stego_plain, _ = stego.embed(cover, MSG)
assert stego.extract(stego_enc, PW).payload == MSG
assert stego.extract(stego_plain, "").payload == MSG


def slot_rows(stego_img, idx_list, bits_byte):
    rows = [["Slot", "Pixel (x, y) · canale", "Valore prima", "Bit da scrivere", "Valore dopo", "Cambiato?"]]
    flat_c, flat_s = cover.reshape(-1), stego_img.reshape(-1)
    for k, (idx, bit) in enumerate(zip(idx_list, bits_byte)):
        pix, ch = divmod(int(idx), 3)
        before, after = int(flat_c[idx]), int(flat_s[idx])
        assert after & 1 == bit, "la tabella deve rispecchiare l'inserimento reale"
        rows.append([str(k), f"({pix % W}, {pix // W}) · {'RGB'[ch]}", f"{before} = {before:08b}",
                     str(bit), f"{after} = {after:08b}", "sì" if before != after else "no"])
    return rows


bits_plain0 = [int(b) for b in f"{plain_noenc[0]:08b}"]
bits_cipher0 = [int(b) for b in f"{cipher[0]:08b}"]
idx_seq = list(range(8))
idx_rnd = stego._slot_indices(order, 8).tolist()

# ================================================================ STORY
story = []
from reportlab.platypus import Image as _RLImage
story += [Spacer(1, 3.0 * cm), _RLImage(str(PROJ / "logo" / "logo_512.png"), 4.2 * cm, 4.2 * cm), Spacer(1, 0.6 * cm),
          P("EIP", "title"), Spacer(1, 0.2 * cm), P("Enjoying Image Processing", "subtitle"), Spacer(1, 0.4 * cm),
          P("Software open source di image enhancement per la digital forensics<br/>"
            "con laboratorio di steganalisi e steganografia", "subtitle"),
          Spacer(1, 1.2 * cm),
          P("Documentazione tecnica di progetto", "subtitle"),
          P("Corso di Digital Forensics", "subtitle"),
          Spacer(1, 3.4 * cm),
          P("Versione del software 0.1.0 · Python 3, NumPy, OpenCV, Pillow, Tkinter · licenza MIT", "caption"),
          PageBreak()]

toc = TableOfContents()
toc.levelStyles = [S["toc1"], S["toc2"]]
story += [P("Indice", "h1"), toc, PageBreak()]


class H1(Paragraph):
    pass


def h1(text):
    p = Paragraph(text, S["h1"])
    p._toc = (0, text)
    return p


def h2(text):
    p = Paragraph(text, S["h2"])
    p._toc = (1, text)
    return p


def h3(text):
    return Paragraph(text, S["h3"])


# ---------------------------------------------------------------- 1
story += [h1("1. Obiettivi e requisiti"),
          P("In ambito forense le immagini (fotogrammi di videosorveglianza, foto di scene, "
            "documenti) spesso devono essere migliorate per rendere leggibili dettagli come targhe, "
            "volti o scritte. I prodotti professionali (ad esempio Amped FIVE) sono a pagamento; "
            "EIP (Enjoying Image Processing) è un'alternativa minimale e open source progettata attorno agli stessi "
            "principi metodologici, con un sistema a plug-in che permette di aggiungere filtri "
            "senza modificare il programma."),
          P("Requisiti che hanno guidato le scelte di progetto:"),
          *B(["<b>Non distruttività</b>: il file originale non viene mai modificato; ogni elaborazione "
              "è una catena di passi ricalcolata a partire dall'originale.",
              "<b>Integrità</b>: hash SHA-256 del reperto, del risultato e del codice dei filtri usati.",
              "<b>Ripetibilità</b>: la catena si salva in un progetto JSON e si riapplica identica, "
              "anche da riga di comando.",
              "<b>Documentazione</b>: report HTML con tutti i passi e i parametri.",
              "<b>Estendibilità</b>: filtri caricati dinamicamente come plug-in.",
              "<b>Didattica</b>: descrizione di ogni filtro (come funziona, quando usarlo, cautele) e "
              "un laboratorio separato di steganografia e steganalisi."]),
          Spacer(1, 4),
          h2("1.1 Tecnologie"),
          table([["Componente", "Scelta", "Motivazione"],
                 ["Linguaggio", "Python 3", "Ecosistema scientifico, prototipazione rapida, leggibilità"],
                 ["Calcolo", "NumPy", "Operazioni vettoriali sui pixel, FFT, istogrammi"],
                 ["Visione", "OpenCV", "Filtri ottimizzati in C++ (CLAHE, bilaterale, NLM, warping)"],
                 ["Interfaccia", "Tkinter / ttk + Pillow", "Incluso in Python, nessuna dipendenza pesante"],
                 ["Trascinamento file", "tkinterdnd2 (facoltativo)", "Se assente il programma funziona comunque"],
                 ["Test", "unittest", "Libreria standard"]], [3.3, 4.2, 9.5]),
          PageBreak()]

# ---------------------------------------------------------------- 2
story += [h1("2. Architettura"),
          P("Il codice è diviso in due livelli: <b>core/</b> contiene tutta la logica e non dipende "
            "dall'interfaccia, quindi è verificabile con test automatici e utilizzabile da riga di "
            "comando; <b>gui/</b> contiene solo la presentazione. I filtri stanno in due cartelle "
            "caricate con lo stesso meccanismo: <b>filters/</b> (integrati) e <b>plugins/</b> (esterni)."),
          diagram_architecture(),
          P("Figura 1 – Moduli del software e dipendenze.", "caption"),
          table([["Modulo", "Responsabilità"],
                 ["core/filter_base.py", "Classe base <i>Filter</i>, descrizione dei parametri <i>Param</i>, "
                  "convenzione sulle immagini e funzioni di supporto"],
                 ["core/registry.py", "Scoperta e importazione dinamica dei file .py, gestione errori, hash del codice"],
                 ["core/pipeline.py", "Catena di passi, cache dei risultati intermedi, salvataggio/caricamento JSON"],
                 ["core/region.py", "Aree di applicazione: maschere rettangolo/ellisse/poligono con sfumatura"],
                 ["core/imageio.py", "Lettura/scrittura immagini, SHA-256, report HTML"],
                 ["core/stego.py", "Steganografia LSB, cifratura, estrazione, attacchi statistici"],
                 ["core/video.py", "Lettura dei video, fotogrammi con provenienza, esportazione"],
                 ["gui/app.py", "Finestra principale a tre sezioni, catena, parametri, menu"],
                 ["gui/viewer.py", "Visualizzatore con zoom, pan, disegno aree e selezione punti"],
                 ["gui/histogram.py", "Pannello istogramma con statistiche e confronto"],
                 ["gui/stegolab.py", "Laboratorio di steganalisi e steganografia"],
                 ["gui/videolab.py", "Sezione Video: navigazione, filtri video, salvataggio, esportazione"],
                 ["gui/tour.py, impostazioni.py", "Tour guidato del primo avvio; impostazioni dell'utente (JSON)"],
                 ["main.py", "Avvio dell'interfaccia o uso da riga di comando"]], [4.2, 12.8], mono_cols=(0,)),
          h2("2.1 Convenzione sulle immagini"),
          P("Tutti i filtri ricevono e restituiscono un array NumPy <b>float32 di forma (H, W, 3) con "
            "valori in [0, 1]</b>: niente perdita di precisione tra un passo e l'altro; si quantizza una sola "
            "volta, al salvataggio (8 bit, o 16 bit per il TIFF). Le immagini in scala di grigi diventano "
            "3 canali uguali, il canale alfa è ignorato, i 16 bit vengono normalizzati."),
          P("La lettura usa <font name='Mono'>np.fromfile</font> + <font name='Mono'>cv2.imdecode</font> "
            "anziché <font name='Mono'>cv2.imread</font>, che su Windows non gestisce percorsi con "
            "caratteri accentati (ad esempio «Università»). L'orientamento EXIF viene ignorato di proposito: "
            "si analizzano i pixel così come sono memorizzati nel file."),
          PageBreak()]

# ---------------------------------------------------------------- 3
story += [h1("3. Il sistema di plug-in"),
          P("Un filtro è una classe che eredita da <i>Filter</i>, dichiara i propri parametri e "
            "implementa il metodo <i>apply</i>. L'interfaccia genera automaticamente i controlli "
            "(cursori, caselle, menu) leggendo la lista <i>params</i>: chi scrive un plug-in non deve "
            "occuparsi della grafica."),
          code('''
from core import Filter, Param, luminance
import numpy as np

class Threshold(Filter):
    id = "threshold_example"          # univoco: viene salvato nei progetti
    name = "Soglia (esempio)"
    category = "11. I miei filtri"
    description = "Binarizza la luminanza."
    info = """Come funziona: ...  Quando usarlo: ...  Attenzione: ..."""
    params = [Param.float("level", "Soglia", 0.0, 1.0, 0.5),
              Param.bool("invert", "Inverti", False)]

    def apply(self, img, level, invert):      # img: float32 (H, W, 3) in [0, 1]
        mask = luminance(img) > level
        return (~mask if invert else mask).astype(np.float32)
'''),
          h2("3.1 Caricamento dinamico"),
          P("All'avvio (e con <i>Plug-in → Ricarica</i>, F5) il registro esamina ogni file .py di "
            "<font name='Mono'>filters/</font> e <font name='Mono'>plugins/</font>, lo importa con "
            "<font name='Mono'>importlib.util.spec_from_file_location</font> e registra tutte le "
            "sottoclassi di <i>Filter</i> con un <i>id</i> valorizzato. I file che iniziano con «_» "
            "(come il modello <font name='Mono'>_template.py</font>) vengono ignorati."),
          P("Regole di robustezza adottate:"),
          *B(["un plug-in che solleva un'eccezione durante l'importazione <b>non blocca</b> il programma: "
              "l'errore viene raccolto e mostrato in una finestra dedicata;",
              "un plug-in <b>non può sostituire</b> un filtro con lo stesso <i>id</i> già registrato: "
              "altrimenti un report potrebbe descrivere un filtro diverso da quello eseguito;",
              "di ogni file viene calcolato lo <b>SHA-256 del codice sorgente</b>, riportato nel report;",
              "l'uscita di <i>apply</i> viene sempre normalizzata (forma, tipo, clip in [0, 1]): un "
              "plug-in può restituire anche uint8 o immagini a un canale;",
              "i valori dei parametri vengono validati e limitati ai range dichiarati (anche quando "
              "arrivano da un file di progetto modificato a mano)."]),
          h2("3.2 Campi facoltativi"),
          *B(["<b>info</b>: descrizione estesa, mostrata dal pulsante «Descrizione» (o con il tasto "
              "destro sul filtro) divisa nelle sezioni «Come funziona», «Quando usarlo», «Attenzione»;",
              "<b>whole_image</b>: il filtro agisce solo sull'intera immagine (filtri geometrici, deinterlacciamento, riduzione dei blocchi); "
              "l'interfaccia disattiva gli strumenti di selezione dell'area;",
              "<b>point_params</b>: coppie di parametri (x%, y%) che rappresentano punti; l'interfaccia "
              "offre il pulsante «Scegli i punti sull'immagine» (trasformazione proiettiva, notch sullo "
              "spettro); con <i>points_count_param</i> il numero di punti può variare fino al massimo previsto dal filtro;",
              "<b>area_stats</b>: come limitare le statistiche all'area scelta: "
              "<font name='Mono'>\"mask\"</font> = apply riceve anche <font name='Mono'>area</font> "
              "(maschera booleana, o None per l'intera immagine); <font name='Mono'>\"box\"</font> = il "
              "filtro riceve solo il riquadro dell'area; vuoto = nessuna statistica, riquadro con margine "
              "di contesto.",
              "<b>version</b>: versione del filtro, riportata nel report."]),
          PageBreak()]

# ---------------------------------------------------------------- 4
story += [h1("4. Elaborazione non distruttiva"),
          diagram_pipeline(),
          P("Figura 2 – La catena di elaborazione: ogni passo riceve l'uscita del precedente.", "caption"),
          h2("4.1 Pipeline e cache"),
          P("Ogni passo è descritto da <i>id del filtro</i>, <i>parametri</i>, <i>stato</i> (attivo o no) "
            "ed eventuale <i>area</i>. Il risultato viene sempre ricalcolato dall'originale; per renderlo "
            "veloce ogni immagine intermedia viene memorizzata insieme a una <b>firma cumulativa</b> "
            "(la serializzazione JSON di tutti i passi fino a quello). Modificando il passo k, i passi "
            "precedenti hanno la stessa firma e vengono riletti dalla cache: si ricalcolano solo i passi "
            "da k in poi."),
          P("Un filtro che genera un errore non interrompe la catena: il passo viene saltato e l'errore "
            "compare nella barra di stato e nel report, anche quando il passo viene riletto dalla cache."),
          h2("4.2 Elaborazione in background"),
          P("L'elaborazione avviene in un thread separato perché l'interfaccia resti reattiva. Due "
            "accorgimenti: il thread lavora su una <b>copia</b> dei passi (così l'utente può continuare a "
            "modificare i parametri) e non chiama mai direttamente Tkinter, che non è thread-safe: "
            "deposita il risultato in una <font name='Mono'>queue.Queue</font> che il thread principale "
            "controlla ogni 30 ms. I movimenti dei cursori sono raggruppati (debounce di 120 ms) e un "
            "lock impedisce due elaborazioni contemporanee sulla stessa cache."),
          h2("4.3 Filtri limitati a un'area"),
          P("Ogni passo può essere limitato a un rettangolo, un'ellisse o un poligono disegnati "
            "sull'immagine. L'area è salvata con <b>coordinate normalizzate</b> (0–1) rispetto "
            "all'immagine in ingresso a quel passo, con una sfumatura del bordo in pixel e l'opzione "
            "<i>inverti</i>. Il poligono si disegna un vertice per clic (Backspace o Ctrl+Z tolgono "
            "l'ultimo vertice, doppio clic o Invio lo chiudono). L'applicazione avviene così:"),
          *B(["si costruisce una maschera M con valori in [0, 1] (riempimento della forma con OpenCV, poi sfocatura "
              "gaussiana con σ = sfumatura/2; con <i>inverti</i> si usa 1 − M);",
              "si ritaglia il riquadro che contiene l'area più un margine (≥ 32 px), così i filtri di "
              "vicinato hanno contesto;",
              "stretching, equalizzazione, gray world e Sobel ricevono anche la maschera dell'area e calcolano "
              "le statistiche <b>solo sui suoi pixel</b>: il margine e il bordo sfumato non contano, e con "
              "<i>inverti</i> si usano solo i pixel fuori dalla forma;",
              "Sobel esclude dal massimo anche i pixel il cui kernel esce dall'area (non i lati dell'immagine), "
              "salvo aree più piccole del kernel; i pixel sul bordo mostrano ancora il gradiente esterno;",
              "CLAHE, che lavora per zone rettangolari, riceve il solo riquadro dell'area, senza margine: con "
              "ellissi e poligoni contano quindi anche gli angoli del riquadro, e con il bordo sfumato anche "
              "la sfumatura;",
              "si applica il filtro al ritaglio e si fonde: <font name='Mono'>out = in·(1 − M) + filtro(in)·M</font>;",
              "i filtri geometrici (traslazione, rotazione, rifletti, ridimensiona, ritaglio, prospettiva) "
              "agiscono solo sull'<b>intera immagine</b>: per loro i controlli dell'area sono disattivati e "
              "un'area presente in un vecchio progetto viene ignorata con un avviso."]),
          P("Durante il disegno la vista mostra l'immagine <i>in ingresso</i> al passo selezionato "
            "(elaborando solo i passi precedenti), così le coordinate corrispondono esattamente."),
          PageBreak()]

# ---------------------------------------------------------------- 5
frows = [["Categoria", "Filtro", "id", "Origine"]]
for f in filters:
    frows.append([f.category.split(". ", 1)[-1], f.name, f.id, Path(f.source).parent.name])
story += [h1("5. Filtri implementati"),
          P(f"Sono disponibili {len(filters)} filtri. La colonna «Origine» indica se il filtro è "
            "integrato (filters) o un plug-in esterno (plugins)."),
          table(frows, [3.2, 7.0, 4.2, 2.6], mono_cols=(2,)),
          PageBreak(),
          h2("5.1 Deblur con deconvoluzione di Wiener"),
          P("Il mosso e la sfocatura si modellano come convoluzione dell'immagine ideale f con una "
            "<i>point spread function</i> h: g = f * h + n. Nel dominio delle frequenze la convoluzione "
            "diventa un prodotto, G = F·H + N, e il filtro di Wiener stima F come:"),
          code("F^ = G · conj(H) / ( |H|^2 + 1/SNR )"),
          P("Il termine 1/SNR impedisce di dividere per valori di H vicini a zero, che amplificherebbero "
            "il rumore all'infinito. Per il mosso la PSF è un segmento di lunghezza L e angolo θ "
            "(disegnato con antialiasing), per il fuori fuoco è un disco di raggio r. L'immagine viene "
            "estesa per riflessione prima della FFT per ridurre gli artefatti ai bordi, e l'operazione "
            "si ripete per ciascun canale."),
          img("fig_deblur.png", 12.5, "Figura 3 – Deblur di una targa sintetica resa mossa di 15 px."),
          h2("5.2 Trasformazione proiettiva"),
          P("Quattro punti P1…P4 (angoli di un oggetto piano rettangolare) vengono mappati sui vertici di "
            "un rettangolo. La trasformazione è un'<b>omografia</b>, una matrice 3×3 calcolata con "
            "<font name='Mono'>cv2.getPerspectiveTransform</font>; ogni pixel d'uscita viene preso dalla "
            "posizione corrispondente dell'ingresso (<font name='Mono'>warpPerspective</font>) con "
            "interpolazione a scelta. Le dimensioni d'uscita si stimano dalla lunghezza dei lati o si "
            "impongono da misure reali (es. targa 52 × 11 cm). Con «Immagine intera» si trasformano anche "
            "i quattro angoli dell'immagine, si calcola il riquadro che li contiene e si aggiunge una "
            "traslazione; se un angolo finisce «oltre l'orizzonte» (coordinata omogenea ≤ 0) l'operazione "
            "viene rifiutata. I punti si scelgono cliccando sull'immagine e vengono ordinati "
            "automaticamente in senso orario a partire da quello in alto a sinistra."),
          img("fig_prospettiva.png", 14, "Figura 4 – Rettifica di una targa vista di sbieco con proporzioni reali."),
          h2("5.3 Altri filtri significativi"),
          *B(["<b>Estrai canale / Scala di grigi</b>: mostra un canale (luminanza, R, G, B, H/S/V, "
              "L*a*b*) in grigio con un numero scelto di <b>livelli di grigio</b> N da 2 a 256; ogni valore "
              "v diventa <font name='Mono'>round(v·(N−1))/(N−1)</font> (posterizzazione), utile per "
              "evidenziare zone di intensità simile; con 256 l'immagine non viene ridotta;",
              "<b>CLAHE</b>: equalizzazione adattiva per zone con limite di contrasto, applicata al solo "
              "canale L* dello spazio Lab per non alterare i colori;",
              "<b>Error Level Analysis</b>: ricomprime l'immagine in JPEG a qualità nota e mostra la "
              "differenza amplificata (indizio di manipolazione, non prova);",
              "<b>Rifletti / Ridimensiona / Ritaglio</b>: specchiano l'immagine in orizzontale o verticale, "
              "ne cambiano le dimensioni in pixel (in riduzione con la media per area, per evitare "
              "aliasing) e eliminano da ogni lato la percentuale indicata."]),
          h2("5.4 Dominio della frequenza (trasformata di Fourier)"),
          P("La trasformata di Fourier 2D scompone l'immagine in onde di luminosità di diversa frequenza e "
            "direzione. Lo spettro è mostrato <i>centrato</i>: la frequenza zero (luminosità media) al centro, "
            "le frequenze alte (dettagli fini, bordi, rumore) verso i bordi. La FFT è calcolata con OpenCV in "
            "float32 su dimensioni ottimali, quindi in 1–2 secondi anche su foto da 12 Mpx."),
          *B(["<b>Spettro FFT</b>: modulo in scala logaritmica <font name='Mono'>log(1 + |F|)</font> o fase; "
              "punti isolati e simmetrici = rumore periodico, strisce parallele = mosso. La finestra di Hann "
              "attenua la croce dovuta ai bordi, che la FFT considera periodici;",
              "<b>Filtro in frequenza</b>: <font name='Mono'>g = F⁻¹{ H · F{f} }</font> per ogni canale, dove H "
              "vale 1 sulle frequenze da tenere. Tipi: passa-basso, passa-alto, passa-banda, elimina-banda. "
              "Profili, con r = distanza dal centro normalizzata alla frequenza di Nyquist e D<sub>0</sub> = taglio: "
              "ideale (r ≤ D<sub>0</sub>, produce il <i>ringing</i>), gaussiano "
              "(exp(−r²/2D<sub>0</sub>²)) e Butterworth (1/(1 + (r/D<sub>0</sub>)<super>2n</super>)). "
              "Prima della FFT i bordi vengono estesi per riflessione;",
              "<b>Notch manuale</b>: si cliccano i picchi sullo spettro (la vista mostra l'uscita del passo in "
              "modalità anteprima); ognuno viene spento con un buco gaussiano insieme al simmetrico, poi si "
              "torna all'immagine con la trasformata inversa. Le posizioni finiscono nel progetto e nel report;",
              "<b>Notch automatico</b>: sceglie da solo i picchi più forti fuori da un raggio protetto al centro."]),
          PageBreak()]

# ---------------------------------------------------------------- 6
story += [h1("6. Integrità, ripetibilità e report"),
          *B(["All'apertura si calcola lo <b>SHA-256 dei byte del file</b>; il file è aperto solo in lettura.",
              "Quando si genera il report lo SHA-256 dell'originale viene <b>ricalcolato</b> e confrontato con "
              "quello dell'apertura: il report dichiara «integrità verificata» solo se coincidono, altrimenti "
              "riporta un avviso (file cambiato o non più presente). Nessun salvataggio (immagine, report, "
              "progetto, laboratorio, riga di comando) può <b>sovrascrivere il file originale</b>.",
              "Il <b>progetto JSON</b> contiene la catena (filtri, parametri, aree) e l'hash dell'originale: "
              "riaprendolo su un file diverso si riceve un avviso.",
              "Il <b>report HTML</b> autonomo (immagini incorporate) riporta data, software e versioni delle "
              "librerie, operatore, dati e hash del reperto, ogni passo con parametri, area, <b>esito reale</b> (un "
              "passo fallito o mancante è «NON APPLICATO», con il motivo), versione e file sorgente, gli hash del codice dei moduli usati, l'hash dei pixel del risultato, le "
              "anteprime prima/dopo e le note.",
              "Da <b>riga di comando</b> un progetto si riapplica senza interfaccia, con tempi per passo e "
              "hash di ingresso e uscita."]),
          code("python main.py --apply progetto.eip.json -i reperto.png -o elaborata.png --report report.html"),
          h1("7. Interfaccia"),
          img("screen_enhancement.png", 10.0, "Figura 5 – Sezione di image enhancement: libreria dei filtri, "
              "catena con un passo limitato a un'area, parametri e istogramma."),
          *B(["<b>Visualizzatore</b>: viene disegnata solo la porzione visibile; oltre il 100% di zoom si usa "
              "l'interpolazione <i>nearest</i> per mostrare i pixel reali senza inventare dettagli; il "
              "valore RGB sotto il cursore è sempre visibile; tenendo premuto Spazio si vede l'originale.",
              "<b>Istogramma</b>: luminanza o RGB, scala lineare/logaritmica, confronto con l'originale, "
              "limitabile all'area del passo; statistiche (min, max, media, deviazione standard, mediana, "
              "livelli usati, percentuale di pixel saturati).",
              "<b>Annulla / Ripeti</b> (Ctrl+Z / Ctrl+Y): ogni modifica alla catena (filtri, ordine, "
              "parametri, aree) è salvata come istantanea JSON; le regolazioni continue dello stesso "
              "cursore entro un secondo formano un unico passo; la storia conserva fino a 200 passi.",
              "<b>Descrizioni</b>: pulsante «Descrizione» o tasto destro su un filtro (libreria o catena). "
              "<b>Trascinamento</b> di immagini e progetti; scorciatoie ignorate mentre si scrive in un campo.",
              "<b>Lavoro non salvato</b>: prima di aprire un'altra immagine o un progetto, o di chiudere, EIP "
              "chiede se salvare la catena modificata; nel laboratorio, l'immagine con il messaggio nascosto.",
              "<b>Multipiattaforma</b>: le differenze tra Windows, macOS e Linux (Ctrl/Cmd, rotella, tasto "
              "destro, font, apertura dei file) sono isolate in <font name='Mono'>gui/sistema.py</font>.",
              "<b>Tour guidato</b> al primo avvio (otto passi sulle parti della finestra), da rivedere con "
              "? › Tour guidato; «già visto» è salvato in <font name='Mono'>%APPDATA%\\EIP</font>."]),
          PageBreak()]

# ---------------------------------------------------------------- 8 STEGO
story += [h1("8. Laboratorio di steganografia"),
          P("La seconda sezione della finestra è un laboratorio didattico. È separato dalla catena di "
            "enhancement per due motivi: <b>metodologico</b> (uno strumento forense non deve alterare i "
            "reperti; qui il file aperto non viene mai modificato e il risultato si salva come nuovo file) "
            "e <b>tecnico</b> (la pipeline lavora in virgola mobile: qualunque filtro successivo cambierebbe "
            "i valori dei pixel distruggendo i bit nascosti). Il laboratorio legge quindi i pixel a 8 bit "
            "direttamente dal file e scrive direttamente pixel a 8 bit."),
          img("screen_lab.png", 16.5, "Figura 6 – Laboratorio: piano di bit 0 e attacco chi-quadro su "
              "un'immagine con un file nascosto."),
          P("Nel software si distinguono tre operazioni indipendenti, che spesso vengono confuse:"),
          table([["Operazione", "Cosa protegge", "Senza password"],
                 ["Occultamento (LSB)", "L'<b>esistenza</b> del messaggio: le modifiche sono invisibili", "Sempre attivo"],
                 ["Cifratura", "Il <b>contenuto</b>: chi trova i bit non può leggerli", "Non disponibile"],
                 ["Posizioni casuali", "La <b>localizzazione</b>: i bit sono sparsi nell'immagine",
                  "Non disponibile"]], [4.0, 9.0, 4.0]),
          P("Con una password si possono attivare cifratura e posizioni casuali separatamente; senza "
            "password il messaggio è solo nascosto, <b>in chiaro</b>, a partire dal primo pixel."),
          h2("8.1 Il principio LSB"),
          P("Ogni canale di un pixel vale 0–255 ed è rappresentato da 8 bit. Il bit meno significativo "
            "(LSB, bit 0) pesa 1: cambiarlo modifica il valore al massimo di una unità su 255, una "
            "variazione invisibile. Ogni valore di canale è uno <b>slot</b> che può contenere 1 bit "
            "(oppure 2, usando anche il bit 1). Gli slot sono i valori dei canali in ordine di memoria: "
            "pixel (0,0) R, G, B, poi pixel (1,0) R, G, B e così via riga per riga."),
          code("valore = 0b00101100 (44)  bit da scrivere: 1\n"
               "nuovo  = (44 AND 11111110) OR 1 = 0b00101101 (45)"),
          P(f"Capacità: H × W × 3 × bit_per_canale / 8 byte, meno l'intestazione. Per l'immagine di "
            f"esempio {W}×{H}: <b>{stego.capacity_bytes(cover.shape, 1):,} byte</b> con 1 bit, "
            f"<b>{stego.capacity_bytes(cover.shape, 2):,} byte</b> con 2 bit.".replace(",", ".")),
          h2("8.2 Formato del flusso nascosto"),
          P("Il messaggio non viene scritto da solo, ma preceduto da un'intestazione che permette di "
            "riconoscerlo e verificarlo in estrazione:"),
          table([["Campo", "Byte", "Contenuto"],
                 ["MAGIC", "4", "«OEST» (4f 45 53 54): identifica un messaggio del software"],
                 ["Versione", "1", f"{stego.VERSION}"],
                 ["Flag", "1", "bit 0 = cifrato, bit 1 = il contenuto è un file (altrimenti testo UTF-8)"],
                 ["Lunghezza nome", "1", "0–255 (nome del file nascosto, se presente)"],
                 ["Nome", "variabile", "nome del file in UTF-8"],
                 ["Lunghezza", "4", "lunghezza del contenuto, intero senza segno big-endian"],
                 ["CRC32", "4", "checksum del contenuto <b>in chiaro</b> (verifica d'integrità)"],
                 ["Contenuto", "variabile", "testo o byte del file"]], [3.2, 2.2, 11.6])]

story += [h2("8.3 Cifratura e decifratura"),
          P("La cifratura è un <b>cifrario a flusso</b>: dalla password si ricava una sequenza di byte "
            "pseudocasuale (<i>keystream</i>) lunga quanto il flusso da nascondere, e i due vengono combinati "
            "byte per byte con l'operazione XOR. È composta da tre fasi."),
          diagram_crypto(),
          P("Figura 7 – Derivazione della chiave, keystream, cifratura, scelta delle posizioni e decifratura.", "caption"),
          h3("Fase 1 – Derivazione della chiave (PBKDF2)"),
          P("La password non viene usata direttamente: si calcola una chiave di 32 byte con "
            "<b>PBKDF2-HMAC-SHA256</b> (funzione standard, RFC 8018), con sale «OpenEnhance-stego» e "
            "<b>100.000 iterazioni</b>. Il sale riporta il nome provvisorio della prima versione del "
            "software: è una costante del formato e non è stato cambiato, altrimenti le immagini già "
            "create non sarebbero più decifrabili. Le iterazioni rendono ogni tentativo di indovinare la password "
            "100.000 volte più costoso, rallentando gli attacchi a forza bruta e a dizionario."),
          code("K = PBKDF2-HMAC-SHA256(password, sale = \"OpenEnhance-stego\", iterazioni = 100000, 32 byte)"),
          h3("Fase 2 – Generazione del keystream"),
          P("Il keystream si ottiene concatenando blocchi da 32 byte, ognuno dato dallo SHA-256 della chiave "
            "seguita da un contatore a 8 byte (big-endian). È la costruzione «hash in modalità contatore»: "
            "ogni blocco è imprevedibile senza conoscere K, e la sequenza si può rigenerare identica da "
            "qualunque posizione."),
          code("KS = SHA-256(K || 0) || SHA-256(K || 1) || SHA-256(K || 2) || ...   (troncato a n byte)"),
          h3("Fase 3 – Cifratura con XOR"),
          P("Ogni byte del flusso in chiaro P (intestazione <b>e</b> contenuto) viene combinato con il byte "
            "corrispondente del keystream:"),
          code("C[j] = P[j] XOR KS[j]          j = 0 … n-1"),
          P("Si cifra anche l'intestazione: senza password non si riconosce nemmeno l'identificativo «OEST», "
            "e i bit nascosti sono indistinguibili da rumore. In estrazione, ritrovare «OEST» dopo la "
            "decifratura è anche la conferma che la password è corretta."),
          KeepTogether([h3("Decifratura"),
          P("La decifratura è la <b>stessa operazione</b>: con la stessa password si ricavano la stessa chiave "
            "e lo stesso keystream, e un secondo XOR annulla il primo, perché per ogni bit vale "
            "(p XOR k) XOR k = p:"),
          table([["p (chiaro)", "k (keystream)", "c = p XOR k", "c XOR k"],
                 ["0", "0", "0", "0"], ["0", "1", "1", "0"], ["1", "0", "1", "1"], ["1", "1", "0", "1"]],
                [3.5, 3.5, 3.5, 3.5], zebra=False),
          code("P[j] = C[j] XOR KS[j]")]),
          PageBreak()]

# esempio numerico
story += [h2("8.4 Esempio numerico completo"),
          P(f"Messaggio di testo «CIAO», password «{PW}», cifratura e posizioni casuali attive, 1 bit per "
            f"canale, immagine di copertina {W}×{H}. Tutti i valori seguenti sono calcolati dal software."),
          h3("Flusso in chiaro (19 byte)"),
          table([["Parte", "Byte (esadecimale)"],
                 ["MAGIC «OEST»", hexrows(plain[:4])],
                 ["versione, flag (1 = cifrato), lungh. nome", hexrows(plain[4:7])],
                 ["lunghezza = 4", hexrows(plain[7:11])],
                 [f"CRC32 = 0x{zlib.crc32(MSG):08x}", hexrows(plain[11:15])],
                 ["contenuto «CIAO»", hexrows(plain[15:])]], [6.5, 10.5], mono_cols=(1,)),
          h3("Chiave e keystream"),
          table([["Elemento", "Valore"],
                 ["Chiave K (32 byte)", key.hex()[:32] + "<br/>" + key.hex()[32:]],
                 ["Keystream (primi 19 byte)", hexrows(ks)],
                 ["Flusso cifrato C = P XOR KS", hexrows(cipher)]], [5.0, 12.0], mono_cols=(1,)),
          P(f"Primo byte, bit per bit: <font name='Mono'>{plain[0]:08b} (0x{plain[0]:02x}, «O») XOR "
            f"{ks[0]:08b} (0x{ks[0]:02x}) = {cipher[0]:08b} (0x{cipher[0]:02x})</font>. "
            f"Decifrando: <font name='Mono'>{cipher[0]:08b} XOR {ks[0]:08b} = {plain[0]:08b}</font>."),
          h3("Posizioni casuali"),
          P(f"Il seme del generatore è lo SHA-256 di «OEST-pos:{PW}», letto come 8 interi a 32 bit "
            f"({', '.join(str(x) for x in seed_words[:3])}, …). Il prefisso diverso da quello della chiave "
            "fa sì che posizioni e cifratura dipendano dalla password in modo indipendente. Il generatore "
            "<i>RandomState</i> (Mersenne Twister) di NumPy produce una permutazione di tutti i "
            f"{H * W:,} pixel; i 3 canali di ogni pixel restano consecutivi. ".replace(",", ".")
            + "Si usa RandomState e non il più recente Generator perché il suo flusso è congelato fra le "
            "versioni di NumPy: la stessa password produce la stessa permutazione su qualunque computer "
            "(verificato da un test con valori fissati)."),
          h3("Scrittura dei primi 8 bit (il primo byte cifrato)"),
          table(slot_rows(stego_enc, idx_rnd, bits_cipher0), [1.2, 4.0, 3.4, 2.4, 3.4, 2.0], mono_cols=(2, 4)),
          Spacer(1, 4),
          P("In media cambia solo metà dei valori: se il bit del pixel coincide già con quello da scrivere, "
            "il pixel resta identico."),
          KeepTogether([h3("Per confronto: senza password"),
          P("Senza password il flusso non è cifrato (flag = 0) e si scrive dal primo slot. Il primo byte è "
            f"«O» = <font name='Mono'>{plain_noenc[0]:08b}</font>:"),
          table(slot_rows(stego_plain, idx_seq, bits_plain0), [1.2, 4.0, 3.4, 2.4, 3.4, 2.0], mono_cols=(2, 4))])]

story += [h2("8.5 Metodi di inserimento"),
          *B(["<b>Sostituzione LSB</b>: <font name='Mono'>v' = (v AND NOT maschera) OR bit</font>. "
              "Semplice, ma sposta valori pari su dispari e viceversa in modo sistematico: le coppie di "
              "valori (2k, 2k+1) tendono ad avere la stessa frequenza, e questo è rilevabile (§ 9).",
              "<b>LSB matching (±1)</b>: se l'LSB è già corretto il valore resta; altrimenti si aggiunge o "
              "sottrae 1 a caso (0 → +1, 255 → −1). Il bit risultante è lo stesso, ma non si crea la "
              "simmetria fra coppie. Disponibile con 1 bit per canale.",
              "<b>2 bit per canale</b>: raddoppia la capacità con variazioni fino a 3 livelli."]),
          h2("8.6 Algoritmo di estrazione"),
          P("L'utente inserisce solo la password (se usata): le altre opzioni vengono riconosciute provando "
            "le combinazioni possibili (fino a 8) e leggendo prima solo l'intestazione:"),
          code('''
per ogni ordine in [sequenziale, casuale(password)]       # casuale solo se c'è una password
  per ogni cifrato in [no, sì]                              # sì solo se c'è una password
    per ogni bit in [1, 2]:
      leggi 7 byte dagli slot; se cifrato: XOR con keystream[0:7]
      se MAGIC != "OEST" o versione errata          -> combinazione scartata
      se il flag "cifrato" non coincide             -> scartata
      leggi nome, lunghezza e CRC (stesso XOR, con lo scostamento giusto)
      se intestazione + lunghezza > capacità        -> scartata (nessuna allocazione enorme)
      leggi il contenuto; se cifrato: XOR con keystream[inizio:inizio+lunghezza]
      se CRC32(contenuto) != CRC salvato            -> errore "messaggio danneggiato"
      restituisci contenuto, nome, opzioni riconosciute
nessuna combinazione valida -> "nessun messaggio (immagine pulita o password errata)"
'''),
          P("Con una password sbagliata il keystream è diverso: la decifratura produce byte casuali, "
            "l'identificativo non corrisponde e il programma risponde con un messaggio chiaro invece di "
            "mostrare dati senza senso. Il CRC32 rileva invece un'immagine modificata dopo l'inserimento "
            "(ad esempio ricompressa)."),
          h2("8.7 Formati, integrità e limiti di sicurezza"),
          *B(["Il salvataggio è consentito solo in <b>PNG, BMP o TIFF</b>: la compressione JPEG/WebP "
              "ricalcola i pixel e cancella gli LSB (verificato da un test).",
              "Le immagini a 16 bit vengono rifiutate; il canale alfa viene ignorato con un avviso.",
              "Dopo il salvataggio il laboratorio propone di riaprire il file da disco e analizzarlo: si "
              "verifica il file reale, non la copia in memoria."]),
          P("<b>Limiti della cifratura</b> (scelte didattiche, da migliorare per un uso reale):", "body"),
          *B(["il <b>sale è fisso</b> e non c'è un numero casuale per messaggio: la stessa password produce "
              "sempre lo stesso keystream. Due messaggi nascosti con la stessa password permettono di "
              "calcolare C1 XOR C2 = P1 XOR P2 (riuso del keystream);",
              "l'intestazione ha una parte nota («OEST», versione): chi la conosce ricava i primi byte del "
              "keystream; è innocuo solo se il keystream non viene riusato;",
              "il <b>CRC32</b> rileva errori casuali ma <b>non autentica</b>: non impedisce una modifica "
              "deliberata;",
              "il seme delle posizioni usa SHA-256 semplice (veloce) anziché PBKDF2."]),
          P("Miglioramenti possibili: sale e nonce casuali salvati in chiaro nell'intestazione e un cifrario "
            "autenticato standard come AES-GCM o ChaCha20-Poly1305 (che sostituirebbe anche il CRC).", "note"),
          PageBreak()]

# ---------------------------------------------------------------- 9 STEGANALISI
chi_table = [["Copertina", "Messaggio (% capacità)", "Sostituzione sequenziale", "LSB matching",
              "Posizioni casuali"]] + chi_rows
story += [h1("9. Steganalisi"),
          h2("9.1 Piani di bit"),
          P("Il piano di bit k mostra, per ogni pixel, solo il bit k di un canale (bianco = 1). Nei bit alti "
            "si riconosce l'immagine; il bit 0 di una fotografia reale appare come rumore. Un inserimento "
            "sequenziale di dati cifrati o compressi rende il bit 0 perfettamente casuale nella zona "
            "usata, e la differenza può diventare visibile."),
          img("fig_bitplane.png", 15.5, "Figura 8 – Bit 0 del canale rosso, ritaglio ingrandito attorno alla "
              "fine del file nascosto: sopra la linea i bit sono casuali (dati), sotto conservano la struttura "
              "della copertina. La copertina è sintetica e molto liscia; in una foto reale il bit 0 sembra "
              "rumore ovunque e il confronto visivo è meno evidente."),
          h2("9.2 Attacco chi-quadro (Westfeld–Pfitzmann)"),
          P("La sostituzione LSB può solo scambiare un valore 2k con 2k+1 e viceversa. Scrivendo bit casuali, "
            "le frequenze di ogni coppia tendono a diventare uguali. Il test confronta la frequenza osservata "
            "dei valori pari con quella attesa in caso di inserimento:"),
          code("atteso_k = (n[2k] + n[2k+1]) / 2\n"
               "chi2     = somma_k (n[2k] - atteso_k)^2 / atteso_k        (solo coppie con atteso_k > 4)\n"
               "p        = P(Chi2 con g-1 gradi di libertà > chi2)"),
          P("Un valore <b>p vicino a 1</b> indica coppie equalizzate, cioè probabile inserimento. La funzione "
            "di sopravvivenza del chi-quadro è calcolata con la funzione gamma incompleta regolarizzata "
            "(serie e frazione continua), senza librerie esterne."),
          img("fig_coppie.png", 15, "Figura 9 – Istogramma del canale verde: dopo la sostituzione LSB "
              "le colonne pari (blu) e dispari (arancio) di ogni coppia diventano quasi uguali."),
          P("Il test viene applicato a porzioni crescenti dell'immagine (1%, 2%, … 100%) <b>nello stesso "
            "ordine in cui scrive l'inserimento sequenziale</b>. Il verdetto si basa sul <b>plateau "
            "iniziale</b>: la percentuale di immagine, a partire dall'inizio, in cui p resta sopra 0,95. "
            "Non si usano i picchi isolati, perché su istogrammi molto lisci p oscilla anche senza "
            "messaggio. I primi tratti con meno di 2000 valori vengono saltati; se l'immagine è troppo "
            "piccola il risultato è «dati insufficienti»."),
          img("fig_chi2.png", 14.5, "Figura 10 – Curve di probabilità per quattro casi sulla stessa copertina "
              "sintetica di tipo JPEG (messaggio pari al 50% della capacità)."),
          PageBreak(),
          h2("9.3 Risultati sperimentali"),
          P("Stima della porzione di immagine usata, prodotta dal software su due copertine sintetiche "
            "400×400 (una liscia, una ricompressa JPEG), con contenuti casuali di dimensione crescente:"),
          table(chi_table, [3.4, 3.0, 3.8, 3.0, 3.8]),
          Spacer(1, 6),
          P("Osservazioni:"),
          *B(["con l'immagine pulita la stima è sempre 0% (nessun falso positivo);",
              "la <b>sostituzione sequenziale</b> viene sempre rilevata, con una stima per eccesso "
              "(es. 74% per un messaggio al 50%): dopo la fine del messaggio p scende gradualmente;",
              "l'<b>LSB matching</b> non viene mai rilevato da questo test, perché non crea la simmetria fra coppie;",
              "le <b>posizioni casuali</b> diluiscono l'effetto su tutta l'immagine: il test le rileva solo "
              "quando il messaggio occupa quasi tutta la capacità;",
              "un messaggio molto breve (poche righe di testo, 0,02% della capacità) non è rilevabile."]),
          P("La cifratura non cambia questi risultati: il test osserva le statistiche dei valori dei pixel, "
            "non il contenuto. Cifrare protegge il <i>contenuto</i>, mentre l'<i>esistenza</i> del messaggio "
            "dipende dal metodo di inserimento.", "note"),
          h2("9.4 Statistiche LSB ed estrazione"),
          P("Per ogni canale il laboratorio mostra la percentuale di LSB a 1, lo squilibrio medio delle "
            "coppie |n(2k) − n(2k+1)| / (n(2k) + n(2k+1)) e il valore p del chi-quadro sull'intera immagine. "
            "Il visualizzatore mostra, sotto il cursore, i bit esatti dei tre canali del pixel."),
          PageBreak()]

# ---------------------------------------------------------------- 10 video
story += [h1("10. Sezione Video"),
          P("La sezione Video lavora sui filmati da cui di solito provengono le immagini da migliorare "
            "(videosorveglianza, videocamere). Il video è aperto in <b>sola lettura</b>: all'apertura se ne "
            "calcola lo SHA-256 e si <b>contano i fotogrammi realmente presenti</b>, perché il numero e la "
            "frequenza scritti nell'intestazione possono essere sbagliati (in un file DV di prova "
            "l'intestazione dichiara 170.667 fotogrammi, quelli reali sono 72). Se la frequenza dichiarata "
            "non è valida viene ricavata dagli istanti dei fotogrammi."),
          h2("10.1 Fotogramma esatto"),
          P("Con MPEG-2 e H.264 il salto diretto di OpenCV a un fotogramma può fermarsi su un fotogramma "
            "vicino. Per questo i fotogrammi vengono sempre "
            "<b>decodificati in sequenza</b>, con una cache: il numero mostrato è esatto. Andare avanti è "
            "veloce; tornare indietro oltre la cache rilegge il video dall'inizio."),
          h2("10.2 Filtri video, fotogrammi e provenienza"),
          *B(["<b>Catena video</b>: propria, applicata a ogni fotogramma, con anteprima sul fotogramma "
              "corrente; si usano gli stessi plug-in delle immagini (in evidenza quelli della categoria Video).",
              "<b>Salva fotogramma</b>: solo PNG o TIFF (senza perdita), originale o filtrato. Accanto viene "
              "scritto <font name='Mono'>&lt;nome&gt;.provenienza.json</font> con video, SHA-256 del video, "
              "numero e istante del fotogramma, filtri applicati e SHA-256 dell'immagine salvata.",
              "<b>Report</b>: aprendo il fotogramma nell'enhancement, il report riporta «Fotogramma n. … di …» "
              "e l'hash del video <b>solo se lo SHA-256 dell'immagine coincide</b> con quello registrato: "
              "un'immagine modificata dopo il salvataggio, o un file di provenienza copiato accanto a "
              "un'altra immagine, viene segnalato come origine non verificabile.",
              "<b>Esporta video</b>: MKV senza perdita (FFV1) oppure MP4 compresso. Il file viene scritto con "
              "un nome provvisorio e rinominato solo alla fine: se un filtro va in errore o si annulla non "
              "resta nessun file parziale. Accanto viene scritto un registro JSON (hash di ingresso e "
              "uscita, catena, note); l'audio non viene esportato. Né il fotogramma né il video possono "
              "essere salvati sopra il video originale."]),
          h2("10.3 Deinterlacciamento"),
          P("Nel video interlacciato (telecamere analogiche, molti DVR, TV SD) ogni fotogramma contiene "
            "due <b>semiquadri</b>, le righe pari e le dispari, ripresi a circa 1/50 s (PAL) o 1/60 s (NTSC) "
            "di distanza: se il soggetto si muove i bordi appaiono «a pettine». Il plug-in offre quattro metodi:"),
          table([["Metodo", "Cosa fa"],
                 ["Interpolazione", "Tiene un semiquadro; ogni riga dell'altro diventa la media della riga sopra "
                  "e di quella sotto"],
                 ["Adattivo", "Interpola solo dove c'è il pettine: una riga è segnalata se è più chiara (o più "
                  "scura) di <i>entrambe</i> le vicine, cioè (p − a)(p − b) &gt; soglia²; un bordo normale "
                  "(sfumatura monotona) non lo è. Altrove restano i pixel originali"],
                 ["Fusione", "Media verticale pesata 1-2-1: il pettine diventa un fantasma sfumato"],
                 ["Estrai il semiquadro", "Restituisce solo le righe di un semiquadro (metà altezza): solo pixel "
                  "originali di un unico istante, la scelta più prudente"]], [3.6, 13.4]),
          P("Il deinterlacciamento va messo come <b>primo passo</b> e lavora solo sull'intera immagine: in "
            "un'area che inizia su una riga dispari le righe pari e dispari si scambierebbero. Conviene "
            "provare entrambi i semiquadri, che mostrano il soggetto in due istanti diversi."),
          h2("10.4 Riduzione dei blocchi"),
          P("JPEG, MJPEG e MPEG comprimono a blocchi di 8×8 pixel (H.264/H.265 anche 4×4); con una "
            "compressione forte la luminosità salta ai confini e compare una griglia di quadretti. Il filtro "
            "agisce <b>solo sulle linee della griglia</b>: dove il salto è sotto la soglia (predefinita 0,08) e i due lati sono "
            "piatti lo sostituisce con una rampa di n pixel per lato (al massimo metà blocco), prima sui "
            "confini verticali e poi su quelli orizzontali. Un salto grande è un bordo vero e resta intatto."),
          *B(["<b>Griglia</b>: blocchi da 4, 8 o 16 px; posizione automatica (tra le possibili fasi si sceglie quella con la "
              "differenza media più alta fra colonne, o righe, vicine) oppure manuale; «Mostra le correzioni» "
              "segna in blu la griglia e in rosso i pixel modificati. L'effetto si vede bene con uno zoom del "
              "300–400%.",
              "<b>Uso</b>: come primo passo e solo sull'intera immagine, perché ritagli e ridimensionamenti "
              "spostano la griglia.",
              "<b>Limiti</b>: nasconde i quadretti ma non recupera i dettagli persi, e cancella le tracce utili "
              "all'analisi della doppia compressione JPEG."]),
          h2("10.5 Retinex"),
          P("Un'immagine si può vedere come prodotto fra la luce, che varia lentamente, e la riflettanza degli "
            "oggetti, che contiene i dettagli. La luce si stima con una sfocatura gaussiana e si toglie nel "
            "dominio dei logaritmi:"),
          code("R = media su σ di [ log(I + ε) - log(Gσ * I + ε) ]      σ = S/12, S/3, S      ε = 1/255"),
          *B(["<b>Uso</b>: riprese notturne con lampioni, controluce, interni con una finestra. Si può limitare a un'area: la luce si stima solo dentro il "
              "riquadro dell'area (con ellissi e poligoni entrano anche gli angoli del riquadro).",
              "<b>Scale</b>: tre nella versione multiscala (S è il parametro «Scala»), una sola (S) nella "
              "versione a scala singola; le sfocature grandi sono calcolate su una copia ridotta.",
              "<b>Normalizzazione</b>: fissa, <font name='Mono'>0,5 + 0,25·c·R</font> con c = contrasto, stabile da un "
              "fotogramma all'altro; oppure con i percentili dell'immagine, che in un video fanno sfarfallare "
              "la luminosità.",
              "<b>Colore</b>: sulla sola luminanza conserva le proporzioni fra R, G e B (nelle zone quasi nere "
              "i colori tendono al grigio); su ogni canale corregge anche una luce colorata.",
              "<b>Limiti</b>: cambia i rapporti di luminosità fra le zone (non va usato per valutare colori od ombre), "
              "nelle zone buie amplifica rumore e blocchi, che conviene ridurre prima, e può creare aloni vicino ai bordi molto contrastati."]),
          PageBreak()]

# ---------------------------------------------------------------- 11 test
tdesc = {
    "test_disk_roundtrip_all_options": "Inserimento → salvataggio PNG/BMP/TIFF su percorso con «à» → rilettura → estrazione, per tutte le combinazioni di opzioni",
    "test_wrong_password_and_clean_image": "Password errata, password mancante e immagine pulita danno un errore chiaro",
    "test_capacity_and_lossy_refused": "Capacità esatta accettata, un byte in più rifiutato; salvataggio JPEG rifiutato",
    "test_jpeg_destroys_message": "La ricompressione JPEG distrugge il messaggio (rilevato come assente)",
    "test_password_order_is_reproducible": "La permutazione dipende solo dalla password ed è fissata a valori noti",
    "test_chi_square_behaviour": "Su copertine realistiche: pulita = 0, sequenziale rilevata, matching non rilevato",
    "test_short_and_small_cases": "Messaggio corto non rilevabile; immagine piccola gestita; «dati insufficienti»",
    "test_bit_plane": "Correttezza dei piani di bit",
    "test_no_load_errors": "Tutti i filtri e plug-in si caricano senza errori",
    "test_every_filter_defaults_and_extremes": "Ogni filtro con parametri predefiniti e agli estremi produce un'immagine valida",
    "test_identity_defaults": "Regolazioni con valori neutri lasciano l'immagine invariata",
    "test_translate_integer_shift": "Traslazione intera esatta",
    "test_wiener_restores_motion_blur": "Il deblur di Wiener riduce l'errore rispetto all'immagine mossa",
    "test_perspective_rectifies_quad": "La prospettiva riporta un quadrilatero a rettangolo con le proporzioni date",
    "test_roundtrip_and_reproducibility": "Progetto salvato e ricaricato produce un risultato identico",
    "test_gray_levels": "La scala di grigi usa al più N livelli equispaziati; 256 = nessuna riduzione",
    "test_wheel_all_systems": "Rotella del mouse interpretata allo stesso modo su Windows, macOS e Linux",
    "test_shortcuts_and_fonts": "Scorciatoie Ctrl/Cmd e font di sistema scelti in base al sistema operativo",
    "test_bind_shortcut_mac_also_ctrl": "Su macOS le scorciatoie rispondono sia a Cmd sia a Ctrl",
    "test_open_path_per_system": "Report e cartelle aperti col comando giusto (startfile, open, xdg-open)",
    "test_unchanged_file_is_verified": "Report con originale invariato: integrità verificata, file non toccato",
    "test_modified_file_is_reported": "Un solo byte cambiato nell'originale viene segnalato nel report",
    "test_missing_file_is_reported": "Originale spostato o cancellato: avviso nel report",
    "test_save_over_original_is_refused": "Salvataggi sopra l'originale rifiutati (anche con maiuscole diverse)",
    "test_cli_refuses_output_equal_to_input": "Riga di comando con uscita = ingresso: errore, originale intatto",
    "test_spectrum_shows_peak_and_phase": "Righe periodiche: i due picchi simmetrici compaiono nello spettro",
    "test_low_pass_removes_stripes_high_pass_keeps_them": "Il passa-basso elimina il disturbo periodico, il passa-alto lo conserva",
    "test_profiles_and_band": "Profili ideale/gaussiano/Butterworth; banda nulla = immagine invariata",
    "test_manual_notch": "Un clic sul picco elimina il disturbo e il simmetrico, il contenuto resta",
    "test_auto_notch_still_works": "Il notch automatico trova e rimuove il picco",
    "test_categories_numbered_and_ordered": "Categorie numerate senza ripetizioni e ordinate per numero (10 dopo 9)",
    "test_whole_image_filters": "Filtri geometrici, deinterlacciamento e blocchi solo sull'intera immagine; area ignorata",
    "test_flip_resize_crop_do_what_they_say": "Rifletti, ridimensiona e ritaglio producono il risultato atteso",
    "test_cache_and_disable": "Cache e passi disattivati",
    "test_region_limits_effect": "L'area limita l'effetto; inversione; ellisse/poligono; salvataggio",
    "test_region_rejects_geometry_change": "Un filtro che cambia dimensioni non viene applicato a un'area",
    "test_missing_filter_is_kept": "Un filtro mancante resta nel progetto e viene segnalato",
    "test_broken_plugin_does_not_crash": "Plug-in difettoso o con id duplicato non blocca il programma",
    "test_io_unicode_path_and_report": "Percorsi con caratteri accentati e generazione del report",
    "test_info": "Informazioni del video: fotogrammi contati, risoluzione, SHA-256",
    "test_exact_frames_in_any_order": "Il fotogramma n è esatto in qualunque ordine di accesso",
    "test_iter_frames": "Lettura sequenziale di tutti i fotogrammi",
    "test_fps_fallback_and_time_format": "Frequenza non valida ricavata dagli istanti; formato del tempo",
    "test_unreadable_file": "Un file non video dà un errore chiaro",
    "test_export_lossless_applies_filter_to_every_frame": "Esportazione FFV1: il filtro è applicato a ogni fotogramma senza perdita",
    "test_export_mp4_and_field_extraction": "Esportazione MP4 ed estrazione del semiquadro (metà altezza)",
    "test_export_never_overwrites_original": "L'esportazione rifiuta di scrivere sopra il video originale",
    "test_failing_filter_or_cancel_leaves_no_file": "Filtro in errore o annullamento: nessun file parziale",
    "test_saved_frame_carries_provenance_into_report": "Il fotogramma salvato porta la provenienza nel report",
    "test_filtered_frame_and_tampering": "Fotogramma modificato dopo il salvataggio: provenienza non verificabile",
    "test_frame_formats_and_protection": "Fotogramma in JPG rifiutato; rifiutato anche il salvataggio sopra un file protetto",
    "test_loaded_and_whole_image": "Deinterlacciamento e riduzione dei blocchi: caricati, solo intera immagine",
    "test_interpolation_keeps_one_field": "L'interpolazione conserva il semiquadro scelto e ricostruisce l'altro",
    "test_odd_field": "Funziona anche mantenendo il semiquadro dispari",
    "test_adaptive_touches_only_the_comb": "Il metodo adattivo corregge solo le zone a pettine",
    "test_adaptive_ignores_normal_edges": "Un bordo normale non viene scambiato per pettine",
    "test_mask_view": "Vista delle zone corrette",
    "test_blend": "Fusione 1-2-1 dei semiquadri",
    "test_extract_field": "Estrazione del semiquadro: righe originali, metà altezza",
    "test_tiny_images": "Immagini minuscole gestite (deinterlacciamento, blocchi)",
    "test_reduces_block_steps": "La griglia si attenua; il centro dei blocchi resta originale",
    "test_flat_image_unchanged": "Un'immagine uniforme resta invariata",
    "test_real_edge_kept": "Un bordo netto sulla griglia non viene toccato",
    "test_textured_side_kept": "Un lato con dettagli non viene toccato",
    "test_automatic_grid_follows_shift": "La griglia spostata viene trovata da sola; con quella sbagliata i confini non si correggono",
    "test_real_jpeg": "Su un JPEG a qualità 10 i salti calano e l'errore non aumenta",
    "test_strength_zero_and_block_sizes": "Intensità 0 = invariata; tutte le dimensioni di blocco",
    "test_show_corrections": "Vista delle correzioni: confini in rosso, interno grigio",
    "test_loaded": "Retinex si carica senza errori e si può limitare a un'area",
    "test_evens_out_the_light": "Retinex uniforma la luce e raddoppia almeno il contrasto locale nelle zone buie",
    "test_luminance_mode_keeps_hue": "In una zona illuminata la tinta si conserva",
    "test_amount_zero_is_identity": "Intensità 0 = immagine invariata",
    "test_fixed_norm_ignores_far_pixels": "Con la scala fissa un dettaglio lontano non cambia il resto; con i percentili sì",
    "test_uniform_and_black_images": "Immagini uniformi e nere: risultato uniforme, nessun valore non valido",
    "test_large_scale_on_small_image": "Scala molto più grande dell'immagine",
    "test_area_and_video_chain": "Area ignorata per i blocchi e mantenuta per Retinex, nella stessa catena",
    "test_textured_side_kept_any_width": "Lato con dettagli intatto anche con 1 pixel per lato",
    "test_area_ignores_outside_pixels": "Retinex su un'area: i pixel fuori dall'area non cambiano il risultato",
    "test_project_area_is_ignored": "Area in un progetto ignorata per il deinterlacciamento",
    "test_success_and_disabled": "Passi applicati e disattivati distinti nel report",
    "test_failed_step": "Un filtro in errore risulta «NON APPLICATO», con il motivo",
    "test_failed_step_from_cache": "L'errore resta anche se il passo è riletto dalla cache",
    "test_missing_filter": "Un plug-in mancante risulta «NON APPLICATO»",
    "test_geometry_on_area_is_not_applied": "Filtro geometrico su un'area: «NON APPLICATO»",
    "test_outcome_unknown_is_never_reported_as_applied": "Senza un esito certo il report non scrive «applicato»",
    "test_results_are_those_of_that_run": "Un'altra elaborazione non cambia gli esiti del report",
    "test_surroundings_do_not_matter": "Il contorno dell'area non influenza le statistiche",
    "test_sobel_surroundings_do_not_matter": "Il contorno dell'area non cambia la normalizzazione di Sobel",
    "test_sobel_image_sides_count": "Sobel: i lati dell'immagine non sono un bordo dell'area",
    "test_clahe_rectangle": "CLAHE su un rettangolo non dipende dal contorno",
    "test_same_as_cropping": "Su un'area: stesso risultato del ritaglio elaborato da solo",
    "test_inverted_area_ignores_the_inside": "Con inverti contano solo i pixel fuori dalla forma",
    "test_feather_and_tiny_areas": "Aree di un pixel, ai bordi e con sfumatura",
    "test_neighbourhood_filters_keep_context": "I filtri di vicinato vedono ancora i pixel intorno",
    "test_whole_image_result_unchanged": "Stretching sull'intera immagine: risultato invariato",
    "test_no_target_is_centred": "Tour: riquadro centrato quando non indica una parte della finestra",
    "test_beside_the_target_and_never_on_it": "Tour: riquadro accanto alla parte evidenziata, mai sopra",
    "test_prefers_the_right_side": "Tour: il riquadro va preferibilmente a destra",
    "test_huge_target_gets_box_inside": "Tour: per una scheda intera il riquadro sta dentro la finestra",
    "test_small_window": "Tour: il riquadro resta nella finestra anche se piccola",
    "test_roundtrip_missing_and_corrupt": "Impostazioni: file mancante o danneggiato = nessuna impostazione",
    "test_unwritable_is_ignored": "Impostazioni non scrivibili: errore ignorato",
    "test_config_dir_per_system": "Cartella delle impostazioni giusta su Windows, macOS e Linux",
    "test_every_step_fits_the_window": "Ogni passo del tour è visibile e non copre la parte indicata (due dimensioni)",
    "test_navigation_and_nothing_else_changes": "Avanti/Indietro/Fine; catena e storia invariate, scheda di partenza ripristinata",
    "test_escape_closes": "Esc chiude il tour",
    "test_first_start_only_once": "Il tour parte al primo avvio e non ricompare",
    "test_steps_texts": "Otto passi, tutti con titolo e testo breve",
}
trows = [["Test", "Cosa verifica"]]
for t in tests:
    name = t.id().split(".")[-1]
    trows.append([name, tdesc.get(name, "")])
story += [h1("11. Test e validazione"),
          P(f"Il progetto comprende {len(tests)} test automatici (libreria <i>unittest</i>), eseguibili con "
            "<font name='Mono'>python -m unittest discover tests</font>. I test della steganografia lavorano "
            "sempre su <b>file reali</b> salvati e riletti da disco, non su copie in memoria, e il rilevatore "
            "è validato su copertine con istogramma realistico: il rumore uniforme ha già coppie equalizzate "
            "e darebbe un falso positivo."),
          table(trows, [7.0, 10.0], mono_cols=(0,)),
          Spacer(1, 8),
          KeepTogether([h1("12. Limiti e sviluppi futuri"),
          *B(["Video: i filtri lavorano su un fotogramma alla volta; mancano media di più fotogrammi e "
              "stabilizzazione, e l'audio non viene esportato.",
              "I parametri del deblur vanno stimati a mano; si potrebbero stimare dallo spettro FFT.",
              "Misure su un piano a partire dalla trasformazione proiettiva.",
              "Cifratura del laboratorio da sostituire con un cifrario autenticato con sale/nonce casuali.",
              "Steganalisi più potente (RS analysis, sample pair analysis) per stimare anche l'LSB matching."])]),
]


# ------------------------------------------------------------- build
class Doc(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        toc_entry = getattr(flowable, "_toc", None)
        if toc_entry:
            level, text = toc_entry
            self.notify("TOCEntry", (level, text, self.page))


def on_page(canvas, doc):
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setFont("UI", 8)
    canvas.setFillColor(colors.HexColor("#7b8794"))
    canvas.drawString(2 * cm, 1.2 * cm, "EIP – Enjoying Image Processing – documentazione tecnica")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"pagina {doc.page}")
    canvas.setStrokeColor(GRID)
    canvas.line(2 * cm, 1.55 * cm, A4[0] - 2 * cm, 1.55 * cm)
    canvas.restoreState()


doc = Doc(str(OUTPUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
          bottomMargin=2 * cm, title="EIP – Enjoying Image Processing – Documentazione tecnica",
          subject="Image enhancement forense e laboratorio di steganografia", author="",
          creator="EIP", producer="EIP")
doc.multiBuild(story, onFirstPage=on_page, onLaterPages=on_page)
print("PDF:", OUTPUT)
