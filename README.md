<p align="center"><img src="logo/logo_wordmark.png" alt="EIP – Enjoying Image Processing" width="420"></p>

# EIP – Enjoying Image Processing

## Overview (English)

**EIP** is a small, open-source **forensic image and video enhancement** tool written in Python
(NumPy, OpenCV, Tkinter). It is built around a **non-destructive, reproducible** workflow: the
original evidence is never modified, every operation is a step in a filter chain, and every result
can be traced back to the exact input, parameters and code that produced it.

**Main features**

- **Restoration and enhancement**: Wiener deconvolution for motion and defocus blur, FFT spectrum
  and frequency-domain filtering (Gaussian/Butterworth, manual and automatic notch), CLAHE,
  non-local means, unsharp masking, Canny/Sobel edges, Error Level Analysis.
- **Geometry**: projective rectification from 4 clicked points, with real-world proportions
  (e.g. licence plates), plus sub-pixel translation, rotation, cropping and resizing.
- **Video**: frame-accurate decoding, adaptive deinterlacing, compression block-artefact reduction,
  multiscale Retinex; lossless FFV1 export with a provenance log for every saved frame.
- **Steganography lab**: LSB replacement and LSB matching, and the Westfeld–Pfitzmann chi-square
  attack with payload estimation.
- **Integrity and reporting**: SHA-256 of the evidence, the outputs and the source code of every
  filter used; projects saved as JSON and re-applicable from the command line; self-contained
  HTML reports.
- **Plug-in architecture**: each filter is a Python class in its own file, loaded at runtime, with
  its GUI controls generated automatically. Any step can be restricted to a drawn region.

```powershell
pip install -r requirements.txt
python main.py
python -m unittest discover tests   # run the test suite
```

<p align="center"><img src="docs/assets/screen_enhancement.png" alt="EIP main window" width="720"></p>

*The user interface and the rest of this README are in Italian.*

---

Software minimale e open source di **image enhancement per la digital forensics**,
ispirato (in piccolo) a prodotti commerciali come Amped FIVE. Ha un'architettura
a **plug-in**: ogni filtro è una classe Python in un file, caricata automaticamente.

## Installazione e avvio

```powershell
pip install -r requirements.txt
python main.py
```

Requisiti: Python 3.10+, NumPy, OpenCV, Pillow (Tkinter è già incluso in Python). `tkinterdnd2` è facoltativo e serve solo per trascinare i file nella finestra.

**Windows, macOS e Linux.** Il programma funziona sui tre sistemi; le differenze sono gestite in
`gui/sistema.py`:

| | Windows / Linux | macOS |
|---|---|---|
| Scorciatoie | Ctrl+O, Ctrl+Z… | ⌘O, ⌘Z… (funziona anche Ctrl) |
| Spostare la vista | tasto destro o centrale | clic destro (due dita) o centrale |
| Font | Segoe UI / DejaVu Sans | Helvetica Neue |

Su Linux, se manca Tkinter: `sudo apt install python3-tk` (Debian/Ubuntu) o `sudo dnf install python3-tkinter` (Fedora).
Report e cartella dei plug-in si aprono con il programma predefinito del sistema.

## Funzionalità

| Funzione | Cosa fa |
|---|---|
| **Elaborazione non distruttiva** | L'originale non viene mai modificato: i filtri formano una *catena* ricalcolata ogni volta. Si possono riordinare, disattivare, rimuovere passi. Cache dei risultati intermedi. |
| **Integrità** | SHA-256 del file originale al caricamento, dell'immagine esportata e del codice dei filtri usati. File aperti in sola lettura; orientamento EXIF ignorato (si vedono i pixel come sono memorizzati). **Nessun salvataggio può sovrascrivere il file originale** (esportazione, report, progetto, laboratorio, riga di comando). |
| **Ripetibilità** | La catena si salva in un progetto JSON (con hash dell'originale) e si può riapplicare anche da riga di comando. |
| **Report** | Report HTML autonomo: reperto, hash, **verifica di integrità** (lo SHA-256 dell'originale viene ricalcolato al momento del report e confrontato con quello dell'apertura; se il file è cambiato o non c'è più compare un avviso in rosso), ogni passo con i suoi parametri, versione ed **esito reale** (un filtro andato in errore o mancante risulta «NON APPLICATO» con il motivo), software usato, anteprime prima/dopo. |
| **Apertura** | Da menu (Ctrl+O) o **trascinando** un'immagine (o un progetto `.json`) sulla finestra; un video trascinato si apre nella sezione Video. Una nuova immagine è un nuovo lavoro (la catena riparte vuota); se c'è lavoro **non salvato** il programma chiede prima se salvare il progetto, scartare o annullare. Lo stesso vale per l'apertura di un progetto, per la chiusura della finestra e, nel laboratorio, per un'immagine stego non ancora salvata. |
| **Descrizioni** | Pulsante **ℹ Descrizione** (o F1), oppure **tasto destro** su un filtro della libreria o della catena: spiega come funziona il filtro selezionato, quando usarlo, a cosa fare attenzione e quali parametri sono applicati all'immagine. |
| **Filtri su un'area** | Ogni passo può essere limitato a un **rettangolo, un'ellisse o un poligono** disegnati sull'immagine, con bordo sfumato e opzione *inverti* (applica fuori dall'area). I filtri statistici (stretching, equalizzazione, gray world, Sobel) calcolano le statistiche solo sui pixel dell'area scelta, senza il bordo sfumato (Sobel esclude anche i pixel il cui kernel esce dall'area); CLAHE, che lavora per zone, usa il riquadro che la contiene (bordo sfumato compreso). L'area è salvata nel progetto e descritta nel report. |
| **Istogramma** | Sotto l'immagine (tasto **H** per mostrarlo/nasconderlo): luminanza o canali RGB, scala lineare o logaritmica, confronto con l'originale (contorno giallo), limitabile all'area del passo selezionato. Statistiche: min/max, media, deviazione standard, mediana, livelli usati, % di pixel saturati a nero/bianco; passando il mouse si legge il conteggio di ogni livello. |
| **Annulla / Ripeti** | **Ctrl+Z** / **Ctrl+Y** (anche dal menu *Modifica*): annullano qualsiasi modifica alla catena (aggiunta, rimozione, ordine, attivazione, parametri, aree). Le regolazioni continue di un cursore contano come un solo passo. |
| **Tour guidato** | Al primo avvio un breve tour evidenzia le parti della finestra (immagine, libreria, catena, parametri, area, salvataggio, Video, laboratorio) e spiega le basi; si chiude con *Salta il tour* o Esc e si può rivedere da **? › Tour guidato**. Il tour non modifica nulla. Il fatto che sia già stato visto è salvato in `impostazioni.json` nella cartella dell'utente (`%APPDATA%\EIP` su Windows, `~/Library/Application Support/EIP` su macOS, `~/.config/EIP` su Linux): cancellando il file il tour ricompare. |
| **Visualizzazione** | Zoom con la rotella fino a 6400% (interpolazione *nearest* oltre il 100%: si vedono i pixel reali), pan trascinando, valore RGB sotto il cursore, confronto con l'originale tenendo premuto **Spazio**. |

### Filtri inclusi

| Categoria | Filtri |
|---|---|
| Regolazioni | Luminosità/Contrasto, Gamma, Livelli, Negativo, Estrai canale / Scala di grigi (R/G/B, H/S/V, L\*a\*b\*; da 2 a 256 livelli di grigio), Bilanciamento colore |
| Istogramma | Stretching automatico, Equalizzazione, CLAHE |
| Riduzione rumore | Gaussiana, Mediana, Bilaterale, Non-Local Means |
| Nitidezza | Unsharp mask, Laplaciano |
| Deblur | Deconvoluzione di Wiener per mosso (lunghezza + angolo) e per fuori fuoco (raggio) |
| Bordi | Sobel, Canny |
| Geometria | Traslazione (anche sub-pixel), Rotazione, Rifletti, Ridimensiona, Ritaglio, **Trasformazione proiettiva** (4 punti cliccati sull'immagine, proporzioni automatiche o da misure reali, uscita solo area o immagine intera) |
| Analisi *(plug-in)* | Error Level Analysis |
| Video *(plug-in)* | Deinterlacciamento dei fotogrammi: interpolazione, adattivo (corregge solo dove c'è il pettine, con mappa delle zone corrette), fusione dei semiquadri, estrazione del semiquadro (solo pixel originali, metà altezza); **Riduzione dei blocchi** di compressione (griglia 4/8/16 px trovata da sola o impostata a mano, con mappa delle correzioni); **Retinex** multiscala per scene buie o con luce non uniforme |
| Frequenza (Fourier) *(plug-in)* | Spettro FFT (modulo log o fase, finestra di Hann), Filtro in frequenza (passa-basso / passa-alto / passa-banda / elimina-banda; profilo ideale, gaussiano o Butterworth; vista della funzione di trasferimento), Notch manuale (si cliccano i picchi sullo spettro), Notch automatico |

## Scrivere un plug-in

1. Copiare `plugins/_template.py` in `plugins/mio_filtro.py` (i file che iniziano con `_` sono ignorati).
2. Modificare la classe:

```python
from core import Filter, Param, luminance
import numpy as np

class Threshold(Filter):
    id = "threshold_example"            # univoco, finisce nei progetti
    name = "Soglia"
    category = "11. I miei filtri"
    description = "Binarizza la luminanza."
    params = [Param.float("level", "Soglia", 0.0, 1.0, 0.5)]

    def apply(self, img, level):          # img: float32 (H, W, 3) in [0, 1]
        return (luminance(img) > level).astype(np.float32)
```

3. Nel programma: **Plug-in → Ricarica plug-in** (F5). La GUI genera da sola i
   controlli per i parametri (`Param.int`, `Param.float`, `Param.bool`, `Param.choice`).

Facoltativi: `info` (descrizione estesa per il pulsante ℹ) e `point_params = [("x1", "y1"), …]` per far scegliere dei punti cliccando sull'immagine (come fa la trasformazione proiettiva). Ogni plug-in può essere limitato a un'area senza scrivere codice aggiuntivo; se calcola statistiche, con `area_stats = "mask"` il suo `apply` riceve anche `area` (maschera booleana dell'area, o `None`), oppure con `area_stats = "box"` riceve solo il riquadro dell'area.

Scelte di progetto sul sistema di plug-in:

* un plug-in che va in errore all'import **non blocca** il programma (errore mostrato in *Plug-in → Errori di caricamento*);
* un plug-in **non può sostituire** un filtro esistente con lo stesso `id` (altrimenti un report potrebbe descrivere un filtro diverso da quello eseguito);
* l'hash del file sorgente di ogni filtro usato finisce nel report;
* l'output di `apply` viene sempre normalizzato (shape, tipo, clip a [0,1]), così chi scrive un plug-in può restituire anche `uint8` o immagini in scala di grigi.

## Come usare aree e prospettiva

**Filtro su un'area:** seleziona il passo nella catena → nel riquadro *Area di applicazione*
scegli ▭ / ◯ / ⬠ e disegna sull'immagine (poligono: clic sui vertici, **Backspace** o
**Ctrl+Z** tolgono l'ultimo vertice, doppio clic o Invio per chiudere, Esc annulla). Durante il disegno la vista mostra l'immagine *in ingresso* a quel
passo. "Tutta" rimuove l'area. Il tasto destro sposta sempre la vista.

**Trasformazione proiettiva:** aggiungi il filtro → *📐 Scegli i punti sull'immagine* →
*Azzera* → clicca i 4 angoli dell'oggetto (l'ordine viene sistemato da solo) → trascina i
punti per rifinire → *✔ Fine selezione punti*. Per una targa italiana usa *Misure reali* 52 × 11.

## Sezione Video

Seconda scheda della finestra. Il video è aperto in **sola lettura** e non viene mai modificato.

* **Apertura**: *Apri video…*, *File > Apri video…* o trascinando il file (MP4, MOV, AVI, MKV, MPG,
  VOB, TS/MTS, MOD/TOD, DV…). All'apertura il programma conta i fotogrammi realmente presenti e calcola
  lo SHA-256 del file: il numero di fotogrammi e la frequenza scritti nell'intestazione possono essere
  sbagliati (es. nei file DV) e vengono segnalati nella barra di stato. Se la frequenza dichiarata non
  è valida viene calcolata dagli istanti dei fotogrammi.
* **ℹ Dettagli**: percorso, SHA-256 e dimensione del file, risoluzione, codec, fotogrammi contati e
  dichiarati, frequenza (e da dove viene), durata. Lo SHA-256 serve a confrontare il file con quello
  acquisito.
* **Fotogramma esatto**: i fotogrammi sono sempre decodificati in sequenza, quindi il numero mostrato è
  esatto anche con MPEG-2 e H.264 (il salto diretto di OpenCV può fermarsi su un fotogramma vicino).
  Si scorre con il cursore, i pulsanti, *Vai a* o i tasti ← / → (Maiusc = 10 fotogrammi), Inizio, Fine.
  Andare avanti è veloce; tornare indietro oltre la cache rilegge il video dall'inizio.
* **Visualizzazione**: zoom con la rotella (*100%* e *Adatta* nella barra), come nell'enhancement.
  *Mostra originale (senza filtri)* fa vedere il fotogramma così com'è nel file, per confrontarlo
  con il risultato della catena.
* **Filtri video**: catena propria, applicata a ogni fotogramma, con anteprima sul fotogramma corrente.
  Compaiono i filtri la cui categoria contiene «Video» (deinterlacciamento, riduzione dei blocchi,
  Retinex); con *Mostra tutti i filtri* si può usare qualunque filtro. I passi si riordinano (▲ / ▼), si attivano o disattivano
  (*On/Off*) e si tolgono (*Rimuovi* o Canc); *ℹ Descrizione del filtro* spiega il filtro selezionato.
* **Salva fotogramma**: PNG o TIFF (solo formati senza perdita), originale o con i filtri video, e
  accanto il file `<nome>.provenienza.json` (video e suo SHA-256, numero e istante del fotogramma,
  filtri applicati con i parametri). Con *poi apri nell'enhancement* il fotogramma passa subito alla
  prima scheda; il **report** riporta la provenienza («Fotogramma n. … di …», SHA-256 del video,
  filtri video), ma solo se lo SHA-256 dell'immagine coincide con quello registrato: se l'immagine
  è stata modificata dopo il salvataggio, o il file di provenienza è stato copiato accanto a un'altra
  immagine, il report lo segnala come non verificabile.
* **Esporta video**: MKV **senza perdita** (FFV1, predefinito; file grandi, si apre con VLC) oppure MP4
  compresso (MPEG-4, con perdita). Il file viene scritto con un nome provvisorio (`<nome>.parziale.mkv`)
  e rinominato solo alla fine: se un filtro va in errore l'esportazione si ferma e con **Annulla** non
  resta nessun file. Accanto al video viene scritto `<nome>.registro.json` (hash di ingresso e uscita,
  catena, parametri, note). L'audio non viene esportato.

### Deinterlacciamento (plug-in `plugins/deinterlacciamento.py`)

Nei video interlacciati (telecamere analogiche, molti DVR di videosorveglianza, TV SD) ogni
fotogramma contiene due **semiquadri** ripresi in istanti diversi (circa 1/50 s in PAL, 1/60 s in
NTSC): le righe pari e quelle dispari. Se il soggetto si muove i bordi appaiono «a pettine».

| Metodo | Cosa fa | Quando |
|---|---|---|
| Interpolazione | tiene un semiquadro e ricostruisce l'altro come media della riga sopra e di quella sotto | pettine diffuso su tutta l'immagine |
| Adattivo | interpola solo dove riconosce il pettine (soglia regolabile); altrove lascia i pixel originali. *Mostra le zone corrette* le colora di rosso | scene in gran parte ferme: tiene la piena risoluzione verticale dove non c'è movimento |
| Fusione dei semiquadri | media verticale pesata 1-2-1: il pettine diventa un «fantasma» sfumato | quando non si vuole scartare nessuna riga |
| Estrai il semiquadro | restituisce solo le righe di un semiquadro (metà altezza) | la scelta più prudente: solo pixel originali di un unico istante |

* Va messo come **primo passo**, prima di ridimensionare, ruotare o raddrizzare; lavora sempre
  sull'intera immagine (la parità delle righe conta, quindi niente aree).
* Conviene provare **entrambi i semiquadri**: mostrano il soggetto in due istanti e uno può essere
  più nitido dell'altro. Quale semiquadro viene ripreso per primo dipende dalla sorgente (di solito
  il superiore/pari per l'NTSC e l'inferiore/dispari per il DV PAL).
* L'interpolazione inventa metà delle righe; il metodo adattivo può scambiare per pettine righe sottili
  orizzontali vere. Se il video è stato ridimensionato o ricompresso dopo la ripresa le righe dei due
  semiquadri possono essere già mescolate e il filtro funziona male.

### Riduzione dei blocchi (plug-in `plugins/riduzione_blocchi.py`)

JPEG, MJPEG, MPEG-1/2/4 comprimono a blocchi di 8×8 pixel (H.264/H.265 anche 4×4): con una
compressione forte ai confini dei blocchi la luminosità salta e si vede una griglia di quadretti.

* Il filtro guarda **solo le linee della griglia**: dove entrambi i lati sono piatti e il salto è sotto la
  *Soglia dei bordi veri*, lo sostituisce con una rampa di pochi pixel per lato (prima i confini
  verticali, poi quelli orizzontali, come H.264). Bordi netti e zone con dettagli restano intatti.
* La griglia si trova da sola (la fase con i salti medi più forti) o si sposta a mano. Con *Mostra le
  correzioni* i pixel modificati sono rossi e la griglia usata blu: se il blu non cade sui quadretti,
  la griglia è sbagliata.
* Va messo come **primo passo** e lavora sempre sull'intera immagine (un ritaglio sposterebbe la
  griglia); prima di aumentare la nitidezza, che renderebbe i quadretti più evidenti.
* Nasconde i quadretti ma **non recupera** i dettagli persi dentro i blocchi. Cancella le tracce della
  griglia, quindi non va usato prima di un'analisi della doppia compressione JPEG.

### Retinex (plug-in `plugins/retinex.py`)

Un'immagine è il prodotto fra la luce che illumina la scena (cambia lentamente) e gli oggetti (i
dettagli). Retinex stima la luce con una forte sfocatura e la toglie nel dominio dei logaritmi; la
versione multiscala (MSR) usa tre sfocature, da *Scala*/12 a *Scala*.

* Utile per riprese notturne con lampioni o fari, controluce, interni con una finestra.
* *Applica a*: **Luminanza** conserva le proporzioni fra i colori (nelle zone quasi nere tendono al
  grigio); **Ogni canale** corregge anche una luce colorata (es. lampioni al sodio), ma cambia i colori.
* *Normalizzazione*: **Fissa** (predefinita) usa sempre la stessa scala ed è stabile in un video
  esportato; **Percentili** dà più contrasto su una singola immagine, ma nei video fa sfarfallare la
  luminosità perché ogni fotogramma ha una scala diversa.
* Cambia volutamente i rapporti di luminosità fra le zone (non usarlo per valutare colori, ombre o
  l'ora del giorno) e nelle zone quasi nere amplifica rumore e blocchi: conviene ridurli prima.
* Si può limitare a un'area: la luce viene stimata solo dentro il riquadro dell'area (con ellissi e
  poligoni entrano anche gli angoli del riquadro, come per CLAHE).

**Video di prova.** Le prove sono state fatte con due file pubblici di FFmpeg
(<https://samples.ffmpeg.org/>), che **non sono nel repository** perché vi compaiono persone:

| | `jvc_ntsc.mod` | `dv_pal.dv` |
|---|---|---|
| Origine | videocamera JVC (MPEG-2) | videocamera DV |
| Risoluzione | 720 × 480 | 720 × 576 |
| Fotogrammi contati / dichiarati | 495 / 496 | 72 / 170667 (valore errato) |
| Fotogrammi al secondo | 29,97 | 25 (calcolati) |
| Primo semiquadro | pari (superiore) | dispari (inferiore) |

Con il file DV FFmpeg può scrivere nel terminale «AC EOB marker is absent»: il file contiene piccoli
errori di flusso che il decodificatore nasconde; il video si apre comunque.

## Laboratorio di steganalisi e steganografia

Terza sezione della finestra (scheda in alto). Lavora sui pixel a 8 bit letti direttamente
dal file, separata dalla catena di enhancement, e **non modifica mai il file aperto**.

**① Steganografia (inserimento)**: nasconde un testo o un file nei bit meno significativi (LSB).
* 1 o 2 bit per canale; capacità mostrata in tempo reale (es. 800x600 → ~180 KB con 1 bit).
* Metodo *Sostituzione LSB* (classico) o *LSB matching* (±1, più difficile da rilevare).
* Posizioni sequenziali o **casuali derivate dalla password**; cifratura facoltativa.
* Intestazione con identificativo, lunghezza e **CRC32**: in estrazione un'immagine pulita
  o una password errata danno un messaggio chiaro, mai dati casuali.
* Mappa delle modifiche, PSNR, pixel cambiati. Il salvataggio è consentito solo in PNG/BMP/TIFF
  (JPEG/WebP distruggerebbero il messaggio).

**② Steganalisi ed estrazione**
* **Piani di bit** (0–7, per canale o a colori); passando il mouse si leggono i bit del pixel.
* **Attacco chi-quadro** di Westfeld-Pfitzmann con grafico: la probabilità che le coppie (2k, 2k+1)
  siano state equalizzate su porzioni crescenti dell'immagine. Il verdetto si basa sul *plateau*
  iniziale (non sui picchi isolati) e stima la porzione usata (per eccesso).
* Statistiche LSB per canale; **estrazione** con riconoscimento automatico delle opzioni.

Limiti (osservati nelle prove): l'attacco rileva la sostituzione sequenziale se il messaggio
occupa almeno qualche % della capacità (**un breve testo non è rilevabile**), **non** rileva l'LSB
matching e rileva le posizioni casuali in modo affidabile solo a capacità quasi piena; su
immagini molto piccole segnala "dati insufficienti"; su immagini con istogramma
molto liscio può dare picchi alti anche senza messaggio. La cifratura è didattica
(keystream SHA-256, chiave PBKDF2), non un cifrario autenticato.

Immagini di prova in `esempi/`: `lab_stego_testo_password.png` (password `segreta`),
`lab_stego_file_sequenziale.png` (file nascosto in chiaro, rilevabile col chi-quadro),
`lab_copertina.png` (pulita).

## Riga di comando

```powershell
python main.py --list
```

```powershell
python main.py --apply progetto.eip.json -i reperto.png -o elaborata.png --report report.html
```

## Struttura

```
main.py              avvio GUI / CLI
core/filter_base.py  API dei filtri (Filter, Param, helper)
core/registry.py     caricamento dinamico di filters/ e plugins/
core/pipeline.py     catena non distruttiva, cache, salvataggio JSON
core/imageio.py      I/O immagini, hash SHA-256, report HTML
core/region.py       aree di applicazione dei filtri
core/stego.py        steganografia LSB e steganalisi (senza interfaccia, testato)
core/video.py        lettura dei video, fotogrammi con provenienza, esportazione (senza interfaccia, testato)
gui/                 interfaccia Tkinter (app.py, viewer.py, histogram.py, stegolab.py, videolab.py,
                     paramform.py = controlli dei parametri, sistema.py = differenze Windows/macOS/Linux,
                     tour.py = tour guidato, impostazioni.py = impostazioni dell'utente)
esempi/              immagini di prova
logo/                logo (SVG, PNG, ICO) e script che lo genera: python logo/genera_logo.py
filters/             filtri built-in (caricati con lo stesso meccanismo dei plug-in)
plugins/             plug-in esterni + _template.py
tests/               test automatici:  python -m unittest discover tests
```

## Limiti noti / sviluppi futuri

* Video: i filtri lavorano su un fotogramma alla volta (niente media o stabilizzazione fra fotogrammi,
  niente separazione dei semiquadri in fotogrammi distinti); l'audio non viene esportato.
* Misure su un piano (lunghezze reali) a partire dalla trasformazione proiettiva.
* I filtri geometrici (traslazione, rotazione, rifletti, ridimensiona, ritaglio, prospettiva), il
  deinterlacciamento e la riduzione dei blocchi agiscono sempre sull'intera immagine: per loro il riquadro *Area di applicazione*
  è disattivato.
* I parametri del deblur vanno stimati a mano (si potrebbe stimarli dallo spettro FFT).
* Esportazione a 8 bit (PNG/JPEG/BMP) o 16 bit (TIFF); l'elaborazione interna è in float32.

## Licenza

EIP è distribuito con licenza [MIT](LICENSE): si può usare, modificare e ridistribuire liberamente,
anche in altri progetti, purché si mantenga l'avviso di copyright. Il software è fornito «così com'è», senza garanzie.
