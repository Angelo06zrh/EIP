"""
Steganografia LSB e steganalisi (parte didattica del progetto).

Lavora SEMPRE su immagini uint8 (H, W, 3) lette e scritte direttamente,
senza passare dalla pipeline in virgola mobile: un solo bit cambiato rende
illeggibile il messaggio.

Formato del flusso di bit nascosto
----------------------------------
    MAGIC "OEST" (4) | versione (1) | flag (1) | lung. nome (1) | nome |
    lunghezza payload (4, big endian) | CRC32 del payload in chiaro (4) | payload

flag: bit0 = cifrato, bit1 = è un file (altrimenti testo UTF-8).
Se il messaggio è cifrato, l'INTERO flusso (intestazione compresa) è messo in
XOR con un keystream derivato dalla password: senza password non si vede
neppure l'intestazione.

Ordine di scrittura
-------------------
Gli "slot" sono i valori dei canali in ordine di memoria (pixel per pixel,
R G B). In modalità casuale i PIXEL vengono permutati con un generatore
inizializzato dalla password (numpy RandomState, il cui flusso è congelato
fra le versioni di NumPy → stessa permutazione su ogni computer).

Nota: la cifratura (keystream SHA-256 in modalità contatore, chiave da
PBKDF2) è didattica; per uso reale servirebbe un cifrario autenticato (AES-GCM).
"""
from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import dataclass

import cv2
import numpy as np

from .imageio import check_not_original

MAGIC = b"OEST"
VERSION = 1
FLAG_ENCRYPTED = 1
FLAG_FILE = 2
LOSSLESS_EXT = (".png", ".bmp", ".tif", ".tiff")
METHODS = ("Sostituzione LSB", "LSB matching (±1)")


class StegoError(Exception):
    pass


# =================================================================== I/O
def load_uint8(path) -> tuple[np.ndarray, list[str]]:
    """Legge un'immagine come uint8 RGB senza alterarne i valori. Restituisce (img, avvisi)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    if raw is None:
        raise StegoError("formato non supportato o file danneggiato")
    warnings = []
    if raw.dtype != np.uint8:
        raise StegoError(f"immagine a {raw.dtype} (es. 16 bit): il laboratorio lavora solo su 8 bit per canale")
    if raw.ndim == 2:
        raw = np.repeat(raw[:, :, None], 3, axis=2)
        warnings.append("immagine in scala di grigi: trattata come RGB con 3 canali uguali")
    elif raw.shape[2] == 4:
        raw = raw[:, :, :3]
        warnings.append("canale alfa (trasparenza) ignorato")
    img = np.ascontiguousarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    if str(path).lower().endswith((".jpg", ".jpeg")):
        warnings.append("JPEG: i pixel decodificati dipendono dal decoder; l'LSB di un JPEG "
                        "non è adatto a nascondere dati (vanno persi al salvataggio)")
    return img, warnings


def save_uint8(img: np.ndarray, path, protect: tuple = ()) -> None:
    check_not_original(path, *protect)          # mai sopra l'immagine originale
    path = str(path)
    ext = "." + path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if ext not in LOSSLESS_EXT:
        raise StegoError("salvare in un formato SENZA perdita (PNG, BMP, TIFF): "
                         "JPEG e WebP distruggono il messaggio")
    ok, buf = cv2.imencode(ext, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise StegoError(f"impossibile codificare come {ext}")
    buf.tofile(path)


# ========================================================= ordine e bit
def _pixel_order(n_pixels: int, password: str | None, randomize: bool) -> np.ndarray | None:
    if not randomize:
        return None
    if not password:
        raise StegoError("le posizioni casuali richiedono una password")
    seed = np.frombuffer(hashlib.sha256(b"OEST-pos:" + password.encode("utf-8")).digest(), np.uint32)
    perm = np.random.RandomState(seed).permutation(n_pixels)
    return perm.astype(np.uint32)


def _slot_indices(order: np.ndarray | None, n_slots: int) -> np.ndarray:
    """Indici (nell'array appiattito H*W*3) dei primi n_slots slot."""
    if order is None:
        return np.arange(n_slots, dtype=np.int64)
    pix = order[: (n_slots + 2) // 3].astype(np.int64)
    return (pix[:, None] * 3 + np.arange(3)).reshape(-1)[:n_slots]


def _bytes_to_slots(data: bytes, bits: int) -> np.ndarray:
    b = np.unpackbits(np.frombuffer(data, np.uint8))            # MSB first
    b = b.reshape(-1, bits)
    weights = (1 << np.arange(bits - 1, -1, -1)).astype(np.uint8)
    return (b * weights).sum(axis=1).astype(np.uint8)


def _slots_to_bytes(vals: np.ndarray, bits: int) -> bytes:
    shifts = np.arange(bits - 1, -1, -1)
    b = ((vals[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(b).tobytes()


def capacity_bytes(shape, bits: int = 1) -> int:
    """Byte di payload utili (esclusa l'intestazione, con nome vuoto)."""
    total = shape[0] * shape[1] * 3 * bits // 8
    return max(0, total - _header_len(""))


def _header_len(name: str) -> int:
    return 4 + 1 + 1 + 1 + len(name.encode("utf-8")[:255]) + 4 + 4


# ============================================================ cifratura
def _keystream(password: str, n: int) -> np.ndarray:
    # Sale e identificativo "OEST" sono costanti del formato fissate nella prima versione
    # (quando il software si chiamava OpenEnhance): non vanno cambiati, altrimenti le
    # immagini già create non sarebbero più decifrabili.
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), b"OpenEnhance-stego", 100_000)
    blocks = [hashlib.sha256(key + i.to_bytes(8, "big")).digest() for i in range((n + 31) // 32)]
    return np.frombuffer(b"".join(blocks)[:n], np.uint8)


def _xor(data: bytes, password: str, offset: int = 0) -> bytes:
    ks = _keystream(password, offset + len(data))[offset:]
    return (np.frombuffer(data, np.uint8) ^ ks).tobytes()


# ============================================================ inserimento
@dataclass
class EmbedReport:
    payload_bytes: int
    stream_bytes: int
    capacity_bytes: int
    slots_used: int
    values_changed: int
    pixels_changed: int
    psnr: float

    @property
    def percent(self) -> float:
        return 100.0 * self.stream_bytes / max(1, self.capacity_bytes + _header_len(""))


def embed(cover: np.ndarray, payload: bytes, *, name: str = "", is_file: bool = False,
          password: str = "", randomize: bool = False, encrypt: bool = False,
          method: str = METHODS[0], bits: int = 1, rng_seed: int | None = None
          ) -> tuple[np.ndarray, EmbedReport]:
    if cover.dtype != np.uint8 or cover.ndim != 3 or cover.shape[2] != 3:
        raise StegoError("l'immagine deve essere uint8 RGB")
    if bits not in (1, 2):
        raise StegoError("bit per canale: 1 o 2")
    if method == METHODS[1] and bits != 1:
        raise StegoError("l'LSB matching funziona con 1 bit per canale")
    if encrypt and not password:
        raise StegoError("la cifratura richiede una password")
    name_b = name.encode("utf-8")[:255]
    flags = (FLAG_ENCRYPTED if encrypt else 0) | (FLAG_FILE if is_file else 0)
    stream = (MAGIC + bytes([VERSION, flags, len(name_b)]) + name_b
              + struct.pack(">II", len(payload), zlib.crc32(payload)) + payload)
    if encrypt:
        stream = _xor(stream, password)
    total_slots = cover.size
    n_slots = len(stream) * 8 // bits
    if n_slots > total_slots:
        raise StegoError(f"messaggio troppo lungo: servono {len(stream)} byte, "
                         f"capacità {total_slots * bits // 8} byte")

    flat = cover.reshape(-1).copy()
    idx = _slot_indices(_pixel_order(cover.shape[0] * cover.shape[1], password, randomize), n_slots)
    want = _bytes_to_slots(stream, bits)
    mask = np.uint8((1 << bits) - 1)
    cur = flat[idx]
    if method == METHODS[0]:
        flat[idx] = (cur & ~mask) | want
    else:                                              # LSB matching: ±1 casuale
        diff = (cur & 1) != want
        rng = np.random.default_rng(rng_seed)
        step = np.where(rng.random(len(idx)) < 0.5, -1, 1).astype(np.int16)
        v = cur.astype(np.int16)
        step = np.where(v == 0, 1, np.where(v == 255, -1, step))
        flat[idx] = np.where(diff, v + step, v).astype(np.uint8)

    stego = flat.reshape(cover.shape)
    changed = stego != cover
    mse = float(np.mean((stego.astype(np.float64) - cover) ** 2))
    psnr = float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)
    rep = EmbedReport(len(payload), len(stream), capacity_bytes(cover.shape, bits), n_slots,
                      int(changed.sum()), int(changed.any(axis=2).sum()), psnr)
    return stego, rep


# ============================================================= estrazione
@dataclass
class Extracted:
    payload: bytes
    name: str
    is_file: bool
    encrypted: bool
    randomized: bool
    bits: int

    def text(self) -> str | None:
        if self.is_file:
            return None
        try:
            return self.payload.decode("utf-8")
        except UnicodeDecodeError:
            return None


def _read(img, order, bits, start_byte, n_bytes):
    """Legge n_bytes del flusso a partire da start_byte."""
    per_byte = 8 // bits
    first, count = start_byte * per_byte, n_bytes * per_byte
    idx = _slot_indices(order, first + count)[first:]
    return _slots_to_bytes(img.reshape(-1)[idx] & ((1 << bits) - 1), bits)


def _try_extract(img, password, randomize, encrypt, bits, order) -> Extracted | None:
    cap = img.size * bits // 8
    if cap < 7:
        return None
    dec = (lambda d, off: _xor(d, password, off)) if encrypt else (lambda d, off: d)
    head = dec(_read(img, order, bits, 0, 7), 0)
    if head[:4] != MAGIC or head[4] != VERSION:
        return None
    flags, name_len = head[5], head[6]
    if 7 + name_len + 8 > cap:
        return None
    if bool(flags & FLAG_ENCRYPTED) != encrypt:
        return None
    rest = dec(_read(img, order, bits, 7, name_len + 8), 7)
    name = rest[:name_len].decode("utf-8", "replace")
    length, crc = struct.unpack(">II", rest[name_len:name_len + 8])
    start = 7 + name_len + 8
    if start + length > cap:                     # lunghezza impossibile: non è un messaggio
        return None
    payload = dec(_read(img, order, bits, start, length), start)
    if zlib.crc32(payload) != crc:
        raise StegoError("intestazione trovata ma il controllo CRC fallisce: "
                         "messaggio danneggiato (immagine modificata o ricompressa?)")
    return Extracted(payload, name, bool(flags & FLAG_FILE), encrypt, randomize, bits)


def extract(img: np.ndarray, password: str = "") -> Extracted:
    """Prova automaticamente le combinazioni di opzioni (1/2 bit, posizioni, cifratura)."""
    n_pix = img.shape[0] * img.shape[1]
    orders = {False: None}
    if password:
        orders[True] = _pixel_order(n_pix, password, True)
    for randomize, order in orders.items():
        for encrypt in ((False, True) if password else (False,)):
            for bits in (1, 2):
                res = _try_extract(img, password, randomize, encrypt, bits, order)
                if res is not None:
                    return res
    raise StegoError("nessun messaggio trovato (immagine pulita, password errata, "
                     "oppure dati nascosti con un altro programma)")


# ============================================================= steganalisi
def bit_plane(img: np.ndarray, channel: str, bit: int) -> np.ndarray:
    """Piano di bit come immagine uint8 (0/255). channel: 'RGB' (a colori), 'R', 'G', 'B'."""
    planes = ((img >> bit) & 1) * 255
    if channel == "RGB":
        return planes.astype(np.uint8)
    c = "RGB".index(channel)
    return np.repeat(planes[:, :, c:c + 1], 3, axis=2).astype(np.uint8)


def _chi2_sf(x: float, k: int) -> float:
    """P(Chi2_k > x) = Q(k/2, x/2), gamma incompleta regolarizzata (Numerical Recipes)."""
    if x <= 0:
        return 1.0
    a, x = k / 2.0, x / 2.0
    gln = math.lgamma(a)
    if x < a + 1:                                 # serie
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-12:
                break
        return max(0.0, 1.0 - s * math.exp(-x + a * math.log(x) - gln))
    b, c, d = x + 1 - a, 1e300, 1.0 / (x + 1 - a)  # frazione continua
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-12:
            break
    return min(1.0, math.exp(-x + a * math.log(x) - gln) * h)


def chi_square_pvalue(hist: np.ndarray) -> float:
    """Attacco chi-quadro di Westfeld-Pfitzmann su un istogramma a 256 livelli.
    Valore vicino a 1 = coppie (2k, 2k+1) equalizzate = probabile inserimento LSB."""
    even, odd = hist[0::2].astype(np.float64), hist[1::2].astype(np.float64)
    expected = (even + odd) / 2.0
    ok = expected > 4                              # categorie troppo piccole non sono affidabili
    if ok.sum() < 2:
        return float("nan")
    chi2 = float((((even[ok] - expected[ok]) ** 2) / expected[ok]).sum())
    return _chi2_sf(chi2, int(ok.sum()) - 1)


def chi_square_scan(img: np.ndarray, steps: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Applica l'attacco a porzioni crescenti dell'immagine, NELLO STESSO ORDINE in cui
    scrive l'inserimento sequenziale (pixel per pixel, R G B).
    Restituisce (percentuali analizzate, probabilità di inserimento)."""
    flat = img.reshape(-1)
    edges = np.linspace(0, flat.size, steps + 1).astype(np.int64)
    hist = np.zeros(256, np.int64)
    fracs, probs = [], []
    for k in range(steps):
        hist += np.bincount(flat[edges[k]:edges[k + 1]], minlength=256)
        fracs.append(100.0 * edges[k + 1] / flat.size)
        probs.append(chi_square_pvalue(hist))
    return np.array(fracs), np.array(probs)


MIN_SAMPLES = 2000          # sotto questa soglia il test chi-quadro non è affidabile


def chi_square_estimate(fracs: np.ndarray, probs: np.ndarray, total_samples: int | None = None,
                        threshold: float = 0.95, run: int = 3) -> float:
    """Percentuale iniziale dell'immagine con probabilità di inserimento sempre > soglia.

    Si guarda il PLATEAU iniziale e non i singoli picchi: su immagini con istogramma
    molto liscio il test produce valori alti sparsi anche senza messaggio. I primi passi
    con meno di MIN_SAMPLES valori vengono saltati (troppo pochi dati).
    Restituisce 0 se non si rileva nulla, NaN se l'immagine è troppo piccola per il test.
    La stima tende a essere per eccesso; messaggi più corti di qualche % non sono rilevabili.
    """
    first = 0
    if total_samples is not None:
        counts = np.asarray(fracs) / 100.0 * total_samples
        enough = np.nonzero(counts >= MIN_SAMPLES)[0]
        if len(enough) == 0 or len(fracs) - enough[0] < run:
            return float("nan")
        first = int(enough[0])
    ok = np.nan_to_num(probs) > threshold
    if not ok[first:first + run].all():
        return 0.0
    tail = ok[first:]
    k = len(tail) if tail.all() else int(np.argmin(tail))
    return float(fracs[first + k - 1])


def lsb_stats(img: np.ndarray) -> dict:
    """Statistiche semplici per canale: % di LSB a 1 e squilibrio medio delle coppie 2k/2k+1."""
    out = {}
    for c, name in enumerate("RGB"):
        ch = img[..., c]
        h = np.bincount(ch.reshape(-1), minlength=256).astype(np.float64)
        e, o = h[0::2], h[1::2]
        tot = e + o
        imb = float(np.mean(np.abs(e - o)[tot > 0] / tot[tot > 0])) if (tot > 0).any() else 0.0
        out[name] = {"ones": 100.0 * float((ch & 1).mean()), "pair_imbalance": imb,
                     "p_chi2": chi_square_pvalue(h.astype(np.int64))}
    return out


def lsb_change_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mappa delle differenze fra due immagini: bianco dove almeno un canale cambia."""
    if a.shape != b.shape:
        raise StegoError("le immagini hanno dimensioni diverse")
    d = (a != b).any(axis=2)
    return np.repeat((d * 255).astype(np.uint8)[:, :, None], 3, axis=2)
