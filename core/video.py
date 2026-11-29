"""
Video: lettura fotogramma per fotogramma, estrazione di un fotogramma con la sua
provenienza ed esportazione del video con la catena di filtri.

Si usa OpenCV (il pacchetto opencv-python-headless include FFmpeg): funziona su
Windows, macOS e Linux senza installare altro.

Numero del fotogramma esatto
----------------------------
Il posizionamento diretto di OpenCV (CAP_PROP_POS_FRAMES) non è affidabile con i
codec a GOP lungo (MPEG-2, H.264…): può fermarsi su un fotogramma vicino a quello
chiesto. In ambito forense il numero del fotogramma deve essere esatto, quindi i
fotogrammi vengono sempre DECODIFICATI IN SEQUENZA: andare avanti è veloce, tornare
indietro oltre la cache riapre il video e lo rilegge dall'inizio.

All'apertura una scansione completa conta i fotogrammi realmente presenti e ne
legge gli istanti: il numero dichiarato nell'intestazione può essere sbagliato
(es. nei file DV).

L'audio non viene letto né esportato.
"""
from __future__ import annotations

import collections
import copy
import datetime as dt
import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from .filter_base import from_uint8, to_uint8
from .imageio import APP_NAME, APP_VERSION, check_not_original, provenance_path, sha256_file
from .pipeline import Pipeline, Step

VIDEO_EXT = (".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".flv", ".3gp",
             ".mpg", ".mpeg", ".m2v", ".vob", ".ts", ".mts", ".m2ts", ".mod", ".tod", ".dv")

# estensione -> (codec FourCC, descrizione)
EXPORT_FORMATS = {
    ".mkv": ("FFV1", "MKV senza perdita (FFV1)"),
    ".mp4": ("mp4v", "MP4 compresso (MPEG-4, con perdita)"),
}
FRAME_EXT = (".png", ".tif", ".tiff")       # fotogrammi: solo formati senza perdita


class VideoCancelled(Exception):
    """Operazione annullata dall'utente."""


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def format_time(seconds: float) -> str:
    """4.104 -> '00:00:04.104'."""
    ms = int(round(max(seconds, 0.0) * 1000))
    h, rest = divmod(ms, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _open(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise ValueError(f"Impossibile aprire il video (formato non supportato o file danneggiato):\n{path}")
    return cap


def _fps(declared: float, times_ms: list[float]) -> tuple[float, str]:
    """Frequenza dei fotogrammi: quella dichiarata se plausibile, altrimenti calcolata
    dagli istanti dei fotogrammi, altrimenti 25."""
    if 1.0 <= declared <= 300.0:
        return float(declared), "dichiarata nel file"
    if len(times_ms) > 1 and times_ms[-1] > 0:
        fps = (len(times_ms) - 1) * 1000.0 / times_ms[-1]
        if 1.0 <= fps <= 300.0:
            return fps, "calcolata dagli istanti dei fotogrammi (valore nel file non valido)"
    return 25.0, "non disponibile: usato 25 per l'esportazione"


def iter_frames(path: str):
    """Tutti i fotogrammi in ordine: (indice da 0, RGB uint8)."""
    cap = _open(path)
    try:
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                return
            yield i, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            i += 1
    finally:
        cap.release()


class VideoReader:
    """Video aperto in sola lettura, con accesso esatto a ogni fotogramma."""

    CACHE = 48          # fotogrammi tenuti in memoria (tornare indietro di poco è immediato)

    def __init__(self, path, progress=None, cancel: threading.Event | None = None):
        """progress(fatti, totale_stimato) viene chiamata durante la scansione;
        cancel.set() la interrompe (VideoCancelled)."""
        self.path = str(Path(path).resolve())
        cap = _open(self.path)
        declared_fps = cap.get(cv2.CAP_PROP_FPS)
        declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        times: list[float] = []
        size = None
        try:
            while cap.grab():
                if size is None:
                    ok, first = cap.retrieve()
                    if ok:
                        size = first.shape[1], first.shape[0]
                times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
                if len(times) % 25 == 0:
                    if cancel is not None and cancel.is_set():
                        raise VideoCancelled()
                    if progress:
                        progress(len(times), declared)
        finally:
            cap.release()
        if not times or size is None:
            raise ValueError(f"Il video non contiene fotogrammi leggibili:\n{self.path}")
        t0 = times[0]                       # alcuni formati iniziano da un istante negativo
        self.times_ms = [t - t0 for t in times]
        fps, fps_source = _fps(declared_fps, self.times_ms)
        codec = "".join(chr((fourcc >> 8 * k) & 0xFF) for k in range(4)).strip("\x00 ")
        self.info = {
            "path": self.path,
            "sha256": sha256_file(self.path),
            "opened_at": _now(),
            "size_bytes": os.path.getsize(self.path),
            "width": size[0],
            "height": size[1],
            "frames": len(times),
            "declared_frames": declared,
            "fps": fps,
            "fps_source": fps_source,
            "codec": codec if codec.isprintable() else "",
            "duration": format_time(self.times_ms[-1] / 1000.0 + 1.0 / fps),
        }
        self._cap: cv2.VideoCapture | None = None
        self._next = 0                      # indice del prossimo fotogramma che _cap restituirà
        self._cache: collections.OrderedDict[int, np.ndarray] = collections.OrderedDict()
        self._lock = threading.Lock()

    @property
    def frames(self) -> int:
        return self.info["frames"]

    def time_of(self, index: int) -> str:
        return format_time(self.times_ms[index] / 1000.0)

    def frame(self, index: int) -> np.ndarray:
        """Fotogramma `index` (da 0) come RGB uint8, sempre decodificato in sequenza."""
        if not 0 <= index < self.frames:
            raise IndexError(f"Fotogramma {index + 1} inesistente (il video ne ha {self.frames})")
        with self._lock:
            if index in self._cache:
                self._cache.move_to_end(index)
                return self._cache[index]
            if self._cap is None or index < self._next:      # indietro: si riparte dall'inizio
                if self._cap is not None:
                    self._cap.release()
                self._cap, self._next = _open(self.path), 0
            first_kept = index - self.CACHE + 1
            while self._next <= index:
                if not self._cap.grab():
                    raise ValueError(f"Lettura interrotta al fotogramma {self._next + 1}")
                if self._next >= first_kept:            # si decodificano a colori solo gli ultimi
                    ok, bgr = self._cap.retrieve()
                    if not ok:
                        raise ValueError(f"Fotogramma {self._next + 1} non decodificabile")
                    self._cache[self._next] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    while len(self._cache) > self.CACHE:
                        self._cache.popitem(last=False)
                self._next += 1
            return self._cache[index]

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._cache.clear()


# ----------------------------------------------------------------------
def _chain(steps: list[Step]) -> list[dict]:
    return [{"filter": s.filter_id, "params": s.params, "enabled": s.enabled} for s in steps]


def save_frame(reader: VideoReader, index: int, img: np.ndarray, dst, steps: list[Step] | None = None,
               protect: tuple = ()) -> dict:
    """Salva un fotogramma (RGB uint8 o float [0,1]) in PNG/TIFF e accanto il file di
    provenienza (<nome>.provenienza.json) con video, numero, istante e filtri applicati.
    steps = filtri video applicati al fotogramma (None o [] = fotogramma originale)."""
    dst = Path(dst)
    ext = dst.suffix.lower()
    if ext not in FRAME_EXT:
        raise ValueError("Il fotogramma si salva solo in PNG o TIFF (formati senza perdita).")
    check_not_original(dst, reader.path, *protect)
    img8 = img if img.dtype == np.uint8 else to_uint8(img)
    ok, buf = cv2.imencode(ext, cv2.cvtColor(img8, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError(f"Impossibile codificare il fotogramma come {ext}")
    buf.tofile(str(dst))
    sha = sha256_file(dst)
    active = [s for s in (steps or []) if s.enabled]
    data = {
        "tipo": "fotogramma estratto da video",
        "software": f"{APP_NAME} {APP_VERSION}",
        "salvato_il": _now(),
        "file": {"nome": dst.name, "sha256": sha},
        "video": {k: reader.info[k] for k in ("path", "sha256", "frames", "fps", "codec",
                                              "width", "height")},
        "fotogramma": {"numero": index + 1, "indice_da_zero": index,
                       "istante": reader.time_of(index), "istante_ms": reader.times_ms[index]},
        "filtri_video": _chain(active),
    }
    provenance_path(dst).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"path": str(dst), "sha256": sha}


def export_video(src_info: dict, dst, steps: list[Step], registry, progress=None,
                 cancel: threading.Event | None = None, protect: tuple = ()) -> dict:
    """Applica la catena a ogni fotogramma e salva il video (MKV FFV1 o MP4).

    Il file viene scritto con un nome provvisorio e rinominato solo alla fine: se
    l'esportazione fallisce o viene annullata non resta un video a metà. Se un filtro
    va in errore su un fotogramma l'esportazione si ferma (nessun video "parziale"
    spacciato per elaborato). Accanto al video viene scritto <nome>.registro.json."""
    dst = Path(dst)
    ext = dst.suffix.lower()
    if ext not in EXPORT_FORMATS:
        raise ValueError("Formato di esportazione non supportato: usare .mkv (senza perdita) o .mp4.")
    check_not_original(dst, src_info["path"], *protect)
    pipe = Pipeline(registry)
    pipe.steps = copy.deepcopy(steps)
    for s in pipe.steps:
        if s.enabled and registry.get(s.filter_id) is None:
            raise ValueError(f"Filtro '{s.filter_id}' non disponibile: impossibile esportare.")
    fourcc, label = EXPORT_FORMATS[ext]
    fps = src_info["fps"]
    tmp = dst.with_name(f"{dst.stem}.parziale{ext}")
    total = src_info["frames"]
    writer = None
    size = None
    n = 0
    done = False
    try:
        for i, rgb in iter_frames(src_info["path"]):
            if cancel is not None and cancel.is_set():
                raise VideoCancelled()
            pipe.invalidate()                   # ogni fotogramma è un nuovo originale
            out = pipe.process(from_uint8(rgb))
            errors = [r.error for r in pipe.last_results if r.error]
            if errors:
                raise ValueError(f"Fotogramma {i + 1}: {errors[0]}")
            out8 = to_uint8(out)
            if writer is None:
                size = out8.shape[1], out8.shape[0]
                writer = cv2.VideoWriter(str(tmp), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*fourcc), fps, size)
                if not writer.isOpened():
                    raise ValueError(f"Impossibile creare il video {label} in:\n{dst}")
            elif (out8.shape[1], out8.shape[0]) != size:
                raise ValueError(f"Fotogramma {i + 1}: dimensioni diverse dai precedenti")
            writer.write(cv2.cvtColor(out8, cv2.COLOR_RGB2BGR))
            n += 1
            if progress:
                progress(n, total)
        if n == 0:
            raise ValueError("Nessun fotogramma letto dal video.")
        done = True
    finally:
        if writer is not None:
            writer.release()
        if not done:
            tmp.unlink(missing_ok=True)
    os.replace(tmp, dst)
    sha = sha256_file(dst)
    notes = ["L'audio non è incluso nel video esportato."]
    if fourcc != "FFV1":
        notes.append("Formato con perdita: la compressione altera i pixel rispetto all'elaborazione.")
    if n != total:
        notes.append(f"Letti {n} fotogrammi invece dei {total} contati all'apertura.")
    log = {
        "software": f"{APP_NAME} {APP_VERSION}",
        "creato_il": _now(),
        "video_originale": {k: src_info[k] for k in ("path", "sha256", "frames", "fps", "fps_source", "codec")},
        "catena": pipe.to_dict(),
        "uscita": {"path": str(dst.resolve()), "formato": label, "sha256": sha, "fotogrammi": n,
                   "larghezza": size[0], "altezza": size[1], "fps": fps},
        "note": notes,
    }
    log_path = dst.with_name(dst.name + ".registro.json")
    log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"path": str(dst), "sha256": sha, "frames": n, "log": str(log_path), "notes": notes}
