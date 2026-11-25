"""
Lettura/scrittura immagini, hashing e report.

Nota: cv2.imread/imwrite su Windows non gestiscono percorsi con caratteri non
ASCII (es. "Università"), quindi si passa da np.fromfile + cv2.imdecode.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import html
import platform
from pathlib import Path

import cv2
import numpy as np

from .filter_base import ensure_rgb_float, to_uint8
from .region import describe_region

APP_NAME = "EIP"
APP_FULLNAME = "Enjoying Image Processing"
APP_VERSION = "0.1.0"

READ_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(img: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()


def load_image(path: str | Path) -> tuple[np.ndarray, dict]:
    """Restituisce (immagine float RGB, info) senza alterare il file."""
    data = np.fromfile(str(path), dtype=np.uint8)
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    if raw is None:
        raise ValueError(f"Formato non supportato o file danneggiato: {path}")
    info = {
        "path": str(Path(path).resolve()),
        "sha256": hashlib.sha256(data.tobytes()).hexdigest(),
        "size_bytes": int(data.size),
        "width": int(raw.shape[1]),
        "height": int(raw.shape[0]),
        "channels": 1 if raw.ndim == 2 else int(raw.shape[2]),
        "dtype": str(raw.dtype),
    }
    if raw.ndim == 3:
        if raw.shape[2] == 4:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
        else:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    if raw.dtype not in (np.uint8, np.uint16):
        raw = raw.astype(np.float32)
        if raw.max() > 1.0:
            raw /= raw.max()
    return ensure_rgb_float(raw), info


def save_image(img: np.ndarray, path: str | Path, bits16: bool = False) -> None:
    path = Path(path)
    ext = path.suffix.lower() or ".png"
    if bits16 and ext in (".png", ".tif", ".tiff"):
        out = (np.clip(img, 0, 1) * 65535.0 + 0.5).astype(np.uint16)
    else:
        out = to_uint8(img)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, 100] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, out, params)
    if not ok:
        raise ValueError(f"Impossibile codificare l'immagine come {ext}")
    buf.tofile(str(path))


def _thumb_b64(img: np.ndarray, max_side: int = 480) -> str:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(to_uint8(small), cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_report(info: dict, original: np.ndarray, result: np.ndarray,
                 pipeline, registry, operator: str = "", notes: str = "") -> str:
    """Report HTML autonomo (immagini incorporate) del trattamento eseguito."""
    e = html.escape
    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    rows = []
    for i, step in enumerate(pipeline.steps, 1):
        f = registry.get(step.filter_id)
        name = f.name if f else step.filter_id
        desc = f.description if f else "FILTRO NON DISPONIBILE"
        ver = f.version if f else "-"
        src = Path(f.source).name if f else "-"
        params = "<br>".join(f"{e(k)} = <code>{e(repr(v))}</code>" for k, v in step.params.items()) or "-"
        params += f"<br><i>Area:</i> {e(describe_region(step.region))}"
        state = "applicato" if step.enabled else "<i>disabilitato</i>"
        rows.append(f"<tr><td>{i}</td><td><b>{e(name)}</b><br><small>{e(desc)}</small></td>"
                    f"<td>{params}</td><td>{state}</td><td><code>{e(step.filter_id)}</code> v{e(ver)}"
                    f"<br><small>{e(src)}</small></td></tr>")
    used_files = sorted({registry.get(s.filter_id).source for s in pipeline.steps
                         if registry.get(s.filter_id)})
    modules = "".join(f"<li><code>{e(Path(p).name)}</code> sha256 <code>{registry.file_hashes.get(p, '?')}</code></li>"
                      for p in used_files)

    return f"""<!doctype html><html lang="it"><head><meta charset="utf-8">
<title>Report di elaborazione - {e(Path(info['path']).name)}</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#222}}
h1{{font-size:22px}} h2{{font-size:17px;border-bottom:1px solid #ccc;padding-bottom:4px;margin-top:28px}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{border:1px solid #ccc;padding:6px;vertical-align:top;text-align:left}}
th{{background:#f2f2f2}} code{{font-size:12px;word-break:break-all}}
.imgs{{display:flex;gap:16px;flex-wrap:wrap}} .imgs figure{{margin:0}} .imgs img{{max-width:460px;border:1px solid #999}}
</style></head><body>
<h1>Report di elaborazione immagine</h1>
<table>
<tr><th>Data/ora</th><td>{e(now)}</td></tr>
<tr><th>Software</th><td>{APP_NAME} ({APP_FULLNAME}) {APP_VERSION} - Python {platform.python_version()}, OpenCV {cv2.__version__}, NumPy {np.__version__}</td></tr>
<tr><th>Operatore</th><td>{e(operator) or '-'}</td></tr>
</table>

<h2>1. Reperto (immagine originale)</h2>
<table>
<tr><th>File</th><td><code>{e(info['path'])}</code></td></tr>
<tr><th>SHA-256 file</th><td><code>{info['sha256']}</code></td></tr>
<tr><th>Dimensione</th><td>{info['size_bytes']} byte</td></tr>
<tr><th>Risoluzione</th><td>{info['width']} x {info['height']} px, {info['channels']} canali, {e(info['dtype'])}</td></tr>
</table>
<p>Il file originale è stato aperto in sola lettura e non è stato modificato.</p>

<h2>2. Catena di elaborazione</h2>
<table><tr><th>#</th><th>Filtro</th><th>Parametri</th><th>Stato</th><th>Modulo</th></tr>
{''.join(rows) or '<tr><td colspan=5>Nessun filtro applicato</td></tr>'}
</table>
<p><small>Moduli dei filtri utilizzati (hash del codice sorgente):</small></p><ul>{modules or '<li>-</li>'}</ul>

<h2>3. Risultato</h2>
<table>
<tr><th>SHA-256 dati elaborati</th><td><code>{sha256_array(to_uint8(result))}</code> (pixel RGB 8 bit, prima della codifica su file)</td></tr>
<tr><th>Risoluzione</th><td>{result.shape[1]} x {result.shape[0]} px</td></tr>
</table>
<div class="imgs">
<figure><img src="data:image/png;base64,{_thumb_b64(original)}"><figcaption>Originale</figcaption></figure>
<figure><img src="data:image/png;base64,{_thumb_b64(result)}"><figcaption>Elaborata</figcaption></figure>
</div>

<h2>4. Note</h2><p>{e(notes).replace(chr(10), '<br>') or '-'}</p>
</body></html>"""
