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
import json
import os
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


class OverwriteOriginalError(ValueError):
    """Tentativo di scrivere sopra un file originale (reperto)."""


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _human_time(iso: str | None, with_zone: bool = True) -> str:
    """'2026-11-26T22:01:32+01:00' -> '26/11/2026 alle 22:01:32 (UTC+01:00)'."""
    if not iso:
        return "-"
    try:
        t = dt.datetime.fromisoformat(iso)
    except ValueError:
        return iso
    out = t.strftime("%d/%m/%Y alle %H:%M:%S")
    if with_zone and t.utcoffset() is not None:
        off = t.strftime("%z")
        out += f" (UTC{off[:3]}:{off[3:]})"
    return out


def is_same_file(a: str | Path, b: str | Path) -> bool:
    """True se i due percorsi indicano lo stesso file (anche con nomi/maiuscole/link diversi)."""
    try:
        pa, pb = Path(a), Path(b)
        if pa.exists() and pb.exists():
            return os.path.samefile(pa, pb)
        return os.path.normcase(str(pa.resolve())) == os.path.normcase(str(pb.resolve()))
    except OSError:
        return False


def check_not_original(path: str | Path, *protected: str | Path | None) -> None:
    """Solleva OverwriteOriginalError se `path` coincide con uno dei file protetti."""
    for p in protected:
        if p and is_same_file(path, p):
            raise OverwriteOriginalError(
                f"«{Path(path).name}» è il file originale aperto in EIP: non può essere "
                "sovrascritto. Scegli un altro nome o un'altra cartella.")


def verify_original(info: dict) -> dict:
    """Ricalcola lo SHA-256 del file originale e lo confronta con quello dell'apertura.

    status: "ok" (identico), "modified" (contenuto cambiato), "missing" (file non
    trovato), "error" (file non leggibile)."""
    res = {"checked_at": _now(), "sha256_now": None, "error": None}
    path = Path(info["path"])
    if not path.is_file():
        return {**res, "status": "missing"}
    try:
        now = sha256_file(path)
    except OSError as exc:
        return {**res, "status": "error", "error": str(exc)}
    return {**res, "sha256_now": now, "status": "ok" if now == info["sha256"] else "modified"}


def provenance_path(path: str | Path) -> Path:
    """File che descrive da dove viene un'immagine (es. fotogramma estratto da un video)."""
    p = Path(path)
    return p.with_name(p.name + ".provenienza.json")


def read_provenance(path: str | Path, sha256: str) -> dict | None:
    """Legge il file di provenienza accanto all'immagine, se c'è. "matches" dice se
    descrive proprio questo file (stesso SHA-256): un file di provenienza copiato
    accanto a un'altra immagine non deve attribuirle un'origine falsa."""
    pp = provenance_path(path)
    if not pp.is_file():
        return None
    try:
        data = json.loads(pp.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("contenuto non valido")
    except (OSError, ValueError) as exc:
        return {"sidecar": pp.name, "error": str(exc)}
    data["sidecar"] = pp.name
    file_info = data.get("file")
    data["matches"] = isinstance(file_info, dict) and file_info.get("sha256") == sha256
    return data


def _provenance_html(prov: dict, registry) -> str:
    e = html.escape
    if prov.get("error"):
        return f"<b>ATTENZIONE</b>: il file di provenienza «{e(prov['sidecar'])}» non è leggibile."
    if not prov.get("matches"):
        return (f"<b>ATTENZIONE</b>: il file di provenienza «{e(prov['sidecar'])}» non corrisponde a "
                "questa immagine (SHA-256 diverso): l'origine indicata non è verificabile.")
    video, fr = prov.get("video"), prov.get("fotogramma")
    video, fr = (video if isinstance(video, dict) else {}), (fr if isinstance(fr, dict) else {})
    steps = prov.get("filtri_video")
    names = []
    for s in (steps if isinstance(steps, list) else []):
        if not isinstance(s, dict):
            continue
        fid = s.get("filter")
        f = registry.get(fid) if registry and isinstance(fid, str) else None
        params = s.get("params")
        params = ", ".join(f"{k} = {v!r}" for k, v in params.items()) if isinstance(params, dict) else ""
        names.append(f"{e(f.name if f else str(fid))} ({e(params)})")
    filters = "; ".join(names) if names else "nessuno (fotogramma originale)"
    return (f"Fotogramma n. {e(str(fr.get('numero', '?')))} di {e(str(video.get('frames', '?')))} "
            f"(istante {e(str(fr.get('istante', '?')))}) estratto con {e(str(prov.get('software', '?')))} "
            f"dal video <code>{e(str(video.get('path', '?')))}</code>, SHA-256 "
            f"<code>{e(str(video.get('sha256', '?')))}</code>.<br>Filtri video applicati prima "
            f"dell'estrazione: {filters}.<br><small>Dati dal file «{e(prov['sidecar'])}».</small>")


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
        "opened_at": _now(),
        "size_bytes": int(data.size),
        "width": int(raw.shape[1]),
        "height": int(raw.shape[0]),
        "channels": 1 if raw.ndim == 2 else int(raw.shape[2]),
        "dtype": str(raw.dtype),
    }
    prov = read_provenance(path, info["sha256"])
    if prov is not None:
        info["provenance"] = prov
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


def save_image(img: np.ndarray, path: str | Path, bits16: bool = False,
               protect: tuple = ()) -> None:
    """Salva l'immagine; rifiuta di scrivere sopra i file in `protect` (gli originali)."""
    check_not_original(path, *protect)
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
                 pipeline, registry, operator: str = "", notes: str = "",
                 verification: dict | None = None, results: list | None = None) -> str:
    """Report HTML autonomo (immagini incorporate) del trattamento eseguito.

    L'integrità dell'originale viene verificata ricalcolandone lo SHA-256 al momento
    del report (se non viene passata una verifica già fatta).

    `results` sono gli esiti dei passi (Pipeline.process_with_results); se mancano si usa
    pipeline.last_results. Un passo risulta "applicato" solo se il suo esito lo conferma."""
    e = html.escape
    now = _now()
    ver = verification or verify_original(info)
    when = e(_human_time(ver["checked_at"], with_zone=False))
    if ver["status"] == "ok":
        ver_text = (f"Integrità verificata il {when}: il file non è cambiato dall'apertura "
                    "(stesso SHA-256).")
    elif ver["status"] == "modified":
        ver_text = (f"<b>ATTENZIONE</b>: il file originale è cambiato dopo l'apertura (controllo del {when}). "
                    f"SHA-256 attuale: <code>{ver['sha256_now']}</code>. Il trattamento descritto si "
                    "riferisce al contenuto letto all'apertura.")
    elif ver["status"] == "missing":
        ver_text = (f"<b>ATTENZIONE</b>: il file originale non è più presente nel percorso indicato "
                    f"(controllo del {when}): impossibile verificarne l'integrità.")
    else:
        ver_text = (f"<b>ATTENZIONE</b>: impossibile rileggere il file originale per verificarne "
                    f"l'integrità ({e(ver['error'] or '')}).")
    outcomes = pipeline.last_results if results is None else results
    # gli esiti valgono solo se descrivono esattamente questa catena
    known = [r.step.signature() for r in outcomes] == [s.signature() for s in pipeline.steps]
    failed = unknown = 0
    rows = []
    for i, step in enumerate(pipeline.steps, 1):
        f = registry.get(step.filter_id)
        name = f.name if f else step.filter_id
        desc = f.description if f else "FILTRO NON DISPONIBILE"
        ver = f.version if f else "-"
        src = Path(f.source).name if f else "-"
        params = "<br>".join(f"{e(k)} = <code>{e(repr(v))}</code>" for k, v in step.params.items()) or "-"
        params += f"<br><i>Area:</i> {e(describe_region(step.region))}"
        if not step.enabled:
            state = "<i>disabilitato</i>"
        elif not known:
            unknown += 1
            state = "<b>esito non disponibile</b>"
        elif outcomes[i - 1].error:
            failed += 1
            state = f"<b>NON APPLICATO</b><br><small>{e(outcomes[i - 1].error)}</small>"
        else:
            state = "applicato"
        rows.append(f"<tr><td>{i}</td><td><b>{e(name)}</b><br><small>{e(desc)}</small></td>"
                    f"<td>{params}</td><td>{state}</td><td><code>{e(step.filter_id)}</code> v{e(ver)}"
                    f"<br><small>{e(src)}</small></td></tr>")
    used_files = sorted({registry.get(s.filter_id).source for s in pipeline.steps
                         if registry.get(s.filter_id)})
    modules = "".join(f"<li><code>{e(Path(p).name)}</code> sha256 <code>{registry.file_hashes.get(p, '?')}</code></li>"
                      for p in used_files)

    chain_warning = ""
    if failed:
        chain_warning = (f"<p><b>ATTENZIONE</b>: {failed} {'passo' if failed == 1 else 'passi'} su "
                         f"{len(pipeline.steps)} non {'è stato applicato' if failed == 1 else 'sono stati applicati'} "
                         "per un errore: l'immagine elaborata non ne tiene conto.</p>")
    elif unknown:
        chain_warning = ("<p><b>ATTENZIONE</b>: l'esito dei passi non è disponibile: questa catena non "
                         "corrisponde all'ultima elaborazione eseguita.</p>")

    prov_row = (f"<tr><th>Provenienza</th><td>{_provenance_html(info['provenance'], registry)}</td></tr>"
                if info.get("provenance") else "")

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
<tr><th>Data/ora</th><td>{e(_human_time(now))}</td></tr>
<tr><th>Software</th><td>{APP_NAME} ({APP_FULLNAME}) {APP_VERSION} - Python {platform.python_version()}, OpenCV {cv2.__version__}, NumPy {np.__version__}</td></tr>
<tr><th>Operatore</th><td>{e(operator) or '-'}</td></tr>
</table>

<h2>1. Reperto (immagine originale)</h2>
<table>
<tr><th>File</th><td><code>{e(info['path'])}</code></td></tr>
{prov_row}
<tr><th>SHA-256 file</th><td><code>{info['sha256']}</code> (calcolato all'apertura)</td></tr>
<tr><th>Aperto il</th><td>{e(_human_time(info.get('opened_at')))}</td></tr>
<tr><th>Verifica di integrità</th><td>{ver_text}</td></tr>
<tr><th>Dimensione</th><td>{info['size_bytes']} byte</td></tr>
<tr><th>Risoluzione</th><td>{info['width']} x {info['height']} px, {info['channels']} canali, {e(info['dtype'])}</td></tr>
</table>
<p>Il file originale è stato aperto in sola lettura: EIP lavora su una copia in memoria, non scrive
mai sul file originale e ne impedisce la sovrascrittura in fase di salvataggio.</p>

<h2>2. Catena di elaborazione</h2>
{chain_warning}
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
