"""
EIP – Enjoying Image Processing - avvio.

  python main.py                         apre la GUI
  python main.py foto.jpg                apre la GUI con un'immagine
  python main.py --list                  elenca i filtri caricati
  python main.py --apply progetto.json -i in.png -o out.png [--report r.html]
                                         applica un progetto salvato senza GUI
                                         (ripetibilità / elaborazione batch)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core import Pipeline, Registry  # noqa: E402
from core.imageio import (OverwriteOriginalError, build_report, check_not_original,  # noqa: E402
                          load_image, save_image, sha256_file, verify_original)


def make_registry() -> Registry:
    reg = Registry([ROOT / "filters", ROOT / "plugins"])
    reg.load()
    return reg


def cli_list():
    reg = make_registry()
    for cat, filters in reg.by_category().items():
        print(cat)
        for f in filters:
            print(f"   {f.id:22s} {f.name}  ({Path(f.source).parent.name}/{Path(f.source).name})")
    for path, tb in reg.errors:
        print(f"\n[ERRORE] {path}\n{tb}", file=sys.stderr)


def cli_apply(project, inp, out, report):
    reg = make_registry()
    pipe = Pipeline(reg)
    data = json.loads(Path(project).read_text(encoding="utf-8"))
    for w in pipe.load_dict(data):
        print("ATTENZIONE:", w, file=sys.stderr)
    img, info = load_image(inp)
    try:                                   # niente scritture sopra il reperto
        check_not_original(out, inp)
        if report:
            check_not_original(report, inp)
    except OverwriteOriginalError as exc:
        print("ERRORE:", exc, file=sys.stderr)
        return 2
    src = data.get("source")
    if src and src.get("sha256") != info["sha256"]:
        print("ATTENZIONE: l'immagine non corrisponde a quella del progetto (SHA-256 diverso)",
              file=sys.stderr)
    res, results = pipe.process_with_results(img)
    for i, r in enumerate(results, 1):
        print(f"  passo {i}: {r.step.filter_id:22s} {r.seconds * 1000:7.1f} ms"
              + (f"  ERRORE: {r.error}" if r.error else ""))
    save_image(res, out, bits16=out.lower().endswith((".tif", ".tiff")))
    print(f"Input  {inp}\n  sha256 {info['sha256']}\nOutput {out}\n  sha256 {sha256_file(out)}")
    if report:
        ver = verify_original(info)
        Path(report).write_text(build_report(info, img, res, pipe, reg, verification=ver, results=results), encoding="utf-8")
        print(f"Report {report}")
        print("Integrità dell'originale: " + ("verificata (SHA-256 invariato)" if ver["status"] == "ok"
                                              else f"NON verificata ({ver['status']})"))


def main():
    ap = argparse.ArgumentParser(description="EIP (Enjoying Image Processing) - image enhancement forense minimale")
    ap.add_argument("image", nargs="?", help="immagine da aprire nella GUI")
    ap.add_argument("--list", action="store_true", help="elenca i filtri")
    ap.add_argument("--apply", metavar="PROGETTO", help="applica un progetto JSON (senza GUI)")
    ap.add_argument("-i", "--input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--report")
    a = ap.parse_args()

    if a.list:
        return cli_list()
    if a.apply:
        if not (a.input and a.output):
            ap.error("--apply richiede -i e -o")
        return cli_apply(a.apply, a.input, a.output, a.report)

    if sys.platform == "win32":
        # identità propria: la barra delle applicazioni mostra il logo di EIP e non quello di Python
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("EIP.EnjoyingImageProcessing")
        except Exception:
            pass
    try:
        from gui.app import App
        app = App(ROOT)
    except Exception:
        _startup_error()
        return 1
    if a.image:
        app.after(100, lambda: app.open_image(a.image))
    app.after(700, app.maybe_first_tour)      # tour guidato, solo al primo avvio
    app.mainloop()


def _is_admin():
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return "?"


def _startup_error():
    """Errore all'avvio: con il collegamento sul desktop (pythonw) non c'è un terminale,
    quindi l'errore va scritto in un file e mostrato in una finestra, non perso."""
    import datetime
    import os
    import site
    import traceback
    exc = sys.exc_info()[1]
    tb = traceback.format_exc()
    # quale Python è stato usato: un ambiente virtuale attivo o un'altra installazione
    # spesso non ha le librerie del progetto
    env = (f"Data: {datetime.datetime.now().isoformat(timespec='seconds')}\n"
           f"Python: {sys.executable} ({sys.version.split()[0]})\n"
           f"Ambiente virtuale: {'sì, ' + sys.prefix if sys.prefix != sys.base_prefix else 'no'}\n"
           f"Pacchetti utente abilitati: {site.ENABLE_USER_SITE} ({site.getusersitepackages()})\n"
           f"Utente Windows: {os.environ.get('USERNAME', '?')}  APPDATA: {os.environ.get('APPDATA', '?')}\n"
           f"Amministratore: {_is_admin()}\n\n")
    log = ROOT / "eip_errore_avvio.log"
    try:
        log.write_text(env + tb, encoding="utf-8")
    except OSError:
        log = None
    print(env + tb, file=sys.stderr)
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        msg = "EIP non è riuscito ad avviarsi.\n\n" + tb.strip().splitlines()[-1]
        if isinstance(exc, ModuleNotFoundError):
            msg += ("\n\nManca una libreria per questo Python:\n" + sys.executable
                    + "\n\nPer installarle, in un terminale:\n"
                    + f'"{sys.executable.replace("pythonw.exe", "python.exe")}" -m pip install -r requirements.txt')
        if log:
            msg += f"\n\nDettagli salvati in:\n{log}"
        messagebox.showerror("EIP – errore all'avvio", msg)
        root.destroy()
    except Exception:
        pass


if __name__ == "__main__":
    sys.exit(main())
