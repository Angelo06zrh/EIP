"""Solo gli screenshot dell'interfaccia. Uso: python make_screens.py <progetto> <out>"""
import ctypes, sys, time
from pathlib import Path
PROJ, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(PROJ))
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass
from PIL import ImageGrab
import gui.app as A
E = PROJ / "esempi"
params = {"aspect": "Misure reali", "real_w": 52, "real_h": 11}
for k, (x, y) in enumerate([[180, 170], [560, 120], [580, 260], [170, 300]], 1):
    params[f"x{k}"], params[f"y{k}"] = x / 720 * 100, y / 480 * 100

app = A.App(PROJ)
app.geometry("1500x900+20+20")
app.attributes("-topmost", True)
app.update()

def wait():
    for _ in range(400):
        app.update(); time.sleep(0.02)
        if not app._busy and app._job is None and app._done_q.empty():
            break

def grab(name):
    app.update(); time.sleep(0.8); app.update()
    x, y = app.winfo_rootx(), app.winfo_rooty()
    ImageGrab.grab(bbox=(x, y, x + app.winfo_width(), y + app.winfo_height()), all_screens=True).save(OUT / name)

app.open_image(str(E / "targa_prospettiva.png"))
wait()
app.pipeline.add("perspective", params)
app.pipeline.add("clahe", {"clip": 2.5})
app.pipeline.steps[1].region = {"shape": "rect", "points": [[0.05, 0.1], [0.95, 0.9]], "feather": 8, "invert": False}
app._fill_chain(select=1)
app.schedule_process()
wait()
app.viewer.fit()
# libreria: aperte solo le categorie usate nella figura e quella dei filtri video
for node in app.lib.get_children():
    app.lib.item(node, open=app.lib.item(node, "text").split(".")[0] in ("2", "7", "8"))
grab("screen_enhancement.png")

app.sections.select(app.lab)
app.lab.load(str(E / "lab_stego_file_sequenziale.png"), ask=False)
app.lab.tabs.select(1)
app.lab.run_chi2()
app.lab.plane_ch.set("Rosso")
app.lab.show_plane()
app.update()
app.lab.viewer.fit()
grab("screen_lab.png")
app.destroy()
print("ok")
