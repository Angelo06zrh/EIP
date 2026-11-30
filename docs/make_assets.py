"""Genera figure e screenshot per la documentazione. Uso: python make_assets.py <progetto> <out>"""
import ctypes
import sys
import time
from pathlib import Path

PROJ, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ / "tests"))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import Pipeline, Registry, stego
from core.imageio import load_image
from test_stego import natural_cover

plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
reg = Registry([PROJ / "filters", PROJ / "plugins"])
reg.load()
E = PROJ / "esempi"


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- deblur
img, _ = load_image(E / "targa_mossa.png")
p = Pipeline(reg)
p.add("motion_deblur", {"length": 14, "angle": 0, "snr": 200})
p.add("auto_stretch")
p.add("unsharp_mask", {"amount": 0.8})
res = p.process(img)
fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.6))
for a, im, t in zip(ax, (img, res), ("Originale (mosso orizzontale di 15 px)",
                                      "Deblur Wiener (L = 14, angolo 0°, SNR 200) + stretching + unsharp")):
    a.imshow(im)
    a.set_title(t, fontsize=9)
    a.axis("off")
save(fig, "fig_deblur.png")

# ------------------------------------------------------------ prospettiva
img, _ = load_image(E / "targa_prospettiva.png")
quad = np.float32([[180, 170], [560, 120], [580, 260], [170, 300]])
params = {"aspect": "Misure reali", "real_w": 52, "real_h": 11}
for k, (x, y) in enumerate(quad, 1):
    params[f"x{k}"], params[f"y{k}"] = x / 720 * 100, y / 480 * 100
rect = reg.get("perspective").run(img, params)
fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.6), gridspec_kw={"width_ratios": [1.3, 1.2]})
ax[0].imshow(img)
q = np.vstack([quad, quad[:1]])
ax[0].plot(q[:, 0], q[:, 1], "-o", color="#00c8e0", ms=4, lw=1.5)
for k, (x, y) in enumerate(quad, 1):
    ax[0].text(x + 8, y - 8, f"P{k}", color="#00c8e0", fontsize=9, weight="bold")
ax[0].set_title("Ingresso con i 4 punti scelti", fontsize=9)
ax[1].imshow(rect)
ax[1].set_title(f"Uscita rettificata {rect.shape[1]}×{rect.shape[0]} px (52 × 11)", fontsize=9)
for a in ax:
    a.axis("off")
save(fig, "fig_prospettiva.png")

# ----------------------------------------------------- piani di bit
cover, _ = stego.load_uint8(E / "lab_copertina.png")
seq, _ = stego.load_uint8(E / "lab_stego_file_sequenziale.png")
r0, r1, c0, c1 = 220, 340, 0, 240                      # il messaggio finisce a metà immagine (riga ~300)
fig, ax = plt.subplots(1, 3, figsize=(8.2, 2.5))
ax[0].imshow(seq)
ax[0].add_patch(plt.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec="#ff3030", lw=1.5))
ax[0].set_title("Immagine stego (riquadro = ritaglio)", fontsize=8.5)
ax[1].imshow(stego.bit_plane(cover, "R", 0)[r0:r1, c0:c1], interpolation="nearest")
ax[1].set_title("Bit 0 rosso – copertina", fontsize=8.5)
ax[2].imshow(stego.bit_plane(seq, "R", 0)[r0:r1, c0:c1], interpolation="nearest")
ax[2].axhline(300 - r0, color="#ff3030", lw=1, ls="--")
ax[2].set_title("Bit 0 rosso – stego (fine dati: riga 300)", fontsize=8.5)
for a in ax:
    a.axis("off")
save(fig, "fig_bitplane.png")

# ------------------------------------------------ coppie istogramma
c = cv2.imdecode(cv2.imencode(".jpg", natural_cover(400, 400), [cv2.IMWRITE_JPEG_QUALITY, 85])[1], 1)
pay = np.random.default_rng(0).integers(0, 256, stego.capacity_bytes(c.shape), dtype=np.uint8).tobytes()
full, _ = stego.embed(c, pay[: stego.capacity_bytes(c.shape) * 95 // 100])
fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.4), sharey=True)
for a, im, t in zip(ax, (c, full), ("Copertina", "Dopo la sostituzione LSB (95% della capacità)")):
    h = np.bincount(im[..., 1].reshape(-1), minlength=256)[100:140]
    xs = np.arange(100, 140)
    a.bar(xs, h, color=["#3b6fb6" if v % 2 == 0 else "#e07b39" for v in xs], width=0.9)
    a.set_title(t, fontsize=9)
    a.set_xlabel("valore del canale verde (100–139); blu = pari, arancio = dispari", fontsize=8)
ax[0].set_ylabel("n. pixel")
save(fig, "fig_coppie.png")

# ------------------------------------------------------ curve chi-quadro
half = stego.capacity_bytes(c.shape) // 2
payload = np.random.default_rng(0).integers(0, 256, half, dtype=np.uint8).tobytes()
cases = [("Copertina pulita", c, "#3b6fb6"),
         ("Sostituzione sequenziale, 50%", stego.embed(c, payload)[0], "#d62728"),
         ("LSB matching (±1), 50%", stego.embed(c, payload, method=stego.METHODS[1], rng_seed=1)[0], "#2ca02c"),
         ("Posizioni casuali, 50%", stego.embed(c, payload, password="k", randomize=True)[0], "#9467bd")]
fig, ax = plt.subplots(figsize=(7, 2.8))
for name, im, col in cases:
    fr, pr = stego.chi_square_scan(im)
    est = stego.chi_square_estimate(fr, pr, im.size)
    ax.plot(fr, np.nan_to_num(pr), color=col, lw=1.6, label=f"{name}  → stima {est:.0f}%")
ax.axhline(0.95, color="#999", ls="--", lw=1)
ax.set_xlabel("% dell'immagine analizzata (ordine di scrittura)")
ax.set_ylabel("p (inserimento)")
ax.set_ylim(-0.03, 1.05)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
save(fig, "fig_chi2.png")

# ----------------------------------------------- tabella chi-quadro
def synth(kind, h=400, w=400, seed=1):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    base = 40 + 120 * (xx / w) + 40 * np.sin(yy / 17.0) * np.cos(xx / 23.0)
    im = np.dstack([base, base * 0.8 + 20, base * 0.6 + 30]) + rng.normal(0, 2.0, (h, w, 3))
    im = cv2.GaussianBlur(im, (0, 0), 1.2)
    if kind == "jpeg":
        im = cv2.imdecode(cv2.imencode(".jpg", np.clip(im, 0, 255).astype(np.uint8),
                                       [cv2.IMWRITE_JPEG_QUALITY, 85])[1], 1)
    return np.clip(np.round(im), 0, 255).astype(np.uint8)


rows = []
for kind, label in (("smooth", "Sintetica liscia"), ("jpeg", "Sintetica tipo JPEG")):
    cv_ = synth(kind)
    for pct in (0, 2, 25, 50, 90):
        n = stego.capacity_bytes(cv_.shape) * pct // 100
        pl = np.random.default_rng(0).integers(0, 256, n, dtype=np.uint8).tobytes()
        row = [label, f"{pct}%"]
        for kw in ({}, {"method": stego.METHODS[1], "rng_seed": 1}, {"password": "k", "randomize": True}):
            im = cv_ if n == 0 else stego.embed(cv_, pl, **kw)[0]
            fr, pr = stego.chi_square_scan(im)
            e = stego.chi_square_estimate(fr, pr, im.size)
            row.append("n/d" if np.isnan(e) else f"{e:.0f}%")
        rows.append(row)
np.save(OUT / "chi_table.npy", np.array(rows, dtype=object), allow_pickle=True)
print("tabella:", *rows, sep="\n  ")

# ------------------------------------------------------------ screenshot
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass
from PIL import ImageGrab
import gui.app as A

app = A.App(PROJ)
app.geometry("1500x900+20+20")
app.attributes("-topmost", True)
app.update()


def wait():
    for _ in range(400):
        app.update()
        time.sleep(0.02)
        if not app._busy and app._job is None and app._done_q.empty():
            break


def grab(name):
    app.update()
    time.sleep(0.6)
    app.update()
    x, y = app.winfo_rootx(), app.winfo_rooty()
    ImageGrab.grab(bbox=(x, y, x + app.winfo_width(), y + app.winfo_height()), all_screens=True).save(OUT / name)


app.open_image(str(E / "targa_prospettiva.png"))
wait()
app.pipeline.add("perspective", params)
app.pipeline.add("clahe", {"clip": 2.5})
app._fill_chain(select=1)
app.pipeline.steps[1].region = {"shape": "rect", "points": [[0.05, 0.1], [0.95, 0.9]], "feather": 8, "invert": False}
app._fill_chain(select=0)
app.schedule_process()
wait()
app.viewer.fit()
grab("screen_enhancement.png")

app.sections.select(app.lab)
app.lab.load(str(E / "lab_stego_file_sequenziale.png"))
app.lab.tabs.select(1)
app.lab.run_chi2()
app.lab.plane_ch.set("Rosso")
app.lab.show_plane()
app.update()
app.lab.viewer.fit()
grab("screen_lab.png")
app.destroy()
print("ok", sorted(p.name for p in OUT.iterdir()))
