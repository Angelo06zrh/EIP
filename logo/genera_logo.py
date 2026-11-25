"""Genera il logo di EIP – Enjoying Image Processing.

Idea: una lente d'ingrandimento su una griglia di pixel. A sinistra della lente i
pixel sono grigi e poco contrastati (immagine originale), a destra sono stirati
su una scala di colori (immagine migliorata). Un pixel arancione richiama il
bit nascosto del laboratorio di steganografia.

Uso:  python logo/genera_logo.py
Produce in questa cartella: logo.svg, logo_wordmark.svg, logo_512.png,
logo_256.png, logo_64.png, logo_wordmark.png, eip.ico
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent

SIZE = 512
BG = "#0f2238"          # blu notte
ACCENT = "#2ec5d9"      # ciano della lente
HIDDEN = "#ff8a3d"      # pixel "nascosto"
CX = CY = 215           # centro della lente
R_OUT, RING = 150, 26   # raggio esterno e spessore dell'anello
R_IN = R_OUT - RING
HANDLE_END, HANDLE_W = 432, 52
N = 6                   # griglia N x N di pixel nella lente
GAP = 4
HIDDEN_CELL = (3, 4)    # (riga, colonna) del pixel arancione
CORNER = 112

# "immagine" 6x6: gradiente diagonale con un po' di struttura
BASE = [[(r * 0.55 + c * 0.45) / (N - 1) * 0.8 + (0.2 if (r + c) % 3 == 0 else 0.0)
         for c in range(N)] for r in range(N)]


def _mix(a, b, t):
    a, b = [int(a[i:i + 2], 16) for i in (1, 3, 5)], [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def cell_color(r, c):
    if (r, c) == HIDDEN_CELL:
        return HIDDEN
    v = min(max(BASE[r][c], 0.0), 1.0)
    if c < N // 2:                                   # originale: grigi compressi
        g = round(255 * (0.33 + 0.22 * v))
        return f"#{g:02x}{g:02x}{g:02x}"
    right = [BASE[i][j] for i in range(N) for j in range(N // 2, N)]
    lo, hi = min(right), max(right)
    return _mix("#0e3550", "#f2fdff", (v - lo) / (hi - lo))   # migliorata: stretching a contrasto pieno


def cells():
    side = 2 * R_IN / N
    x0 = CX - R_IN
    for r in range(N):
        for c in range(N):
            yield (x0 + c * side + GAP / 2, CY - R_IN + r * side + GAP / 2,
                   side - GAP, cell_color(r, c))


def handle():
    k = 0.7071
    r0 = R_OUT - RING / 2
    return CX + r0 * k, CY + r0 * k, HANDLE_END, HANDLE_END


# ------------------------------------------------------------------- SVG
def icon_svg_body():
    hx0, hy0, hx1, hy1 = handle()
    rects = "\n".join(f'    <rect x="{x:.1f}" y="{y:.1f}" width="{s:.1f}" height="{s:.1f}" rx="3" fill="{col}"/>'
                      for x, y, s, col in cells())
    return f'''  <rect width="{SIZE}" height="{SIZE}" rx="{CORNER}" fill="{BG}"/>
  <clipPath id="lens"><circle cx="{CX}" cy="{CY}" r="{R_IN}"/></clipPath>
  <g clip-path="url(#lens)">
    <rect x="{CX - R_IN}" y="{CY - R_IN}" width="{2 * R_IN}" height="{2 * R_IN}" fill="{BG}"/>
{rects}
  </g>
  <line x1="{hx0:.1f}" y1="{hy0:.1f}" x2="{hx1}" y2="{hy1}" stroke="{ACCENT}" stroke-width="{HANDLE_W}" stroke-linecap="round"/>
  <circle cx="{CX}" cy="{CY}" r="{R_OUT - RING / 2}" fill="none" stroke="{ACCENT}" stroke-width="{RING}"/>'''


def write_svgs():
    (OUT / "logo.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}" width="{SIZE}" height="{SIZE}">\n'
        f'  <title>EIP – Enjoying Image Processing</title>\n{icon_svg_body()}\n</svg>\n', encoding="utf-8")
    w = 1560
    (OUT / "logo_wordmark.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {SIZE}" width="{w}" height="{SIZE}">\n'
        f'  <title>EIP – Enjoying Image Processing</title>\n{icon_svg_body()}\n'
        f'  <text x="580" y="300" font-family="Segoe UI, Arial, sans-serif" font-weight="700" '
        f'font-size="250" fill="{BG}">E<tspan fill="{ACCENT}">I</tspan>P</text>\n'
        f'  <text x="588" y="400" font-family="Segoe UI, Arial, sans-serif" font-size="70" '
        f'fill="#4a5d70">Enjoying Image Processing</text>\n</svg>\n', encoding="utf-8")


# ------------------------------------------------------------------- PNG
def render_icon(size):
    s = 4 * size / SIZE                       # sovracampionamento 4x per bordi lisci
    big = round(SIZE * s)
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, big - 1, big - 1], radius=CORNER * s, fill=BG)

    grid = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grid)
    for x, y, side, col in cells():
        gd.rounded_rectangle([x * s, y * s, (x + side) * s, (y + side) * s], radius=3 * s, fill=col)
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).ellipse([(CX - R_IN) * s, (CY - R_IN) * s, (CX + R_IN) * s, (CY + R_IN) * s], fill=255)
    img.paste(grid, (0, 0), Image.composite(grid, Image.new("RGBA", grid.size), mask))

    hx0, hy0, hx1, hy1 = handle()
    d.line([hx0 * s, hy0 * s, hx1 * s, hy1 * s], fill=ACCENT, width=round(HANDLE_W * s))
    for px, py in ((hx1, hy1),):                         # estremità arrotondata
        rr = HANDLE_W / 2 * s
        d.ellipse([px * s - rr, py * s - rr, px * s + rr, py * s + rr], fill=ACCENT)
    d.ellipse([(CX - R_OUT) * s, (CY - R_OUT) * s, (CX + R_OUT) * s, (CY + R_OUT) * s],
              outline=ACCENT, width=round(RING * s))
    return img.resize((size, size), Image.LANCZOS)


# font per la scritta, in ordine di preferenza: Windows, macOS, Linux
BOLD_FONTS = ["segoeuib.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/Library/Fonts/Arial Bold.ttf", "DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arialbd.ttf"]
REGULAR_FONTS = ["segoeui.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/Library/Fonts/Arial.ttf", "DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf"]


def load_font(candidates, size):
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)        # ultimo ripiego (Pillow >= 10.1)


def render_wordmark(height=512):
    w = round(1560 * height / SIZE)
    img = Image.new("RGBA", (w * 2, height * 2), (255, 255, 255, 0))
    img.paste(render_icon(height * 2), (0, 0))
    d = ImageDraw.Draw(img)
    k = 2 * height / SIZE
    bold = load_font(BOLD_FONTS, round(250 * k))
    reg = load_font(REGULAR_FONTS, round(70 * k))
    x = 580 * k
    for ch, col in (("E", BG), ("I", ACCENT), ("P", BG)):
        d.text((x, 300 * k), ch, font=bold, fill=col, anchor="ls")
        x += d.textlength(ch, font=bold)
    d.text((588 * k, 400 * k), "Enjoying Image Processing", font=reg, fill="#4a5d70", anchor="ls")
    return img.resize((w, height), Image.LANCZOS)


def main():
    write_svgs()
    for n in (512, 256, 64):
        render_icon(n).save(OUT / f"logo_{n}.png")
    render_icon(256).save(OUT / "eip.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    render_wordmark(256).save(OUT / "logo_wordmark.png")
    print("logo generato in", OUT)


if __name__ == "__main__":
    main()
