"""Generate the placeholder mascot GIFs (one per state) with Pillow.

Run:  .venv\\Scripts\\python assets\\mascot\\_generate.py

Writes idle/listening/thinking/working/speaking/approval/remote/error/sleeping .gif next to
this file (128x128, transparent, a few KB each). mascot.py loads whatever .gif files exist
and falls back to idle.gif, so you can replace any of these with your own art later:
keep the file names, ~128x128, <= 10 fps (frame delay >= 100 ms).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 128          # final size in px
SS = 4              # supersampling factor (draw big, shrink for smooth edges)
BIG = SIZE * SS
OUT_DIR = Path(__file__).resolve().parent

OUTLINE = (28, 52, 72, 255)
WHITE = (255, 255, 255, 255)
INK = (24, 30, 44, 255)


def s(v: float) -> int:
    return int(round(v * SS))


def canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGBA", (BIG, BIG), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im, "RGBA")


def ell(d, cx, cy, rx, ry, fill=None, outline=None, width=0) -> None:
    d.ellipse([s(cx - rx), s(cy - ry), s(cx + rx), s(cy + ry)], fill=fill, outline=outline,
              width=s(width) if width else 0)


def rrect(d, x0, y0, x1, y1, r, fill=None, outline=None, width=0) -> None:
    d.rounded_rectangle([s(x0), s(y0), s(x1), s(y1)], radius=s(r), fill=fill, outline=outline,
                        width=s(width) if width else 0)


def line(d, pts, fill, width) -> None:
    d.line([(s(x), s(y)) for x, y in pts], fill=fill, width=s(width), joint="curve")


def arc(d, cx, cy, rx, ry, a0, a1, fill, width) -> None:
    d.arc([s(cx - rx), s(cy - ry), s(cx + rx), s(cy + ry)], a0, a1, fill=fill, width=s(width))


def shade_of(c, k=0.78):
    return (int(c[0] * k), int(c[1] * k), int(c[2] * k), 255)


def blob(d, cx, bottom, rx, ry, col, squash=0.0, tilt=0.0):
    """Friendly rounded body whose bottom edge stays at `bottom`. Returns (cx, cy, rx, ry)."""
    ry = ry * (1 + squash)
    rx = rx * (1 - squash * 0.6)
    cy = bottom - ry
    cx = cx + tilt
    ell(d, cx, cy + 2, rx + 2, ry + 2, fill=OUTLINE)                       # outline
    ell(d, cx, cy + 1, rx, ry, fill=shade_of(col))                         # shadow side
    ell(d, cx - 1.5, cy - 1.5, rx - 2.5, ry - 3, fill=col)                 # lit side
    ell(d, cx - rx * 0.38, cy - ry * 0.42, rx * 0.22, ry * 0.14, fill=(255, 255, 255, 120))
    # tiny feet
    ell(d, cx - rx * 0.45, bottom + 1.5, 7, 3.2, fill=OUTLINE)
    ell(d, cx + rx * 0.45, bottom + 1.5, 7, 3.2, fill=OUTLINE)
    return cx, cy, rx, ry


def eyes(d, cx, cy, look=(0.0, 0.0), openness=1.0, size=7.0, spread=14.0, kind="round"):
    for sx in (-1, 1):
        ex = cx + sx * spread
        ey = cy
        if kind == "closed" or openness < 0.15:
            arc(d, ex, ey, size * 0.8, size * 0.6, 200, 340, INK, 2.2)     # happy/closed arc
            continue
        ell(d, ex, ey, size * 0.95, size * openness * 1.15, fill=WHITE, outline=INK, width=1.4)
        ell(d, ex + look[0] * size * 0.45, ey + look[1] * size * 0.4 * openness,
            size * 0.5, size * 0.55 * openness, fill=INK)
        ell(d, ex + look[0] * size * 0.45 - 1, ey + look[1] * size * 0.4 * openness - 1.4,
            size * 0.16, size * 0.16, fill=WHITE)


def smile(d, cx, cy, w=9.0, h=5.0, open_amt=0.0):
    if open_amt > 0.05:
        ell(d, cx, cy + 1, w * 0.55, 1.5 + h * open_amt * 1.6, fill=INK)
        ell(d, cx, cy + 1 + h * open_amt * 1.1, w * 0.35, h * open_amt * 0.7, fill=(235, 110, 120, 255))
    else:
        arc(d, cx, cy - 2, w, h + 1, 20, 160, INK, 2.2)


def finish(im: Image.Image) -> Image.Image:
    return im


# ------------------------------------------------------------------ per-state frames

def frames_idle():
    out = []
    n = 8
    for i in range(n):
        t = i / n
        sq = 0.035 * math.sin(2 * math.pi * t)
        im, d = canvas()
        cx, cy, rx, ry = blob(d, 64, 106, 36, 33, (70, 190, 190, 255), squash=sq)
        blink = 1.0 if i != 5 else 0.1
        eyes(d, cx, cy - 4, openness=blink)
        smile(d, cx, cy + 12)
        out.append((im, 220))
    return out


def frames_listening():
    out = []
    n = 6
    for i in range(n):
        t = i / n
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * t)
        im, d = canvas()
        for k, a in ((46, 38), (40, 60)):                                  # glow rings
            ell(d, 64, 76, k + 4 * pulse, k - 4 + 3 * pulse, fill=(110, 255, 200, int(a * (0.6 + 0.6 * pulse))))
        cx, cy, rx, ry = blob(d, 64, 106, 34, 31, (100, 225, 175, 255))
        for sx in (-1, 1):                                                 # ears up
            ex = cx + sx * 20
            d.polygon([(s(ex - 8), s(cy - ry + 8)), (s(ex + 8), s(cy - ry + 8)),
                       (s(ex + sx * 3), s(cy - ry - 20 - 2 * pulse))], fill=OUTLINE)
            d.polygon([(s(ex - 5.5), s(cy - ry + 7)), (s(ex + 5.5), s(cy - ry + 7)),
                       (s(ex + sx * 3), s(cy - ry - 15 - 2 * pulse))], fill=(255, 175, 190, 255))
        eyes(d, cx, cy - 3, size=7.5)
        smile(d, cx, cy + 12, w=6, h=3.5, open_amt=0.35)
        # mic icon (bottom-right)
        rrect(d, 94, 88, 104, 104, 5, fill=(235, 238, 245, 255), outline=INK, width=1.5)
        arc(d, 99, 100, 9, 8, 20, 160, INK, 1.6)
        line(d, [(99, 108), (99, 114)], INK, 1.6)
        line(d, [(94, 114), (104, 114)], INK, 1.6)
        out.append((im, 100))
    return out


def frames_thinking():
    out = []
    n = 8
    for i in range(n):
        im, d = canvas()
        cx, cy, rx, ry = blob(d, 64, 106, 35, 32, (115, 140, 235, 255), tilt=-4)
        eyes(d, cx, cy - 4, look=(0.8, -0.9), size=7)
        line(d, [(cx - 8, cy + 12), (cx + 8, cy + 12)], INK, 2.2)           # flat mouth
        # thought bubble with 1-3 dots
        ell(d, 92, 46, 2.5, 2.5, fill=WHITE, outline=OUTLINE, width=1)
        ell(d, 99, 38, 4, 4, fill=WHITE, outline=OUTLINE, width=1)
        rrect(d, 78, 8, 124, 32, 11, fill=WHITE, outline=OUTLINE, width=1.4)
        lit = (i // 2) % 4                                                   # 0..3 dots lit
        for k in range(3):
            col = INK if k < lit else (200, 205, 220, 255)
            ell(d, 90 + k * 10.5, 20, 3, 3, fill=col)
        out.append((im, 110))
    return out


def frames_working():
    out = []
    n = 8
    for i in range(n):
        im, d = canvas()
        bob = 1.5 * math.sin(2 * math.pi * i / n)
        cx, cy, rx, ry = blob(d, 64, 106 - bob * 0.3, 35, 32, (240, 165, 70, 255))
        eyes(d, cx, cy - 3, look=(0.6, 0.5), openness=0.7, size=7)
        smile(d, cx, cy + 12, w=5, h=2.5)
        # spinner (top-right): 8 dots with a fading tail
        sx0, sy0, r = 100, 26, 15
        for k in range(8):
            a = 2 * math.pi * (k / 8)
            fade = ((i - k) % 8) / 8.0
            alpha = int(255 * (1 - fade) * 0.9 + 25)
            ell(d, sx0 + r * math.cos(a), sy0 + r * math.sin(a), 3.2 - 1.4 * fade, 3.2 - 1.4 * fade,
                fill=(60, 120, 215, alpha))
        out.append((im, 100))
    return out


def frames_speaking():
    out = []
    opens = [0.15, 0.8, 0.4, 1.0, 0.25, 0.7, 0.35, 0.9]
    for i, o in enumerate(opens):
        im, d = canvas()
        cx, cy, rx, ry = blob(d, 64, 106, 35, 32, (105, 205, 125, 255), squash=0.02 * (o - 0.5))
        eyes(d, cx, cy - 4, size=7)
        smile(d, cx, cy + 11, w=7, h=4, open_amt=o)
        for k, r in enumerate((14, 22)):                                     # sound arcs
            alpha = 255 if (i + k) % 3 else 110
            arc(d, 104, 66, r * 0.7, r, -50, 50, (60, 120, 90, alpha), 2.4)
        out.append((im, 100))
    return out


def frames_approval():
    out = []
    for i in range(3):
        im, d = canvas()
        wave = (-4, 0, 4)[i]
        cx, cy, rx, ry = blob(d, 62, 106, 33, 30, (255, 185, 60, 255), tilt=-3)
        # raised hand on the right
        line(d, [(cx + rx - 6, cy + 6), (cx + rx + 8, cy - 14)], OUTLINE, 6)
        line(d, [(cx + rx - 6, cy + 6), (cx + rx + 8, cy - 14)], (255, 185, 60, 255), 3.4)
        hx, hy = cx + rx + 9 + wave * 0.4, cy - 24
        ell(d, hx, hy, 10, 10.5, fill=OUTLINE)
        ell(d, hx, hy + 0.5, 8.5, 9, fill=(255, 215, 150, 255))
        for k in range(4):                                                   # fingers
            fx = hx - 7 + k * 4.7
            rrect(d, fx - 1.7, hy - 19 - (1.5 if k in (1, 2) else 0), fx + 1.7, hy - 6, 1.8,
                  fill=(255, 215, 150, 255), outline=OUTLINE, width=0.8)
        eyes(d, cx, cy - 3, look=(0.0, 0.2), size=7.5)
        smile(d, cx, cy + 12, w=4, h=2.5, open_amt=0.4)
        # "!" badge
        ell(d, 22, 24, 12, 12, fill=(235, 70, 60, 255), outline=WHITE, width=1.6)
        rrect(d, 20.3, 17, 23.7, 26, 1.6, fill=WHITE)
        ell(d, 22, 30, 1.9, 1.9, fill=WHITE)
        out.append((im, 150))
    return out


def frames_remote():
    out = []
    n = 6
    for i in range(n):
        im, d = canvas()
        cx, cy, rx, ry = blob(d, 62, 106, 33, 30, (160, 120, 225, 255))
        eyes(d, cx, cy - 3, look=(0.7, -0.2), size=7)
        smile(d, cx, cy + 12, w=5, h=3)
        # phone badge, top-right
        rrect(d, 84, 8, 112, 50, 5, fill=(34, 40, 58, 255), outline=WHITE, width=1.4)
        rrect(d, 87, 13, 109, 42, 2.5, fill=(150, 215, 255, 255))
        ell(d, 98, 46, 1.8, 1.8, fill=WHITE)
        # signal waves rolling out of the phone
        for k in range(3):
            phase = (i / n + k / 3) % 1.0
            r = 6 + 16 * phase
            alpha = int(255 * (1 - phase))
            arc(d, 98, 27, r, r, 215, 325, (255, 255, 255, alpha), 2.0)
            arc(d, 98, 27, r, r, 215, 325, (120, 80, 200, alpha), 1.0)
        out.append((im, 110))
    return out


def frames_error():
    out = []
    for i in range(4):
        im, d = canvas()
        tilt = (-3, 0, 3, 0)[i]
        cx, cy, rx, ry = blob(d, 64, 106, 35, 31, (240, 120, 125, 255), tilt=tilt)
        # confused eyes: one big, one small, brows slanted
        ell(d, cx - 13, cy - 5, 8, 8.5, fill=WHITE, outline=INK, width=1.4)
        ell(d, cx - 12, cy - 4, 3.6, 3.8, fill=INK)
        ell(d, cx + 13, cy - 4, 5, 5.2, fill=WHITE, outline=INK, width=1.4)
        ell(d, cx + 14, cy - 3, 2.4, 2.6, fill=INK)
        line(d, [(cx - 20, cy - 17), (cx - 7, cy - 14)], INK, 2)
        line(d, [(cx + 8, cy - 15), (cx + 19, cy - 19)], INK, 2)
        pts = [(cx - 10 + k * 5, cy + 13 + (2.2 if k % 2 else -2.2)) for k in range(5)]   # wavy mouth
        line(d, pts, INK, 2.2)
        # question mark
        qx, qy = 100, 22 + (1.5 if i % 2 else 0)
        arc(d, qx, qy, 8, 8, 180, 400, OUTLINE, 5)
        arc(d, qx, qy, 8, 8, 180, 400, (255, 245, 170, 255), 2.6)
        line(d, [(qx + 5, qy + 5), (qx, qy + 11)], OUTLINE, 5)
        line(d, [(qx + 5, qy + 5), (qx, qy + 11)], (255, 245, 170, 255), 2.6)
        ell(d, qx, qy + 17, 3, 3, fill=OUTLINE)
        ell(d, qx, qy + 17, 1.8, 1.8, fill=(255, 245, 170, 255))
        out.append((im, 140))
    return out


def frames_sleeping():
    out = []
    n = 4
    for i in range(n):
        im, d = canvas()
        grey = (150, 158, 172, 255)
        cx, cy, rx, ry = blob(d, 64, 106, 35, 29, grey, squash=0.02 * math.sin(2 * math.pi * i / n))
        eyes(d, cx, cy - 2, kind="closed", size=7)
        ell(d, cx, cy + 12, 2.4, 1.8, fill=INK)                              # little sleeping mouth
        # floating zzz (zigzag Zs, bigger as they rise)
        for k in range(3):
            phase = ((i / n) + k / 3) % 1.0
            zx = 84 + k * 11 + 3 * phase
            zy = 40 - k * 11 - 6 * phase
            w = 5 + k * 2.4
            col = (95, 110, 150, int(255 * (1 - 0.4 * phase)))
            pts = [(zx, zy), (zx + w, zy), (zx, zy + w), (zx + w, zy + w)]
            line(d, pts, col, 1.8 + 0.3 * k)
        out.append((im, 300))
    return out


STATES = {
    "idle": frames_idle,
    "listening": frames_listening,
    "thinking": frames_thinking,
    "working": frames_working,
    "speaking": frames_speaking,
    "approval": frames_approval,
    "remote": frames_remote,
    "error": frames_error,
    "sleeping": frames_sleeping,
}


# ------------------------------------------------------------------ GIF writer

def to_paletted(big: Image.Image) -> Image.Image:
    small = big.resize((SIZE, SIZE), Image.LANCZOS)                          # premultiplied-safe resize
    alpha = small.getchannel("A")
    pal = small.convert("RGB").quantize(colors=40, method=Image.Quantize.MEDIANCUT,
                                        dither=Image.Dither.NONE)
    pal.paste(255, alpha.point(lambda a: 255 if a < 128 else 0))              # index 255 = transparent
    return pal


def save_gif(name: str, frames) -> Path:
    path = OUT_DIR / f"{name}.gif"
    imgs = [to_paletted(im) for im, _ in frames]
    durations = [ms for _, ms in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=durations, loop=0,
                 transparency=255, disposal=2, optimize=False)
    return path


def contact_sheet(out_path: Path) -> None:
    """Optional preview: all first frames side by side on a checker background."""
    names = list(STATES)
    sheet = Image.new("RGBA", (SIZE * len(names), SIZE), (230, 230, 235, 255))
    for i, n in enumerate(names):
        g = Image.open(OUT_DIR / f"{n}.gif")
        g.seek(min(1, g.n_frames - 1))
        sheet.alpha_composite(g.convert("RGBA"), (i * SIZE, 0))
    sheet.save(out_path)


def main(argv: list[str]) -> int:
    for name, fn in STATES.items():
        p = save_gif(name, fn())
        print(f"{p.name}: {p.stat().st_size / 1024:.1f} KB")        # CLI output is fine in __main__
    if "--sheet" in argv:
        contact_sheet(Path(argv[argv.index("--sheet") + 1]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
