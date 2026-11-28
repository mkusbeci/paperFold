"""Text overlays for promo frames, drawn with PIL so every string is measured and kept inside the frame.

VTK ``add_text`` and matplotlib titles do not know the frame width: long captions ran off the edge in
earlier videos. Here every text block is laid out in a box: words are wrapped to the box width, and the
font shrinks until the wrapped block also fits the box height (``fit``). ``caption`` / ``card`` /
``info_bar`` build the standard layouts on top of that, inside a title-safe margin.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/Library/Fonts")]
_REGULAR = ["segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf"]
_BOLD = ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"]

FG = (232, 238, 244)
MUTED = (150, 166, 182)
ACCENT = (255, 181, 71)
BLUE = (79, 179, 255)
SAFE_X, SAFE_Y = 0.05, 0.05          # title-safe margins (fraction of width / height)


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False):
    for d in _FONT_DIRS:
        for n in (_BOLD if bold else _REGULAR):
            if (d / n).exists():
                return ImageFont.truetype(str(d / n), size)
    return ImageFont.load_default()


def _wrap(draw, text: str, f, max_w: float) -> list[str]:
    lines = []
    for para in text.split("\n"):
        words, cur = para.split(" "), ""
        for w in words:
            t = (cur + " " + w).strip() if cur else w
            if draw.textlength(t, font=f) <= max_w or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def fit(draw, text: str, box, size: int, bold: bool = False, min_size: int = 12, spacing: float = 1.18,
        max_lines: int | None = None):
    """Largest font <= size such that ``text`` wrapped to the box width fits the box. Returns (font, lines, h)."""
    x0, y0, x1, y1 = box
    s = size
    while True:
        f = font(s, bold)
        lines = _wrap(draw, text, f, x1 - x0)
        widest = max(draw.textlength(ln, font=f) for ln in lines)
        h = len(lines) * s * spacing
        ok = widest <= (x1 - x0) and h <= (y1 - y0) and (max_lines is None or len(lines) <= max_lines)
        if ok or s <= min_size:
            return f, lines, h
        s = max(min_size, int(s * 0.94))


def draw_text(img: Image.Image, text: str, box, size: int, color=FG, bold=False, align="left", valign="top",
              shadow=True, max_lines=None, spacing=1.18) -> float:
    """Draw ``text`` fitted into ``box`` (x0, y0, x1, y1). Returns the used height."""
    if not text:
        return 0.0
    d = ImageDraw.Draw(img)
    f, lines, h = fit(d, text, box, size, bold, max_lines=max_lines, spacing=spacing)
    x0, y0, x1, y1 = box
    y = y0 if valign == "top" else (y0 + (y1 - y0 - h) / 2 if valign == "middle" else y1 - h)
    lh = f.size * spacing
    for ln in lines:
        w = d.textlength(ln, font=f)
        x = x0 if align == "left" else (x0 + (x1 - x0 - w) / 2 if align == "center" else x1 - w)
        if shadow:      # dark outline: legible on bright backgrounds too
            d.text((x, y), ln, font=f, fill=color, stroke_width=max(1, f.size // 16), stroke_fill=(0, 0, 0))
        else:
            d.text((x, y), ln, font=f, fill=color)
        y += lh
    return h


def _band(img: Image.Image, y0: int, y1: int, alpha_top: float, alpha_bot: float):
    a = np.asarray(img).astype(np.float32)
    n = y1 - y0
    u = np.linspace(0, 1, n)
    w = (alpha_top + (alpha_bot - alpha_top) * np.clip((u - 0.45) / 0.55, 0, 1) ** 1.5)[:, None, None]
    a[y0:y1] = a[y0:y1] * (1 - w) + np.array([8, 12, 17], np.float32) * w
    img.paste(Image.fromarray(a.astype(np.uint8)))


def caption(frame, title: str = "", sub: str = "", info: str = "", brand: str = "",
            band: bool = True) -> np.ndarray:
    """Standard 3D/chart frame overlay: title + subtitle at the top, optional info line at the bottom."""
    img = Image.fromarray(np.asarray(frame)[..., :3].astype(np.uint8)).copy()
    W, H = img.size
    mx, my = int(SAFE_X * W), int(SAFE_Y * H)
    if band and (title or sub):
        _band(img, 0, int(0.24 * H), 0.82, 0.0)
    y = my
    if title:
        y += draw_text(img, title, (mx, y, W - mx, y + int(0.095 * H)), int(0.045 * H), FG, bold=True, max_lines=2)
        y += int(0.008 * H)
    if sub:
        draw_text(img, sub, (mx, y, W - mx, y + int(0.075 * H)), int(0.030 * H), ACCENT, max_lines=2)
    if info:
        _band(img, int(0.84 * H), H, 0.0, 0.8)
        draw_text(img, info, (mx, int(0.87 * H), W - mx, H - my), int(0.030 * H), FG,
                  valign="bottom", max_lines=2)
    if brand:
        draw_text(img, brand, (W - mx - int(0.11 * W), H - my - int(0.04 * H), W - mx, H - my), int(0.024 * H),
                  ACCENT, bold=True, align="right", valign="bottom")
    return np.asarray(img)


def card(W: int, H: int, title: str, sub: str = "", num: str | int | None = None, foot: str = "",
         bg=((15, 20, 25), (32, 44, 58))) -> np.ndarray:
    """Full-frame title card (vertical gradient background)."""
    t = np.linspace(0, 1, H)[:, None, None]
    a = np.array(bg[0], float) * (1 - t) + np.array(bg[1], float) * t
    img = Image.fromarray(np.repeat(a, W, axis=1).astype(np.uint8))
    mx, my = int(SAFE_X * W), int(SAFE_Y * H)
    if num is not None:
        draw_text(img, str(num), (mx, int(0.22 * H), W - mx, int(0.34 * H)), int(0.08 * H), ACCENT, bold=True,
                  align="center", valign="bottom")
    draw_text(img, title, (mx + int(0.05 * W), int(0.36 * H), W - mx - int(0.05 * W), int(0.56 * H)), int(0.075 * H),
              FG, bold=True, align="center", valign="middle", max_lines=2)
    if sub:
        draw_text(img, sub, (mx + int(0.08 * W), int(0.58 * H), W - mx - int(0.08 * W), int(0.74 * H)), int(0.034 * H),
                  MUTED, align="center", valign="top", max_lines=3)
    if foot:
        draw_text(img, foot, (mx, int(0.80 * H), W - mx, H - my - int(0.05 * H)), int(0.026 * H), BLUE,
                  align="center", valign="top", max_lines=3)
    draw_text(img, "paperFold", (W - mx - int(0.15 * W), H - my - int(0.04 * H), W - mx, H - my), int(0.026 * H),
              ACCENT, bold=True, align="right", valign="bottom")
    return np.asarray(img)
