"""Render Chinese characters the way the competition glyphs appear to be rendered.

Recipe fitted on training images (see notes): Noto Sans SC, weight 400, size 51.25 px,
8x supersampling, ink bounding box centred, box-downsampled to 64x64.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sic import FONT

SIZE, WEIGHT, SS = 51.25, 400, 8


def guifan_chars(level):
    """通用规范汉字表 level 1 (3,500) or level 2 (3,000), from charsets/level-N.txt."""
    from sic import ROOT
    text = (ROOT / "charsets" / f"level-{level}.txt").read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def bank_chars():
    """Guifan level 1, then level 2, then remaining GB2312; returns (chars, level) with level 1/2/3."""
    chars, levels, seen = [], [], set()
    for level, group in ((1, guifan_chars(1)), (2, guifan_chars(2)), (3, gb2312_chars())):
        for c in group:
            if c not in seen:
                seen.add(c)
                chars.append(c)
                levels.append(level)
    return chars, levels


def gb2312_chars():
    """All 6,763 GB2312 hanzi (level 1 + level 2)."""
    chars = []
    for hi in range(0xB0, 0xF8):
        for lo in range(0xA1, 0xFF):
            try:
                chars.append(bytes([hi, lo]).decode("gb2312"))
            except UnicodeDecodeError:
                pass
    return chars


class Renderer:
    def __init__(self, size=SIZE, weight=WEIGHT, ss=SS):
        self.font = ImageFont.truetype(str(FONT), size * ss)
        self.font.set_variation_by_axes([weight])
        self.ss = ss

    def __call__(self, ch):
        """Return a 64x64 uint8 grayscale glyph (white on black)."""
        n = 64 * self.ss
        img = Image.new("L", (2 * n, 2 * n), 0)
        ImageDraw.Draw(img).text((n, n), ch, fill=255, font=self.font, anchor="mm")
        a = np.asarray(img)
        ys, xs = np.where(a > 0)
        crop = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        out = np.zeros((n, n), np.float32)
        y0, x0 = (n - crop.shape[0]) // 2, (n - crop.shape[1]) // 2
        out[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
        return out.reshape(64, self.ss, 64, self.ss).mean((1, 3)).round().astype(np.uint8)
