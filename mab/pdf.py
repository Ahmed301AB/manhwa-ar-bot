"""Cut the long strips into phone-sized PDF pages and write the PDF."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def slice_strip(img: Image.Image, target_ratio: float = 1.45) -> list[Image.Image]:
    """Split a tall strip into pages, cutting where there is no artwork or lettering."""
    w, h = img.size
    target = int(w * target_ratio)
    if h <= target * 1.3:
        return [img]
    gray = np.asarray(img.convert("L"))
    ink = (gray < 110).mean(axis=1)
    pages, y = [], 0
    while h - y > target * 1.35:
        lo, hi = y + int(target * 0.72), min(h, y + int(target * 1.18))
        if hi - lo < 8:
            break
        row_ink = ink[lo:hi]
        calm = np.where(row_ink < 0.004)[0]
        if len(calm):
            best = calm[np.argmin(np.abs(calm + lo - (y + target)))]
            cut = lo + int(best)
        else:
            cut = y + target
        pages.append(img.crop((0, y, w, cut)))
        y = cut
    pages.append(img.crop((0, y, w, h)))
    return pages


def build_pdf(images: list[Image.Image], out_path: str | Path, dpi: int = 110) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not images:
        raise ValueError("no pages to write")
    rgb = [im.convert("RGB") for im in images]
    rgb[0].save(
        out_path,
        "PDF",
        save_all=True,
        append_images=rgb[1:],
        resolution=dpi,
        quality=88,
    )
    return out_path
