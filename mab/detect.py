"""Tight line quads from a real text detector (PP-OCR DBNet, Apache-2.0).

The tesseract word boxes this repo grew up on are loose. On the Rust pages the
box around a line of dialogue reaches into a character's hair, so every erase
method that trusted the box ended up painting over the drawing. DBNet returns a
quad that hugs the letters, and that quad is the region the erase and the fit
both need.

Nothing here is copied from another project: rapidocr-onnxruntime ships the
Apache-2.0 PP-OCR detection model, and this module only tiles a page, runs it
and maps the polygons back to page coordinates.
"""
from __future__ import annotations

import logging
import time

import numpy as np

log = logging.getLogger(__name__)

# the same tiling the OCR pass uses: a 700x15000 strip does not fit in one pass
TILE_H = 1800
OVERLAP = 150

_engine = None
_cache: dict[int, list[tuple]] = {}


def _get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
    return _engine


def page_quads(image) -> list[tuple]:
    """Every detected line quad on the page, in page coordinates.

    Each entry is ``(x0, y0, x1, y1, text, score)``: the axis-aligned bounds of
    the polygon the detector returned. A detector failure on one tile is logged
    and skipped, so a page is never lost to it.
    """
    key = id(image)
    hit = _cache.get(key)
    if hit is not None:
        return hit
    W, H = image.size
    engine = _get_engine()
    rgb = image.convert("RGB")
    t0 = time.time()
    out: list[tuple] = []
    y = 0
    while y < H:
        y1 = min(H, y + TILE_H)
        tile = np.asarray(rgb.crop((0, y, W, y1)))
        try:
            res, _ = engine(tile)
        except Exception as exc:  # noqa: BLE001 - the page must still render
            log.warning("text detector failed on the tile at y=%d: %s", y, exc)
            res = None
        for item in res or []:
            box, text, score = item[0], item[1], item[2]
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) + y for p in box]
            out.append((min(xs), min(ys), max(xs), max(ys), str(text), float(score)))
        y += TILE_H - OVERLAP
    log.info("text detector: %d line quads on a %dx%d page in %.1f s",
             len(out), W, H, time.time() - t0)
    _cache.clear()  # one page is in flight at a time; keep only the newest
    _cache[key] = out
    return out


def tight_box(image, box, pad: int = 2):
    """The union of the detected quads that belong to ``box``, or None.

    A quad belongs to the box when its centre is inside the box. The union is
    grown by ``pad`` pixels, which covers the antialiased edge of a stroke and
    nothing more: the whole point of the change is that the region stops at the
    letters instead of at whatever the word box happened to include.
    """
    quads = page_quads(image)
    x0, y0, x1, y1 = box
    inside = []
    for q in quads:
        cx = (q[0] + q[2]) / 2.0
        cy = (q[1] + q[3]) / 2.0
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            inside.append(q)
    if not inside:
        return None
    return (max(0, int(min(q[0] for q in inside)) - pad),
            max(0, int(min(q[1] for q in inside)) - pad),
            min(image.width, int(max(q[2] for q in inside)) + pad),
            min(image.height, int(max(q[3] for q in inside)) + pad))
