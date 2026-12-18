"""Speech balloons from a small ONNX detector, as extra candidates.

The pipeline finds balloons by looking for closed light regions on the page. A
balloon on a dark page, a balloon whose paper is a colour close to the art
behind it, and a balloon whose outline has a gap all fail that test, and the
line inside them is then either lettered into the drawing or left in English.

This adds a second opinion: a detector trained on comic pages that returns a
rectangle wherever it sees a balloon or the lettering inside one. Its boxes are
only ever *added* to the ones the pipeline already has; a box that the current
code already holds is not added again, and nothing is removed. The switch is
`BUBBLE_DETECT=0` (or no model file), which restores today's behaviour exactly.

Model: ogkalu/comic-text-and-bubble-detector, RT-DETR-v2 r50vd fine-tuned on
about 11k manga/webtoon/manhua/western-comic pages. Apache-2.0, so it can be
vendored. The int8 ONNX export is 10.6 MB and runs on onnxruntime's CPU
provider, which is already a dependency here (rapidocr-onnxruntime pulls it in),
so a chapter needs no new framework and no download at run time.
Classes: 0 bubble, 1 text_bubble (lettering inside a balloon), 2 text_free.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "assets/models/detector-v4-s_int8.onnx"

SIZE = 640          # what the model was trained and exported at
OVERLAP = 96        # tiles share this much, so a balloon on a seam is still whole
CONF = 0.35         # below this the boxes are mostly lettering fragments
CLASSES = (0, 1)    # bubble, text_bubble

_session = None
_session_path = ""


def model_path() -> Path | None:
    """Where the model is, or None when the detector is switched off."""
    if (os.environ.get("BUBBLE_DETECT", "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    p = (os.environ.get("BUBBLE_ONNX") or "").strip()
    return Path(p) if p else DEFAULT_MODEL


def available() -> bool:
    p = model_path()
    return p is not None and p.is_file()


def _load(path: Path):
    global _session, _session_path
    if _session is not None and _session_path == str(path):
        return _session
    import onnxruntime as ort

    opts = ort.SessionOptions()
    # one thread per session: the page workers already fill the cores, and a
    # session that grabs them all makes eight pages take turns instead of running
    opts.intra_op_num_threads = int(os.environ.get("BUBBLE_THREADS", "1") or 1)
    opts.log_severity_level = 3
    _session = ort.InferenceSession(str(path), sess_options=opts,
                                    providers=["CPUExecutionProvider"])
    _session_path = str(path)
    return _session


def _tiles(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """640-square tiles over the page, overlapping, so a tall strip is not squashed.

    The export takes exactly 640x640, so a tile is cut square in page pixels and
    handed over as it is: no aspect ratio is stretched and a balloon on a seam is
    whole in the tile next to it.
    """
    step = SIZE - OVERLAP
    xs = [0]
    while xs[-1] + SIZE < w:
        xs.append(min(xs[-1] + step, w - SIZE))
    ys = [0]
    while ys[-1] + SIZE < h:
        ys.append(min(ys[-1] + step, h - SIZE))
    out = []
    for y in ys:
        for x in xs:
            out.append((x, y, min(w, x + SIZE), min(h, y + SIZE)))
    return out


def detect(image: Image.Image, conf: float = CONF) -> list[tuple[int, int, int, int]]:
    """Balloon rectangles on one page, in the page's own pixel coordinates.

    An empty list means the detector is off, missing, or saw nothing; the caller
    keeps whatever it already had either way.
    """
    path = model_path()
    if path is None or not path.is_file():
        return []
    try:
        sess = _load(path)
    except Exception as exc:  # noqa: BLE001 - a missing runtime is not a chapter failure
        log.warning("bubble detector unavailable: %s", exc)
        return []
    img = image.convert("RGB")
    W, H = img.size
    boxes: list[tuple[int, int, int, int]] = []
    for (x0, y0, x1, y1) in _tiles(W, H):
        tile = img.crop((x0, y0, x1, y1))
        tw, th = tile.size
        if (tw, th) != (SIZE, SIZE):
            # only an edge tile is short, and only by the page's own remainder
            tile = tile.resize((SIZE, SIZE), Image.BILINEAR)
        arr = np.asarray(tile, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]
        arr = np.ascontiguousarray(arr)
        try:
            labels, bxs, scores = sess.run(
                None, {"images": arr,
                       "orig_target_sizes": np.array([[tw, th]], dtype=np.int64)})
        except Exception as exc:  # noqa: BLE001
            log.warning("bubble detector failed on a tile at y=%d: %s", y0, exc)
            return boxes
        for lab, box, score in zip(labels[0], bxs[0], scores[0]):
            if float(score) < conf or int(lab) not in CLASSES:
                continue
            bx0, by0, bx1, by1 = (float(v) for v in box[:4])
            # a box that runs off the tile is a balloon cut by the seam: the
            # overlapping tile sees it whole, so this one is dropped
            if by0 <= 1 or by1 >= th - 1:
                continue
            boxes.append((int(round(x0 + bx0)), int(round(y0 + by0)),
                          int(round(x0 + bx1)), int(round(y0 + by1))))
    return _merge(boxes)


def _area(b) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float((x1 - x0) * (y1 - y0))


def _merge(boxes, frac: float = 0.75) -> list[tuple[int, int, int, int]]:
    """Union of boxes that are nearly the same balloon, largest kept."""
    out: list[tuple[int, int, int, int]] = []
    for b in sorted(boxes, key=_area, reverse=True):
        if any(_inter(b, k) >= frac * min(_area(b), _area(k)) for k in out):
            continue
        out.append(b)
    return out


def add_to(regions, boxes, min_frac: float = 0.5):
    """Add detector boxes the page does not already hold.

    `regions` is the pipeline's own list of balloon rectangles. A box counts as
    already held when most of it sits inside one of them, so a balloon the
    pipeline found is never drawn twice, and a detector box that merely overlaps
    one is added only when it is its own balloon.
    """
    added = []
    for b in boxes:
        if any(_inter(b, r) >= min_frac * max(1, _area(b)) for r in regions):
            continue
        added.append(b)
    return added
