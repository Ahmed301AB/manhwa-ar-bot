"""Approximate dialogue-balloon regions, counted from the page image alone.

This is a *region* count, not a balloon count. Two balloons drawn touching each
other come back as one region, so the number is a lower bound and the report
says so. One balloon drawn as several connected lobes is one region, which is
what a reader calls one balloon.

The model is third-party (letmutex/bubble-pop, Apache-2.0 by its author, and by
the author's own account distilled from SAM 3.1 and trained on web comics and
manga). This repository neither carries nor downloads it: the operator puts the
file where MAB_BUBBLEPOP_ONNX points, or in ~/.cache/manhwa/bubblepop.onnx.
Without it the report falls back to the pipeline's own balloon counter.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image

# the file the operator supplies: the author's float32 export
# (bubble-pop web-demo/assets/model.onnx), checked against this digest when set
SHA256 = "6a3973677f55b4cac1618714e0565af5f41c9a2158068353abd98e115de4e319"
SIZE_W, SIZE_H = 768, 1024
MEAN, STD = 0.449, 0.226
MASK_THRESHOLD = 0.50
MIN_AREA_FRAC = 0.0015      # of the page, so a speck of spray is not a balloon
MIN_SCORE = 0.60
# a region counts as lettered when Arabic ink sits where the page was paper
ARABIC_MIN_PX = 150
ARABIC_MIN_FRAC = 0.002

_session = None
_session_path = ""


def model_path() -> Path:
    """Where the weights are, honouring an explicit override."""
    env = os.environ.get("MAB_BUBBLEPOP_ONNX")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "manhwa" / "bubblepop.onnx"


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(path: Path | None = None) -> Path | None:
    """The weights on disk when they are the pinned file, else None.

    A file that is not the expected one is not used, and a missing model is
    never reported as a page with no balloons: the caller says the count is
    unavailable instead.
    """
    p = path or model_path()
    if not p.exists():
        return None
    if SHA256 and _digest(p) != SHA256:
        return None
    return p


def _session_for(path: Path):
    global _session, _session_path
    if _session is not None and _session_path == str(path):
        return _session
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3
    _session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    _session_path = str(path)
    return _session


def regions(orig: Image.Image, path: Path | None = None) -> list[dict] | None:
    """Dialogue-balloon regions on one page, or None when the model is absent."""
    p = verified(path)
    if p is None:
        return None
    try:
        sess = _session_for(p)
    except Exception:  # noqa: BLE001 - onnxruntime missing or the file is not a model
        return None
    img = orig.convert("RGB")
    w, h = img.size
    scale = min(SIZE_W / w, SIZE_H / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    px, py = (SIZE_W - rw) // 2, (SIZE_H - rh) // 2
    gray = np.asarray(img.convert("L"))
    canvas = np.full((SIZE_H, SIZE_W), 255, np.uint8)
    canvas[py:py + rh, px:px + rw] = np.asarray(
        Image.fromarray(gray).resize((rw, rh), Image.BILINEAR))
    x = ((canvas.astype(np.float32) / 255.0) - MEAN) / STD
    try:
        logits = sess.run(None, {"image": x[None, :, :, None]})[0][0]
    except Exception:  # noqa: BLE001 - a failed inference is "no count", not zero
        return None
    prob = 1.0 / (1.0 + np.exp(-logits.astype(np.float32)))
    mask = prob[py:py + rh, px:px + rw, 0]
    conf = prob[py:py + rh, px:px + rw, 2]
    mask = np.asarray(Image.fromarray(mask).resize((w, h), Image.BILINEAR))
    conf = np.asarray(Image.fromarray(conf).resize((w, h), Image.BILINEAR))
    binary = (mask >= MASK_THRESHOLD).astype(np.uint8)
    min_area = MIN_AREA_FRAC * w * h

    from scipy import ndimage

    lab, n = ndimage.label(binary, structure=np.ones((3, 3), bool))
    out = []
    for i in range(1, n + 1):
        sel = lab == i
        area = int(sel.sum())
        if area < min_area:
            continue
        score = float((mask[sel].mean() + conf[sel].mean()) / 2.0)
        if score < MIN_SCORE:
            continue
        ys, xs = np.nonzero(sel)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        out.append({"box": box, "area": area, "score": score,
                    "mask": sel[box[1]:box[3], box[0]:box[2]]})
    out.sort(key=lambda r: (r["box"][1], r["box"][0]))
    return out


def account(orig: Image.Image, out: Image.Image, rep, number: int = 0,
            path: Path | None = None) -> None:
    """Add one page's regions and their lettering state to the report."""
    regs = regions(orig, path)
    if regs is None:
        rep.regions_available = False
        return
    rep.regions_available = True
    a_o = np.asarray(orig.convert("L")).astype(np.int16)
    a_n = np.asarray(out.convert("L")).astype(np.int16)
    for r in regs:
        x0, y0, x1, y1 = r["box"]
        m = r["mask"]
        if m.shape != (y1 - y0, x1 - x0):
            continue
        was_paper = a_o[y0:y1, x0:x1][m] > 165
        now_dark = a_n[y0:y1, x0:x1][m] < 110
        arabic = int((was_paper & now_dark).sum())
        rep.balloon_regions += 1
        if arabic >= max(ARABIC_MIN_PX, int(ARABIC_MIN_FRAC * r["area"])):
            rep.regions_arabic += 1
        else:
            rep.regions_plain += 1
