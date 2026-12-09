"""Find English lettering on a page: tesseract word boxes grouped into bubbles."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

ALNUM = re.compile(r"[A-Za-z0-9]")

# Credit banners, site headers and anything carrying a link are not dialogue:
# leave them exactly as they are instead of painting Arabic over them.
URLISH = re.compile(
    r"(https?://|www\.|\b[\w-]+\.(?:com|net|org|me|io|cc|xyz|site|to|gg|tv|co|info|link)\b"
    r"|@[\w.-]+\.[a-z]{2,})",
    re.I,
)
CREDITISH = re.compile(
    r"(support\s+us|join\s+(?:our|us)|discord|patreon|ko-?fi|buymeacoffee"
    r"|scanlat|\bscans?\b|translator\s*[:\-]|proofreader|typesetter|\bcleaner\s*[:\-]|redrawer"
    r"|chapters?\s*\d+\s*(?:to|-|\u2013)\s*\d+|latest\s+chapter|new\s+chapter"
    r"|uploaded\s+by|follow\s+us|subscribe"
    # the recruitment panel at the foot of every page of this scan: "WE ARE
    # RECRUITING!" was lettered over it and put Arabic across the artist's
    # credits header. A recruitment ad is not dialogue.
    r"|recruit\w*"
    # the ad strip the scan sits above its pages: "BETTER QUALITY / EXCLUSIVE
    # CONTENT / MORE CHAPTERS / FAST UPDATES" was lettered as if it were
    # dialogue on page 1 of chapter 25.
    r"|better\s+quality|exclusive\s+content|more\s+chapters|fast\s+updates)",
    re.I,
)


def is_credit_or_link(text: str) -> bool:
    """True for scanlation credits, site banners and anything containing a URL."""
    return bool(URLISH.search(text) or CREDITISH.search(text))
TESSERACT = os.environ.get("TESSERACT_CMD", "tesseract")
TILE_H = 1800
TILE_OVERLAP = 150


@dataclass
class Word:
    text: str
    conf: float
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> int:
        return self.y1 - self.y0


@dataclass
class Block:
    lines: list[str] = field(default_factory=list)
    x0: int = 0
    y0: int = 0
    x1: int = 0
    y1: int = 0
    conf: float = 0.0
    words: list[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.lines).strip()

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x1, self.y1

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    def as_dict(self) -> dict:
        return {"text": self.text, "box": list(self.box), "conf": round(self.conf, 1)}


def tesseract_available() -> bool:
    try:
        subprocess.run([TESSERACT, "--version"], capture_output=True, timeout=20, check=True)
        return True
    except Exception:  # noqa: BLE001
        return False


def _run_tsv(image: Image.Image, psm: int = 11) -> list[Word]:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
        path = fh.name
        image.save(path, dpi=(96, 96))
    try:
        env = dict(os.environ, OMP_THREAD_LIMIT="1")
        proc = subprocess.run(
            [TESSERACT, path, "-", "--psm", str(psm), "-l", "eng", "-c", "preserve_interword_spaces=1", "tsv"],
            capture_output=True,
            timeout=180,
            env=env,
        )
        out = proc.stdout.decode("utf-8", "replace")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    words: list[Word] = []
    for row in out.splitlines()[1:]:
        parts = row.split("\t")
        if len(parts) < 12 or parts[0] != "5":
            continue
        text = parts[11].strip()
        if not text or not ALNUM.search(text):
            continue
        try:
            conf = float(parts[10])
            x, y, w, h = (int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9]))
        except ValueError:
            continue
        if conf <= 0 or w <= 1 or h <= 1:
            continue
        words.append(Word(text, conf, x, y, x + w, y + h))
    return words


def _iou(a: Word, b: Word) -> float:
    ix = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    if inter == 0:
        return 0.0
    union = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter
    return inter / max(union, 1)


def ocr_words(image: Image.Image, min_conf: float = 55.0, scale: float = 1.0,
              psm: int = 11) -> list[Word]:
    """OCR the page in horizontal tiles (a 700x8000 strip does not fit in one pass).

    Tesseract cost follows pixel count, so an optional `scale` runs it on a
    smaller copy and maps the word boxes back to page coordinates.
    """
    scale = float(scale or 1.0)
    if scale < 0.999:
        image = image.resize(
            (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
            Image.LANCZOS,
        )
    gray = image.convert("L")
    W, H = gray.size
    words: list[Word] = []
    low: list[Word] = []
    y = 0
    while y < H:
        y1 = min(H, y + TILE_H)
        tile = gray.crop((0, y, W, y1))
        tile_words = _run_tsv(tile, psm=psm)
        # white lettering on a dark panel or a black ad banner: OCR the negative
        # of the dark bands only, so a mostly-white page is not OCRed twice
        tile_arr = np.asarray(tile)
        band = 400
        negatives = 0
        for by in range(0, tile_arr.shape[0], band):
            if negatives >= 6:
                break
            sub = tile_arr[by : by + band]
            if not sub.size or float((sub < 90).mean()) <= 0.30:
                continue
            # White lettering on a black panel is the same lettering as black on
            # white, and the plain pass reads it as nothing or as junk. Every dark
            # band is therefore read inverted too, whether or not the plain pass
            # found something there: gating this on "the plain pass read nothing"
            # is why the narration captions on pages 11 and 12 stayed in English
            # while the OCR logged a confident half-read of one of them.
            negatives += 1
            inv = Image.fromarray(255 - sub)
            cands = []
            for w in _run_tsv(inv):
                w.y0 += by
                w.y1 += by
                if len(w.text.strip(" .-—'")) < 2 or not re.search(r"[A-Za-z]{2,}", w.text):
                    continue
                if any(_iou(w, t) > 0.5 for t in tile_words):
                    continue
                cands.append(w)
            if not cands:
                continue
            # dark artwork produces confident-looking junk, so a shaky word is
            # only taken when it sits on a line with a clearly read one
            sure = [w for w in cands if w.conf >= 85]
            keep = list(sure)
            for w in cands:
                if w in sure or w.conf < 70:
                    continue
                if any(
                    abs(w.cy - a.cy) < 1.3 * max(8, a.h)
                    and w.x0 < a.x1 + 6 * max(8, a.h)
                    and a.x0 < w.x1 + 6 * max(8, a.h)
                    for a in sure
                ):
                    keep.append(w)
            if keep:
                # the plain pass reads white-on-black as fragments ("THIS" next to
                # a confident "UXT)"), and those fragments end up concatenated into
                # the caption we hand the translator. Where the inverted pass read
                # the line, the plain pass's words on that line go.
                lo = min(w.x0 for w in keep)
                hi = max(w.x1 for w in keep)
                cy0 = min(w.cy for w in keep)
                cy1 = max(w.cy for w in keep)
                tile_words = [
                    w for w in tile_words
                    if not (lo - 4 <= w.cx <= hi + 4 and cy0 - 0.6 * max(8, w.h) <= w.cy <= cy1 + 0.6 * max(8, w.h))
                ]
                tile_words.extend(keep)
        for w in tile_words:
            if w.conf < min_conf:
                # kept aside: a word sitting next to a confidently read one is
                # real lettering even when tesseract is unsure. "BODYGUARD?"
                # next to "MISTER" comes back at confidence 16 and used to be
                # dropped, which left the bubble half in English.
                if w.conf >= 10:
                    w.y0 += y
                    w.y1 += y
                    low.append(w)
                continue
            w.y0 += y
            w.y1 += y
            if any(_iou(w, prev) > 0.5 for prev in words[-60:]):
                continue
            words.append(w)
        if y1 >= H:
            break
        y = y1 - TILE_OVERLAP
    if low and words:
        heights = sorted(w.h for w in words)
        med_h = heights[len(heights) // 2]
        for w in low:
            if not re.search(r"[A-Za-z]{3,}", w.text):
                continue
            if any(
                abs(w.cy - a.cy) < 1.2 * med_h
                and w.x0 < a.x1 + 3 * med_h
                and a.x0 < w.x1 + 3 * med_h
                for a in words
            ):
                words.append(w)
    if scale < 0.999:
        back = 1.0 / scale
        for w in words:
            w.x0 = int(round(w.x0 * back))
            w.x1 = int(round(w.x1 * back))
            w.y0 = int(round(w.y0 * back))
            w.y1 = int(round(w.y1 * back))
    return words


def group_words(words: list[Word]) -> list[Block]:
    if not words:
        return []
    words = sorted(words, key=lambda w: (w.y0, w.x0))
    heights = sorted(w.h for w in words)
    med_h = heights[len(heights) // 2]

    lines: list[list[Word]] = []
    for w in words:
        placed = False
        for line in reversed(lines[-6:]):
            lc = sum(x.cy for x in line) / len(line)
            lh = max(x.h for x in line)
            if abs(w.cy - lc) < 0.55 * max(lh, w.h):
                gap = w.x0 - max(x.x1 for x in line)
                if gap < 2.2 * med_h:
                    line.append(w)
                    placed = True
                    break
        if not placed:
            lines.append([w])

    lines.sort(key=lambda ln: min(x.y0 for x in ln))
    line_boxes = []
    for ln in lines:
        ln.sort(key=lambda w: w.x0)
        line_boxes.append(
            {
                "words": ln,
                "text": " ".join(w.text for w in ln),
                "x0": min(w.x0 for w in ln),
                "y0": min(w.y0 for w in ln),
                "x1": max(w.x1 for w in ln),
                "y1": max(w.y1 for w in ln),
            }
        )

    blocks: list[dict] = []
    for lb in line_boxes:
        target = None
        for b in blocks[-8:]:
            vgap = lb["y0"] - b["y1"]
            overlap = min(lb["x1"], b["x1"]) - max(lb["x0"], b["x0"])
            minw = min(lb["x1"] - lb["x0"], b["x1"] - b["x0"])
            if -0.4 * med_h <= vgap <= 1.0 * med_h and overlap > 0.25 * max(minw, 1):
                target = b
                break
        if target is None:
            blocks.append(
                {
                    "lines": [lb["text"]],
                    "words": list(lb["words"]),
                    "x0": lb["x0"],
                    "y0": lb["y0"],
                    "x1": lb["x1"],
                    "y1": lb["y1"],
                }
            )
        else:
            target["lines"].append(lb["text"])
            target["words"].extend(lb["words"])
            target["x0"] = min(target["x0"], lb["x0"])
            target["y0"] = min(target["y0"], lb["y0"])
            target["x1"] = max(target["x1"], lb["x1"])
            target["y1"] = max(target["y1"], lb["y1"])

    out: list[Block] = []
    for b in blocks:
        conf = sum(w.conf for w in b["words"]) / max(len(b["words"]), 1)
        blk = Block(
            lines=b["lines"],
            x0=b["x0"],
            y0=b["y0"],
            x1=b["x1"],
            y1=b["y1"],
            conf=conf,
            words=b["words"],
        )
        text = blk.text
        if len(ALNUM.findall(text)) < 3:
            continue
        if blk.w < 18 or blk.h < 8:
            continue
        out.append(blk)
    return out


def find_blocks(image: Image.Image, cfg) -> list[Block]:
    words = ocr_words(image, min_conf=cfg.min_ocr_conf, scale=getattr(cfg, "ocr_scale", 1.0))
    blocks = group_words(words)
    blocks.sort(key=lambda b: (b.y0, b.x0))
    return blocks[: cfg.max_blocks_per_page]
