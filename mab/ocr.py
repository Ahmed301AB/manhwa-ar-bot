"""Find English lettering on a page: tesseract word boxes grouped into bubbles."""
from __future__ import annotations

import os
import re
import subprocess
import hashlib
import logging
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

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
    r"|better\s+quality|exclusive\s+content|more\s+chapters|fast\s+updates"
    # the reader-site banners and scanlator names that were lettered as if they
    # were dialogue: "Read on our site for more great projects!!", "READ AT
    # MANHWA-FR TO SUPPORT", "Mangatoons Manhwas Manhuas", "AGRCOMICS.COM",
    # "Animated Glitched Rune". A site banner is not a line anyone says.
    r"|read\s+(?:it\s+)?(?:on|at)\s+(?:our|the)\s+(?:site|website|manhwa)"
    r"|for\s+more\s+(?:great\s+)?(?:projects|chapters|comics)"
    r"|mangatoons|agrcomics|animated\s+glitched|manhwa\s*-?\s*(?:fr|top|toons)\b)",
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


def _dedupe_words(words: list[Word]) -> list[Word]:
    """One word, one entry.

    The page is OCR'd in tiles, and a row that crosses a tile edge is read twice:
    chapter 39 page 1 gave "Ihave a second one~" and "to go make" as two blocks
    over the same visual row, which was two reads of one line ("I have to go make
    a second one~"). Two boxes over the same ink are one word, and the higher
    confidence wins.
    """
    kept: list[Word] = []
    for w in sorted(words, key=lambda x: -x.conf):
        dup = False
        for k in kept:
            ix = max(0, min(w.x1, k.x1) - max(w.x0, k.x0))
            iy = max(0, min(w.y1, k.y1) - max(w.y0, k.y0))
            small = min((w.x1 - w.x0) * (w.y1 - w.y0), (k.x1 - k.x0) * (k.y1 - k.y0))
            if small > 0 and (ix * iy) / small > 0.6:
                dup = True
                break
        if not dup:
            kept.append(w)
    return kept


def _same_row_blocks(a: "Block", b: "Block") -> bool:
    """Two blocks over the same row of the same balloon."""
    ox = min(a.x1, b.x1) - max(a.x0, b.x0)
    if ox <= 0:
        return False
    if ox < 0.25 * max(1, min(a.w, b.w)):
        return False
    acy = (a.y0 + a.y1) / 2.0
    bcy = (b.y0 + b.y1) / 2.0
    return abs(acy - bcy) <= 0.5 * max(1, min(a.h, b.h))


def _rebuild_block(group: list["Block"]) -> "Block":
    """One block from several, its words put back in reading order."""
    words = _dedupe_words([w for b in group for w in b.words])
    words.sort(key=lambda w: (w.cy, w.x0))
    rows: list[list[Word]] = []
    for w in words:
        if rows and abs(w.cy - sum(x.cy for x in rows[-1]) / len(rows[-1])) <= max(6, 0.5 * w.h):
            rows[-1].append(w)
        else:
            rows.append([w])
    lines = [" ".join(x.text for x in sorted(r, key=lambda x: x.x0)) for r in rows if r]
    if not lines:
        return group[0]
    return Block(
        lines=lines,
        x0=min(w.x0 for w in words), y0=min(w.y0 for w in words),
        x1=max(w.x1 for w in words), y1=max(w.y1 for w in words),
        conf=sum(w.conf for w in words) / max(1, len(words)), words=words,
    )


def merge_same_row(blocks: list["Block"]) -> list["Block"]:
    """Blocks over one row of one balloon become one block.

    A line read twice is two translation calls and two Arabic lines fighting for
    one bubble. Merged here, before anything is translated or measured.
    """
    used = [False] * len(blocks)
    out: list[Block] = []
    for i, a in enumerate(blocks):
        if used[i]:
            continue
        used[i] = True
        group = [a]
        grew = True
        while grew:
            grew = False
            for j, b in enumerate(blocks):
                if used[j]:
                    continue
                if any(_same_row_blocks(g, b) for g in group):
                    group.append(b)
                    used[j] = True
                    grew = True
        out.append(_rebuild_block(group) if len(group) > 1 else a)
    out.sort(key=lambda b: (b.y0, b.x0))
    return out


def _edit_distance(a: str, b: str, cap: int = 3) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_NUMERICISH = re.compile(r"^[0-9OoIlVv|]+$")
_LOOKALIKE = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1",
                            "V": "7", "v": "7"})


def _numericish(tok: str) -> bool:
    """A token that is digits, or the letters OCR confuses with digits."""
    return bool(tok) and bool(_NUMERICISH.match(tok)) and any(ch.isdigit() for ch in tok)


def _clean_number(tok: str):
    """The token as digits, or None when it is not a number."""
    mapped = tok.translate(_LOOKALIKE)
    return mapped if mapped.isdigit() else None


def _ocr_quad(image: Image.Image, quad, cfg, scale: float = 2.0):
    """One detected line quad, read on its own.

    The page used to go to tesseract in tiles, and a row that crossed a tile edge
    or a stylised letter was simply missed: chapter 39 page 1 lost the first row
    of a balloon ("I have to go make") and the model filled the gap with a number
    that was never there. The detector already knows where every line is, so each
    quad is cropped and read alone. A quad that reads nothing returns None, and
    its balloon keeps its English instead of being lettered from half a sentence.
    """
    x0, y0, x1, y1 = (int(v) for v in tuple(quad)[:4])
    pad = 4
    ax0, ay0 = max(0, x0 - pad), max(0, y0 - pad)
    ax1, ay1 = min(image.width, x1 + pad), min(image.height, y1 + pad)
    if ax1 - ax0 < 10 or ay1 - ay0 < 8:
        return None
    crop = image.crop((ax0, ay0, ax1, ay1)).convert("RGB")
    big = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
                      Image.LANCZOS)
    try:
        words = _run_tsv(big, psm=7)
    except Exception:  # noqa: BLE001 - one line must not lose the page
        return None
    if not words:
        return None
    words = [Word(w.text, w.conf,
                  ax0 + int(w.x0 / scale), ay0 + int(w.y0 / scale),
                  ax0 + int(w.x1 / scale), ay0 + int(w.y1 / scale)) for w in words]
    best = max(w.conf for w in words)
    if best < cfg.min_ocr_conf:
        return None
    words.sort(key=lambda w: w.x0)
    text = " ".join(w.text for w in words).strip()
    if not text:
        return None
    # A number read as "V0" or split into pieces is a number read at the wrong
    # size. The quad's own crop is re-read at 3x and the high-resolution read
    # wins whenever it comes back as clean digits: chapter 40 p11 sent
    # "V0 JAPANESE COCKROACHES NORMALLY ALSO FAT HUMANS 7" and the balloon came
    # out with a 0 at one end and a 7 at the other.
    toks = text.split()
    if any(_numericish(t) for t in (toks[:1] + toks[-1:])):
        try:
            big = image.crop((ax0, ay0, ax1, ay1)).convert("RGB")
            big = big.resize((max(1, int(big.width * 3.0)), max(1, int(big.height * 3.0))),
                             Image.LANCZOS)
            hi = " ".join(w.text for w in sorted(_run_tsv(big, psm=7), key=lambda w: w.x0)).strip()
        except Exception:  # noqa: BLE001 - the 2x read still stands
            hi = ""
        hi_toks = hi.split()
        _unclean = False
        if hi_toks:
            fixed = list(toks)
            for j, tok in enumerate(toks):
                if not _numericish(tok):
                    continue
                # only a token that carries a lookalike letter is re-read: a
                # clean "17" must never be replaced by a smaller read ("17" -> "7"
                # was what an unconditional re-read did on chapter 40 p11)
                if not any(ch in "OoIlVv|" for ch in tok):
                    continue
                # the same slot in the high-resolution read
                cand = hi_toks[j] if j < len(hi_toks) else ""
                num = _clean_number(cand) if cand else None
                if num:
                    fixed[j] = num
                    log.info("number read again at 3x: %r -> %r", tok, num)
                else:
                    _unclean = True
                    log.warning("a number-shaped token could not be read cleanly at 3x: "
                                "%r (3x gave %r); the line is left as drawn", tok, cand)
            if _unclean:
                # a wrong number in dialogue is worse than an English balloon
                return None
            text = " ".join(fixed).strip()
    return Block(lines=[text], x0=x0, y0=y0, x1=x1, y1=y1,
                 conf=sum(w.conf for w in words) / len(words), words=words)


def merge_stacked(blocks: list["Block"]) -> list["Block"]:
    """Lines of one balloon become one block.

    The detector returns one quad per line, so a four-line balloon arrives as
    four blocks: four translation calls, and four Arabic lines fighting for one
    bubble. Lines stacked on the same centre, of comparable width, close enough
    vertically, are one balloon's text and are joined top to bottom.
    """
    blocks = sorted(blocks, key=lambda b: (b.y0, b.x0))
    groups: list[list[Block]] = []
    for b in blocks:
        placed = False
        for g in groups:
            last = g[-1]
            gap = b.y0 - last.y1
            lh = max(1, min(last.h, b.h))
            cx1 = (last.x0 + last.x1) / 2.0
            cx2 = (b.x0 + b.x1) / 2.0
            wa, wb = max(1, last.w), max(1, b.w)
            if (gap <= 1.1 * lh and abs(cx1 - cx2) <= 0.35 * max(wa, wb)
                    and min(wa, wb) / max(wa, wb) >= 0.55):
                g.append(b)
                placed = True
                break
        if not placed:
            groups.append([b])
    out = []
    for g in groups:
        if len(g) == 1:
            out.append(g[0])
            continue
        out.append(Block(lines=drop_repeated_lines([x.text for x in g if x.text]),
                         x0=min(x.x0 for x in g), y0=min(x.y0 for x in g),
                         x1=max(x.x1 for x in g), y1=max(x.y1 for x in g),
                         conf=sum(x.conf for x in g) / len(g),
                         words=[w for x in g for w in x.words]))
    out.sort(key=lambda b: (b.y0, b.x0))
    return out


_BLOCK_CACHE: "OrderedDict[tuple, list]" = OrderedDict()
_BLOCK_PAGES = 8


def _blocks_key(image, cfg) -> tuple:
    small = image.convert("L").resize((16, 16))
    return (image.size, hashlib.sha1(small.tobytes()).hexdigest(),
            float(getattr(cfg, "min_ocr_conf", 0) or 0),
            float(getattr(cfg, "ocr_scale", 1.0) or 1.0),
            int(getattr(cfg, "max_blocks_per_page", 0) or 0))


def _freeze(blocks: list["Block"]) -> list[tuple]:
    return [(tuple(b.lines), b.x0, b.y0, b.x1, b.y1, b.conf,
             [(w.text, w.conf, w.x0, w.y0, w.x1, w.y1) for w in b.words])
            for b in blocks]


def _thaw(frozen: list[tuple]) -> list["Block"]:
    out = []
    for lines, x0, y0, x1, y1, conf, words in frozen:
        out.append(Block(lines=list(lines), x0=x0, y0=y0, x1=x1, y1=y1, conf=conf,
                         words=[Word(*w) for w in words]))
    return out


def _norm(t: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", (t or "").lower())


def _same_text(a: str, b: str) -> bool:
    """Two lines that say the same thing, allowing for OCR noise at the edges."""
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    short, long_ = (na, nb) if len(na) <= len(nb) else (nb, na)
    if len(short) >= 8 and (long_.startswith(short) or long_.endswith(short)):
        return True
    return False


def drop_repeated_lines(lines: list[str]) -> list[str]:
    """The same sentence twice in one balloon is one sentence.

    Chapter 40 page 1 lettered "لن أتمكن من إنهاء هذه المعركة في وقت قصير" twice
    inside one bubble: the detector returned the line twice, and joining the
    quads joined both copies. The repeat is dropped here, before it is drawn.
    """
    out: list[str] = []
    for ln in lines:
        if any(_same_text(ln, k) for k in out):
            log.info("dropped a repeated line inside one block: %r", ln[:40])
            continue
        out.append(ln)
    return out


def _iou_boxes(a, b) -> float:
    ix = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    if inter == 0:
        return 0.0
    union = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter
    return inter / max(union, 1)


def dedupe_quads(blocks: list["Block"]) -> list["Block"]:
    """Two quads over the same line are one line.

    The detector sometimes returns two boxes over one piece of lettering, and
    joining them put the same sentence in a balloon twice (chapter 40 pages 1
    and 11: the sentence, then the sentence again). The higher-confidence box
    is kept, and a box that overlaps a kept one is dropped.
    """
    kept: list[Block] = []
    for b in sorted(blocks, key=lambda x: -x.conf):
        twin = None
        for k in kept:
            if _iou_boxes(b, k) > 0.35:
                twin = k
                break
            # the same sentence detected twice, with boxes that do not overlap
            # enough for the geometric test
            if _same_text(b.text, k.text) and _iou_boxes(b, k) > 0.05:
                twin = k
                break
        if twin is not None:
            log.info("dropped a duplicate quad %s over %r (kept %r)",
                     (b.x0, b.y0, b.x1, b.y1), (b.text or "")[:30], (twin.text or "")[:30])
            continue
        kept.append(b)
    kept.sort(key=lambda b: (b.y0, b.x0))
    return kept


_DIGITS = re.compile(r"^[0-9]+$")


def glue_digits(blocks: list["Block"]) -> list["Block"]:
    """A number split into pieces is one number.

    The OCR read "70" as two pieces on one row, and the balloon came out as
    "0 ... 7!": the number shredded and out of order. Digit-only quads that sit
    on one row are glued back together, in reading order, before translation.
    """
    out: list["Block"] = []
    for b in sorted(blocks, key=lambda x: (x.y0, x.x0)):
        if _DIGITS.match((b.text or "").strip()):
            twin = None
            for k in out:
                if _DIGITS.match((k.text or "").strip()):
                    cy_a = (b.y0 + b.y1) / 2.0
                    cy_b = (k.y0 + k.y1) / 2.0
                    if abs(cy_a - cy_b) <= 0.6 * max(1, min(b.h, k.h)):
                        twin = k
                        break
            if twin is not None:
                left, right = (b, twin) if b.x0 < twin.x0 else (twin, b)
                twin.lines = [left.text.strip() + right.text.strip()]
                twin.x0 = min(twin.x0, b.x0)
                twin.x1 = max(twin.x1, b.x1)
                twin.words = left.words + right.words
                log.info("glued a split number %r + %r into %r",
                         left.text, right.text, twin.lines[0])
                continue
        out.append(b)
    out.sort(key=lambda b: (b.y0, b.x0))
    return out


def find_blocks(image: Image.Image, cfg) -> list[Block]:
    key = _blocks_key(image, cfg)
    hit = _BLOCK_CACHE.get(key)
    if hit is not None:
        _BLOCK_CACHE.move_to_end(key)
        return _thaw(hit)
    # Every line the detector found is read on its own. This replaces the tiled
    # whole-page pass, which missed rows and glued neighbours together by
    # position; the tile path stays as the fallback for a page the detector
    # cannot read.
    quads: list[tuple] = []
    try:
        from . import detect
        quads = detect.page_quads(image)
    except Exception:  # noqa: BLE001 - the tiled pass below still runs
        quads = []
    if quads:
        blocks = [b for b in (_ocr_quad(image, q, cfg) for q in quads) if b is not None]
        if blocks:
            blocks = merge_stacked(merge_same_row(glue_digits(dedupe_quads(blocks))))
            blocks.sort(key=lambda b: (b.y0, b.x0))
            blocks = blocks[: cfg.max_blocks_per_page]
            _BLOCK_CACHE[key] = _freeze(blocks)
            while len(_BLOCK_CACHE) > _BLOCK_PAGES:
                _BLOCK_CACHE.popitem(last=False)
            return _thaw(_BLOCK_CACHE[key])
    words = ocr_words(image, min_conf=cfg.min_ocr_conf, scale=getattr(cfg, "ocr_scale", 1.0))
    # a row that crosses a tile edge is read twice, and the two reads land on the
    # same ink: one word, one entry, the higher confidence kept
    words = _dedupe_words(words)
    blocks = group_words(words)
    blocks = merge_same_row(blocks)
    blocks.sort(key=lambda b: (b.y0, b.x0))
    return blocks[: cfg.max_blocks_per_page]
