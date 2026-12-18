"""Write Arabic into the covered area, right to left, sized to fit."""
from __future__ import annotations

import logging
import numpy as np
import re
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont, features

log = logging.getLogger(__name__)
# a line may be lettered down to this share of the English letter height, and
# no smaller: below it the English stays, because a smear is worse than English
FLOOR_RATIO = 0.55
# ...but the ratio is capped by an absolute floor, in pixels of letter height on
# an 800 px wide page (scaled by the page width). Without the cap a bubble whose
# English is unusually large sets an impossible bar: chapter 37 page 23 has 108
# and 133 px English, which demanded 59 and 73 px of Arabic and refused a
# perfectly readable 48 px line. Without the ratio, small bubbles lose their
# Arabic entirely: a purely absolute floor refused twelve lines on chapter 24
# that had been lettered at 11 to 37 px all along.
FLOOR_PX = 40
# How much English may still be on the page under the rectangle the Arabic is
# about to be painted into, in pixels of lettering dark in both the untouched
# page and the page as it stands. The draw box is grown to the bubble's paper
# and rebuilt from it, and both move the Arabic off the box the erase actually
# cleared: chapter 24 pages 10, 13 and 18 came out with the Arabic squeezed
# into the one clear strip, drawn straight across the English that was never
# erased. The erase gate measures the erase box, so it reports nothing left and
# passes. A couple of letters is the most that may be underneath; past that the
# line keeps its English, which is worse to read than Arabic and far better
# than Arabic on top of English.
LETTER_KEEP_PX = 80
HAS_RAQM = features.check("raqm")
try:  # optional: only needed on Pillow builds without libraqm
    import arabic_reshaper
    from bidi.algorithm import get_display
except Exception:  # noqa: BLE001
    arabic_reshaper = None
    get_display = None

ARABIC_RANGE = re.compile(r"[\u0600-\u06FF]")

# characters the bundled font can draw; anything else becomes tofu boxes
_DISALLOWED = re.compile(
    "[^"
    "\u0600-\u06FF"   # Arabic
    "\u0750-\u077F"
    "\uFB50-\uFDFF"   # Arabic presentation forms
    "\uFE70-\uFEFF"
    "A-Za-z0-9"
    " \u060C\u061B\u061F\u066A\u066B\u066C\u066D"  # Arabic punctuation
    "!\?.,:;'\"\-()\[\]/&%#@*+=_|~$<>\u2026\u2013\u2014\u00AB\u00BB"
    "]"
)


# the bundled Arabic font has no glyph for these ASCII marks, so they would print
# as empty boxes: use the Arabic form of each instead
_PUNCT = {"?": "\u061F", ";": "\u061B", "\u2026": "...", "\u2013": "-", "\u2014": "-"}


_LETTER_NAMES = {
    "ايه", "إيه", "آي", "اي", "بي", "سي", "دي", "جي", "كي", "إل",
    "إم", "كيو", "آر", "إس", "اس", "تي", "يو", "دبليو", "إكس", "اكس", "واي", "زد",
}


def is_transliteration(text: str) -> bool:
    """True when Latin letters were spelled out as Arabic letter names.

    "ATS TFT" comes back as "ايه تي اس تي اذ تي": there is nothing to read and
    it prints as nonsense, so it counts as untranslatable and the block is left
    exactly as drawn.
    """
    toks = [t.strip(".,!?؟؛:\"\'") for t in (text or "").split()]
    return sum(1 for t in toks if t in _LETTER_NAMES) >= 2


def sanitize(text: str) -> str:
    """Drop characters the font has no glyph for (they would print as boxes)."""
    text = "".join(_PUNCT.get(ch, ch) for ch in (text or ""))
    cleaned = _DISALLOWED.sub("", text)
    # a diacritic that is not sitting on a letter (after a space, or at either
    # end) is a stray mark the model left behind: drawn alone it shows up as a
    # floating speck between the words
    # Quranic annotation marks and the small high letters (U+06DC is a tiny seen)
    # are never right in dialogue: drawn on their own they look like a stray "س"
    # floating over the line
    cleaned = re.sub(r"[\u06D6-\u06ED\u0670]", "", cleaned)
    _DIAC = "\u064B-\u065F"
    # the page is read in dialogue, not recited: full vowel marks crowd the line,
    # collide with the bubble's outline and make it harder to read, and the
    # model puts them on every word. Plain MSA spelling is what a manhwa
    # translation carries, so every vowel mark goes.
    cleaned = re.sub(r"[" + _DIAC + r"]", "", cleaned)
    cleaned = re.sub(r"(?<=\s)[" + _DIAC + r"]+", "", cleaned)
    cleaned = re.sub(r"[" + _DIAC + r"]+(?=\s|$)", "", cleaned)
    # a digit glued to an Arabic word is OCR noise ("PAIN2"), not a number
    cleaned = re.sub(r"(?<=[\u0600-\u06FF])\d+|\d+(?=[\u0600-\u06FF])", " ", cleaned)
    # a lone digit left hanging at the end of a full sentence is the OCR reading
    # of a "?" or "!" ("INJURIES?" came back as "INJURIES 2"), never a number
    if len(cleaned.split()) >= 3:
        cleaned = re.sub(r"\s*\d{1,2}$", "", cleaned).strip()
    if ARABIC_RANGE.search(cleaned):
        # the bundled Arabic fonts carry no Latin letters, so a Latin word left
        # inside an Arabic line comes out as empty boxes: drop it and keep the
        # Arabic, which is what the reader needs
        cleaned = re.sub(r"[A-Za-z]+", " ", cleaned)
    # a handful of spellings the model drops the hamza or the alef from; fixing
    # them here keeps the page in proper MSA without another model round
    for wrong, right in _SPELLING:
        cleaned = re.sub(r"(?<![\u0621-\u064A])" + wrong + r"(?![\u0621-\u064A])", right, cleaned)
    # a translation that stops on a comma and then a full stop ("لذا أخبرنا، .")
    # dropped its last word: the reader gets a sentence that dies mid-air, so the
    # orphan punctuation goes
    cleaned = re.sub(r"[\u060C,]\s*[.!?\u061F\u2026]*\s*$", "", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned
_SPELLING = [
    ("انك", "أنك"), ("انه", "أنه"), ("انها", "أنها"), ("انهم", "أنهم"),
    ("انا", "أنا"), ("انت", "أنت"), ("انتم", "أنتم"),
    ("الى", "إلى"), ("الا", "إلا"), ("اول", "أول"), ("اخر", "آخر"),
    ("لدلك", "لذلك"), ("هاذا", "هذا"), ("هاذه", "هذه"), ("هؤلاء", "هؤلاء"),
    ("مسؤل", "مسؤول"), ("شئ", "شيء"), ("بأذن", "بإذن"), ("اذن", "إذن"),
    ("اكثر", "أكثر"), ("اهم", "أهم"), ("افضل", "أفضل"), ("اجل", "أجل"),
    ("ايضا", "أيضًا"), ("اي", "أي"), ("امام", "أمام"), ("امر", "أمر"),
]
LINE_SPACING = 1.32


_FONTS: dict = {}


def _font_for(font_path: str):
    """The font plus its notdef mask, so any character it cannot draw is known."""
    if font_path not in _FONTS:
        try:
            font = ImageFont.truetype(font_path, 24)
            _FONTS[font_path] = (font, bytes(font.getmask("\ue000")))
        except Exception:  # noqa: BLE001 - no font, no claim about glyphs
            _FONTS[font_path] = (None, b"")
    return _FONTS[font_path]


def drop_missing(text: str, font_path: str) -> str:
    """Remove any character the bundled font cannot draw, so no tofu reaches a page."""
    font, notdef = _font_for(font_path)
    if font is None:
        return text
    keep = []
    for ch in text:
        if ch.isspace():
            keep.append(ch)
            continue
        try:
            if bytes(font.getmask(ch)) != notdef:
                keep.append(ch)
        except Exception:  # noqa: BLE001
            continue
    return re.sub(r"\s+", " ", "".join(keep)).strip()


_WORDY = re.compile(r"[\u0600-\u06FF]{2,}")


def fit_for_bubble(text: str) -> str:
    """Return the Arabic worth drawing, or "" when it is fragments, not a sentence.

    Stylised sound effects and logos come back from OCR as noise, and the model
    answers that noise with a couple of stray letters. Painting a bubble for that
    is worse than leaving the artwork alone, so anything that is not at least one
    real Arabic word gets dropped.
    """
    s = sanitize(text or "")
    if not _WORDY.search(s):
        return ""
    words = s.split()
    if sum(len(w) for w in words) < 4:
        return ""
    singles = sum(1 for w in words if len(w) == 1)
    if len(words) > 2 and singles / len(words) >= 0.5:
        return ""  # letter-by-letter noise like "س ي د بليو"
    if len(words) > 1 and sum(len(w) for w in words) / len(words) < 2:
        return ""  # letter-by-letter noise like "س ي د"
    return s


def _shape(text: str) -> str:
    if HAS_RAQM:
        return text
    if arabic_reshaper and get_display and ARABIC_RANGE.search(text):
        return get_display(arabic_reshaper.reshape(text))
    return text


def _draw_args() -> dict:
    if HAS_RAQM:
        return {"direction": "rtl", "language": "ar", "features": ["kern", "liga", "calt"]}
    return {}


def _measure(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> float:
    return draw.textlength(_shape(text), font=font, **_draw_args())


def _split_word(draw: ImageDraw.ImageDraw, word: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Last resort for one very long word: cut it where it stops fitting."""
    parts = []
    while word and _measure(draw, word, font) > width:
        lo, hi = 1, len(word)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _measure(draw, word[:mid], font) <= width:
                lo = mid
            else:
                hi = mid - 1
        parts.append(word[:lo])
        word = word[lo:]
    if word:
        parts.append(word)
    return parts


def wrap(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    width: int,
    break_words: bool = False,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if _measure(draw, trial, font) <= width:
            cur = trial
            continue
        if cur:
            lines.append(cur)
            cur = ""
        if _measure(draw, w, font) > width:
            if not break_words:
                cur = w
                continue
            parts = _split_word(draw, w, font, width)
            lines.extend(parts[:-1])
            cur = parts[-1] if parts else ""
        else:
            cur = w
    if cur:
        lines.append(cur)
    return lines


def fit(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: str,
    box_w: int,
    box_h: int,
    max_size: int = 72,
    min_size: int = 13,
) -> tuple[ImageFont.FreeTypeFont, list[str], int] | None:
    # Whole words first at every size, word-breaking only when no size
    # fits whole: per-size breaking lettered chapter 56 with a word
    # split across lines at a giant size instead of the same words
    # whole a little smaller.
    for break_words in (False, True):
        size = max(min_size, min(max_size, int(box_h / LINE_SPACING)))
        while size >= min_size:
            font = ImageFont.truetype(font_path, size)
            lines = wrap(draw, text, font, box_w, break_words=break_words)
            need_h = int(len(lines) * size * LINE_SPACING)
            widest = max((_measure(draw, ln, font) for ln in lines), default=0)
            if need_h <= box_h and widest <= box_w:
                return font, lines, need_h
            size -= 1
    return None


def fits_readably(text: str, font_path: str, box: tuple[int, int, int, int], min_size: int = 10) -> bool:
    """True when `text` can be lettered at a size a reader can actually read.

    A block that only fits at a few pixels would replace the original lettering
    with a smear, which is worse than leaving the page as the artist drew it.
    """
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 24 or h < 14:
        return False
    scratch = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    return fit(scratch, sanitize(text), font_path, w, h, min_size=min_size) is not None


def _chord(region, y: float) -> int:
    """Widest line that stays inside the ellipse inscribed in `region` at height y.

    A bubble's bounding rectangle is wider than the bubble everywhere except its
    waist, so a line fitted to the rectangle runs out through the ring on the
    first and last lines. The ellipse's chord at each line's own y is the width
    that actually fits.
    """
    rx0, ry0, rx1, ry1 = region
    a = (rx1 - rx0) / 2.0
    b = (ry1 - ry0) / 2.0
    if a <= 0 or b <= 0:
        return 0
    t = 1.0 - ((y - (ry0 + ry1) / 2.0) / b) ** 2
    if t <= 0:
        return 0
    return int(2 * a * (t ** 0.5) * 0.94)


def _enclosed_paper(orig_arr, box, region, pad: int = 30, inset: int = 4):
    """The paper inside the balloon's own outline, as (ox, oy, mask) or None.

    The inner rectangle is not the balloon: a jagged or elliptical bubble holds
    less than its box, so lettering fitted to the box crosses the outline (the
    first line above the top edge, the last one lying on the artwork). The
    interior is the paper the outline closes off from the page's own
    background, and it is found on the untouched page: by the time the Arabic
    is drawn, the paint has taken the outline away inside the box and the
    bubble's paper there joins the panel around it.

    A balloon whose outline is open has no interior to find, and the caller
    keeps the paper window it already had.
    """
    if orig_arr is None or region is None:
        return None
    from scipy import ndimage
    H, W = orig_arr.shape[:2]
    rx0, ry0, rx1, ry1 = (int(v) for v in region)
    ox = max(0, min(rx0, int(box[0])) - pad)
    oy = max(0, min(ry0, int(box[1])) - pad)
    ex = min(W, max(rx1, int(box[2])) + pad)
    ey = min(H, max(ry1, int(box[3])) + pad)
    if ex - ox < 40 or ey - oy < 30:
        return None
    crop = np.asarray(orig_arr[oy:ey, ox:ex]).astype(np.int16)
    light = crop >= 200
    lab, n = ndimage.label(light)
    if not n:
        return None
    edge = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])
    outside = {int(v) for v in np.unique(edge) if v}
    cy = min(max(((ry0 + ry1) // 2) - oy, 0), lab.shape[0] - 1)
    cx = min(max(((rx0 + rx1) // 2) - ox, 0), lab.shape[1] - 1)
    idx = int(lab[cy, cx])
    if idx == 0 or idx in outside:
        sub = lab[max(0, ry0 - oy):max(0, ry1 - oy), max(0, rx0 - ox):max(0, rx1 - ox)]
        sizes = np.bincount(lab.ravel())
        cand = [int(c) for c in np.unique(sub) if c and int(c) not in outside]
        if not cand:
            return None
        idx = max(cand, key=lambda c: int(sizes[c]))
    m = lab == idx
    # Fill the small holes, which are paper noise, and leave the big ones: a
    # drawn stroke inside the balloon is a hole in the paper, and filling it
    # put the mask back over the drawing the smoothness test had just removed
    # (roliascan chapter 33 page 13).
    _ilab, _inum = ndimage.label(~m)
    if _inum:
        _isz = np.bincount(_ilab.ravel())
        for _i in range(1, _inum + 1):
            if _isz[_i] <= 200:
                m = m | (_ilab == _i)
    # The English inside the balloon cuts its paper into one band per line, and
    # a flood from the centre finds one band: that band is the strip a three-line
    # balloon was lettered into. Every band that shares the box's own area is the
    # same balloon's paper, so they are taken together and the lettering between
    # them is filled in.
    _bx0 = max(0, int(box[0]) - ox)
    _by0 = max(0, int(box[1]) - oy)
    _bx1 = min(lab.shape[1], int(box[2]) - ox)
    _by1 = min(lab.shape[0], int(box[3]) - oy)
    if _bx1 - _bx0 > 4 and _by1 - _by0 > 4:
        for _c in np.unique(lab[_by0:_by1, _bx0:_bx1]):
            _c = int(_c)
            if _c and _c != idx and _c not in outside:
                m |= (lab == _c)
        m = ndimage.binary_fill_holes(m)
    # The bands are joined by their own edges, and one dark row between two of
    # them can survive as a slot across the balloon; a rectangle inside the paper
    # that has to hold the box's centre then shrinks to the band under it, which
    # is the same strip by another route. Close the slots inside the balloon's
    # own paper, where the background cannot be reached.
    _kh = max(9, min(61, int(0.2 * max(1, int(box[3]) - int(box[1])))))
    m = ndimage.binary_closing(m, structure=np.ones((_kh, 1)))
    m = ndimage.binary_fill_holes(m)
    if int(m.sum()) < 3000:
        return None
    return ox, oy, ndimage.binary_erosion(m, iterations=max(1, inset))


def _surviving_art(img, win, dark: int = 200, inset: int = 3):
    """Ink that is not paper and is still on the page, in page coordinates.

    The erase has already taken the English off this image, so a mark that is
    still darker than paper inside the balloon is art the reader keeps: a
    sketch, a sound effect, a drawn swoosh. The Arabic may not be laid over it.
    On roliascan chapter 33 page 13 a grey scribble sits across the bottom of a
    balloon and the last Arabic line was drawn on top of it.

    The mask stops short of the balloon's own border, which is dark too, and it
    is measured on the image being drawn on, so what the erase already removed
    is not counted as art.
    """
    if win is None:
        return None
    from scipy import ndimage
    ox, oy, m = win
    arr = np.asarray(img.convert("L"))
    h, w = arr.shape[:2]
    full = np.zeros((h, w), dtype=bool)
    mx0, my0 = max(0, int(ox)), max(0, int(oy))
    mx1, my1 = min(w, int(ox) + m.shape[1]), min(h, int(oy) + m.shape[0])
    if mx1 - mx0 < 8 or my1 - my0 < 8:
        return None
    inner = ndimage.binary_erosion(m[my0 - oy:my1 - oy, mx0 - ox:mx1 - ox],
                                   iterations=max(1, inset))
    # Which way round the art is depends on the balloon's ground. On paper, art
    # is darker than the fill. On a balloon filled with a dark colour (chapter 44
    # of Blade of Retribution: dark blue, white lettering) the fill IS the
    # ground, and "darker than 200" makes the whole balloon art, so the Arabic
    # was refused with "49.8% of the arabic would sit on surviving art". On a
    # dark ground the art is what is brighter than the fill.
    _paper = float(np.median(arr[my0:my1, mx0:mx1][inner])) if inner.any() else 255.0
    if _paper < 110.0:
        _art = (arr[my0:my1, mx0:mx1] > _paper + 60.0) & inner
    else:
        _art = (arr[my0:my1, mx0:mx1] < dark) & inner
    full[my0:my1, mx0:mx1] = _art
    if not full.any():
        return None
    return full


def _clear_of_art(win, art):
    """The same window with the surviving art taken out of its paper."""
    if win is None or art is None:
        return win
    ox, oy, m = win
    h, w = art.shape[:2]
    x0, y0 = max(0, int(ox)), max(0, int(oy))
    x1, y1 = min(w, int(ox) + m.shape[1]), min(h, int(oy) + m.shape[0])
    if x1 - x0 < 8 or y1 - y0 < 8:
        return win
    out = m.copy()
    out[y0 - oy:y1 - oy, x0 - ox:x1 - ox] &= ~art[y0:y1, x0:x1]
    if not out.any():
        return win
    return ox, oy, out


def _paper_window(img, box, grow: float = 2.6):
    """The bubble's own paper around this box, as (ox, oy, mask), or None.

    Text was fitted to the bounding rectangle, so a three-line block ran out of
    a round bubble and landed on the art (chapter 25, pages 2 and 8). The paper
    the bubble is made of is the only honest boundary: this returns the light
    area the box sits in, and the fit shrinks until the letters are inside it.
    """
    from scipy import ndimage
    x0, y0, x1, y1 = (int(v) for v in box)
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    gw, gh = int(w * grow), int(h * grow)
    ax0, ay0 = max(0, cx - gw // 2), max(0, cy - gh // 2)
    ax1, ay1 = min(img.width, cx + gw // 2), min(img.height, cy + gh // 2)
    if ax1 - ax0 < 40 or ay1 - ay0 < 30:
        return None
    crop = img.crop((ax0, ay0, ax1, ay1)).convert("L")
    # the paper is bright and flat; the art behind a bubble is bright in streaks
    # (a hatched wall reads 200+ on every other row) and a plain threshold lets
    # it join the bubble, which made the spill test blind. A median filter
    # averages the streaks away and leaves the paper.
    from PIL import ImageFilter
    a = np.asarray(crop.filter(ImageFilter.MedianFilter(9))).astype(np.int16)
    light = a > 205
    # Bright is not paper: a drawn stroke in a pale colour reads as bright as
    # the balloon it sits in. Paper is flat, a stroke has edges, so paper is the
    # bright area that is also smooth.
    try:
        _raw = np.asarray(crop).astype(np.float32)
        _mean = ndimage.uniform_filter(_raw, size=7)
        _var = ndimage.uniform_filter(_raw * _raw, size=7) - _mean * _mean
        # A balloon filled with a dark colour has no bright paper at all: its
        # fill is the ground, and the lettering on it is what is bright. Read
        # that way round, the mask is the whole balloon instead of the few white
        # glyphs left after the erase, and the Arabic is fitted to the balloon's
        # width instead of a small patch in the middle (chapter 44 of Blade of
        # Retribution, the dark-blue balloon).
        if float(np.median(_raw)) < 110.0:
            _fill = float(np.median(_raw))
            light = (_raw < _fill + 40.0) & (_var < 90.0)
        else:
            light = light & (_var < 90.0)
    except Exception:  # noqa: BLE001 - the brightness mask still stands
        pass
    lab, n = ndimage.label(light)
    if not n:
        return None
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    cyi = min(max(cy - ay0, 0), a.shape[0] - 1)
    cxi = min(max(cx - ax0, 0), a.shape[1] - 1)
    idx = int(lab[cyi, cxi])
    if idx == 0:
        sub = lab[max(0, y0 - ay0):max(0, y1 - ay0), max(0, x0 - ax0):max(0, x1 - ax0)]
        cand = [int(c) for c in np.unique(sub) if c]
        if not cand:
            return None
        idx = max(cand, key=lambda c: sizes[c])
    if sizes[idx] < 0.8 * w * h:
        return None                      # no paper bigger than the text itself
    m = ndimage.binary_fill_holes(lab == idx)
    # keep the letters off the bubble's own outline: "inside the paper" means
    # four pixels inside it, not touching the ring
    return ax0, ay0, ndimage.binary_erosion(m, iterations=4)


def _ink_height(arr, box, dark: int = 140) -> int:
    """Height in pixels of the tallest band of ink in `box`: one line of letters.

    Used to know how big the English was before it was taken off the page, so the
    Arabic that replaces it can be held to a floor instead of shrinking to a
    smear that a reader cannot read (chapter 24 page 2: "هل جاءت لرؤية طبيب؟"
    lettered small at the top of a bubble twice that size).
    """
    if arr is None:
        return 0
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(arr.shape[1], x1), min(arr.shape[0], y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0
    # One line's height, not the block's. A row projection merges two lines of
    # lettering whenever their descenders touch, which made a 200 px two-line box
    # read as "197 px of English letter" and the floor then demanded a line no
    # bubble could hold. Measured per column instead: the longest unbroken
    # vertical run in a column is one line of ink, because the gap between two
    # lines breaks it, and the third quartile of those is the cap height.
    ink = arr[y0:y1, x0:x1] < dark
    if not ink.any():
        return 0
    run = np.zeros(ink.shape[1], dtype=np.int32)
    longest = np.zeros(ink.shape[1], dtype=np.int32)
    for y in range(ink.shape[0]):
        run = (run + 1) * ink[y]
        longest = np.maximum(longest, run)
    runs = longest[longest >= 3]
    if not runs.size:
        return 0
    return int(np.percentile(runs, 75))


def _safe_rect(win, box, limit=None, paper: float = 0.9):
    """The room the bubble's own paper gives this line, as a box to letter into.

    The OCR box is drawn tight around the English, and the Arabic was fitted to
    it: on a bubble with twice that room the translation came out at the
    English's size, in the English's corner, over a rectangle the old covers had
    left behind. The boundary that matters is the paper the bubble is made of,
    so the box grows outward one row or column at a time while what it adds is
    still paper, and never past the bubble's own inside.
    """
    if win is None:
        return box
    ox, oy, m = win
    h, w = m.shape
    x0, y0, x1, y1 = (int(v) for v in box)
    if limit is not None:
        lx0, ly0, lx1, ly1 = (int(v) for v in limit)
        x0, y0 = max(x0, lx0), max(y0, ly0)
        x1, y1 = min(x1, lx1), min(y1, ly1)
    ax0, ay0 = max(0, x0 - ox), max(0, y0 - oy)
    ax1, ay1 = min(w, x1 - ox), min(h, y1 - oy)
    if ax1 - ax0 < 8 or ay1 - ay0 < 8:
        return box

    def row_ok(y, a, b):
        seg = m[y, a:b]
        return bool(seg.size) and float(seg.mean()) >= paper

    def col_ok(x, a, b):
        seg = m[a:b, x]
        return bool(seg.size) and float(seg.mean()) >= paper

    for _ in range(600):
        moved = False
        if ay0 > 0 and row_ok(ay0 - 1, ax0, ax1):
            ay0 -= 1
            moved = True
        if ay1 < h and row_ok(ay1, ax0, ax1):
            ay1 += 1
            moved = True
        if ax0 > 0 and col_ok(ax0 - 1, ay0, ay1):
            ax0 -= 1
            moved = True
        if ax1 < w and col_ok(ax1, ay0, ay1):
            ax1 += 1
            moved = True
        if not moved:
            break
    nx0, ny0, nx1, ny1 = ox + ax0, oy + ay0, ox + ax1, oy + ay1
    if nx1 - nx0 < x1 - x0 or ny1 - ny0 < y1 - y0:
        return box                      # never hand back less room than the box had
    return (nx0, ny0, nx1, ny1)


def _max_rect(mask, step: int = 4):
    """The largest all-True rectangle in `mask`, as (x0, y0, x1, y1) or None.

    The balloon's interior is the boundary the lettering has to live inside, and
    the largest rectangle that fits it is the box the fit should be given. A
    bounding rectangle is not the balloon: its corners are the ring, and a line
    fitted to it runs out through the outline (p1's last word under the bubble,
    p13's first line above it). Searched on a coarse grid, then the caller
    verifies the result by measuring the letters it actually draws.
    """
    h, w = mask.shape
    if h < 8 or w < 8:
        return None
    small = mask[::step, ::step]
    sh, sw = small.shape
    heights = np.zeros(sw, dtype=np.int32)
    best = None
    best_area = 0
    for y in range(sh):
        heights = np.where(small[y], heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for x in range(sw + 1):
            cur = int(heights[x]) if x < sw else 0
            start = x
            while stack and stack[-1][1] > cur:
                sx, shh = stack.pop()
                area = shh * (x - sx)
                if area > best_area:
                    best_area = area
                    best = (sx, y - shh + 1, x, y + 1)
                start = sx
            stack.append((start, cur))
    if best is None:
        return None
    x0, y0, x1, y1 = best
    return (x0 * step, y0 * step, min(w, x1 * step), min(h, y1 * step))


def _paper_rect(win, box, paper: float = 0.98):
    """The largest rectangle inside the paper that still holds the box's centre.

    Used when the lettering spills although the box was fitted to the paper: the
    box was centred on the bubble's edge, and shrinking it only made a smaller
    block on the same edge. This builds the box from the paper instead of from
    the OCR box, so the Arabic cannot sit on the bubble's ring.
    """
    if win is None:
        return box
    ox, oy, m = win
    h, w = m.shape
    x0, y0, x1, y1 = (int(v) for v in box)
    cy = min(max(((y0 + y1) // 2) - oy, 0), h - 1)
    cx = min(max(((x0 + x1) // 2) - ox, 0), w - 1)
    row = m[cy]
    if not row[cx]:
        near = np.nonzero(row)[0]
        if not near.size:
            return box
        cx = int(near[np.argmin(np.abs(near - cx))])
    lo = hi = cx
    while lo > 0 and row[lo - 1]:
        lo -= 1
    while hi < w - 1 and row[hi + 1]:
        hi += 1
    if hi - lo < 8:
        return box
    top = bot = cy
    while top > 0 and m[top - 1, lo:hi].mean() >= paper:
        top -= 1
    while bot < h - 1 and m[bot + 1, lo:hi].mean() >= paper:
        bot += 1
    rect = (ox + lo, oy + top, ox + hi + 1, oy + bot + 1)
    if rect[2] - rect[0] < 20 or rect[3] - rect[1] < 12:
        return box
    return rect


def _layout_box(draw, layout, box):
    """The pixel box every line of `layout` covers, in page coordinates."""
    font, lines, need_h = layout
    x0, y0, x1, y1 = box
    top = y0 + max(0, ((y1 - y0) - need_h) // 2)
    l = t = r = b = None
    for i, ln in enumerate(lines):
        y = top + i * font.size * LINE_SPACING
        bb = draw.textbbox(((x0 + x1) / 2, y), _shape(ln), font=font, anchor="ma")
        l = bb[0] if l is None else min(l, bb[0])
        t = bb[1] if t is None else min(t, bb[1])
        r = bb[2] if r is None else max(r, bb[2])
        b = bb[3] if b is None else max(b, bb[3])
    return (l, t, r, b)


def _spill(draw, layout, box, win) -> float:
    """How much of the drawn lettering lands outside the bubble's paper, 0 to 1.

    The letters themselves are measured, not the box they were fitted to: a
    short line centred in a wide box touches none of the box's empty corners,
    and counting those corners reported a spill on a bubble that was clean.
    """
    if win is None:
        return 0.0
    ox, oy, m = win
    font, lines, need_h = layout
    x0, y0, x1, y1 = box
    top = y0 + max(0, ((y1 - y0) - need_h) // 2)
    scratch = Image.new("L", (m.shape[1], m.shape[0]), 0)
    sd = ImageDraw.Draw(scratch)
    cx = (x0 + x1) / 2.0 - ox
    for i, ln in enumerate(lines):
        y = top + i * font.size * LINE_SPACING - oy
        sd.text((cx, y), _shape(ln), font=font, fill=255, anchor="ma")
    ink = np.asarray(scratch) > 0
    total = int(ink.sum())
    if not total:
        return 0.0
    return int((ink & ~m).sum()) / total


def draw_arabic(
    img,
    box: tuple[int, int, int, int],
    text: str,
    font_path: str,
    bg: tuple[int, int, int],
    region: tuple[int, int, int, int] | None = None,
    number: int = 0,
    ceiling: tuple[int, int, int, int] | None = None,
    orig_arr=None,
    guard_box: tuple[int, int, int, int] | None = None,
) -> bool:
    """Draw `text` centred inside `box`. False when it could not be made to fit.

    `box` is where the letters go and may be as large as the balloon's paper.
    `guard_box` is the tight union of the balloon's word boxes and is the only
    thing the "is any English still here" guard is ever measured on: it holds
    lettering and paper, never the balloon's outline or the art inside it, and
    it must never grow to the balloon.
    """
    x0, y0, x1, y1 = box
    box_w, box_h = x1 - x0, y1 - y0
    text = sanitize(text)
    if box_w < 20 or box_h < 12 or not text.strip():
        return False
    draw = ImageDraw.Draw(img)
    luma = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    fill = (18, 18, 18) if luma > 120 else (245, 245, 245)
    # the ink follows the paper the text is actually going onto, not the colour
    # the caller guessed: a dark value handed in for a white bubble drew white
    # Arabic on white (chapter 25, page 2) and the line was invisible
    try:
        _patch = np.asarray(img.crop((x0, y0, x1, y1)).convert("L"))
        _light = float((_patch > 200).mean()) if _patch.size else 0.0
        if _light >= 0.35:
            fill = (18, 18, 18)
        elif _light <= 0.15:
            fill = (245, 245, 245)
    except Exception:  # noqa: BLE001 - the colour guess above still stands
        pass
    fitted = fit(draw, text, font_path, box_w, box_h, min_size=6, max_size=400)
    if fitted is None:
        # still too long: drop words from the end rather than spill over the art
        words = text.split()
        while len(words) > 1 and fitted is None:
            words = words[:-1]
            fitted = fit(draw, " ".join(words) + " \u2026", font_path, box_w, box_h, min_size=6)
        if fitted is None:
            return False
    if region:
        squeeze = 1.0
        while True:
            font, lines, need_h = fitted
            top = y0 + max(0, (box_h - need_h) // 2)
            over = False
            for i, ln in enumerate(lines):
                ymid = top + (i + 0.5) * font.size * LINE_SPACING
                if _measure(draw, ln, font) > _chord(region, ymid):
                    over = True
                    break
            if not over:
                break
            squeeze -= 0.06
            if squeeze < 0.55:
                break
            smaller = fit(draw, text, font_path, max(20, int(box_w * squeeze)),
                          box_h, min_size=6)
            if smaller is None:
                break
            fitted = smaller
    # the bounding rectangle is not the bubble. Shrink until every line sits on
    # the bubble's own paper; the old fit is measured first so a page that used
    # to spill is named in the log instead of quietly improving.
    win = _paper_window(img, box)
    if win is None:
        log.info("p%d: no paper window for %s, the fit is not held to the paper",
                 number, (x0, y0, x1, y1))
    # the balloon's own inside, found on the untouched page, beats the paper
    # the painted box now sits in: after the paint the bubble's paper and the
    # panel around it are one light area, and a line fitted to that area sits
    # above the balloon's outline and on the drawing below it
    _closed = _enclosed_paper(orig_arr, box, region)
    # On a balloon filled with a dark colour the enclosed paper is the bright
    # lettering itself, not the interior: the mask came out as the glyphs, and
    # the Arabic was fitted to a patch in the middle of the balloon. The flat
    # fill is the paper there, which _paper_window now returns.
    if _closed is not None and orig_arr is not None:
        try:
            _o = np.asarray(orig_arr)
            _ox, _oy = max(0, int(box[0])), max(0, int(box[1]))
            _patch = _o[_oy:int(box[3]), _ox:int(box[2])]
            if _patch.size and float(np.median(_patch)) < 110.0:
                _closed = None
        except Exception:  # noqa: BLE001 - the mask is used as it is
            pass
    if _closed is not None:
        win = _closed
    # Art inside the balloon is not free space. The English has already been
    # erased from this image, so whatever is still darker than paper inside the
    # balloon's paper is a drawing the reader keeps, and the Arabic may not go
    # over it. Taking it out of the mask makes the spill test and the refit
    # stages see it as a wall, which is what it is.
    _art = _surviving_art(img, win)
    if _art is not None:
        _win_clean = _clear_of_art(win, _art)
        _closed_clean = _clear_of_art(_closed, _art)
        if _win_clean is not win or _closed_clean is not _closed:
            log.info("p%d: %d px of art inside the balloon paper, kept clear of: %s",
                     number, int(_art.sum()), (x0, y0, x1, y1))
        win, _closed = _win_clean, _closed_clean
    if ceiling is not None and (win is None or not region):
        # The original English fitted inside its bubble, so the block's own box
        # is a ceiling the Arabic may not cross where the paper cannot be found
        # (a bubble on a white panel) or no bubble was detected at all. Inside a
        # detected bubble the paper itself is the boundary, and the ceiling is
        # what kept a one-line English box a one-line Arabic box in the corner
        # of a bubble with room for more (chapter 24 page 2).
        cx0, cy0, cx1, cy1 = (int(v) for v in ceiling)
        gx = int(0.08 * max(1, cx1 - cx0)) + 2
        gy = int(0.08 * max(1, cy1 - cy0)) + 2
        lim = (cx0 - gx, cy0 - gy, cx1 + gx, cy1 + gy)
        nx0, ny0 = max(x0, lim[0]), max(y0, lim[1])
        nx1, ny1 = min(x1, lim[2]), min(y1, lim[3])
        if nx1 - nx0 >= 20 and ny1 - ny0 >= 12:
            x0, y0, x1, y1 = nx0, ny0, nx1, ny1
            box_w, box_h = x1 - x0, y1 - y0
            fitted = fit(draw, text, font_path, box_w, box_h, min_size=5, max_size=400) or fitted
            if win is not None:
                ox, oy, m = win
                mask = np.zeros_like(m)
                ax0, ay0 = max(0, lim[0] - ox), max(0, lim[1] - oy)
                ax1 = min(m.shape[1], lim[2] - ox)
                ay1 = min(m.shape[0], lim[3] - oy)
                if ax1 > ax0 and ay1 > ay0:
                    mask[ay0:ay1, ax0:ax1] = True
                win = (ox, oy, m & mask)
    if win is not None:
        ox, oy, m = win
        lim = None
        if region:
            lim = (int(region[0]) + 4, int(region[1]) + 4,
                   int(region[2]) - 4, int(region[3]) - 4)
        # Growth needs a detected bubble to grow inside. Without one the paper
        # mask can be the white page around the lettering, and a box grown into
        # it put the Arabic on the bubble's own outline and past it onto the
        # panel (chapter 24 page 10, "سآخذها إن كانت عقارات، ولكن...").
        grown = _safe_rect(win, (x0, y0, x1, y1), lim) if region else (x0, y0, x1, y1)
        if grown != (x0, y0, x1, y1):
            # The light area can be the page around a spiky bubble as easily as
            # the bubble itself, and the interior mask bleeds out through the
            # spikes: growing into either ran the Arabic past the ring on chapter
            # 40 p11. The box may only grow a little past the letters it
            # replaces, which by definition fitted inside the bubble.
            _cx = (x0 + x1) / 2.0
            _cy = (y0 + y1) / 2.0
            _hw = max(1.0, (x1 - x0) * 0.58)
            _hh = max(1.0, (y1 - y0) * 0.58)
            _cap = (int(_cx - _hw), int(_cy - _hh), int(_cx + _hw), int(_cy + _hh))
            grown = (max(grown[0], _cap[0]), max(grown[1], _cap[1]),
                     min(grown[2], _cap[2]), min(grown[3], _cap[3]))
            if grown[2] - grown[0] < 20 or grown[3] - grown[1] < 12:
                grown = (x0, y0, x1, y1)
        if grown != (x0, y0, x1, y1):
            log.info("p%d: box grown to the bubble paper %s -> %s for %r",
                     number, (x0, y0, x1, y1), grown, text[:30])
            x0, y0, x1, y1 = grown
            box = grown
            box_w, box_h = x1 - x0, y1 - y0
            fitted = fit(draw, text, font_path, box_w, box_h, min_size=5, max_size=400) or fitted
        ys, xs = np.nonzero(m)
        if xs.size:
            px0, py0 = ox + int(xs.min()), oy + int(ys.min())
            px1, py1 = ox + int(xs.max()) + 1, oy + int(ys.max()) + 1
            # the OCR box can hang off the bubble; centre the block on the
            # bubble's paper instead of on the box, or shrinking only makes a
            # misplaced line smaller while it stays outside
            box = (max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1))
            # The paper mask is the balloon's inside, and on an untouched page the
            # English cuts it into bands: clipping to one band is the strip a
            # three-line balloon was lettered into. A clip that throws away most
            # of the box is a band, not the balloon, and the box is kept.
            if ((box[2] - box[0] < 0.6 * (x1 - x0))
                    or (box[3] - box[1] < 0.6 * (y1 - y0))):
                box = (x0, y0, x1, y1)
            if box[2] - box[0] >= 20 and box[3] - box[1] >= 12:
                # the drawing below uses x0..y1 and box_w/box_h, so the clip has
                # to move them too or the text is measured in one place and
                # drawn in another
                x0, y0, x1, y1 = box
                box_w, box_h = x1 - x0, y1 - y0
                fitted = fit(draw, text, font_path, box_w, box_h, min_size=5, max_size=400) or fitted
            else:
                box = (x0, y0, x1, y1)
    spill = _spill(draw, fitted, box, win)
    if spill > 0.005:
        # Shrinking around a box that sits on the bubble's edge only makes a
        # smaller block on the same edge. Rebuild the box from the paper first,
        # so the letters are clipped to the bubble's inside, which is what the
        # erase is held to as well.
        rect = _paper_rect(win, (x0, y0, x1, y1))
        if rect != (x0, y0, x1, y1) and ((rect[2] - rect[0] < 0.6 * (x1 - x0))
                                         or (rect[3] - rect[1] < 0.6 * (y1 - y0))):
            # the largest rectangle inside the paper that holds the box's centre
            # is a band whenever the balloon is not rectangular: its rows above
            # and below the widest one are narrower, so the walk stops at the
            # centre band. A rect that is most of the box is the paper; one that
            # is a fraction of it is that band, and the box stands.
            log.info("p%d: paper rect %s is a band inside the balloon, the box stands",
                     number, rect)
            rect = (x0, y0, x1, y1)
        if rect != (x0, y0, x1, y1):
            again = fit(draw, text, font_path, rect[2] - rect[0], rect[3] - rect[1],
                        min_size=5, max_size=400)
            if again is not None:
                x0, y0, x1, y1 = rect
                box = rect
                box_w, box_h = x1 - x0, y1 - y0
                fitted = again
                spill = _spill(draw, fitted, box, win)
                log.info("p%d: box rebuilt inside the bubble paper %s, spill now %.0f%%",
                         number, rect, spill * 100)
    # Fit, never clip. The balloon's inside decides the box: the largest
    # rectangle its paper holds, then smaller rings of it, and the block is
    # fitted to the first one where the letters it would actually draw touch
    # nothing outside. Before this the box came from the quad, the fit followed
    # it, and the clip chopped what hung over the ring, which is how p1's last
    # word ended up under the bubble and p13's first line above it.
    if _closed is not None:
        try:
            _ox, _oy, _m = _closed
            _mr = _max_rect(_m)
            if _mr:
                _mrx0, _mry0, _mrx1, _mry1 = _mr
                _mcx = (_mrx0 + _mrx1) / 2.0
                _mcy = (_mry0 + _mry1) / 2.0
                _pick = None
                for _sc in (1.0, 0.92, 0.84, 0.76, 0.68, 0.6):
                    _hw = (_mrx1 - _mrx0) * _sc / 2.0
                    _hh = (_mry1 - _mry0) * _sc / 2.0
                    _cand = (int(_ox + _mcx - _hw), int(_oy + _mcy - _hh),
                             int(_ox + _mcx + _hw), int(_oy + _mcy + _hh))
                    if _cand[2] - _cand[0] < 20 or _cand[3] - _cand[1] < 12:
                        continue
                    _f2 = fit(draw, text, font_path, _cand[2] - _cand[0],
                              _cand[3] - _cand[1], min_size=5, max_size=400)
                    if _f2 is None:
                        continue
                    _s2 = _spill(draw, _f2, _cand, win)
                    if _pick is None or _s2 < _pick[0]:
                        _pick = (_s2, _cand, _f2)
                    if _s2 <= 0.0:
                        break
                if _pick is not None and _pick[0] < spill:
                    spill, box, fitted = _pick[0], _pick[1], _pick[2]
                    x0, y0, x1, y1 = box
                    box_w, box_h = x1 - x0, y1 - y0
                    log.info("p%d: box refitted inside the balloon paper %s, spill now %.0f%%: %r",
                             number, box, spill * 100, text[:30])
        except Exception as _exc:  # noqa: BLE001 - the stages below still run
            log.warning("p%d: the balloon fit failed: %s", number, _exc)
    if spill > 0.005:
        log.warning("p%d: arabic sat %.0f%% outside the bubble paper, shrinking: %r",
                    number, spill * 100, text[:40])
        squeeze = 1.0
        while spill > 0.005 and squeeze > 0.45:
            squeeze -= 0.05
            smaller = fit(draw, text, font_path, max(20, int(box_w * squeeze)),
                          max(12, int(box_h * squeeze)), min_size=5, max_size=400)
            if smaller is None:
                break
            fitted = smaller
            spill = _spill(draw, fitted, box, win)
        if spill > 0.005:
            log.warning("p%d: still %.0f%% outside at the smallest size that fits: %r",
                        number, spill * 100, text[:40])
    font, lines, need_h = fitted
    # A tall narrow column is the English line width talking, not the
    # balloon: chapter 54 lettered long lines one or two words wide down
    # the middle of a wide balloon and spilled out of its bottom. When
    # the block is many lines and the balloon paper is much wider than
    # the box, refit wider around the paper's centre and keep it only
    # if it spills no more than the narrow fit did.
    if len(lines) >= 4 and win is not None:
        try:
            _ox, _oy, _m = win
            _ys, _xs = np.nonzero(_m)
            if _xs.size:
                _pw = int(_xs.max()) - int(_xs.min()) + 1
                _pcx = _ox + (int(_xs.min()) + int(_xs.max())) / 2.0
                _tw = int(min(_pw * 0.85, box_w * 1.9))
                if _tw > box_w * 1.25:
                    _cand = (int(_pcx - _tw / 2), y0, int(_pcx + _tw / 2), y1)
                    _f2 = fit(draw, text, font_path, _tw, box_h,
                              min_size=5, max_size=400)
                    if _f2 is not None and len(_f2[1]) < len(lines):
                        _s2 = _spill(draw, _f2, _cand, win)
                        if _s2 <= spill + 0.005:
                            box, fitted = _cand, _f2
                            x0, y0, x1, y1 = box
                            box_w, box_h = x1 - x0, y1 - y0
                            font, lines, need_h = fitted
                            spill = _s2
                            log.info("p%d: narrow column widened to %s, %d lines: %r",
                                     number, box, len(lines), text[:30])
        except Exception:  # noqa: BLE001 - the narrow fit still stands
            pass
    # One short word in a big balloon fitted at the largest size the box
    # allows came out as a giant word filling a lobe (chapter 54). The
    # English it replaces is the size the artist chose; Arabic may be a
    # little larger, never multiples of it.
    _en_cap = _ink_height(orig_arr, ceiling) if (orig_arr is not None and ceiling) else 0
    if _en_cap >= 12 and font.size > 3.0 * _en_cap:
        _f3 = fit(draw, text, font_path, box_w, box_h, min_size=5,
                  max_size=max(8, int(3.0 * _en_cap)))
        if _f3 is not None:
            fitted = _f3
            font, lines, need_h = fitted
            log.info("p%d: arabic capped at %d px near the %d px english: %r",
                     number, font.size, _en_cap, text[:30])
    # A translation that only fits at a few pixels replaces readable English
    # with an unreadable smear. The English it replaces is the measure, but only
    # as a floor against a smear: at 70% a small bubble with a long line was
    # refused and got its English back, which is worse than a smaller Arabic in
    # the same bubble. At 55% the line is still lettered at the largest size the
    # bubble's paper allows, and only a line that would come out under that is
    # left as drawn.
    en_h = _ink_height(orig_arr, ceiling) if (orig_arr is not None and ceiling) else 0
    # The smaller of the two guards wins: the ratio protects a small bubble, the
    # absolute floor stops a huge English from demanding more than a reader needs.
    absolute = max(8, int(round(FLOOR_PX * img.width / 800.0)))
    floor = min(int(FLOOR_RATIO * en_h), absolute) if en_h >= 12 else 0
    if en_h >= 12 and floor <= font.size < FLOOR_RATIO * en_h:
        # under the ratio but at or above the absolute cap: the line is lettered
        # because the cap says a bigger English does not need a bigger Arabic.
        # Logged only when it is really lettered, or the note reads as a lie on a
        # line the floor then refuses.
        log.info("p%d: arabic at %d px is %.0f%% of the %d px english, lettered anyway: %r",
                 number, font.size, 100.0 * font.size / max(1, en_h), en_h, text[:40])
    if floor and font.size < floor:
        # Letter it small rather than not at all: chapter 56 lost balloons
        # whose translation existed because this floor refused the draw and
        # the balloon rolled back to English. Small Arabic in the bubble is
        # what the reader asked for; English left behind is the failure.
        log.warning("p%d: arabic at %d px is under the %d px floor, lettered anyway: %r",
                    number, font.size, floor, text[:40])
    if orig_arr is not None:
        # Nothing is painted over English that is still there. Measured inside
        # the rectangle this draw is about to fill, against the untouched page:
        # a pixel dark in both is a stroke of the original lettering, and the
        # Arabic would be laid on top of it.
        try:
            _o = np.asarray(orig_arr)
            _c = np.asarray(img.convert("L"))
            # the guard box, not the draw box: a box wide enough to fit the
            # block counts the balloon's own outline and the art inside it as
            # English and refuses every balloon (31270 px on one page 23
            # balloon). This box holds lettering and paper only.
            _gx0, _gy0, _gx1, _gy1 = (guard_box if guard_box is not None
                                      else (x0, y0, x1, y1))
            _sx0, _sy0 = max(0, int(_gx0)), max(0, int(_gy0))
            _sx1, _sy1 = min(_c.shape[1], int(_gx1)), min(_c.shape[0], int(_gy1))
            if _sx1 - _sx0 >= 8 and _sy1 - _sy0 >= 8:
                _left = ((_o[_sy0:_sy1, _sx0:_sx1] < 120)
                         & (_c[_sy0:_sy1, _sx0:_sx1] < 120))
                _n = int(_left.sum())
                # Count what is letter-shaped, not what is dark: the balloon's
                # border is dark too, and counting it as English fired the
                # whitening on balloons whose letters the erase had already
                # cleared. The border then went white with them.
                _keep = None
                _lab = None
                _n_letters = _n
                try:
                    from scipy import ndimage as _ndi0
                    _lab0, _count0 = _ndi0.label(_left, structure=np.ones((3, 3)))
                    if _count0:
                        _gh0, _gw0 = _left.shape
                        _cand0 = []
                        for _i0, _sl0 in enumerate(_ndi0.find_objects(_lab0), 1):
                            if _sl0 is None:
                                continue
                            _bh0 = _sl0[0].stop - _sl0[0].start
                            _bw0 = _sl0[1].stop - _sl0[1].start
                            _a0 = int((_lab0[_sl0] == _i0).sum())
                            _cand0.append((_i0, _sl0, _bh0, _bw0, _a0,
                                           _a0 / float(max(1, _bh0 * _bw0))))
                        _hs0 = [_c[2] for _c in _cand0 if _c[5] >= 0.12 and _c[4] >= 25]
                        _med0 = (float(np.median(_hs0)) if _hs0
                                 else max(6.0, 0.5 * _gh0))
                        _keep0 = np.zeros(_count0 + 1, dtype=bool)
                        for _i0, _sl0, _bh0, _bw0, _a0, _f0 in _cand0:
                            _in0 = (_sl0[0].start > 0 and _sl0[1].start > 0
                                    and _sl0[0].stop < _gh0 and _sl0[1].stop < _gw0)
                            _keep0[_i0] = (_in0 and _f0 >= 0.08
                                           and _bh0 <= 1.6 * _med0
                                           and _a0 >= 25
                                           and not (_bw0 > 6.0 * _med0 and _f0 < 0.15))
                        _keep = _keep0
                        _lab = _lab0
                        _n_letters = int(_keep0.sum())
                except Exception:  # noqa: BLE001 - fall back to the plain count
                    _keep = None
                    _lab = None
                    _n_letters = _n
                if _n_letters > LETTER_KEEP_PX:
                    # Whiten what the eraser missed instead of refusing the
                    # draw: chapter 56 rolled back 12 translated balloons
                    # here and shipped them in English. The guard box holds
                    # lettering and paper only, so painting its surviving
                    # dark pixels (grown a little for anti-aliased edges)
                    # to paper colour clears the English and the Arabic
                    # goes in on clean paper.
                    # Letters only: a balloon border or a long art line that
                    # crosses the guard box is one big connected shape
                    # spanning the box, while letter strokes are small
                    # separate shapes. Whitening every dark pixel would
                    # eat the border too, so keep only components that
                    # neither span the box nor cover much of it.
                    # Letter-shaped marks only. The guard box is the block
                    # grown four pixels and on a big balloon it also holds the
                    # border and the art: whitening every dark pixel in it took
                    # whole balloon outlines and a sound-effect drawing on
                    # roliascan chapter 33 (10,087 of 12,360 px in one box). A
                    # letter fills a fair share of its own box; a border, a rail
                    # or a drawn swoosh fills two percent of it and runs past the
                    # letters on the line. Measure the line's own letter height
                    # from the marks that are letter-shaped, then whiten only
                    # those.
                    if _keep is not None and _lab is not None:
                        _mask = _keep[_lab]
                    else:
                        _mask = _left.copy()
                    for _ in range(2):
                        _m = _mask.copy()
                        _m[1:, :] |= _mask[:-1, :]
                        _m[:-1, :] |= _mask[1:, :]
                        _m[:, 1:] |= _mask[:, :-1]
                        _m[:, :-1] |= _mask[:, 1:]
                        _mask = _m
                    _arr = np.asarray(img).copy()
                    _region = _arr[_sy0:_sy1, _sx0:_sx1]
                    _region[_mask] = 255
                    _arr[_sy0:_sy1, _sx0:_sx1] = _region
                    img.paste(Image.fromarray(_arr), (0, 0))
                    draw = ImageDraw.Draw(img)
                    log.warning("p%d: %d px of english still inside the box %s, "
                                "whitened and lettered anyway: %r", number, _n,
                                (_sx0, _sy0, _sx1, _sy1), text[:40])
        except Exception:  # noqa: BLE001 - a failed measurement must not eat the draw
            pass
    if _art is not None:
        # Last word on it: the box is a rectangle and the balloon's paper is
        # not, so the fitted letters are measured against the art itself. A
        # balloon that cannot hold its Arabic clear of the drawing goes back to
        # its English, which is the one outcome that damages nothing.
        _over = _spill(draw, fitted, box, (0, 0, ~_art))
        if _over > 0.015:
            log.warning("p%d: %.1f%% of the arabic would sit on surviving art, "
                        "left in english: %r", number, _over * 100, text[:40])
            return False
    y = y0 + max(0, (box_h - need_h) // 2)
    # What the renderer actually paints, measured on the image, so a draw that
    # returns true and lands somewhere else can be told from one that never
    # landed at all. A box given to the renderer is a request, not a result.
    _snap = None
    _pre = None
    if _closed is not None:
        # what the balloon's inside held before this draw, so anything painted
        # outside it can be put back: no drawn pixel may fall outside the
        # balloon, whatever the fit thought
        try:
            _pre = img.crop((_closed[0], _closed[1],
                             _closed[0] + _closed[2].shape[1],
                             _closed[1] + _closed[2].shape[0])).copy()
        except Exception:  # noqa: BLE001 - the clip below is then skipped
            _pre = None
    _p0 = (max(0, x0 - 40), max(0, y0 - 40),
           min(img.width, x1 + 40), min(img.height, y1 + 40))
    try:
        _snap = np.asarray(img.crop(_p0)).astype(np.int16)
    except Exception:  # noqa: BLE001 - the log line below is a diagnostic only
        _snap = None
    for line in lines:
        draw.text(
            ((x0 + x1) / 2, y),
            _shape(line),
            font=font,
            fill=fill,
            anchor="ma",
            **_draw_args(),
        )
        y += int(font.size * LINE_SPACING)
    if _pre is not None:
        try:
            _box2 = (_closed[0], _closed[1],
                     _closed[0] + _closed[2].shape[1], _closed[1] + _closed[2].shape[0])
            _cur = np.asarray(img.crop(_box2))
            _old = np.asarray(_pre)
            _bad = (np.abs(_cur.astype(np.int16) - _old.astype(np.int16)).sum(axis=2) > 0) & ~_closed[2]
            if _bad.any():
                _arr = _cur.copy()
                _arr[_bad] = _old[_bad]
                img.paste(Image.fromarray(_arr), (_box2[0], _box2[1]))
                log.info("p%d: %d px of arabic outside the balloon clipped: %r",
                         number, int(_bad.sum()), text[:30])
        except Exception as exc:  # noqa: BLE001 - a clip that fails never stops a page
            log.warning("p%d: the balloon clip failed: %s", number, exc)
    if _snap is not None:
        try:
            _now = np.asarray(img.crop(_p0)).astype(np.int16)
            _d = (np.abs(_now - _snap).sum(axis=2) > 0)
            if _d.any():
                ys, xs = np.nonzero(_d)
                log.info("p%d: painted %d px at (%d,%d)-(%d,%d), asked for box %s on a %dx%d page",
                         number, int(_d.sum()), _p0[0] + int(xs.min()), _p0[1] + int(ys.min()),
                         _p0[0] + int(xs.max()) + 1, _p0[1] + int(ys.max()) + 1,
                         (x0, y0, x1, y1), img.width, img.height)
            else:
                log.warning("p%d: draw returned true and painted nothing, box %s on a %dx%d page",
                            number, (x0, y0, x1, y1), img.width, img.height)
        except Exception:  # noqa: BLE001
            pass
    return True
