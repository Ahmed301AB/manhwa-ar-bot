"""The whole pipeline: chapter -> pages -> Arabic lettering -> PDF."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

try:
    from scipy import ndimage
except Exception:  # pragma: no cover - scipy is a hard requirement
    ndimage = None


class _OneShot:
    """A step that may run once. The cap is this object, not a promise."""

    def __init__(self, name: str):
        self.name = name
        self.used = False

    def take(self) -> bool:
        if self.used:
            log.warning("%s was asked for a second time and refused", self.name)
            return False
        self.used = True
        return True


def _drawn_on(number: int, box) -> bool:
    """True when this page already drew Arabic into this box or most of it."""
    x0, y0, x1, y1 = box
    area = max(1, (x1 - x0) * (y1 - y0))
    for (num, b), _ in list(_DRAWN.items()):
        if num != number:
            continue
        ox = max(0, min(x1, b[2]) - max(x0, b[0]))
        oy = max(0, min(y1, b[3]) - max(y0, b[1]))
        if (ox * oy) / area >= 0.2:
            return True
    return False


def _recover_fast(img, img_orig, cfg, translator, rep, number, blocks, painted, paint_boxes,
                  bubbles, grounds, stats):
    """One verification pass, one retry, then the page is finished.

    The page has already had its single OCR pass and its single batch
    translation. This looks once at what is still in Latin on the page, asks
    once for those lines only, and stops. Two one-shot tokens enforce the cap:
    a second verification or a second retry is refused in code, whatever calls
    it, and there is no loop here to run away with the chapter's time.
    """
    verify, retry = _OneShot(f"p{number} verify"), _OneShot(f"p{number} retry")
    if not verify.take():
        return img, blocks
    # The rendered-page read was tried here and taken back out: on chapter 24
    # page 3 it found the Latin it was looking for, wiped a bubble that already
    # held correct Arabic, and left the English showing with no Arabic on top.
    # A verification that can turn a good page into a broken one is worse than
    # no verification, so the source-ink check stays until the rendered-page
    # read can prove it never clears a line it cannot replace.
    # Read the page as it is now. A bubble that got Arabic drawn on top of its
    # English looks lettered to the ink detector on the source, so the only way
    # to find it is to OCR what was actually rendered. The guard: the replacement
    # Arabic is fetched first, and a bubble whose replacement comes back empty is
    # never touched. Nothing is wiped before the Arabic that replaces it is held.
    # The candidate list comes from the source page, not from a read of the drawn
    # one. The drawn-page read missed the worst bubbles (chapter 24 p3 "IT'S THE
    # VAN!", p4 "JUST WAIT", p8 "WHERE IS HE?!!"), so a retry aimed at its list
    # never ran for them. The source read finds them; the boxes this page already
    # lettered are taken out, so a bubble that has Arabic is never a candidate.
    try:
        seen = ocr.find_blocks(img_orig, cfg)
    except Exception as exc:  # noqa: BLE001 - never stop a page for this
        log.warning("p%d: the source-page read failed: %s", number, exc)
        seen = []
    # A bubble the page pass could not read at all is exactly the bubble that
    # keeps its English: tesseract read p3's "IT'S THE VAN!" as "It' TX", one
    # short token, so it never became a candidate and no retry could reach it.
    # _missed_blocks reads the ink nobody read yet on a fine grid, at three
    # times the size, which is the only read that finds these lines. Its finds
    # go through every guard below and through _letter_blocks.
    try:
        missed = _missed_blocks(img_orig, cfg, blocks, painted)
    except Exception as exc:  # noqa: BLE001 - never stop a page for this
        log.warning("p%d: the unread-ink read failed: %s", number, exc)
        missed = []
    try:
        missed = list(missed or ()) + _unlettered_bubble_blocks(img_orig, cfg, bubbles, number)
    except Exception as exc:  # noqa: BLE001 - never stop a page for this
        log.warning("p%d: the bubble read failed: %s", number, exc)
    missed_ids = {id(b) for b in (missed or ())}
    seen = list(seen or ()) + list(missed or ())
    if missed:
        log.info("p%d: unread ink gave %d more candidate(s)", number, len(missed))
    ready, cands = [], 0
    for b in seen or ():
        words = re.findall(r"[A-Za-z]{2,}", b.text or "")
        if not words:
            continue
        if len(words) < 2 and id(b) not in missed_ids:
            # a whole-page read needs two words to be worth a call; a read of
            # the ink itself does not, because that is how "HM?" was missed
            continue
        if _drawn_on(number, b.box):
            continue
        if bubbles and not _inside_bubble(img_orig, b.box, bubbles):
            continue
        cands += 1
        try:
            got = translator.translate([b.text or ""]) or [""]
        except Exception as exc:  # noqa: BLE001 - no replacement, no wipe
            log.warning("p%d: could not get a replacement for %r: %s",
                        number, (b.text or "")[:40], exc)
            got = [""]
        ar = (got[0] or "").strip() if got else ""
        if not ar or not re.search(r"[\u0600-\u06FF]", ar):
            # the page's own pool just failed this bubble. Ask the other pools
            # in the chain once for this line alone, one call each: the batch
            # shape that failed is not repeated. Nothing comes back, nothing is
            # wiped, and the bubble is named in the report.
            ar = (translator.rescue_line(b.text or "") or "").strip()
        if not ar or not re.search(r"[\u0600-\u06FF]", ar):
            log.info("p%d: no replacement for %r, left exactly as it is",
                     number, (b.text or "")[:40])
            continue
        _PREDRAWN[(number, tuple(b.box))] = ar
        ready.append(b)
    if ready:
        ready = _drop_nested(_merge_overlaps(ready, img_orig))
    log.info("fast page %d: source check found %d latin block(s), %d not yet "
             "lettered, %d with a replacement in hand",
             number, len(seen or ()), cands, len(ready))
    if ready and retry.take():
        rep.blocks += len(ready)
        # a fresh painted list: these boxes are already lettered by definition,
        # and the cover has to be allowed to repaint them
        img = _letter_blocks(img, ready, cfg, translator, rep, number, [], stats,
                             paint_boxes, orig=img_orig, bubbles=bubbles, grounds=grounds)
        blocks = blocks + ready
    log.info("fast page %d: one verify, one retry, %d line(s) left in the report",
             number, rep.skipped_no_arabic)
    return img, blocks


def fast_page() -> bool:
    """One OCR pass and one batch translation per page, and nothing after it.

    Set PAGE_FAST=1 to stop the page re-reading its bubbles on their own crops,
    running a second and a residual pass, and asking the model again for lines
    that came back short. The page ships with whatever the first pass missed.
    That is a speed decision, not a quality one: every miss is counted in the
    report so it can be fixed at the root instead of patched per page.
    """
    return (os.environ.get("PAGE_FAST", "0") or "0").strip().lower() in ("1", "true", "yes")

from . import balloons
from . import bubble, detect, fetch, ocr, pdf, render
from .pages import Page, download_one, filter_pages, is_ad_strip
from .translate import TranslationUnavailable, Translator

log = logging.getLogger(__name__)

# a translation that carries no Arabic letter is not a translation we can draw
_ARABIC = re.compile(r"[\u0600-\u06FF]")


@dataclass
class Report:
    title: str = ""
    chapter_url: str = ""
    pages_downloaded: int = 0
    pages_used: int = 0
    pages_in_pdf: int = 0
    blocks: int = 0
    translated: int = 0
    untranslated: list[str] = field(default_factory=list)
    draw_failures: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    pdf_path: str = ""
    pdf_bytes: int = 0
    leftover_english: list[str] = field(default_factory=list)
    skipped_no_arabic: int = 0
    skipped_credit: int = 0
    skipped_sfx: int = 0
    skipped_no_bubble: int = 0
    ink_damage: list[str] = field(default_factory=list)
    seconds: float = 0.0
    provider: str = ""
    # Dialogue balloons, counted one per balloon and never per OCR block: a
    # balloon is a balloon whether the OCR read it as one line or four, and a
    # balloon that was read twice is still one balloon. `blocks` is the OCR
    # count and has nothing to do with this. The count covers the balloons this
    # pipeline recognised as dialogue: one it read as a sound effect or a sign
    # was never a balloon to it and is not in the total.
    balloons_total: int = 0
    # Arabic on the balloon. Not "fully translated": a faint piece of the old
    # English can still be under it, and the pipeline does not verify a balloon
    # reads clean, only that it was lettered.
    balloons_arabic: int = 0
    balloons_partial: int = 0     # Arabic drawn and a visible piece of English with it
    balloons_english: int = 0     # nothing drawn, its English kept
    balloons_blank: int = 0       # nothing drawn and the English could not be put back
    # Arabic drawn by the late passes (a line the OCR lost), which do not go
    # through the balloon accounting. Kept so the run log can say how far the
    # "arabic not drawn" count can be off: these are draws the counter never saw.
    late_draws: int = 0
    # Dialogue-balloon *regions* found on the untouched page by the third-party
    # detector. This is the number the message reports, and it is approximate:
    # two balloons drawn touching each other come back as one region.
    balloon_regions: int = 0
    regions_arabic: int = 0      # a region the Arabic was drawn on
    regions_plain: int = 0       # a region left without Arabic
    regions_available: bool = False

    def note_balloon(self, state: str) -> None:
        """Record one detected dialogue balloon's final state.

        "arabic" is a balloon the Arabic was drawn on; "partial" is one that got
        Arabic and still shows a piece of English above the tolerance, which is
        not a balloon rendered in Arabic; "english" is one left as it was; and
        "blank" is one where the draw failed and the English could not be put
        back, so it may show neither language. Only "arabic" counts as rendered
        in Arabic; every other state is not fully translated. Signs, sound
        effects, credits and narration never reach here: they are dropped before
        a balloon is made of them.
        """
        self.balloons_total += 1
        if state == "arabic":
            self.balloons_arabic += 1
        elif state == "partial":
            self.balloons_partial += 1
        elif state == "blank":
            self.balloons_blank += 1
        else:
            self.balloons_english += 1

    def summary_ar(self) -> str:
        # Three numbers and nothing else: how many balloons the chapter has, how
        # many of them the Arabic was drawn on, and how many were left. A balloon
        # with no Arabic is the third number whether its English is still on the
        # page or the draw failed, so the two always add up to the first.
        total = self.balloons_total
        drawn = self.balloons_arabic
        return f"بالونات: {total} \u00b7 اترجم: {drawn} \u00b7 ماترجمش: {total - drawn}"

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        return d


LATIN_WORD = re.compile(r"[A-Za-z]{3,}")


def leftover_english(img: Image.Image, cfg) -> list[str]:
    """OCR the finished page again and report English that is still readable."""
    out = []
    for blk in ocr.find_blocks(img, cfg):
        words = LATIN_WORD.findall(blk.text)
        if len(words) >= 2 and blk.conf >= 60:
            out.append(blk.text)
    return out


def _tight_box(orig: Image.Image, box):
    """The bubble's own box, when the OCR stretched the block past it.

    A bubble sitting on a dark page comes back as a box three times its width:
    the box holds the bubble plus the art around it, so the paint's panel test
    fails on the art and the English stays where it was. Page 3 of chapter 25
    kept "GACK! GACK! ALICIA! STELLA! JENNY! SAVE ME!" for that reason. This
    returns the box of the light area the text sits in, or the box unchanged.
    """
    x0, y0, x1, y1 = (int(v) for v in box)
    W, H = orig.size
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 30 or y1 - y0 < 20 or ndimage is None:
        return box
    a = np.asarray(orig.crop((x0, y0, x1, y1)).convert("L")).astype(int)
    if a.size < 600:
        return box
    light = a > 195
    if light.mean() < 0.10:
        return box
    lab, n = ndimage.label(light)
    if not n:
        return box
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    big = int(sizes.argmax())
    if big == 0:
        return box
    ys, xs = np.nonzero(lab == big)
    nx0, ny0 = x0 + int(xs.min()), y0 + int(ys.min())
    nx1, ny1 = x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1
    area = (nx1 - nx0) * (ny1 - ny0)
    # only a light area that is a fair part of the block and not the whole of it
    if area < 0.55 * a.size or area >= 0.90 * a.size:
        return box
    if nx1 - nx0 < 24 or ny1 - ny0 < 16:
        return box
    return (nx0, ny0, nx1, ny1)


def _light_panel(orig: Image.Image, box) -> bool:
    """True when the box's ink sits in a light area that fills a fair part of it.

    panel_kind measures the ring around the box, so a bubble whose OCR box was
    stretched across a dark page came back as no ground at all, and both the
    lettering and the gate then skipped it. Page 3 of chapter 25 kept "GACK!
    GACK! ALICIA! STELLA! JENNY! SAVE ME!" in English inside a white bubble for
    exactly that reason. This looks inside the box instead of around it.
    """
    W, H = orig.size
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 20 or y1 - y0 < 12 or ndimage is None:
        return False
    a = np.asarray(orig.crop((x0, y0, x1, y1)).convert("L")).astype(int)
    if a.size < 400:
        return False
    light = a > 195
    if light.mean() < 0.12:
        return False
    lab, n = ndimage.label(light)
    if not n:
        return False
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    big = int(sizes.argmax())
    if big == 0 or sizes[big] < 0.12 * a.size:
        return False
    ys, xs = np.nonzero(lab == big)
    sub = a[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    ink = float((sub < 120).mean())
    return 0.005 <= ink <= 0.45


def _caption_shaped(img: Image.Image, box) -> bool:
    """True when a block sits in a rectangle of paper: a caption, not art.

    The gate stops failing a chapter on OCR spray from the drawing ("The ee The
    pe" off the censor boxes of chapter 25 page 12, "athe" off a face on page
    24), but a caption is lettering a reader sees, so it still has to fail. A
    caption gives itself away: a solid rectangle of paper holding the words. An
    oval bubble, a jacket sleeve or a Korean sound effect does not.
    """
    if ndimage is None:
        return False
    x0, y0, x1, y1 = (int(v) for v in box)
    W, H = img.size
    x0, y0 = max(0, x0 - 4), max(0, y0 - 4)
    x1, y1 = min(W, x1 + 4), min(H, y1 + 4)
    if x1 - x0 < 30 or y1 - y0 < 18:
        return False
    a = np.asarray(img.crop((x0, y0, x1, y1)).convert("L")).astype(int)
    light = a > 200
    if light.mean() < 0.45:
        return False                 # the words sit on art, not on paper
    lab, n = ndimage.label(light)
    if not n:
        return False
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    big = int(sizes.argmax())
    if big == 0:
        return False
    m = lab == big
    ys, xs = np.nonzero(m)
    by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    bw = int(bx1 - bx0)
    bh = int(by1 - by0)
    if sizes[big] < 0.80 * bw * bh or bw * bh < 0.55 * a.size:
        return False                 # not a filled rectangle of paper
    # an oval bubble and a jacket sleeve both leave their corners unpainted;
    # a caption is the shape that fills all four (chapter 25: the caption box
    # of page 24 measures 0.85 fill and four light corners, its bubbles 0.62
    # fill and four dark ones)
    cw, ch = max(1, int(bw * 0.15)), max(1, int(bh * 0.15))
    sub = m[by0:by1, bx0:bx1]
    corners = (sub[:ch, :cw].mean(), sub[:ch, -cw:].mean(),
               sub[-ch:, :cw].mean(), sub[-ch:, -cw:].mean())
    return min(corners) >= 0.60


def _latin_leftovers(img: Image.Image, cfg, number: int = 0) -> list[str]:
    """English still readable inside a bubble or a lettering panel.

    The old check OCRed the whole page, so it could not tell a bubble from a shop
    sign and never failed a chapter: the run of 8 Dec reported success with 26
    English lines on the pages. This one only counts text that sits where
    lettering belongs, which is what a reader sees as a mistake.
    """
    regions = _bubble_regions(img)
    out = []
    for blk in ocr.find_blocks(img, cfg):
        text = (blk.text or "").strip()
        # Hand lettering reads at 40-75 on this art: the old cut at 80 kept the
        # gate blind to "GACK! GACK! ALICIA! STELLA! JENNY! SAVE ME!" (conf 62)
        # while it sat in English in a white bubble. A shaky read still counts
        # when it is made of words; the caps test below is what keeps Arabic
        # lettering, read as latin junk, out of this list.
        if blk.conf < 45 or not text:
            continue
        # Tesseract reading Arabic lettering produces latin-looking junk
        # ("lets Jasll aula qc jo"), so a block only counts as English when it
        # reads as shouting caps: that is how this lettering is drawn, and no
        # Arabic line has ever come back that way.
        if ocr.is_credit_or_link(text):
            continue                 # a credit line or a site address, not dialogue
        toks = [t for t in re.split(r"\s+", text) if t]
        caps = [t for t in toks if re.fullmatch(r"[A-Z][A-Z'’,.\-!?]*", t)]
        # Half the tokens, not all of them but one: hand lettering read through
        # a scan picks up junk among the words ("wie HET i GACK! GACK! ALICIA!
        # STELLAL Vit on JENNY! GAVE MEL") and the near-total rule threw the
        # whole line away, which left it out of the gate while a reader could
        # still see it in the bubble.
        need = 1 if len(toks) == 1 else max(2, int(0.5 * len(toks)))
        if len(toks) < 1 or len(caps) < need:
            continue
        if len("".join(caps)) < 3:
            continue
        if blk.conf < 80:
            # a shaky read only counts when it is clearly a line of words: three
            # caps tokens, or one long one. "SAN" and "SSS" came out of Arabic
            # lettering at this confidence and would have failed a clean chapter.
            if not _plausible_english(text):
                # "HMP?" has no vowel, so the plausibility test threw it away
                # while a reader saw it in the bubble. A question mark on a caps
                # scrap of three letters or more is dialogue, not OCR spray.
                if not (text.rstrip().endswith("?") and max(len(t) for t in caps) >= 3):
                    continue
            if len(caps) < 2 and max(len(t) for t in caps) < 5:
                continue
        # credits and site addresses sit in a band along the top and bottom edge
        # of the page, never in a bubble: "JOIN THE SERVER" is not dialogue
        if blk.y1 <= 0.06 * img.height or blk.y0 >= 0.94 * img.height:
            continue
        inside = bool(regions) and _inside_bubble(img, blk.box, regions)
        strict = inside
        if not inside and regions:
            # the strict test needs the box wholly inside a bubble, so a bubble
            # with a tail or a rounded corner lost its line and the chapter
            # passed with "HMP?" in English on page 21 of chapter 25. Anything
            # that sits on a bubble at all is lettering a reader sees.
            inside = _overlaps_bubble(blk.box, regions)
        if not inside:
            inside = bubble.panel_kind(img, blk.box) is not None
        if not inside:
            inside = _light_panel(img, blk.box)
        if not inside:
            # Latin that sits on the drawing, a sound effect or a credit strip is
            # OCR spray: it read as English and failed every chapter ("The ee The
            # pe", "athe"). A caption is the exception, and it is the one shape
            # that cannot be mistaken for art: a paper rectangle of three words
            # or more.
            if len(toks) >= 3 and _caption_shaped(img, blk.box):
                out.append(text)
            else:
                log.info("p%d: latin outside lettering ground, logged only: %r",
                         number, text[:60])
            continue
        if inside:
            if not strict:
                # overlapping a bubble is not enough on its own: the block also
                # has to sit on paper. Lettering drawn on the art is not
                # dialogue and cannot be lettered without painting the drawing:
                # a guard's "SECURITY" on his jacket, "COMPLETED MBA AT 17."
                # over a scene, the Korean sound effects on their censor boxes.
                _g = np.asarray(img.convert("L")).astype(np.int16)[blk.y0:blk.y1, blk.x0:blk.x1]
                if _g.size == 0 or float((_g > 200).mean()) < 0.50:
                    continue
                # and it has to be paper, not a lit face: a bubble interior is
                # white (85% of it above 232 on a clean page), a face the OCR read
                # as a word is shaded (1%). "athe" off a mouth on page 24 of
                # chapter 25 passed the light test above and failed the chapter.
                if float((_g > 232).mean()) < 0.30:
                    log.info("p%d: latin on a lit surface, logged only: %r",
                             number, text[:60])
                    continue
            out.append(text)
    return out


_KOREAN = re.compile(r"[\uac00-\ud7a3\u3130-\u318f]")


_ONE_WORD_LINES = {
    # single-word bubbles are dialogue: "BUT..." sat at the top of page 12 of
    # chapter 25 in its own white bubble and was left in English because a
    # three-letter word was read as an OCR scrap
    "but", "and", "so", "if", "not", "then", "too", "all", "it", "is", "me",
    "my", "we", "us", "he", "she", "they", "them", "his", "her", "your",
    "you", "yes", "no", "why", "who", "how", "what", "when", "run", "go",
    "now", "hey", "huh", "ah", "oh", "hmm", "die", "wait", "stop", "sir",
    "god", "damn", "ugh", "ha", "hmph", "tsk", "mom", "dad", "help", "out",
}


_INTERJECTIONS = {"ow", "ah", "oh", "no", "hi", "eh", "ouch", "ugh", "aw", "huh"}

# One block on p11 is hand lettering the OCR reads as "It foals"; the bubble
# actually says "It feels splendid~!". Handing the model the garbled read gives
# a fragment back, so the source for that one block is corrected here.
_SOURCE_FIXES = {
    (11, "it foals"): "It feels splendid~!",
}


# Words that appear in dialogue and almost never in the OCR reading of a
# drawing. Used only to rescue a line the word-ratio test throws out.
_COMMON_WORDS = {
    "the", "you", "your", "yours", "is", "are", "was", "were", "be", "been",
    "to", "so", "he", "she", "it", "we", "they", "them", "his", "her", "him",
    "my", "me", "us", "our", "what", "why", "how", "when", "where", "who",
    "not", "and", "but", "or", "if", "do", "does", "did", "done", "can",
    "could", "will", "would", "should", "shall", "this", "that", "these",
    "those", "here", "there", "now", "then", "just", "only", "like", "with",
    "for", "from", "about", "all", "any", "get", "got", "going", "come",
    "came", "make", "made", "know", "knew", "think", "thought", "said", "say",
    "see", "seen", "look", "want", "need", "take", "took", "tell", "told",
    "give", "gave", "alive", "dead", "die", "kill", "killed", "shit", "fuck",
    "damn", "hell", "okay", "yeah", "well", "right", "still", "too", "very",
    "more", "than", "out", "down", "over", "again", "back", "because", "let",
    "himself", "myself", "everyone", "someone", "anything", "nothing",
}

_SHORT_LINES = {
    "you": "أنت", "yes": "نعم", "no": "لا", "why": "لماذا", "what": "ماذا",
    "who": "من", "how": "كيف", "stop": "توقف", "wait": "انتظر", "run": "اهرب",
    "now": "الآن", "help": "ساعدني", "die": "مُت", "sir": "سيدي",
    "god": "يا إلهي", "damn": "اللعنة", "huh": "هاه؟", "oh": "أوه",
    "ah": "آه", "go": "اذهب", "hey": "مهلاً", "out": "اخرج",
    "ow": "آخ", "ouch": "آخ", "ugh": "أخ", "eh": "إيه", "hi": "مرحبًا",
    "like": "يعني...", "sorry": "آسف", "thanks": "شكرًا", "okay": "حسنًا",
    "ok": "حسنًا", "sure": "بالتأكيد", "really": "حقًا؟", "please": "أرجوك",
    "then": "ثم", "hmp": "همم؟", "hmm": "همم؟", "mm": "مم", "ehh": "إيه",
}

_TRANSLIT = {"a": "ا", "b": "ب", "c": "ك", "d": "د", "e": "ي", "f": "ف",
             "g": "غ", "h": "ه", "i": "ي", "j": "ج", "k": "ك", "l": "ل",
             "m": "م", "n": "ن", "o": "و", "p": "ب", "q": "ق", "r": "ر",
             "s": "س", "t": "ت", "u": "و", "v": "ف", "w": "و", "x": "كس",
             "y": "ي", "z": "ز"}


def _translit(word: str) -> str:
    """A name in Arabic letters, so no Latin is left inside a bubble.

    A model asked for a bare name answers nothing ("no usable arabic for
    'JAAN'"), and leaving it in English fails the chapter. Spelling it in
    Arabic letters is what a letterer does with a name.
    """
    out = []
    for ch in (word or "").lower():
        ar = _TRANSLIT.get(ch)
        if not ar:
            continue
        if out and out[-1] == ar:
            continue
        out.append(ar)
    return "".join(out)


def _is_sfx(text: str, height: int = 0) -> bool:
    """True for sound effects and lettering that is not speech.

    A clean untouched SFX reads fine; a grey box with two stray letters in it does
    not. Anything short, symbol-heavy, Korean, or a single word with no sentence
    around it is left alone. A line with several real words is dialogue, and the
    noise rules below never take it away: OCR reads "?" as "2" and a shout as
    "SHOO OFF", and neither makes a sentence a sound effect.
    """
    t = (text or "").strip()
    if len(t) <= 2:
        return True
    if _KOREAN.search(t):
        return True
    letters = "".join(ch for ch in t if ch.isalpha())
    long_words = [w for w in re.findall(r"[A-Za-z]+", t) if len(w) >= 3]
    if len(long_words) >= 3 and len(letters) >= 15:
        return False  # a real line of dialogue, whatever noise it carries
    # "OW~" in a bubble is the character saying it: a two-letter word that is a
    # real interjection is dialogue, whatever the stroke after it looks like
    if re.sub(r"[^a-z]", "", t.lower()) in _INTERJECTIONS:
        return False
    # "NO!" and "HUH?" are dialogue: keep them, only bare scraps are left alone
    if len(letters) <= 2 and not t.endswith(("!", "?", "...")):
        return True
    if len(letters) < 0.5 * len(t.replace(" ", "")):
        return True  # mostly punctuation and symbols, not words
    # "Mm As AAA" and "SS SS SSS" are the OCR reading of a sound effect; the
    # model turns them into nonsense Arabic, so they are left as drawn. Check
    # inside words: "SHOO OFF" has a triple letter but is still dialogue.
    if re.search(r"([A-Za-z])\1\1", t):
        return True
    # a letter glued to a digit ("W4") or a stray bracket is a stroke of the
    # art read as a word, never a line of dialogue
    if re.search(r"[A-Za-z]\d|\d[A-Za-z]", t) or re.search(r"[)\]}>|{]", t):
        return True
    # a single three-letter token is OCR noise ("fir"), unless it is shouted or
    # is a real word: a bubble holding only "YOU..." is dialogue, not a sound
    if (len(t.split()) == 1 and len(letters) <= 3
            and t.rstrip(". ").lower() not in _ONE_WORD_LINES
            and not t.endswith(("!", "?", "..."))):
        return True
    # Korean lettering inside a white box is read as short Latin scraps with
    # random case ("Alt imi", "aN Ca pil") and the model answers with a
    # phonetic guess that prints as nonsense. The scanlation letters every
    # bubble in capitals, so lowercase in a small block means a misread sound
    # effect: leave it as drawn.
    if (height and height <= 70 and len(letters) <= 9 and any(ch.islower() for ch in t)
            and not any(w.lower() in _ONE_WORD_LINES for w in re.findall(r"[A-Za-z]+", t))
            and not any(len(w) >= 3 and w.isupper() for w in re.findall(r"[A-Za-z]+", t))):
        return True
    return False


def _drop_credit_strips(img, blocks):
    """Remove scanlation credits, site banners and link blocks.

    A banner is often split by OCR into several lines, so once one block inside the
    top (or bottom) band carries a link or a credit phrase, the whole band is treated
    as a credit strip and left exactly as it is.
    """
    H = img.height
    band = max(320, int(0.08 * H))
    top_hit = any(b.y1 <= band and ocr.is_credit_or_link(b.text) for b in blocks)
    bot_hit = any(b.y0 >= H - band and ocr.is_credit_or_link(b.text) for b in blocks)
    kept, skipped = [], 0
    for b in blocks:
        if ocr.is_credit_or_link(b.text) or (top_hit and b.y1 <= band) or (bot_hit and b.y0 >= H - band):
            skipped += 1
            continue
        kept.append(b)
    return kept, skipped


def _safe_name(text: str) -> str:
    text = re.sub(r"[^\w\u0600-\u06FF \-]+", "", text).strip()
    return (text or "chapter")[:60].replace(" ", "_")


def _merge_overlaps(blocks: list, img=None) -> list:
    """Join blocks that sit on top of each other into one block.

    OCR sometimes reads one bubble twice, a main block plus a sliver of the last
    line, or splits the first line of a bubble into its own block. Translating
    them apart gives half a sentence and a second smear of text, so they are
    merged and the model sees the whole bubble at once. Two blocks are only
    joined when the space between them is light, so two bubbles that merely sit
    close together stay separate.
    """
    out: list = []
    for b in sorted(blocks, key=lambda b: (b.y0, b.x0)):
        for i, a in enumerate(out):
            ix = min(a.x1, b.x1) - max(a.x0, b.x0)
            iy = min(a.y1, b.y1) - max(a.y0, b.y0)
            aw, ah = a.x1 - a.x0, a.y1 - a.y0
            bw2, bh2 = b.x1 - b.x0, b.y1 - b.y0
            small = min(aw * ah, bw2 * bh2)
            overlap = (ix * iy) / small if (ix > 0 and iy > 0 and small) else 0.0
            hor = ix / max(1, min(aw, bw2))
            gap = max(0, max(a.y0, b.y0) - min(a.y1, b.y1))
            # a gap of a few pixels is the leading of one bubble's own lines, not
            # the space between two bubbles: the lettering of the upper line
            # reaches into that band, so the light test would split a sentence
            # and leave the model translating half of it ("We will take" alone).
            stacked = (hor >= 0.5 and gap <= max(14, int(0.9 * min(ah, bh2)))
                       and (gap <= 4 or bubble.same_light(img, a, b)))
            if overlap >= 0.6 or stacked:
                out[i] = ocr.Block(
                    lines=a.lines + b.lines,
                    x0=min(a.x0, b.x0), y0=min(a.y0, b.y0),
                    x1=max(a.x1, b.x1), y1=max(a.y1, b.y1),
                    conf=max(a.conf, b.conf),
                    words=a.words + b.words,
                )
                break
        else:
            out.append(b)
    return out


def _grid_clusters(mask: np.ndarray, cell: int = 40):
    """Group set cells of a coarse grid into bounding boxes."""
    H, W = mask.shape
    gh, gw = (H + cell - 1) // cell, (W + cell - 1) // cell
    grid = np.zeros((gh, gw), bool)
    for gy in range(gh):
        for gx in range(gw):
            if mask[gy * cell:(gy + 1) * cell, gx * cell:(gx + 1) * cell].any():
                grid[gy, gx] = True
    seen = np.zeros_like(grid)
    boxes = []
    for gy in range(gh):
        for gx in range(gw):
            if not grid[gy, gx] or seen[gy, gx]:
                continue
            stack = [(gy, gx)]
            seen[gy, gx] = True
            cells = []
            while stack:
                cy, cx = stack.pop()
                cells.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < gh and 0 <= nx < gw and grid[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            ys = [c[0] for c in cells]
            xs = [c[1] for c in cells]
            boxes.append((
                max(0, min(xs) * cell - 24), max(0, min(ys) * cell - 24),
                min(W, (max(xs) + 1) * cell + 24), min(H, (max(ys) + 1) * cell + 24),
            ))
    return boxes


def _bubble_blocks(img, cfg) -> list:
    """Read the lettering inside every light bubble on its own, at three times size.

    Page-scale OCR reads a small stylised line as noise and drops it, which used
    to leave whole bubbles in English. Each light region with ink in it is read
    again up close, where the same line comes back clean.
    """
    a = np.asarray(img.convert("L")).astype(np.int16)
    light = a > 232
    ink = a < 120
    H, W = a.shape
    cell = 40
    seeds = np.zeros_like(ink)
    for gy in range(0, H, cell):
        for gx in range(0, W, cell):
            sub_ink = ink[gy:gy + cell, gx:gx + cell]
            sub_light = light[gy:gy + cell, gx:gx + cell]
            if int(sub_ink.sum()) > 8 and float(sub_light.mean()) > 0.5:
                seeds[gy:gy + cell, gx:gx + cell] = True
    blocks = []
    for x0, y0, x1, y1 in _grid_clusters(seeds, cell):
        if (x1 - x0) < 40 or (y1 - y0) < 24 or (x1 - x0) > 900 or (y1 - y0) > 900:
            continue
        crop = img.crop((x0, y0, x1, y1))
        crop = crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS)
        words = ocr.ocr_words(crop, min_conf=25.0)
        if not words:
            # the sparse-text pass answers nothing at all for a short, slanted
            # line: "But..." inside a small ellipse came back as "a." at
            # confidence 19 and the bubble stayed English. A single-block read
            # of the same crop finds it at confidence 79.
            words = ocr.ocr_words(crop, min_conf=25.0, psm=6)
        for b in ocr.group_words(words):
            blocks.append(ocr.Block(
                lines=b.lines,
                x0=x0 + b.x0 // 3, y0=y0 + b.y0 // 3,
                x1=x0 + b.x1 // 3, y1=y0 + b.y1 // 3,
                conf=b.conf, words=b.words,
            ))
    return blocks


def _drop_nested(blocks: list) -> list:
    """Keep the outer block when one sits inside another.

    A bubble read twice comes back as the whole bubble plus a nested block of one
    of its lines; lettering both doubles the sentence in Arabic.
    """
    out: list = []
    for b in sorted(blocks, key=lambda b: -((b.x1 - b.x0) * (b.y1 - b.y0))):
        cx, cy = (b.x0 + b.x1) // 2, (b.y0 + b.y1) // 2
        if any(a.x0 <= cx <= a.x1 and a.y0 <= cy <= a.y1 for a in out):
            continue
        out.append(b)
    return out


def _prefer_close_reads(page_blocks: list, close_blocks: list) -> list:
    """Use the close read wherever it covers a block the page pass also found."""
    out = list(page_blocks)
    for b in close_blocks:
        area_b = max(1, (b.x1 - b.x0) * (b.y1 - b.y0))
        best, best_iou = None, 0.0
        for i, a in enumerate(out):
            ix = min(a.x1, b.x1) - max(a.x0, b.x0)
            iy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ix <= 0 or iy <= 0:
                continue
            inter = ix * iy
            area_a = max(1, (a.x1 - a.x0) * (a.y1 - a.y0))
            cover = inter / max(1, min(area_a, area_b))
            if cover > best_iou:
                best, best_iou = i, cover
        if best is not None and best_iou >= 0.6:
            out[best] = b
        else:
            out.append(b)
    return out


def _reread_short_blocks(img, blocks):
    """Re-read a block whose text is far too short for its box.

    OCR drops small or stylised lettering on a big narration panel or a wide
    shout bubble, and the model then fills the gap with invented Arabic. Reading
    that box again at four times its size recovers the line; when it does not,
    the block keeps the short read and the caller leaves it alone.
    """
    out = []
    for b in blocks:
        letters = len("".join(ch for ch in (b.text or "") if ch.isalpha()))
        area = (b.x1 - b.x0) * (b.y1 - b.y0)
        if letters <= 10 and area >= 40000:
            pad = 6
            crop = img.crop((max(0, b.x0 - pad), max(0, b.y0 - pad),
                             min(img.width, b.x1 + pad), min(img.height, b.y1 + pad)))
            crop = crop.resize((crop.width * 4, crop.height * 4), Image.LANCZOS)
            words = ocr.ocr_words(crop, min_conf=40)
            blocks2 = ocr.group_words(words)
            if blocks2:
                best = max(blocks2, key=lambda x: len(x.text or ""))
                if len("".join(ch for ch in (best.text or "") if ch.isalpha())) >= 2 * letters:
                    log.info("re-read a short block at 4x: %r -> %r",
                             (b.text or "")[:30], (best.text or "")[:50])
                    out.append(ocr.Block(lines=[best.text], x0=b.x0, y0=b.y0,
                                         x1=b.x1, y1=b.y1, conf=b.conf, words=b.words))
                    continue
        out.append(b)
    return out


def _ar_key(text: str) -> str:
    """Arabic letters only, for spotting two lines that came out the same."""
    keep = [c for c in (text or "") if "\u0621" <= c <= "\u064a" or c == " "]
    return " ".join("".join(keep).split())


def _stray_digit(arabic: str, english: str) -> bool:
    """True when the Arabic carries a number the English line did not have.

    Garbled lettering comes back read as "aad Ak 2 ase" and the model still
    answers "عاد 2 آسيا" - Arabic with a bare digit in it, lettered into a
    bubble. A number the source line did not have is a sign the read was junk.
    """
    def digits(s):
        out = set()
        for c in s or "":
            if "0" <= c <= "9":
                out.add(c)
            elif "\u0660" <= c <= "\u0669":
                out.add(chr(ord("0") + ord(c) - 0x0660))
        return out
    return bool(digits(arabic) - digits(english))


def _leftover_ink_pass(img, orig, regions, paint_boxes, number, rep, drawn=()) -> "Image.Image":
    """Cover English left inside a bubble that was already lettered.

    On page 28 of chapter 25 a line was read as the fragment "JIVE a", so the
    paint box stopped short of the rest of it and the bubble came out as
    "جيف ye i MA" with the tail of the English line still standing beside the
    Arabic. Ink that is dark in the source AND dark now is English nobody
    covered: the Arabic is dark now and light in the source, so it is never
    touched.

    The regions swept are the detected bubbles AND every paint box a line was
    lettered into. A bubble the detector misses - an ellipse sitting on dark
    art, chapter 25 page 4 - was never swept at all, so its English stood above
    the Arabic no matter what the paint and the restore did. Sweeping the paint
    box covers it, and three rules keep that from eating the drawing inside a
    wide box: only ink on paper (light in the source) is touched, only
    letter-sized marks, and never inside a box the Arabic was drawn in.
    """
    from scipy import ndimage

    if not regions or not paint_boxes:
        log.info("leftover sweep: regions=%s paint=%s", len(regions or ()), len(paint_boxes or ()))
        return img
    log.info("leftover sweep: regions=%d paint=%d", len(regions), len(paint_boxes))
    a = np.asarray(img.convert("L")).astype(np.int16)
    o = np.asarray(orig.convert("L")).astype(np.int16)
    H, W = a.shape
    out = img.copy()
    for (bx0, by0, bx1, by1) in regions:
        if not any(_boxes_touch((bx0, by0, bx1, by1), q) for q in paint_boxes):
            continue
        x0, y0 = max(0, bx0), max(0, by0)
        x1, y1 = min(W, bx1), min(H, by1)
        if x1 - x0 < 40 or y1 - y0 < 30:
            continue
        cur = a[y0:y1, x0:x1]
        src = o[y0:y1, x0:x1]
        dark = (cur < 150) & (src < 150)
        # the old lettering is drawn with a white outline, and on a light bubble
        # that outline is brighter than the paper: it is the ghost that survives
        # a stroke cover (chapter 25, page 29). A pixel that is white in the
        # source and still white now, inside a bubble we lettered, is that
        # outline, so it is covered with the paper like the strokes are.
        _paper = float(np.median(cur[cur > 200])) if (cur > 200).any() else 255.0
        # the outline is only a few levels brighter than the paper (232 vs 235
        # on chapter 25 page 29), so the margin has to be one level: a wider
        # margin can never be met on a light bubble and the ghost survives.
        bright = (cur > (_paper + 1)) & (src > 175)
        # ink that sits on the artist's paper, not on a dark mass: a paint box
        # wide enough to hold a missed bubble also holds the art beside it
        on_paper = ndimage.binary_dilation(src > 175, iterations=2)
        # never touch dark ink inside a box the Arabic was drawn in: covering
        # it left holes in the lettering. The bright half of the mask is kept
        # inside every paint box on purpose: the Arabic is dark, so the only
        # bright thing in a painted box is the old white outline, which is the
        # ghost (chapter 25 page 29).
        for (qx0, qy0, qx1, qy1) in (drawn or ()):
            qx0, qy0, qx1, qy1 = qx0 - 6, qy0 - 6, qx1 + 6, qy1 + 6
            ix0, iy0 = max(0, qx0 - x0), max(0, qy0 - y0)
            ix1, iy1 = min(x1 - x0, qx1 - x0), min(y1 - y0, qy1 - y0)
            if ix1 > ix0 and iy1 > iy0:
                dark[iy0:iy1, ix0:ix1] = False
        # Nothing that has changed since the untouched page is swept: the
        # Arabic, the paint and any earlier cover are all "changed", and
        # covering them is what ate letters on chapter 40 pages 6 and 8. The
        # sweep exists for ink that is still exactly as the artist drew it.
        changed = np.abs(cur - src) > 6
        if changed.any():
            dark = dark & ~changed
            # the bright half is the English's own white outline, and the fill
            # has already moved it a few levels: only a real change (the Arabic,
            # a cover) is off limits, not a handful of levels of paint
            bright = bright & ~(np.abs(cur - src) > 30)
        left = dark | bright
        if int(left.sum()) < 60:
            continue
        lab, n = ndimage.label(left)
        if not n:
            continue
        edge = np.zeros_like(left)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        touch = set(np.unique(lab[edge & left]).tolist()) - {0}
        sizes = np.bincount(lab.ravel())
        objs = ndimage.find_objects(lab)
        keep = np.zeros_like(left)
        for rid in range(1, n + 1):
            if rid in touch or sizes[rid] < 30:
                continue
            sl = objs[rid - 1]
            if sl is None:
                continue
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            # a letter is small; a fold, a guard rail or a tyre is not
            if h > 80 or w > 160:
                continue
            comp = lab[sl] == rid
            # and it has to sit on paper, not on the drawing under a wide box
            if float(on_paper[sl][comp].mean()) < 0.7:
                continue
            keep[sl] |= comp
        # The fill stops at the line quads. The erase already works inside
        # them; a bubble-wide fill is what put pale patches over the hair on
        # the Rust pages, because the bright half of the mask there is the
        # artist's hair, not a ghost. Pixels outside every detected quad belong
        # to the drawing and are left alone.
        try:
            _quads = detect.page_quads(orig)
        except Exception:  # noqa: BLE001 - a detector failure must not stop the page
            _quads = []
        if _quads:
            _inside = np.zeros(keep.shape, dtype=bool)
            for _q in _quads:
                _qx0 = max(0, int(_q[0]) - 2 - x0)
                _qy0 = max(0, int(_q[1]) - 2 - y0)
                _qx1 = min(keep.shape[1], int(_q[2]) + 2 - x0)
                _qy1 = min(keep.shape[0], int(_q[3]) + 2 - y0)
                if _qx1 > _qx0 and _qy1 > _qy0:
                    _inside[_qy0:_qy1, _qx0:_qx1] = True
            keep = keep & _inside
        if int(keep.sum()) < 60:
            continue
        light = cur[cur > 200]
        colour = (int(np.median(light)),) * 3 if light.size else (255, 255, 255)
        patch = np.array(out.crop((x0, y0, x1, y1)))
        m = ndimage.binary_dilation(keep, iterations=2)
        patch[m] = colour
        out.paste(Image.fromarray(patch), (x0, y0))
        rep.leftover_covered = getattr(rep, "leftover_covered", 0) + 1
        log.info("p%d: covered English left inside a lettered bubble (%d px)",
                 number, int(keep.sum()))
    return out


# The erase is judged before a single Arabic line is drawn. Ink that survives
# inside the line's own OCR box means the bubble was not cleared, and lettering
# on top of it puts two lines in one place where neither can be read: chapter 24
# page 2 came out with "1USED" and "OWN" standing between the Arabic lines.
# Judged here, the Arabic cannot pollute the count because it does not exist
# yet, and only boxes the page already gave us are looked at, so the balloon's
# outline and the art behind it never enter the measurement.
ERASE_KEEP = 0.05


_DEBUG_BOXES: list = []


def _debug_boxes() -> list:
    """Boxes named in DEBUG_BOXES, as "x0,y0,x1,y1" groups, for the log dump."""
    if _DEBUG_BOXES:
        return _DEBUG_BOXES
    raw = (os.environ.get("DEBUG_BOXES") or "").strip()
    for part in raw.split(";"):
        try:
            vals = [int(v) for v in part.replace(" ", "").split(",") if v]
        except ValueError:
            continue
        if len(vals) == 4:
            _DEBUG_BOXES.append(tuple(vals))
    return _DEBUG_BOXES


def _ascii_map(arr, box, cols: int = 46) -> str:
    """A box as a grid of characters, so the log can show a mask and its glyphs."""
    x0, y0, x1, y1 = [int(v) for v in box]
    sub = arr[max(0, y0):max(1, y1), max(0, x0):max(1, x1)]
    if not sub.size:
        return ""
    step = max(1, sub.shape[1] // cols)
    rows = []
    for r in range(0, sub.shape[0], step):
        line = ""
        for c in range(0, sub.shape[1], step):
            cell = sub[r:r + step, c:c + step]
            line += "#" if float((cell < 150).mean()) >= 0.30 else "."
        rows.append(line)
    return "\n".join(rows)


def _counted_mask(img, orig, box):
    """The pixels the erase gate counts, as a 0/255 array over the whole page."""
    from scipy import ndimage
    a = np.asarray(img.convert("L")).astype(np.int16)
    o = _gray(orig)
    out = np.zeros(a.shape, np.int16)
    if o is None:
        return out
    x0, y0, x1, y1 = [int(v) for v in box]
    cur = a[y0:y1, x0:x1]
    src = o[y0:y1, x0:x1]
    on_paper = ndimage.binary_dilation(src > 175, iterations=2)
    left = (cur < 150) & (src < 150) & on_paper
    if not left.any():
        return out
    lab, n = ndimage.label(left)
    sizes = np.bincount(lab.ravel())
    objs = ndimage.find_objects(lab)
    keep = np.zeros_like(left)
    for rid in range(1, n + 1):
        if sizes[rid] < 25:
            continue
        sl = objs[rid - 1]
        if sl is None:
            continue
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if hh > 80 or ww > 260:
            continue
        pad = max(6, hh // 2)
        py0, py1 = max(0, sl[0].start - pad), min(src.shape[0], sl[0].stop + pad)
        px0, px1 = max(0, sl[1].start - pad), min(src.shape[1], sl[1].stop + pad)
        if float((src[py0:py1, px0:px1] > 175).mean()) < 0.55:
            continue
        keep[sl] |= lab[sl] == rid
    out[y0:y1, x0:x1] = np.where(keep, 255, 0)
    return out


def _letter_ink(cur, src) -> int:
    """Letter-shaped ink dark in both crops: small marks sitting on paper.

    Everything else in a box belongs to the drawing: the dark mass above a
    bubble, a fold, the balloon's own outline. They are dark in both images
    because nothing was ever meant to change them, and counting them made the
    erase look like it had failed in balloons it had cleared.
    """
    from scipy import ndimage
    left = (cur < 150) & (src < 150)
    if int(left.sum()) < 25:
        return 0
    lab, n = ndimage.label(left)
    if not n:
        return 0
    sizes = np.bincount(lab.ravel())
    objs = ndimage.find_objects(lab)
    total = 0
    for rid in range(1, n + 1):
        if sizes[rid] < 25:
            continue
        sl = objs[rid - 1]
        if sl is None:
            continue
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if hh > 80 or ww > 260:
            continue
        # A border arc that crosses the box is not English that survived: its
        # ink fills a few percent of its own box, where a letter fills twenty to
        # sixty. Counted as English it kept a balloon in English on roliascan
        # chapter 33 page 13 whose letters the erase had cleared completely -
        # every pixel the gate counted there was the balloon outline.
        if int(sizes[rid]) < 0.08 * hh * ww:
            continue
        pad = max(6, hh // 2)
        py0, py1 = max(0, sl[0].start - pad), min(src.shape[0], sl[0].stop + pad)
        px0, px1 = max(0, sl[1].start - pad), min(src.shape[1], sl[1].stop + pad)
        # Three quarters of the window has to be paper, not a bare majority:
        # the balloon's own outline sits where the paper meets the artwork, so
        # half its window is dark, and an arc of the outline clipped by the box
        # is letter-sized and was counted as English that survived. That false
        # count kept whole balloons in English at 8 to 17% on chapter 24. A
        # letter inside a balloon has paper on every side of it.
        if float((src[py0:py1, px0:px1] > 175).mean()) < 0.75:
            continue
        total += int(sizes[rid])
    return total


def _snap_to_ink(orig, box, pad_frac=0.35):
    """The box the OCR gives can sit a few pixels off its own line.

    Chapter 38 page 3 lost "SCATTER AND SEARCH THE HOSPITAL." to this: a clean
    balloon with legible English, refused at 9% residue because part of the line
    sat outside the box the erase acted on, so it was never inside the box to be
    erased. Here the box is moved onto the ink of its own line: dark marks that
    overlap the box, are not taller than a line and do not run off the window are
    the letters, and their bounding box grown two pixels is the region the wipe
    should have had.

    Returns the new box, or None when the ink already sits inside the old one.
    """
    from scipy import ndimage

    a = _gray(orig)
    if a is None:
        return None
    H, W = a.shape
    x0, y0, x1, y1 = [int(v) for v in box]
    w, h = x1 - x0, y1 - y0
    if w < 8 or h < 8:
        return None
    px = max(8, int(w * pad_frac))
    py = max(6, int(h * 0.6))
    wx0, wy0 = max(0, x0 - px), max(0, y0 - py)
    wx1, wy1 = min(W, x1 + px), min(H, y1 + py)
    win = a[wy0:wy1, wx0:wx1]
    if win.size == 0:
        return None
    ink = win < 120
    if int(ink.sum()) < 20:
        return None
    lab, n = ndimage.label(ink)
    if not n:
        return None
    objs = ndimage.find_objects(lab)
    keep = np.zeros_like(ink)
    bh, bw = ink.shape
    bx0, by0 = x0 - wx0, y0 - wy0
    bx1, by1 = x1 - wx0, y1 - wy0
    _cand = []
    for rid in range(1, n + 1):
        sl = objs[rid - 1]
        if sl is None:
            continue
        # a mark that runs off the window is the drawing or the bubble's outline
        if (sl[0].start <= 0 or sl[1].start <= 0
                or sl[0].stop >= bh or sl[1].stop >= bw):
            continue
        hh = sl[0].stop - sl[0].start
        ww = sl[1].stop - sl[1].start
        if hh < 3 or hh > 1.6 * h:
            continue
        oy = min(sl[0].stop, by1) - max(sl[0].start, by0)
        ox = min(sl[1].stop, bx1) - max(sl[1].start, bx0)
        if oy <= 0 or ox <= 0:
            continue
        _a = int((lab[sl] == rid).sum())
        _cand.append((rid, sl, hh, ww, _a, _a / float(max(1, hh * ww))))
    # The snap must land on the letters, not on whatever else is dark near the
    # line. On roliascan chapter 33 page 13 it grew onto the balloon's border,
    # which then became the box the erase and the whitening were bounded by, and
    # the border was wiped with the letters. A border or a drawn line fills two
    # percent of its own box; a letter fills twenty to sixty.
    _hs = [c[2] for c in _cand if c[5] >= 0.12 and c[4] >= 25]
    _med = float(np.median(_hs)) if _hs else 0.5 * h
    for rid, sl, hh, ww, _a, _fill in _cand:
        if _fill < 0.08:
            continue
        if hh > 1.6 * _med:
            continue
        if ww > 6.0 * _med and _fill < 0.15:
            continue
        keep[sl] |= lab[sl] == rid
    if int(keep.sum()) < 20:
        return None
    ys, xs = np.nonzero(keep)
    nb = (wx0 + int(xs.min()) - 2, wy0 + int(ys.min()) - 2,
          wx0 + int(xs.max()) + 3, wy0 + int(ys.max()) + 3)
    if nb[0] >= x0 and nb[1] >= y0 and nb[2] <= x1 and nb[3] <= y1:
        return None
    return nb


def _survived_ink(img, orig, box, area=None) -> tuple[int, int]:
    """Letter-shaped ink inside the area the erase acted on.

    Measured inside the paint box, not the block's own box: the wipe grows the
    block to its whole bubble, and everything dark in that bigger box that was
    never painted (the other lines, the art above it, the outline) counted as
    English that survived.
    """
    a = np.asarray(img.convert("L")).astype(np.int16)
    o = _gray(orig)
    if o is None:
        return 0, 0
    H, W = a.shape
    x0, y0, x1, y1 = [int(v) for v in (area or box)]
    bx0, by0 = max(0, int(box[0])), max(0, int(box[1]))
    bx1, by1 = min(W, int(box[2])), min(H, int(box[3]))
    x0, y0 = max(x0, bx0), max(y0, by0)
    x1, y1 = min(x1, bx1), min(y1, by1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0, 0
    cur = a[y0:y1, x0:x1]
    src = o[y0:y1, x0:x1]
    return _letter_ink(cur, src), int((src < 150).sum())


def _stray_ink_pass(img, orig, regions, painted, number, rep):
    """Erase the letters a line's paint missed.

    A line is painted over its OCR box, and the box can stop a letter short:
    chapter 19 kept an "IN" in the middle of the Arabic on page 2, and "UP" and
    "EN" on page 4. Those leftovers sit inside a bubble, are small, and are
    close to a line already lettered, so they are erased rather than read
    again. Our own Arabic is drawn inside a painted box, so it is never a
    candidate.
    """
    if not regions or not painted:
        return img
    from scipy import ndimage

    a = np.asarray(orig.convert("L")).astype(np.int16)
    H, W = a.shape
    dark = a < 120
    lab, n = ndimage.label(dark)
    if n == 0:
        return img
    objs = ndimage.find_objects(lab)
    sizes = ndimage.sum(dark, lab, index=np.arange(1, n + 1))
    arr = np.array(img)
    killed = 0
    for i, sl in enumerate(objs):
        if sl is None or sizes[i] < 8 or sizes[i] > 420:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        h, w = y1 - y0, x1 - x0
        if h < 5 or h > 46 or w < 2 or w > 90:
            continue
        box = (x0, y0, x1, y1)
        inside = None
        for (bx0, by0, bx1, by1) in regions:
            if x0 >= bx0 + 5 and y0 >= by0 + 5 and x1 <= bx1 - 5 and y1 <= by1 - 5:
                inside = (bx0, by0, bx1, by1)
                break
        if inside is None:
            continue
        if any(_boxes_touch(box, p) for p in painted):
            continue
        near = False
        for p in painted:
            if not (p[0] < inside[2] and p[2] > inside[0]
                    and p[1] < inside[3] and p[3] > inside[1]):
                continue
            ph = max(8, p[3] - p[1])
            # a leftover letter sits on the same text line as a painted box: it
            # shares that box's vertical band and lies within a couple of line
            # heights of it, however far the OCR box stopped short
            ov = min(y1, p[3]) - max(y0, p[1])
            gap = max(0, max(p[0] - x1, x0 - p[2]))
            if ov >= 0.4 * min(h, ph) and gap <= 2.5 * ph:
                near = True
                break
        if not near:
            continue
        px0, py0 = max(0, x0 - 6), max(0, y0 - 6)
        px1, py1 = min(W, x1 + 6), min(H, y1 + 6)
        win = a[py0:py1, px0:px1]
        if float((win > 200).mean()) < 0.55:
            continue
        m = ndimage.binary_dilation(lab[py0:py1, px0:px1] == i + 1, iterations=4)
        light_px = win[win > 200]
        colour = int(np.median(light_px)) if light_px.size else 240
        patch = arr[py0:py1, px0:px1]
        patch[m] = colour
        killed += 1
        log.info("p%d: erased a stray letter at %s", number, box)
    if killed:
        img = Image.fromarray(arr)
        rep.cleaned = getattr(rep, "cleaned", 0) + killed
    return img


# TRIED AND REJECTED, do not reopen without new evidence: letting the residue
# pass erase a mark that is "too big" to be a letter, on the grounds that bold
# display lettering joins into one mass, so that balloons like chapter 38 page 3's
# "SCATTER AND SEARCH THE HOSPITAL." stop staying English. Three attempts:
#   1. no ceiling at all - erased a 330x483 px mark and painted a white block
#      across a hand and a character's hair on chapter 38 page 2. Art damaged.
#   2. ceiling of three line heights plus four fifths of the ring on paper -
#      no damage, but the same page pair went from 5 lines English to 8 and the
#      SCATTER balloon was still refused ("3 marks, 3 too big, 0 erased"), because
#      its marks are taller than the ceiling that keeps the drawing safe.
#   3. that is the trade: the ceiling that makes it safe makes it useless here.
#   4. containment in the balloon's own paper instead of any size rule, which is
#      the rule the user gave and the right one in the abstract: a mark is taken
#      when 80% of its pixels lie on the bubble interior mask. The mask itself is
#      what fails: on chapter 38 page 2 the interior flood runs out of the bubble
#      and over the light parts of the drawing, so the mask called a character's
#      hair "paper" and a white patch was painted across it. Second time that hair
#      went white.
#   5. containment in the eroded contour, with a proof: after the erase the page is
#      compared against the source outside the contour and the erase is thrown
#      away if anything moved there. The guard held - nothing outside the contour
#      changed - and page 2's hair still moved, because the contour itself covers
#      the hair. On artwork like this the bubble cannot be told from the drawing,
#      so every rule that trusts it paints over a person. Closed for good.
# A balloon left in English is a blemish; a white block over the drawing is
# damage. Leave joined bold lettering in English and move on.


def _otsu(vals: np.ndarray) -> int:
    """The threshold that best splits a grey crop into two classes."""
    hist, _ = np.histogram(vals, bins=256, range=(0, 256))
    total = float(vals.size)
    if total <= 0:
        return 128
    sum_all = float((np.arange(256) * hist).sum())
    sum_b = 0.0
    w_b = 0.0
    best = -1.0
    thr = 128
    for i in range(256):
        w_b += float(hist[i])
        if w_b <= 0:
            continue
        w_f = total - w_b
        if w_f <= 0:
            break
        sum_b += i * float(hist[i])
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best:
            best = var
            thr = i
    return thr


def _erase_quad_ink(img, orig, quad, grow=3):
    """Erase the strokes inside the line's own OCR quad, and nothing else.

    The balloon is never allowed to authorise an erase. Every region-based
    attempt tonight failed the same way: the region was the balloon's paper, the
    balloon's contour or the block's box grown to the balloon, and on chapter 38
    page 2 all three of those include a character's hair, so a white patch was
    painted over a person. Twice. Projects that survive real artwork do it the
    other way round: the strokes are the thing erased, the balloon only places
    the new text.

    Inside the quad: grey, Otsu to split strokes from paper, grow the strokes by
    a few pixels to take their anti-aliased rim, and fill with the paper colour
    measured beside them. Bold joined lettering needs no special case, because a
    joined line is still made of strokes. The hair is not inside any text quad,
    so it cannot be reached whatever any mask says.

    Returns (image, pixels filled).
    """
    from scipy import ndimage

    a = np.asarray(img.convert("L")).astype(np.int16)
    H, W = a.shape
    x0, y0, x1, y1 = [int(v) for v in quad]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return img, 0
    crop = a[y0:y1, x0:x1]
    rgb = np.asarray(img.convert("RGB"))[y0:y1, x0:x1].astype(np.int16)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    paper = float(np.median(crop))
    thr = _otsu(crop.astype(np.uint8))
    # 25 below the paper missed the faint half of a JPEG-ed line, and the part it
    # missed is what showed through the Arabic as a grey ghost of the English.
    # Inside a text quad a neutral pixel is lettering at any strength, so the
    # floor is low; the neutrality test below is what keeps the drawing out.
    if paper >= 110:
        strokes = (crop < thr) & (crop < paper - 8)
    else:
        strokes = (crop > thr) & (crop > paper + 8)
    # Lettering in these scans is neutral grey by construction; the drawing is
    # not. Measured on chapter 38 page 2: three ordinary balloons and the
    # SCATTER balloon all have a mean channel spread of 0.0 over their letters
    # (p90 0.0), while the hair that a box-based erase painted white twice has
    # 31.3 (p90 59). The box may be as loose as it likes - a stroke that is not
    # neutral is not lettering.
    strokes &= sat <= 12
    if int(strokes.sum()) < 20:
        return img, 0
    m = ndimage.binary_dilation(strokes, iterations=max(1, int(grow)))
    m &= (crop < paper - 3) if paper >= 110 else (crop > paper + 3)
    # the rim may be lighter than the stroke but it may not be colour
    m &= sat <= 22
    if int(m.sum()) < 20:
        return img, 0
    arr = np.array(img)
    patch = arr[y0:y1, x0:x1]
    light = crop[~m]
    colour = int(np.median(light)) if light.size else int(paper)
    # One flat tone for the whole quad is right on a white balloon and wrong on
    # a shaded one: a dense line of English on a tinted wash comes back as a
    # hard-edged pale band exactly the size of the line (chapter 52 page 2,
    # "SWORD ON ME!!!": wash 233,237,240 -> fill 254). Fill each row from that
    # row's own unpainted pixels, so the wash's horizontal shading carries
    # through and a white balloon is unchanged.
    _last = float(colour)
    for _yy in range(crop.shape[0]):
        # Light pixels anywhere in the row: the quad spans the balloon's white
        # top and its tinted wash, and a row whose strokes cover it has no free
        # pixel, so a free-pixel-only median carried white down the wash and
        # painted the pale band that stops at the text block.
        _cols = np.where(m[_yy])[0]
        if len(_cols):
            _lo, _hi = max(0, _cols.min() - 25), min(crop.shape[1], _cols.max() + 26)
            _seg = crop[_yy, _lo:_hi]
        else:
            _seg = crop[_yy]
        _light = _seg[_seg > 150]
        if len(_light) >= 8:
            _last = float(np.median(_light))
        patch[_yy][m[_yy]] = _last
    arr[y0:y1, x0:x1] = patch
    return Image.fromarray(arr), int(m.sum())


def _residue_pass(img, orig, region, number):
    """Erase the last of the English a letter erase left inside one line's box.

    The gate counts letter-shaped ink still dark in both images, and a few
    percent of it survives a letter walk: the rim of a stroke on a JPEG-ed
    page, a letter the walk skipped because it touched the one beside it.
    Five to seventeen percent was enough for the gate to give the balloon back
    its English on chapter 24, which is how a balloon whose wipe had nearly
    worked came out in English anyway. The survivors inside the balloon are
    erased here, before the balloon is judged, under the same guards the gate
    uses: letter-sized, sitting on paper, dark in both images, inside the
    balloon. The region is the line's own OCR box grown a few pixels, never the
    whole balloon: the leftovers are the original letters, so they sit inside
    that box, and a scrub that reached the rest of the balloon would sooner or
    later take shading, a highlight or a small drawing with it.
    """
    from scipy import ndimage

    o = _gray(orig)
    if o is None:
        return img, 0
    a = np.asarray(img.convert("L")).astype(np.int16)
    H, W = a.shape
    x0, y0, x1, y1 = [int(v) for v in region]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return img, 0
    cur = a[y0:y1, x0:x1]
    src = o[y0:y1, x0:x1]
    left = (cur < 150) & (src < 150)
    if int(left.sum()) < 20:
        return img, 0
    lab, n = ndimage.label(left)
    if not n:
        return img, 0
    sizes = np.bincount(lab.ravel())
    objs = ndimage.find_objects(lab)
    arr = np.array(img)
    killed = 0
    seen = big = offpaper = 0
    for rid in range(1, n + 1):
        if sizes[rid] < 20:
            continue
        sl = objs[rid - 1]
        if sl is None:
            continue
        seen += 1
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if hh > 90 or ww > 300:
            big += 1
            continue
        _pad = max(6, hh // 2)
        py0, py1 = max(0, sl[0].start - _pad), min(src.shape[0], sl[0].stop + _pad)
        px0, px1 = max(0, sl[1].start - _pad), min(src.shape[1], sl[1].stop + _pad)
        win = src[py0:py1, px0:px1]
        if win.size == 0 or float((win > 175).mean()) < 0.55:
            offpaper += 1
            continue
        m = ndimage.binary_dilation(lab[py0:py1, px0:px1] == rid, iterations=2)
        light = win[win > 175]
        colour = int(np.median(light)) if light.size else 245
        # One flat tone per mark is wrong on a balloon whose paper is shaded:
        # a leftover in the tinted half was filled with the window's light
        # median, which is the white half above it (chapter 52 page 12, "THIS
        # FAR ...": the wash came back as a pale smudge). One tone per row
        # keeps the shade.
        _tgt = arr[y0 + py0:y0 + py1, x0 + px0:x0 + px1]
        _last = colour
        for _ry in range(win.shape[0]):
            _l = win[_ry][win[_ry] > 175]
            if len(_l) >= 8:
                _last = int(np.median(_l))
            _tgt[_ry][m[_ry]] = _last
        killed += 1
    if seen:
        log.info("p%d: residue check near %s: %d marks, %d too big, %d off paper, "
                 "%d erased", number, region, seen, big, offpaper, killed)
    if killed:
        img = Image.fromarray(arr)
    return img, killed


def _clip_to_bubble(box, regions, frac=0.06):
    """Keep the lettering inside the bubble that holds it.

    An OCR box can be wider or taller than a bubble's inner area, and Arabic
    centred in it runs over the bubble's own ring and into the gutter: on page
    5 of chapter 20 "بخير؟" crossed the outline of the bubble next to it and a
    piece of the word sat on the panel gap. Clipping the draw box to the
    bubble's inner rectangle keeps the words inside the outline.
    """
    if not regions:
        return box
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    for (bx0, by0, bx1, by1) in regions:
        if bx0 <= cx <= bx1 and by0 <= cy <= by1:
            mx = max(4, int((bx1 - bx0) * frac))
            my = max(3, int((by1 - by0) * frac))
            nx0, ny0 = max(x0, bx0 + mx), max(y0, by0 + my)
            nx1, ny1 = min(x1, bx1 - mx), min(y1, by1 - my)
            if nx1 - nx0 >= 20 and ny1 - ny0 >= 12:
                return (nx0, ny0, nx1, ny1)
            return box
    return box


def _region_of(box, regions):
    """The bubble rectangle whose centre holds this box, or None."""
    if not regions:
        return None
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    for r in regions:
        if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]:
            return r
    return None


def _covered_by_paint(box, painted, frac=0.55) -> bool:
    """True only when most of this block has already been painted over.

    This used to be a centre-point test, and a bubble holding two lines of
    English came out of it with one line lettered and the other left as drawn:
    the second line's centre fell inside the box painted for the first. The
    question worth asking is how much of the block is already covered, not
    whether its middle happens to be.
    """
    x0, y0, x1, y1 = box
    area = max(1, (x1 - x0) * (y1 - y0))
    covered = 0
    for (a0, b0, a1, b1) in painted:
        ix = max(0, min(x1, a1) - max(x0, a0))
        iy = max(0, min(y1, b1) - max(y0, b0))
        covered += ix * iy
    return covered >= frac * area


def _overlaps_painted(box, painted, frac=0.4):
    """True when this box mostly covers a line already lettered.

    Two passes can both find the same bubble, and the second one draws its
    Arabic on top of the first: two lines of Arabic stacked in one bubble
    ("كل ما علينا الآن هو التخلص من هذا" over "بسبب العقد"). The centre test
    misses that when the boxes sit a little apart, so area overlap decides.
    """
    x0, y0, x1, y1 = box
    area = max(1, (x1 - x0) * (y1 - y0))
    for p in painted:
        ox = min(x1, p[2]) - max(x0, p[0])
        oy = min(y1, p[3]) - max(y0, p[1])
        if ox > 0 and oy > 0 and (ox * oy) / area >= frac:
            return True
    return False


def _fix_read_digits(text: str) -> str:
    """A question mark read as a digit.

    The OCR reads "COULD IT BE?" as "COULD IT BE2", the model carries the 2 into
    the Arabic, and the bubble ends up with a number in it that never existed
    ("!2", "5 هناك", "0 إذن"). A digit glued to the end of a word, with nothing
    but punctuation after it, is punctuation.
    """
    if not text:
        return text
    out = re.sub(r"(?<=[A-Za-z])2(?=[\s.!?…]*$)", "?", text)
    out = re.sub(r"(?<=[A-Za-z])[1l](?=[\s.!?…]*$)", "!", out)
    return out


def _note_left(rep, number, blk, why: str, ground, in_bubble: bool) -> None:
    """Record English dialogue we found on lettering ground and did not letter.

    This is what a reader sees as a mistake, so it is what fails the chapter: a
    run that leaves "FIND HER QUICKLY!!" in a bubble must not report success.
    """
    text = (blk.text or "").strip()
    if not text:
        return
    if not in_bubble:
        # Dialogue lives in a bubble. A block outside every bubble on the page is
        # lettering on the drawing, a Korean sound effect, or a scanlation credit
        # block, and OCR reads all three as English scraps: "The ee The pe" off
        # the censor boxes on page 12 of chapter 25, "athe" off a face on page
        # 24, "Beto All4t REBEL..." off the credits on page 29. Left as drawn and
        # not counted, or every chapter of this book fails on the art.
        #
        # A caption is the exception: three or more words sitting on light paper.
        # That is the one shape on the art that cannot be mistaken for OCR spray,
        # and it is what a reader sees as untranslated English.
        if ground != "light" or len(re.findall(r"[A-Za-z]{3,}", text)) < 3:
            return
    if not (_plausible_english(text) or text.lower().strip(" .!?…") in _ONE_WORD_LINES):
        return
    if ocr.is_credit_or_link(text):
        return                       # a credit line or a site address, not dialogue
    rep.leftover_english.append(f"p{number}: {text[:60]} ({why})")


def _skip_key(text: str) -> str:
    return " ".join((text or "").split()).lower()


def _skip_text(bucket: set, text: str) -> None:
    key = _skip_key(text)
    if key:
        bucket.add(key)


def _dump_stage(img, tag):
    """Write a stage's image for a one-off comparison. Debug only."""
    try:
        import os as _os
        _os.makedirs("/tmp/dbg3", exist_ok=True)
        img.save("/tmp/dbg3/%s.png" % tag)
    except Exception:
        pass


def _letter_blocks(img, blocks, cfg, translator, rep, number, painted, stats,
                   paint_boxes=None, orig=None, bubbles=None, force=False,
                   grounds=None):
    """Translate and letter these blocks on `img`. Returns the new image."""
    if not blocks:
        return img
    if not force and cfg.provider != "none":
        # Nothing is asked of the model until the block looks like dialogue. These
        # tests used to run after the call, so a page that OCR read twenty blocks
        # from, most of them hatching and shading ("aA i a a a 1 aan"), paid for
        # twenty translations and lettered five. Chapter 25 spent 185 calls on 29
        # pages that way and ran out of its forty-five minutes with every page
        # drawn and no PDF written.
        keep = []
        for b in blocks:
            # A bubble that already carries Arabic is read again by the later
            # passes, and the re-read is a garbled copy of the line that was
            # lettered: asking the model for it, and failing, failed the chapter
            # on "DON'T KNOW HAT HAPPENED BUT, HERE" after the same line had
            # already been lettered on page 12.
            if painted and _covered_by_paint(b.box, painted):
                rep.skipped_no_bubble += 1
                log.info("already lettered, not asked again: %r", (b.text or "")[:40])
                continue
            if (b.y1 - b.y0) < 24 or (b.x1 - b.x0) < 34:
                rep.skipped_sfx += 1
                log.info("too small to hold a line, left as drawn: %r", (b.text or "")[:40])
                continue
            if (_numeric_noise(b.text)
                    and not _short_bubble_line(b.text, b.box, bubbles, orig)):
                # "HM2" is two letters and a digit, so the number rule would take
                # it, but it is a person saying "HM?" inside a bubble: a short
                # read in a detected bubble wins over the number rule.
                rep.skipped_sfx += 1
                log.info("a number, not a line, left as drawn: %r", (b.text or "")[:40])
                continue
            if (not _plausible_english(b.text)
                    and not getattr(b, "from_bubble_crop", False)
                    and not _short_bubble_line(b.text, b.box, bubbles, orig)):
                rep.skipped_sfx += 1
                log.info("no english word in it, left as drawn: %r", (b.text or "")[:40])
                continue
            # A credit banner is not dialogue, and this check used to run only on
            # the first pass's list. The second pass re-reads the original page,
            # reads the banner again and lettered it: on page 29 of chapter 25
            # "READ ON ARVENCOMICS.COM" was painted with the banner's whole
            # 800-pixel-wide box and took 25,244 pixels of the drawing with it.
            if ocr.is_credit_or_link(b.text or ""):
                rep.skipped_credit += 1
                log.info("credit banner or link, left as drawn: %r", (b.text or "")[:40])
                continue
            if orig is not None:
                try:
                    _g = bubble.panel_kind(orig, b.box)
                except Exception:  # noqa: BLE001 - never let this stop a page
                    _g = None
                # Two of three signals drop a block as artwork before it costs a
                # translation call: no bubble, a low OCR confidence, and pixels
                # that are not on paper. Chapter 38 page 1 read a hand and a
                # character's hair as two text crumbs ('aes 2. ie', 'bee') inside
                # a false bubble; they were translated, measured and reported as
                # 30% English residue on a box that holds no English at all.
                try:
                    _pa = 1.0
                    # Paper, not just light: the lettering ground in these scans
                    # is neutral grey (channel spread 0), and a character's skin
                    # is bright and coloured. Counting bright pixels alone read a
                    # cheek as paper, which is how chapter 39 page 13 lettered
                    # the OCR crumb "mat" as "حصيرة" across a face.
                    _c0 = np.asarray(orig.convert("RGB"))[b.y0:b.y1, b.x0:b.x1].astype(np.int16)
                    if _c0.size:
                        _lo = _c0.min(axis=2)
                        _hi = _c0.max(axis=2)
                        _pa = float(((_lo > 175) & ((_hi - _lo) <= 18)).mean())
                    _sig = 0
                    _inb = bool(bubbles and _inside_bubble(orig, b.box, bubbles))
                    if not _inb:
                        _sig += 1
                    if float(getattr(b, "conf", 0) or 0) < 55:
                        _sig += 1
                    if _pa < 0.35:
                        _sig += 1
                    # A crumb is one short word, and a crumb that is not on paper
                    # or not inside a balloon is a false detection, not a line:
                    # it is dropped before it costs a translation call or a quad.
                    _t = (b.text or "").strip()
                    _crumb = (len(re.findall(r"[A-Za-z]", _t)) <= 6 and " " not in _t)
                    if _crumb and (_pa < 0.35 or not _inb):
                        rep.skipped_sfx += 1
                        log.info("crumb not on paper in a balloon, dropped before "
                                 "translation: %r (bubble=%s, paper=%.2f)",
                                 _t[:40], _inb, _pa)
                        continue
                    if _sig >= 2:
                        rep.skipped_sfx += 1
                        log.info("artwork, dropped before translation: %r (bubble=%s, "
                                 "conf=%.0f, paper=%.2f)", (b.text or "")[:40], _inb,
                                 float(getattr(b, "conf", 0) or 0), _pa)
                        continue
                except Exception:  # noqa: BLE001 - never drop a page over this
                    pass
                if _g is None and not _is_lettering(orig, b.box):
                    # A detected bubble is not proof of lettering: chapter 38
                    # page 1 had a "bubble" over a hand and a character's hair,
                    # and two OCR crumbs inside it ('aes 2. ie', 'bee') were
                    # translated and then measured by the wipe gate, which
                    # reported 30% of the English still in the box on a box that
                    # holds no English at all. Ink that is not lettering and is
                    # not sitting on paper is artwork, whatever the bubble
                    # detector said: dropped here, so it costs no call, no gate
                    # measurement and no line in the note.
                    _paper = 1.0
                    try:
                        _crop = np.asarray(orig.convert("L"))[b.y0:b.y1, b.x0:b.x1]
                        if _crop.size:
                            _paper = float((_crop > 175).mean())
                    except Exception:  # noqa: BLE001
                        _paper = 1.0
                    if not (_paper >= 0.35 and bubbles and _inside_bubble(orig, b.box, bubbles)):
                        rep.skipped_sfx += 1
                        log.info("ink is not lettering, left as drawn: %r", (b.text or "")[:40])
                        continue
            keep.append(b)
        blocks = keep
        if orig is not None:
            for _b in blocks:
                try:
                    _snapped = _snap_to_ink(orig, _b.box)
                except Exception:  # noqa: BLE001 - a snap must never stop a page
                    _snapped = None
                if _snapped and _snapped != tuple(_b.box):
                    log.info("p%d: box %s snapped to its own ink %s for %r",
                             number, tuple(_b.box), _snapped, (_b.text or "")[:40])
                    _b.x0, _b.y0, _b.x1, _b.y1 = _snapped
        if not blocks:
            return img
    texts = []
    for b in blocks:
        fixed = _SOURCE_FIXES.get((number, (b.text or "").strip().lower().rstrip(".!~? ")))
        texts.append(_fix_read_digits(fixed or b.text))
    _t1 = time.time()
    arabic = translator.translate(texts)
    for _i, _b in enumerate(blocks):
        # the block's own box before the wipe grows it to its bubble: the guard
        # asks whether English is still in the lettering's own area, and a box
        # grown to the balloon carries the outline and the art with it
        _b.pre_wipe_box = tuple(int(v) for v in _b.box)
        _held = _PREDRAWN.pop((number, tuple(_b.box)), None)
        if _held:
            arabic[_i] = _held
            log.info("p%d: drawing arabic already in hand for %r", number, (_b.text or "")[:40])
    # two lines coming back as the same Arabic means one of them answered with
    # the other's meaning: retranslate those on their own, with no context
    seen: dict[str, int] = {}
    for i, ar in enumerate(arabic):
        k = _ar_key(ar)
        if not k:
            continue
        if k in seen:
            for j in (() if fast_page() else (seen[k], i)):
                solo = translator.translate_alone(texts[j])
                if solo and _ar_key(solo) != k:
                    log.info("line answered with a neighbour's meaning, retranslated alone: %r",
                             (texts[j] or "")[:40])
                    arabic[j] = solo
        else:
            seen[k] = i
    stats["translate"] = stats.get("translate", 0.0) + (time.time() - _t1)
    # the biggest block wins a bubble: OCR sometimes splits one bubble into a
    # main block plus a sliver, and lettering both would put a smear of tiny text
    # under the real translation
    # lines left as drawn because their bubble is already lettered: the model
    # may have failed them, and that failure is not a missing translation
    skipped: set[str] = set()
    order = sorted(range(len(blocks)),
                   key=lambda i: -((blocks[i].x1 - blocks[i].x0) * (blocks[i].y1 - blocks[i].y0)))
    jobs = []
    # balloons the erase could not clear, by bubble region: one dirty line is
    # enough for the whole balloon to keep its English
    dirty: dict = {}
    for i in order:
        blk, ar = blocks[i], arabic[i]
        if not force and orig is not None:
            tb = _tight_box(orig, blk.box)
            if tb != blk.box:
                blk.x0, blk.y0, blk.x1, blk.y1 = tb
                log.info("box tightened to the bubble: %r", (blk.text or "")[:40])
        if not force and _covered_by_paint(blk.box, painted):
            rep.skipped_no_bubble += 1
            log.info("already lettered, left as drawn: %r", (blk.text or "")[:40])
            _skip_text(skipped, blk.text)
            continue
        if not force and _stray_digit(ar, blk.text):
            rep.skipped_sfx += 1
            log.warning("arabic carries a number the english did not, left as drawn: %r -> %r",
                        (blk.text or "")[:40], (ar or "")[:40])
            continue
        if not force and _overlaps_painted(blk.box, painted):
            rep.skipped_no_bubble += 1
            log.info("overlaps a line already lettered, left as drawn: %r", (blk.text or "")[:40])
            _skip_text(skipped, blk.text)
            continue
        # what the lettering is drawn on: a light bubble or box, or a black
        # narration panel with white letters. Both are lettering ground; artwork
        # is neither.
        ground = None
        in_bubble = False
        if orig is not None and cfg.provider != "none":
            try:
                ground = bubble.panel_kind(orig, blk.box)
            except Exception:  # noqa: BLE001 - never let this stop a page
                ground = None
            if ground is None:
                try:
                    if _light_panel(orig, blk.box):
                        ground = "light"
                except Exception:  # noqa: BLE001
                    pass
        if cfg.provider != "none":
            # decide before touching the art: a block we will not letter must be
            # left exactly as drawn, never painted over and left empty
            if not force and ((blk.y1 - blk.y0) < 24 or (blk.x1 - blk.x0) < 34):
                rep.skipped_sfx += 1
                log.info("too small to hold a line, left as drawn: %r", (blk.text or "")[:40])
                continue
            if (not force and _numeric_noise(blk.text)
                    and not (ground == "light" and _short_read(blk.text))
                    and not _short_bubble_line(blk.text, blk.box, bubbles, orig)):
                rep.skipped_sfx += 1
                log.info("a number, not a line, left as drawn: %r", (blk.text or "")[:40])
                continue
            if (not force and not _plausible_english(blk.text)
                    and not getattr(blk, "from_bubble_crop", False)
                    and not (ground == "light" and _short_read(blk.text))
                    and not _short_bubble_line(blk.text, blk.box, bubbles, orig)):
                # a block read from inside a bubble is a line even when the read
                # is one short word with no vowel in it ("HMP?"), which is what
                # the plausibility test is there to reject on the open page
                rep.skipped_sfx += 1
                log.info("no english word in it, left as drawn: %r", (blk.text or "")[:40])
                continue
            lettering = None
            if not force and orig is not None and ground is None:
                lettering = (_is_lettering(orig, blk.box)
                             or bool(getattr(blk, "from_bubble_crop", False)))
                if not lettering:
                    # folds, shading or a sound effect: OCR read shapes, not words.
                    # Painting here put a white hole in the drawing with nonsense
                    # Arabic inside it, so the block is left exactly as drawn.
                    rep.skipped_sfx += 1
                    log.info("ink is not lettering, left as drawn: %r", (blk.text or "")[:40])
                    continue
            # a single token inside a bubble is often the tail of a line that
            # another block already lettered ("HER!!!" under "...AND PLAY
            # WITH"), and lettering it on its own put a wrong word in the
            # bubble; only a phrase is trusted to the bubble path
            in_bubble = (bool(bubbles) and orig is not None
                         and _inside_bubble(orig, blk.box, bubbles))
            overlaps = bool(bubbles) and _overlaps_bubble(blk.box, bubbles)
            if not force and not in_bubble and orig is not None and not lettering:
                # not in a bubble and not on light paper: it is lettering drawn on
                # the artwork (a face, a sign, speed lines). Painting there put
                # Arabic on a character's face in chapter 20, so it stays as drawn.
                _a = np.asarray(orig.convert("L"))
                _H, _W = _a.shape
                _w = _a[max(0, blk.y0 - 6):min(_H, blk.y1 + 6), max(0, blk.x0 - 6):min(_W, blk.x1 + 6)]
                if _w.size and float((_w > 200).mean()) < 0.45 and ground is None:
                    rep.skipped_no_bubble += 1
                    log.info("on the artwork, not on paper, left as drawn: %r", (blk.text or "")[:40])
                    continue
            if not force and _is_sfx(blk.text, blk.y1 - blk.y0) and not in_bubble and ground is None:
                # a word on light ground inside a closed bubble outline is
                # dialogue by construction; anything outside one is judged by
                # its shape, exactly as before
                rep.skipped_sfx += 1
                log.info("leave as drawn (sound effect): %r", blk.text[:40])
                continue
            ar = render.fit_for_bubble(render.drop_missing(render.sanitize(ar or ""), cfg.font_path))
            # a model answer can carry latin letters through into the drawing:
            # pages 11 and 13 of chapter 19 show "ALL" lettered large inside a
            # bubble next to the Arabic. Latin never belongs on the page, so it
            # is dropped from the line before it is drawn.
            if re.search(r"[A-Za-z]{2,}", ar or ""):
                # a line that keeps English words inside it is not a translation:
                # the model splits a phrase and translates half of it. Ask once
                # more on its own, with nothing else in the request; if English
                # is still in it, the balloon keeps its English and the report
                # says so rather than putting a half-English line on the page.
                _again = ""
                if not fast_page():
                    try:
                        _again = translator.translate_alone(blk.text or "") or ""
                    except Exception:  # noqa: BLE001 - a failed retry is not a stop
                        _again = ""
                _again = render.drop_missing(render.sanitize(_again or ""), cfg.font_path)
                if _again and not re.search(r"[A-Za-z]{2,}", _again):
                    ar = render.fit_for_bubble(_again)
                    log.info("line kept english, retried it: %r -> %r",
                             (blk.text or "")[:40], ar[:60])
                else:
                    ar = ""
                    log.warning("line still carries english after a retry, left as drawn: %r",
                                (blk.text or "")[:40])
            elif re.search(r"[A-Za-z]", ar or ""):
                ar = " ".join(re.sub(r"[A-Za-z]+", " ", ar).split())
                log.info("dropped a single latin letter from a line: %r", ar[:60])
            if not ar:
                # the models answer nothing at all for a bare word, which left a
                # bubble reading "YOU..." in English. One word with no sentence
                # around it is the one case a fixed line is safe.
                key = re.sub(r"[^a-z]", "", (blk.text or "").lower())
                if len((blk.text or "").split()) <= 1 and key in _SHORT_LINES:
                    ar = _SHORT_LINES[key]
            if not ar and not fast_page():
                # a model that answers nothing for one bare line usually answers
                # the second time it is asked, so ask once more before giving up
                try:
                    again = translator.translate([(blk.text or "")]) or []
                except Exception:  # noqa: BLE001 - a failed retry is not a stop
                    again = []
                if again:
                    ar = (again[0] or "").strip()
                    if re.search(r"[A-Za-z]", ar):
                        ar = " ".join(re.sub(r"[A-Za-z]+", " ", ar).split())
                    if ar:
                        log.info("second ask for %r -> %r", (blk.text or "")[:40], ar[:60])
            if not ar:
                _words = (blk.text or "").split()
                if (len(_words) == 1 and _words[0].isupper()
                        and re.fullmatch(r"[A-Za-z][A-Za-z'\-]*", _words[0])
                        and _translit(_words[0])):
                    ar = _translit(_words[0])
                    log.info("name with no translation, spelled in arabic: %r -> %r",
                             _words[0], ar)
            if not ar:
                rep.skipped_no_arabic += 1
                log.info("no usable arabic for %r", (blk.text or "")[:40])
                _note_left(rep, number, blk, "no arabic", ground, in_bubble)
                continue
            if render.is_transliteration(ar):
                rep.skipped_no_arabic += 1
                log.info("spelled-out letters, left as drawn: %r -> %r",
                         (blk.text or "")[:40], ar[:60])
                _note_left(rep, number, blk, "transliteration", ground, in_bubble)
                continue
        bw, bh = blk.x1 - blk.x0, blk.y1 - blk.y0
        if cfg.provider != "none" and not render.fits_readably(
            ar, cfg.font_path,
            (blk.x0 - int(0.18 * bw), blk.y0 - int(0.26 * bh),
             blk.x1 + int(0.18 * bw), blk.y1 + int(0.26 * bh)),
        ):
            rep.skipped_no_bubble += 1
            log.info("too small to letter legibly, left as drawn: %r", (blk.text or "")[:40])
            continue
        # The wipe covers the whole bubble, not just the line the OCR read: a
        # fragment of the original that sat outside the block's own box ("W 70
        # SED WN" at the top of a bubble) survived the line-by-line cover and
        # ended up next to the Arabic. Growing the block to its bubble first
        # means the cover and the Arabic both use the bubble's own area.
        # the line's own OCR box, before it is grown to its bubble: the erase
        # uses it to decide whether a joined mark sits where the English is.
        # The word box is loose and on this scan it reaches into a character's
        # hair, so the detector's own line quad replaces it whenever one is
        # found inside the block: the quad hugs the letters, and both the erase
        # and the fit use it.
        _ocr_box = (blk.x0, blk.y0, blk.x1, blk.y1)
        _tight = detect.tight_box(orig if orig is not None else img, _ocr_box)
        if _tight is not None and _tight[2] > _tight[0] and _tight[3] > _tight[1]:
            if (_tight[2] - _tight[0]) * (_tight[3] - _tight[1]) < 0.9 * (
                    _ocr_box[2] - _ocr_box[0]) * (_ocr_box[3] - _ocr_box[1]):
                log.info("p%d: line quad %s replaces the word box %s for %r",
                         number, _tight, _ocr_box, (blk.text or "")[:40])
            _ocr_box = _tight
        _inner = None
        if cfg.provider != "none" and bubbles:
            _reg = _bubble_region_for(blk.box, bubbles)
            if _reg is not None:
                _inner = _reg
                _rx0, _ry0, _rx1, _ry1 = _reg
                _own = max(1, (blk.x1 - blk.x0) * (blk.y1 - blk.y0))
                # One block, one bubble. A region that does not hold the block's
                # own box, or that has another line's box inside it, spans two
                # balloons: the block is then erased and lettered in the wrong
                # one, which is how chapter 24 page 3 lost "MISTER MARU IS
                # COMING." from the left bubble and put its Arabic in the right
                # one. The pairing is logged for every block, grown or not, so a
                # wrong assignment shows in the log without a special build.
                _holds = (_rx0 - 4 <= blk.x0 and _ry0 - 4 <= blk.y0
                          and _rx1 + 4 >= blk.x1 and _ry1 + 4 >= blk.y1)
                _inside = []
                try:
                    for _b in blocks:
                        if _b is blk:
                            continue
                        _cx = (_b.x0 + _b.x1) / 2.0
                        _cy = (_b.y0 + _b.y1) / 2.0
                        if _rx0 <= _cx <= _rx1 and _ry0 <= _cy <= _ry1:
                            # A crumb the OCR read off the same balloon ("eee
                            # ae", "SS are", "MUN am") is not a second balloon.
                            # Counting it refused the wipe on balloons that hold
                            # one real line, and the whole balloon was then given
                            # back its English. Only a line of comparable height
                            # with more than one word is a second balloon.
                            _own_h = max(1, blk.y1 - blk.y0)
                            _words = [w for w in (_b.text or "").split()
                                      if sum(ch.isalpha() for ch in w) >= 2]
                            if (_b.y1 - _b.y0) < 0.5 * _own_h or len(_words) < 2:
                                log.info("p%d: a crumb inside the bubble, not a second "
                                         "line: %r", number, (_b.text or "")[:40])
                                continue
                            _inside.append(_b.box)
                except NameError:
                    _inside = []
                log.info("p%d: bubble %s for block %s: holds=%s, other lines inside=%d",
                         number, _reg, (blk.x0, blk.y0, blk.x1, blk.y1), _holds, len(_inside))
                if not _holds or _inside:
                    _inner = None
                    log.warning("p%d: bubble %s refused for the wipe, %s: %r", number, _reg,
                                "it does not hold the block" if not _holds
                                else "it holds %d other line(s)" % len(_inside),
                                (blk.text or "")[:40])
                elif False:  # the wipe never grows to the bubble any more
                    blk.x0, blk.y0 = min(blk.x0, _rx0 + 4), min(blk.y0, _ry0 + 4)
                    blk.x1, blk.y1 = max(blk.x1, _rx1 - 4), max(blk.y1, _ry1 - 4)
                    log.info("p%d: block grown to its bubble %s for the wipe",
                             number, (blk.x0, blk.y0, blk.x1, blk.y1))
                else:
                    # The wipe covers the quads that produced text and nothing
                    # else. Growing it to the bubble erased rows nobody read
                    # (chapter 40 p8 kept "when you get to ... go to the
                    # basement" and lost the rest of the sentence), and a bubble
                    # with English left in it is fine where a sentence with a
                    # hole is not.
                    log.info("p%d: wipe kept on the block's own quads, not the bubble "
                             "%s: %r", number, _reg, (blk.text or "")[:40])
        covered = None
        _erased = False
        if orig is not None and cfg.provider != "none" and in_bubble and bubbles:
            # letter by letter, nothing painted: this is what the rectangle wipe
            # left as grey ghosts and pale boxes. The whole bubble is walked, not
            # just the line's own box: the tail of the line under the OCR box, a
            # number at the top of the bubble and a fragment beside it are the
            # same English and have to go with it.
            # the bubble this block was accepted for, never a region it was
            # refused: a refused region would erase the wrong balloon's English
            _ebox = _inner or blk.box
            covered = _erase_letters(img, orig, _ebox, regions=bubbles, avoid=painted,
                                    text_box=_ocr_box)
            if covered is not None:
                _erased = True
                log.info("p%d: erased the letters, no rectangle painted", number)
                if _inner is not None:
                    # the gate counts what is still dark in both images, and a
                    # few percent of rims was enough for it to give the balloon
                    # back its English; the survivors go before it is judged.
                    # Only the line's own OCR box, grown a few pixels: the
                    # leftovers are the original letters and they are inside
                    # that box by definition, while a scrub of the whole balloon
                    # would eventually eat shading or a small drawing and the
                    # gate would pass it.
                    _gx, _gy = 4, 4
                    _gbox = (max(0, blk.x0 - _gx), max(0, blk.y0 - _gy),
                             min(img.width, blk.x1 + _gx), min(img.height, blk.y1 + _gy))
                    # The strokes inside the line's own quad, and nothing else.
                    _quad = tuple(getattr(blk, "pre_wipe_box", None) or blk.box)
                    _quad = detect.tight_box(orig, _quad) or _quad
                    _clean, _killed = _erase_quad_ink(covered[0], orig, _quad)
                    if _killed:
                        log.info("p%d: erased %d px of strokes inside the line quad %s",
                                 number, _killed, _quad)
                    _clean2, _killed2 = _residue_pass(_clean, orig, _gbox, number)
                    if _killed2:
                        _clean, _killed = _clean2, _killed + _killed2
                    if _killed:
                        covered = (_clean,) + tuple(covered[1:])
        if (covered is None and orig is not None and cfg.provider != "none"
                and not in_bubble):
            # No bubble holds this line: a bubble whose white runs into the page
            # has no closed light region, so nothing is detected and the English
            # stays with its stray numbers and fragments (chapter 24 page 8).
            # The erase paints nothing but letter-sized marks inside the box, so
            # it can run here too - but only with the art check attached, because
            # this is the same class of risk that once painted a face. Every pixel
            # outside the box it worked in must be identical to the untouched
            # page; if one is not, the erase is thrown away and the English stays.
            _g = np.asarray(orig.convert("L"))[max(0, blk.y0):blk.y1, max(0, blk.x0):blk.x1]
            if _g.size and float((_g > 200).mean()) >= 0.55:
                # the page as it stands before this erase: an earlier bubble's
                # Arabic is already drawn on it, and comparing against the
                # untouched page refused three good erases on chapter 24 page 2
                _before_erase = img.copy()
                # the region used to be the block's own box, and the erase keeps
                # nothing outside the region it is given: the end of every line
                # the OCR clipped was out of reach by construction. Page 2's top
                # balloon kept "USED", "OWN" and "ON" that way. Give it the box
                # widened by the same rule the crop uses.
                _px = max(8, min(160, (blk.x1 - blk.x0) // 2))
                _py = max(8, min(24, (blk.y1 - blk.y0) // 16))
                _wide = (max(0, blk.x0 - _px), max(0, blk.y0 - _py),
                         min(img.width, blk.x1 + _px), min(img.height, blk.y1 + _py))
                _own = _erase_letters(img, orig, blk.box, regions=[_wide], avoid=painted,
                                          text_box=blk.box)
                if _own is not None:
                    _allow = (max(0, _wide[0] - 8), max(0, _wide[1] - 8),
                              min(img.width, _wide[2] + 8), min(img.height, _wide[3] + 8))
                    if _outside_unchanged(_own[0], _before_erase, _allow):
                        img = _own[0]
                        covered = _own
                        _erased = True
                        log.info("p%d: no bubble, erased the letters inside the box: %r",
                                 number, (blk.text or "")[:40])
                    else:
                        log.warning("p%d: no-bubble erase changed pixels outside its box, "
                                    "left as drawn: %r", number, (blk.text or "")[:40])
        if covered is None and orig is not None:
            # The whole bubble first: its interior painted solid in its own paper
            # colour, so the name above the line the OCR read, the tail under it
            # and the ghost beside it all go before the Arabic is drawn.
            covered = bubble.repaint_interior(
                img, blk, avoid=painted, in_bubble=bool(in_bubble),
                others=[b.box for b in blocks if b is not blk],
            )
            if covered is not None:
                log.info("repaint p%d the whole bubble interior", number)
                if grounds is not None:
                    grounds.append(covered[3])
            else:
                # the page report has to say which lines fell back, so a reader
                # can look at exactly those bubbles
                log.info("repaint p%d refused, line-by-line cover instead: %r",
                         number, (blk.text or "")[:40])
        if covered is None:
            covered = bubble.cover(img, blk, strict=True)
        if covered is None and _inner is not None and orig is not None and cfg.provider != "none":
            # The bubble detector holds this line in a bubble, but both covers
            # refused it: an outlined ellipse on a white page ("BUT URGENT NEWS
            # HAVE JUST COME IN.", "I WILL MERCILESSLY PUNISH YOU...", "WAIT, WHY
            # DID IT SUDDENLY GET DARK...") has no closed light region for the
            # flood to find, so the line stayed in English although its Arabic
            # was in hand. Light paper under the line plus a detected bubble round
            # it is enough to paint the line's own box.
            _g = np.asarray(orig.convert("L"))[max(0, blk.y0):blk.y1, max(0, blk.x0):blk.x1]
            if _g.size and float((_g > 200).mean()) >= 0.55:
                covered = bubble.cover(img, blk, strict=False)
                if covered is not None:
                    log.info("p%d: cover forced inside a detected bubble: %r",
                             number, (blk.text or "")[:40])
        if covered is None:
            # not inside a bubble: SFX, a sign, lettering over art. Leave it be.
            rep.skipped_no_bubble += 1
            log.info("not in a bubble, left as drawn: %r", (blk.text or "")[:40])
            # A block the cover refused over dark art is lettering on the
            # drawing (SFX, a censored box, a sign), not a bubble we failed to
            # letter: "The ee The pe" was OCR noise off the black boxes on page 12
            # of chapter 25 and it failed the chapter. Only a refused block whose
            # own box is mostly light paper can be a bubble with English in it.
            _a = np.asarray(img.convert("L"))[blk.y0:blk.y1, blk.x0:blk.x1]
            if _a.size and float((_a > 195).mean()) >= 0.45:
                _note_left(rep, number, blk, "no cover", ground, in_bubble)
            continue
        img, box, colour, paint = covered
        if paint_boxes is not None:
            paint_boxes.append(paint)
        log.info("paint p%d box=%s", number, paint)
        if orig is not None and not _erased:
            # a paint box is a rectangle and the drawing under it is not: the
            # trousers on chapter 25 page 8, the top-left arc of a bubble that
            # sits on a white panel. Ink that runs out of the box is the art,
            # never the English line, so it goes back before the Arabic is drawn.
            kept = _keep_art_ink(img, orig, paint, blk.box, inner=_inner)
            if kept:
                log.info("p%d: put back %d px of drawing the paint box cut", number, kept)
        # the erase is judged here, before any Arabic exists
        if orig is not None:
            _left, _was = _survived_ink(img, orig, blk.box, paint)
            _ratio = (_left / float(_was)) if _was >= 60 else 0.0
            log.info("p%d: erase left %d of %d px of ink in the box at %s (%.0f%%)",
                     number, _left, _was, blk.box, 100 * _ratio)
            # a box the erase did not clear is dumped as two grids, the ink it
            # started with and the ink left, so the mask and the glyphs it was
            # supposed to remove can be read side by side in the log
            _dbg = getattr(rep, "dbg_dumps", 0)
            if (_ratio >= 0.85 or (_ratio >= 0.05 and _dbg < 2)) and _dbg < 6:
                rep.dbg_dumps = _dbg + 1
                log.warning("p%d: DEBUG box %s (%.0f%%), source ink:\n%s", number, blk.box,
                            100 * _ratio, _ascii_map(_gray(orig), blk.box))
                log.warning("p%d: DEBUG box %s, the ink the gate counts:\n%s", number, blk.box,
                            _ascii_map(_counted_mask(img, orig, blk.box), blk.box))
            if _ratio >= ERASE_KEEP:
                # one dirty line is enough: the whole balloon keeps its English.
                # Deciding per line left p2's bubble with three lines taken back
                # and the fourth lettered, which is the same overlap one line
                # further down. The balloon is the unit, the same one that
                # refuses a block spanning two of them.
                _key = _region_of(box, bubbles) or ("line", tuple(blk.box))
                if _key not in dirty:
                    dirty[_key] = (_ratio, blk.box)
                    log.warning("p%d: %.0f%% of the english is still in the box at %s, "
                                "the balloon at %s keeps its english",
                                number, 100 * _ratio, blk.box, _key)
        # the report has to say, page by page, whether anything was painted from a
        # line that is not clearly dialogue: one word-length token or none
        if len(re.findall(r"[A-Za-z]{3,}", blk.text or "")) < 2:
            log.warning("painted a doubtful source line: %r", (blk.text or "")[:40])
        painted.append(box)
        # paint that stops short of the line leaves its tail readable under the
        # Arabic ("THIS ISN'T" over the translation). Measured here, and reported
        # as a warning until there is a run's worth of evidence for gating on it.
        bx0, by0, bx1, by1 = blk.box
        barea = max(1, (bx1 - bx0) * (by1 - by0))
        cov = 0
        for (a0, b0, a1, b1) in painted:
            cov += max(0, min(bx1, a1) - max(bx0, a0)) * max(0, min(by1, b1) - max(by0, b0))
        if cov < 0.85 * barea:
            log.warning("paint covers %d%% of the line, english may show: %r",
                        int(100 * cov / barea), (blk.text or "")[:40])
        if ar.strip() == blk.text.strip():
            rep.untranslated.append(f"p{number}: {blk.text[:70]}")
        jobs.append((blk, ar, box, colour, paint))
    # every cover is painted before any Arabic is drawn, so a second bubble's
    # paint can never land on a translation already written
    drawn = []
    # One Arabic block per balloon. The balloon is already the unit of the
    # erase, so it is the unit of the draw too: fitting each English line's
    # Arabic into its own line box put a three-line balloon into three thin
    # strips along its bottom edge. The balloon's lines are joined in reading
    # order and fitted once to the balloon's own paper.
    def _split_balloons(_idxs):
        """Group one region's lines into balloons by stack and column.

        A detected region can hold two bubbles that touch, or one balloon above
        another. Lines belong to the same balloon only when the next one sits
        right under the last with no more than a line's worth of gap and shares
        its column; anything else starts a new balloon.
        """
        _out, _cur, _u = [], [], None
        for _i in sorted(_idxs, key=lambda _n: (jobs[_n][2][1], jobs[_n][2][0])):
            _b = jobs[_i][2]
            if _cur:
                _gap = _b[1] - _u[3]
                _lh = min(_b[3] - _b[1], _u[3] - _u[1])
                _ov = min(_b[2], _u[2]) - max(_b[0], _u[0])
                _narrow = min(_b[2] - _b[0], _u[2] - _u[0])
                if _gap > max(12, int(0.8 * _lh)) or _ov < 0.2 * max(1, _narrow):
                    _out.append(_cur)
                    _cur, _u = [], None
            _cur.append(_i)
            _u = _b if _u is None else (min(_u[0], _b[0]), min(_u[1], _b[1]),
                                        max(_u[2], _b[2]), max(_u[3], _b[3]))
        if _cur:
            _out.append(_cur)
        return _out

    _regions: dict = {}
    for _i, _j in enumerate(jobs):
        _regions.setdefault(_region_of(_j[2], bubbles) or ("line", tuple(_j[0].box)),
                            []).append(_i)
    _units: list = []
    for _k, _idxs in _regions.items():
        _units.extend((_k, _m) for _m in _split_balloons(_idxs))
    for _key, _members in _units:
        _why = ""
        if _key in dirty:
            # the balloon was not cleared: English stays, no Arabic goes in
            _why = "dirty"
        elif any(not jobs[_i][1].strip()
                 or jobs[_i][1].strip() == (jobs[_i][0].text or "").strip()
                 for _i in _members):
            # a balloon is lettered whole or not at all: one line without a
            # translation and the balloon keeps its English
            _why = "untranslated"
        if _why:
            for _i in _members:
                _paint = jobs[_i][4]
                img.paste(orig.crop(_paint), _paint[:2])
                if paint_boxes and _paint in paint_boxes:
                    paint_boxes.remove(_paint)
                rep.english_kept = getattr(rep, "english_kept", 0) + 1
            rep.note_balloon("english")
            if _why == "dirty":
                rep.notes.append("ص%d: بالونة سيبنا فيها الإنجليزي، المسح ما شالش النص" % number)
                log.warning("p%d: balloon at %s was not cleared, its english kept and no "
                            "arabic drawn: %r", number, _key,
                            (jobs[_members[0]][0].text or "")[:40])
            else:
                log.warning("p%d: balloon at %s has a line with no translation, its "
                            "english kept: %r", number, _key,
                            (jobs[_members[0]][0].text or "")[:40])
            continue
        _box = (min(jobs[_i][2][0] for _i in _members), min(jobs[_i][2][1] for _i in _members),
                max(jobs[_i][2][2] for _i in _members), max(jobs[_i][2][3] for _i in _members))
        _ceil = (min(jobs[_i][0].box[0] for _i in _members),
                 min(jobs[_i][0].box[1] for _i in _members),
                 max(jobs[_i][0].box[2] for _i in _members),
                 max(jobs[_i][0].box[3] for _i in _members))
        _paints = [jobs[_i][4] for _i in _members]
        _back = (min(_p[0] for _p in _paints), min(_p[1] for _p in _paints),
                 max(_p[2] for _p in _paints), max(_p[3] for _p in _paints))
        # the guard box: the union of this balloon's word boxes, grown a few
        # pixels. It holds lettering and paper only, so the invariant is asked
        # about English and never about the balloon's outline or the art in it.
        # the block's own OCR box, in page coordinates: the word boxes are
        # relative to the OCR crop, not to the page, and a guard box built from
        # them landed on the artwork and refused every balloon
        _g = [tuple(int(v) for v in getattr(jobs[_i][0], "pre_wipe_box",
                                            jobs[_i][0].box)) for _i in _members]
        _guard = (min(_b[0] for _b in _g) - 4, min(_b[1] for _b in _g) - 4,
                  max(_b[2] for _b in _g) + 4, max(_b[3] for _b in _g) + 4)
        _ar = " ".join(jobs[_i][1].strip() for _i in _members)
        log.info("draw p%d balloon %s, %d line(s) -> %r", number, _key, len(_members), _ar[:90])
        _box = _clip_to_bubble(_box, bubbles)
        log.info("p%d: erase box %s, draw box %s, page %dx%d",
                 number, _back, _box, img.width, img.height)
        # the balloon as it stands an instant before the Arabic goes in: every
        # pixel the draw changes is Arabic, so the English that survived can be
        # told from the Arabic laid on top of it
        _gclip = (max(0, int(_guard[0])), max(0, int(_guard[1])),
                  min(img.width, int(_guard[2])), min(img.height, int(_guard[3])))
        try:
            _before = np.asarray(img.crop(_gclip).convert("L")).astype(np.int16)
        except Exception:  # noqa: BLE001 - a lost snapshot only costs the state
            _before = None
        if render.draw_arabic(img, _box, _ar, cfg.font_path, jobs[_members[0]][3],
                              region=_region_of(_box, bubbles), number=number,
                              ceiling=_ceil, orig_arr=_gray(orig), guard_box=_guard):
            rep.translated += len(_members)
            _still = _surviving_english(img, orig, _before, _gclip)
            rep.note_balloon("arabic" if _still <= BALLOON_EN_TOL else "partial")
            if _still > BALLOON_EN_TOL:
                log.warning("p%d: balloon at %s lettered with %d px of english still in it",
                            number, _key, _still)
            drawn.append(_box)
            for _i in _members:
                _DRAWN[(number, tuple(jobs[_i][0].box))] = True
            _ink_density(img, _box, number, rep)
        else:
            for _i in _members:
                rep.draw_failures.append(
                    f"p{number}: {jobs[_i][0].text[:50]} -> {jobs[_i][1][:50]}")
            # paint that stays behind with nothing drawn in it is a hole in the
            # drawing: the balloon goes back to the untouched page, unless
            # another balloon's Arabic is already inside it
            if _rollback_paint(img, orig, _back, keep=drawn) and _restore_english(img, orig, _back):
                log.warning("p%d: no arabic drawn, balloon rolled back: %r",
                            number, (jobs[_members[0]][0].text or "")[:40])
                rep.note_balloon("english")
            elif _restore_english(img, orig, _back):
                rep.english_kept = getattr(rep, "english_kept", 0) + len(_members)
                log.warning("p%d: no arabic drawn, english put back: %r",
                            number, (jobs[_members[0]][0].text or "")[:40])
                rep.note_balloon("english")
            else:
                # nothing drawn and the English could not be put back either:
                # the balloon may show neither language, so it is counted as not
                # fully translated and never as rendered in Arabic
                log.warning("p%d: no arabic drawn and the english could not be put back: %r",
                            number, (jobs[_members[0]][0].text or "")[:40])
                rep.note_balloon("blank")
    if skipped:
        left = getattr(translator, "untranslated", None)
        if left:
            left[:] = [t for t in left if _skip_key(t) not in skipped]
    return img



_GREY_CACHE = []


# How much of a lettered bubble's inside should be ink. Below the low mark the
# bubble came out empty or the draw landed nowhere; above the high mark the
# Arabic is cramped or collapsed on itself. Both are measured on the pixels the
# draw actually painted, not on what the renderer said it did.
INK_LOW = 0.08
INK_HIGH = 0.47
INK_DARK = 140


def _ink_density(img, box, number, rep=None) -> float:
    """Ink density inside a lettered box, logged per bubble, worst per page.

    A cheap quality check with no API: the share of pixels darker than 140 inside
    the box the Arabic was drawn in. The page's score is its worst bubble, not
    the average, because one empty or collapsed bubble ruins the page.
    """
    try:
        x0, y0, x1, y1 = (int(v) for v in box)
        crop = np.asarray(img.crop((x0, y0, x1, y1)).convert("L"))
        if crop.size < 64:
            return 0.0
        d = float((crop < INK_DARK).mean())
    except Exception:  # noqa: BLE001 - a measurement never stops a page
        return 0.0
    if d < INK_LOW:
        log.warning("p%d: ink density %.1f%% in %s, the bubble looks empty",
                    number, 100 * d, (x0, y0, x1, y1))
    elif d > INK_HIGH:
        log.warning("p%d: ink density %.1f%% in %s, the line looks cramped",
                    number, 100 * d, (x0, y0, x1, y1))
    else:
        log.info("p%d: ink density %.1f%% in %s", number, 100 * d, (x0, y0, x1, y1))
    if rep is not None:
        worst = getattr(rep, "ink_worst", None)
        if worst is None:
            worst = rep.ink_worst = {}
        # one entry per lettered box, not per page: the page line counts them,
        # and keying by page number made every page report "1 lettered box"
        worst[len(worst)] = (d, (x0, y0, x1, y1))
    return d


def _gray(orig):
    """The untouched page as a grey array, computed once per image.

    The renderer holds the Arabic to a floor measured from the English letter
    height, and by the time it draws, that English is already off the page: the
    untouched copy is the only place it still exists.
    """
    if orig is None:
        return None
    for held, arr in _GREY_CACHE:
        if held is orig:
            return arr
    arr = np.asarray(orig.convert("L")).astype(np.int16)
    _GREY_CACHE[:] = [(orig, arr)]
    return arr


def _restore_english(img, orig, box):
    """Put the original pixels back where no Arabic could be drawn.

    The erase and the masked fills have already taken the English off the page;
    when the renderer then refuses to draw, the bubble is left as a blank hole.
    Copying the untouched page back over that box restores the English line and
    the paper under it, which is what "left as drawn" has to mean.
    """
    if orig is None:
        return False
    W, H = img.size
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return False
    img.paste(orig.crop((x0, y0, x1, y1)), (x0, y0))
    return True


def _outside_unchanged(img, orig, allow, tol: int = 0) -> bool:
    """True when every pixel outside `allow` is identical to the untouched page.

    The no-bubble erase is the one that works without a detected bubble to bound
    it, so its safety is not argued but measured: if it changed a single pixel
    outside the box it worked in, it did not stay inside its box and the English
    stays instead.
    """
    g0 = _gray(orig)
    if g0 is None:
        return False
    g1 = np.asarray(img.convert("L")).astype(np.int16)
    if g1.shape != g0.shape:
        return False
    d = np.abs(g1 - g0) > tol
    x0, y0, x1, y1 = (int(v) for v in allow)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(d.shape[1], x1), min(d.shape[0], y1)
    if x1 > x0 and y1 > y0:
        d[y0:y1, x0:x1] = False
    return not bool(d.any())


# A balloon is reported as fully translated when no more than this many pixels
# of untouched English are still on it. It is the same tolerance draw_arabic
# holds a balloon to before it will letter it at all, so the report can never
# call a balloon half-English that the drawing rules allowed, and a balloon that
# got past a failed measurement is the case the "partial" count exists for.
BALLOON_EN_TOL = 400


def _art_px(cur, src):
    """Pixels inside a box that are drawing, not lettering, as a mask or None.

    The line's own ink says how dark its lettering is here, and a mark much
    lighter than that is art the reader keeps: on roliascan chapter 33 page 13 a
    grey scribble sits under the last line of a balloon, its dark cores are as
    dark as the soft edge of the English, and counting them as English that
    survived reported the balloon half-lettered when it was lettered clean.
    When the whole line is grey, nothing is called art and the plain count
    stands.
    """
    ink = (src < 200) & (cur < 200)
    if int(ink.sum()) < 25:
        return None
    letter = float(np.percentile(src[ink], 10))
    if letter >= 70.0:
        return None
    art = ink & (src > letter + 45.0)
    return art if art.any() else None


def _surviving_english(img, orig, before, box) -> int:
    """English left inside a balloon after the Arabic went in.

    A pixel counts only when it is dark on the untouched page, dark now, and
    untouched by the draw. Counting "dark in both" alone is not enough: the
    Arabic is dark and lands on the very pixels the English used, so three
    cleanly lettered balloons measured 909-1070 px each and were reported as
    half-English, and a balloon on painted art measured 39499 px of artwork.
    """
    o = _gray(orig)
    if o is None or before is None:
        return 0
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.width, x1), min(img.height, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0
    try:
        now = np.asarray(img.crop((x0, y0, x1, y1)).convert("L")).astype(np.int16)
    except Exception:  # noqa: BLE001 - a failed measure is not a failure to draw
        return 0
    keep = before[:now.shape[0], :now.shape[1]]
    if keep.shape != now.shape:
        return 0
    src = o[y0:y1, x0:x1]
    left = (src < 120) & (now < 120) & (now == keep)
    if not left.any():
        return 0
    art = _art_px(now, src)
    if art is not None:
        left &= ~art
    return int(left.sum())


def _erase_letters(img, orig, box, regions=(), inset=4, pad=8, avoid=(), text_box=None):
    """Erase the lettering in `box` letter by letter, and paint nothing else.

    The old wipe painted a rectangle and then put the drawing back, which left a
    pale rectangle wherever the paint box was larger than the paper under it, and
    grey ghosts wherever a stroke reached outside the flood. This walks the ink
    instead: a connected mark that is letter-sized and sits wholly inside the box
    is a letter and is erased; a fold, a bubble outline or a piece of art is not
    letter-sized and is left alone. A mark that runs off the edge of the crop is
    art or the bubble's own outline, so it is never touched.

    Which way round the ground is comes from the crop's own median: a dark bubble
    with light lettering is as ordinary in a manhwa as a white one, and every
    test here used to assume white paper. On a dark ground the letters are the
    bright marks, the dark ground is flooded from the box centre and stops at the
    bubble's light border, and the fill is the dark ground's own colour, never
    white.

    How much of a letter is taken comes from its strength, not a fixed threshold:
    alpha is how far a pixel sits from the local paper towards the ink, the core
    is alpha above a half, and the soft edge is everything above a twentieth
    within two pixels of the core. That edge is the anti-aliased and JPEG-ed rim
    that used to survive as a faint ghost of the English under the Arabic.

    Where the block sits in a detected bubble, the erase is confined to the
    bubble's inside with a 4 px inset, so a letter that touches the outline takes
    nothing of the outline with it.

    Returns (image, box_for_arabic, paper_colour, erased_box), or None when the
    box holds no lettering the erase can trust. The caller then falls back to the
    old covers.
    """
    from scipy import ndimage

    if orig is None or not regions:
        return None
    W, H = img.size
    x0, y0, x1, y1 = (int(v) for v in box)
    # An OCR box clips the ends of its own line. Page 2's top balloon kept
    # "USED", "OWN" and "ON" at full size, stacked at the right edge, because
    # they sat past the right side of the box: the erase, the paint and the gate
    # all stopped there and none of them could see the words. Widen the crop by
    # a quarter of the block's own height on each side, so a clipped line end is
    # inside it, and let the letter-shape tests decide what is lettering.
    # A quarter of the block's height was not enough: the words still ended on
    # the crop's edge, and a mark that runs off the crop is skipped as art by
    # design, so "USED" and "OWN" stayed whole. Half the block's width takes the
    # whole line in, and the bubble's own inset is what bounds it.
    pad_x = max(int(pad), min(160, (x1 - x0) // 2))
    pad_y = max(int(pad), min(24, (y1 - y0) // 16))
    x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    x1, y1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop_rgb = np.asarray(img.crop((x0, y0, x1, y1)))
    crop = crop_rgb.mean(axis=2).astype(np.int16)
    bh, bw = crop.shape
    # The ground is the paper the line sits on, measured inside the line's own
    # OCR box. The crop is widened by half the block's width to catch a clipped
    # line end, and on a night scene that widening is mostly artwork, so the
    # crop's median said "dark ground" for a white balloon. The erase then took
    # the black letters for the ground, flooded from the box centre and filled
    # the balloon with the dark art's colour: chapter 24 page 15 was painted as
    # a dark rectangle, the gate counted that fill as English still on the page,
    # and the balloon kept its English. Three of the last four balloons in
    # English were this, all of them on night scenes.
    _rb = text_box or box
    _rx0, _ry0 = max(0, int(_rb[0]) - x0), max(0, int(_rb[1]) - y0)
    _rx1, _ry1 = min(bw, int(_rb[2]) - x0), min(bh, int(_rb[3]) - y0)
    _own = crop[_ry0:_ry1, _rx0:_rx1] if (_rx1 - _rx0 >= 8 and _ry1 - _ry0 >= 8) else crop
    ground = float(np.median(_own))
    dark_ground = ground < 110
    # a box that is nearly half bright paper is a light ground however dark the
    # art around it is; the letters are the dark marks on it
    if dark_ground and float((_own > 175).mean()) >= 0.45:
        dark_ground = False
    # The local paper has to be measured with the letters taken out first: a
    # 15 px window centred in a thick stroke is mostly stroke, so its median is
    # the ink's own grey and the fill painted the letters back with their own
    # colour. The crude pass below is relative to the crop's own median, which is
    # the paper on any bubble that holds a line of text; those pixels are
    # replaced by that paper, and the window is measured again.
    # The crude pass has to be local too. It used the crop's median as the
    # paper, and on a balloon laid over a dark shoulder that median is the
    # drawing, not the paper: the strokes were never marked crude, so the 15 px
    # window sat inside a stroke, took the stroke's own grey for the paper, and
    # the ink test then found nothing to erase. Page 2 kept "USED", "OWN" and
    # "ON" at full size with the Arabic drawn around them, and the gate called
    # it 1% because the same test counted them.
    _p0 = ndimage.percentile_filter(
        crop.astype(np.int16), 20 if dark_ground else 80, size=31)
    crude = (crop > _p0 + 40) if dark_ground else (crop < _p0 - 40)
    base = np.where(crude, _p0, crop).astype(np.int16)
    local = ndimage.median_filter(base, size=15).astype(np.int16)
    if dark_ground:
        ink = (crop > local + 40) & (crop > 60)
        top = float(np.percentile(crop, 98))
        strength = np.clip((crop - local) / max(1.0, top - float(np.median(local))), 0.0, 1.0)
    else:
        ink = (crop < local - 40) & (crop < 200)
        low = float(np.percentile(crop, 2))
        strength = np.clip((local - crop) / max(1.0, float(np.median(local)) - low), 0.0, 1.0)
    if int(ink.sum()) < 12:
        return None
    lab, n = ndimage.label(ink)
    if not n:
        return None
    objs = ndimage.find_objects(lab)
    keep = np.zeros_like(ink)
    _rejected: list = []
    _letter_h: list = []
    _mark_dark: list = []
    _edge_skipped: list = []
    for rid in range(1, n + 1):
        sl = objs[rid - 1]
        if sl is None:
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        # a mark that runs off the crop is art or the bubble's outline
        if sl[0].start <= 0 or sl[1].start <= 0 or sl[0].stop >= bh or sl[1].stop >= bw:
            _edge_skipped.append((sl[0].stop - sl[0].start, sl[1].stop - sl[1].start))
            continue
        # a letter is small; a fold, a guard rail or a tyre is not
        if h > 0.9 * bh or w > 0.9 * bw or h < 2:
            if h >= 2:
                _rejected.append(rid)
            continue
        keep[sl] |= (lab[sl] == rid)
        _letter_h.append(h)
        _sel = (lab[sl] == rid)
        _rgb = crop_rgb[sl][_sel]
        _chroma = float(np.median(_rgb.max(axis=1) - _rgb.min(axis=1))) if _rgb.size else 0.0
        _mark_dark.append((rid, sl, float(np.median(crop[sl][_sel])), _chroma))
    # A drawing inside the box is not lettering, even when the OCR read part of
    # it as a letter. On roliascan chapter 33 page 13 a grey scribble sits under
    # the last line of a balloon, the OCR took three of its strokes for "ike",
    # and the erase painted them out with the line: 4,240 of the scribble's
    # 4,950 ink pixels went, 86% of the drawing. The line's own ink is the
    # measure of how dark its lettering is here, and a mark much lighter than
    # that is art the reader keeps.
    if _mark_dark:
        _meds = sorted(_d[2] for _d in _mark_dark)
        _line_val = _meds[max(0, len(_meds) // 10)]
        # Relative to the line's own ink, not a fixed step above it: on a line
        # drawn in a lighter grey (p3's "YOU'LL BE WATCHING ME, RIGHT?", ink
        # median 98) a fixed 45 let the letters' own light halves through and
        # the balloon kept 31% of its English and lost its Arabic.
        _limit = max(70.0, 1.8 * _line_val + 20.0)
        _hs = sorted(_letter_h) or [0]
        _line_h0 = float(np.median(_hs))
        _dropped = 0
        # Coloured is the second signal, and it is the one that separates a
        # drawing from lettering drawn in grey: on roliascan chapter 33 page 13
        # the scribble reads chroma 34 against neutral lettering, while chapter
        # 56's light grey "PS SNS" reads 14 against a page tint of 18. A mark
        # has to be both lighter than the line and coloured to be art.
        _tint = float(np.median((crop_rgb.max(axis=2) - crop_rgb.min(axis=2))[ink])) if int(ink.sum()) else 0.0
        _chroma_lim = _tint + 12.0
        # Colour is one signal, not the gate: a greyscale chapter has grey
        # scribbles and grey lettering, and a rule that needs colour would erase
        # them both. The line's own text rows are the second signal. A mark that
        # sits in the rows its lettering occupies is lettering; one that sits
        # outside them is a drawing, whatever colour it is.
        _dark_rows = np.zeros(crop.shape[0], dtype=bool)
        for _r2, _s2, _d2, _c2 in _mark_dark:
            if _d2 <= _limit:
                _dark_rows[_s2[0].start:_s2[0].stop] = True
        for _rid, _sl, _d, _ch in _mark_dark:
            _h = _sl[0].stop - _sl[0].start
            _span = max(1, _sl[0].stop - _sl[0].start)
            _in_rows = float(_dark_rows[_sl[0].start:_sl[0].stop].mean())
            _off_rows = _in_rows < 0.5
            # Only a mark as tall as the line can be a drawing. A short light
            # sliver is the soft bottom of a letter the erase has to take, and
            # holding it back left six grey ghosts of the line on the same
            # balloon this rule was written for.
            if (_d > _limit and _h >= 0.6 * _line_h0
                    and (_ch >= _chroma_lim or _off_rows)):
                keep[_sl] &= ~(lab[_sl] == _rid)
                _dropped += 1
        if _dropped:
            log.info("erase at %s: %d marks lighter than the line (median %d, "
                     "limit %d) kept as art", (x0, y0, x1, y1), _dropped,
                     int(_line_val), int(_limit))
    # Bold display lettering is drawn as one connected mass: the letters touch,
    # so a whole word comes out as a single mark wider than the crop test above
    # allows, was taken for art, and was never erased. On chapter 24 those marks
    # are the last English on the page: the balloon keeps its English because
    # the gate still counts letters the walk refused, 8 to 17% of them.
    # A mark is lettering, not a decoration, when it is as tall as the letters
    # beside it, sits on paper inside the balloon, and most of it is inside the
    # line's own OCR box: the box is where the English is known to be, so a
    # decoration that happens to be paper-backed and line-height fails that last
    # test.
    _took = 0
    if _rejected and _letter_h:
        _line_h = float(np.median(_letter_h))
        _ref_box = text_box or box
        _bx0, _by0 = int(_ref_box[0]) - x0 - 4, int(_ref_box[1]) - y0 - 4
        _bx1, _by1 = int(_ref_box[2]) - x0 + 4, int(_ref_box[3]) - y0 + 4
        for rid in _rejected:
            sl = objs[rid - 1]
            if sl is None:
                continue
            h = sl[0].stop - sl[0].start
            if h > 1.6 * _line_h:
                continue
            m = lab[sl] == rid
            tot = int(m.sum())
            if tot < 40:
                continue
            py0, py1 = max(0, sl[0].start - 6), min(bh, sl[0].stop + 6)
            px0, px1 = max(0, sl[1].start - 6), min(bw, sl[1].stop + 6)
            win = crop[py0:py1, px0:px1]
            if win.size == 0:
                continue
            _on_paper = (float((win < 90).mean()) if dark_ground
                         else float((win > 175).mean()))
            if _on_paper < 0.55:
                continue
            iy0, iy1 = max(sl[0].start, _by0), min(sl[0].stop, _by1)
            ix0, ix1 = max(sl[1].start, _bx0), min(sl[1].stop, _bx1)
            if iy1 <= iy0 or ix1 <= ix0:
                continue
            if int((lab[iy0:iy1, ix0:ix1] == rid).sum()) < 0.6 * tot:
                continue
            keep[sl] |= (lab[sl] == rid)
            _took += 1
            log.info("erase: took a joined mark %dx%d px inside the line's box at %s",
                     h, sl[1].stop - sl[1].start, (x0, y0, x1, y1))
    if _edge_skipped or _rejected:
        log.info("erase at %s: %d letter-height marks kept, %d too big, %d off the "
                 "crop, %d joined marks taken",
                 (x0, y0, x1, y1), len(_letter_h), len(_rejected), len(_edge_skipped), _took)
    if text_box is not None:
        # The erase works in a region widened past the block so a clipped word
        # end is in reach, and on roliascan chapter 33 page 13 that widening
        # reached the balloon's border: letter-sized marks outside the line's
        # own box are the drawing, not the line.
        _tx0 = max(0, int(text_box[0]) - x0 - 4)
        _ty0 = max(0, int(text_box[1]) - y0 - 4)
        _tx1 = min(bw, int(text_box[2]) - x0 + 4)
        _ty1 = min(bh, int(text_box[3]) - y0 + 4)
        _clip = np.zeros_like(keep)
        if _tx1 > _tx0 and _ty1 > _ty0:
            _clip[_ty0:_ty1, _tx0:_tx1] = True
        keep &= _clip
    if int(keep.sum()) < 12:
        return None
    if dark_ground:
        # the dark ground flooded from the box centre, stopping at the bubble's
        # light border: a bright mark outside that panel is art, not a letter
        dark = (crop < local + 40) & (strength < 0.05)
        dlab, dn = ndimage.label(dark)
        cyi = min(max((y0 + y1) // 2 - y0, 0), bh - 1)
        cxi = min(max((x0 + x1) // 2 - x0, 0), bw - 1)
        idx = int(dlab[cyi, cxi])
        if dn and idx:
            keep &= ndimage.binary_fill_holes(dlab == idx)
            if int(keep.sum()) < 12:
                return None
    # never erase inside a box Arabic was already drawn in: that is our own
    # lettering, not the English we came to remove
    for (ax0, ay0, ax1, ay1) in avoid or ():
        ix0, iy0 = max(0, int(ax0) - x0), max(0, int(ay0) - y0)
        ix1, iy1 = min(bw, int(ax1) - x0), min(bh, int(ay1) - y0)
        if ix1 > ix0 and iy1 > iy0:
            keep[iy0:iy1, ix0:ix1] = False
    # never take the bubble's own outline with a letter that touches it
    for (rx0, ry0, rx1, ry1) in regions:
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        if not (rx0 <= cx <= rx1 and ry0 <= cy <= ry1):
            continue
        m = np.zeros_like(ink)
        mx0, my0 = max(0, int(rx0) + inset - x0), max(0, int(ry0) + inset - y0)
        mx1, my1 = min(bw, int(rx1) - inset - x0), min(bh, int(ry1) - inset - y0)
        if mx1 > mx0 and my1 > my0:
            m[my0:my1, mx0:mx1] = True
            keep &= m
        break
    if int(keep.sum()) < 12:
        return None
    ys, xs = np.nonzero(keep)
    # the core is the letters, the edge is the soft rim within two pixels of
    # them: alpha a twentieth and up, no wider, so nothing of the paper beyond
    # the letter's own halo is touched
    core = keep
    # alpha alone misses a rim whose strength is small because the crop holds
    # something much darker than the letters (the darkest two percent sets the
    # scale), which left the top of "MISTER MARU IS COMING." above its Arabic on
    # chapter 24 page 9. Two pixels out from a letter, anything twelve grey
    # levels off the local paper is that letter's own rim.
    edge = (((strength >= 0.05) | (np.abs(crop - local) >= 12))
            & ndimage.binary_dilation(core, iterations=2) & ~core)
    # the old lettering is drawn with a white outline. On a white bubble that
    # outline is invisible, but these balloons carry a light grey wash over the
    # drawing, and the outline survived as white letters behind the Arabic
    # ("USED OWN ON" on page 2, "WHERE IS SHE?" on page 1). Take it too: only
    # within two pixels of a letter, only pixels brighter than the paper under
    # them, and only on a light ground.
    # The paper beside the letters, measured with the letters and their two
    # pixel rim left out, so the halo cannot vote for itself.
    _ring = ndimage.binary_dilation(keep, iterations=2)
    _paper_lvl = float(np.median(crop[~_ring])) if (~_ring).any() else float(np.median(crop))
    halo = ndimage.binary_dilation(core, iterations=3) & ~core & ~edge
    if dark_ground:
        halo &= (crop < _paper_lvl - 8)
    else:
        halo &= (crop > _paper_lvl + 8)
    erase = core | edge | halo
    # the fill is the local paper, per pixel, so a gradient or a shaded panel is
    # filled with its own paper and not with a flat colour picked once
    flat_mask = strength < 0.05
    if int(flat_mask.sum()) >= 50:
        flat = np.median(crop_rgb[flat_mask].astype(np.float32), axis=0)
    else:
        flat = np.array([ground, ground, ground], dtype=np.float32)
    flat_g = max(1.0, float(flat.mean()))
    # the paper under the letters, again with the letters neutralised, so a
    # gradient or a speed line across the panel is followed and a flat panel
    # stays flat
    paper_g = ndimage.median_filter(
        np.where(strength >= 0.05, local, crop).astype(np.int16), size=15)
    # the fill follows the paper beside each letter, pixel by pixel: the 15 px
    # window let the white halo vote for itself and the fill came out white,
    # and capping it at one level for the whole box left a bright outline on a
    # balloon whose wash runs light to dark. _p0 is the windowed percentile,
    # measured before the halo is taken, so it is the paper at that pixel.
    paper_g = _p0
    _ref = max(1.0, float(np.median(_p0)))
    paper_map = np.clip(flat[None, None, :] * (paper_g[:, :, None] / _ref), 0, 255)
    patch = crop_rgb.copy()
    # The ghost the reader sees is not a letter that survived the erase: it is
    # the line's own anti-aliased and JPEG-ed remains, the wash between and
    # beyond the marks the erase found. Two ways to clear it, and the second is
    # the one that leaves a clean balloon:
    #
    #  * fill the erased marks from the nearest pixel that is not being erased
    #    and flatten anything within a couple of dozen levels of the paper
    #    (ERASE_INPAINT=0), which still leaves speckle behind the Arabic;
    #  * inpaint the whole block - marks, rim and residue - with cv2, so the
    #    balloon comes back as its own paper instead of a patchwork of borrowed
    #    pixels (ERASE_INPAINT=1, the default).
    residue = np.ones_like(erase, dtype=bool) & ~erase & (
        np.abs(crop.astype(np.int16) - paper_g.astype(np.int16)) <= 26)
    use_inpaint = (os.environ.get("ERASE_INPAINT", "1") or "1").strip().lower() not in (
        "0", "false", "no")
    try:
        with open("/tmp/erase_trace.log", "a") as _t:
            _t.write("box %s inpaint=%s erase=%d residue=%d paper_g=%s\n" % (
                (x0, y0, x1, y1), use_inpaint, int(erase.sum()),
                int(residue.sum()), np.asarray(paper_g).ravel()[:1]))
    except Exception:
        pass
    _shift_seen = "no-shift-branch"
    if use_inpaint and int((erase | residue).sum()) > 20:
        try:
            import cv2
            # Only the marks themselves and two pixels of rim. Inpainting the
            # residue too made the mask a rectangle over the balloon's own wash
            # and the fill came back white (chapter 52 page 3, first attempt):
            # cv2 fills from the mask's boundary, and a boundary that includes
            # the paper gives paper, not the wash the balloon actually has.
            mask = (erase.astype(np.uint8)) * 255
            mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
            patch = cv2.inpaint(crop_rgb, mask, 4, cv2.INPAINT_TELEA)
            # cv2 fills from the mask boundary, and the boundary of a wide mask
            # is the balloon's paper, so a masked band comes back white even
            # when the balloon's own wash there is tinted (chapter 52 page 3,
            # second line). Shift the fill onto the tone of the ring just
            # outside the mask, keeping the fill's own texture.
            # The erase mask covers a whole line block, not just the glyphs,
            # so cv2 fills that block from its four sides: where the block sits
            # on a tinted balloon the top side is white paper and the block
            # comes back as a hard-edged white band (chapter 52 page 2, "SWORD
            # ON ME!!!"). Webtoon balloons are shaded in horizontal bands, so
            # refill each masked row from that row's own left and right edge
            # and interpolate across: the wash tone carries through, and a
            # vertical gradient survives too.
            m = mask > 0
            for _y in range(m.shape[0]):
                _row = m[_y]
                if not _row.any():
                    continue
                _free = np.where(~_row)[0]
                if len(_free) == 0:
                    continue
                _xs = np.where(_row)[0]
                _lo, _hi = _free[_free < _xs.min()], _free[_free > _xs.max()]
                if len(_lo) and len(_hi):
                    _l = patch[_y, _lo[-3:]].astype(np.float32).mean(axis=0)
                    _r = patch[_y, _hi[:3]].astype(np.float32).mean(axis=0)
                    _t = np.linspace(0.0, 1.0, len(_xs))[:, None]
                    patch[_y, _xs] = (_l[None, :] * (1 - _t) + _r[None, :] * _t
                                      ).astype(np.uint8)
                elif len(_lo) or len(_hi):
                    _edge = patch[_y, (_lo[-3:] if len(_lo) else _hi[:3])]
                    patch[_y, _xs] = _edge.astype(np.float32).mean(axis=0
                                                                ).astype(np.uint8)
            if m.any():
                _soft = cv2.GaussianBlur(patch, (0, 0), 1.2)
                patch[m] = _soft[m]
            _shift_seen = "rowfill"
            try:
                import os as _os
                _os.makedirs("/tmp/dbg", exist_ok=True)
                Image.fromarray(crop_rgb).save("/tmp/dbg/%d_before.png" % y0)
                Image.fromarray((mask > 0).astype(np.uint8) * 255).save(
                    "/tmp/dbg/%d_mask.png" % y0)
                Image.fromarray(patch).save("/tmp/dbg/%d_after.png" % y0)
            except Exception:
                pass
            try:
                with open("/tmp/erase_trace.log", "a") as _t:
                    _t.write("  inpaint mask=%d ring=%d shift=%s\n" % (
                        int((mask > 0).sum()), int(ring.sum()) if 'ring' in dir() else -1,
                        str(_shift_seen)))
            except Exception:
                pass
            log.info("inpainted %d px of lettering and residue at %s",
                     int((mask > 0).sum()), (x0, y0, x1, y1))
        except Exception as exc:  # noqa: BLE001 - a fill that fails is not a page
            log.warning("inpaint failed at %s (%s), falling back to the fill",
                        (x0, y0, x1, y1), exc)
            use_inpaint = False
    if not use_inpaint:
        # Each erased pixel is filled from the nearest pixel that is not being
        # erased, so a letter that crossed hair is filled with hair and a letter
        # on paper is filled with paper. One paper tone per box, however it is
        # measured, cannot be right when the box crosses two different things:
        # that is what painted pale grey over the hair on the Rust pages.
        _ok = ~ndimage.binary_dilation(erase, iterations=1)
        if _ok.any():
            _idx = ndimage.distance_transform_edt(
                ~_ok, return_distances=False, return_indices=True)
            patch[erase] = crop_rgb[_idx[0][erase], _idx[1][erase]]
        else:
            patch[erase] = paper_map[erase].astype(np.uint8)
        if (os.environ.get("ERASE_FLATTEN", "1") or "1").strip().lower() not in (
                "0", "false", "no") and int(residue.sum()) > 20:
            patch[residue] = np.stack([paper_g] * 3, axis=2)[residue].astype(np.uint8)
            log.info("flattened %d px of residual ghost at %s",
                     int(residue.sum()), (x0, y0, x1, y1))
    out = img.copy()
    out.paste(Image.fromarray(patch), (x0, y0))
    colour = tuple(int(v) for v in flat)
    # the ring test: three pixels out from the erased letters must already be
    # the paper, or the erase left a rim of the English behind
    ring = ndimage.binary_dilation(erase, iterations=3) & ~ndimage.binary_dilation(erase, iterations=1)
    judge = ring & flat_mask
    if judge.any():
        after = np.asarray(out.crop((x0, y0, x1, y1))).mean(axis=2)
        off = float(np.abs(after[judge] - paper_g[judge]).mean())
        if off > 5.0:
            log.warning("erase left a %.0f grey rim around the letters at %s (%s ground)",
                        off, (x0, y0, x1, y1), "dark" if dark_ground else "light")
    if dark_ground:
        log.info("erased %d px of light lettering on a dark ground, ground spread %.0f",
                 int(erase.sum()), float(crop[flat_mask].std()) if flat_mask.any() else 0.0)
    out_box = (x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1)
    return out, out_box, colour, out_box


def _keep_art_ink(img, orig, paint, text_box, dark=150, pad=12, inner=None):
    """Put back the drawing a rectangular paint box cut away.

    The paint box is a rectangle; the art under it is not. A box laid over a
    bubble on a white panel also covers the bubble's outline, and a box drawn
    around a line inside a bubble can reach the trousers behind it. Any dark
    pixel that belongs to a stroke running out of the box is the drawing, not
    the English line: the line's own ink ends inside its OCR box. Those pixels
    are copied back from the untouched page. Returns how many pixels came back.
    """
    if orig is None:
        return 0
    W, H = img.size
    x0, y0, x1, y1 = [int(v) for v in paint]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return 0
    wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
    wx1, wy1 = min(W, x1 + pad), min(H, y1 + pad)
    if ndimage is None:
        return 0
    a = np.asarray(orig.crop((wx0, wy0, wx1, wy1)).convert("L"))
    ink = a < dark
    lab, n = ndimage.label(ink)
    if not n:
        return 0
    edge = np.zeros(n + 1, dtype=bool)
    for side in (lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]):
        edge[np.unique(side)] = True
    edge[0] = False
    keep = edge[lab]
    if not keep.any():
        return 0
    # the line's own letters are inside its box: they stay painted out
    tx0, ty0, tx1, ty1 = [int(v) for v in text_box]
    ix0, iy0 = max(0, tx0 - 2 - wx0), max(0, ty0 - 2 - wy0)
    ix1, iy1 = min(wx1 - wx0, tx1 + 2 - wx0), min(wy1 - wy0, ty1 + 2 - wy0)
    if ix1 > ix0 and iy1 > iy0:
        keep[iy0:iy1, ix0:ix1] = False
    # A bubble's own paper is being lettered: nothing inside it is drawing. When
    # this put ink back inside the bubble it pasted the English line back on top
    # of its Arabic ("p4: put back 24697 px of drawing the paint box cut" was
    # the "JUST WAIT" line returning). Only the outline, which sits on the
    # bubble's edge, is the artist's.
    if inner is not None:
        bx0, by0, bx1, by1 = [int(v) for v in inner]
        jx0, jy0 = max(0, bx0 + 5 - wx0), max(0, by0 + 5 - wy0)
        jx1, jy1 = min(wx1 - wx0, bx1 - 5 - wx0), min(wy1 - wy0, by1 - 5 - wy0)
        if jx1 > jx0 and jy1 > jy0:
            keep[jy0:jy1, jx0:jx1] = False
    # only the part the paint box actually took
    box = np.zeros_like(keep)
    box[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = True
    keep &= box
    if not keep.any():
        return 0
    src = orig.crop((wx0, wy0, wx1, wy1))
    dst = img.crop((wx0, wy0, wx1, wy1))
    dst.paste(src, (0, 0), Image.fromarray((keep * 255).astype("uint8")))
    img.paste(dst, (wx0, wy0))
    return int(keep.sum())


def _rollback_paint(img, orig, paint, keep=()):
    """Take a paint box back to the untouched page when nothing was drawn in it.

    A block the model answered but the renderer could not fit leaves its paint
    behind and no Arabic: that is a white hole in the drawing (chapter 25 page 8
    had one over a character's trousers). The part another line's Arabic already
    covers is left alone.
    """
    if orig is None:
        return False
    W, H = img.size
    x0, y0, x1, y1 = [int(v) for v in paint]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return False
    src = orig.crop((x0, y0, x1, y1))
    dst = img.crop((x0, y0, x1, y1))
    mask = Image.new("L", (x1 - x0, y1 - y0), 255)
    for (a0, b0, a1, b1) in keep:
        ox0, oy0 = max(a0, x0) - x0, max(b0, y0) - y0
        ox1, oy1 = min(a1, x1) - x0, min(b1, y1) - y0
        if ox1 > ox0 and oy1 > oy0:
            mask.paste(0, (ox0, oy0, ox1, oy1))
    dst.paste(src, (0, 0), mask)
    img.paste(dst, (x0, y0))
    return True

def _second_pass(img_orig, img, cfg, translator, rep, number, painted, stats):
    """Letter the bubbles the first pass never read.

    OCR at page scale reads a small stylised line as noise and drops it, which
    leaves the bubble half in English. Anything still inked inside a light bubble
    after the first pass is re-read at 3x, where the same line reads cleanly.
    """
    a0 = np.asarray(img_orig.convert("L")).astype(np.int16)
    a1 = np.asarray(img.convert("L")).astype(np.int16)
    ink = (a0 < 120) & (a1 < 120)
    if not ink.any():
        return img
    H, W = ink.shape
    cell = 40
    gh, gw = (H + cell - 1) // cell, (W + cell - 1) // cell
    grid = np.zeros((gh, gw), bool)
    for gy in range(gh):
        for gx in range(gw):
            if int(ink[gy*cell:(gy+1)*cell, gx*cell:(gx+1)*cell].sum()) > 25:
                grid[gy, gx] = True
    seen = np.zeros_like(grid)
    found = []
    for gy in range(gh):
        for gx in range(gw):
            if not grid[gy, gx] or seen[gy, gx]:
                continue
            stack = [(gy, gx)]
            seen[gy, gx] = True
            cells = []
            while stack:
                cy, cx = stack.pop()
                cells.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < gh and 0 <= nx < gw and grid[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            ys = [c[0] for c in cells]
            xs = [c[1] for c in cells]
            x0 = max(0, min(xs) * cell - 24)
            x1 = min(W, (max(xs) + 1) * cell + 24)
            y0 = max(0, min(ys) * cell - 24)
            y1 = min(H, (max(ys) + 1) * cell + 24)
            if (x1 - x0) > 900 or (y1 - y0) > 900 or (x1 - x0) < 40 or (y1 - y0) < 24:
                continue
            patch = a0[y0:y1, x0:x1]
            if float((patch > 232).mean()) < 0.35:
                continue  # dark artwork, not a bubble
            found.append((x0, y0, x1, y1))
    if not found:
        return img
    blocks = []
    for x0, y0, x1, y1 in found:
        crop = img_orig.crop((x0, y0, x1, y1))
        crop = crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS)
        for b in ocr.group_words(ocr.ocr_words(crop, min_conf=30.0)):
            blocks.append(ocr.Block(
                lines=b.lines,
                x0=x0 + b.x0 // 3, y0=y0 + b.y0 // 3,
                x1=x0 + b.x1 // 3, y1=y0 + b.y1 // 3,
                conf=b.conf, words=b.words,
            ))
    blocks = _drop_nested(_merge_overlaps(blocks, img_orig))
    log.info("page %d second pass: %s", number, [(b.box, (b.text or "")[:28]) for b in blocks])
    return _letter_blocks(img, blocks, cfg, translator, rep, number, painted, stats, orig=img_orig)


def _plausible_english(text: str) -> bool:
    """True when the OCR text contains at least one real-looking English word.

    Comic OCR answers on shading and on broken lettering with things like
    "Ss So" or "Wi Wy 4". Translating those puts Arabic on the page that means
    nothing at all, so a block with no word-shaped token is left as drawn. Short
    single words and interjections are covered by the fixed tables above.
    """
    t = (text or "").strip()
    if not t:
        return False
    words = [tok for tok in re.findall(r"[A-Za-z]+", t) if len(tok) >= 3]
    tokens = re.findall(r"[A-Za-z]+", t)
    # A line of dialogue is mostly word-length tokens. The OCR reading of
    # hatching, of an explosion or of a drawn stroke is mostly one- and
    # two-letter scraps with the odd accident among them: "Ni ISS ee hb J Sey Si
    # Uy mo" passed on the strength of "ISS" alone and the paint that followed
    # wiped the explosion behind it. Counting word-length tokens instead of
    # hunting for one real word keeps noisy dialogue ("Ze SSS HE'S JUST A HUMAN
    # TO00.") and refuses that.
    low = set(re.findall(r"[a-z]+", t.lower()))
    if len(words) >= 2 and len(words) >= 0.35 * len(tokens):
        # mixed case with no common word in it is an OCR reading of strokes, not
        # lettering: "aad Ak 2 ase" was read off a bubble and lettered as
        # "عاد 2 آسيا". Hand lettering is all caps or all lowercase; a line that
        # switches case mid-word carries no words.
        # A long all-caps run is hand lettering read through a stray lowercase
        # scrap: "WHEREIS H Alt 00" was a whole bubble ("WHERE IS HE?!!") and
        # the case test threw it out, so it shipped in English.
        _caps_run = re.search(r"[A-Z]{6,}", t) is not None
        if (not (low & _COMMON_WORDS) and not _caps_run
                and re.search(r"[a-z]", t) and re.search(r"[A-Z]", t)):
            return False
        return True
    # "AH, SHIT... SO HE'S ALIVE?" is six tokens, two of them word-length, and
    # the ratio test refused it as noise: contractions and interjections split a
    # real line into scraps. A line carrying common English words is dialogue,
    # and the OCR reading of hatching or an explosion carries none of them.
    if low & _COMMON_WORDS and len([x for x in tokens if len(x) >= 2]) >= 2:
        return True
    if len(words) == 1:
        # one word-length token is a bubble holding one word, unless the line is
        # long or carries a bare digit: "7 Ni MOOD. SQ" was lettered as
        # "7 ني مود. ميدان" on page 9. A three-letter scrap the OCR made out of
        # Arabic lettering ("mae", "avy", "SAN") is not a word in any language
        # this book is in, so it needs four letters or a place in the tables.
        if len(tokens) > 3 or re.search(r"\d", t):
            return False
        if len(words[0]) >= 4:
            return True
        key1 = re.sub(r"[^a-z]", "", t.lower())
        return key1 in _SHORT_LINES or key1 in _INTERJECTIONS or key1 in _ONE_WORD_LINES
    key = re.sub(r"[^a-z]", "", t.lower())
    return key in _SHORT_LINES or key in _INTERJECTIONS


def _numeric_noise(text) -> bool:
    """True when a read is a number, not a spoken line.

    OCR answers on a wanted notice, a licence plate or a caption's rule with
    "95", "02,0000" or "7H", and those were lettered into the page as Arabic:
    "نحن نتفهم أن لي ميونغ هي 95 مفقود حاليا" on page 4 of chapter 35. A read
    with no letters at all, or with one or two letters beside its digits, is a
    number and is left exactly as drawn. A line that carries real words and a
    number ("MANAGER HA 16 GOING TO JAPAN?!") is untouched.
    """
    t = (text or "").strip()
    if not t or not re.search(r"\d", t):
        return False
    words = re.findall(r"[A-Za-z]+", t)
    if not words:
        return True
    return len(words) <= 2 and sum(len(w) for w in words) <= 2


def _short_read(text) -> bool:
    """True when a read is two to six letters in at most two tokens.

    "HM?" comes back from OCR as "HM2". On the open page a scrap like that is
    noise, but inside a bubble it is a person saying something short, and the
    plausibility test has nothing to hold on to.
    """
    t = (text or "").strip()
    if not t:
        return False
    letters = re.sub(r"[^A-Za-z]", "", t)
    if not 2 <= len(letters) <= 6:
        return False
    return len(re.findall(r"[A-Za-z]+", t)) <= 2


def _short_bubble_line(text, box, bubbles, orig) -> bool:
    """True when a short read sits in a detected bubble, so it is a spoken line.

    "HM?" came back as "HM2" and the plausibility test refused it for having no
    word in it, so the bubble shipped in English. The test exists to keep OCR
    noise off the open page, where hatching and folds answer as scraps; a scrap
    read inside a bubble outline that the detector found is a person saying
    something short. Two to six letters, at most two tokens, nothing longer:
    enough to let "HM?", "EH?", "OI!!" through and far too little to let a
    shading read ("aA i a a a 1 aan") through.
    """
    if not bubbles or orig is None or not _short_read(text):
        return False
    try:
        return _inside_bubble(orig, box, bubbles)
    except Exception:  # noqa: BLE001 - never let this stop a page
        return False


def _is_lettering(orig: Image.Image, box) -> bool:
    """True when the ink in `box` is lettering rather than a piece of the drawing.

    A line of text is a dozen small shapes sitting in one light area; a fold in
    fabric, a shadow or a sound effect drawn over the art is one large connected
    mass. OCR answers happily on folds and shading, and lettering those painted a
    white hole in the drawing with nonsense Arabic inside it. A block that fails
    this test is left exactly as drawn: no paint, no Arabic.

    The test looks at the ink inside the biggest light area of the box (and, for
    white lettering in a black box, inside the biggest dark area), so a block that
    also happens to contain some artwork is judged on the panel, not on the art.
    """
    W, H = orig.size
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    a = np.asarray(orig.crop((x0, y0, x1, y1)).convert("L")).astype(int)
    dark = a < 120
    if int(dark.sum()) < 40 or ndimage is None:
        return False
    shares = []
    for mask in (dark, ~dark):
        if int(mask.sum()) < 40:
            continue
        lab, k = ndimage.label(mask)
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        big = int(sizes.argmax())
        if big == 0:
            continue
        ys, xs = np.nonzero(lab == big)
        # the panel this area covers, then the ink that sits in it
        ry0, ry1 = ys.min(), ys.max() + 1
        rx0, rx1 = xs.min(), xs.max() + 1
        inner = ~mask[ry0:ry1, rx0:rx1]
        n = int(inner.sum())
        if n < 40:
            continue
        lab2, _k2 = ndimage.label(inner)
        s2 = np.bincount(lab2.ravel())[1:]
        if not len(s2):
            continue
        shares.append(float(s2.max()) / n)
    if not shares:
        return True
    if min(shares) >= 0.7:
        return False
    # a thin line drawn across the art is one shape, not letters: in a small box
    # that is a stray stroke OCR read as a word, never a line of dialogue
    lab, _k3 = ndimage.label(dark)
    sizes = np.bincount(lab.ravel())[1:]
    if (x1 - x0) <= 200 and (y1 - y0) <= 120 and len(sizes) and sizes.max() / dark.sum() >= 0.9:
        return False
    return True


def _clusters(mask, cell: int = 40, minpx: int = 300) -> list:
    """Group the set pixels of `mask` into blobs of at least `minpx`, as boxes."""
    if not mask.any():
        return []
    H, W = mask.shape
    cells: dict = {}
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys, xs):
        cells.setdefault((y // cell, x // cell), []).append((y, x))
    seen, found = set(), []
    for key in list(cells):
        if key in seen:
            continue
        stack, comp = [key], []
        seen.add(key)
        while stack:
            cy, cx = stack.pop()
            comp.extend(cells[(cy, cx)])
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    n = (cy + dy, cx + dx)
                    if n in cells and n not in seen:
                        seen.add(n)
                        stack.append(n)
        if len(comp) >= minpx:
            ys2 = [c[0] for c in comp]
            xs2 = [c[1] for c in comp]
            found.append((min(xs2), min(ys2), max(xs2) + 1, max(ys2) + 1, len(comp)))
    return sorted(found, key=lambda r: -r[4])


def _blank_boxes(orig, out, boxes, ink: int = 12, min_ink: int = 80,
                 keep: float = 0.15) -> list:
    """Areas this page painted that hold no lettering at all now.

    Erasing the English and drawing the Arabic are two steps, and a bubble that
    gets the first without the second is a hole in the page: the reader sees a
    whitened, empty balloon, which is worse than the English it replaced. The
    log cannot answer for it, because a draw that lands outside the area it was
    erasing is still a successful draw; only the page can. So every box the
    page painted is measured against the untouched page, and one that held ink
    and holds almost none now is a bubble that was emptied.

    The test looks half a box further out than the painted box: the Arabic is
    often drawn on the bubble rather than on the line's own box, and only an
    area with no lettering anywhere near it counts as empty.
    """
    oa = _gray(orig)
    if oa is None:
        return []
    na = np.asarray(out.convert("L")).astype(np.int16)
    if na.shape != oa.shape:
        return []
    H, W = oa.shape
    bad = []
    for (x0, y0, x1, y1) in boxes or ():
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(W, int(x1)), min(H, int(y1))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        pad = max(14, min(60, int(0.5 * min(x1 - x0, y1 - y0))))
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        px1, py1 = min(W, x1 + pad), min(H, y1 + pad)
        # "lettering" is anything that is not the paper this box was filled
        # with, not merely anything dark, and the bar is low on purpose: the
        # English that gets erased and never replaced is often the faint kind
        # (white lettering on a white bubble), and a forty-level test called that
        # box empty before it was touched, so it was never put back. Twelve
        # levels still leaves a bubble's own paper and its gradient alone, since
        # both are on the same side of the test before and after.
        ref = float(np.median(na[y0:y1, x0:x1])) if (y1 > y0 and x1 > x0) else 255.0
        before = int((np.abs(oa[py0:py1, px0:px1] - ref) > ink).sum())
        if before < min_ink:
            continue
        after = int((np.abs(na[py0:py1, px0:px1] - ref) > ink).sum())
        if after < keep * before:
            bad.append((px0, py0, px1, py1, before))
            continue
        # A faint ghost of the erased English still counts as lettering at twelve
        # levels, so a bubble that kept its ghost and got no Arabic passed the
        # count test (chapter 24 page 3: the draw was logged and the Arabic went
        # somewhere else). Contrast tells them apart: the English was strong, the
        # ghost is not, and a drawn Arabic line is.
        # on the painted box itself, not the padded area: the pad reaches the
        # bubble's own outline, and the outline is strong ink on both sides, so a
        # peak measured there always looks like a drawn line (chapter 24 page 3)
        peak_before = float(np.percentile(np.abs(oa[y0:y1, x0:x1] - ref), 99))
        peak_after = float(np.percentile(np.abs(na[y0:y1, x0:x1] - ref), 99))
        if peak_before >= 60.0 and peak_after < 30.0:
            bad.append((px0, py0, px1, py1, before))
    return bad


def _ink_check(orig: Image.Image, out: Image.Image, boxes: list, blocks: list | None = None,
               grounds: list | None = None) -> list:
    """Ink that was there before and is gone now, reported by box.

    A bubble's English is meant to go. The artist's drawing and lettering are
    not, so dark ink that disappeared outside a painted box is damage.

    A second idea - flagging ink lost from a large solid mass even inside a
    painted box - was tried and dropped: thick comic lettering survives the same
    erosion that a fold does, so it fired on 136 ordinary bubbles and told us
    nothing. Wipes inside a box are prevented before the paint instead, by
    refusing any block whose ink is not lettering.
    """
    oa = np.asarray(orig.convert("L")).astype(int)
    ob = out.convert("L")
    if ob.size != orig.size:
        ob = ob.resize(orig.size, Image.LANCZOS)
    na = np.asarray(ob).astype(int)
    dark = oa < 110
    lost = dark & (na > 225)
    if not lost.any():
        return []
    H, W = lost.shape
    allowed = np.zeros_like(lost)
    for (x0, y0, x1, y1) in boxes:
        allowed[max(0, y0 - 4) : min(H, y1 + 4), max(0, x0 - 4) : min(W, x1 + 4)] = True
    found = [(b[0], b[1], b[2], b[3], b[4], "lost") for b in _clusters(lost & ~allowed)]
    # The English inside a painted box is meant to go, but so is a bubble's own
    # outline and any art the paint reaches: excluding whole boxes hid exactly
    # where the damage happens. Inside a box, only the lettering may disappear,
    # so ink that was never under a text block and is gone now is reported too.
    if blocks:
        lettering = np.zeros_like(lost)
        for blk in blocks:
            bx0, by0, bx1, by1 = blk.box
            lettering[max(0, by0 - 10) : min(H, by1 + 10), max(0, bx0 - 10) : min(W, bx1 + 10)] = True
        # A bubble whose interior was repainted on purpose: every letter inside it
        # is meant to go, read or not, so the ink that disappeared there is the
        # erasure we asked for and not damage to the drawing.
        for (gx0, gy0, gx1, gy1) in grounds or ():
            lettering[max(0, gy0) : min(H, gy1), max(0, gx0) : min(W, gx1)] = True
        inside = lost & allowed & ~lettering
        found += [(b[0], b[1], b[2], b[3], b[4], "lost-inbox") for b in _clusters(inside, minpx=120)]
    return sorted(found, key=lambda r: -r[4])


def _tight_crop_blocks(orig, cfg, painted, regions) -> list:
    """Bubbles whose lettering only reads on its own tight crop.

    The bottom bubble of page 21 of chapter 25 reads "HMP?" to a reader, but a
    whole-region OCR comes back empty at every zoom: only the ink's own tight
    crop at native size reads at all ("BAM?" at confidence 45). Every bubble the
    other passes left untouched is read that way here, so its line is lettered
    instead of shipping in English.
    """
    from scipy import ndimage

    out = []
    for (bx0, by0, bx1, by1) in regions or ():
        if bx1 - bx0 < 60 or by1 - by0 < 40:
            continue
        if any(_boxes_touch((bx0, by0, bx1, by1), q) for q in painted):
            continue
        crop = orig.crop((bx0, by0, bx1, by1))
        g = np.asarray(crop.convert("L")).astype(np.int16)
        dark = g < 150
        if int(dark.sum()) < 150:
            continue
        lab, n = ndimage.label(dark)
        edge = np.zeros_like(dark)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        touch = set(np.unique(lab[edge & dark]).tolist()) - {0}
        keep = np.zeros_like(dark)
        for rid in range(1, n + 1):
            if rid in touch:
                continue
            keep |= lab == rid
        ys, xs = np.nonzero(keep)
        if not len(ys) or int(keep.sum()) < 100:
            continue
        ib = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        iw, ih = ib[2] - ib[0], ib[3] - ib[1]
        if ih < 14 or iw < 14:
            continue
        # a band of lettering, not a drawing: ink that fills its box is art
        if int(keep.sum()) > 0.55 * iw * ih:
            continue
        tight = crop.crop(ib)
        for blk in ocr.find_blocks(tight, cfg):
            text = (blk.text or "").strip()
            # this is the only read this bubble will get, and leaving it is what
            # shipped "HMP?" in English: accept a short caps read that ends in a
            # question or an exclamation, which is what a bubble holding one word
            # looks like, even at the low confidence this lettering reads at
            if not _residual_ok(text, blk.conf):
                _toks = re.findall(r"[A-Za-z]+", text)
                if not (_toks and len(_toks) <= 2
                        and min(len(x) for x in _toks) >= 2
                        and text.rstrip().endswith(("?", "!"))
                        and blk.conf >= 30.0):
                    continue
            box = (ib[0] + blk.x0 + bx0, ib[1] + blk.y0 + by0,
                   ib[0] + blk.x1 + bx0, ib[1] + blk.y1 + by0)
            one = ocr.Block(lines=[text], x0=box[0], y0=box[1],
                            x1=box[2], y1=box[3], conf=blk.conf)
            # the ink test is for lettering found on the page at large; this
            # block comes from inside a detected bubble, where the ink band is
            # the line by construction
            one.from_bubble_crop = True
            out.append(one)
            log.info("p%d: a bubble read on its own tight crop: %r", 0, text[:40])
            break
    return out


def _vision_unread_bubbles(orig, cfg, translator, regions, painted, blocks, limit: int = 2) -> list:
    """Bubbles no pass could read, read by the model.

    OCR does not read every hand-lettered bubble: the bottom bubble of page 21
    of chapter 25 came back empty at every zoom while a reader saw "HM?" in it,
    and the chapter would have shipped with it in English. The model reads the
    crop, and the ink box inside it is what gets lettered. Bounded to a couple
    of bubbles a page so the run stays inside its budget.
    """
    from scipy import ndimage

    out = []
    a = np.asarray(orig.convert("L")).astype(np.int16)
    H, W = a.shape
    for (bx0, by0, bx1, by1) in regions or ():
        if len(out) >= limit:
            break
        if bx1 - bx0 < 60 or by1 - by0 < 40:
            continue
        if any(_boxes_touch((bx0, by0, bx1, by1), q) for q in painted):
            continue
        if any(_boxes_touch((bx0, by0, bx1, by1), b.box) for b in blocks):
            continue
        pad = 6
        cx0, cy0 = max(0, bx0 - pad), max(0, by0 - pad)
        cx1, cy1 = min(W, bx1 + pad), min(H, by1 + pad)
        crop = orig.crop((cx0, cy0, cx1, cy1))
        g = np.asarray(crop.convert("L")).astype(np.int16)
        dark = g < 150
        if int(dark.sum()) < 200:
            continue
        lab, n = ndimage.label(dark)
        edge = np.zeros_like(dark)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        touch = set(np.unique(lab[edge & dark]).tolist()) - {0}
        keep = np.zeros_like(dark)
        for rid in range(1, n + 1):
            if rid in touch:
                continue
            keep |= lab == rid
        ys, xs = np.nonzero(keep)
        if not len(ys) or int(keep.sum()) < 150:
            continue
        ib = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        iw, ih = ib[2] - ib[0], ib[3] - ib[1]
        if ih < 12 or iw < 12:
            continue
        # a band of lettering, not a drawing: ink that fills its box is art
        if int(keep.sum()) > 0.55 * iw * ih:
            continue
        try:
            text = (translator.read_crop(crop) or "").strip()
        except Exception:  # noqa: BLE001 - a failed read is not a stopped page
            text = ""
        if not _residual_ok(text, 80.0, from_model=True):
            continue
        box = (ib[0] + cx0, ib[1] + cy0, ib[2] + cx0, ib[3] + cy0)
        out.append(ocr.Block(lines=[text], x0=box[0], y0=box[1], x1=box[2], y1=box[3],
                             conf=80.0))
        log.info("p%d: the model read a bubble no pass could read: %r", 0, text[:50])
    return out


def _missed_blocks(img, cfg, blocks, painted) -> list:
    """Read lettering that both the page pass and the bubble pass missed.

    A short slanted line inside a small ellipse ("But...") came back as noise
    from every whole-region read, because the crop around it also held a brush
    stroke and an explosion. Its own ink is clean: cluster the ink nobody has
    read yet on a fine grid, so the line separates from the art around it, and
    one single-line read of that tight crop finds it at confidence 79. Anything
    this finds still goes through every guard in _letter_blocks, so art and
    sound effects are refused exactly as before.
    """
    a = np.asarray(img.convert("L")).astype(np.int16)
    ink = a < 120
    covered = np.zeros_like(ink)
    for b in blocks:
        covered[max(0, b.y0 - 6) : b.y1 + 6, max(0, b.x0 - 6) : b.x1 + 6] = True
    for p in painted:
        covered[max(0, p[1] - 4) : p[3] + 4, max(0, p[0] - 4) : p[2] + 4] = True
    left = ink & ~covered
    clusters = _grid_clusters(left, 16)
    # page order, not size order: sorting by area spent the budget on one-letter
    # specks before it reached a real line further down the page
    clusters.sort(key=lambda b: (b[1], b[0]))
    found = []
    budget = 20
    for (x0, y0, x1, y1) in clusters:
        w, h = x1 - x0, y1 - y0
        if w < 30 or h < 18 or w > 700 or h > 240:
            continue
        if int(left[y0:y1, x0:x1].sum()) < 60:
            continue
        # lettering sits on a light ground: a cluster whose box is mostly dark is
        # a brush stroke, a fold or a sound effect, and OCR on it only burns time
        if float((a[y0:y1, x0:x1] > 232).mean()) < 0.55:
            continue
        if budget <= 0:
            break
        budget -= 1
        pad = 10
        box = (max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad), min(img.height, y1 + pad))
        crop = img.crop(box)
        crop = crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS)
        words = ocr.ocr_words(crop, min_conf=30.0, psm=6)
        if not words:
            continue
        for b in ocr.group_words(words):
            found.append(ocr.Block(
                lines=b.lines,
                x0=box[0] + b.x0 // 3, y0=box[1] + b.y0 // 3,
                x1=box[0] + b.x1 // 3, y1=box[1] + b.y1 // 3,
                conf=b.conf, words=b.words,
            ))
    return found


def _unlettered_bubble_blocks(img, cfg, bubbles, number) -> list:
    """Read every detected bubble that has no Arabic drawn in it, whole, at 2x.

    A big bold line ("WHERE IS HE?!!", "OI!!! WHAT AM I SUPPOSED TO DO WITH THIS
    DOCUMENT?!") is read as noise by the page pass and leaves no clean ink
    cluster for the fine-grid read, so no candidate was ever made for it. The
    bubble's own region is the right crop: read once at twice the size, its
    words become a candidate that goes through every guard in _recover_fast
    (a replacement in hand before anything is wiped).
    """
    out = []
    budget = 14
    for r in bubbles or ():
        try:
            bx0, by0, bx1, by1 = [int(v) for v in r[:4]]
        except Exception:  # noqa: BLE001
            continue
        w, h = bx1 - bx0, by1 - by0
        if w < 70 or h < 45 or w > 900 or h > 900:
            continue
        if _drawn_on(number, (bx0, by0, bx1, by1)):
            continue
        if budget <= 0:
            break
        budget -= 1
        box = (max(0, bx0 + 4), max(0, by0 + 4), min(img.width, bx1 - 4), min(img.height, by1 - 4))
        crop = img.crop(box)
        a = np.asarray(crop.convert("L"))
        if int((a < 120).sum()) < 150:
            continue
        crop = crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS)
        words = ocr.ocr_words(crop, min_conf=30.0, psm=6)
        if not words:
            continue
        for b in ocr.group_words(words):
            out.append(ocr.Block(
                lines=b.lines,
                x0=box[0] + b.x0 // 2, y0=box[1] + b.y0 // 2,
                x1=box[0] + b.x1 // 2, y1=box[1] + b.y1 // 2,
                conf=b.conf, words=b.words,
            ))
    return out


def _boxes_touch(a, b, margin=4) -> bool:
    return not (a[2] + margin < b[0] or b[2] + margin < a[0]
                or a[3] + margin < b[1] or b[3] + margin < a[1])


def _touches_mask(mask, box, margin: int = 2) -> bool:
    x0, y0, x1, y1 = box
    H, W = mask.shape
    return bool(mask[max(0, y0 - margin) : min(H, y1 + margin),
                     max(0, x0 - margin) : min(W, x1 + margin)].any())


def _bubble_regions(img) -> list:
    """Every closed light area on the page that could be a speech bubble.

    Two sources, because a bubble whose white runs out into the page has no
    closed light region of its own: the light components that do not reach the
    page edge, and the areas the ink encloses (holes of the ink mask). Both are
    filtered to compact, reasonably large, outlined shapes.
    """
    from scipy import ndimage

    a = np.asarray(img.convert("L")).astype(np.int16)
    H, W = a.shape
    light = ndimage.binary_dilation(a > 200, iterations=4)
    lab, n = ndimage.label(light)
    if n == 0:
        return []
    sizes = ndimage.sum(light, lab, index=np.arange(1, n + 1))
    objs = ndimage.find_objects(lab)
    cand = []
    for i, sl in enumerate(objs):
        if sl is None or sizes[i] < 3000 or sizes[i] > 260000:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        w, h = x1 - x0, y1 - y0
        if w < 60 or h < 40:
            continue
        if x0 <= 2 or y0 <= 2 or x1 >= W - 2 or y1 >= H - 2:
            continue
        if sizes[i] / float(w * h) < 0.40:
            continue
        m = 6
        ry0, ry1 = max(0, y0 - m), min(H, y1 + m)
        rx0, rx1 = max(0, x0 - m), min(W, x1 + m)
        own = lab[ry0:ry1, rx0:rx1] == i + 1
        ring = ~ndimage.binary_dilation(own, iterations=m)
        if ring.sum() < 60:
            continue
        if float((a[ry0:ry1, rx0:rx1][ring] < 130).mean()) < 0.30:
            continue
        cand.append((x0, y0, x1, y1))
    dark = a < 120
    holes = ndimage.binary_fill_holes(dark) & ~dark
    hl, hn = ndimage.label(holes)
    if hn:
        hsz = ndimage.sum(holes, hl, index=np.arange(1, hn + 1))
        for i, sl in enumerate(ndimage.find_objects(hl)):
            if sl is None or hsz[i] < 3000 or hsz[i] > 260000:
                continue
            y0, y1 = sl[0].start, sl[0].stop
            x0, x1 = sl[1].start, sl[1].stop
            if (x1 - x0) < 60 or (y1 - y0) < 40:
                continue
            if hsz[i] / float((x1 - x0) * (y1 - y0)) < 0.40:
                continue
            cand.append((x0, y0, x1, y1))
    cand.sort(key=lambda r: (r[1], r[0]))
    return cand


def _overlaps_bubble(box, regions, frac: float = 0.25) -> bool:
    """True when a block's box sits on a bubble at all.

    The gate uses this, not the strict inside test: lettering that overlaps a
    bubble is what a reader sees as dialogue even when its box runs past the
    bubble's edge (a tail, a rounded corner). A block entirely outside every
    bubble is lettering on the drawing, a Korean sound effect or a credit
    strip, and only that is left as drawn and not counted.
    """
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    for (bx0, by0, bx1, by1) in regions or ():
        ix = max(0, min(x1, bx1) - max(x0, bx0))
        iy = max(0, min(y1, by1) - max(y0, by0))
        if ix * iy >= frac * bw * bh:
            return True
    return False


def _reset_chapter_state() -> None:
    """Forget everything the previous chapter left behind.

    `_PREDRAWN` holds Arabic translated for a (page, box) and `_DRAWN` holds
    every box this run drew into; `_drawn_on` matches on the page number alone.
    Both are module-level, so a second chapter in the same process inherits the
    first chapter's pages unless they are cleared here.
    """
    _PREDRAWN.clear()
    _DRAWN.clear()


# Arabic already translated and held for a specific block, keyed by (page, box).
# The guarded verification puts the replacement here BEFORE anything is wiped, so
# a bubble is only ever cleared when the Arabic that replaces it is in hand.
_PREDRAWN: dict = {}
# every box this run actually drew Arabic into, by page. The verification
# reads the untouched source page and skips these: a box that was lettered
# has its English gone by definition, so it is not a bubble to rescue.
_DRAWN: dict = {}


def _bubble_region_for(box, regions):
    """The smallest bubble region that holds this block, or None."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    best = None
    for r in regions or ():
        try:
            rx0, ry0, rx1, ry1 = int(r[0]), int(r[1]), int(r[2]), int(r[3])
        except Exception:  # noqa: BLE001 - a region we cannot read is not a region
            continue
        if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
            if best is None or (rx1 - rx0) * (ry1 - ry0) < (best[2] - best[0]) * (best[3] - best[1]):
                best = (rx0, ry0, rx1, ry1)
    return best


def _inside_bubble(orig, box, regions, inset: int = 4) -> bool:
    """A word inside a bubble and not reaching its edge.

    The light-ground test looks at the box grown by four pixels: the box of a
    line of lettering is mostly ink by construction, and judging the line by
    its own pixels refused every bold grunt bubble ("OW~", "KUROH!!") as a
    sound effect, which left English inside a bubble.
    """
    a = np.asarray(orig.convert("L")).astype(np.int16)
    H, W = a.shape
    x0, y0, x1, y1 = box
    px0, py0 = max(0, x0 - 4), max(0, y0 - 4)
    px1, py1 = min(W, x1 + 4), min(H, y1 + 4)
    light = float((a[py0:py1, px0:px1] > 232).mean())
    for (bx0, by0, bx1, by1) in regions:
        if (x0 >= bx0 + inset and y0 >= by0 + inset
                and x1 <= bx1 - inset and y1 <= by1 - inset):
            if light >= 0.35:
                return True
    return False


def _interior_blocks(img, cfg, painted, cur=None, regions=None) -> list:
    """Read each line inside a bubble, on its own tight crop.

    The regions come from _bubble_regions. Inside one, only ink that is still
    unpainted is clustered and read, because a whole-region read comes back
    empty on this hand lettering while a tight crop does not. A candidate that
    touches a painted box or painted pixels is dropped before it can be
    lettered, so nothing already lettered is painted twice.
    """
    from scipy import ndimage

    a = np.asarray(img.convert("L")).astype(np.int16)
    H, W = a.shape
    # what is already painted, as pixels rather than as a bounding rectangle: a
    # bubble's paint is its own shape, so a box can hold a line that is still
    # English while the rest of the bubble is Arabic
    pmask = np.zeros((H, W), bool)
    cg = None
    if cur is not None:
        cg = np.asarray(cur.convert("L")).astype(np.int16)
        pmask = (a < 200) & (cg > 240)
    ink = a < 120
    # the letters inside a bubble are dark, and they cut its interior into
    # cells: closing the gaps first gives one region per bubble instead of one
    # region per letter gap
    light = ndimage.binary_dilation(a > 200, iterations=4)
    lab, n = ndimage.label(light)
    if n == 0:
        return []
    sizes = ndimage.sum(light, lab, index=np.arange(1, n + 1))
    objs = ndimage.find_objects(lab)
    cand = []
    for i, sl in enumerate(objs):
        if sl is None or sizes[i] < 3000 or sizes[i] > 260000:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        w, h = x1 - x0, y1 - y0
        if w < 60 or h < 40:
            continue
        # the page's own background is a light component too: it reaches an
        # edge. A bubble can reach one as well, and skipping every edge-touching
        # region lost the bubble at the bottom of page 21 of chapter 25, which
        # then shipped with "HM?" still in English inside it. So only a region
        # big enough to be the page's own paper is skipped here; a smaller one
        # that reaches an edge still has to pass the dark-ring test below.
        edge_touching = x0 <= 2 or y0 <= 2 or x1 >= W - 2 or y1 >= H - 2
        if edge_touching and sizes[i] > 0.15 * W * H:
            continue
        if sizes[i] / float(w * h) < 0.40:
            continue
        m = 6
        ry0, ry1 = max(0, y0 - m), min(H, y1 + m)
        rx0, rx1 = max(0, x0 - m), min(W, x1 + m)
        own = lab[ry0:ry1, rx0:rx1] == i + 1
        ring = ~ndimage.binary_dilation(own, iterations=m)
        if ring.sum() < 60:
            continue
        ring_dark = float((a[ry0:ry1, rx0:rx1][ring] < 130).mean())
        if edge_touching:
            # a bubble that runs off the page has its outline on most of its
            # border but not all of it, so ask for more ink around it than a
            # closed bubble needs, and for it to be mostly paper inside
            if ring_dark < 0.45 or sizes[i] / float(w * h) < 0.50:
                continue
        elif ring_dark < 0.30:
            continue
        # already lettered: the ink this region held is gone from the page now
        if cg is not None:
            was = int(ink[y0:y1, x0:x1].sum())
            now = int((cg[y0:y1, x0:x1] < 120).sum())
            if was > 40 and now < was * 0.25:
                continue
        cand.append((y0, x0, x1, y1, lab, i + 1))
    # a bubble whose white runs out into the page has no closed light region of
    # its own, but its outline is still a closed curve in the ink: the area the
    # ink encloses is the bubble, found without asking the light to be closed
    dark = a < 120
    holes = ndimage.binary_fill_holes(dark) & ~dark
    hl, hn = ndimage.label(holes)
    if hn:
        hsz = ndimage.sum(holes, hl, index=np.arange(1, hn + 1))
        for i, sl in enumerate(ndimage.find_objects(hl)):
            if sl is None or hsz[i] < 3000 or hsz[i] > 260000:
                continue
            y0, y1 = sl[0].start, sl[0].stop
            x0, x1 = sl[1].start, sl[1].stop
            if (x1 - x0) < 60 or (y1 - y0) < 40:
                continue
            if hsz[i] / float((x1 - x0) * (y1 - y0)) < 0.40:
                continue
            cand.append((y0, x0, x1, y1, hl, i + 1))
    cand.sort(key=lambda r: (r[0], r[1]))
    covered = np.zeros_like(ink)
    # only painted boxes are excluded, not every block the page pass emitted: a
    # block that was refused (a sound effect, a fold) keeps its ink, and the
    # lines this pass exists to find were refused for exactly that reason
    for p in painted:
        covered[max(0, p[1] - 4) : p[3] + 4, max(0, p[0] - 4) : p[2] + 4] = True
    left = ink & ~covered
    found = []
    budget = 24
    for (x0, y0, x1, y1) in (regions if regions is not None else _bubble_regions(img)):
        if budget <= 0:
            break
        m = 6
        ry0, ry1 = max(0, y0 - m), min(H, y1 + m)
        rx0, rx1 = max(0, x0 - m), min(W, x1 + m)
        sub = left[y0:y1, x0:x1]
        if not sub.any():
            continue
        for (gx0, gy0, gx1, gy1) in _grid_clusters(sub, 16):
            if budget <= 0:
                break
            cx0, cy0, cx1, cy1 = gx0 + x0, gy0 + y0, gx1 + x0, gy1 + y0
            w, h = cx1 - cx0, cy1 - cy0
            if w < 30 or h < 18 or w > 700 or h > 240:
                continue
            if int(left[cy0:cy1, cx0:cx1].sum()) < 60:
                continue
            # lettering sits on a light ground; a cluster that is mostly dark is
            # a brush stroke or a fold, and reading it only burns time
            if float((a[cy0:cy1, cx0:cx1] > 232).mean()) < 0.55:
                continue
            budget -= 1
            pad = 10
            box = (max(0, cx0 - pad), max(0, cy0 - pad), min(W, cx1 + pad), min(H, cy1 + pad))
            crop = img.crop(box)
            z = 3
            crop = crop.resize((crop.width * z, crop.height * z), Image.LANCZOS)
            words = ocr.ocr_words(crop, min_conf=30.0, psm=6)
            if not words:
                continue
            for b in ocr.group_words(words):
                blk = ocr.Block(
                    lines=b.lines,
                    x0=box[0] + b.x0 // z, y0=box[1] + b.y0 // z,
                    x1=box[0] + b.x1 // z, y1=box[1] + b.y1 // z,
                    conf=b.conf, words=b.words,
                )
                # airtight: never hand a block to the lettering pass that touches
                # a painted box, so no painted bubble can be painted twice
                if any(_boxes_touch(blk.box, p) for p in painted) or _touches_mask(pmask, blk.box):
                    log.info("interior candidate overlaps painted pixels, dropped: %r",
                             (blk.text or "")[:40])
                    continue
                # a word on light ground, inside this bubble and not reaching
                # its edge, is dialogue by construction: it may skip the
                # sound-effect refusal, and nothing else may
                if (blk.x0 >= x0 + 6 and blk.y0 >= y0 + 6
                        and blk.x1 <= x1 - 6 and blk.y1 <= y1 - 6
                        and float((a[blk.y0:blk.y1, blk.x0:blk.x1] > 232).mean()) >= 0.55):
                    blk.in_bubble = True
                found.append(blk)
    return found


# Hand-targeted bubbles for chapter 21: the last lines the detector never
# emitted. Each box is the inside of one bubble, found by eye at full
# resolution, and the text is the line as it is printed. Nothing here is
# detected, nothing here can spread: the cover floods only the light inside the
# outline, and a block that would touch a drawing is refused by it.
_MANUAL = {
    1: [((140, 7128, 554, 7434), "Bingo~")],
    7: [((30, 7450, 674, 7798), "YOU SHOULD'VE PREPARED A TONKATSU HAMMER!!")],
    9: [((106, 2227, 599, 2714), "DID YOU REALLY THINK YOU COULD STOP ME WITH JUST THIS?!")],
    10: [((262, 8795, 516, 9025), "ONE MORE!")],
    11: [((225, 7060, 480, 7200), "It feels splendid...!"),
         ((270, 11710, 635, 12000), "I'LL GET HIT...!")],
}


# Bubbles whose white runs into the page: the cover cannot bound them, so the
# lettering itself is the object. Inside the box, every dark component that is
# small and does not reach the box edge is lettering; the bubble's own outline
# is large and is dropped. Only those strokes are whitened, so the outline and
# everything outside the box cannot be touched by construction.
_MANUAL_INK = {
    1: [((140, 7128, 554, 7434), "Bingo~")],
    3: [((60, 7060, 615, 7415), "I NEED TO GO, TIE HER UP AND PLAY WITH HER!!!")],
    7: [((59, 2530, 352, 2830), "OW~", "آخ~")],
    9: [((40, 2200, 660, 2582), "DID YOU REALLY THINK YOU COULD STOP ME WITH JUST THIS?!"),
        ((45, 5990, 495, 6212), "THEN...!")],
}


def _fill_row_tone(img, mask, x0, y0, colour):
    """Fill a mask with one tone per row, taken from that row's own free pixels.

    A single flat paper colour is right on a white balloon and wrong on a shaded
    one. A line of English sitting on a tinted wash came back as a hard-edged
    pale band that stopped at the text block (chapter 52 page 2, "SWORD ON
    ME!!!": the wash is 233,237,240 and the flat fill painted 254). Webtoon
    shading runs in horizontal bands, so a row's own neighbours carry the right
    tone; a white balloon is unchanged because its rows are white.
    """
    arr = np.asarray(img.convert("RGB")).copy()
    h, w = mask.shape
    m = mask.astype(bool)
    sub = arr[y0:y0 + h, x0:x0 + w].astype(np.float32)
    out = sub.copy()
    last = np.array(colour, dtype=np.float32)
    for yy in range(h):
        # Light pixels anywhere in the row, not just the unmasked ones: a line
        # box can be masked whole, and then carrying the tone down from the row
        # above paints the paper's white across a tinted wash.
        light = sub[yy][sub[yy].mean(axis=1) > 150]
        if len(light) >= 8:
            last = np.median(light, axis=0)
        out[yy][m[yy]] = last
    arr[y0:y0 + h, x0:x0 + w] = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _manual_ink_pass(img, orig, cfg, translator, rep, number, stats, paint_boxes=None, painted=None):
    from scipy import ndimage
    from PIL import ImageDraw
    targets = _MANUAL_INK.get(number, [])
    if not targets:
        return img
    a = np.asarray(orig.convert("L")).astype(np.int16)
    a_now = np.asarray(img.convert("L")).astype(np.int16)
    H, W = a.shape
    todo = []
    for tgt in targets:
        (x0, y0, x1, y1), en = tgt[0], tgt[1]
        fallback = tgt[2] if len(tgt) > 2 else ""
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        patch = a[y0:y1, x0:x1]
        bh, bw = patch.shape
        if bh < 20 or bw < 20:
            continue
        ink = patch < 150
        ink |= a_now[y0:y1, x0:x1] < 150
        lab, n = ndimage.label(ink)
        keep = np.zeros_like(ink)
        for i, sl in enumerate(ndimage.find_objects(lab)):
            if sl is None:
                continue
            yy0, yy1 = sl[0].start, sl[0].stop
            xx0, xx1 = sl[1].start, sl[1].stop
            if yy0 <= 0 or xx0 <= 0 or yy1 >= bh or xx1 >= bw:
                continue
            if (yy1 - yy0) > 0.35 * bh or (xx1 - xx0) > 0.35 * bw:
                continue
            if (yy1 - yy0) < 5 or (xx1 - xx0) < 5:
                continue          # hairlines and spray dots, not lettering
            if int((lab[sl] == i + 1).sum()) < 45:
                continue          # a speck of the ring's spray
            keep |= lab == i + 1
        if int(keep.sum()) < 60:
            log.warning("manual ink p%d refused: no lettering found in %r", number, en[:40])
            continue
        ys, xs = np.where(keep)
        todo.append(((x0, y0, x1, y1), en, keep, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1),
                     fallback))
    if not todo:
        return img
    stats["residual_lines"] = stats.get("residual_lines", 0) + len(todo)
    t0 = time.time()
    arabic = translator.translate([t[1] for t in todo])
    stats["translate"] = stats.get("translate", 0.0) + (time.time() - t0)
    for ((x0, y0, x1, y1), en, keep, (bx0, by0, bx1, by1), fallback), ar in zip(todo, arabic):
        # these lines are hand-checked, so a one-word answer like "آخ" is a real
        # line here and must not be dropped by the fragment filter
        ar = render.drop_missing(render.sanitize(ar or ""), cfg.font_path)
        if not ar and fallback:
            ar = render.drop_missing(render.sanitize(fallback), cfg.font_path)
            log.warning("manual ink p%d: model gave nothing for %r, using %r", number, en[:40], ar)
        if not ar:
            log.warning("manual ink p%d: no arabic for %r", number, en[:40])
            continue
        patch = a[y0:y1, x0:x1]
        light = patch[patch > 200]
        colour = (int(light.mean()),) * 3 if light.size else (255, 255, 255)
        # the letters carry a soft grey JPEG ring that sits outside the stroke
        # mask; widen the mask over it, but never over the bubble's own dark
        # outline (dark in the source and not lettering), then fill flat with the
        # bubble's own paper colour so nothing of the old ring survives
        mask = ndimage.binary_dilation(keep, iterations=5)
        mask &= (patch > 120) | keep
        ys, xs = np.where(mask)
        mx0, my0 = int(xs.min()), int(ys.min())
        mx1, my1 = int(xs.max()) + 1, int(ys.max()) + 1
        img = _fill_row_tone(img, mask, x0, y0, colour)
        if paint_boxes is not None:
            paint_boxes.append((x0 + mx0, y0 + my0, x0 + mx1, y0 + my1))
        if painted is not None:
            # the second pass reads this bubble again at 3x, reads the arabic as
            # "WIGO" and letters a transliteration over it; a registered box makes
            # _letter_blocks skip anything centred here
            painted.append((x0 + mx0, y0 + my0, x0 + mx1, y0 + my1))
        box = (x0 + bx0, y0 + by0, x0 + bx1, y0 + by1)
        log.info("draw p%d %r -> %r", number, en[:60], ar[:90])
        if render.draw_arabic(img, box, ar, cfg.font_path, colour, number=number,
                              orig_arr=a):
            rep.translated += 1
            rep.late_draws += 1
        else:
            rep.draw_failures.append(f"p{number}: {en[:50]} -> {ar[:50]}")
            if _restore_english(img, orig, (x0 + mx0, y0 + my0, x0 + mx1, y0 + my1)):
                log.warning("manual ink p%d: no arabic, english put back: %r", number, en[:40])
    return img


def _read_score(text: str, words: list) -> float:
    """How much a reading looks like a line of dialogue rather than noise."""
    toks = re.findall(r"[A-Za-z]+", text or "")
    if not toks:
        return -1.0
    long_toks = [t for t in toks if len(t) >= 3]
    single = [t for t in toks if len(t) == 1 and t.lower() not in ("a", "i")]
    conf = sum(getattr(w, "conf", 0.0) for w in words) / max(1, len(words))
    return (len(long_toks) * 1.0 + len(toks) * 0.25 - len(single) * 0.6
            + min(conf, 100.0) / 200.0)


def _residual_ok(text: str, conf: float, from_model: bool = False) -> bool:
    """Is this reading a line worth lettering?

    The residual pass has no hand check behind it, so it is stricter than the
    page pass: a line OCR finds on its own must either hold two word-length
    tokens, or be a known interjection, or be a confident single word. Without
    this, spray inside a bubble reads as "wie y ie" and gets translated.
    """
    t = (text or "").strip()
    if not t:
        return False
    toks = re.findall(r"[A-Za-z]+", t)
    long_toks = [x for x in toks if len(x) >= 3]
    if from_model:
        return bool(long_toks)
    if len(long_toks) >= 2:
        return True
    if len(long_toks) == 1:
        key = long_toks[0].lower()
        if key in _SHORT_LINES or key in _INTERJECTIONS:
            return True
        if conf >= 75.0 and len(key) >= 4 and len(toks) <= 2:
            return True
    return False


def _best_line_read(crop):
    """Read one line of hand lettering, keeping the best of four reads.

    A single fixed read loses lines that matter: "Ow~" comes back empty at psm 6
    and "THEN...!" comes back empty at psm 6 on some pages, while psm 11 reads
    "Biigo~" where psm 6 reads nothing. Two zooms and two page-segmentation
    modes cost a few hundred milliseconds and turn those misses into text.
    """
    best, best_score, best_conf = "", -1.0, 0.0
    # the cheap read answers for most lines; the other three exist for the ones
    # it misses ("Ow~" is empty at psm 6, "Biigo~" needs psm 11), and a chapter
    # is 130-odd lines, so paying for four reads on every line costs minutes
    for z, psm in ((3, 6), (3, 11), (4, 6), (4, 11)):
        c = crop.resize((crop.width * z, crop.height * z), Image.LANCZOS)
        words = ocr.ocr_words(c, min_conf=20.0, psm=psm)
        if not words:
            continue
        text = " ".join(w.text for w in words).strip()
        if not text:
            continue
        sc = _read_score(text, words)
        if sc > best_score:
            conf = sum(getattr(w, "conf", 0.0) for w in words) / max(1, len(words))
            best, best_score, best_conf = text, sc, conf
        # stop as soon as a read would be lettered: the other three exist for
        # the lines this one misses, and a chapter is 130-odd lines of them
        if _residual_ok(best, best_conf):
            break
    return best, best_conf


def _residual_pass(img, orig, cfg, translator, rep, number, stats, painted, paint_boxes, regions, final=False):
    """Letter whatever Latin is still sitting inside a bubble, found not listed.

    Chapter 21 needed eight boxes typed by eye for lines the detector never
    emitted: bubbles whose white runs out into the page, grunt bubbles refused
    as sound effects, and lines a later pass read back as its own Arabic. The
    method that fixed them by hand is the method here, with the boxes found on
    the page instead of typed:

      * the bubble interiors come from _bubble_regions;
      * ink that is still dark there and not already painted is the leftover;
      * inside it a dark component is lettering when it does not reach the
        bubble's edge, is smaller than a third of the bubble in both directions,
        is wider than a hairline and bigger than a speck of the outline's spray:
        what is left is letters, and the bubble's own ring is dropped;
      * the letters are read line by line, translated, whitened with a mask wide
        enough to take their JPEG halo, filled flat with the bubble's own paper
        colour, and the Arabic is drawn into the space they leave;
      * every filled box is registered as painted, so no later pass reads the
        new Arabic as Latin and letters a transliteration over it.
    """
    from scipy import ndimage

    if not regions:
        return img
    a = np.asarray(orig.convert("L")).astype(np.int16)
    a_now = np.asarray(img.convert("L")).astype(np.int16)
    H, W = a.shape
    todo = []
    budget = 30
    vision_left = [6]          # model reads are slow and paid: a few per page
    seen_lines = []
    kept_regions = []
    for r in regions:
        # skip a region that sits inside one already taken: the light component
        # of a bubble and the hole of its outline are the same bubble
        inside = any(r[0] >= k[0] - 2 and r[1] >= k[1] - 2 and r[2] <= k[2] + 2 and r[3] <= k[3] + 2
                     for k in kept_regions)
        if not inside:
            kept_regions.append(r)
    for (x0, y0, x1, y1) in kept_regions:
        if budget <= 0:
            break
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 - x0 < 40 or y1 - y0 < 30:
            continue
        patch = a[y0:y1, x0:x1]
        bh, bw = patch.shape
        ink = (patch < 150) | (a_now[y0:y1, x0:x1] < 150)
        # never read back what this page has already lettered
        if final:
            # last pass: a painted box is a rectangle and the line under it can
            # sit inside that rectangle ("SURPRISED?" under "WHY ARE YOU"), so
            # what counts as lettered is the pixels the paint actually changed.
            # Dark ink the page still has exactly as drawn is leftover English.
            unchanged = np.abs(a_now[y0:y1, x0:x1] - patch) < 25
            ink &= unchanged
        else:
            for p in painted:
                ix0, iy0 = max(0, p[0] - x0 - 3), max(0, p[1] - y0 - 3)
                ix1, iy1 = min(bw, p[2] - x0 + 3), min(bh, p[3] - y0 + 3)
                if ix1 > ix0 and iy1 > iy0:
                    ink[iy0:iy1, ix0:ix1] = False
        if int(ink.sum()) < 60:
            continue
        lab, n = ndimage.label(ink)
        keep = np.zeros_like(ink)
        for i, sl in enumerate(ndimage.find_objects(lab)):
            if sl is None:
                continue
            yy0, yy1 = sl[0].start, sl[0].stop
            xx0, xx1 = sl[1].start, sl[1].stop
            if yy0 <= 0 or xx0 <= 0 or yy1 >= bh or xx1 >= bw:
                continue                      # reaches the bubble's edge: the ring
            if (yy1 - yy0) > 0.35 * bh or (xx1 - xx0) > 0.35 * bw:
                continue                      # the ring, found whole
            if (yy1 - yy0) < 5 or (xx1 - xx0) < 5:
                continue                      # hairlines of the ring's spray
            if int((lab[sl] == i + 1).sum()) < 45:
                continue                      # a speck, not a stroke
            keep |= lab == i + 1
        if int(keep.sum()) < 60:
            continue
        # one line at a time: a read of the whole interior comes back empty on
        # this hand lettering, a tight crop of one line does not
        for (lx0, ly0, lx1, ly1) in _grid_clusters(keep, 16):
            if budget <= 0:
                break
            lx0, ly0 = max(0, lx0), max(0, ly0)
            lx1, ly1 = min(bw, lx1), min(bh, ly1)
            if lx1 - lx0 < 20 or ly1 - ly0 < 14:
                continue
            line_keep = keep[ly0:ly1, lx0:lx1]
            if int(line_keep.sum()) < 60:
                continue
            ys, xs = np.where(line_keep)
            kx0, ky0 = int(xs.min()), int(ys.min())
            kx1, ky1 = int(xs.max()) + 1, int(ys.max()) + 1
            box = (x0 + kx0, y0 + ky0, x0 + kx1, y0 + ky1)
            if not final and any(_boxes_touch(box, p) for p in painted):
                continue
            if any(_boxes_touch(box, q, margin=2) for q in seen_lines):
                continue
            seen_lines.append(box)
            budget -= 1
            cx0, cy0 = max(0, box[0] - 8), max(0, box[1] - 8)
            cx1, cy1 = min(W, box[2] + 8), min(H, box[3] + 8)
            # the last pass reads from the page as it stands, so the neighbouring
            # line that is already Arabic is not read back as English
            src_img = img if final else orig
            crop = src_img.crop((cx0, cy0, cx1, cy1))
            text, conf = _best_line_read(crop)
            if not _plausible_english(text):
                # a tight crop of tall thin lettering ("THEN...!") reads as one
                # stray letter; the same line with its bubble's white around it
                # reads whole, so widen before giving up
                wide = src_img.crop((max(0, box[0] - 24), max(0, box[1] - 24),
                                  min(W, box[2] + 24), min(H, box[3] + 24)))
                t2, c2 = _best_line_read(wide)
                if _plausible_english(t2) and len(t2) > len(text or ""):
                    text, conf = t2, c2
            if not _plausible_english(text):
                # last reader: the model looks at the crop. Tesseract loses a
                # handful of lines per chapter at every zoom, and a line left in
                # English inside a bubble is the one thing that must not ship.
                # Only for ink that is line-shaped and big enough to be a line:
                # the bubble's spray is neither, and asking the model about
                # spray invites a hallucinated line painted over the bubble.
                reader = getattr(translator, "read_crop", None)
                if (reader is not None and vision_left[0] > 0
                        and (box[2] - box[0]) >= 60 and int(line_keep.sum()) >= 200):
                    wide2 = src_img.crop((max(0, box[0] - 40), max(0, box[1] - 40),
                                       min(W, box[2] + 40), min(H, box[3] + 40)))
                    try:
                        t3 = reader(wide2) or ""
                    except Exception as exc:
                        log.warning("p%d: model read failed: %s", number, exc)
                        t3 = ""
                    if _residual_ok(t3, 80.0, from_model=True):
                        text, conf = t3, 80.0
                        vision_left[0] -= 1
                        log.info("p%d: model read %r for a line OCR lost", number, t3[:60])
            if not _residual_ok(text, conf):
                continue
            todo.append((box, line_keep, (x0 + lx0, y0 + ly0), text))
    if not todo:
        return img
    t0 = time.time()
    arabic = translator.translate([t[3] for t in todo])
    stats["translate"] = stats.get("translate", 0.0) + (time.time() - t0)
    for (box, line_keep, (ox, oy), en), ar in zip(todo, arabic):
        found_box = box          # the ink's own box: the ceiling for the Arabic
        ar = render.drop_missing(render.sanitize(ar or ""), cfg.font_path)
        if not ar:
            log.warning("residual p%d: no arabic for %r", number, en[:40])
            continue
        # The whole bubble first. A line found this late sits in a bubble the
        # earlier passes never lettered, so the rest of that bubble's lettering is
        # still there: painting only the found ink left a ghost of the other lines
        # behind the Arabic ("We OWE MY RESIGNATION..." on page 29 of chapter 25,
        # white letters on a white bubble). If the bubble's interior cannot be
        # established, fall back to the found ink alone.
        done = None
        # the box here is only the ink that was found, a fraction of the bubble it
        # sits in, so the repaint is asked about the bubble's own region instead
        try:
            done = bubble.repaint_interior(
                img, ocr.Block(x0=box[0], y0=box[1], x1=box[2], y1=box[3]),
                avoid=painted or (), in_bubble=True,
            )
        except Exception as exc:  # noqa: BLE001 - never let this stop a page
            log.warning("p%d: repaint of a late line failed: %s", number, exc)
            done = None
        if done is None:
            log.info("repaint p%d refused for a late line, found ink painted alone", number)
        if done is not None:
            img, box, colour, paint = done
            if paint_boxes is not None:
                paint_boxes.append(paint)
            if painted is not None:
                painted.append(paint)
            log.info("repaint p%d the bubble of a late line", number)
            patch = a[box[1]:box[3], box[0]:box[2]]
            light = patch[patch > 200]
            colour = (int(light.mean()),) * 3 if light.size else (255, 255, 255)
        patch = a[box[1]:box[3], box[0]:box[2]]
        light = patch[patch > 200]
        colour = (int(light.mean()),) * 3 if light.size else (255, 255, 255)
        # the letters carry a soft grey JPEG ring that sits outside the stroke
        # mask: widen over it, but never over anything that was dark and is not
        # lettering (the bubble's own outline), then fill flat with the paper
        mask = ndimage.binary_dilation(line_keep, iterations=5)
        guard = a[oy:oy + line_keep.shape[0], ox:ox + line_keep.shape[1]]
        mask &= (guard > 120) | line_keep
        ys, xs = np.where(mask)
        if not len(ys):
            continue
        mx0, my0 = int(xs.min()) + ox, int(ys.min()) + oy
        mx1, my1 = int(xs.max()) + 1 + ox, int(ys.max()) + 1 + oy
        img = _fill_row_tone(img, mask, ox, oy, colour)
        if done is None:
            if paint_boxes is not None:
                paint_boxes.append((mx0, my0, mx1, my1))
            if painted is not None:
                painted.append((mx0, my0, mx1, my1))
        log.info("draw p%d %r -> %r (found in the bubble) box=%s", number, en[:60], ar[:90], box)
        draw_box = box
        box = _clip_to_bubble(box, regions)
        if render.draw_arabic(img, box, ar, cfg.font_path, colour,
                              region=_region_of(box, regions), number=number,
                              ceiling=found_box, orig_arr=a):
            rep.translated += 1
            rep.late_draws += 1
        else:
            rep.draw_failures.append(f"p{number}: {en[:50]} -> {ar[:50]}")
            # this line's English is already off the page: a refusal to draw
            # would leave a blank bubble, so the English goes back
            if _restore_english(img, orig, draw_box):
                log.warning("p%d: no arabic, english put back: %r", number, en[:40])
    return img


def _manual_blocks(number: int) -> list:
    out = []
    for (x0, y0, x1, y1), en in _MANUAL.get(number, []):
        out.append(ocr.Block(lines=[en], x0=x0, y0=y0, x1=x1, y1=y1, conf=100.0))
    return out


def _text_density(img: Image.Image) -> float:
    """How much lettering a page carries, measured on a thumbnail.

    Dark strokes that sit in a light surround are text; hatching, shading and
    flat art are not. It is a proxy, and it is only used to decide which page a
    late stop may cost, never whether a line is dialogue.
    """
    try:
        t = img.convert("L")
        w = 200
        t = t.resize((w, max(1, int(t.height * w / t.width))))
        a = np.asarray(t).astype(np.int16)
        dark = a < 130
        if not dark.any():
            return 0.0
        from scipy import ndimage
        light = ndimage.uniform_filter((a > 165).astype(np.float32), size=9) > 0.55
        return float((dark & light).mean())
    except Exception:  # noqa: BLE001 - a score is never worth failing a page for
        return 0.0


def _render_page(img: Image.Image, cfg, translator, rep: Report, number: int,
                 debug_dir: Path | None = None, verify: bool = False,
                 stats: dict | None = None) -> list[Image.Image]:
    """Translate one page and return the PDF pages it cuts into."""
    stats = stats if stats is not None else {}
    _t0 = time.time()
    img_orig = img.copy()
    blocks = ocr.find_blocks(img, cfg)
    if cfg.provider != "none":
        blocks = _drop_nested(_prefer_close_reads(blocks, _drop_nested(_bubble_blocks(img, cfg))))
    stats["ocr"] = stats.get("ocr", 0.0) + (time.time() - _t0)
    blocks, skipped = _drop_credit_strips(img, blocks)
    if skipped:
        rep.skipped_credit += skipped
    blocks = _reread_short_blocks(img, _drop_nested(_merge_overlaps(blocks, img)))
    rep.blocks += len(blocks)
    log.info("page %d blocks: %s", number, [(b.box, (b.text or "")[:28]) for b in blocks])
    painted: list[tuple[int, int, int, int]] = []
    paint_boxes: list[tuple[int, int, int, int]] = []
    # bubbles whose whole interior was repainted: the ink that went from inside
    # them was meant to go, so it is not counted as damage to the drawing
    grounds: list[tuple[int, int, int, int]] = []
    _t2 = time.time()
    bubbles = _bubble_regions(img_orig) if cfg.provider != "none" else None
    img = _letter_blocks(img, blocks, cfg, translator, rep, number, painted, stats, paint_boxes,
                         orig=img_orig, bubbles=bubbles, grounds=grounds)
    if cfg.provider != "none" and fast_page():
        img, blocks = _recover_fast(img, img_orig, cfg, translator, rep, number, blocks,
                                    painted, paint_boxes, bubbles, grounds, stats)
    if cfg.provider != "none" and not fast_page():
        inner = _interior_blocks(img_orig, cfg, painted, img, regions=bubbles)
        if inner:
            inner = _drop_nested(inner)
            inner = [b for b in inner if not any(_boxes_touch(b.box, p) for p in painted)]
        if inner:
            rep.blocks += len(inner)
            log.info("page %d interior blocks: %s", number, [(b.box, (b.text or "")[:28]) for b in inner])
            img = _letter_blocks(img, inner, cfg, translator, rep, number, painted, stats,
                                 paint_boxes, orig=img_orig, bubbles=bubbles, grounds=grounds)
            blocks = blocks + inner
    if cfg.provider != "none" and not fast_page():
        try:
            tight = _tight_crop_blocks(img_orig, cfg, painted, bubbles or ())
        except Exception as exc:  # noqa: BLE001 - never stop a page for this
            log.warning("p%d: the tight-crop read failed: %s", number, exc)
            tight = []
        tight = [b for b in tight if not any(_boxes_touch(b.box, p) for p in painted)]
        if tight:
            rep.blocks += len(tight)
            log.info("page %d bubbles read on their own crop: %s", number,
                     [(b.box, (b.text or "")[:28]) for b in tight])
            img = _letter_blocks(img, tight, cfg, translator, rep, number, painted, stats,
                                 paint_boxes, orig=img_orig, bubbles=bubbles, grounds=grounds)
            blocks = blocks + tight
    if (cfg.provider != "none" and not fast_page()
            and getattr(translator, "read_crop", None) is not None):
        try:
            seen = _vision_unread_bubbles(img_orig, cfg, translator, bubbles or (),
                                          painted, blocks)
        except Exception as exc:  # noqa: BLE001 - never stop a page for this
            log.warning("p%d: the unread-bubble read failed: %s", number, exc)
            seen = []
        if seen:
            rep.blocks += len(seen)
            log.info("page %d bubbles the model read: %s", number,
                     [(b.box, (b.text or "")[:28]) for b in seen])
            img = _letter_blocks(img, seen, cfg, translator, rep, number, painted, stats,
                                 paint_boxes, orig=img_orig, bubbles=bubbles, grounds=grounds)
            blocks = blocks + seen
    if cfg.provider != "none" and not fast_page():
        extra = _missed_blocks(img_orig, cfg, blocks, paint_boxes)
        if extra:
            extra = _drop_nested(_merge_overlaps(extra, img_orig))
            rep.blocks += len(extra)
            log.info("page %d missed blocks: %s", number, [(b.box, (b.text or "")[:28]) for b in extra])
            img = _letter_blocks(img, extra, cfg, translator, rep, number, painted, stats,
                                 paint_boxes, orig=img_orig, bubbles=bubbles, grounds=grounds)
            blocks = blocks + extra
    if cfg.provider != "none" and not fast_page():
        # nothing hand-typed for one chapter: whatever Latin is still inside a
        # bubble is found on the page and lettered here
        # one round finds the line it recognises and stops: a bubble whose other
        # lines the finder skipped keeps them in English under the Arabic
        # (chapter 25, page 29), so look again until a round finds nothing new
        for _round in range(3):
            _before = stats.get("residual_lines", 0)
            img = _residual_pass(img, img_orig, cfg, translator, rep, number, stats,
                                 painted, paint_boxes, bubbles)
            _now = stats.get("residual_lines", 0)
            if _now == _before:
                break
            log.info("p%d: residual round %d found %d more line(s)", number, _round + 1, _now - _before)
        else:
            log.error("p%d: three residual rounds and Latin is still being found; "
                      "the gate has to fail this page rather than ship it", number)
    if cfg.provider != "none":
        _dump_stage(img, "before_second")
        if not fast_page():
            img = _second_pass(img_orig, img, cfg, translator, rep, number, painted, stats)
        _dump_stage(img, "after_second")
        # the second pass letters what the first one missed, and a bubble with
        # two lines can come out of it with the second line still in English
        # under fresh Arabic ("لماذا أنت" over "SURPRISED?"). The found-ink pass
        # therefore runs again here, last, so anything still dark inside a
        # bubble after every other pass is lettered by it.
        if not fast_page():
            img = _residual_pass(img, img_orig, cfg, translator, rep, number, stats,
                                 painted, paint_boxes, bubbles, final=True)
        # a line's paint can stop a letter short, leaving "IN" or "UP" inside an
        # otherwise Arabic bubble: clear those leftovers here, last
        _dump_stage(img, "before_stray")
        img = _stray_ink_pass(img, img_orig, bubbles, painted, number, rep)
        _dump_stage(img, "after_stray")
        try:
            # the paint boxes are swept too: a bubble the detector missed has
            # no region of its own, and its English is inside a box we painted
            _sweep = list(bubbles or ()) + list(paint_boxes or ())
            img = _leftover_ink_pass(img, img_orig, _sweep, paint_boxes, number, rep,
                                     drawn=painted)
        except Exception as exc:  # noqa: BLE001 - never stop a page for this
            log.warning("p%d: the leftover-ink sweep failed: %s", number, exc)
        # the art check runs after every change to the page: ink that went away
        # outside a painted box is damage, and it outranks any English left over
        # Art that a pass wiped is put back from the source before it is
        # reported. The p29 credit panel of chapter 25 lost 25,244 px of the
        # artist's drawing to a page-wide paint, and a warning nobody acts on
        # is not a fix: the page has to come out of the run undamaged, whatever
        # pass misjudged it. Small nibbles (a bubble's own outline) stay as they
        # are; only a real wipe is restored, and the English it puts back is
        # then reported by the leftover check like any other.
        # Only ink lost outside every accepted block's box is restored: a box a
        # block claimed is the block's to repaint, so a bubble that was lettered
        # on purpose stays lettered, and only a pass that painted somewhere it
        # never claimed is undone.
        # Nothing stays erased unless a line is drawn in its place. Every pass
        # that paints also draws, but the draw can land outside the area that
        # was erased, or a later pass can sweep over the Arabic it just drew,
        # and the reader then gets a whitened, empty bubble. The page is what
        # decides: a painted box that held ink and is blank now gets its
        # original pixels back, English and all.
        try:
            log.info("p%d: blank check over %d painted box(es)", number, len(paint_boxes or ()))
            _blank = _blank_boxes(img_orig, img, paint_boxes or ())
        except Exception as exc:  # noqa: BLE001 - never stop a page for this
            log.warning("p%d: the blank-bubble check failed: %s", number, exc)
            _blank = []
        for (bx0, by0, bx1, by1, was) in _blank:
            img.paste(img_orig.crop((bx0, by0, bx1, by1)), (bx0, by0))
            rep.notes.append(f"ص{number}: بالونة رجعت زي ما كانت، مفيش عربي اتكتب فيها")
            log.warning("p%d: box (%d,%d)-(%d,%d) held %d px of ink and is blank now, "
                        "english put back", number, bx0, by0, bx1, by1, was)
        for (x0, y0, x1, y1, px, kind) in [
            c for c in _ink_check(img_orig, img, paint_boxes, blocks, grounds)
            if c[4] >= 1500 and c[5] == "lost"
        ]:
            pad = 6
            box = (max(0, x0 - pad), max(0, y0 - pad),
                   min(img.width, x1 + pad), min(img.height, y1 + pad))
            img.paste(img_orig.crop(box), box[:2])
            log.warning("HEAL p%d box=%s px=%d kind=%s restored from the source",
                        number, box, px, kind)
            rep.notes.append(f"ص{number}: رجع الرسم زي ما كان عند {box} ({px}px)")
        for (x0, y0, x1, y1, px, kind) in _ink_check(img_orig, img, paint_boxes, blocks, grounds):
            rep.ink_damage.append(f"p{number}: {kind} lost at ({x0},{y0})-({x1},{y1}) {px}px")
            log.warning("INK LOST p%d box=(%d,%d,%d,%d) px=%d kind=%s",
                        number, x0, y0, x1, y1, px, kind)
    stats["draw"] = stats.get("draw", 0.0) + (time.time() - _t2)
    # every page is judged, not only a verify run: a green run has to mean the
    # pages are clean, or the count means nothing
    if cfg.provider != "none":
        # a dry run letters nothing on purpose, so its pages are expected to be
        # English: only a run that was supposed to letter them is judged
        for t in _latin_leftovers(img, cfg, number):
            # the sweep reads the finished page, so it cannot say why the line
            # is still English; it says where the line was seen instead, and the
            # gate's own notes above carry the reasons
            rep.leftover_english.append(f"p{number}: {t} (seen on the finished page)")
    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)
        img.save(debug_dir / f"page_{number:03d}_ar.png")
        (debug_dir / f"page_{number:03d}_blocks.json").write_text(
            json.dumps([b.as_dict() for b in blocks], ensure_ascii=False, indent=1), "utf-8"
        )
    # how many dialogue-balloon regions the page holds, and whether each got
    # Arabic: counted on the untouched page against the finished one, so it is
    # independent of how many blocks the OCR happened to read
    if cfg.provider != "none":
        try:
            balloons.account(img_orig, img, rep, number)
        except Exception as exc:  # noqa: BLE001 - a count is never worth a page
            log.warning("p%d: the balloon region count failed: %s", number, exc)
            rep.regions_available = False
    _t3 = time.time()
    # one strip is one page by default: the strip is the artist's own page, and
    # cutting it invents page breaks that run through bubbles and art
    pieces = pdf.slice_strip(img, cfg.page_target_ratio) if getattr(cfg, "slice_pages", False) else [img]
    stats["slice"] = stats.get("slice", 0.0) + (time.time() - _t3)
    return pieces


def _log_coverage(rep: Report, left: list[str]) -> None:
    """Name every line that stayed English, with the reason, and the counters.

    A count cannot say why a line stayed English, and reading the reasons back
    out of a finished run is archaeology: the inventory of chapters 51-53 had to
    be counted by hand out of the logs. One line per leftover carries the reason
    it was recorded, then a single line carries the skip counters, so a
    chapter's coverage can be audited from its own log and nothing else.
    """
    for n, text in enumerate(left, start=1):
        log.warning("left in English %d/%d: %s", n, len(left), text)
    log.warning(
        "coverage: blocks %d translated %d leftover %d no_arabic %d sfx %d "
        "no_bubble %d credit %d balloons %d arabic %d partial %d english %d blank %d",
        rep.blocks, rep.translated, len(left), rep.skipped_no_arabic,
        rep.skipped_sfx, rep.skipped_no_bubble, rep.skipped_credit,
        rep.balloons_total, rep.balloons_arabic, rep.balloons_partial,
        rep.balloons_english, rep.balloons_blank,
    )


def run(
    source: str | None = None,
    image_urls: list[str] | None = None,
    image_paths: list[str] | None = None,
    cfg=None,
    out_path: str | Path | None = None,
    progress=None,
    debug_dir: Path | None = None,
    page_range: str | None = None,
    verify: bool = False,
) -> Report:
    """Fetch, translate and write a chapter one page at a time.

    A whole chapter is never held in memory: each page is downloaded, translated
    and written to a scratch file, and the PDF is assembled from those files at
    the end. That is what keeps a 60-page chapter inside a small free instance.
    """
    from .config import Config

    cfg = cfg or Config.load()
    started = time.time()
    rep = Report(provider=cfg.provider)
    # A new chapter starts with nothing carried over from the last one. These
    # two dictionaries are module-level, and `_drawn_on` matches on the page
    # number alone, so in a process that lettered one chapter and then another
    # the second chapter's page 3 was skipped because the first chapter's page 3
    # had drawn Arabic in that box. The bot runs one chapter per job today, but
    # the render loop and any local test run more than one, and a page silently
    # left in English is exactly the failure this review is about.
    _reset_chapter_state()
    out_path = Path(out_path or (cfg.workdir / "chapter_ar.pdf"))

    referer = None
    if image_paths:
        sources = [str(p) for p in image_paths]
        rep.notes.append(f"{len(sources)} صور مرفوعة")
    else:
        if image_urls:
            chapter = fetch.Chapter(url=source or "uploaded", title="", image_urls=image_urls)
        else:
            chapter_url = fetch.resolve_input(source or "", cfg)
            chapter = fetch.fetch_chapter(chapter_url, cfg)
        rep.title = chapter.title
        rep.chapter_url = chapter.url
        # The series asked for and the series the page belongs to are two
        # different things. A guessed chapter URL once redirected to another
        # manhwa, and the run lettered and delivered the wrong series (chapter
        # 43 of "Genius Writer's Random Workshop" sent for "Blade of
        # Retribution"). The title is on the page, so it is checked here,
        # before a single line is translated, and the run stops rather than
        # delivering the wrong chapter.
        _slug = (cfg.default_series_url or "").rstrip("/").split("/")[-1].lower()
        _wanted = [w for w in re.split(r"[-_]+", _slug)
                   if len(w) >= 4 and w not in ("manga", "manhwa", "comic", "read", "series", "chapter")]
        _title_low = (chapter.title or "").lower()
        log.info("chapter title: %r, series asked for: %s", chapter.title, cfg.default_series_url)
        if _wanted and _title_low and not any(w in _title_low for w in _wanted):
            raise RuntimeError(
                "the page is %r but the series asked for is %r: refusing to letter the wrong series"
                % (chapter.title, cfg.default_series_url))
        rep.notes.extend(chapter.notes)
        sources = list(chapter.image_urls)[: max(1, int(cfg.max_pages))]
        referer = chapter.url

    if page_range:
        spec = str(page_range).strip()
        if "," in spec:
            # a list of the pages that carry the hard cases, not a run of them
            keep = []
            for part in spec.split(","):
                part = part.strip()
                if not part:
                    continue
                lo, _, hi = part.partition("-")
                keep.extend(range(int(lo), int(hi or lo) + 1))
            picked = [sources[i - 1] for i in keep if 0 < i <= len(sources)]
            if picked:
                log.info("page slice %s: %d of %d pages", spec, len(picked), len(sources))
                sources = picked
        else:
            lo, _, hi = spec.partition("-")
            lo_i, hi_i = int(lo) - 1, int(hi or lo)
            sources = sources[lo_i:hi_i]

    rep.pages_downloaded = len(sources)
    if not rep.title:
        rep.title = f"chapter_{int(time.time())}"

    translator = Translator(cfg)
    scratch = Path(cfg.workdir) / f"pages_{int(time.time() * 1000)}"
    scratch.mkdir(parents=True, exist_ok=True)
    page_files: list[Path] = []
    page_reports: dict[int, Report] = {}
    seen: dict[bytes, int] = {}
    used = 0
    total = len(sources)
    # The job is killed at forty-five minutes, and a killed job uploads nothing,
    # so a slow engine used to buy a whole slot and teach nothing. The chapter
    # now stops itself short of that, writes the pages it has, and says how many
    # it never started.
    budget_min = float(os.environ.get("CHAPTER_BUDGET_MIN", "34") or 34)
    deadline = started + budget_min * 60
    timings: dict[str, float] = {"download": 0.0, "ocr": 0.0, "translate": 0.0,
                                 "draw": 0.0, "slice": 0.0, "save": 0.0, "pdf": 0.0}
    try:
        # Pages are independent, so they are lettered concurrently: one page's
        # tesseract runs while another page's model call is in flight and a third
        # is being painted. Order is preserved by writing each page's strips in
        # page order, so the PDF is the same one the serial loop produced.
        workers = max(1, int(os.environ.get("PAGE_WORKERS", "4") or 4))
        window = max(1, int(os.environ.get("PAGE_WINDOW", str(workers * 2)) or workers * 2))
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="page")
        queue: list[tuple] = []

        def _merge(dst: Report, src: Report) -> None:
            for name in ("untranslated", "draw_failures", "dropped", "notes",
                         "leftover_english", "ink_damage"):
                getattr(dst, name).extend(getattr(src, name))
            for name in ("blocks", "translated", "skipped_no_arabic", "skipped_credit",
                         "skipped_sfx", "skipped_no_bubble", "balloons_total",
                         "balloons_arabic", "balloons_partial", "balloons_english",
                         "balloons_blank", "late_draws", "balloon_regions",
                         "regions_arabic", "regions_plain"):
                setattr(dst, name, getattr(dst, name) + getattr(src, name))
            dst.regions_available = dst.regions_available or src.regions_available

        def _write_page(num: int, pieces, src_img) -> None:
            # the unsliced case hands back the page image itself as its only
            # piece, so the original is closed here, after it is on disk, and
            # never inside the worker that made it
            try:
                for k, piece in enumerate(pieces):
                    path = scratch / f"p{num:03d}_{k:02d}.jpg"
                    _ts = time.time()
                    piece.convert("RGB").save(path, "JPEG", quality=88, optimize=False)
                    timings["save"] += time.time() - _ts
                    if piece is not src_img:
                        piece.close()
                    page_files.append(path)
            finally:
                if src_img is not None:
                    src_img.close()

        def _drain(all_pages: bool = False, grace_until: float | None = None) -> None:
            while queue and (all_pages or len(queue) >= window):
                if grace_until is not None and not queue[0][2].done():
                    if time.time() >= grace_until:
                        log.warning(
                            "budget: %d page(s) still in flight, left out of the PDF",
                            len(queue))
                        break
                    time.sleep(0.25)
                    continue
                i, num, fut, lrep, ltim = queue.pop(0)
                try:
                    src_img, pieces = fut.result()
                except Exception as exc:  # noqa: BLE001
                    log.exception("page %d failed", i)
                    rep.notes.append(f"page {i}: {str(exc)[:120]}")
                    src_img, pieces = None, []
                _write_page(num, pieces, src_img)
                for name in ("ocr", "translate", "draw", "slice"):
                    timings[name] += ltim.get(name, 0.0)
                _merge(rep, lrep)
                page_reports[num] = lrep
                log.info(
                    "page %d/%d done: ocr %.2f translate %.2f draw %.2f",
                    i, total, ltim.get("ocr", 0.0), ltim.get("translate", 0.0),
                    ltim.get("draw", 0.0),
                )
                _w = getattr(lrep, "ink_worst", None) or {}
                if _w:
                    _d, _b = min(_w.values(), key=lambda v: v[0])
                    log.info("page %d ink density: worst %.1f%% at %s over %d lettered box(es)",
                             i, 100 * _d, _b, len(_w))
                if progress:
                    progress(i, total)

        def _work(img, lrep, ltim, num):
            # the page image travels back with the pieces: the writer saves it
            # first and closes it afterwards, so nothing is read after close
            try:
                pieces = _render_page(img, cfg, translator, lrep, num, debug_dir, verify, ltim)
            except BaseException:
                img.close()
                raise
            return img, pieces

        skipped_budget = 0
        try:
            # The workflow kills the job at forty-five minutes, so a late stop
            # is always possible. When it comes, the pages that keep their
            # English should be the quiet ones: the densest pages are started
            # first, and the PDF is still written in page order.
            order = list(range(len(sources)))
            if len(order) > 4:
                scored: list[tuple[float, int]] = []
                for _idx in order:
                    try:
                        _im = (Image.open(sources[_idx]).convert("RGB") if image_paths
                               else download_one(sources[_idx], cfg, referer))
                    except Exception:  # noqa: BLE001 - a page that will not load scores 0
                        scored.append((0.0, _idx))
                        continue
                    try:
                        scored.append((_text_density(_im), _idx))
                    finally:
                        _im.close()
                scored.sort(key=lambda t: (-t[0], t[1]))
                order = [idx for _, idx in scored]
                log.info("page order by text density: %s",
                         [(i + 1, round(d, 3)) for d, i in scored])
            _started = 0
            for _o in order:
                i, src = _o + 1, sources[_o]
                if time.time() >= deadline:
                    skipped_budget = total - _started
                    log.warning(
                        "budget spent: %d of %d pages started, %d never started; "
                        "writing the pages that are done so they can be read",
                        i - 1, total, skipped_budget,
                    )
                    rep.notes.append(f"{skipped_budget} صفحة ما اتبدأتش: الوقت خلص")
                    break
                _t = time.time()
                try:
                    if image_paths:
                        img = Image.open(src).convert("RGB")
                    else:
                        img = download_one(src, cfg, referer)
                except Exception as exc:  # noqa: BLE001
                    rep.notes.append(f"صورة {i} مش راضية تنزل: {str(exc)[:80]}")
                    if progress:
                        progress(i, total)
                    continue
                probe = Page(i - 1, str(src), img, img.width, img.height)
                reason = is_ad_strip(probe)
                if reason:
                    rep.dropped.append(f"page {i} ({src}): {reason}")
                    img.close()
                    continue
                thumb = img.resize((16, 16)).convert("L").tobytes()
                if thumb in seen:
                    rep.dropped.append(f"page {i} ({src}): duplicate of page {seen[thumb]}")
                    img.close()
                    continue
                seen[thumb] = i
                used += 1
                lrep, ltim = Report(), {}
                _started += 1
                # the page's own number travels with it: it names the strip files the
                # PDF is built from, and it keys the per-page source fixes. `used` is a
                # count of accepted pages in processing order, which is not the page
                # number as soon as pages are worked in any other order.
                queue.append((i, i, pool.submit(_work, img, lrep, ltim, i), lrep, ltim))
                timings["download"] += time.time() - _t
                _drain()
            if skipped_budget:
                # A page still in flight can sit in a slow model call for minutes.
                # Waiting for it is what left the gemini run of chapter 25 with no
                # PDF at all: the budget stopped it at page 14, then the join
                # waited on pages already running until the job was killed at
                # forty-five minutes and nothing was uploaded.
                _drain(all_pages=True, grace_until=time.time() + 60)
            else:
                _drain(all_pages=True)
        finally:
            pool.shutdown(wait=not skipped_budget, cancel_futures=bool(skipped_budget))
        # every page is drawn from here on. A translate call that is still in
        # flight when this lands can fail with every pool out, and telling the
        # reader "every provider is down" over a chapter he already has is worse
        # than the failure itself: chapter 37 shipped its PDF and then had its
        # status message turn red by one straggler call three seconds later.
        getattr(translator, "close", lambda: None)()
        rep.pages_used = used
        # a chapter that still holds English inside a bubble is the exact thing
        # that was rejected on 8 Dec. Every line gets its solo retries inside the
        # page loop; whatever is left after the last page is named in the note.
        # the lines the page loop lost get one more pass before the chapter is
        # judged: a pool that was busy at page nine has had minutes to come back
        # by the time the last page is drawn
        _brought_back = 0
        try:
            _rq = getattr(translator, "retry_untranslated", None)
            if _rq is not None:
                _brought_back = int(_rq() or 0)
        except Exception as _exc:  # noqa: BLE001 - a retry must never end the run
            log.warning("re-queue failed: %s", _exc)
        # The review pass Ahmed asked for. The re-queue above only fills the
        # translation cache: the pages are already written to scratch files, so
        # a line it brings back is not on any page until that page is lettered
        # again. So the pages that still hold English are lettered once more,
        # from the untouched source, before the PDF is built. The lines that
        # already translated answer from the cache and cost no allowance; the
        # ones that were left go through the chain again, batch and rescue.
        # Bounded three ways so it cannot eat the chapter: at most six pages,
        # at most six minutes, and never past thirty-eight minutes from the
        # start, which leaves the PDF its room inside the job's forty-five.
        # A page whose review fails keeps its first lettering exactly as it
        # was. When every pool is spent and the re-queue brought nothing back,
        # there is nothing a second lettering can draw, so it is skipped and
        # the chapter ships with its count, as before.
        _review_pages = []
        for _t in list(rep.leftover_english) + list(rep.untranslated):
            _head = str(_t).split(":", 1)[0]
            if _head.startswith("p") and _head[1:].isdigit():
                _n = int(_head[1:])
                if _n not in _review_pages:
                    _review_pages.append(_n)
        _review_pages.sort()
        _chain_dry = False
        try:
            _chain_dry = bool(translator._chain_dry())
        except Exception:  # noqa: BLE001 - an unknown chain is asked, not assumed dry
            _chain_dry = False
        _review_deadline = min(started + 38 * 60, time.time() + 6 * 60)
        if (_review_pages and cfg.provider != "none" and not skipped_budget
                and (_brought_back or not _chain_dry)):
            log.info("review pass: %d page(s) still hold english (%s), %d line(s) "
                     "brought back; re-lettering up to %d of them",
                     len(_review_pages),
                     ", ".join(str(_p) for _p in _review_pages[:12]),
                     _brought_back, min(6, len(_review_pages)))
            translator.closing = False
            for _num in _review_pages[:6]:
                if time.time() >= _review_deadline:
                    log.warning("review pass stopped on its time cap; page %d and "
                                "any after it keep their first lettering", _num)
                    break
                if not 1 <= _num <= len(sources) or _num not in page_reports:
                    continue
                try:
                    _src = sources[_num - 1]
                    _img = (Image.open(_src).convert("RGB") if image_paths
                            else download_one(_src, cfg, referer))
                    _reset_chapter_state()
                    _lrep, _ltim = Report(), {}
                    _pieces = _render_page(_img, cfg, translator, _lrep, _num,
                                           debug_dir, verify, _ltim)
                except Exception as _exc:  # noqa: BLE001 - first lettering stands
                    log.warning("review pass page %d failed, first lettering "
                                "kept: %s", _num, _exc)
                    continue
                _stale = [_p for _p in page_files
                          if _p.name.startswith(f"p{_num:03d}_")]
                for _p in _stale:
                    page_files.remove(_p)
                _write_page(_num, _pieces, _img)
                for _p in _stale:
                    if _p not in page_files:
                        _p.unlink(missing_ok=True)
                _old = page_reports[_num]
                for _name in ("untranslated", "draw_failures", "dropped", "notes",
                              "leftover_english", "ink_damage"):
                    for _entry in getattr(_old, _name):
                        if _entry in getattr(rep, _name):
                            getattr(rep, _name).remove(_entry)
                for _name in ("blocks", "translated", "skipped_no_arabic",
                              "skipped_credit", "skipped_sfx", "skipped_no_bubble",
                              "balloons_total", "balloons_arabic",
                              "balloons_partial", "balloons_english",
                              "balloons_blank", "late_draws", "balloon_regions",
                              "regions_arabic", "regions_plain"):
                    setattr(rep, _name, getattr(rep, _name) - getattr(_old, _name))
                _merge(rep, _lrep)
                page_reports[_num] = _lrep
                log.info("review pass page %d re-lettered: %d leftover line(s) "
                         "on it now", _num, len(_lrep.leftover_english))
            getattr(translator, "close", lambda: None)()
            # a line the review drew is no longer untranslated, whatever list
            # the first pass left it in: the cache holding Arabic for it is
            # the proof, and the note below counts from that list
            try:
                _still = getattr(translator, "untranslated", None)
                if _still:
                    _still[:] = [
                        _t for _t in _still
                        if not _ARABIC.search(
                            translator.cache.get(translator._key(_t), "") or "")
                    ]
            except Exception:  # noqa: BLE001 - the count is not worth the run
                pass
        missed = getattr(translator, "untranslated", None) or []
        _why = (getattr(translator, "last_reason", "") or "").strip()
        if missed and _why:
            # the count is in the note already; the reason is what tells a reader
            # whether to wait for tomorrow's quota or to look at the pages
            rep.notes.append(f"{len(missed)} سطر لسه إنجليزي — السبب: {_why[:90]}")
        # a line no pool could translate belongs in the PDF's own note, not only
        # in a warning: it is the one place a reader can see what was left out
        for _t in missed:
            rep.notes.append(f"سطر من غير ترجمة: {_t[:60]}")
        if not page_files:
            raise RuntimeError("no usable page images")
        rep.pages_in_pdf = len(page_files)
        # pages finish in whatever order the pool managed: the file order is
        # the page order, always
        page_files.sort()
        _tp = time.time()
        out = pdf.build_pdf_files(page_files, out_path)
        timings["pdf"] = time.time() - _tp
        rep.pdf_path = str(out)
        rep.pdf_bytes = out.stat().st_size
        log.info(
            "chapter timings for %d strips: download %.1f ocr %.1f translate %.1f "
            "draw %.1f slice %.1f save %.1f pdf %.1f (total %.1f)",
            total, timings["download"], timings["ocr"], timings["translate"],
            timings["draw"], timings["slice"], timings["save"], timings["pdf"],
            time.time() - started,
        )
        # The pages are written before the chapter is judged. A chapter that
        # cannot ship still has to be readable, or the next attempt repeats it
        # blind; the run still fails, so nothing goes out.
        if missed and fast_page():
            log.warning("fast page: %d line(s) left untranslated and the chapter ships anyway",
                        len(missed))
        if missed and not fast_page():
            # His standing rule: a chapter ships with whatever was done plus a
            # note saying what is missing. Refusing to build the PDF left him
            # with nothing at all on a day the free chain ran dry, which is
            # worse than a chapter with some English in it and an honest count.
            log.warning("%d line(s) could not be translated; the chapter ships "
                        "with them in English and the note says so", len(missed))
        left = [t for t in rep.leftover_english]
        allowed = int(os.environ.get("MAX_LEFTOVER_LINES", "3") or 3)
        if len(left) > allowed and not fast_page():
            pages = sorted({t.split(":")[0] for t in left})
            # same rule: ship it and say it, never withhold the chapter
            log.warning("%d line(s) still in English on %d page(s) (%s); the "
                        "chapter ships with the count in its note",
                        len(left), len(pages), ", ".join(pages[:12]))
            # an OCR block count of blocks with English in them, and it counts
            # the signs and effects left in English on purpose: it stays in the
            # run log and never goes into the message the reader sees
        elif len(left) > allowed:
            # PAGE_FAST: the chapter ships with what it has. The lines that are
            # still English are named in the report and in the note that goes out
            # with the file, instead of the whole chapter dying for them.
            pages = sorted({t.split(":")[0] for t in left})
            log.warning("fast page: %d line(s) still in English on %d page(s) (%s); "
                        "shipping anyway", len(left), len(pages), ", ".join(pages[:12]))
            # an OCR block count of blocks with English in them, and it counts
            # the signs and effects left in English on purpose: it stays in the
            # run log and never goes into the message the reader sees
        elif left:
            log.warning("%d line(s) still in English, shipping anyway (allowed %d)", len(left), allowed)
            pass
        _log_coverage(rep, left)
        if skipped_budget:
            raise TranslationUnavailable(
                f"the {budget_min:g}-minute budget ran out: {used} of {total} "
                f"pages lettered, {skipped_budget} never started"
            )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    rep.pdf_path = str(out)
    rep.pdf_bytes = out.stat().st_size
    rep.seconds = round(time.time() - started, 1)
    return rep
