"""The whole pipeline: chapter -> pages -> Arabic lettering -> PDF."""
from __future__ import annotations

import json
import logging
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from . import bubble, fetch, ocr, pdf, render
from .pages import Page, download_one, filter_pages, is_ad_strip
from .translate import Translator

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
    seconds: float = 0.0
    provider: str = ""

    def summary_ar(self) -> str:
        bits = [
            f"صفحات: {self.pages_in_pdf}",
            f"بالونات: {self.translated}/{self.blocks}",
        ]
        if self.dropped:
            bits.append(f"صور اتشالت: {len(self.dropped)}")
        if self.skipped_credit:
            bits.append(f"لافتات اتسابت زي ما هي: {self.skipped_credit}")
        if self.leftover_english:
            bits.append(f"إنجليزي لسه باين: {len(self.leftover_english)}")
        return " · ".join(bits)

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


_KOREAN = re.compile(r"[\uac00-\ud7a3\u3130-\u318f]")


def _is_sfx(text: str) -> bool:
    """True for sound effects and lettering that is not speech.

    A clean untouched SFX reads fine; a grey box with two stray letters in it does
    not. Anything short, symbol-heavy, Korean, or a single word with no sentence
    around it is left alone.
    """
    t = (text or "").strip()
    if len(t) <= 2:
        return True
    if _KOREAN.search(t):
        return True
    letters = "".join(ch for ch in t if ch.isalpha())
    if len(letters) <= 2:
        return True
    if len(letters) < 0.5 * len(t.replace(" ", "")):
        return True  # mostly punctuation and symbols, not words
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


def _merge_overlaps(blocks: list) -> list:
    """Join blocks that sit on top of each other into one block.

    OCR sometimes reads one bubble twice, a main block plus a sliver of the last
    line. Translating them apart gives half a sentence and a second smear of
    text, so they are merged and the model sees the whole line at once.
    """
    out: list = []
    for b in sorted(blocks, key=lambda b: (b.y0, b.x0)):
        for i, a in enumerate(out):
            ix = min(a.x1, b.x1) - max(a.x0, b.x0)
            iy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ix <= 0 or iy <= 0:
                continue
            small = min((a.x1 - a.x0) * (a.y1 - a.y0), (b.x1 - b.x0) * (b.y1 - b.y0))
            if small and (ix * iy) / small >= 0.6:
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


def _render_page(img: Image.Image, cfg, translator, rep: Report, number: int,
                 debug_dir: Path | None = None, verify: bool = False,
                 stats: dict | None = None) -> list[Image.Image]:
    """Translate one page and return the PDF pages it cuts into."""
    stats = stats if stats is not None else {}
    _t0 = time.time()
    blocks = ocr.find_blocks(img, cfg)
    stats["ocr"] = stats.get("ocr", 0.0) + (time.time() - _t0)
    blocks, skipped = _drop_credit_strips(img, blocks)
    if skipped:
        rep.skipped_credit += skipped
    blocks = _merge_overlaps(blocks)
    rep.blocks += len(blocks)
    log.info("page %d blocks: %s", number, [(b.box, (b.text or "")[:28]) for b in blocks])
    if blocks:
        texts = [b.text for b in blocks]
        _t1 = time.time()
        arabic = translator.translate(texts)
        stats["translate"] = stats.get("translate", 0.0) + (time.time() - _t1)
        _t2 = time.time()
        # the biggest block wins a bubble: OCR sometimes splits one bubble into a
        # main block plus a sliver, and lettering both would put a smear of tiny
        # text under the real translation
        order = sorted(range(len(blocks)),
                       key=lambda i: -((blocks[i].x1 - blocks[i].x0) * (blocks[i].y1 - blocks[i].y0)))
        painted: list[tuple[int, int, int, int]] = []
        for i in order:
            blk, ar = blocks[i], arabic[i]
            cx, cy = (blk.x0 + blk.x1) // 2, (blk.y0 + blk.y1) // 2
            if any(p[0] <= cx <= p[2] and p[1] <= cy <= p[3] for p in painted):
                rep.skipped_no_bubble += 1
                log.info("already lettered, left as drawn: %r", (blk.text or "")[:40])
                continue
            if cfg.provider != "none":
                # decide before touching the art: a block we will not letter must
                # be left exactly as drawn, never painted over and left empty
                if _is_sfx(blk.text):
                    rep.skipped_sfx += 1
                    log.info("leave as drawn (sound effect): %r", blk.text[:40])
                    continue
                ar = render.fit_for_bubble(render.drop_missing(ar or "", cfg.font_path))
                if not ar:
                    rep.skipped_no_arabic += 1
                    log.info("no usable arabic for %r", (blk.text or "")[:40])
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
            covered = bubble.cover(img, blk, strict=True)
            if covered is None:
                # not inside a bubble: SFX, a sign, lettering over art. Leave it be.
                rep.skipped_no_bubble += 1
                log.info("not in a bubble, left as drawn: %r", (blk.text or "")[:40])
                continue
            img, box, colour = covered
            painted.append(box)
            if ar.strip() == blk.text.strip():
                rep.untranslated.append(f"p{number}: {blk.text[:70]}")
            if render.draw_arabic(img, box, ar, cfg.font_path, colour):
                rep.translated += 1
            else:
                rep.draw_failures.append(f"p{number}: {blk.text[:50]} -> {ar[:50]}")
    stats["draw"] = stats.get("draw", 0.0) + (time.time() - _t2)
    if verify:
        rep.leftover_english.extend(f"p{number}: {t}" for t in leftover_english(img, cfg))
    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)
        img.save(debug_dir / f"page_{number:03d}_ar.png")
        (debug_dir / f"page_{number:03d}_blocks.json").write_text(
            json.dumps([b.as_dict() for b in blocks], ensure_ascii=False, indent=1), "utf-8"
        )
    _t3 = time.time()
    # one strip is one page by default: the strip is the artist's own page, and
    # cutting it invents page breaks that run through bubbles and art
    pieces = pdf.slice_strip(img, cfg.page_target_ratio) if getattr(cfg, "slice_pages", False) else [img]
    stats["slice"] = stats.get("slice", 0.0) + (time.time() - _t3)
    return pieces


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
        rep.notes.extend(chapter.notes)
        sources = list(chapter.image_urls)[: max(1, int(cfg.max_pages))]
        referer = chapter.url

    if page_range:
        lo, _, hi = page_range.partition("-")
        lo_i, hi_i = int(lo) - 1, int(hi or lo)
        sources = sources[lo_i:hi_i]

    rep.pages_downloaded = len(sources)
    if not rep.title:
        rep.title = f"chapter_{int(time.time())}"

    translator = Translator(cfg)
    scratch = Path(cfg.workdir) / f"pages_{int(time.time() * 1000)}"
    scratch.mkdir(parents=True, exist_ok=True)
    page_files: list[Path] = []
    seen: dict[bytes, int] = {}
    used = 0
    total = len(sources)
    timings: dict[str, float] = {"download": 0.0, "ocr": 0.0, "translate": 0.0,
                                 "draw": 0.0, "slice": 0.0, "save": 0.0, "pdf": 0.0}
    try:
        for i, src in enumerate(sources, start=1):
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
            try:
                probe = Page(i - 1, str(src), img, img.width, img.height)
                reason = is_ad_strip(probe)
                if reason:
                    rep.dropped.append(f"page {i} ({src}): {reason}")
                    continue
                thumb = img.resize((16, 16)).convert("L").tobytes()
                if thumb in seen:
                    rep.dropped.append(f"page {i} ({src}): duplicate of page {seen[thumb]}")
                    continue
                seen[thumb] = i
                used += 1
                for k, piece in enumerate(_render_page(img, cfg, translator, rep, used, debug_dir, verify, timings)):
                    path = scratch / f"p{used:03d}_{k:02d}.jpg"
                    _ts = time.time()
                    piece.convert("RGB").save(path, "JPEG", quality=88, optimize=False)
                    timings["save"] += time.time() - _ts
                    piece.close()
                    page_files.append(path)
            finally:
                img.close()
                del img
            timings["download"] += time.time() - _t
            log.info(
                "page %d/%d: download %.2f ocr %.2f translate %.2f draw %.2f slice %.2f",
                i, total, timings["download"], timings["ocr"], timings["translate"],
                timings["draw"], timings["slice"],
            )
            if progress:
                progress(i, total)
        rep.pages_used = used
        if not page_files:
            raise RuntimeError("no usable page images")
        rep.pages_in_pdf = len(page_files)
        _tp = time.time()
        out = pdf.build_pdf_files(page_files, out_path)
        timings["pdf"] = time.time() - _tp
        log.info(
            "chapter timings for %d strips: download %.1f ocr %.1f translate %.1f "
            "draw %.1f slice %.1f save %.1f pdf %.1f (total %.1f)",
            total, timings["download"], timings["ocr"], timings["translate"],
            timings["draw"], timings["slice"], timings["save"], timings["pdf"],
            time.time() - started,
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    rep.pdf_path = str(out)
    rep.pdf_bytes = out.stat().st_size
    rep.seconds = round(time.time() - started, 1)
    return rep
