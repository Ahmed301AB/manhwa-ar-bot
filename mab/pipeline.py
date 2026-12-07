"""The whole pipeline: chapter -> pages -> Arabic lettering -> PDF."""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from . import bubble, fetch, ocr, pdf, render
from .pages import Page, download_pages, filter_pages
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


def translate_page_images(
    pages: list[Page],
    cfg,
    translator: Translator,
    progress=None,
    debug_dir: Path | None = None,
    report: Report | None = None,
    verify: bool = False,
) -> tuple[list[Image.Image], Report]:
    rep = report or Report()
    out_pages: list[Image.Image] = []
    total = len(pages)
    for i, page in enumerate(pages, start=1):
        img = page.image.copy()
        blocks = ocr.find_blocks(img, cfg)
        blocks, skipped = _drop_credit_strips(img, blocks)
        if skipped:
            rep.skipped_credit += skipped
        rep.blocks += len(blocks)
        if blocks:
            texts = [b.text for b in blocks]
            arabic = translator.translate(texts)
            for blk, ar in zip(blocks, arabic):
                if cfg.provider != "none" and not _ARABIC.search(ar or ""):
                    # garbled OCR (a stylised title, a logo, a sound effect) came
                    # back with no Arabic at all: leave the artwork untouched
                    # rather than paint the bubble and write empty boxes in it
                    rep.skipped_no_arabic += 1
                    continue
                img, box, colour = bubble.cover(img, blk)
                if ar.strip() == blk.text.strip():
                    rep.untranslated.append(f"p{i}: {blk.text[:70]}")
                if render.draw_arabic(img, box, ar, cfg.font_path, colour):
                    rep.translated += 1
                else:
                    rep.draw_failures.append(f"p{i}: {blk.text[:50]} -> {ar[:50]}")
        if verify:
            rep.leftover_english.extend(f"p{i}: {t}" for t in leftover_english(img, cfg))
        out_pages.extend(pdf.slice_strip(img, cfg.page_target_ratio))
        if debug_dir:
            debug_dir.mkdir(parents=True, exist_ok=True)
            img.save(debug_dir / f"page_{i:03d}_ar.png")
            (debug_dir / f"page_{i:03d}_blocks.json").write_text(
                json.dumps([b.as_dict() for b in blocks], ensure_ascii=False, indent=1), "utf-8"
            )
        if progress:
            progress(i, total)
    return out_pages, rep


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
    from .config import Config

    cfg = cfg or Config.load()
    started = time.time()
    rep = Report(provider=cfg.provider)
    out_path = Path(out_path or (cfg.workdir / "chapter_ar.pdf"))

    if image_paths:
        images = [Image.open(p).convert("RGB") for p in image_paths]
        pages = [Page(i, p, im, im.width, im.height) for i, (p, im) in enumerate(zip(image_paths, images))]
        rep.notes.append(f"{len(pages)} صور مرفوعة")
    else:
        chapter_url = source
        if image_urls:
            chapter = fetch.Chapter(url=source or "uploaded", title="", image_urls=image_urls)
        else:
            chapter_url = fetch.resolve_input(source or "", cfg)
            chapter = fetch.fetch_chapter(chapter_url, cfg)
        rep.title = chapter.title
        rep.chapter_url = chapter.url
        rep.notes.extend(chapter.notes)
        pages, errors = download_pages(chapter.image_urls, cfg, referer=chapter.url)
        rep.pages_downloaded = len(pages)
        if errors:
            rep.notes.append(f"{len(errors)} صورة مش راضية تنزل")

    pages, dropped = filter_pages(pages)
    rep.dropped = dropped
    if not pages:
        raise RuntimeError("no usable page images")

    if page_range:
        lo, _, hi = page_range.partition("-")
        lo_i, hi_i = int(lo) - 1, int(hi or lo)
        pages = pages[lo_i:hi_i]

    rep.pages_used = len(pages)
    if not rep.title:
        rep.title = f"chapter_{int(time.time())}"

    translator = Translator(cfg)
    pdf_pages, rep = translate_page_images(pages, cfg, translator, progress, debug_dir, rep, verify)
    rep.pages_in_pdf = len(pdf_pages)
    out = pdf.build_pdf(pdf_pages, out_path)
    rep.pdf_path = str(out)
    rep.pdf_bytes = out.stat().st_size
    rep.seconds = round(time.time() - started, 1)
    return rep
