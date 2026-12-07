"""Local test command.

  python -m mab.cli --url https://www.mgeko.cc/reader/en/rust-chapter-21-eng-li/ --out /downloads/rust52.pdf
  python -m mab.cli --images /downloads/myimages --out out.pdf
  python -m mab.cli --url ... --pages 1-3 --debug-dir /tmp/dbg
"""
from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
from pathlib import Path

from . import ocr
from .config import Config
from .pipeline import run

IMAGE_EXT = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.PNG")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Translate a manhwa chapter's lettering into Arabic (MSA by default).")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="chapter link, or series link + number, or just a number")
    src.add_argument("--image-urls", help="a text file with one page image URL per line")
    src.add_argument("--images", help="a folder (or glob) of page images already on disk")
    p.add_argument("--out", default="", help="where to write the PDF")
    p.add_argument("--pages", default="", help="only these page numbers, e.g. 1-4")
    p.add_argument("--debug-dir", default="", help="save each processed page here for inspection")
    p.add_argument("--provider", default="", help="override TRANSLATE_PROVIDER")
    p.add_argument("--verify", action="store_true", help="OCR the result and report English that is still readable")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    cfg = Config.load()
    if args.provider:
        cfg.provider = args.provider.lower()
    problems = cfg.check()
    if problems:
        print("configuration problem(s):", file=sys.stderr)
        for prob in problems:
            print("  -", prob, file=sys.stderr)
        if cfg.provider in ("gemini", "openai"):
            return 2
    if not ocr.tesseract_available():
        print("tesseract is not installed or not on PATH (needed to find the English lettering)", file=sys.stderr)
        return 2

    image_paths = None
    urls = None
    source = args.url
    if args.images:
        path = Path(args.images)
        if path.is_dir():
            image_paths = sorted(str(f) for ext in IMAGE_EXT for f in path.glob(ext))
        else:
            image_paths = sorted(glob.glob(args.images))
        if not image_paths:
            print(f"no images found in {args.images}", file=sys.stderr)
            return 2
    if args.image_urls:
        urls = [ln.strip() for ln in Path(args.image_urls).read_text("utf-8").splitlines() if ln.strip()]

    out = args.out or str(Path(os.getcwd()) / "chapter_ar.pdf")

    def progress(i, total):
        print(f"  page {i}/{total}", file=sys.stderr, flush=True)

    rep = run(
        source=source,
        image_urls=urls,
        image_paths=image_paths,
        cfg=cfg,
        out_path=out,
        progress=progress,
        debug_dir=Path(args.debug_dir) if args.debug_dir else None,
        page_range=args.pages or None,
        verify=args.verify,
    )
    print(f"title          : {rep.title}")
    print(f"pages in pdf   : {rep.pages_in_pdf} (from {rep.pages_used} page images)")
    print(f"bubbles        : {rep.translated}/{rep.blocks} drawn in Arabic")
    print(f"credit banners : {rep.skipped_credit} left in English on purpose")
    print(f"dropped images : {len(rep.dropped)}")
    for d in rep.dropped:
        print(f"   - {d}")
    print(f"still English  : {len(rep.untranslated)}")
    for u in rep.untranslated[:15]:
        print(f"   - {u}")
    if rep.draw_failures:
        print(f"could not fit  : {len(rep.draw_failures)}")
        for u in rep.draw_failures[:10]:
            print(f"   - {u}")
    if args.verify:
        print(f"leftover English after the pass: {len(rep.leftover_english)} (credit banners and links are expected here)")
        for u in rep.leftover_english[:20]:
            print(f"   - {u}")
    print(f"took           : {rep.seconds}s")
    print(f"pdf            : {rep.pdf_path} ({rep.pdf_bytes/1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
