"""The PDF comes out in page order, whatever order the pages were worked in.

Chapter 53 came out with its pages shuffled. The cause was one number: the queue
was built with `used` (a count of accepted pages in processing order) instead of
the page's own position, and that number names the strip files the PDF is
assembled from. It stayed invisible until pages started being processed in
text-density order rather than source order.

What is checked here:
  * the density order really is different from the page order in this fixture,
    so the test would have caught the bug;
  * the PDF's pages come out in source order, identified by a colour marker in
    each source image rather than by filename;
  * every source page appears exactly once.

Run: python3 scripts/selftest_page_order.py
"""
from __future__ import annotations

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from pypdf import PdfReader  # noqa: E402

import mab.pipeline as P  # noqa: E402
from mab.config import Config  # noqa: E402


class NoTranslator:
    """The pipeline's translator, answering nothing: this test is about order."""

    def __init__(self, *a, **k):
        self.untranslated: list[str] = []
        self.last_reason = ""
        self.cache: dict[str, str] = {}
        self.closing = False
        self.fallback_used = 0
        self.style = "msa"
        self.prompt = ""

    def translate(self, texts):
        self.untranslated.extend(texts)
        return ["" for _ in texts]

    def translate_alone(self, text):
        return ""

    def rescue_line(self, text):
        return ""

    def close(self):
        self.closing = True


def make_page(idx: int, lines: int, out: Path) -> tuple[int, int, int]:
    """One page: white, `lines` dark text-like marks, and a colour marker."""
    w, h = 300, 700
    im = Image.new("RGB", (w, h), (250, 250, 250))
    px = im.load()
    marker = (20 + idx * 35, 30, 200 - idx * 25)
    for x in range(10, 40):
        for y in range(10, 40):
            px[x, y] = marker
    for k in range(lines):
        top = 90 + k * 70
        for x in range(60, 240):
            for y in range(top, top + 14):
                px[x, y] = (20, 20, 20)
    im.save(out, "JPEG", quality=92)
    return marker


def main() -> int:
    fails: list[str] = []
    root = Path(tempfile.mkdtemp(prefix="selftest-order-"))

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not ok:
            fails.append(name)

    # densities chosen so that the densest-first order is NOT the page order
    lines = [1, 6, 2, 5, 3, 4]
    srcs, markers = [], []
    for i, n in enumerate(lines):
        p = root / f"s{i:02d}.jpg"
        markers.append(make_page(i, n, p))
        srcs.append(str(p))

    density = [(i, P._text_density(Image.open(s).convert("RGB"))) for i, s in enumerate(srcs)]
    density_order = [i for i, _ in sorted(density, key=lambda t: (-t[1], t[0]))]
    print(f"      densities: {[(i, round(d, 4)) for i, d in density]}")
    print(f"      densest-first order: {density_order}")
    check("the fixture really does work the pages out of order",
          density_order != list(range(len(srcs))), str(density_order))

    saved = P.Translator
    P.Translator = lambda cfg: NoTranslator()
    out = root / "order.pdf"
    try:
        cfg = replace(Config.load(), provider="gemini", workdir=str(root / "work"))
        rep = P.run(image_paths=srcs, cfg=cfg, out_path=str(out))
    finally:
        P.Translator = saved
    check("the run produced one page per source strip",
          Path(out).exists() and rep.pages_in_pdf == len(srcs),
          f"{rep.pages_in_pdf} of {len(srcs)}")

    reader = PdfReader(str(out))
    check("the PDF has one page per source strip", len(reader.pages) == len(srcs),
          f"{len(reader.pages)} pages")

    # identify each PDF page by the marker colour in its top-left corner
    got = []
    for page in reader.pages:
        import io
        for img in page.images:
            im = Image.open(io.BytesIO(img.data)).convert("RGB")
            a = np.asarray(im.crop((10, 10, 40, 40))).reshape(-1, 3).mean(axis=0)
            best = min(range(len(markers)),
                       key=lambda k: float(np.abs(a - np.array(markers[k])).sum()))
            got.append(best)
            break
    print(f"      pdf page -> source: {got}")
    check("the PDF pages are in source order", got == list(range(len(srcs))),
          f"{got} vs {list(range(len(srcs)))}")
    check("every source page appears exactly once", sorted(got) == list(range(len(srcs))),
          str(sorted(got)))

    print()
    if fails:
        print(f"{len(fails)} check(s) failed: {', '.join(fails)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
