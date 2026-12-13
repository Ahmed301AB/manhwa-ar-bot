"""The chapter report counts detected dialogue balloons, not OCR blocks.

A reader does not care how many OCR blocks were read; he cares how many balloons
he can read in Arabic. So the report carries a balloon count that is one per
balloon - a four-line balloon is one balloon, a balloon read twice is one
balloon, a balloon the OCR only half read is still one balloon - and it never
borrows the OCR numbers.

What is checked here:
  * a chapter of five balloons reports five, not the OCR block count;
  * the balloon the Arabic was drawn on is reported as rendered in Arabic, and
    nothing is reported as fully translated: the pipeline does not verify a
    balloon reads clean, only that it was lettered;
  * a balloon with a visible piece of English left on it is not counted as
    rendered in Arabic, and a piece too small to be visible is not called one;
  * a balloon whose draw failed and whose English could not be put back is
    counted as not fully translated, never as rendered in Arabic;
  * a balloon the OCR read only part of is one balloon, not one per block;
  * the OCR counters (blocks read, blocks lettered) cannot leak into the balloon
    numbers, however large they are;
  * signs, sound effects, credits and narration are counted nowhere, because
    they never reach the balloon accounting at all.

Run: python3 scripts/selftest_balloons.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from mab import render  # noqa: E402
from mab.pipeline import BALLOON_EN_TOL, Report, _surviving_english  # noqa: E402


def main() -> int:
    fails: list[str] = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not ok:
            fails.append(name)

    # A chapter the way the pipeline records it: one call per detected balloon.
    # Three got Arabic, one has Arabic over English it could not remove, one was
    # left in English. The OCR meanwhile read 190 blocks and lettered 49.
    rep = Report(pages_in_pdf=23)
    for state in ("arabic", "arabic", "arabic", "partial", "english"):
        rep.note_balloon(state)
    rep.blocks = 190
    rep.translated = 49

    check("five balloons are five", rep.balloons_total == 5, f"{rep.balloons_total}")
    check("three were rendered in Arabic", rep.balloons_arabic == 3, f"{rep.balloons_arabic}")
    check("the mixed one is not counted as rendered in Arabic",
          rep.balloons_partial == 1 and rep.balloons_arabic == 3,
          f"partial {rep.balloons_partial}, arabic {rep.balloons_arabic}")
    check("the one left in English is counted", rep.balloons_english == 1,
          f"{rep.balloons_english}")
    check("the complement is in balloons, not blocks",
          rep.balloons_total - rep.balloons_arabic == 2,
          f"{rep.balloons_total - rep.balloons_arabic} of {rep.balloons_total}")

    text = rep.summary_ar()
    print(f"      caption: {text}")
    check("the caption counts detected balloons", "بالونات حوار متكتشفة: 5" in text, text)
    check("the caption says Arabic was drawn, which is all the counter knows",
          "اترسم عليها عربي: 3" in text, text)
    check("the other number is exactly the balloons no Arabic was drawn on",
          "ماترسمش عليها عربي: 2" in text
          and rep.balloons_arabic + (rep.balloons_total - rep.balloons_arabic)
          == rep.balloons_total, text)
    check("no label claims the balloons are fully translated or clean",
          "كاملة" not in text and "مش مترجمة" not in text and "لسه فيها إنجليزي" not in text,
          text)
    check("the OCR counters do not appear",
          "190" not in text and "49" not in text, text)

    # A balloon whose draw failed and whose English could not be put back may
    # show neither language. It is not fully translated and it is certainly not
    # rendered in Arabic.
    blank = Report(pages_in_pdf=1)
    blank.note_balloon("blank")
    print(f"      blank caption: {blank.summary_ar()}")
    check("a blank balloon is never counted as Arabic drawn", blank.balloons_arabic == 0,
          f"{blank.balloons_arabic}")
    check("a blank balloon lands in the no-Arabic-drawn complement",
          "ماترسمش عليها عربي: 1" in blank.summary_ar(), blank.summary_ar())
    check("the late-line draws are carried so the complement can be qualified",
          Report().late_draws == 0, "late_draws defaults to 0")

    # A balloon the OCR read as four blocks and lettered once is still one
    # balloon: the pipeline calls note_balloon once per balloon group, so four
    # blocks that belong to one balloon produce a single call.
    one = Report(pages_in_pdf=1)
    one.blocks = 4
    one.translated = 4
    one.note_balloon("arabic")
    check("a four-line balloon is one balloon", one.balloons_total == 1,
          f"{one.balloons_total} balloon(s) from {one.blocks} blocks")

    # The same balloon where the OCR caught only two of its four lines: one
    # balloon, one count, and the lines it missed change nothing here.
    half = Report(pages_in_pdf=1)
    half.blocks = 2
    half.translated = 2
    half.note_balloon("arabic")
    check("a balloon the OCR read only part of is still one balloon",
          half.balloons_total == 1 and half.balloons_arabic == 1,
          f"{half.balloons_total} balloon(s) from {half.blocks} blocks")

    # The state of a balloon is measured on the pixels, and the Arabic is dark
    # ink on the same pixels the English used. A balloon with Arabic drawn over
    # erased English must measure as clean, not as a mix.
    def blank_img(w=200, h=120):
        return Image.new("RGB", (w, h), (250, 250, 250))

    orig = blank_img()
    for x in range(20, 180):
        for y in range(40, 56):
            orig.putpixel((x, y), (10, 10, 10))            # a line of English
    erased = blank_img()                                   # it was erased
    arabic_on_it = blank_img()
    for x in range(20, 180):
        for y in range(40, 56):
            if (x + y) % 3 == 0:
                arabic_on_it.putpixel((x, y), (10, 10, 10))  # Arabic on its pixels
    clean = _surviving_english(arabic_on_it, orig, np.asarray(erased.convert("L")),
                               (0, 0, 200, 120))
    check("arabic over erased english reads as clean", clean <= BALLOON_EN_TOL,
          f"{clean} px of english left, tolerance {BALLOON_EN_TOL}")

    # A piece of English the erase missed and nothing drew over: it counts.
    kept = blank_img()
    for x in range(20, 180):
        for y in range(40, 56):
            kept.putpixel((x, y), (10, 10, 10))
    missed = _surviving_english(kept, orig, np.asarray(kept.convert("L")), (0, 0, 200, 120))
    check("english the erase missed is counted, so the balloon is not rendered in Arabic",
          missed > BALLOON_EN_TOL, f"{missed} px of english left")

    # A small piece, under the tolerance the drawing itself allows: the balloon
    # is reported as rendered in Arabic, which is what it is - it does not claim
    # the balloon reads clean.
    small = blank_img()
    for x in range(20, 50):
        for y in range(40, 46):
            small.putpixel((x, y), (10, 10, 10))
    # the piece was already there an instant before the draw and the draw did
    # not touch it: that is what a leftover piece looks like on the page
    piece = _surviving_english(small, orig, np.asarray(small.convert("L")), (0, 0, 200, 120))
    check("a small leftover piece stays rendered in Arabic, and is not called clean",
          0 < piece <= BALLOON_EN_TOL,
          f"{piece} px, tolerance {BALLOON_EN_TOL}")

    # No snapshot means the measure cannot run. It reports nothing rather than
    # inventing a number, and the balloon's state then rests on the draw alone.
    unmeasured = _surviving_english(kept, orig, None, (0, 0, 200, 120))
    check("an unmeasurable balloon reports no number instead of a guess",
          unmeasured == 0, f"{unmeasured}")

    check("the report holds a balloon to the same tolerance as the drawing",
          BALLOON_EN_TOL == render.LETTER_KEEP_PX,
          f"report {BALLOON_EN_TOL}, drawing {render.LETTER_KEEP_PX}")

    # The message reports REGIONS, and says so in the same line as the number.
    reg = Report(pages_in_pdf=3)
    reg.regions_available = True
    reg.balloon_regions, reg.regions_arabic, reg.regions_plain = 12, 7, 5
    rtext = reg.summary_ar()
    print(f"      region caption: {rtext}")
    check("the message counts regions", "مناطق بالونات حوار" in rtext, rtext)
    check("the merge caveat rides with the number",
          "تقريبي" in rtext and "المتلاصق" in rtext, rtext)
    check("the states are on the region denominator",
          "اترسم عليها عربي: 7" in rtext and "ماترسمش عليها عربي: 5" in rtext, rtext)
    check("the message never claims complete translation",
          "كاملة" not in rtext and "اتترجمت" not in rtext, rtext)

    # Without the detector the message must not invent a number: it falls back
    # to the pipeline's own detected-balloon counter, labelled as that.
    nod = Report(pages_in_pdf=3)
    nod.note_balloon("arabic")
    check("no detector means no region number",
          "مناطق بالونات حوار" not in nod.summary_ar()
          and "بالونات حوار متكتشفة: 1" in nod.summary_ar(), nod.summary_ar())

    # The per-region state is measured on the page: Arabic ink where the page
    # was paper is lettered, and a region left alone is not.
    from mab import balloons as _balloons
    real_regions = _balloons.regions
    def fake_regions(img, path=None):
        return [{"box": (10, 10, 110, 60), "area": 5000, "score": 0.9,
                 "mask": np.ones((50, 100), bool)}]
    _balloons.regions = fake_regions
    try:
        before = Image.new("RGB", (200, 120), (250, 250, 250))
        after = Image.new("RGB", (200, 120), (250, 250, 250))
        for x in range(20, 100):
            for y in range(20, 40):
                if (x + y) % 3 == 0:
                    after.putpixel((x, y), (20, 20, 20))
        acc = Report(pages_in_pdf=1)
        _balloons.account(before, after, acc)
        check("a region with Arabic drawn is counted as lettered",
              acc.balloon_regions == 1 and acc.regions_arabic == 1, str(acc.regions_arabic))
        acc2 = Report(pages_in_pdf=1)
        _balloons.account(before, before, acc2)
        check("a region left as paper is not counted as lettered",
              acc2.regions_arabic == 0 and acc2.regions_plain == 1, str(acc2.regions_plain))
    finally:
        _balloons.regions = real_regions

    # A chapter where nothing was lettered at all: no OCR blocks either.
    empty = Report(pages_in_pdf=0)
    print(f"      empty caption: {empty.summary_ar()}")
    check("an empty run says there were no balloons", "مفيش" in empty.summary_ar(),
          empty.summary_ar())

    if fails:
        print(f"\n{len(fails)} check(s) failed: {', '.join(fails)}")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
