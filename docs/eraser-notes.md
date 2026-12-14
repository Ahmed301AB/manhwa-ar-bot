# The eraser: what stops a balloon from being lettered

Chapter 56 (run #419, 14 December 2026) shipped 129 of 144 balloons in Arabic.
All 15 that stayed English failed in the same place, and it is not translation:
the model produced Arabic for every one of them. The erase did not clear the
balloon's English, and the draw refuses to paint Arabic over English that is
still there.

The counter that names it is `over_english` in `scripts/eraser_report.py`: a
balloon lettered with English still visible under the Arabic. It must stay at
zero. A change that trades refusals for that number is a regression.

## The 15, block by block (chapter 56, run #419)

- 12 rolled back: the guard measured surviving English inside the balloon and
  refused the draw. Measured inside each: p6 56,753 px, p3 22,119, p14 22,109,
  p14 4,363, p14 4,288, p14 2,484, p18 3,924, p6 2,240, p2 652, p15 614.
- 3 marked dirty before any draw: p6, p19, p22. The same cause, caught one step
  earlier: the erase left too much ink for the balloon to be lettered at all.
- 0 balloons failed for want of a translation.

Two of the twelve are p6 and p14 repeats from the second pass, so the physical
count may be 13.

## What was tried, and what it measured

Same chapter, pages 6 and 14, stub provider, deterministic (the baseline
reproduced 8 of 14 twice):

| change | balloons | arabic | partial | english | rollbacks | guard | over_english | ink lost |
|---|---|---|---|---|---|---|---|---|
| baseline | 14 | 8 | 0 | 6 | 5 | 7 | 0 | 1 |
| guard = erased ink box, Arabic confined to it | 14 | 1 | 0 | 13 | 12 | 17 | 0 | 1 |
| guard scored only inside the balloon paper | 14 | 8 | 3 | 3 | 2 | 2 | 3 | 2 |
| flat-interior rebuild (gate never passed) | 14 | 8 | 0 | 6 | 5 | 7 | 0 | 1 |

Both changes that loosened the guard put Arabic on top of surviving English
(over_english 0 to 3), which is the one outcome that must not ship. Both were
reverted.

## Interior segmentation, measured on its own

Two methods, no fill, no eraser change, on the same 12 balloons:

- binary closing then the largest light component: 12 of 12 held the balloon's
  lettering, but 9 of 12 masks grew to the whole search window. The closing that
  bridges letters also bridges the balloon's outline into the panel around it.
- flood fill from the balloon centre with dark strokes as the barrier: 10 of 12
  masks reached the window edge. 2 of 12, both on dark pages, stayed inside the
  balloon.

One failure mode in both: the outline has gaps (JPEG ringing, thin strokes, the
tail), so any gap closing sized for letters also closes the outline, and any
barrier built from the outline leaks through it.

## Contour segmentation, measured on its own

`scripts/balloon_interior_probe.py` is the probe: it never fills anything, it
only decides whether a balloon's interior can be bounded safely. Method: the
balloon's own letter stroke width sets the gap closure (median stroke width from
the distance transform, k = round(width/2)+1), the dark strokes are dilated by
k, the free space is flooded from the balloon's centre, and the result is
eroded back by k plus a small inset so the outline is never touched.

Acceptance, all of which must hold: not touching the search window, not growing
past the balloon box, no dark component over 3,000 px (outline or art) inside,
at least 95% of the balloon's lettering inside, and at least 90% of the mask's
own edge lying against dark ink.

| set | pass |
|---|---|
| the 12 balloons the eraser refused | 2 (d19, d22) |
| 25 balloons that already letter | 3 |

Both of the two that pass were checked by eye and are clean. Everything else
fails on the last test, at 10% to 82% of its edge against ink, which is the
signature of a mask that follows the outline on some sides and runs out into the
panel on others.

Two earlier variants looked better and were wrong: a closing-based mask passed
12 of 12 on "is the lettering inside" while being the whole search window on 9 of
them, and a first flood variant passed 10 of 12 until the boundary test was
added. The lesson is in the test, not the mask: "the lettering is inside" is not
the property that matters, "the mask is walled in by the balloon's own outline"
is.

Yield at the strict bar is 2 of the 12 refused balloons, which would move the
chapter from 15 unlettered to 13. Not worth wiring a fill behind.

## If this is picked up again

1. Segment the balloon's interior as its own step, before any fill: contour
   detection on the outline, gap closure sized from that balloon's own stroke
   width, and an acceptance test that must pass before anything is filled (mask
   must not touch the search window, area within 40-90% of the balloon box, the
   outline's own ink outside the mask).
2. Only then the fill, gated on a provably flat interior: paper at least 45% of
   the interior, paper spread at most 9 grey levels, mid-tones at most 6%.
   Screentone, gradient, or art crossing the bubble keeps today's refusal.
3. Measure with `scripts/eraser_report.py` against this baseline: 15 of 144
   unlettered on chapter 56, 12 of them leftover ink, 3 dirty. Recover, refuse,
   and `over_english` all have to be reported.

Chapter 56's strips are at `https://s3.manhuatop.org/manga_cd4744f0169aeeb267e385799b8ae79e/v2/chapter-56/ch-56-img-<k>.webp`,
k = 1..28.
