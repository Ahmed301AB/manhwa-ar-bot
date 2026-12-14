"""Probe one balloon's interior segmentation, without touching the pipeline.

This is a measurement tool, not part of a run. It answers one question per
balloon: can the interior be bounded safely enough that filling it with its own
paper colour could ever be considered? It never fills anything.

  python scripts/balloon_interior_probe.py --image page.webp --box 199,6005,641,6266
  python scripts/balloon_interior_probe.py --image page.webp --box ... --overlay /tmp/out.png

The method: the balloon's own letter stroke width sets the gap closure, the
dark strokes are dilated by it, the free space is flooded from the balloon's
centre, then eroded back so the outline is never touched. Acceptance, all of
which must hold: it does not touch the search window, it does not grow past the
balloon box, no dark component over 3,000 px (outline or art) sits inside it, at
least 95% of the balloon's lettering is inside it, and at least 90% of its own
edge lies against dark ink. That last test is the one that separates a balloon
interior from a leak into the white panel around it.

Measured on chapter 56 (14 December 2026): 2 of the 12 balloons the eraser
refused pass, and 3 of 25 balloons that already letter pass. Both of the two
were checked by eye and are clean. See docs/eraser-notes.md.
"""

import numpy as np
from PIL import Image
from scipy import ndimage


def stroke_width(g, sub):
    """Median letter stroke width inside `sub`, from the distance transform."""
    dark = (g < 120) & sub
    if not dark.any():
        return 0.0
    dt = ndimage.distance_transform_edt(dark)
    lab, n = ndimage.label(dark)
    widths = []
    objs = ndimage.find_objects(lab)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        area = int((lab[sl] == i).sum())
        if 6 <= h <= 60 and w <= 80 and 20 <= area <= 2500:
            widths.append(2.0 * float(dt[sl][lab[sl] == i].max()))
    if not widths:
        return 0.0
    return float(np.median(widths))


def segment(im, box, pad=40, inset=3):
    x0, y0, x1, y1 = box
    win = (max(0, x0 - pad), max(0, y0 - pad),
           min(im.width, x1 + pad), min(im.height, y1 + pad))
    g = np.asarray(im.convert("L").crop(win)).astype(np.int16)
    sub = np.zeros_like(g, dtype=bool)
    ax0, ay0 = max(0, x0 - win[0]), max(0, y0 - win[1])
    ax1, ay1 = min(g.shape[1], x1 - win[0]), min(g.shape[0], y1 - win[1])
    sub[ay0:ay1, ax0:ax1] = True
    sw = stroke_width(g, sub)
    if sw <= 0:
        return None, win, {"why": "no lettering to measure a stroke width from"}
    k = max(2, int(round(sw / 2.0)) + 1)
    barrier = ndimage.binary_dilation(g < 120, iterations=k)
    free = ~barrier
    lab, n = ndimage.label(free)
    cx, cy = (x0 + x1) // 2 - win[0], (y0 + y1) // 2 - win[1]
    if not (0 <= cy < lab.shape[0] and 0 <= cx < lab.shape[1]):
        return None, win, {"why": "centre outside the window"}
    idx = lab[cy, cx]
    if idx == 0:
        # the centre sits on a letter: take the largest free pocket within a
        # balloon's reach of it, not the nearest pixel, which can be a sliver
        # between two strokes and empties under the erosion
        ys, xs = np.nonzero(free)
        if ys.size == 0:
            return None, win, {"why": "no free space"}
        near = ((ys - cy) ** 2 + (xs - cx) ** 2) <= (min(g.shape) // 3) ** 2
        if not near.any():
            j = np.argmin((ys - cy) ** 2 + (xs - cx) ** 2)
            idx = lab[ys[j], xs[j]]
        else:
            cand, counts = np.unique(lab[ys[near], xs[near]], return_counts=True)
            cand = cand[cand != 0]
            if cand.size == 0:
                return None, win, {"why": "no free pocket near the centre"}
            idx = int(cand[np.argmax([counts[list(np.unique(lab[ys[near], xs[near]])).index(c)] for c in cand])])
    m = ndimage.binary_fill_holes(lab == idx)
    m = ndimage.binary_erosion(m, iterations=k + inset)
    info = {"stroke": round(sw, 1), "k": k}
    if not m.any():
        info["why"] = "mask empty after erosion"
        return None, win, info
    # --- acceptance -------------------------------------------------------
    ba = (x1 - x0) * (y1 - y0)
    ratio = float(m.sum()) / ba
    edge = bool(m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any())
    ys, xs = np.nonzero(m)
    grow = (int(x0 - (win[0] + xs.min())), int(y0 - (win[1] + ys.min())),
            int((win[0] + xs.max()) - x1), int((win[1] + ys.max()) - y1))
    # the outline and any art are the big dark components; none of them may sit
    # inside the mask
    dark = (g < 120)
    lab2, n2 = ndimage.label(dark)
    big = np.zeros_like(dark)
    if n2:
        sizes = ndimage.sum(dark, lab2, range(1, n2 + 1))
        for i, s in enumerate(sizes, start=1):
            if s > 3000:
                big |= (lab2 == i)
    big_in = int((big & m).sum())
    big_tot = int(big.sum())
    ink = (g < 120) & sub
    lab3, n3 = ndimage.label(ink)
    letters = np.zeros_like(ink)
    objs = ndimage.find_objects(lab3)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        if 6 <= h <= 60 and w <= 80 and 20 <= int((lab3[sl] == i).sum()) <= 2500:
            letters[sl] |= (lab3[sl] == i)
    inside = float((letters & m).sum()) / max(1, int(letters.sum()))
    # the mask has to be walled in by the balloon's own outline: a true interior
    # touches dark ink along almost its whole boundary, while a leak into the
    # white panel around a sign has a long boundary with nothing dark next to it
    perim = m & ~ndimage.binary_erosion(m, iterations=1)
    # the mask was eroded k+inset px away from the barrier it was flooded
    # against, so the outline is that far from its boundary by construction
    dark_near = ndimage.binary_dilation(g < 120, iterations=2 * k + inset + 2)
    walled = float((perim & dark_near).sum()) / max(1, int(perim.sum()))
    info.update({"ratio": round(ratio, 2), "edge": edge, "grow": grow,
                 "outline_in": round(big_in / max(1, big_tot), 3),
                 "letters_in": round(inside, 3), "walled": round(walled, 2)})
    ok = (not edge and max(grow) < pad - 4
          and big_in <= 0.02 * max(1, big_tot) and inside >= 0.95
          and walled >= 0.90)
    if not ok:
        why = []
        if edge: why.append("touches the window")
        if max(grow) >= pad - 4: why.append("grows past the box")
        if big_in > 0.02 * max(1, big_tot): why.append("outline or art inside")
        if inside < 0.95: why.append(f"only {inside:.0%} of the lettering inside")
        if walled < 0.90: why.append(f"only {walled:.0%} of its edge against the outline")
        info["why"] = ", ".join(why)
    return (m if ok else None), win, info

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Probe one balloon's interior segmentation.")
    ap.add_argument("--image", required=True, help="page image (webp/png/jpg)")
    ap.add_argument("--box", required=True, help="balloon box: x0,y0,x1,y1")
    ap.add_argument("--overlay", default="", help="write the mask over the page here")
    args = ap.parse_args(argv)
    box = tuple(int(v) for v in args.box.split(","))
    im = Image.open(args.image).convert("RGB")
    m, win, info = segment(im, box)
    print(("PASS" if m is not None else "refuse") + "  " + ", ".join(f"{k}={v}" for k, v in info.items()))
    if m is not None and args.overlay:
        a = np.asarray(im).copy()
        ys, xs = np.nonzero(m)
        a[ys + win[1], xs + win[0]] = (a[ys + win[1], xs + win[0]] * 0.4
                                       + np.array([255, 0, 0]) * 0.6).astype("uint8")
        Image.fromarray(a).save(args.overlay)
        print("overlay:", args.overlay)
    return 0 if m is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
