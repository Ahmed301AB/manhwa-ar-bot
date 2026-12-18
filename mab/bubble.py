"""Cover the English lettering.

Filling only the text's own box leaves the bubble outline and the letters' tails
visible, so the English still reads through. Instead we flood the bubble interior
from the text and paint the whole interior, keeping the bubble's own shape.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

from .ocr import Block

LIGHT = 165        # a bubble interior is a light, low-saturation area
MAX_SAT = 55
WORK_DIM = 220     # flood fill runs on a downscaled crop, then scales back up
DILATE = 2


def _flood(light: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    reach = np.zeros_like(light)
    sy, sx = seed
    if not light[sy, sx]:
        return reach
    reach[sy, sx] = True
    frontier = reach.copy()
    for _ in range(max(light.shape) + 2):
        grown = frontier.copy()
        grown[1:, :] |= frontier[:-1, :]
        grown[:-1, :] |= frontier[1:, :]
        grown[:, 1:] |= frontier[:, :-1]
        grown[:, :-1] |= frontier[:, 1:]
        grown[1:, 1:] |= frontier[:-1, :-1]
        grown[:-1, :-1] |= frontier[1:, 1:]
        grown[1:, :-1] |= frontier[:-1, 1:]
        grown[:-1, 1:] |= frontier[1:, :-1]
        grown &= light
        grown &= ~reach
        if not grown.any():
            break
        reach |= grown
        frontier = grown
    return reach


def _dilate(mask: np.ndarray, n: int = 1) -> np.ndarray:
    out = mask.copy()
    for _ in range(n):
        g = out.copy()
        g[1:, :] |= out[:-1, :]
        g[:-1, :] |= out[1:, :]
        g[:, 1:] |= out[:, :-1]
        g[:, :-1] |= out[:, 1:]
        out = g
    return out


def _outside(mask: np.ndarray) -> np.ndarray:
    """Cells reachable from the window border without crossing `mask`."""
    free = ~mask
    seen = np.zeros_like(mask)
    seen[0, :] |= free[0, :]
    seen[-1, :] |= free[-1, :]
    seen[:, 0] |= free[:, 0]
    seen[:, -1] |= free[:, -1]
    frontier = seen.copy()
    for _ in range(max(mask.shape) + 2):
        grown = frontier.copy()
        grown[1:, :] |= frontier[:-1, :]
        grown[:-1, :] |= frontier[1:, :]
        grown[:, 1:] |= frontier[:, :-1]
        grown[:, :-1] |= frontier[:, 1:]
        grown[1:, 1:] |= frontier[:-1, :-1]
        grown[:-1, :-1] |= frontier[1:, 1:]
        grown[1:, :-1] |= frontier[:-1, 1:]
        grown[:-1, 1:] |= frontier[1:, :-1]
        grown &= free
        grown &= ~seen
        if not grown.any():
            break
        seen |= grown
        frontier = grown
    return seen


def _seed_near(light: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int] | None:
    x0, y0, x1, y1 = box
    sub = light[y0:y1, x0:x1]
    pts = np.argwhere(sub)
    if len(pts) == 0:
        return None
    cy, cx = (y0 + y1) / 2 - y0, (x0 + x1) / 2 - x0
    d = ((pts[:, 0] - cy) ** 2 + (pts[:, 1] - cx) ** 2)
    y, x = pts[int(np.argmin(d))]
    return int(y0 + y), int(x0 + x)


def _rect_panel(light: np.ndarray, blk: tuple[int, int, int, int]):
    """Find the white narration box the text sits in, if there is one.

    A caption box is a rectangle of flat light colour with a border around it, so
    it grows out of the text box evenly in all four directions and stops where
    the picture starts. Growing too far is refused.
    """
    h, w = light.shape
    x0, y0, x1, y1 = blk
    max_w = int((x1 - x0) * 2.5)
    max_h = int((y1 - y0) * 2.5)

    def row_ok(y, a, b):
        return 0 <= y < h and light[y, a:b].mean() >= 0.92

    def col_ok(x, a, b):
        return 0 <= x < w and light[a:b, x].mean() >= 0.92

    left, right, top, bottom = x0, x1, y0, y1
    while left > 0 and (right - left) < max_w and col_ok(left - 1, top, bottom):
        left -= 1
    while right < w and (right - left) < max_w and col_ok(right, top, bottom):
        right += 1
    while top > 0 and (bottom - top) < max_h and row_ok(top - 1, left, right):
        top -= 1
    while bottom < h and (bottom - top) < max_h and row_ok(bottom, left, right):
        bottom += 1
    bw, bh = right - left, bottom - top
    if bw < 0.9 * (x1 - x0) or bh < 0.9 * (y1 - y0):
        return None
    if bw * bh < 1.05 * (x1 - x0) * (y1 - y0):
        return None
    return left, top, right, bottom


def panel_kind(img: Image.Image, box: tuple[int, int, int, int], pad: int | None = None):
    """Which way round a text block's ground is: "light", "dark", or None.

    A speech bubble is light lettering ground, and so is a white narration box.
    A black narration panel is white lettering on dark ground, and every test in
    this file used to look only for light ground, so those panels were invisible:
    pages 11 and 12 of chapter 23 came out with their captions untouched.
    """
    x0, y0, x1, y1 = box
    h = max(1, y1 - y0)
    pad = int(pad if pad is not None else max(6, h * 0.45))
    crop = img.crop((max(0, x0 - pad), max(0, y0 - pad),
                     min(img.width, x1 + pad), min(img.height, y1 + pad))).convert("L")
    a = np.asarray(crop).astype(int)
    if not a.size:
        return None
    ring = np.concatenate([a[0, :], a[-1, :], a[:, 0], a[:, -1]])
    if not ring.size:
        return None
    ground = float(np.median(ring))
    if float(ring.std()) > 26:
        return None          # the ground around it is a drawing, not a panel
    inner = a[max(0, pad) : a.shape[0] - pad, max(0, pad) : a.shape[1] - pad]
    if inner.size:
        flat = float((np.abs(inner - ground) < 40).mean())
        if flat < 0.55:
            return None      # mostly drawing inside the box: not lettering ground
    if ground < 95:
        return "dark"
    if ground > 165:
        return "light"
    return None


def cover(img: Image.Image, block: Block, strict: bool = False):
    """Paint over one text block. Returns (image, box_for_arabic, background_colour).

    With strict=True, a block that is not sitting inside a light bubble returns
    None instead of a painted rectangle: sound effects and lettering over art
    are left exactly as the artist drew them.
    """
    W, H = img.size
    x0, y0, x1, y1 = block.box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    # the window has to be roomy: a shout bubble can hold three lines while OCR
    # reads only one, and anything outside the window can never be painted, so
    # the rest of the English would stay under the Arabic. The flood stays inside
    # the bubble outline, so a wider window cannot leak into a neighbour.
    pad_x = max(12, int(0.20 * bw))
    pad_y = max(12, int(0.30 * bh))
    win = (max(0, x0 - pad_x), max(0, y0 - pad_y), min(W, x1 + pad_x), min(H, y1 + pad_y))

    crop = img.crop(win)
    cw, ch = crop.size
    scale = max(1.0, max(cw, ch) / WORK_DIM)
    small = crop.resize((max(1, int(cw / scale)), max(1, int(ch / scale))), Image.BILINEAR)
    arr = np.asarray(small).astype(np.int16)
    gray = arr.mean(axis=2)
    sat = arr.max(axis=2) - arr.min(axis=2)
    light = (gray > LIGHT) & (sat < MAX_SAT)

    blk = (
        int((x0 - win[0]) / scale),
        int((y0 - win[1]) / scale),
        int((x1 - win[0]) / scale),
        int((y1 - win[1]) / scale),
    )
    sw, sh = small.size
    blk = (
        max(0, min(sw - 1, blk[0])),
        max(0, min(sh - 1, blk[1])),
        max(1, min(sw, blk[2])),
        max(1, min(sh, blk[3])),
    )
    bw_s, bh_s = max(1, blk[2] - blk[0]), max(1, blk[3] - blk[1])
    bbox_area = bw_s * bh_s

    # A black caption band across the page is dark ground, whatever the art
    # around it looks like, and the white letters inside it give the flood a
    # seed: page 19 of chapter 25 lost 25,285 pixels of ink that way, painted
    # white with dark Arabic on it. The band test therefore runs first and takes
    # the block straight to the dark path.
    _inner = arr[blk[1]:blk[3], blk[0]:blk[2]] if blk[3] > blk[1] and blk[2] > blk[0] else arr[:0]
    # Only a band across the page counts as a dark caption band: wide and short.
    # Without the shape test, a dark patch of a face under a white line was
    # treated as a band and painted as a dark rectangle over the drawing
    # (page 24 of chapter 25). The credit banners this was written for are
    # page-wide and about a tenth of the page tall, and they are now filtered
    # as credits before they ever reach here.
    _band_dark = (
        bool(_inner.size)
        and float(np.median(_inner.mean(axis=1))) < 95
        and (x1 - x0) >= 0.55 * W
        and (y1 - y0) <= 0.45 * (x1 - x0)
    )

    seed = _seed_near(light, blk)
    reach = _flood(light, seed) if (seed and not _band_dark) else np.zeros_like(light)

    use_reach = False
    panel = None
    dark_ground = False
    if reach.any():
        area = float(reach.sum())
        ys, xs = np.where(reach)
        r_area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
        # the bubble has to be at least as big as the text and not run away
        # a shout bubble holds three lines while OCR reads one, so its light
        # region can be many times the text box; the paint is still bounded by
        # the clip below, so a generous ceiling only helps reach the rest.
        # A bubble sitting on dark art fills less of the OCR's box than one on
        # a white page, and a shout bubble can run away from the box through its
        # tail. Both used to fail this test, and failing it left the English in
        # the bubble ("GACK! GACK! ALICIA! STELLA! JENNY! SAVE ME!" on page 3 of
        # chapter 25). The paint is still clipped to the block's neighbourhood
        # and to the enclosed part of the flood, so a generous test only reaches
        # more of the bubble, never the art around it.
        if area >= 0.25 * bbox_area and bbox_area <= r_area <= 12.0 * bbox_area:
            use_reach = True

    if use_reach:
        # never let the paint wander further than the bubble's neighbourhood.
        # A shout bubble can hold three lines of lettering while OCR reads only
        # one, so the window has to reach the rest of the bubble or the leftover
        # English shows under the Arabic.
        m = max(12, int(0.30 * bw_s))
        my = max(12, int(0.45 * bh_s))
        clip = (max(0, blk[0] - m), max(0, blk[1] - my), min(sw, blk[2] + m), min(sh, blk[3] + my))
        local = np.zeros_like(reach)
        local[clip[1] : clip[3], clip[0] : clip[2]] = reach[clip[1] : clip[3], clip[0] : clip[2]]
        if False:
            # the light region ran to the edge of the window: the flood escaped
            # the bubble through a gap in its border, so "inside" and "outside"
            # no longer mean anything. A tight rectangle around the lettering is
            # the honest fallback - it cannot invent an interior.
            use_reach = False
            local = np.zeros_like(local)
        if local.any():
            fill = np.zeros_like(reach)
            for r in range(clip[1], clip[3]):
                cols = np.where(local[r])[0]
                if not len(cols):
                    continue
                if blk[1] <= r < blk[3]:
                    # only across the rows the lettering itself sits on: a span
                    # across every row of a sprawling light region painted a
                    # white rectangle over the artwork around the bubble
                    fill[r, cols.min() : cols.max() + 1] = True
                else:
                    fill[r, cols] = True
            # Extend each row of the paint outward until that row meets dark ink.
            # The first dark pixel is the bubble's own outline, so this reaches a
            # line the OCR split off ("GH..." under the Arabic on page 3, "BU..."
            # on page 12) without ever crossing into the art. Rows on artwork have
            # no light neighbour and do not move.
            for r in range(max(0, blk[1] - my), min(sh, blk[3] + my)):
                if blk[1] <= r < blk[3]:
                    lo, hi = blk[0], blk[2]
                else:
                    cols = np.where(local[r])[0]
                    if not len(cols):
                        continue
                    lo, hi = int(cols.min()), int(cols.max()) + 1
                x = lo - 1
                while x >= 0 and light[r, x] and (lo - x) < 3 * bw_s:
                    x -= 1
                lo2 = x + 1
                x = hi
                while x < sw and light[r, x] and (x - hi) < 3 * bw_s:
                    x += 1
                hi2 = x
                if hi2 > lo2:
                    fill[r, lo2:hi2] = True
            vals = arr[local]
            bright = vals[vals.mean(axis=1) > 205]
            base = bright if len(bright) > max(0.15 * len(vals), 12) else vals
            colour = tuple(int(v) for v in np.median(base, axis=0))
        else:
            use_reach = False

    if not use_reach and (panel_kind(img, block.box) == "dark" or _band_dark):
        # white lettering on a black panel: the light flood cannot fire there and
        # _rect_panel below only knows white boxes, so the same rectangle test
        # runs against the dark mask and the panel is painted dark
        dark = (gray < 95) & (sat < 80)
        dark_panel = _rect_panel(dark, blk)
        if dark_panel is None and _band_dark:
            # a black narration band across the page is dark ground whatever the
            # art around it looks like. Painting it with the ring colour put a
            # white strip over 25,000 pixels of ink on page 19 of chapter 25.
            dark_panel = blk
        if dark_panel is not None:
            vals = arr[dark_panel[1] : dark_panel[3], dark_panel[0] : dark_panel[2]].reshape(-1, 3)
            if len(vals):
                use_reach = True
                local = np.zeros_like(dark)
                local[dark_panel[1] : dark_panel[3], dark_panel[0] : dark_panel[2]] = True
                # Only the letters need painting: the ground is already the
                # panel's own dark. A solid rectangle mask was then eaten by the
                # dark-ink protection below (on a black panel every dark pixel
                # belongs to one component that reaches past the zone), which
                # left hollow outlines of the white letters.
                sub = np.zeros_like(dark)
                sub[dark_panel[1] : dark_panel[3], dark_panel[0] : dark_panel[2]] = True
                fill = ndimage.binary_dilation(sub & (gray > 120), iterations=2) & sub
                if not fill.any():
                    fill = sub
                colour = tuple(int(v) for v in np.median(vals, axis=0))
                dark_ground = True
    if not use_reach and panel is None:
        m = max(6, int(0.10 * bw_s))
        my = max(6, int(0.14 * bh_s))
        fill = np.zeros_like(light)
        fill[
            max(0, blk[1] - my) : min(sh, blk[3] + my),
            max(0, blk[0] - m) : min(sw, blk[2] + m),
        ] = True
        ring = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        colour = tuple(int(v) for v in np.median(ring, axis=0))
        # no bubble: a white narration box is still fair game, lettering over
        # artwork is not. Anything else keeps the artist's own drawing.
        panel = _rect_panel(light, blk) if strict else None
        if strict and panel is None:
            # A bubble the page edge cuts through cannot flood: its outline runs
            # off the strip, so the light region is not enclosed and the cover
            # refuses, which left "BUT..." in English at the top of page 12 of
            # chapter 25 and failed the chapter. If the box is mostly light the
            # block is lettering on a white bubble, and the box can be painted
            # with the bubble's own paper colour without reaching any art.
            _edge = x0 <= 2 or y0 <= 2 or x1 >= W - 2 or y1 >= H - 2
            _light_frac = float((_inner.mean(axis=1) > 195).mean()) if _inner.size else 0.0
            if not (_edge and _light_frac >= 0.55):
                return None
            panel = blk
        if panel is not None:
            fill = np.zeros_like(light)
            fill[panel[1] : panel[3], panel[0] : panel[2]] = True
            vals = arr[panel[1] : panel[3], panel[0] : panel[2]].reshape(-1, 3)
            # the bubble's own paper, not the average of the box: the median of a
            # box that holds dark English lettering lands between the paper and
            # the ink, and painted that grey rectangle on the white panel beside
            # the bubble (chapter 24 page 2, under "أين هي؟"). The bright majority
            # of the box is the paper, which is the same rule the flood path uses.
            bright = vals[vals.mean(axis=1) > 205]
            base = bright if len(bright) > max(0.15 * len(vals), 12) else vals
            colour = tuple(int(v) for v in np.median(base, axis=0))

    if sum(colour) / 3 > 150:  # a light bubble reads as a clean white bubble
        colour = tuple(min(255, int(c * 0.25 + 255 * 0.75)) for c in colour)

    # the detected text box is always painted, whatever the mask found
    fill[max(0, blk[1] - 1) : min(sh, blk[3] + 1), max(0, blk[0] - 1) : min(sw, blk[2] + 1)] = True
    fill = _dilate(fill, DILATE)
    if use_reach:
        # keep the lettering inside the bubble's own interior, inset a little so
        # it never touches the outline
        ys, xs = np.where(local)
        inset_x = max(2, int(0.08 * (xs.max() - xs.min() + 1)))
        inset_y = max(2, int(0.06 * (ys.max() - ys.min() + 1)))
        inner = (
            int(xs.min()) + inset_x,
            int(ys.min()) + inset_y,
            int(xs.max()) + 1 - inset_x,
            int(ys.max()) + 1 - inset_y,
        )
        # The paint covers the whole interior, but the Arabic is laid out around
        # where the artist's lettering was: a bubble that holds three lines while
        # OCR read one must not turn into one giant line across the whole bubble.
        px, py = int(0.25 * bw_s), int(0.45 * bh_s)
        text_box_small = (
            max(inner[0], blk[0] - px),
            max(inner[1], blk[1] - py),
            min(inner[2], blk[2] + px),
            min(inner[3], blk[3] + py),
        )
    else:
        ys, xs = np.where(fill)
        text_box_small = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    # The OCR box hugs the glyphs it read, so a descender, a comma or the
    # antialiased edge of a stroke can sit outside it; with only a soft mask edge
    # there, those fragments survive as grey ghost lettering under the Arabic.
    # So the paint takes in every dark pixel near the text, inside the area we are
    # allowed to paint, and the soft edge starts outside the ink, never on it.
    allowed = np.zeros_like(light)
    if use_reach:
        ys, xs = np.where(local)
        allowed[max(0, ys.min() + 3) : max(0, ys.max() - 2), max(0, xs.min() + 3) : max(0, xs.max() - 2)] = True
    elif panel is not None:
        allowed[panel[1] + 3 : max(panel[1] + 4, panel[3] - 2), panel[0] + 3 : max(panel[0] + 4, panel[2] - 2)] = True
    if allowed.any():
        dark = gray < 150
        gx = max(4, int(0.20 * bw_s))
        gy = max(4, int(0.40 * bh_s))
        near = np.zeros_like(light)
        near[max(0, blk[1] - gy) : min(sh, blk[3] + gy), max(0, blk[0] - gx) : min(sw, blk[2] + gx)] = True
        # Inside a bubble's own interior every dark pixel is lettering: the bubble
        # is plain by construction, or the flood would not have filled it. Only
        # the pixels near the OCR box used to be painted, so a line the OCR read
        # short kept its tail visible under the Arabic ("I GUESS I'LL" over "HAVE
        # TO WRITE MY RESIGNATION LETTER FIRST." on page 29 of chapter 25).
        fill |= _dilate(dark & allowed, 2)

    mask = Image.fromarray((fill * 255).astype(np.uint8)).resize((cw, ch), Image.NEAREST)
    # a solid core past the painted area so the blurred edge cannot fall on a
    # stroke of the original lettering
    core = max(2, int(0.006 * max(cw, ch)))
    mask = mask.filter(ImageFilter.MaxFilter(core * 2 + 1))
    mask = mask.filter(ImageFilter.GaussianBlur(1.0))  # soft edge so it blends with the art
    # never paint the outer two pixels of the page: a bubble that runs to the
    # edge of the strip would take the page border with it
    m = np.asarray(mask).copy()
    for edge in (0, 1):
        if win[1] + int(edge * scale) <= 1:
            m[edge, :] = 0
        if win[1] + int((ch - 1 - edge) * scale) >= H - 2:
            m[ch - 1 - edge, :] = 0
        if win[0] + int(edge * scale) <= 1:
            m[:, edge] = 0
        if win[0] + int((cw - 1 - edge) * scale) >= W - 2:
            m[:, cw - 1 - edge] = 0
    # and never paint dark art in the outer band of the page either: a bubble at
    # the bottom of a strip was shaving a sliver off the drawing that runs to the
    # page edge (the blurred mask edge crept past the text box)
    band = 14
    if win[0] < band or win[1] < band or win[0] + cw > W - band or win[1] + ch > H - band:
        base = np.asarray(img.crop(win).convert("L")).astype(int)
        edge_zone = np.zeros((ch, cw), bool)
        if win[1] < band:
            edge_zone[: max(0, band - win[1]), :] = True
        if win[1] + ch > H - band:
            edge_zone[max(0, ch - (win[1] + ch - (H - band))) :, :] = True
        if win[0] < band:
            edge_zone[:, : max(0, band - win[0])] = True
        if win[0] + cw > W - band:
            edge_zone[:, max(0, cw - (win[0] + cw - (W - band))) :] = True
        m[edge_zone & (base < 110)] = 0
    # where the paint actually landed, in page coordinates: the ink check uses it
    # to tell a wanted erasure (inside a painted box) from damage (outside one)
    ys_p, xs_p = np.where(fill)
    paint = (
        win[0] + int(xs_p.min() * scale), win[1] + int(ys_p.min() * scale),
        win[0] + int((xs_p.max() + 1) * scale), win[1] + int((ys_p.max() + 1) * scale),
    )

    grey_full = np.asarray(img.crop(win).convert("L")).astype(int)
    # The lettering is always close to the text block. Dark ink further out is the
    # artist's: a bubble border, a panel line, a drawing. The blur, the max-filter
    # core and the dark-pixel sweep all reached across those, so bubbles came out
    # with their borders eaten and the art around them gone. Paint only where the
    # block's own neighbourhood is, and never over dark ink outside it.
    zx = max(10, int(0.10 * bw))
    zy = max(10, int(0.14 * bh))
    zone = np.zeros((ch, cw), bool)
    zone[
        max(0, y0 - zy - win[1]) : min(ch, y1 + zy - win[1]),
        max(0, x0 - zx - win[0]) : min(cw, x1 + zx - win[0]),
    ] = True
    # A flood that ran out of the bubble into the page's own light background
    # makes "inside" meaningless: the enclosed part is then a slice of the page,
    # not a bubble, and clipping the paint to it left the English untouched. When
    # that happened the paint falls back to the block's own neighbourhood.
    leaky = bool(
        reach.any()
        and (
            reach[0, :].any() or reach[-1, :].any() or reach[:, 0].any() or reach[:, -1].any()
            or reach.sum() > 8 * bbox_area
        )
    )
    if use_reach and not leaky:
        # Everything inside the light region is fair game (that is the lettering's
        # own hole); a dark island inside a leaked region is not - that is the
        # bubble's border, and painting it makes the border disappear.
        inside = ~_outside(local)
        if inside.sum() >= 0.30 * max(1, local.sum()):
            inside_full = np.asarray(
                Image.fromarray((inside * 255).astype(np.uint8)).resize((cw, ch), Image.NEAREST)
            ) > 0
            m[~inside_full] = 0
    if not dark_ground:
        m[(grey_full < 150) & ~zone] = 0
    # Inside the zone the rule above does not help: the zone is a rectangle and a
    # bubble outline is a curve, so the outline crosses the zone's left and right
    # edges and the paint shaved a nick out of it. Lettering never leaves the
    # block's own neighbourhood, so any dark component that reaches past the zone
    # is the artist's: keep it, and keep the soft edge two pixels off it.
    dark_full = grey_full < 150
    if dark_full.any() and not dark_ground:
        labels, count = ndimage.label(dark_full)
        if count:
            outside_ids = np.unique(labels[~zone & dark_full])
            outside_ids = outside_ids[outside_ids > 0]
            if len(outside_ids):
                protect = np.isin(labels, outside_ids)
                m[ndimage.binary_dilation(protect, iterations=2)] = 0
    mask = Image.fromarray(m)
    # Paint with the local shading, not a flat rectangle: a light ground or a
    # shaded panel around a bubble was being flattened to pure white, which reads
    # as a white hole with a hard edge even when no dark line was lost. A heavily
    # blurred copy of the area keeps the light and shade, and a white bubble stays
    # white because its own area is white.
    soft = img.crop(win).filter(ImageFilter.GaussianBlur(max(6, min(cw, ch) // 10)))
    # mostly the bubble's own colour, with a trace of the local shading: enough
    # to keep a light ground from looking like a hole, not enough for the blurred
    # ghost of the English to read through the paint
    # On a black panel the blurred crop is a bright ghost of the white letters,
    # and blending it in left them visible as outlines under the paint. A dark
    # ground is painted flat.
    if dark_ground:
        solid = Image.new("RGB", (cw, ch), colour)
    else:
        # One flat tone per bubble is right on a white balloon and wrong on a
        # shaded one: at 0.88 opacity a flat white painted over a tinted wash
        # leaves a hard-edged pale band exactly where the English was (chapter
        # 52 page 2, "SWORD ON ME!!!": the wash is 233,237,240 and the fill
        # came back 254). Webtoon shading runs in horizontal bands, so take one
        # tone per row from that row's own unpainted pixels: the band carries
        # through, the fill still cannot show the ghost of the English because
        # it is flat within the row, and a white balloon stays white.
        _arr = np.asarray(img.crop(win)).astype(np.float32)
        _m = np.asarray(mask) > 0
        _prof = np.zeros((ch, 3), np.float32)
        _last = np.array(colour, dtype=np.float32)
        for _yy in range(ch):
            _row = _arr[_yy] if _yy < _arr.shape[0] else None
            if _row is not None:
                _light = _row[_row.mean(axis=1) > 150]
                if len(_light) >= 8:
                    _last = np.median(_light, axis=0)
            _prof[_yy] = _last
        solid = Image.fromarray(
            np.clip(np.repeat(_prof[:, None, :], cw, axis=1), 0, 255).astype(np.uint8))
        solid = Image.blend(solid, soft, 0.10)
    out = img.copy()
    out.paste(solid, (win[0], win[1]), mask)

    # The Arabic goes where the English was, with a little room around it, and it
    # is clamped to what we actually painted. Laying it out across the whole
    # flooded area put lines outside the bubble - over the art, or across the
    # bubble above - whenever the flood had leaked through a gap in the outline
    # into the page's white background.
    px, py = int(0.18 * bw), int(0.26 * bh)
    tb = (
        max(paint[0], x0 - px),
        max(paint[1], y0 - py),
        min(paint[2], x1 + px),
        min(paint[3], y1 + py),
    )
    tb = (max(0, tb[0]), max(0, tb[1]), min(W, max(tb[0] + 20, tb[2])), min(H, max(tb[1] + 14, tb[3])))
    return out, tb, colour, paint


def same_light(img: Image.Image, a, b) -> bool:
    """True when two text boxes sit in one connected light area, i.e. one bubble.

    Two bubbles stacked close together are separated by the bubble outline and the
    gutter between them, so the flood from the first never reaches the second.
    """
    W, H = img.size
    x0 = max(0, min(a.x0, b.x0) - 60)
    y0 = max(0, min(a.y0, b.y0) - 60)
    x1 = min(W, max(a.x1, b.x1) + 60)
    y1 = min(H, max(a.y1, b.y1) + 60)
    if x1 <= x0 or y1 <= y0:
        return False
    crop = img.crop((x0, y0, x1, y1))
    scale = max(1.0, max(crop.size) / WORK_DIM)
    small = crop.resize((max(1, int(crop.width / scale)), max(1, int(crop.height / scale))), Image.BILINEAR)
    arr = np.asarray(small).astype(np.int16)
    gray = arr.mean(axis=2)
    sat = arr.max(axis=2) - arr.min(axis=2)
    light = (gray > LIGHT) & (sat < MAX_SAT)
    if not light.any():
        return False

    def seed_in(box):
        sb = (int((box.x0 - x0) / scale), int((box.y0 - y0) / scale),
              int((box.x1 - x0) / scale), int((box.y1 - y0) / scale))
        sb = (max(0, sb[0]), max(0, sb[1]), min(light.shape[1], max(sb[0] + 1, sb[2])),
              min(light.shape[0], max(sb[1] + 1, sb[3])))
        return _seed_near(light, sb)

    sa = seed_in(a)
    if sa is None:
        return False
    reach = _flood(light, sa)
    sb = seed_in(b)
    if sb is None:
        return False
    return bool(reach[sb[0], sb[1]])


def debug_overlay(img: Image.Image, boxes: list[tuple[int, int, int, int]]) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out)
    for b in boxes:
        d.rectangle(b, outline=(255, 0, 0), width=3)
    return out


# --------------------------------------------------------------------------
# The whole bubble, not just the line the OCR read
#
# Painting only the row spans of the lettering the OCR found leaves everything
# it did not read still on the page: the name on the line above its box, the
# tail of the last line under it, the ghost of a stroke beside it. A bubble is a
# closed light area with the lettering inside it, so the unit to paint is the
# bubble's own interior: the light area the lettering's paper belongs to, with
# the lettering's holes filled in, painted solid in the bubble's own colour
# before any Arabic goes in. The bubble's outline is never part of that area -
# the outline belongs to the drawing outside it - so the paint cannot eat it.
GROW = (1, 2, 4, 8)    # window growth, as multiples of the box padding
FINE_DIM = 340         # the interior is worked out at this scale rather than
                       # 220: two bubbles that touch are separated by a thin
                       # outline, and a coarser read blurs it into one region
MAX_INTERIOR = 8       # times the text box's area; a bubble holds lettering,
                       # a panel holds a drawing, and a drawing must not be
                       # painted out
MAX_EDGE_INTERIOR = 14 # the same for a bubble the page edge cuts through


def _components(light: np.ndarray):
    return ndimage.label(light, structure=np.ones((3, 3), bool))


def _border_sides(mask: np.ndarray, win, W: int, H: int):
    """(open sides, page sides) the region runs into.

    A region that reaches a side of the window that is not the page edge is not
    enclosed: the flood found a gap in the bubble's outline, or the bubble is
    bigger than the window. Either way the window has to grow.
    """
    open_sides, page_sides = [], []
    if mask[0, :].any():
        (page_sides if win[1] <= 1 else open_sides).append("top")
    if mask[-1, :].any():
        (page_sides if win[3] >= H - 1 else open_sides).append("bottom")
    if mask[:, 0].any():
        (page_sides if win[0] <= 1 else open_sides).append("left")
    if mask[:, -1].any():
        (page_sides if win[2] >= W - 1 else open_sides).append("right")
    return open_sides, page_sides


def interior(img: Image.Image, box: tuple[int, int, int, int], pad=(0.30, 0.45),
             in_bubble: bool = False):
    """The inside of the bubble this block sits in.

    Returns (win, small, arr, blk, inner, colour) or None. `inner` is the
    interior at the window's working scale: the light area the block's own paper
    belongs to, holes filled, the bubble's outline left out.
    """
    W, H = img.size
    x0, y0, x1, y1 = (int(v) for v in box)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    area = bw * bh
    edge_case = None
    for k in GROW:
        px = max(14, int(pad[0] * bw * k))
        py = max(14, int(pad[1] * bh * k))
        win = (max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py))
        cw, ch = win[2] - win[0], win[3] - win[1]
        if cw < 24 or ch < 24:
            continue
        scale = max(1.0, max(cw, ch) / FINE_DIM)
        crop = img.crop(win)
        small = crop.resize((max(1, int(cw / scale)), max(1, int(ch / scale))), Image.BILINEAR)
        arr = np.asarray(small).astype(np.int16)
        gray = arr.mean(axis=2)
        sat = arr.max(axis=2) - arr.min(axis=2)
        light = (gray > LIGHT) & (sat < MAX_SAT)
        if not light.any():
            continue
        sw, sh = small.size
        blk = (int((x0 - win[0]) / scale), int((y0 - win[1]) / scale),
               int((x1 - win[0]) / scale), int((y1 - win[1]) / scale))
        blk = (max(0, min(sw - 1, blk[0])), max(0, min(sh - 1, blk[1])),
               max(1, min(sw, blk[2])), max(1, min(sh, blk[3])))
        lab, n = _components(light)
        if not n:
            continue
        # the bubble is the light area the block's own paper belongs to: the gaps
        # between its letters are part of the bubble, and no other light area on
        # the page holds as many of them. Seeding on the nearest light pixel
        # lands inside the counter of an "O" as often as in the bubble, and a
        # seed on the page's own paper hands back the whole page.
        inside = lab[blk[1] : blk[3], blk[0] : blk[2]]
        ids, counts = np.unique(inside[inside > 0], return_counts=True)
        if not len(ids):
            # the box is lettering all the way to its edges: look just outside it
            g = max(4, int(0.25 * min(blk[2] - blk[0], blk[3] - blk[1])))
            gb = (max(0, blk[0] - g), max(0, blk[1] - g), min(sw, blk[2] + g), min(sh, blk[3] + g))
            inside = lab[gb[1] : gb[3], gb[0] : gb[2]]
            ids, counts = np.unique(inside[inside > 0], return_counts=True)
        if not len(ids):
            continue
        order = [int(i) for i, _c in sorted(zip(ids.tolist(), counts.tolist()),
                                            key=lambda t: -t[1])]
        sizes = np.bincount(lab.ravel())
        reach = None
        for rid in order[:3]:
            cand = lab == rid
            if int(cand.sum()) >= 0.10 * area:
                reach = cand
                break
        if reach is None:
            continue
        open_sides, page_sides = _border_sides(reach, win, W, H)
        if open_sides:
            continue            # not enclosed here: grow the window and look again
        inner = ndimage.binary_fill_holes(reach)
        n_in = int(inner.sum())
        ys, xs = np.nonzero(inner)
        if not n_in or not len(ys):
            continue
        r_area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
        compact = n_in / float(max(1, r_area))
        box_mask = np.zeros_like(inner)
        box_mask[blk[1] : blk[3], blk[0] : blk[2]] = True
        b_area = max(1, int(box_mask.sum()))
        holds = float((inner & box_mask).sum()) / b_area
        # the interior is measured at the window's working scale and the box in
        # page pixels: without this the ratio means different things at different
        # zoom levels, and a bubble that filled its box at one scale looked empty
        # at another
        n_full = n_in * float(scale) * float(scale)
        if compact < 0.45 or holds < 0.90:
            continue
        if page_sides:
            # the bubble's outline runs off the page: the page edge is a wall,
            # and the shape still has to be a bubble the block sits inside, not
            # a lit face or a white panel that happens to hold the block
            if not in_bubble or compact > 0.90 or n_full > MAX_EDGE_INTERIOR * area:
                continue
        elif n_full > MAX_INTERIOR * area:
            continue
        vals = arr[inner]
        bright = vals[vals.mean(axis=1) > 200]
        base = bright if len(bright) > max(0.5 * len(vals), 12) else vals
        colour = tuple(int(v) for v in np.median(base, axis=0))
        entry = (win, small, arr, blk, inner, colour)
        if not page_sides:
            return entry        # closed by the bubble's own outline
        edge_case = entry
    return edge_case


def repaint_interior(img: Image.Image, block, avoid=(), in_bubble: bool = False, others=()):
    """Paint the whole inside of the bubble this block sits in.

    Returns (image, box_for_arabic, background_colour, paint_box), or None when
    the block is not sitting in a bubble whose interior can be established; the
    caller then falls back to the line-by-line cover.

    `others` are the page's other text blocks: a light area that holds one of
    them too is not this block's bubble (two bubbles whose outlines touch, or a
    bubble that opens into a white panel), and painting it would erase a line
    that is about to be lettered on its own.
    """
    got = interior(img, block.box, in_bubble=in_bubble)
    if got is None:
        return None
    win, small, arr, blk, inner, colour = got
    W, H = img.size
    cw, ch = win[2] - win[0], win[3] - win[1]
    mask = np.asarray(
        Image.fromarray((inner * 255).astype(np.uint8)).resize((cw, ch), Image.NEAREST)
    ) > 0
    # one pixel of the bubble's own shading at the rim, and never the page edge
    mask = ndimage.binary_erosion(mask, iterations=1)
    for e in (0, 1):
        if win[1] + e <= 1:
            mask[e, :] = False
        if win[3] - 1 - e >= H - 1:
            mask[ch - 1 - e, :] = False
        if win[0] + e <= 1:
            mask[:, e] = False
        if win[2] - 1 - e >= W - 1:
            mask[:, cw - 1 - e] = False
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    paint = (win[0] + int(xs.min()), win[1] + int(ys.min()),
             win[0] + int(xs.max()) + 1, win[1] + int(ys.max()) + 1)
    # never repaint a bubble that already carries Arabic: a second interior
    # would paint over the words drawn there
    p_area = float(mask.sum())
    for (ax0, ay0, ax1, ay1) in avoid:
        sub = mask[max(0, ay0 - win[1]) : max(0, min(ch, ay1 - win[1])),
                   max(0, ax0 - win[0]) : max(0, min(cw, ax1 - win[0]))]
        if sub.size and sub.sum() > 0.02 * p_area:
            return None
    for (ox0, oy0, ox1, oy1) in others:
        if (ox1 - ox0) * (oy1 - oy0) < 400:
            continue
        sub = mask[max(0, oy0 - win[1]) : max(0, min(ch, oy1 - win[1])),
                   max(0, ox0 - win[0]) : max(0, min(cw, ox1 - win[0]))]
        if sub.size and sub.sum() > 0.15 * max(1, (ox1 - ox0) * (oy1 - oy0)):
            return None
    # the text block's own box is painted whatever the flood found, so a line
    # hanging over the rim of its bubble is still covered
    bx0, by0 = max(0, blk[0] - 1), max(0, blk[1] - 1)
    bx1, by1 = min(cw, blk[2] + 1), min(ch, blk[3] + 1)
    if bx1 > bx0 and by1 > by0:
        mask[by0:by1, bx0:bx1] = True
    m = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
    soft = img.crop(win).filter(ImageFilter.GaussianBlur(max(6, min(cw, ch) // 10)))
    # The text block's own box is painted flat by the mask above, so on a
    # shaded balloon this fill came back as a hard-edged pale band that stopped
    # exactly at the text block (chapter 52 page 2, "SWORD ON ME!!!": the wash
    # is 233,237,240 and the fill painted 254 - the 75%-toward-white push plus
    # the 0.88 blend of one flat tone). Take one tone per row from that row's
    # own unpainted pixels instead: the wash's horizontal shading carries
    # through, a white balloon stays white, and the fill still cannot show the
    # ghost of the English because it is flat within the row.
    _arr = np.asarray(img.crop(win)).astype(np.float32)
    _m = np.asarray(m) > 0
    _prof = np.zeros((ch, 3), np.float32)
    _last = np.array(colour, dtype=np.float32)
    for _yy in range(ch):
        _row = _arr[_yy] if _yy < _arr.shape[0] else None
        if _row is not None:
            _light = _row[_row.mean(axis=1) > 150]
            if len(_light) >= 8:
                _last = np.median(_light, axis=0)
        _prof[_yy] = _last
    solid = Image.fromarray(
        np.clip(np.repeat(_prof[:, None, :], cw, axis=1), 0, 255).astype(np.uint8))
    solid = Image.blend(solid, soft, 0.10)
    out = img.copy()
    out.paste(solid, (win[0], win[1]), m)
    # the Arabic goes where the English was, with room to fill the bubble, and
    # never outside what was painted
    bw, bh = max(1, block.box[2] - block.box[0]), max(1, block.box[3] - block.box[1])
    inset = max(3, int(0.06 * min(paint[2] - paint[0], paint[3] - paint[1])))
    ib = (paint[0] + inset, paint[1] + inset, paint[2] - inset, paint[3] - inset)
    x0, y0, x1, y1 = block.box
    tb = (max(ib[0], x0 - int(0.30 * bw)), max(ib[1], y0 - int(0.45 * bh)),
          min(ib[2], x1 + int(0.30 * bw)), min(ib[3], y1 + int(0.45 * bh)))
    if tb[2] - tb[0] < 24 or tb[3] - tb[1] < 14:
        tb = ib
    if tb[2] - tb[0] < 20 or tb[3] - tb[1] < 12:
        return None
    return out, tb, colour, paint
