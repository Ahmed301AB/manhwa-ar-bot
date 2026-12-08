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

    seed = _seed_near(light, blk)
    reach = _flood(light, seed) if seed else np.zeros_like(light)

    use_reach = False
    panel = None
    if reach.any():
        area = float(reach.sum())
        ys, xs = np.where(reach)
        r_area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
        # the bubble has to be at least as big as the text and not run away
        # a shout bubble holds three lines while OCR reads one, so its light
        # region can be many times the text box; the paint is still bounded by
        # the clip below, so a generous ceiling only helps reach the rest.
        if area >= 0.45 * bbox_area and bbox_area <= r_area <= 6.0 * bbox_area:
            use_reach = True

    if use_reach:
        # never let the paint wander further than the bubble's neighbourhood.
        # A shout bubble can hold three lines of lettering while OCR reads only
        # one, so the window has to reach the rest of the bubble or the leftover
        # English shows under the Arabic.
        m = max(12, int(0.55 * bw_s))
        my = max(12, int(0.80 * bh_s))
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
            vals = arr[local]
            bright = vals[vals.mean(axis=1) > 205]
            base = bright if len(bright) > max(0.15 * len(vals), 12) else vals
            colour = tuple(int(v) for v in np.median(base, axis=0))
        else:
            use_reach = False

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
            return None
        if panel is not None:
            fill = np.zeros_like(light)
            fill[panel[1] : panel[3], panel[0] : panel[2]] = True
            vals = arr[panel[1] : panel[3], panel[0] : panel[2]].reshape(-1, 3)
            colour = tuple(int(v) for v in np.median(vals, axis=0))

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
        gx = max(4, int(0.55 * bw_s))
        gy = max(4, int(0.80 * bh_s))
        near = np.zeros_like(light)
        near[max(0, blk[1] - gy) : min(sh, blk[3] + gy), max(0, blk[0] - gx) : min(sw, blk[2] + gx)] = True
        fill |= _dilate(dark & near & allowed, 2)
        # A second, fainter pass, scoped to the block's own box. The lettering's
        # anti-aliased halo is grey, not black, and a tail can sit just outside
        # the box the OCR hugged; it reads as a ghost of the English next to the
        # Arabic. This pass only reaches inside the block's own box grown by a few
        # pixels, and only inside the bubble's own interior (`allowed`), so nothing
        # outside the box can change, and the dark-structure refusal below still
        # owns anything reaching past the zone.
        gx2 = max(3, int(0.08 * bw_s))
        gy2 = max(3, int(0.12 * bh_s))
        tight = np.zeros_like(light)
        tight[
            max(0, blk[1] - gy2) : min(sh, blk[3] + gy2),
            max(0, blk[0] - gx2) : min(sw, blk[2] + gx2),
        ] = True
        fill |= _dilate((gray < 190) & tight & allowed, 3)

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
    interior_full = None
    frag = np.zeros((ch, cw), bool)
    # the block's own neighbourhood: lettering that a box read only in part sits
    # just outside it, and a drawing is rarely this close to the words
    rx = max(16, int(0.55 * bw))
    ry = max(16, int(0.80 * bh))
    near_rect_full = np.zeros((ch, cw), bool)
    near_rect_full[
        max(0, y0 - ry - win[1]) : min(ch, y1 + ry - win[1]),
        max(0, x0 - rx - win[0]) : min(cw, x1 + rx - win[0]),
    ] = True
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
            zone |= inside_full & near_rect_full
            interior_full = inside_full
    m[(grey_full < 150) & ~zone] = 0
    # Inside the zone the rule above does not help: the zone is a rectangle and a
    # bubble outline is a curve, so the outline crosses the zone's left and right
    # edges and the paint shaved a nick out of it. Lettering never leaves the
    # block's own neighbourhood, so any dark component that reaches past the zone
    # is the artist's: keep it, and keep the soft edge two pixels off it.
    dark_full = grey_full < 150
    if dark_full.any():
        labels, count = ndimage.label(dark_full)
        if count:
            outside_ids = np.unique(labels[~zone & dark_full])
            outside_ids = outside_ids[outside_ids > 0]
            if len(outside_ids):
                protect = np.isin(labels, outside_ids)
                m[ndimage.binary_dilation(protect, iterations=2)] = 0
    if near_rect_full is not None:
        # A line the OCR box read only in part leaves a fragment of the same
        # lettering outside everything the paint reached - the stray "N" of a
        # line whose box covered the words but not the last letter. It stays dark
        # beside the Arabic and reads as broken lettering, which is worse than an
        # honest English sound effect. Close to the block, a small dark blob the
        # paint did not clear, sitting on a light ground, is such a fragment: clear
        # it. A shape that touches the window edge, is bigger than a letter could
        # be, or is surrounded by its own strokes, is the artist's and is left as
        # drawn.
        region = near_rect_full if interior_full is None else (near_rect_full & interior_full)
        left = (grey_full < 150) & region & (m < 128)
        if left.any():
            light_full = np.asarray(
                Image.fromarray((light * 255).astype(np.uint8)).resize((cw, ch), Image.NEAREST)
            ) > 0
            lab, nlab = ndimage.label(left)
            cap = max(400, int(0.15 * bbox_area * scale * scale))
            for i in range(1, nlab + 1):
                comp = lab == i
                px = int(comp.sum())
                if px < 25 or px > cap:
                    continue
                ys_i, xs_i = np.where(comp)
                if ys_i.min() <= 2 or xs_i.min() <= 2 or ys_i.max() >= ch - 3 or xs_i.max() >= cw - 3:
                    continue
                ring = ndimage.binary_dilation(comp, iterations=2) & ~comp
                if ring.any() and float(light_full[ring].mean()) < 0.65:
                    continue
                m[comp] = 255
                frag[comp] = True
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
    solid = Image.blend(soft, Image.new("RGB", (cw, ch), colour), 0.88)
    out = img.copy()
    out.paste(solid, (win[0], win[1]), mask)
    if frag.any():
        # the shading-preserving paint keeps a trace of whatever was under it, and
        # under a cleared fragment that trace is the ghost of the old letter. A
        # flat bubble colour over just those pixels leaves nothing to read.
        fm = Image.fromarray((frag * 255).astype(np.uint8))
        fm = fm.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5))
        out.paste(Image.new('RGB', (cw, ch), colour), (win[0], win[1]), fm)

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
