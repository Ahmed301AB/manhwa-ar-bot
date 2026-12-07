"""Cut the long strips into phone-sized PDF pages and write the PDF."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def slice_strip(img: Image.Image, target_ratio: float = 1.45) -> list[Image.Image]:
    """Split a tall strip into pages, cutting where there is no artwork or lettering."""
    w, h = img.size
    target = int(w * target_ratio)
    if h <= target * 1.3:
        return [img]
    gray = np.asarray(img.convert("L"))
    ink = (gray < 110).mean(axis=1)
    pages, y = [], 0
    while h - y > target * 1.35:
        lo, hi = y + int(target * 0.72), min(h, y + int(target * 1.18))
        if hi - lo < 8:
            break
        row_ink = ink[lo:hi]
        calm = np.where(row_ink < 0.004)[0]
        if len(calm):
            best = calm[np.argmin(np.abs(calm + lo - (y + target)))]
            cut = lo + int(best)
        else:
            cut = y + target
        pages.append(img.crop((0, y, w, cut)))
        y = cut
    pages.append(img.crop((0, y, w, h)))
    return pages


def build_pdf(images: list[Image.Image], out_path: str | Path, dpi: int = 110) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not images:
        raise ValueError("no pages to write")
    rgb = [im.convert("RGB") for im in images]
    rgb[0].save(
        out_path,
        "PDF",
        save_all=True,
        append_images=rgb[1:],
        resolution=dpi,
        quality=88,
    )
    return out_path


def build_pdf_files(paths: list, out_path: str | Path, dpi: int = 110) -> Path:
    """Write the PDF from JPEG page files on disk, one page at a time.

    Each page is already a JPEG, so it goes into the PDF byte for byte
    (DCTDecode). Nothing is decoded here, so peak memory stays at one page's
    compressed bytes no matter how long the chapter is.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("no pages to write")

    dims: list[tuple[int, int]] = []
    for p in paths:
        with Image.open(p) as im:
            dims.append((im.width, im.height))

    n = len(paths)
    catalog, pages_obj = 1, 2
    page_ids = [3 + 3 * i for i in range(n)]
    total = 3 + 3 * n
    offsets = [0] * total

    with open(out_path, "wb") as f:
        def write(data) -> None:
            f.write(data if isinstance(data, bytes) else data.encode("latin-1"))

        def begin(num: int) -> None:
            offsets[num] = f.tell()
            write(f"{num} 0 obj\n")

        write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        begin(catalog)
        write(f"<< /Type /Catalog /Pages {pages_obj} 0 R >>\nendobj\n")
        kids = " ".join(f"{pid} 0 R" for pid in page_ids)
        begin(pages_obj)
        write(f"<< /Type /Pages /Count {n} /Kids [{kids}] >>\nendobj\n")

        for i, (path, (w, h)) in enumerate(zip(paths, dims)):
            pid, cid, iid = page_ids[i], page_ids[i] + 1, page_ids[i] + 2
            wpt = round(w * 72.0 / dpi, 2)
            hpt = round(h * 72.0 / dpi, 2)
            begin(pid)
            write(
                f"<< /Type /Page /Parent {pages_obj} 0 R /MediaBox [0 0 {wpt} {hpt}] "
                f"/Resources << /XObject << /Im0 {iid} 0 R >> >> /Contents {cid} 0 R >>\nendobj\n"
            )
            content = f"q {wpt} 0 0 {hpt} 0 0 cm /Im0 Do Q\n".encode("latin-1")
            begin(cid)
            write(f"<< /Length {len(content)} >>\nstream\n")
            write(content)
            write("endstream\nendobj\n")
            size = path.stat().st_size
            begin(iid)
            write(
                f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
                f"/Length {size} >>\nstream\n"
            )
            with open(path, "rb") as src:
                shutil.copyfileobj(src, f, 1 << 16)
            write("\nendstream\nendobj\n")

        xref_at = f.tell()
        write(f"xref\n0 {total}\n0000000000 65535 f \n")
        for num in range(1, total):
            write(f"{offsets[num]:010d} 00000 n \n")
        write(
            f"trailer\n<< /Size {total} /Root {catalog} 0 R >>\n"
            f"startxref\n{xref_at}\n%%EOF\n"
        )
    return out_path
