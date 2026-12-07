"""Download page images and throw away the ones that are not chapter pages."""
from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .fetch import FetchError, make_session

log = logging.getLogger(__name__)


@dataclass
class Page:
    index: int
    url: str
    image: Image.Image
    width: int
    height: int


def _download_one(url: str, cfg, referer: str | None) -> Image.Image:
    session = make_session(cfg)
    if referer:
        session.headers["Referer"] = referer
    last = None
    for _ in range(3):
        try:
            r = session.get(url, timeout=cfg.request_timeout)
            if r.status_code != 200 or not r.content:
                last = FetchError(f"HTTP {r.status_code} for {url}")
                continue
            im = Image.open(io.BytesIO(r.content))
            im.load()
            return im.convert("RGB")
        except Exception as exc:  # noqa: BLE001 - any network or decode problem is retried
            last = exc
    raise FetchError(f"could not download page image: {last}")


# one page at a time, for callers that cannot hold a whole chapter in memory
download_one = _download_one


def download_pages(urls: list[str], cfg, referer: str | None = None, workers: int = 4) -> tuple[list[Page], list[str]]:
    """Download in order, keeping the order the page listed them in."""
    results: dict[int, Image.Image] = {}
    errors: list[str] = []

    def job(i_url):
        i, url = i_url
        try:
            results[i] = _download_one(url, cfg, referer)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"page {i + 1}: {exc}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(job, list(enumerate(urls))))

    pages = [Page(i, urls[i], results[i], results[i].width, results[i].height) for i in sorted(results)]
    return pages, errors


def is_ad_strip(page: Page) -> str | None:
    """Return a reason when this image is not a story page."""
    w, h = page.width, page.height
    if w < 250 or h < 200:
        return f"too small ({w}x{h})"
    ratio = h / max(w, 1)
    if ratio < 0.7:
        return f"wide banner, not a page (aspect {ratio:.2f})"
    if w * h < 60_000:
        return f"too few pixels ({w}x{h})"
    return None


def filter_pages(pages: list[Page]) -> tuple[list[Page], list[str]]:
    kept: list[Page] = []
    dropped: list[str] = []
    seen: dict[bytes, int] = {}
    for p in pages:
        reason = is_ad_strip(p)
        if reason:
            dropped.append(f"page {p.index + 1} ({p.url}): {reason}")
            continue
        thumb = p.image.resize((16, 16)).convert("L").tobytes()
        if thumb in seen:
            dropped.append(f"page {p.index + 1} ({p.url}): duplicate of page {seen[thumb] + 1}")
            continue
        seen[thumb] = p.index
        kept.append(p)
    for n, p in enumerate(kept, start=1):
        p.index = n - 1
    return kept, dropped
