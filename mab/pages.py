"""Download page images and throw away the ones that are not chapter pages."""
from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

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


# Raw-bytes proxies, tried in this order when the image host refuses us directly.
# Each one is attempted once; the first that hands back real image bytes wins.
IMAGE_PROXIES = (
    ("allorigins", "https://api.allorigins.win/raw?url={q}"),
    ("codetabs", "https://api.codetabs.com/v1/proxy?quest={q}"),
    ("corsproxy", "https://corsproxy.io/?{q}"),
)


def _decode(content: bytes) -> Image.Image | None:
    """Return the image in these bytes, or None when they are not an image."""
    try:
        im = Image.open(io.BytesIO(content))
        im.load()
        return im.convert("RGB")
    except Exception:  # noqa: BLE001 - a proxy error page is simply not an image
        return None


def _via_proxy(url: str, cfg) -> Image.Image:
    """Fetch the same bytes through a proxy that returns the file itself."""
    q = quote(url, safe="")
    session = make_session(cfg)
    last = None
    for name, template in IMAGE_PROXIES:
        try:
            r = session.get(template.format(q=q), timeout=cfg.request_timeout)
            im = _decode(r.content) if r.status_code == 200 and r.content else None
            if im is not None:
                log.info("page image came through the %s proxy (%d bytes)", name, len(r.content))
                return im
            last = f"{name}: HTTP {r.status_code}, {len(r.content or b'')} bytes, not an image"
        except Exception as exc:  # noqa: BLE001 - keep trying the other proxies
            last = f"{name}: {exc}"
        log.info("page image proxy failed - %s", last)
    raise FetchError(f"every image proxy failed: {last}")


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
            im = _decode(r.content)
            if im is None:
                last = FetchError(f"not an image for {url}")
                continue
            return im
        except Exception as exc:  # noqa: BLE001 - any network or decode problem is retried
            last = exc
    log.info("direct page image failed (%s); trying the byte proxies", last)
    try:
        return _via_proxy(url, cfg)
    except FetchError as exc:
        raise FetchError(f"could not download page image: {exc}")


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
