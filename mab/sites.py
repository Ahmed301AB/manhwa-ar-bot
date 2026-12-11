"""Site specific hints, used only when the generic extractor finds nothing.

Each entry maps a host (or host fragment) to a function that returns page image
URLs. Add a new site by adding a key here; nothing else in the pipeline changes.
"""
from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

# toongod.one (and its mirror domains) keeps pages on a separate image CDN:
#   https://ozstat.<something>/<shard>/storage/chapters/<series>_<chapter>__v-.../0001.jpg
# The shard changes per image, so the HTML must be read; there is no URL formula.
TOONGOD_CDN = re.compile(
    r"https?://[a-z0-9.-]*minamoz[a-z0-9.-]*/[^\"'\s]+?\.(?:jpe?g|png|webp)", re.I
)


def _toongod(url: str, html: str, cfg, session) -> list[str]:
    found = []
    for m in TOONGOD_CDN.finditer(html):
        u = m.group(0)
        if u not in found:
            found.append(u)
    return found


HINTS = {
    "toongod": _toongod,
    "minamoz": _toongod,
}


def site_fallback(url: str, html: str, cfg, session) -> list[str]:
    low = url.lower()
    for key, fn in HINTS.items():
        if key in low:
            try:
                return fn(url, html, cfg, session)
            except Exception:
                return []
    return []


# manhuatop.org hides its chapter pages behind a sign-in, but its image host does
# not: it answers any client, and the keys are deterministic. So the page list is
# read by asking the image host for img 1, 2, 3 ... until one is missing.
MANHUATOP_CDN = "https://s3.manhuatop.org/manga_{series}/v2/chapter-{n}/ch-{n}-img-{k}.webp"
MANHUATOP_PROBE_CAP = 60

# host + slug -> series hash, for the case where no page can be read at all.
# Filled in once from a browser; the chapter pages carry the same hash.
MANHUATOP_SERIES = {
    ("manhuatop.org", "rust"): "cd4744f0169aeeb267e385799b8ae79e",
}

_MANHUATOP_URL = re.compile(r"manhuatop\.org/manhua/([^/]+)/chapter-([0-9]+(?:\.[0-9]+)?)", re.I)
_SERIES_HASH = re.compile(r"manga_([0-9a-f]{16,})", re.I)


def _count_cache_path(cfg, key: str):
    from pathlib import Path

    base = Path(getattr(cfg, "workdir", "/tmp/manhwa-bot")) / "pagecount"
    base.mkdir(parents=True, exist_ok=True)
    return base / (key + ".json")


def manhuatop_pages(url: str, html: str, cfg, session) -> list[str]:
    """The image urls of this chapter, read straight off the image host.

    The host refuses an address that asks too much, so this asks as little as it
    can: HEAD only, stop at the first miss, one keep-alive session, and the count
    it learned last time is remembered per chapter, so a second run of the same
    chapter costs one request instead of thirty.
    """
    import json

    m = _MANHUATOP_URL.search(url)
    if not m:
        return []
    slug, number = m.group(1).lower(), m.group(2)
    series = ""
    if html:
        found = _SERIES_HASH.search(html)
        if found:
            series = found.group(1).lower()
    if not series:
        series = MANHUATOP_SERIES.get(("manhuatop.org", slug), "")
    if not series:
        return []

    def build(count: int) -> list[str]:
        return [MANHUATOP_CDN.format(series=series, n=number, k=k) for k in range(1, count + 1)]

    key = f"manhuatop_{slug}_{number}"
    cached = 0
    try:
        path = _count_cache_path(cfg, key)
        if path.exists():
            cached = int(json.loads(path.read_text()).get("count") or 0)
    except Exception:
        cached = 0

    def one(k: int) -> tuple[bool, bool]:
        """(exists, refused) for image k."""
        u = MANHUATOP_CDN.format(series=series, n=number, k=k)
        try:
            r = session.head(u, timeout=cfg.request_timeout, allow_redirects=True)
            if r.status_code == 200:
                return True, False
            if r.status_code == 404:
                return False, False
            # HEAD refused or not allowed: ask for the first kilobyte instead
            r = session.get(u, timeout=cfg.request_timeout, stream=True,
                            headers={"Range": "bytes=0-1023"})
            try:
                r.content
            finally:
                r.close()
            if r.status_code in (200, 206):
                return True, False
            if r.status_code == 404:
                return False, False
            return False, True
        except Exception:
            return False, True

    if cached:
        ok, refused = one(1)
        if ok:
            log.info("manhuatop: %d page(s) remembered for chapter %s", cached, number)
            return build(cached)
        if refused:
            return []

    urls: list[str] = []
    for k in range(1, MANHUATOP_PROBE_CAP + 1):
        ok, refused = one(k)
        if refused:
            log.info("manhuatop: the image host refused the probe at img-%d", k)
            return urls if len(urls) >= 3 else []
        if not ok:
            break
        urls.append(MANHUATOP_CDN.format(series=series, n=number, k=k))
    if len(urls) >= 3:
        try:
            _count_cache_path(cfg, key).write_text(json.dumps({"count": len(urls), "series": series}))
        except Exception:
            pass
        log.info("manhuatop: %d page(s) found for chapter %s", len(urls), number)
    return urls


PROBES = {
    "manhuatop.org": manhuatop_pages,
}


def probe_pages(url: str, cfg, session) -> list[str]:
    """A site whose image host can be asked directly, without reading its pages."""
    low = url.lower()
    for key, fn in PROBES.items():
        if key in low:
            try:
                return fn(url, "", cfg, session)
            except Exception as exc:  # noqa: BLE001 - a probe that breaks must say so
                log.warning("%s probe failed: %s: %s", key, type(exc).__name__, exc)
                return []
    return []
