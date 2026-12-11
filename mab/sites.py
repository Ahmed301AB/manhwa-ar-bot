"""Site specific hints, used only when the generic extractor finds nothing.

Each entry maps a host (or host fragment) to a function that returns page image
URLs. Add a new site by adding a key here; nothing else in the pipeline changes.
"""
from __future__ import annotations

import re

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


def manhuatop_pages(url: str, html: str, cfg, session) -> list[str]:
    """The image urls of this chapter, read straight off the image host."""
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

    urls: list[str] = []
    misses = 0
    for k in range(1, MANHUATOP_PROBE_CAP + 1):
        u = MANHUATOP_CDN.format(series=series, n=number, k=k)
        try:
            r = session.head(u, timeout=cfg.request_timeout, allow_redirects=True)
            if r.status_code == 405 or r.status_code == 403:
                r = session.get(u, timeout=cfg.request_timeout, headers={"Range": "bytes=0-0"})
        except Exception:
            break
        if r.status_code != 200:
            misses += 1
            if misses >= 2:
                break
            continue
        misses = 0
        urls.append(u)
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
            except Exception:
                return []
    return []
