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
