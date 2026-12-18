"""Generic chapter fetcher.

Turn any chapter URL into an ordered list of page-image URLs, without knowing the site.

How it works, in order:
  1. download the page HTML
  2. collect every image candidate: src, data-src, data-lazy-src, data-original,
     srcset (largest entry), <source> tags, and images hidden inside <noscript>
  3. keep the group of images that sit inside one "reader" container when the page
     has one (class/id containing reader/chapter/page/viewer/reading...)
  4. drop logos, icons, banners and ad slots by URL and by declared size
  5. if the page has almost no images, look for the real reader page it links to
     and try once more
  6. fall back to regex over the raw HTML for JSON arrays of image URLs

Site specific hints live in mab/sites.py and are only used as a last resort.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
import logging
from typing import Iterable
from urllib.parse import quote, urljoin, urlparse

import requests

log = logging.getLogger(__name__)
from bs4 import BeautifulSoup

IMG_ATTRS = [
    "src",
    "data-src",
    "data-lazy-src",
    "data-original",
    "data-url",
    "data-image",
    "data-echo",
    "data-lazysrc",
    "data-pagespeed-lazy-src",
]
SRCSET_ATTRS = ["srcset", "data-srcset", "data-lazy-srcset"]

BAD_URL_TOKENS = (
    "logo", "icon", "avatar", "banner", "sprite", "favicon", "emoji", "/ads/", "/ad/",
    "adsense", "doubleclick", "googlesyndication", "adservice", "pixel", "placeholder",
    "spacer", "1x1", "promo", "sponsor", "header", "footer", "social", "button",
    "loading.gif", "loader", "no-image", "noimage", "blank.gif", "donate", "patreon",
    "cover", "thumbnail", "thumb", "poster", "/covers/",
)
GOOD_URL_TOKENS = (
    "chapter", "/ch", "page", "upload", "storage", "cdn", "/read/", "pages", "manga",
    "webtoon", "comic", "/img/", "/images/", "/media/", "wp-content/uploads",
)
READER_HINT = re.compile(
    r"(reader|chapter|reading|viewer|page-?image|comic|manga|webtoon|scroll|content|image)", re.I
)
CHAPTER_HREF = re.compile(
    r"(chapter|chap|ch[-_. ]?\d|/ch/|episode|ep[-_. ]?\d|/read/)", re.I
)
NUM_IN_TEXT = re.compile(r"(?:chapter|chap|ch|episode|ep)\s*[-_.#]?\s*0*(\d+(?:\.\d+)?)", re.I)

IMG_EXT = re.compile(r"\.(?:jpe?g|png|webp|gif|avif|bmp)(?:\?|#|$)", re.I)


@dataclass
class Candidate:
    url: str
    order: int
    in_reader: bool = False
    declared_small: bool = False
    from_json: bool = False


@dataclass
class Chapter:
    url: str
    title: str
    image_urls: list[str]
    site: str = ""
    notes: list[str] = field(default_factory=list)


class FetchError(RuntimeError):
    pass


# --------------------------------------------------------------------------- http


BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


def make_session(cfg) -> requests.Session:
    """A session that looks like a browser, not like a bot.

    Cloudflare answers a bare client with 403 and a browser-shaped one with the
    page, and it does it by fingerprint: the user agent alone is not enough, so
    the client hints, the fetch metadata and a real accept-encoding go with it,
    and the cookie jar is kept across the chapter request and the image requests.
    """
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": cfg.user_agent or BROWSER_UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "sec-ch-ua": '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"Windows"',
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Upgrade-Insecure-Requests": "1",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
            "Referer": "https://www.google.com/",
        }
    )
    if cfg.proxy:
        s.proxies.update({"http": cfg.proxy, "https": cfg.proxy})
    return s


# Some sites only show a chapter to a signed-in reader. Their session comes from
# the environment, never from the repository: host fragment -> variable name.
SITE_COOKIE_ENV = {
    "manhuatop.org": "MANHUATOP_COOKIE",
}


def _cookie_env_for(url: str) -> tuple[str | None, str]:
    host = urlparse(url).netloc.lower()
    for fragment, var in SITE_COOKIE_ENV.items():
        if host.endswith(fragment):
            return var, (os.environ.get(var) or "").strip()
    return None, ""


def _apply_site_cookies(session: requests.Session, url: str) -> str:
    """Put the configured session on the session; return the variable name used."""
    var, raw = _cookie_env_for(url)
    if not var or not raw:
        return ""
    host = urlparse(url).netloc
    for part in raw.split(";"):
        name, _, value = part.strip().partition("=")
        if name and value:
            session.cookies.set(name.strip(), value.strip(), domain=host)
    log.info("%s: using the session from %s (%d cookie(s))", host, var, len(session.cookies))
    return var


def _login_wall(url: str, final_url: str, html: str) -> bool:
    """True when the site answered with its sign-in page instead of the chapter."""
    if "/login" in urlparse(final_url).path.lower():
        return True
    low = html.lower()
    if 'name="password"' not in low and "returnTo=" not in final_url:
        return False
    # Plenty of readers carry a sign-in form in the header of every page,
    # chapter pages included. A page that also carries the chapter images
    # is the chapter, whatever its header holds.
    if len(_images_in_text(html.replace("\\/", "/"))) >= 3:
        return False
    # a series page carries few images but links its chapters; that is the
    # series page, not a wall, whatever sign-in form its header holds
    if re.search(r"/read/[^\"']+/ch\d+-\d+", html) or "/chapter-" in html:
        return False
    return True


def get_html(url: str, cfg, session: requests.Session | None = None, tries: int = 2) -> str:
    s = session or make_session(cfg)
    _apply_site_cookies(s, url)
    # a session that has not visited the site yet looks new to a bot check: the
    # home page first, which sets the clearance cookie, then the page asked for
    _host = urlparse(url).netloc
    if not getattr(s, "_warmed", None):
        s._warmed = set()
    if _host not in s._warmed:
        s._warmed.add(_host)
        try:
            s.get(f"{urlparse(url).scheme}://{_host}/", timeout=cfg.request_timeout,
                  allow_redirects=True,
                  headers={"Sec-Fetch-Site": "none", "Referer": ""})
            log.info("warmed the session on %s (%d cookie(s))", _host, len(s.cookies))
        except requests.RequestException:
            pass
    last = None
    for attempt in range(tries):
        try:
            r = s.get(url, timeout=cfg.request_timeout, allow_redirects=True,
                      headers={"Referer": f"{urlparse(url).scheme}://{_host}/",
                               "Sec-Fetch-Site": "same-origin"})
            if r.status_code == 200 and r.text:
                r.encoding = r.apparent_encoding or r.encoding
                if _login_wall(url, r.url, r.text):
                    # The wall may be aimed at this host's address, not at every
                    # reader: the same page opens fine from elsewhere. Do not
                    # give up here; fall through to the proxies below, which
                    # fetch from their own addresses.
                    var, raw = _cookie_env_for(url)
                    if not var:
                        last = FetchError(
                            f"{urlparse(url).netloc} answered with its sign-in page; this site "
                            "needs a logged-in session to show a chapter."
                        )
                    elif not raw:
                        last = FetchError(
                            f"{urlparse(url).netloc} answered with its sign-in page. Set {var} "
                            "to a logged-in session cookie for this site."
                        )
                    else:
                        last = FetchError(
                            f"{urlparse(url).netloc} answered with its sign-in page even with {var} "
                            "set, so that session is not signed in any more."
                        )
                    log.warning("%s", last)
                    break
                return r.text
            last = FetchError(f"HTTP {r.status_code} from {urlparse(url).netloc}")
            if r.status_code in (403, 429, 503) and attempt + 1 < tries:
                # many CDNs answer a bare bot with 403 and a phone UA with the page
                s.headers["User-Agent"] = (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36"
                )
                continue
            if r.status_code in (403, 429):
                last = FetchError(
                    f"{urlparse(url).netloc} refused the request (HTTP {r.status_code}). "
                    "The site is blocking this server's IP address (often Cloudflare), "
                    "not the bot's code."
                )
            break
        except requests.RequestException as exc:
            last = FetchError(f"could not reach {urlparse(url).netloc}: {exc}")
    # The site can refuse this host outright while the pages themselves are fine:
    # a reader proxy fetches the page from its own address and hands back the
    # text, which still carries every image URL. The images are then fetched
    # straight from their CDN, which was never blocked.
    proxied = _via_reader(url, cfg)
    if proxied:
        if _login_wall(url, url, proxied):
            # walled for the reader as well; the byte proxy below is another
            # address again, so keep going instead of giving up here
            var, raw = _cookie_env_for(url)
            if not var:
                last = FetchError(
                    f"{urlparse(url).netloc} shows a sign-in page to the reader too; "
                    "this site needs a logged-in session to show a chapter."
                )
            else:
                last = FetchError(
                    f"{urlparse(url).netloc} shows a sign-in page to the reader too"
                    + (" even with " + var + " set." if raw else f"; set {var}.")
                )
            log.warning("%s", last)
        else:
            log.info("fetched %s through a reader proxy after the direct request was refused",
                     urlparse(url).netloc)
            return proxied
    # The reader can be rate-limited or walled too; a byte proxy hands back the
    # page's own HTML from yet another address.
    proxied = _html_via_proxy(url, cfg)
    if proxied and not _login_wall(url, url, proxied):
        log.info("fetched %s through a byte proxy after the direct request was refused",
                 urlparse(url).netloc)
        return proxied
    raise last or FetchError(f"could not fetch {url}")


def _via_reader(url: str, cfg) -> str:
    """The page as text, fetched by a reader service instead of from this host."""
    for base in ("https://r.jina.ai/",):
        try:
            r = requests.get(base + url, timeout=max(30, cfg.request_timeout),
                             headers={"User-Agent": BROWSER_UA, "Accept": "text/plain"})
            body = r.text or ""
            log.info("reader proxy %s: HTTP %s, %d chars, %d image url(s) in it",
                     base, r.status_code, len(body), len(_images_in_text(body)))
            if r.status_code == 200 and len(body) > 500:
                return body
        except requests.RequestException as exc:
            log.warning("reader proxy %s failed: %s", base, exc)
    return ""


def _html_via_proxy(url: str, cfg) -> str:
    """The page's own HTML, fetched by a byte proxy when the host refuses us."""
    for name, template in (
        ("allorigins", "https://api.allorigins.win/raw?url={q}"),
        ("codetabs", "https://api.codetabs.com/v1/proxy?quest={q}"),
    ):
        try:
            r = requests.get(template.format(q=quote(url, safe="")),
                             timeout=max(30, cfg.request_timeout), headers={"User-Agent": BROWSER_UA})
            body = r.text or ""
            log.info("%s proxy for the page: HTTP %s, %d chars", name, r.status_code, len(body))
            if r.status_code == 200 and len(body) > 500:
                return body
        except requests.RequestException as exc:
            log.warning("%s proxy for the page failed: %s", name, exc)
    return ""


# anything that looks like a chapter image, wherever the text came from
_TEXT_IMAGE = re.compile(r"https?://[^\s\"'<>()\[\]]+?\.(?:jpe?g|png|webp)(?:\?[^\s\"'<>()\[\]]*)?", re.I)
_TEXT_JUNK = re.compile(r"logo|avatar|favicon|banner|sprite|icon|placeholder|/ads?/|-cover-|rolia-end|makima", re.I)


def _images_in_text(text: str) -> list[str]:
    """Every image URL in a page read as text, in the order it appears."""
    found: list[str] = []
    for m in _TEXT_IMAGE.finditer(text):
        u = m.group(0)
        if _TEXT_JUNK.search(u):
            continue
        if u not in found:
            found.append(u)
    return found


# ------------------------------------------------------------------- extraction


def _best_from_srcset(value: str) -> str | None:
    """srcset="a.jpg 480w, b.jpg 1200w" -> the widest entry."""
    best, best_w = None, -1.0
    for part in value.split(","):
        bits = part.strip().split()
        if not bits:
            continue
        url = bits[0]
        w = 0.0
        if len(bits) > 1:
            m = re.match(r"([\d.]+)([wx])", bits[1])
            if m:
                w = float(m.group(1)) * (1000 if m.group(2) == "x" else 1)
        if w > best_w:
            best, best_w = url, w
    return best


def _is_small_by_attrs(tag) -> bool:
    try:
        w = int(str(tag.get("width", "")).rstrip("px") or 0)
        h = int(str(tag.get("height", "")).rstrip("px") or 0)
    except ValueError:
        return False
    return (0 < w <= 160) or (0 < h <= 160)


def _score_url(url: str) -> int:
    low = url.lower()
    score = 0
    for token in BAD_URL_TOKENS:
        if token in low:
            score -= 4
    for token in GOOD_URL_TOKENS:
        if token in low:
            score += 2
    if not IMG_EXT.search(low) and "format=" not in low:
        score -= 1
    return score


def _reader_container(tag):
    node = tag
    for _ in range(8):
        node = node.parent
        if node is None:
            return None
        ident = " ".join(
            [
                " ".join(node.get("class") or []),
                node.get("id") or "",
                node.name or "",
            ]
        )
        if READER_HINT.search(ident):
            return node
    return None


def collect_candidates(html: str, base_url: str) -> list[Candidate]:
    soup = BeautifulSoup(html, "lxml")
    out: list[Candidate] = []
    order = 0

    def push(raw: str | None, tag=None, from_json=False):
        nonlocal order
        if not raw:
            return
        raw = raw.strip()
        if not raw or raw.startswith("data:") or raw.startswith("blob:"):
            return
        if raw.startswith("//"):
            raw = "https:" + raw
        url = urljoin(base_url, raw)
        if not url.startswith("http"):
            return
        order += 1
        out.append(
            Candidate(
                url=url,
                order=order,
                in_reader=_reader_container(tag) is not None if tag is not None else False,
                declared_small=_is_small_by_attrs(tag) if tag is not None else False,
                from_json=from_json,
            )
        )

    for tag in soup.find_all(["img", "source", "a"]):
        for attr in IMG_ATTRS:
            push(tag.get(attr), tag)
        for attr in SRCSET_ATTRS:
            push(_best_from_srcset(tag.get(attr) or ""), tag)

    # images that a lazy-loader left inside <noscript>
    for ns in soup.find_all("noscript"):
        inner = BeautifulSoup(ns.decode_contents(), "lxml")
        for tag in inner.find_all(["img", "source"]):
            for attr in IMG_ATTRS:
                push(tag.get(attr), tag)

    # JSON blobs: "images": ["...jpg", ...] or "pages":[{...}]
    for m in re.finditer(r'"(?:images?|pages?|pictures?|urls?)"\s*:\s*\[([^\]]{10,20000})\]', html):
        for sm in re.finditer(r'["\'](https?://[^"\']+?\.(?:jpe?g|png|webp|avif))["\']', m.group(1), re.I):
            push(sm.group(1), None, from_json=True)

    return out


def pick_pages(cands: Iterable[Candidate]) -> list[str]:
    """Choose the ordered page images from all candidates."""
    def blocked(url: str) -> bool:
        low = url.lower()
        # a bad token always wins: "asuracomic.net/images/logo.webp" contains "comic"
        return any(t in low for t in BAD_URL_TOKENS)

    cands = [c for c in cands if not c.declared_small and not blocked(c.url) and _score_url(c.url) >= 0]
    if not cands:
        return []

    reader = [c for c in cands if c.in_reader]
    pool = reader if len(reader) >= 3 else cands

    # the biggest cluster of images that share a directory is the chapter
    def key(c: Candidate) -> str:
        p = urlparse(c.url)
        return p.netloc + "/".join(p.path.split("/")[:-1])

    groups: dict[str, list[Candidate]] = {}
    for c in pool:
        groups.setdefault(key(c), []).append(c)
    if groups:
        best = max(groups.values(), key=len)
        if len(best) >= 3:
            pool = best

    seen, ordered = set(), []
    for c in sorted(pool, key=lambda c: c.order):
        if c.url in seen:
            continue
        seen.add(c.url)
        ordered.append(c.url)
    return ordered


def find_chapter_links(html: str, base_url: str) -> list[tuple[str, str]]:
    soup = BeautifulSoup(html, "lxml")
    out = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        label = " ".join(a.get_text(" ", strip=True).split())[:80]
        if CHAPTER_HREF.search(href) or CHAPTER_HREF.search(label) or re.search(r"/read/[^/]+/ch\d+-\d+", href):
            out.append((label, urljoin(base_url, href)))
    return out


def _chapter_number(text: str) -> float | None:
    m = NUM_IN_TEXT.search(text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def page_title(html: str) -> str:
    # a reader proxy answers with text, not tags: its first line carries the title
    m = re.search(r"^Title:\s*(.+)$", html or "", re.M)
    if m:
        return m.group(1).strip()
    soup = BeautifulSoup(html, "lxml")
    for tag, attr in (("meta", "og:title"), ("meta", "twitter:title")):
        m = soup.find(tag, attrs={"property": attr}) or soup.find(tag, attrs={"name": attr})
        if m and m.get("content"):
            return m["content"].strip()
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    return ""


# --------------------------------------------------------------------- public


def fetch_chapter(url: str, cfg) -> Chapter:
    session = make_session(cfg)
    notes: list[str] = []

    # Some sites keep the pages behind a sign-in but leave their image host open
    # and predictable. Ask the host itself and never touch the HTML.
    from .sites import probe_pages

    probed = probe_pages(url, cfg, session)
    if len(probed) >= 3:
        notes.append("read the page list straight from the image host")
        title = urlparse(url).path.strip("/").split("/")[-2].replace("-", " ").title()
        log.info("page %s: %d image(s) read from the image host, no page fetched",
                 url, len(probed))
        return Chapter(url=url, title=title, image_urls=probed[: cfg.max_pages],
                       site=urlparse(url).netloc, notes=notes)

    html = get_html(url, cfg, session)
    title = page_title(html)

    urls = pick_pages(collect_candidates(html, url))
    log.info("page %s: %d chars of html, %d image url(s) in the markup", url, len(html), len(urls))

    if len(urls) < 3:
        # Many readers keep the page list in a script, as escaped JSON, so there is
        # no <img> tag to find. Unescape it and read the urls out of the text.
        loose = _images_in_text(html.replace("\\/", "/"))
        if len(loose) >= 3:
            urls = loose
            notes.append("read the page list out of the page script")

    if len(urls) < 3:
        # maybe this is a series page, or the reader is one click away
        for label, href in find_chapter_links(html, url)[:6]:
            if href.rstrip("/") == url.rstrip("/"):
                continue
            try:
                html2 = get_html(href, cfg, session)
            except FetchError:
                continue
            urls2 = pick_pages(collect_candidates(html2, href))
            if len(urls2) >= 3:
                notes.append(f"chapter page found one click away: {href}")
                url, title, urls = href, page_title(html2) or title, urls2
                break

    if len(urls) < 3:
        from .sites import site_fallback

        urls = site_fallback(url, html, cfg, session)
        if urls:
            notes.append("used a site specific hint to find the pages")

    if len(urls) < 3:
        # A challenge page answers 200 and holds no images, so a request that
        # "succeeded" is not proof the page was read. Ask the reader proxy for
        # the same URL and parse its text instead.
        text = _via_reader(url, cfg)
        if text:
            from .sites import site_fallback

            urls = site_fallback(url, text, cfg, session)
            if not urls:
                # No hint for this host: read the images straight out of the text.
                urls = _images_in_text(text)
            if urls:
                notes.append("the page came through a reader proxy, not from the site")

    if len(urls) < 3:
        # The reader may hand back its own error page; the page's own HTML through
        # a byte proxy still carries the real markup.
        proxied = _html_via_proxy(url, cfg)
        if proxied:
            urls2 = pick_pages(collect_candidates(proxied, url))
            if len(urls2) >= 3:
                urls = urls2
                notes.append("the page came through a byte proxy, not from the site")

    if len(urls) < 3:
        raise FetchError(
            "could not find page images on that link. Send the reader page itself "
            "(the page where the chapter is displayed), or send the images to the bot."
        )

    return Chapter(url=url, title=title, image_urls=urls[: cfg.max_pages], site=urlparse(url).netloc, notes=notes)


def resolve_input(text: str, cfg) -> str:
    """Turn what the user typed into a chapter URL.

    Accepts a chapter URL, a series URL plus a number, or just a number (which uses
    DEFAULT_SERIES_URL).
    """
    text = text.strip()
    m = re.search(r"https?://\S+", text)
    number = _chapter_number(text)
    if not m and text.replace(".", "").isdigit():
        number = float(text)

    if m:
        url = m.group(0).rstrip(").,")
        if number is None:
            # a bare chapter link: trust it
            return url
        # a series link plus a number in the same message
        try:
            html = get_html(url, cfg)
        except FetchError:
            return url
        links = find_chapter_links(html, url)
        for label, href in links:
            if _chapter_number(label) == number or _chapter_number(href) == number:
                return href
        return url

    if number is None:
        raise FetchError("send a chapter link, or a chapter number, or the images themselves")

    series = cfg.default_series_url.strip()
    if not series:
        raise FetchError(
            "no DEFAULT_SERIES_URL is set, so a bare chapter number has nothing to point at. "
            "Send the full chapter link instead."
        )
    html = get_html(series, cfg)
    links = find_chapter_links(html, series)
    for label, href in links:
        if _chapter_number(label) == number or _chapter_number(href) == number:
            return href
    # Some series pages (manhuatop.org) only link the first and latest
    # chapter in the HTML and load the rest with script. The chapter URL
    # pattern is still visible in those two links, so swap the number in
    # one of them instead of giving up.
    for _label, href in links:
        # roliascan.com links look like /read/<slug>/ch1-6402/: the trailing
        # id grows with the chapter, so swap both numbers together. Guessing
        # /chapter-N/ under the series path lands on a different series there.
        m_id = re.search(r"(ch)(\d+)-(\d+)", href, re.I)
        if m_id:
            base_ch, base_id = int(m_id.group(2)), int(m_id.group(3))
            guess = (href[: m_id.start()] + m_id.group(1) + f"{number:g}-"
                     + str(base_id + int(number) - base_ch) + href[m_id.end():])
            log.info("chapter %g not linked from %s; trying %s", number, series, guess)
            return guess
        m = re.search(r"(chapter[-_/]?)\d+(?:\.\d+)?", href, re.I)
        if m:
            guess = href[: m.start()] + m.group(1) + f"{number:g}" + href[m.end():]
            log.info("chapter %g not linked from %s; trying %s", number, series, guess)
            return guess
    # The series page often carries only a link or two (wall, lazy load, script),
    # but any chapter's reader page carries the series' whole chapter list. Read it
    # there before guessing anything: a guessed path lands on a different series.
    seed = next((h for _l, h in links if re.search(r"/read/[^/]+/ch\d+-\d+", h, re.I)), None)
    if seed:
        try:
            seed_html = get_html(seed, cfg)
        except FetchError:
            seed_html = ""
        best = None
        for m in re.finditer(r"/read/[^/]+/ch(\d+)-(\d+)/?", seed_html or ""):
            if float(m.group(1)) == number:
                best = urljoin(seed, m.group(0))
                break
        if best:
            log.info("chapter %g resolved from the reader chapter list: %s", number, best)
            return best
    # Never fall back to a built path like <series>/chapter-N/: on roliascan.com
    # that path redirects to a different series entirely and the run translates
    # the wrong manhwa. If the chapter cannot be resolved from a real link, stop.
    raise FetchError(
        f"chapter {number:g} is not linked from {series} and could not be found in "
        "that series' reader chapter list. Send the chapter link itself."
    )

