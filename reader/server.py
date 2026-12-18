#!/usr/bin/env python3
"""The reader: a whole webtoon chapter, translated page by page, for a phone.

The chapter pipeline in ``mab/`` letters a chapter into a PDF in one batch. This
serves the same work as a web reader, and it walks the chapter the same way: it
letters every page first, showing how far along it is, and only then hands over
a finished chapter that scrolls with no waiting.

It reuses the pipeline rather than copying it:

* ``mab.fetch`` resolves a chapter URL to its page image URLs.
* ``mab.pages.download_one`` fetches a page image.
* ``mab.pipeline._render_page`` is the pipeline's own per-page step: OCR, one
  batched translation, draw the Arabic, verify. ``PAGE_FAST=1`` keeps it to a
  single OCR pass and a single translation per page, which is the speed setting
  the reader needs. Every improvement to those functions lands here unchanged.

Run it:

    python -m reader.server --port 8080

Environment:
    READER_CACHE   where translated pages are cached (default /data/mab-reader)
    READER_WORKERS pages lettered at once (default 2)
    PAGE_FAST      defaults to 1 here; the reader is a latency product
    GEMINI_API_KEY / GROQ_API_KEY / TRANSLATE_*   the pipeline's own config
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

# One OCR pass and one batch translation per page: the reader's whole point.
os.environ.setdefault("PAGE_FAST", "1")

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402

from mab import fetch, pages, pipeline  # noqa: E402
from mab.config import Config  # noqa: E402
from mab.translate import Translator  # noqa: E402

log = logging.getLogger("reader")

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("READER_CACHE", "/data/mab-reader"))
PAGES_DIR = CACHE / "pages"
CHAP_DIR = CACHE / "chapters"
for d in (PAGES_DIR, CHAP_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Bump when the drawing or translation changes in a way that must invalidate
# every cached page.
CACHE_VERSION = os.environ.get("READER_CACHE_VERSION", "1")

CFG = Config.load()
TRANSLATOR = Translator(CFG)

app = FastAPI(title="mab reader", docs_url=None, redoc_url=None)

_chapters: dict[str, dict] = {}
_chapters_lock = threading.Lock()
_seq_lock = threading.Lock()
_seq = 0
_inflight: dict[str, threading.Event] = {}
_inflight_lock = threading.Lock()
# Drawing is the CPU-heavy half and OCR is single-threaded per page, so two
# pages in flight keeps the machine busy without starving the phone's request.
_render_slots = threading.Semaphore(int(os.environ.get("READER_WORKERS", "2")))
# The site lookup has to end one way or another: the pipeline's fetch tries the
# page, a reader proxy and two image proxies in turn, which on a site it cannot
# read is a minute of nothing. A reader that spins forever reads as broken.
_fetch_pool = cf.ThreadPoolExecutor(max_workers=4)
CHAPTER_TIMEOUT = float(os.environ.get("READER_CHAPTER_TIMEOUT", "25"))

# One background walk per chapter: the whole chapter is lettered up front, so
# the reader never waits page by page.
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _bounded(fn, seconds: float, what: str):
    future = _fetch_pool.submit(fn)
    try:
        return future.result(timeout=seconds)
    except cf.TimeoutError:
        future.cancel()
        raise HTTPException(
            504, f"{what} took longer than {int(seconds)}s; the site did not answer"
        ) from None


def _slug_title(url: str, raw: str) -> str:
    """A short human title: the series and the chapter, out of the URL.

    The site's own title is a page-title string ("[Manga]: Manga Rust Read
    pages: 21"), which is not what a reader wants above the page.
    """
    # mgeko: /reader/en/rust-chapter-51-eng-li/   roliascan: /read/blade-of-retribution/ch51-6402/
    m = re.search(r"/(?:reader/[a-z]{2}/)?([a-z0-9-]+?)-chapter-([0-9]+(?:\.[0-9]+)?)", url, re.I)
    if m:
        series = m.group(1).replace("-", " ").strip().title()
        return f"{series} - الفصل {m.group(2)}"
    m = re.search(r"/read/([a-z0-9-]+)/ch([0-9]+(?:\.[0-9]+)?)", url, re.I)
    if m:
        series = m.group(1).replace("-", " ").strip().title()
        return f"{series} - الفصل {m.group(2)}"
    t = re.sub(r"^\[[^\]]*\]\s*:?\s*", "", (raw or "").strip())
    t = re.sub(r"\s*Read pages:.*$", "", t, flags=re.I)
    return t or "فصل"


def _chapter_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def get_chapter(url: str) -> dict:
    """The chapter's page list, from memory, then disk, then the site."""
    url = (url or "").strip()
    if not url:
        raise HTTPException(400, "no chapter url")
    cid = _chapter_id(url)
    with _chapters_lock:
        if cid in _chapters:
            return _chapters[cid]
    disk = CHAP_DIR / f"{cid}.json"
    if disk.exists():
        try:
            data = json.loads(disk.read_text("utf-8"))
            if data.get("images"):
                with _chapters_lock:
                    _chapters[cid] = data
                return data
        except Exception:  # noqa: BLE001 - a bad cache file is just a miss
            pass
    resolved = _bounded(lambda: fetch.resolve_input(url, CFG), CHAPTER_TIMEOUT, "reading that link")
    chapter = _bounded(lambda: fetch.fetch_chapter(resolved, CFG), CHAPTER_TIMEOUT, "finding the pages")
    images = list(chapter.image_urls)[: max(1, int(CFG.max_pages))]
    if not images:
        raise HTTPException(502, "this chapter page has no page images")
    global _seq
    with _seq_lock:
        _seq += 1
        seq = _seq
    data = {
        "id": cid,
        "url": chapter.url or resolved,
        "title": _slug_title(chapter.url or resolved, chapter.title),
        "images": images,
        "seq": seq,
        "ts": time.time(),
    }
    disk.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    with _chapters_lock:
        _chapters[cid] = data
    log.info("chapter %s: %s (%d pages)", cid, data["title"], len(images))
    return data


def _page_key(chapter: dict, index: int) -> str:
    raw = f"{chapter['images'][index - 1]}|{CACHE_VERSION}|{CFG.provider}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def _download(chapter: dict, index: int):
    return pages.download_one(chapter["images"][index - 1], CFG, chapter["url"])


def _cached(chapter: dict, index: int):
    key = _page_key(chapter, index)
    out = PAGES_DIR / f"{key}.jpg"
    meta_path = PAGES_DIR / f"{key}.json"
    if out.exists() and meta_path.exists():
        try:
            return out, json.loads(meta_path.read_text("utf-8"))
        except Exception:  # noqa: BLE001
            return None
    return None


def render_page(chapter: dict, index: int) -> tuple[Path, dict]:
    """Letter one page and return the JPEG on disk plus what it cost."""
    if not 1 <= index <= len(chapter["images"]):
        raise HTTPException(404, "no such page")
    hit = _cached(chapter, index)
    if hit:
        return hit
    key = _page_key(chapter, index)
    out = PAGES_DIR / f"{key}.jpg"
    meta_path = PAGES_DIR / f"{key}.json"
    # One render per page even when the phone asks twice (a prefetch and a
    # display): the second caller waits for the first instead of drawing again.
    with _inflight_lock:
        event = _inflight.get(key)
        owner = event is None
        if owner:
            event = threading.Event()
            _inflight[key] = event
    if not owner:
        event.wait(timeout=240)
        hit = _cached(chapter, index)
        if hit:
            return hit
        raise HTTPException(504, "that page is still being drawn")
    try:
        started = time.time()
        img = _download(chapter, index)
        rep = pipeline.Report(provider=CFG.provider)
        stats: dict = {}
        # A page number that is unique per chapter and page: the pipeline keys
        # its "already drawn here" bookkeeping on the page number alone, and a
        # server letters pages out of order and more than once.
        number = int(chapter.get("seq", 1)) * 1000 + index
        calls_before = (getattr(TRANSLATOR, "calls", None) or {}).get("total", 0)
        with _render_slots:
            pieces = pipeline._render_page(img, CFG, TRANSLATOR, rep, number,
                                           None, False, stats)
        calls_made = (getattr(TRANSLATOR, "calls", None) or {}).get("total", 0) - calls_before
        page_img = pieces[0]
        buf = io.BytesIO()
        page_img.convert("RGB").save(buf, "JPEG", quality=88, optimize=False)
        # A page whose balloons all came back in English is not a finished page:
        # it is what a spent model looks like. It is served for this request but
        # not written to the cache, so the next walk letters it again instead of
        # the reader keeping a chapter of English forever.
        blank_translation = rep.blocks > 0 and rep.translated == 0
        if blank_translation:
            log.warning("page %d: %d block(s) and no Arabic - not cached, it will be "
                        "lettered again when the model answers", index, rep.blocks)
            meta = {
                "index": index,
                "seconds": round(time.time() - started, 1),
                "ocr": round(float(stats.get("ocr", 0.0)), 1),
                "draw": round(float(stats.get("draw", 0.0)), 1),
                "blocks": rep.blocks,
                "translated": 0,
                "left_english": len(rep.leftover_english),
                "requests": calls_made,
                "partial": True,
                "size": list(page_img.size),
            }
            return _write_temp(buf.getvalue()), meta
        out.write_bytes(buf.getvalue())
        for piece in pieces[1:]:
            try:
                piece.close()
            except Exception:  # noqa: BLE001
                pass
        meta = {
            "index": index,
            "seconds": round(time.time() - started, 1),
            "ocr": round(float(stats.get("ocr", 0.0)), 1),
            "draw": round(float(stats.get("draw", 0.0)), 1),
            "blocks": rep.blocks,
            "translated": rep.translated,
            "left_english": len(rep.leftover_english),
            "requests": calls_made,
            "size": list(page_img.size),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
        log.info("page %d/%d: %s", index, len(chapter["images"]), meta)
        return out, meta
    finally:
        with _inflight_lock:
            _inflight.pop(key, None)
        event.set()


# --------------------------------------------------------------- the walk
def _job_view(cid: str) -> dict:
    with _jobs_lock:
        job = _jobs.get(cid)
    if job is None:
        return {}
    done = sorted(job["done"])
    total = job["total"]
    seconds = [job["seconds"][i] for i in done if i in job["seconds"]]
    spent = round(sum(seconds), 1)
    avg = round(spent / len(seconds), 1) if seconds else 0.0
    remaining = total - len(done)
    return {
        "state": job["state"],
        "total": total,
        "done": len(done),
        "ready": done,
        "seconds": spent,
        "average": avg,
        "eta": round(avg * remaining, 0) if avg and remaining else 0,
        "error": job.get("error", ""),
        "started": job["started"],
    }


def _render_niced(chapter: dict, index: int):
    """Letter a page at a lower CPU priority than the web server.

    On Linux the nice value is per thread, so a walk thread can yield to the
    request threads: without this, two pages of tesseract and drawing on four
    shared cores starved the server and the progress counter froze while it was
    the one thing the reader was watching.
    """
    try:
        os.nice(int(os.environ.get("READER_NICE", "10")))
    except Exception:  # noqa: BLE001 - a priority we cannot set is not an error
        pass
    return render_page(chapter, index)


def _run_job(cid: str, chapter: dict, todo: list[int]) -> None:
    """Letter the pages this chapter still needs, oldest first."""
    workers = max(1, int(os.environ.get("READER_WORKERS", "2")))
    try:
        with cf.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="walk") as pool:
            futures = {pool.submit(_render_niced, chapter, i): i for i in todo}
            for fut in cf.as_completed(futures):
                i = futures[fut]
                try:
                    _path, meta = fut.result()
                except Exception as exc:  # noqa: BLE001 - one page never stops a chapter
                    log.warning("page %d failed: %s", i, exc)
                    with _jobs_lock:
                        job = _jobs.get(cid)
                        if job is not None:
                            job["failed"] = job.get("failed", 0) + 1
                    continue
                with _jobs_lock:
                    job = _jobs.get(cid)
                    if job is not None:
                        job["done"].add(i)
                        job["seconds"][i] = float(meta.get("seconds") or 0.0)
        with _jobs_lock:
            job = _jobs.get(cid)
            if job is not None:
                job["state"] = "done"
                job["finished"] = time.time()
        view = _job_view(cid)
        log.info("chapter %s walked: %s pages, %ss total, %ss a page",
                 cid, view.get("done"), view.get("seconds"), view.get("average"))
    except Exception as exc:  # noqa: BLE001
        log.exception("chapter %s walk failed", cid)
        with _jobs_lock:
            job = _jobs.get(cid)
            if job is not None:
                job["state"] = "error"
                job["error"] = str(exc)[:200]


def start_job(chapter: dict) -> dict:
    """Start (or resume) lettering this chapter; cached pages are already done."""
    cid = chapter["id"]
    total = len(chapter["images"])
    ready = [i for i in range(1, total + 1) if _cached(chapter, i)]
    with _jobs_lock:
        job = _jobs.get(cid)
        if job is not None and job["state"] == "running":
            return _job_view(cid)
        seconds = {}
        if job is not None:
            seconds = dict(job.get("seconds") or {})
        job = {
            "state": "running",
            "total": total,
            "done": set(ready),
            "seconds": seconds,
            "started": time.time(),
            "error": "",
        }
        _jobs[cid] = job
    todo = [i for i in range(1, total + 1) if i not in set(ready)]
    if todo:
        threading.Thread(target=_run_job, args=(cid, chapter, todo), daemon=True).start()
    else:
        with _jobs_lock:
            _jobs[cid]["state"] = "done"
    log.info("chapter %s: %d of %d pages already lettered, %d to go",
             cid, len(ready), total, len(todo))
    return _job_view(cid)


# ------------------------------------------------------------------ routes
@app.get("/api/health")
def health():
    problems = CFG.check()
    return {
        "ok": True,
        "provider": CFG.provider,
        "chain": getattr(CFG, "chain", []),
        "problems": problems,
        "pages_cached": len(list(PAGES_DIR.glob("*.jpg"))),
        "calls": getattr(TRANSLATOR, "calls", None),
    }


@app.post("/api/calls/reset")
def api_calls_reset():
    """Zero the pipeline's own count of model requests, so a page can be measured."""
    TRANSLATOR.calls = {"total": 0, "ok": 0, "by_model": {}}
    return {"calls": TRANSLATOR.calls}


@app.get("/api/chapter")
def api_chapter(url: str = Query(..., min_length=1)):
    chapter = get_chapter(url)
    ready = [i for i in range(1, len(chapter["images"]) + 1) if _cached(chapter, i)]
    return {
        "id": chapter["id"],
        "title": chapter["title"],
        "count": len(chapter["images"]),
        "ready": len(ready),
    }


@app.post("/api/start")
def api_start(c: str = Query(..., min_length=1)):
    chapter = _chapter_by_id(c)
    return start_job(chapter)


@app.get("/api/progress")
def api_progress(c: str = Query(..., min_length=1)):
    chapter = _chapter_by_id(c)
    view = _job_view(c)
    if not view:
        # a chapter nobody started: report what the cache already holds
        ready = [i for i in range(1, len(chapter["images"]) + 1) if _cached(chapter, i)]
        view = {"state": "idle", "total": len(chapter["images"]), "done": len(ready),
                "ready": ready, "seconds": 0, "average": 0, "eta": 0, "error": ""}
    return view


def _chapter_by_id(cid: str) -> dict:
    with _chapters_lock:
        for ch in _chapters.values():
            if ch["id"] == cid:
                return ch
    disk = CHAP_DIR / f"{cid}.json"
    if not disk.exists():
        raise HTTPException(404, "unknown chapter")
    chapter = json.loads(disk.read_text("utf-8"))
    with _chapters_lock:
        _chapters[cid] = chapter
    return chapter


def _write_temp(data: bytes) -> Path:
    """A page that is not fit to keep: served once, then thrown away."""
    tmp = CACHE / "partial"
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / f"{hashlib.sha1(data).hexdigest()[:16]}.jpg"
    path.write_bytes(data)
    return path


PLACEHOLDER = None


def _placeholder() -> bytes:
    """A grey card that says the page is still coming, drawn once."""
    global PLACEHOLDER
    if PLACEHOLDER is None:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (690, 900), (13, 15, 20))
        d = ImageDraw.Draw(img)
        d.rectangle([40, 40, 650, 860], outline=(35, 42, 56), width=3)
        d.text((300, 440), "...", fill=(139, 149, 168))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=80)
        PLACEHOLDER = buf.getvalue()
    return PLACEHOLDER


@app.get("/api/page")
def api_page(c: str = Query(..., min_length=1), i: int = Query(..., ge=1),
             raw: int = 0):
    chapter = _chapter_by_id(c)
    if not 1 <= i <= len(chapter["images"]):
        raise HTTPException(404, "no such page")
    if raw:
        img = _download(chapter, i)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=85)
        return Response(buf.getvalue(), media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})
    hit = _cached(chapter, i)
    if hit is None:
        # Not lettered yet: keep the walk going and hand back a placeholder the
        # reader replaces on its next poll. Rendering here would hold a request
        # thread for a minute per page.
        with _jobs_lock:
            running = (_jobs.get(chapter["id"]) or {}).get("state") == "running"
        if not running:
            threading.Thread(target=start_job, args=(chapter,), daemon=True).start()
        return Response(_placeholder(), media_type="image/jpeg",
                        status_code=202,
                        headers={"Cache-Control": "no-store", "X-Page-Ready": "0"})
    path, meta = hit
    return FileResponse(
        path, media_type="image/jpeg",
        headers={
            "Cache-Control": "public, max-age=86400",
            "X-Page-Seconds": str(meta["seconds"]),
            "X-Page-Blocks": str(meta["blocks"]),
            "X-Page-Translated": str(meta["translated"]),
            "X-Page-Left": str(meta["left_english"]),
        },
    )


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html", media_type="text/html")


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("mab").setLevel(logging.WARNING)
    problems = CFG.check()
    log.info("provider=%s chain=%s problems=%s", CFG.provider, getattr(CFG, "chain", []), problems)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
