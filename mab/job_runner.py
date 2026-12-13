"""Run one chapter job on a big runner, driven by environment variables.

The always-on bot sits on a small free host where a chapter takes ten minutes.
When a bigger free runner is configured, the bot dispatches the chapter there
and this process does the heavy work on a real CPU, then reports into the same
Telegram message: the same progress bar, the same final caption, the same
Arabic error text.
"""
from __future__ import annotations

import html
import logging
import os
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

import requests

from .config import Config
from . import providers
from .pipeline import run
from . import translate

log = logging.getLogger("mab.job_runner")
API = "https://api.telegram.org/bot{token}/{method}"


# The bar must never say the chapter is done before the file is in the reader's
# hands. Lettering stops at 90, assembling and sending has its own step, and the
# completion message replaces the bar only once Telegram has taken the document.
LETTERING_CAP = 90
ASSEMBLY_PCT = 95


def progress_line(pct: int, page: int, total: int, seconds: int) -> str:
    """The line the reader watches while the pages are lettered."""
    return (f"⏳ بترجم الفصل… {pct}%\n{_bar(pct)}\n"
            f"صفحة {page} من {total} — {seconds} ثانية")


def assembly_line() -> str:
    """The step between the last page and the file arriving: say it out loud."""
    return (f"📦 خلصت الترجمة، بجمّع الـPDF وأبعته… {ASSEMBLY_PCT}%\n"
            f"{_bar(ASSEMBLY_PCT)}\n"
            "الرسالة دي هتتغيّر لما الملف يوصل.")


def send_failed_line(exc: BaseException) -> str:
    """The file was built and Telegram refused it: never leave the bar at 100."""
    return ("❌ الفصل خلص بس ماقدرتش أبعته على تليجرام.\n"
            "<code>" + html.escape(str(exc))[:200] + "</code>")


def _bar(pct: int, width: int = 10) -> str:
    """A text progress bar: ten blocks, filled to the percentage."""
    pct = max(0, min(100, int(pct)))
    filled = int(round(width * pct / 100))
    return "\u2593" * filled + "\u2591" * (width - filled)


class Chat:
    """The three Telegram calls a job needs, and nothing else."""

    def __init__(self, token: str, chat_id: int, message_id: int):
        self.token = token
        self.chat_id = chat_id
        self.message_id = message_id
        self.session = requests.Session()

    def _post(self, method: str, timeout: int = 60, **params):
        r = self.session.post(API.format(token=self.token, method=method), json=params, timeout=timeout)
        data = r.json()
        if not data.get("ok"):
            raise RuntimeError(f"telegram {method}: {data.get('description')}")
        return data["result"]

    def say(self, text: str) -> int:
        msg = self._post("sendMessage", chat_id=self.chat_id, text=text, parse_mode="HTML",
                         disable_web_page_preview=True)
        self.message_id = msg["message_id"]
        return self.message_id

    def edit(self, text: str) -> None:
        if not self.message_id:
            self.say(text)
            return
        try:
            self._post("editMessageText", chat_id=self.chat_id, message_id=self.message_id,
                       text=text, parse_mode="HTML", disable_web_page_preview=True)
        except Exception as exc:  # noqa: BLE001 - editing is best effort
            log.warning("edit failed: %s", exc)

    def document(self, path: Path, caption: str) -> None:
        with open(path, "rb") as fh:
            r = self.session.post(
                API.format(token=self.token, method="sendDocument"),
                data={"chat_id": self.chat_id, "caption": caption[:1000]},
                files={"document": (path.name, fh, "application/pdf")},
                timeout=300,
            )
        if r.status_code != 200:
            raise RuntimeError(f"sendDocument: HTTP {r.status_code} {r.text[:200]}")


class Log:
    """Stand-in for Chat on a dry run: every message goes to the log instead."""

    chat_id = 0
    message_id = 0

    def say(self, text: str) -> int:
        log.info("would send: %s", text.replace("\n", " | "))
        return 0

    def edit(self, text: str) -> None:
        log.info("would edit: %s", text.replace("\n", " | "))

    def document(self, path: Path, caption: str) -> None:
        log.info("would send %s (%d bytes): %s", path.name, path.stat().st_size, caption.replace("\n", " | "))


def _summary(text: str) -> None:
    """Leave the numbers on the run page, where anyone can read them later."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    except Exception as exc:  # noqa: BLE001 - never fail a chapter over a summary line
        log.warning("could not write the step summary: %s", exc)


def _notify_done(text: str) -> None:
    """Tell the user the edits are finished, in their own chat.

    A run dispatched with chat_id 0 works to an artifact and says nothing to
    anyone. When NOTIFY_CHAT_ID names a real chat, one short message goes there
    at the end of a successful chapter, and only on success: an announcement
    must never land ahead of the work being real.
    """
    chat_id = (os.environ.get("NOTIFY_CHAT_ID") or "").strip()
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or ""
    if not chat_id or not token or chat_id == "0":
        return
    try:
        Chat(token, int(chat_id), 0).say(text)
        log.info("notified chat %s", chat_id)
    except Exception as exc:  # noqa: BLE001 - a failed notice must not fail the chapter
        log.warning("notify failed: %s", exc)


def _problem_ar(exc: BaseException) -> str:
    """The failure in one plain-Arabic line, naming what is missing."""
    text = str(exc)
    m = re.search(r"(\d+) bubble line", text)
    if m:
        return (f"فيه {m.group(1)} سطر ما اترجموش وفضلوا إنجليزي. "
                "باقي الصفحات مترجمة عادي.")
    if "no usable page images" in text:
        return "مقدرتش أنزل صفحات الفصل من الموقع."
    if "HTTP 4" in text or "HTTP 5" in text:
        # the fetch answered with an error page: nothing was downloaded at all
        return "مقدرتش أنزل صفحات الفصل من الموقع."
    if "Time" in text or "timeout" in text.lower():
        return "الوقت خلص قبل ما الفصل يخلص."
    # no promise of a file here: whether one goes out is decided by whether this
    # run wrote one, and the caller says so in the message it builds
    return "حصلت مشكلة وأنا بترجم الفصل."


def _balloon_model() -> None:
    """Say whether the balloon detector's weights are where the report can use them.

    This repository neither carries nor downloads them; without them the message
    falls back to the pipeline's own balloon counter.
    """
    from . import balloons
    p = balloons.verified()
    if p is None:
        log.warning("balloon regions: no detector weights at %s, the message will "
                    "carry no region count", balloons.model_path())
    else:
        log.info("balloon regions: detector at %s", p)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config.load()
    if not cfg.telegram_token:
        print("TELEGRAM_BOT_TOKEN is not set")
        return 2
    for problem in cfg.check():
        print("configuration problem:", problem)
        if providers.resolve(cfg.provider) is not None:
            return 2

    source = (os.environ.get("SOURCE") or "").strip()
    series = (os.environ.get("SERIES_URL") or "").strip()
    if series.startswith("http"):
        cfg = replace(cfg, default_series_url=series)
    chat_id = int(os.environ.get("CHAT_ID") or 0)
    # no chat means a dry run: do the work, log the timings, touch nobody's phone
    chat = Chat(cfg.telegram_token, chat_id, int(os.environ.get("MESSAGE_ID") or 0)) if chat_id else Log()
    log.info("job start: source=%r series=%s cpu=%s", source, cfg.default_series_url,
             len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else "?")

    started = time.time()
    _balloon_model()
    # The file this run writes, named before anything can fail. A failure must
    # never send some other chapter's PDF that happens to sit in the same folder.
    out_path = Path(cfg.workdir) / f"chapter_{int(time.time())}.pdf"
    # say something the second we start: the runner is cold, and two minutes of
    # silence while tesseract installs reads as broken
    chat.edit("⏳ استلمت الشابتر، بجهّز السيرفر السريع وأبدأ الترجمة…")
    # a provider that stops is said in this same message while the chapter runs,
    # so he is not left wondering why it slowed down or where the lines went
    translate.set_status_hook(chat.edit)
    last = {"pct": -1, "at": 0.0}

    def progress(i, total):
        # a bar instead of silence, but never more than one edit per 10%
        # AND 6 seconds: whichever of the two is rarer. The bar stops at
        # LETTERING_CAP: the pages being done is not the chapter being done.
        total = max(1, int(total or 1))
        pct = min(LETTERING_CAP, int(round(LETTERING_CAP * i / total)))
        now = time.time()
        if i < total and (pct - last["pct"] < 10 or now - last["at"] < 6):
            return
        last["pct"], last["at"] = pct, now
        chat.edit(progress_line(pct, i, total, int(now - started)))

    try:
        rep = run(
            source=source or None,
            image_paths=None,
            cfg=cfg,
            out_path=out_path,
            progress=progress,
            # a slice of the chapter, so a real model can be tested on the pages
            # that carry the hard cases for about a fifth of a chapter's neurons
            page_range=(os.environ.get("CHAPTER_PAGES") or None),
        )
        name = re.sub(r"[^\w\-]+", "_", (rep.title or "chapter"))[:50] or "chapter"
        final = Path(cfg.workdir) / f"{name}_ar.pdf"
        Path(rep.pdf_path).rename(final)
        size_mb = final.stat().st_size / (1024 * 1024)
        if size_mb > 45:
            chat.edit(
                f"الفصل طلع كبير أوي ({size_mb:.0f} ميجا) وتليجرام مش هيقبل يبعته.\n"
                "ابعتلي رقم صفحة أو مدى صفحات (مثلاً 1-20) وأنا أعملك الجزء ده."
            )
            return 0
        # the reader asked for the counts and nothing else: the title line and
        # one line of three numbers. The page count, the seconds and the per-page
        # notes stay in the run log and the step summary.
        caption = (
            f"✅ خلصت: {html.escape(rep.title or 'الشابتر')}\n"
            f"{html.escape(rep.summary_ar())}"
        )
        # the file exists: the assembling step says so before the upload starts
        chat.edit(assembly_line())
        try:
            chat.document(final, caption)
        except Exception as exc:  # noqa: BLE001 - the send is the last thing that can fail
            log.exception("sending the chapter failed")
            chat.edit(send_failed_line(exc))
            return 1
        # only now is it done, and the completion message is what the reader keeps
        chat.edit(caption)
        _notify_done(
            "✅ التعديلات خلصت.\n"
            "جرّب الشابتر الجاي وأنا مستني."
        )
        log.info("job done in %.1fs: %s", time.time() - started, rep.summary_ar())
        _summary(
            f"### chapter done\n"
            f"- seconds: {time.time() - started:.1f}\n"
            f"- title: {rep.title}\n"
            f"- pages in pdf: {rep.pages_in_pdf} (strips downloaded {rep.pages_downloaded}, used {rep.pages_used})\n"
            f"- balloon regions (approx, touching count once): "
            f"{rep.balloon_regions} (arabic drawn {rep.regions_arabic}, "
            f"left plain {rep.regions_plain})\n"
            f"- dialogue balloons detected: {rep.balloons_total} (arabic drawn "
            f"{rep.balloons_arabic}, arabic not drawn "
            f"{rep.balloons_total - rep.balloons_arabic}: mixed "
            f"{rep.balloons_partial}, left english {rep.balloons_english}, "
            f"blank {rep.balloons_blank}; late-line draws outside the balloon "
            f"count {rep.late_draws})\n"
            f"- ocr blocks lettered: {rep.translated}/{rep.blocks}\n"
            f"- leftover english: {len(rep.leftover_english)}, dropped images: {len(rep.dropped)}, draw failures: {len(rep.draw_failures)}\n"
            f"- pdf: {size_mb:.1f} MB\n"
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - the user hears about it, never silence
        log.exception("job failed")
        _summary(f"### chapter failed after {time.time() - started:.1f}s\n\n```\n{exc}\n```")
        # Whatever was lettered is already on disk: the pipeline writes its PDF
        # before it judges the chapter. A hard stop with nothing delivered is
        # worse than a chapter that comes out with holes in it, so this run's own
        # file goes out with a plain-Arabic note saying what is missing.
        # When the run never reached the PDF there is nothing to send: a PDF left
        # in the workdir by an earlier chapter is not this chapter, and sending it
        # would be a wrong chapter under a note about holes.
        problem = _problem_ar(exc)
        sent = False
        try:
            if out_path.exists() and out_path.stat().st_size > 0:
                final = Path(cfg.workdir) / ("ناقص_" + out_path.name)
                if final != out_path:
                    out_path.rename(final)
                caption = (
                    "⚠️ الفصل نزل ناقص\n"
                    f"{problem}\n"
                    f"الملف اللي جاي فيه الصفحات اللي خلصت — {int(time.time() - started)} ثانية."
                )
                chat.document(final, caption)
                chat.edit(caption)
                sent = True
                log.info("sent the partial pdf: %s", final)
        except Exception:  # noqa: BLE001 - never lose the message because of the file
            log.exception("sending the partial pdf failed")
        if not sent:
            chat.edit(
                "❌ " + problem + "\n<code>" + html.escape(str(exc))[:600] + "</code>\n\n"
                "ابعتلي صور صفحات الشابتر وأنا هترجمها."
            )
        return 1


if __name__ == "__main__":
    import os as _os
    import sys as _sys

    _code = main()
    _sys.stdout.flush()
    _sys.stderr.flush()
    # A page still in flight when the budget stops the chapter leaves its worker
    # thread running, and the interpreter would wait for it. The PDF is already
    # written by then, so leave now instead of being killed before the upload.
    _os._exit(_code)
