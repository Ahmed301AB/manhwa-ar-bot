"""A failure must not deliver the wrong thing, and must not name the wrong cause.

Two messages the reader gets were saying more than the code knew:

  * a chapter that failed before it downloaded a single page still looked for a
    PDF in the work folder and sent whatever it found there as "the chapter came
    down incomplete". A PDF left behind by an earlier chapter would go out as a
    wrong chapter, under a note about holes.
  * a hand-off to the GitHub runner that died on a dropped connection told him
    the GitHub token or repo was misconfigured. The token was fine; the request
    may even have reached GitHub.

What is checked here, offline and with no network:
  * a run that fails before writing its PDF sends no file at all, and leaves an
    older chapter's PDF untouched in the folder;
  * a run that wrote its own PDF before failing sends that file, renamed as the
    incomplete one, never the newer-looking file sitting next to it;
  * the failure note does not promise a file when none is coming, and still names
    a download failure as a download failure;
  * the dispatch message names a dropped connection as a dropped connection, a
    refused request with its HTTP status, and only the setup message as setup;
  * dispatch_remote records which of the three happened;
  * an ambiguous dispatch is not retried from the message path.

Run: python3 scripts/selftest_failures.py
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402

from mab import bot as botmod  # noqa: E402
from mab import job_runner  # noqa: E402
from mab.fetch import FetchError  # noqa: E402
from mab.translate import TranslationUnavailable  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        fails.append(name)


class Recorder:
    """The Telegram side, captured instead of sent."""

    def __init__(self, token=None, chat_id=0, message_id=0):
        self.token, self.chat_id, self.message_id = token, chat_id, message_id
        self.edits: list[str] = []
        self.docs: list[tuple[Path, str]] = []

    def say(self, text: str) -> int:
        self.edits.append(text)
        return 1

    def edit(self, text: str) -> None:
        self.edits.append(text)

    def document(self, path: Path, caption: str) -> None:
        self.docs.append((Path(path), caption))


class FakeCfg:
    telegram_token = "test-token"
    workdir = ""
    default_series_url = "https://manhuatop.org/manhua/rust/"
    provider = "none"
    proxy = None

    def check(self):
        return []


def run_main(workdir: Path, fake_run, env: dict) -> Recorder:
    """Drive job_runner.main() with the pipeline replaced by `fake_run`."""
    made: list[Recorder] = []

    def make_chat(*a, **k):
        rec = Recorder(*a, **k)
        made.append(rec)
        return rec

    class Cfg(FakeCfg):
        pass

    Cfg.workdir = str(workdir)
    Cfg.load = staticmethod(lambda: Cfg())

    # _balloon_model is part of the balloon-region change; the failure fix does
    # not need it, so the check runs with or without it in the tree
    saved = (job_runner.Config, job_runner.Chat, job_runner.run,
             getattr(job_runner, "_balloon_model", None))
    old_env = {k: os.environ.get(k) for k in ("TELEGRAM_BOT_TOKEN", "CHAT_ID", "MESSAGE_ID",
                                              "SERIES_URL", "SOURCE", "GITHUB_STEP_SUMMARY",
                                              "NOTIFY_CHAT_ID")}
    try:
        job_runner.Config = Cfg
        job_runner.Chat = make_chat
        job_runner.run = fake_run
        if saved[3] is not None:
            job_runner._balloon_model = lambda: None
        for k in ("SERIES_URL", "GITHUB_STEP_SUMMARY", "NOTIFY_CHAT_ID"):
            os.environ.pop(k, None)
        os.environ.update(env)
        job_runner.main()
    finally:
        job_runner.Config, job_runner.Chat, job_runner.run = saved[:3]
        if saved[3] is not None:
            job_runner._balloon_model = saved[3]
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return made[0]


def main() -> int:
    # the failures under test log their own tracebacks; keep the output readable
    logging.disable(logging.CRITICAL)
    root = Path(tempfile.mkdtemp(prefix="selftest-failures-"))

    # --- a chapter that never downloaded: no file may go out -------------------
    work = root / "pre-download"
    work.mkdir()
    stale = work / "chapter_1700000000.pdf"
    stale.write_bytes(b"%PDF-1.4 an earlier chapter")
    old = stale.stat().st_mtime
    os.utime(stale, (old, old))

    def fail_before_download(**kw):
        raise FetchError("HTTP 404 from manhuatop.org")

    rec = run_main(work, fail_before_download,
                   {"TELEGRAM_BOT_TOKEN": "t", "CHAT_ID": "7", "MESSAGE_ID": "9", "SOURCE": "٤٨"})
    check("a pre-download failure sends no document", rec.docs == [], f"{len(rec.docs)} document(s)")
    last = rec.edits[-1] if rec.edits else ""
    check("the reader is told the pages could not be downloaded",
          "مقدرتش أنزل صفحات الفصل" in last, last[:90].replace("\n", " | "))
    check("the message does not promise a file that does not exist",
          "الملف اللي جاي" not in last and "ناقص" not in last,
          last[:90].replace("\n", " | "))
    check("the earlier chapter's PDF is left alone",
          stale.exists() and not (work / ("ناقص_" + stale.name)).exists(),
          f"{sorted(p.name for p in work.iterdir())}")

    # --- a chapter that wrote its own PDF, then ran out of budget -------------
    work2 = root / "partial"
    work2.mkdir()
    decoy = work2 / "chapter_1699999999.pdf"
    decoy.write_bytes(b"%PDF-1.4 an earlier chapter, newest by mtime")
    future = decoy.stat().st_mtime + 3600
    os.utime(decoy, (future, future))

    def fail_after_pdf(**kw):
        Path(kw["out_path"]).write_bytes(b"%PDF-1.4 this run's partial chapter")
        raise TranslationUnavailable("the 20-minute budget ran out: 9 of 23 pages lettered, "
                                     "14 never started")

    rec2 = run_main(work2, fail_after_pdf,
                    {"TELEGRAM_BOT_TOKEN": "t", "CHAT_ID": "7", "MESSAGE_ID": "9", "SOURCE": "٤٨"})
    check("a run that wrote its own PDF sends one document", len(rec2.docs) == 1,
          f"{len(rec2.docs)} document(s)")
    if rec2.docs:
        sent, caption = rec2.docs[0]
        check("the document is this run's file, renamed as the incomplete one",
              sent.name.startswith("ناقص_") and sent.name != ("ناقص_" + decoy.name),
              sent.name)
        check("the file sent is the one this run wrote",
              sent.read_bytes() == b"%PDF-1.4 this run's partial chapter",
              sent.read_bytes()[:40].decode("utf-8", "replace"))
        check("the caption says the chapter is incomplete", caption.startswith("⚠️ الفصل نزل ناقص"),
              caption.split("\n")[0])
        check("the caption says a file is coming", "الملف اللي جاي" in caption,
              caption.replace("\n", " | ")[:120])
    check("the newer decoy PDF is not the one sent",
          decoy.exists() and not (work2 / ("ناقص_" + decoy.name)).exists(),
          f"{sorted(p.name for p in work2.iterdir())}")

    # --- the failure notes themselves -----------------------------------------
    note_404 = job_runner._problem_ar(FetchError("HTTP 404 from manhuatop.org"))
    check("a 404 is named as a download failure", "مقدرتش أنزل" in note_404, note_404)
    note_generic = job_runner._problem_ar(RuntimeError("something odd"))
    check("a generic failure promises no file",
          "الملف اللي جاي" not in note_generic, note_generic)
    note_lines = job_runner._problem_ar(RuntimeError("12 bubble line(s) left"))
    check("the untranslated-lines note still counts the lines", "12" in note_lines, note_lines)

    # --- the dispatch messages ------------------------------------------------
    net = botmod.dispatch_failed_text("network", "ConnectionError")
    check("a dropped connection is called a dropped connection",
          "اتقطع" in net and "GITHUB_DISPATCH_TOKEN" not in net, net.replace("\n", " | ")[:120])
    check("the dropped-connection message says it may have been dispatched anyway",
          "مش متأكد" in net, net.replace("\n", " | ")[:120])
    check("the dropped-connection message refuses to retry on its own",
          "مش هبعته تاني" in net, net.replace("\n", " | ")[:120])
    refused = botmod.dispatch_failed_text("refused", "403")
    check("a refused dispatch carries its HTTP status", "HTTP 403" in refused,
          refused.replace("\n", " | ")[:120])
    setup = botmod.dispatch_failed_text("unconfigured", "")
    check("only the setup message names the token and repo",
          "GITHUB_DISPATCH_TOKEN" in setup and "GITHUB_REPO" in setup,
          setup.replace("\n", " | ")[:120])

    # --- which of the three dispatch_remote reports ---------------------------
    class BCfg:
        telegram_token = "t"
        proxy = None
        provider = "none"
        default_series_url = "https://manhuatop.org/manhua/rust/"
        workdir = str(root / "bot")

    (root / "bot").mkdir()
    b = botmod.Bot(BCfg())

    saved_env = {k: os.environ.get(k) for k in ("GITHUB_DISPATCH_TOKEN", "GITHUB_REPO")}
    try:
        for k in ("GITHUB_DISPATCH_TOKEN", "GITHUB_REPO"):
            os.environ.pop(k, None)
        ok = b.dispatch_remote(1, 2, "٤٨")
        check("no token or repo is reported as setup", ok is False and b.dispatch_problem == "unconfigured",
              b.dispatch_problem)

        os.environ["GITHUB_DISPATCH_TOKEN"] = "tok"
        os.environ["GITHUB_REPO"] = "someone/repo"

        def boom(*a, **k):
            raise requests.ConnectionError("Connection reset by peer")

        b.session.post = boom
        ok = b.dispatch_remote(1, 2, "٤٨")
        check("a reset connection is reported as a network failure",
              ok is False and b.dispatch_problem == "network", b.dispatch_problem)
        check("the network failure keeps the exception name",
              b.dispatch_detail == "ConnectionError", b.dispatch_detail)

        b.session.post = lambda *a, **k: types.SimpleNamespace(status_code=403, text="nope")
        ok = b.dispatch_remote(1, 2, "٤٨")
        check("a refused dispatch is reported as refused with its status",
              ok is False and b.dispatch_problem == "refused" and b.dispatch_detail == "403",
              f"{b.dispatch_problem} {b.dispatch_detail}")
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    print()
    if fails:
        print(f"{len(fails)} check(s) failed: {', '.join(fails)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
