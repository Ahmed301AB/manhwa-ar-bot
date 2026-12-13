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


DOCUMENT_RAISES = {"on": False}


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
        if DOCUMENT_RAISES["on"]:
            raise RuntimeError("telegram sendDocument: HTTP 400 Bad Request")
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

    # --- the progress bar must not claim the chapter before the file is sent ---
    check("lettering stops below 100", job_runner.LETTERING_CAP == 90,
          str(job_runner.LETTERING_CAP))
    line90 = job_runner.progress_line(job_runner.LETTERING_CAP, 21, 21, 363)
    check("the last lettering edit says 90, not 100",
          "90%" in line90 and "100%" not in line90, line90.replace("\n", " | "))
    check("the lettering line still carries the page count",
          "صفحة 21 من 21" in line90, line90.replace("\n", " | "))
    asm = job_runner.assembly_line()
    check("assembling and sending is its own visible step",
          "PDF" in asm and f"{job_runner.ASSEMBLY_PCT}%" in asm and "100%" not in asm,
          asm.replace("\n", " | "))
    sfl = job_runner.send_failed_line(RuntimeError("boom"))
    check("a refused send says the send failed", "ماقدرتش أبعته" in sfl and "boom" in sfl,
          sfl.replace("\n", " | "))

    work3 = root / "send-fails"
    work3.mkdir()

    class FakeRep:
        title = "test chapter"
        pages_in_pdf = 1
        pages_downloaded = 1
        pages_used = 1
        balloon_regions = 0
        regions_arabic = 0
        regions_plain = 0
        balloons_total = 2
        balloons_arabic = 2
        balloons_partial = 0
        balloons_english = 0
        balloons_blank = 0
        late_draws = 0
        translated = 0
        blocks = 0
        leftover_english: list = []
        dropped: list = []
        draw_failures: list = []
        notes: list = []
        seconds = 1.0

        def summary_ar(self):
            return "بالونات: 2 · اترجم: 2 · ماترجمش: 0"

    def ok_run(**kw):
        out = Path(kw["out_path"])
        out.write_bytes(b"%PDF-1.4 a chapter")
        rep = FakeRep()
        rep.pdf_path = str(out)
        return rep

    DOCUMENT_RAISES["on"] = True
    try:
        rec3 = run_main(work3, ok_run,
                        {"TELEGRAM_BOT_TOKEN": "t", "CHAT_ID": "7", "MESSAGE_ID": "9", "SOURCE": "٥١"})
    finally:
        DOCUMENT_RAISES["on"] = False
    last3 = rec3.edits[-1] if rec3.edits else ""
    check("a refused send ends on the send failure, not on a completion message",
          "ماقدرتش أبعته" in last3, last3.replace("\n", " | ")[:110])
    check("no edit ever showed 100% when the file never arrived",
          not any("100%" in e for e in rec3.edits), f"{len(rec3.edits)} edits")
    check("the assembling step was shown before the failed send",
          any("بجمّع الـPDF" in e for e in rec3.edits), f"{len(rec3.edits)} edits")

    # --- a transliteration must never ship as Arabic -------------------------
    from mab import translate as tr

    spelled_out = ("شيم أونغيو داي، أند أس تشارلوتس تشيروومان، "
                   "شيم أونغيونغ ذات بيتش توك ذا سيت!")
    check("the line that shipped from chapter 52 is refused",
          tr.reject_reason("SHAME ON YOU AND IT IS CHARLOTTES CHEEROMAN", spelled_out)
          == "transliteration, not arabic prose",
          tr.reject_reason("x", spelled_out))
    # a short word that is a word: chapter 55 lost 32 answers to "ها" being read
    # as an OCR fragment, and every one of them cost three calls and an English
    # line on the page
    check("a shout that becomes a real short Arabic word is not refused",
          tr.reject_reason("TAKE IT", "ها") == "", tr.reject_reason("TAKE IT", "ها"))
    check("an interjection is not refused either",
          tr.reject_reason("ARGH", "آه") == "", tr.reject_reason("ARGH", "آه"))
    check("a two-letter fragment is still refused",
          tr.reject_reason("TAKE IT NOW", "بج") != "",
          tr.reject_reason("TAKE IT NOW", "بج"))
    check("the detector sees it as transliteration, not prose",
          tr.looks_transliterated(spelled_out), spelled_out[:40])
    good = ["أنت تقلق على أغرب الأشياء، اذهب فحسب!",
            "الحركات التي تمنح الضربة قوتها أكبر. لكن...",
            "إن كان مارو سيصل إلى النهاية",
            "سأحوّلك إلى واحد منهم أيضًا، أيتها الكلبة.",
            "غاداما، أيها الأحمق المجنون...",
            "لم تبقَ أي قوات في الداخل بعد الآن!"]
    check("real Arabic prose is not refused by the new rule",
          all(not tr.looks_transliterated(g) for g in good),
          ", ".join(g[:18] for g in good if tr.looks_transliterated(g)) or "none flagged")
    check("a short shout or a name alone is left alone",
          not tr.looks_transliterated("مارو!") and not tr.looks_transliterated("كيم يانغ!"),
          "short lines are not judged")
    check("the stricter retry exists and is opt-in",
          "strict" in __import__("inspect").signature(tr.Translator.translate_alone).parameters,
          "translate_alone(strict=...)")
    check("the stricter instruction says what the fault was",
          "Arabic letters" in tr.STRICT_NOTE and "empty string" in tr.STRICT_NOTE,
          tr.STRICT_NOTE.splitlines()[0][:70])
    check("the prompt tells the model a name does not derail the sentence",
          "A name inside a sentence stays a name" in tr.PROMPT_MSA
          and "A name inside a sentence stays a name" in tr.PROMPT_EGYPTIAN,
          "both prompts")

    print()
    if fails:
        print(f"{len(fails)} check(s) failed: {', '.join(fails)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
