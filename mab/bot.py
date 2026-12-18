"""Telegram bot: send a chapter link or number, get the chapter back in Arabic.

Runs as a plain long-polling loop, so it works on a phone in Termux, on a free
web host, or in Docker with no public URL, webhook or domain.
"""
from __future__ import annotations

import calendar
import html
import json
import logging
import os
import re
import threading
import time
from dataclasses import replace
from pathlib import Path
from queue import Queue

import requests

from .config import Config
from . import providers
from .pipeline import Report, run

log = logging.getLogger("mab.bot")
API = "https://api.telegram.org/bot{token}/{method}"

START = "ابعتلي رقم الشابتر أو اللينك وأنا أرجّعلك الفصل بالعربي في PDF."

HELP = """• رقم الشابتر لوحده كفاه، مثلاً: 21
• لو الموقع رافض يفتح، ابعتلي صور صفحات الفصل وأنا أشتغل عليها."""

KEYBOARD = {
    "keyboard": [
        [{"text": "شابتر جديد"}],
        [{"text": "ترجم 5 فصول"}, {"text": "ترجم 10 فصول"}],
        [{"text": "وقف الترجمة"}],
        [{"text": "حالة الشغل"}, {"text": "السيريس"}],
        [{"text": "صور آخر شابتر"}, {"text": "مساعدة"}],
    ],
    "resize_keyboard": True,
    "is_persistent": True,
}

BUTTON_ALIASES = {
    "حالة الشغل": "/status",
    "السيريس": "/series",
    "صور آخر شابتر": "/images",
    "مساعدة": "/help",
}
NEW_CHAPTER_PROMPT = "ابعتلي رقم الشابتر أو اللينك وأنا أبدأ."


COMMANDS = [
    ("start", "ابدأ من هنا"),
    ("help", "إزاي تستخدم البوت"),
    ("series", "غيّر السيريس بتاع الأرقام"),
    ("images", "صور آخر شابتر اتترجم"),
    ("status", "البوت شغال ولا مشغول"),
]


def _bar(pct: int, width: int = 10) -> str:
    """A text progress bar: ten blocks, filled to the percentage."""
    pct = max(0, min(100, int(pct)))
    filled = int(round(width * pct / 100))
    return "\u2593" * filled + "\u2591" * (width - filled)


def dispatch_failed_text(problem: str, detail: str = "") -> str:
    """What the reader sees when the chapter could not be handed to the runner.

    Three different things can stop the hand-off and only one of them is a setup
    problem. Saying "the GitHub link is broken" when the connection dropped sends
    him to check a token that was fine, and hides that the chapter may have been
    dispatched anyway.
    """
    if problem == "network":
        return (
            "❌ الاتصال بجيتهاب اتقطع وأنا ببعت الشابتر، فمش متأكد إنه اتبعت ولا لأ.\n"
            "مش هبعته تاني من نفسي عشان مايتنفذش مرتين. استنى دقيقة وابعتلي رقم الشابتر تاني، "
            "ولو كان اتبعت هتلاقي الشريط بيتحرك في الرسالة دي."
        )
    if problem == "refused":
        code = f" (HTTP {detail})" if detail else ""
        return (
            f"❌ جيتهاب رفض طلب الشابتر{code}.\n"
            "التوكن أو الريبو مش مسموح لهم يشغّلوا الـworkflow، وده اللي لازم يتظبط. "
            "ابعتلي رقم الشابتر تاني بعد ما يتظبط."
        )
    return (
        "❌ مش قادر أبعت الشابتر للسيرفر اللي بيترجم.\n"
        "الربط بجيتهاب مش شغال (GITHUB_DISPATCH_TOKEN أو GITHUB_REPO على Render)، "
        "ولازم يتظبط قبل ما الشابتر يشتغل. ابعتلي رقم الشابتر تاني بعد ما يتظبط."
    )


# same rule as the runner: the bar stops at 90 while lettering, and the chapter
# is only done once Telegram has taken the file
LETTERING_CAP = 90
ASSEMBLY_PCT = 95


class Bot:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.token = cfg.telegram_token
        self.session = requests.Session()
        if cfg.proxy:
            self.session.proxies.update({"http": cfg.proxy, "https": cfg.proxy})
        self.offset = 0
        self.jobs: Queue = Queue()
        self.albums: dict[str, list] = {}
        self.album_lock = threading.Lock()
        self.busy = threading.Lock()
        # why the last hand-off to the runner did not take the job: "unconfigured",
        # "network" or "refused". A connection reset is not a broken token, and the
        # reader gets a different message for each.
        self.dispatch_problem = ""
        self.dispatch_detail = ""
        self.last_images: dict[int, list[Path]] = {}
        self.awaiting_batch: dict[int, int] = {}
        self.stop_batch = threading.Event()
        self.series_file = Path(cfg.workdir) / "series.json"
        self.series = self._load_series()
        self.allowed = {
            int(x) for x in re.split(r"[,\s]+", os.environ.get("ALLOWED_CHAT_IDS", "").strip()) if x.strip().isdigit()
        }

    def register_commands(self) -> None:
        """Put the commands in Telegram's menu, so nobody has to set them in BotFather."""
        try:
            self.call(
                "setMyCommands",
                commands=[{"command": name, "description": text} for name, text in COMMANDS],
            )
            log.info("bot commands registered with Telegram")
        except Exception as exc:  # noqa: BLE001 - the menu is a nicety, not a requirement
            log.warning("could not register bot commands: %s", exc)

    def check_translate_key(self) -> None:
        """One authenticated call at startup, so a bad key shows up in the log."""
        cfg = self.cfg
        if cfg.provider != "gemini":
            log.info("translate provider is %s, no gemini key check", cfg.provider)
            return
        key = (cfg.gemini_api_key or "").strip()
        if not key:
            log.warning("gemini key is empty: every page will fail translation")
            return
        try:
            r = requests.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers={"x-goog-api-key": key},
                timeout=20,
            )
            if r.status_code == 200:
                n = len(r.json().get("models", []))
                log.info(
                    "gemini key ok: %d models visible, key is %d chars starting %s",
                    n, len(key), key[:3],
                )
            else:
                log.warning(
                    "gemini key rejected: HTTP %s key is %d chars starting %s: %s",
                    r.status_code, len(key), key[:3], r.text[:300],
                )
        except Exception as exc:  # noqa: BLE001 - a check, never a reason to stop
            log.warning("gemini key check failed: %s", exc)

    # -------------------------------------------------------------------- series
    # the mapping of chat to series page, kept in the repo as well as on this
    # host: the host's disk does not survive being replaced, and a lost file used
    # to mean a plain chapter number quietly fell back to another site
    SERIES_STATE_PATH = "state/series.json"

    def _series_repo(self) -> tuple[str, str]:
        return (
            (os.environ.get("GITHUB_DISPATCH_TOKEN") or "").strip(),
            (os.environ.get("GITHUB_REPO") or "").strip(),
        )

    @staticmethod
    def _repo_headers(token: str) -> dict:
        return {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _load_series(self) -> dict[int, str]:
        try:
            raw = json.loads(self.series_file.read_text("utf-8"))
            found = {int(k): str(v) for k, v in raw.items() if str(v).startswith("http")}
            if found:
                return found
        except Exception:  # noqa: BLE001 - a missing or broken file means "ask the repo"
            pass
        found = self._load_series_from_repo()
        if found:
            self.series = found
            self._save_series_local()
            log.info("series store: read %d choice(s) back from %s",
                     len(found), self.SERIES_STATE_PATH)
        return found

    def _load_series_from_repo(self) -> dict[int, str]:
        token, repo = self._series_repo()
        if not token or not repo:
            return {}
        try:
            r = self.session.get(
                f"https://api.github.com/repos/{repo}/contents/{self.SERIES_STATE_PATH}",
                headers=self._repo_headers(token), timeout=15,
            )
            if r.status_code == 404:
                return {}
            if r.status_code != 200:
                log.warning("series store: HTTP %s reading %s", r.status_code,
                            self.SERIES_STATE_PATH)
                return {}
            import base64
            raw = json.loads(base64.b64decode(r.json().get("content") or "").decode("utf-8"))
            return {int(k): str(v) for k, v in raw.items() if str(v).startswith("http")}
        except Exception as exc:  # noqa: BLE001 - the local file still works
            log.warning("series store: could not read the durable copy: %s", exc)
            return {}

    def _save_series_local(self) -> None:
        try:
            self.series_file.parent.mkdir(parents=True, exist_ok=True)
            self.series_file.write_text(
                json.dumps({str(k): v for k, v in self.series.items()}, ensure_ascii=False), "utf-8"
            )
        except Exception as exc:  # noqa: BLE001 - the choice still works until a restart
            log.warning("could not save series choice: %s", exc)

    def _save_series_to_repo(self) -> None:
        """Mirror the mapping into the repo, so a replaced host reads it back."""
        token, repo = self._series_repo()
        if not token or not repo:
            return
        import base64
        body = json.dumps({str(k): v for k, v in self.series.items()}, ensure_ascii=False,
                          indent=1, sort_keys=True)
        url = f"https://api.github.com/repos/{repo}/contents/{self.SERIES_STATE_PATH}"
        try:
            cur = self.session.get(url, headers=self._repo_headers(token), timeout=15)
            sha = cur.json().get("sha") if cur.status_code == 200 else None
            payload = {
                "message": "the series each chat reads",
                "content": base64.b64encode(body.encode("utf-8")).decode("ascii"),
                "branch": "main",
            }
            if sha:
                payload["sha"] = sha
            r = self.session.put(url, headers=self._repo_headers(token), json=payload, timeout=20)
            if r.status_code in (200, 201):
                log.info("series store: mirrored to %s", self.SERIES_STATE_PATH)
            else:
                log.warning("series store: mirror refused HTTP %s %s", r.status_code,
                            (r.text or "")[:200])
        except Exception as exc:  # noqa: BLE001 - never block a choice on the mirror
            log.warning("series store: mirror failed: %s", exc)

    def _save_series(self) -> None:
        self._save_series_local()
        self._save_series_to_repo()

    def series_for(self, chat_id: int) -> str:
        return self.series.get(chat_id) or self.cfg.default_series_url

    def cfg_for(self, chat_id: int):
        """The config to use for this chat: its own series if it picked one."""
        series = self.series.get(chat_id)
        return replace(self.cfg, default_series_url=series) if series else self.cfg

    def handle_series(self, chat_id: int, text: str) -> None:
        arg = text[len("/series"):].strip()
        if not arg:
            mine = self.series.get(chat_id)
            lines = ["السيريس اللي الأرقام بتتحسب عليه دلوقتي:"]
            if not mine:
                lines.append("(الافتراضي من الإعدادات)")
            lines += [
                f"<code>{html.escape(self.series_for(chat_id))}</code>",
                "",
                "لتغييره: /series وبعدها لينك صفحة السيريس",
                "للرجوع للافتراضي: /series reset",
            ]
            self.send(chat_id, "\n".join(lines))
            return
        if arg.lower() in ("reset", "default", "الافتراضي"):
            self.series.pop(chat_id, None)
            self._save_series()
            self.send(chat_id, f"رجعت للسيريس الافتراضي:\n<code>{html.escape(self.cfg.default_series_url)}</code>")
            return
        m = re.search(r"https?://\S+", arg)
        if not m:
            self.send(
                chat_id,
                "ابعتلي لينك صفحة السيريس بعد الأمر، مثال:\n"
                "<code>/series https://www.mgeko.cc/manga/rust/</code>",
            )
            return
        url = m.group(0).rstrip(").,")
        self.series[chat_id] = url
        self._save_series()
        self.send(
            chat_id,
            f"تمام، من دلوقتي الأرقام هتتحسب على:\n<code>{html.escape(url)}</code>\n\nابعت رقم الشابتر.",
        )

    # ------------------------------------------------------------------ telegram
    def call(self, method: str, timeout: int = 60, **params):
        r = self.session.post(API.format(token=self.token, method=method), json=params, timeout=timeout)
        try:
            data = r.json()
        except ValueError:
            raise RuntimeError(f"telegram {method}: HTTP {r.status_code} {r.text[:200]}")
        if not data.get("ok"):
            raise RuntimeError(f"telegram {method}: {data.get('description')}")
        return data["result"]

    def send(self, chat_id: int, text: str):
        try:
            self.call("sendMessage", chat_id=chat_id, text=text, parse_mode="HTML",
                      disable_web_page_preview=True, reply_markup=KEYBOARD)
        except Exception as exc:  # noqa: BLE001
            log.warning("send failed: %s", exc)

    def edit(self, chat_id: int, message_id: int, text: str):
        try:
            self.call("editMessageText", chat_id=chat_id, message_id=message_id, text=text,
                      parse_mode="HTML", disable_web_page_preview=True)
        except Exception:  # noqa: BLE001 - editing is best effort
            pass

    def send_document(self, chat_id: int, path: Path, caption: str = ""):
        with open(path, "rb") as fh:
            r = self.session.post(
                API.format(token=self.token, method="sendDocument"),
                data={"chat_id": chat_id, "caption": caption[:1000]},
                files={"document": (path.name, fh, "application/pdf")},
                timeout=300,
            )
        if r.status_code != 200:
            raise RuntimeError(f"sendDocument: HTTP {r.status_code} {r.text[:200]}")

    def send_photo(self, chat_id: int, path: Path):
        with open(path, "rb") as fh:
            r = self.session.post(
                API.format(token=self.token, method="sendPhoto"),
                data={"chat_id": chat_id},
                files={"photo": (path.name, fh, "image/png")},
                timeout=180,
            )
        if r.status_code != 200:
            log.warning("sendPhoto failed: %s", r.text[:200])

    def download(self, file_id: str, suffix: str) -> Path:
        info = self.call("getFile", file_id=file_id)
        url = f"https://api.telegram.org/file/bot{self.token}/{info['file_path']}"
        dest = Path(self.cfg.workdir) / f"up_{int(time.time()*1000)}_{file_id[-8:]}{suffix}"
        with self.session.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            dest.write_bytes(r.content)
        return dest

    # ---------------------------------------------------------------------- jobs
    def watch_remote(self, hold: int) -> None:
        """Free the bot when the dispatched run finishes, or after the hard cap.

        Without this the bot stays "busy" for a fixed window after every remote
        chapter and refuses the next one even though nothing is running.
        """
        token = os.environ.get("GITHUB_DISPATCH_TOKEN", "").strip()
        repo = os.environ.get("GITHUB_REPO", "").strip()
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28"}
        deadline = time.time() + hold
        try:
            while time.time() < deadline:
                time.sleep(15)
                try:
                    r = self.session.get(
                        f"https://api.github.com/repos/{repo}/actions/workflows/chapter.yml/runs"
                        "?event=repository_dispatch&per_page=5",
                        headers=headers, timeout=20,
                    )
                    runs = r.json().get("workflow_runs") or []
                except Exception as exc:  # noqa: BLE001 - keep watching
                    log.warning("run watch failed: %s", exc)
                    continue
                if not runs:
                    continue
                newest = runs[0]
                log.info("remote run %s is %s", newest.get("id"), newest.get("status"))
                if newest.get("status") == "completed":
                    log.info("remote run finished, bot is free again")
                    break
        finally:
            self.busy.release()

    def dispatch_remote(self, chat_id: int, message_id: int, source: str | None) -> bool:
        """Hand the chapter to a bigger free runner. True when it took the job.

        The small host this bot lives on gets a tenth of a CPU, which is minutes
        per chapter. A GitHub Actions runner gets two whole cores for free on a
        public repo, so the heavy work goes there and reports into this same
        message. Anything missing means "just do it here".
        """
        token = os.environ.get("GITHUB_DISPATCH_TOKEN", "").strip()
        repo = os.environ.get("GITHUB_REPO", "").strip()
        if not (token and repo and source):
            self.dispatch_problem, self.dispatch_detail = "unconfigured", ""
            return False
        payload = {
            "chat_id": chat_id,
            "message_id": message_id,
            "source": source,
            "series_url": self.series_for(chat_id),
        }
        # only pin the provider when this host was told which one to use, so the
        # workflow's own default (cloudflare) stands otherwise
        provider = (os.environ.get("TRANSLATE_PROVIDER") or "").strip()
        if provider:
            payload["provider"] = provider
        try:
            r = self.session.post(
                f"https://api.github.com/repos/{repo}/dispatches",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                },
                json={"event_type": "chapter", "client_payload": payload},
                timeout=25,
            )
        except Exception as exc:  # noqa: BLE001 - fall back to local work
            # the request may have reached GitHub before the connection broke, so
            # this is not a configuration problem and must not be retried blindly
            log.warning("remote dispatch failed: %s", exc)
            self.dispatch_problem, self.dispatch_detail = "network", type(exc).__name__
            return False
        if r.status_code in (201, 204):
            log.info("dispatched chapter to %s for chat %s: %r", repo, chat_id, source)
            return True
        log.warning("remote dispatch refused: HTTP %s %s", r.status_code, r.text[:300])
        self.dispatch_problem, self.dispatch_detail = "refused", str(r.status_code)
        return False

    def handle_job(self, chat_id: int, source: str | None, image_paths: list[str] | None):
        if not self.busy.acquire(blocking=False):
            self.send(chat_id, "في شابتر شغال دلوقتي، خلّيني أخلصه الأول 🙏")
            return
        message_id = None
        release_later = False
        try:
            status = self.call(
                "sendMessage", chat_id=chat_id,
                text="⏳ بدأت. الشابتر بياخد من دقيقة لخمسة على حسب عدد الصفحات.",
            )
            message_id = status["message_id"]
            started = time.time()
            last = {"pct": -1, "at": 0.0}

            def progress(i, total):
                # a bar instead of silence, but never more than one edit per 10%
                # AND 6 seconds: whichever of the two is rarer. It stops at
                # LETTERING_CAP: pages being done is not the chapter being done.
                total = max(1, int(total or 1))
                pct = min(LETTERING_CAP, int(round(LETTERING_CAP * i / total)))
                now = time.time()
                if i < total and (pct - last["pct"] < 10 or now - last["at"] < 6):
                    return
                last["pct"], last["at"] = pct, now
                self.edit(
                    chat_id, message_id,
                    f"⏳ بترجم الفصل… {pct}%\n{_bar(pct)}\n"
                    f"صفحة {i} من {total} — {int(now - started)} ثانية",
                )

            if image_paths is None:
                if self.dispatch_remote(chat_id, message_id, source):
                    self.edit(
                        chat_id, message_id,
                        "⏳ الشابتر بيترجم على سيرفر أسرع (٢ كور مش ٠٫١).\n"
                        "الشريط هيتحدّث هنا أول ما يبدأ.",
                    )
                    release_later = True
                    return
                # A chapter on this host's tenth of a CPU takes ten minutes and has
                # ended with no PDF before. Never start it: say the hand-off failed
                # so the first thing the reader sees is the reason, not a slow death.
                log.error("remote dispatch failed for chat %s (%s): not lettering locally",
                          chat_id, self.dispatch_problem or "unknown")
                self.edit(
                    chat_id, message_id,
                    dispatch_failed_text(self.dispatch_problem, self.dispatch_detail),
                )
                return

            rep: Report = run(
                source=source,
                image_paths=image_paths,
                cfg=self.cfg_for(chat_id),
                out_path=Path(self.cfg.workdir) / f"chapter_{int(time.time())}.pdf",
                progress=progress,
            )
            name = re.sub(r"[^\w\-]+", "_", (rep.title or "chapter"))[:50] or "chapter"
            final = Path(self.cfg.workdir) / f"{name}_ar.pdf"
            Path(rep.pdf_path).rename(final)
            size_mb = final.stat().st_size / (1024 * 1024)
            if size_mb > 45:
                self.edit(
                    chat_id, message_id,
                    f"الفصل طلع كبير أوي ({size_mb:.0f} ميجا) وتليجرام مش هيقبل يبعته.\n"
                    "ابعتلي رقم صفحة أو مدى صفحات (مثلاً 1-20) وأنا أعملك الجزء ده.",
                )
                return
            caption = (
                f"✅ خلصت: {html.escape(rep.title or 'الشابتر')}\n"
                f"{html.escape(rep.summary_ar())}"
            )
            self.edit(
                chat_id, message_id,
                f"📦 خلصت الترجمة، بجمّع الـPDF وأبعته… {ASSEMBLY_PCT}%\n"
                f"{_bar(ASSEMBLY_PCT)}\n"
                "الرسالة دي هتتغيّر لما الملف يوصل.",
            )
            try:
                self.send_document(chat_id, final, caption)
            except Exception as exc:  # noqa: BLE001 - the send is the last thing that can fail
                log.exception("sending the chapter failed")
                self.edit(
                    chat_id, message_id,
                    "❌ الفصل خلص بس ماقدرتش أبعته على تليجرام.\n"
                    "<code>" + html.escape(str(exc))[:200] + "</code>",
                )
                return
            self.edit(chat_id, message_id, caption)
            # keep the translated pages around in case the user asks for images
            debug = Path(self.cfg.workdir) / "pages"
            if debug.exists():
                self.last_images[chat_id] = sorted(debug.glob("page_*_ar.png"))
        except Exception as exc:  # noqa: BLE001
            log.exception("job failed")
            text = (
                "❌ الفصل وقف قبل ما يخلص:\n<code>" + html.escape(str(exc))[:800] + "</code>\n\n"
                "لو الموقع رافض يفتح من السيرفر، ابعتلي صور صفحات الشابتر وأنا هترجمها."
            )
            if message_id:
                self.edit(chat_id, message_id, text)
            else:
                self.send(chat_id, text)
        finally:
            if release_later:
                # the chapter runs elsewhere: keep the bot busy while it runs,
                # but free it the moment the run finishes, and never leave it
                # stuck past the hard cap whatever GitHub says
                hold = int(os.environ.get("REMOTE_HOLD_SECONDS", "900") or 900)
                threading.Thread(target=self.watch_remote, args=(hold,), daemon=True).start()
                log.info("remote job in flight, watching it for up to %ss", hold)
            else:
                self.busy.release()

    def cancel_remote(self) -> bool:
        """Cancel the chapter run currently running on GitHub, if any."""
        token = os.environ.get("GITHUB_DISPATCH_TOKEN", "").strip()
        repo = os.environ.get("GITHUB_REPO", "").strip()
        if not (token and repo):
            return False
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28"}
        try:
            r = self.session.get(
                f"https://api.github.com/repos/{repo}/actions/workflows/chapter.yml/runs"
                "?status=in_progress&per_page=5",
                headers=headers, timeout=20,
            )
            runs = r.json().get("workflow_runs") or []
            if not runs:
                r = self.session.get(
                    f"https://api.github.com/repos/{repo}/actions/workflows/chapter.yml/runs"
                    "?status=queued&per_page=5",
                    headers=headers, timeout=20,
                )
                runs = r.json().get("workflow_runs") or []
            if not runs:
                return False
            run_id = runs[0]["id"]
            r = self.session.post(
                f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/cancel",
                headers=headers, timeout=20,
            )
            log.info("cancel run %s: HTTP %s", run_id, r.status_code)
            return r.status_code in (202, 204)
        except Exception as exc:  # noqa: BLE001
            log.warning("cancel failed: %s", exc)
            return False

    def wait_remote_done(self, since: float, timeout: int = 2700) -> bool:
        """Wait until the newest dispatched chapter run finishes."""
        token = os.environ.get("GITHUB_DISPATCH_TOKEN", "").strip()
        repo = os.environ.get("GITHUB_REPO", "").strip()
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28"}
        deadline = time.time() + timeout
        seen = False
        while time.time() < deadline:
            if self.stop_batch.is_set():
                return False
            time.sleep(15)
            try:
                r = self.session.get(
                    f"https://api.github.com/repos/{repo}/actions/workflows/chapter.yml/runs"
                    "?event=repository_dispatch&per_page=5",
                    headers=headers, timeout=20,
                )
                runs = r.json().get("workflow_runs") or []
            except Exception as exc:  # noqa: BLE001
                log.warning("batch run watch failed: %s", exc)
                continue
            for run_info in runs:
                created = run_info.get("created_at") or ""
                try:
                    ts = calendar.timegm(time.strptime(created, "%Y-%m-%dT%H:%M:%SZ"))
                except Exception:
                    ts = 0
                if ts >= since - 120:
                    seen = True
                    if run_info.get("status") == "completed":
                        return True
                    break
            if seen:
                continue
        return False

    def run_batch(self, chat_id: int, start: float, count: int) -> None:
        if not self.busy.acquire(blocking=False):
            self.send(chat_id, "في شابتر شغال دلوقتي، خلّيني أخلصه الأول 🙏")
            return
        try:
            chapters = [start + i for i in range(count)]
            label = "، ".join(f"{c:g}" for c in chapters)
            self.send(chat_id, f"تمام، هترجم {count} فصول ورا بعض: {label}\nكل فصل هيوصلك أول ما يخلص.")
            self.stop_batch.clear()
            for idx, chapter in enumerate(chapters, 1):
                if self.stop_batch.is_set():
                    self.send(chat_id, "وقفت السلسلة زي ما طلبت.")
                    return
                status = self.call(
                    "sendMessage", chat_id=chat_id,
                    text=f"⏳ فصل {chapter:g} ({idx} من {count}) بيترجم…",
                )
                message_id = status["message_id"]
                since = time.time()
                if not self.dispatch_remote(chat_id, message_id, f"{chapter:g}"):
                    self.edit(chat_id, message_id,
                              dispatch_failed_text(self.dispatch_problem, self.dispatch_detail))
                    self.send(chat_id, "وقفت السلسلة هنا عشان الإرسال فشل.")
                    return
                if not self.wait_remote_done(since):
                    if self.stop_batch.is_set():
                        self.send(chat_id, "وقفت السلسلة زي ما طلبت.")
                        return
                    self.send(chat_id, f"فصل {chapter:g} أخد وقت أطول من المتوقع، وقفت السلسلة هنا.")
                    return
            self.send(chat_id, f"✅ خلصت السلسلة: {count} فصول ({label}).")
        except Exception as exc:  # noqa: BLE001
            log.exception("batch failed")
            self.send(chat_id, "❌ السلسلة وقفت:\n<code>" + html.escape(str(exc))[:500] + "</code>")
        finally:
            self.busy.release()
    def worker(self):
        while True:
            chat_id, source, images = self.jobs.get()
            try:
                self.handle_job(chat_id, source, images)
            finally:
                self.jobs.task_done()

    # ------------------------------------------------------------------- updates
    def on_message(self, msg: dict):
        chat_id = msg["chat"]["id"]
        if self.allowed and chat_id not in self.allowed:
            self.send(chat_id, "البوت ده مش متاح للشات ده.")
            return
        text = (msg.get("text") or msg.get("caption") or "").strip()
        # Arabic-Indic digits (٤٤) and a tilde range (٤٤~٥٤) mean the same as
        # 44 and 44-54; normalise before any matching below
        text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"))
        text = re.sub(r"(\d)\s*[~～]\s*(\d)", r"\1-\2", text)

        if text == "شابتر جديد":
            self.send(chat_id, NEW_CHAPTER_PROMPT)
            return
        if text == "وقف الترجمة":
            self.stop_batch.set()
            self.awaiting_batch.pop(chat_id, None)
            if self.cancel_remote():
                self.send(chat_id, "بوقف الترجمة اللي شغالة دلوقتي…")
            else:
                self.send(chat_id, "مفيش ترجمة شغالة دلوقتي أوقفها.")
            return
        if text in ("ترجم 5 فصول", "ترجم 10 فصول"):
            count = 5 if "5" in text else 10
            self.awaiting_batch[chat_id] = count
            self.send(chat_id, f"ابعتلي رقم أول فصل، وأنا أترجم {count} فصول ورا بعض من عنده.")
            return
        if chat_id in self.awaiting_batch and re.fullmatch(r"\d+(\.\d+)?", text):
            count = self.awaiting_batch.pop(chat_id)
            threading.Thread(target=self.run_batch, args=(chat_id, float(text), count), daemon=True).start()
            return
        m_range = re.fullmatch(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", text)
        if m_range:
            start, end = float(m_range.group(1)), float(m_range.group(2))
            count = int(end - start) + 1
            if 1 < count <= 20:
                threading.Thread(target=self.run_batch, args=(chat_id, start, count), daemon=True).start()
                return
        text = BUTTON_ALIASES.get(text, text)
        if text.startswith("/start"):
            self.send(chat_id, START)
            return
        if text.startswith("/help"):
            self.send(chat_id, HELP)
            return
        if text.startswith("/series"):
            self.handle_series(chat_id, text)
            return
        if text.startswith("/status"):
            self.send(chat_id, "شغال ✅" if self.busy.locked() else "فاضي وجاهز ✅")
            return
        if text.startswith("/images"):
            imgs = self.last_images.get(chat_id, [])
            if not imgs:
                self.send(chat_id, "مفيش صور من آخر شابتر. ابعتلي شابتر الأول.")
                return
            for p in imgs[:20]:
                self.send_photo(chat_id, p)
            return

        # an album of images arrives as several messages sharing media_group_id
        if msg.get("photo") or (msg.get("document") and str(msg["document"].get("mime_type", "")).startswith("image/")):
            group = msg.get("media_group_id")
            if group:
                with self.album_lock:
                    self.albums.setdefault(group, []).append(msg)
                threading.Timer(2.5, self.flush_album, args=(group,)).start()
            else:
                paths = self.save_image(msg)
                if paths:
                    self.jobs.put((chat_id, None, paths))
            return

        if text:
            self.jobs.put((chat_id, text, None))

    def save_image(self, msg: dict) -> list[str]:
        try:
            if msg.get("photo"):
                file_id = msg["photo"][-1]["file_id"]
                return [str(self.download(file_id, ".jpg"))]
            doc = msg["document"]
            return [str(self.download(doc["file_id"], Path(doc.get("file_name", "p.png")).suffix or ".png"))]
        except Exception as exc:  # noqa: BLE001
            log.warning("download failed: %s", exc)
            return []

    def flush_album(self, group: str):
        with self.album_lock:
            msgs = self.albums.pop(group, [])
        if not msgs:
            return
        msgs.sort(key=lambda m: m.get("message_id", 0))
        paths: list[str] = []
        for m in msgs:
            paths.extend(self.save_image(m))
        if paths:
            self.jobs.put((msgs[0]["chat"]["id"], None, paths))

    def poll_forever(self):
        self.check_translate_key()
        # A restarted instance (Render free spins down and wakes up every
        # 15-25 min) used to fight the previous instance for the same updates
        # and log "getUpdates failed: Conflict". Clearing any webhook and any
        # pending updates at startup makes the new instance the only reader.
        try:
            self.call("deleteWebhook", drop_pending_updates=True)
            log.info("webhook cleared, pending updates dropped")
        except Exception as exc:  # noqa: BLE001 - polling still works without it
            log.warning("could not clear webhook: %s", exc)
        repo = os.environ.get("GITHUB_REPO", "").strip()
        tok = os.environ.get("GITHUB_DISPATCH_TOKEN", "").strip()
        if repo and tok:
            log.info("chapters will run on GitHub Actions: repo=%s token=%d chars", repo, len(tok))
        else:
            log.info("no GitHub runner configured (repo=%r token=%d chars): chapters run here",
                     repo, len(tok))
        log.info("bot started, waiting for messages")
        while True:
            try:
                updates = self.call(
                    "getUpdates",
                    timeout=70,
                    offset=self.offset,
                    limit=20,
                    allowed_updates=["message"],
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("getUpdates failed: %s", exc)
                # A Conflict means another instance is still polling, so back off longer.
                time.sleep(15 if "Conflict" in str(exc) else 5)
                continue
            for upd in updates:
                self.offset = max(self.offset, upd["update_id"] + 1)
                msg = upd.get("message")
                if not msg:
                    continue
                try:
                    self.on_message(msg)
                except Exception:  # noqa: BLE001
                    log.exception("bad update")


def health_server():
    """Some free hosts want a port to be open; this keeps them happy."""
    port = os.environ.get("PORT")
    if not port:
        return
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    HTTPServer(("0.0.0.0", int(port)), H).serve_forever()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config.load()
    if not cfg.telegram_token:
        print("TELEGRAM_BOT_TOKEN is not set. Create the bot with @BotFather and put the token in .env")
        return 2
    for problem in cfg.check():
        print("configuration problem:", problem)
        if providers.resolve(cfg.provider) is not None:
            return 2
    threading.Thread(target=health_server, daemon=True).start()
    bot = Bot(cfg)
    bot.register_commands()
    threading.Thread(target=bot.worker, daemon=True).start()
    bot.poll_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
