"""Telegram bot: send a chapter link or number, get the chapter back in Arabic.

Runs as a plain long-polling loop, so it works on a phone in Termux, on a free
web host, or in Docker with no public URL, webhook or domain.
"""
from __future__ import annotations

import html
import logging
import os
import re
import threading
import time
from pathlib import Path
from queue import Queue

import requests

from .config import Config
from .pipeline import Report, run

log = logging.getLogger("mab.bot")
API = "https://api.telegram.org/bot{token}/{method}"

HELP = """أهلاً 👋
ابعتلي لينك شابتر أو رقم الشابتر وأنا أرجّعلك الفصل بالعربي في PDF.

أمثلة:
• لينك: https://toongod.one/read/rust/en/chapter-52
• رقم: 52 (بيعتمد على السيريس اللي في الإعدادات)
• لو الموقع رافض يفتح: ابعتلي صور صفحات الفصل نفسها، وأنا أشتغل عليها.

أوامر:
/help  الرسالة دي
/images  صور الصفحات المترجمة لآخر شابتر
/status  حالة الشغل
"""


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
        self.last_images: dict[int, list[Path]] = {}
        self.allowed = {
            int(x) for x in re.split(r"[,\s]+", os.environ.get("ALLOWED_CHAT_IDS", "").strip()) if x.strip().isdigit()
        }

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
                      disable_web_page_preview=True)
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
    def handle_job(self, chat_id: int, source: str | None, image_paths: list[str] | None):
        if not self.busy.acquire(blocking=False):
            self.send(chat_id, "في شابتر شغال دلوقتي، خلّيني أخلصه الأول 🙏")
            return
        try:
            status = self.call(
                "sendMessage", chat_id=chat_id,
                text="⏳ بدأت. الشابتر بياخد من دقيقة لخمسة على حسب عدد الصفحات.",
            )
            message_id = status["message_id"]
            started = time.time()

            def progress(i, total):
                if i % 5 == 0 or i == total:
                    self.edit(
                        chat_id, message_id,
                        f"⏳ صفحة {i} من {total} — {int(time.time()-started)} ثانية",
                    )

            rep: Report = run(
                source=source,
                image_paths=image_paths,
                cfg=self.cfg,
                out_path=Path(self.cfg.workdir) / f"chapter_{int(time.time())}.pdf",
                progress=progress,
            )
            name = re.sub(r"[^\w\-]+", "_", (rep.title or "chapter"))[:50] or "chapter"
            final = Path(self.cfg.workdir) / f"{name}_ar.pdf"
            Path(rep.pdf_path).rename(final)
            caption = (
                f"✅ خلصت: {html.escape(rep.title or 'الشابتر')}\n"
                f"{html.escape(rep.summary_ar())}\n"
                f"{int(rep.seconds)} ثانية"
            )
            self.send_document(chat_id, final, caption)
            self.edit(chat_id, message_id, caption)
            # keep the translated pages around in case the user asks for images
            debug = Path(self.cfg.workdir) / "pages"
            if debug.exists():
                self.last_images[chat_id] = sorted(debug.glob("page_*_ar.png"))
        except Exception as exc:  # noqa: BLE001
            log.exception("job failed")
            self.send(
                chat_id,
                "معلش، حصلت مشكلة:\n<code>" + html.escape(str(exc))[:800] + "</code>\n\n"
                "لو الموقع رافض يفتح من السيرفر، ابعتلي صور صفحات الشابتر وأنا هترجمها.",
            )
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

        if text.startswith("/start") or text.startswith("/help"):
            self.send(chat_id, HELP)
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
                time.sleep(5)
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
        if cfg.provider in ("gemini", "openai"):
            return 2
    threading.Thread(target=health_server, daemon=True).start()
    bot = Bot(cfg)
    threading.Thread(target=bot.worker, daemon=True).start()
    bot.poll_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
