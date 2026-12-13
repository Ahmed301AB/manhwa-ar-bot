"""A chat's series choice survives the host being replaced.

The bot keeps the mapping of chat to series page in a file on its own disk, and
that disk does not survive the host being replaced. A lost file meant a plain
chapter number fell back to the built-in default, which is a different site: the
chapter then either 404s or comes from a scan nobody chose. So the mapping is
mirrored into the repo and read back when the local file is missing.

What is checked here, with no network:
  * a host with no local file reads the mapping back from the repo copy;
  * it writes that copy to its own disk too, so the next restart is local;
  * changing the series mirrors the new mapping to the repo, with the sha of the
    file it replaces;
  * a repo that refuses or fails never raises, and the choice still works;
  * a chat with no choice still resolves to the configured default.

Run: python3 scripts/selftest_series_store.py
"""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mab import bot as botmod  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("ok   " if ok else "FAIL ") + name + ((" - " + detail) if detail else ""))
    if not ok:
        FAILS.append(name)


class Resp:
    def __init__(self, code, payload=None, text=""):
        self.status_code = code
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


class Session:
    """The GitHub contents API, faked."""

    def __init__(self, stored=None, get_code=200, put_code=200, boom=False):
        self.stored = stored
        self.get_code = get_code
        self.put_code = put_code
        self.boom = boom
        self.puts: list[dict] = []

    def get(self, url, headers=None, timeout=None):
        if self.boom:
            raise OSError("no network")
        if self.stored is None:
            return Resp(404)
        return Resp(self.get_code, {
            "sha": "abc123",
            "content": base64.b64encode(json.dumps(self.stored).encode()).decode(),
        })

    def put(self, url, headers=None, json=None, timeout=None):
        if self.boom:
            raise OSError("no network")
        self.puts.append(json or {})
        return Resp(self.put_code, {"content": {"sha": "newsha"}})


def make_bot(workdir: Path, session) -> botmod.Bot:
    cfg = types.SimpleNamespace(
        workdir=str(workdir), telegram_token="", default_series_url="https://www.mgeko.cc/manga/rust/",
    )
    bot = botmod.Bot.__new__(botmod.Bot)
    bot.cfg = cfg
    bot.session = session
    bot.series_file = workdir / "series.json"
    bot.series = {}
    return bot


def main() -> int:
    os.environ["GITHUB_REPO"] = "owner/repo"
    os.environ["GITHUB_DISPATCH_TOKEN"] = "token"

    # a replaced host: no local file, the repo has the mapping
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        sess = Session(stored={"12345": "https://manhuatop.org/manhua/rust/"})
        bot = make_bot(work, sess)
        got = bot._load_series()
        check("a host with no local file reads the mapping back from the repo",
              got == {12345: "https://manhuatop.org/manhua/rust/"}, str(got))
        check("and writes it to its own disk for the next start",
              json.loads((work / "series.json").read_text()) ==
              {"12345": "https://manhuatop.org/manhua/rust/"},
              (work / "series.json").read_text())
        check("so a plain number resolves to the series the reader chose",
              bot.series_for(12345) == "https://manhuatop.org/manhua/rust/",
              bot.series_for(12345))

    # a change is mirrored to the repo with the sha it replaces
    with tempfile.TemporaryDirectory() as tmp:
        sess = Session(stored={"12345": "https://manhuatop.org/manhua/rust/"})
        bot = make_bot(Path(tmp), sess)
        bot.series = {12345: "https://manhuatop.org/manhua/rust/",
                      999: "https://example.test/series/"}
        bot._save_series()
        check("a change is mirrored to the repo", len(sess.puts) == 1, str(len(sess.puts)))
        sent = json.loads(base64.b64decode(sess.puts[0]["content"]).decode())
        check("the mirror carries every chat's choice",
              sent == {"12345": "https://manhuatop.org/manhua/rust/",
                       "999": "https://example.test/series/"}, str(sent))
        check("it replaces the file it found", sess.puts[0].get("sha") == "abc123",
              str(sess.puts[0].get("sha")))
        check("it is committed to main", sess.puts[0].get("branch") == "main",
              str(sess.puts[0].get("branch")))

    # the repo refusing, or no network, never breaks the choice
    for label, sess in (("refused", Session(stored=None, put_code=403)),
                        ("no network", Session(boom=True))):
        with tempfile.TemporaryDirectory() as tmp:
            bot = make_bot(Path(tmp), sess)
            bot.series = {1: "https://manhuatop.org/manhua/rust/"}
            raised = ""
            try:
                bot._save_series()
            except Exception as exc:  # noqa: BLE001
                raised = str(exc)
            check(f"a {label} mirror does not raise", raised == "", raised[:60])
            check(f"and the choice still works after a {label} mirror",
                  bot.series_for(1) == "https://manhuatop.org/manhua/rust/", bot.series_for(1))
            on_disk = (Path(tmp) / "series.json").exists()
            check(f"and it is still on this host's disk after a {label} mirror",
                  on_disk, f"series.json exists: {on_disk}")

    # nothing stored anywhere: the configured default stands, and it is the only case
    with tempfile.TemporaryDirectory() as tmp:
        bot = make_bot(Path(tmp), Session(stored=None))
        check("with nothing stored the configured default is used",
              bot._load_series() == {} and
              bot.series_for(7) == "https://www.mgeko.cc/manga/rust/", bot.series_for(7))

    print()
    if FAILS:
        print("%d check(s) failed: %s" % (len(FAILS), ", ".join(FAILS)))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
