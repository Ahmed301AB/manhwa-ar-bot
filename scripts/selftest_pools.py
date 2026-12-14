"""A second account is a second pool only if its own key is used.

Two Google accounts are two daily quotas, and the pool that answers has to carry
its own key: the Gemini path used to read the first account's key whatever pool
was being asked, so a second account would have spent the first one's quota and
looked like a pool that never answered.

What is checked here, with no network:
  * a gemini2 pool is declared with its own key variable and its own limits;
  * the key sent with a request is the key of the pool being asked, not the
    first account's;
  * the chain picks up gemini2 right after gemini when its key exists, and is
    left exactly as configured when it does not;
  * a chain that already names gemini2 is not given it twice.

Run: python3 scripts/selftest_pools.py
"""
from __future__ import annotations

import json
import json as _json  # `json` is also the request-body keyword below
import os
import sys
import types
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mab import providers  # noqa: E402
from mab.config import Config  # noqa: E402
from mab.translate import Translator  # noqa: E402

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


class Keys:
    """Records the key each request carried."""

    def __init__(self):
        self.keys: list[str] = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.keys.append((headers or {}).get("x-goog-api-key", ""))
        return Resp(200, {"candidates": [{"content": {"parts": [
            {"text": _json.dumps(["مرحبا"])}]}}]})


class Metered(Translator):
    session_for_test = None

    @property
    def _sess(self):
        return self.session_for_test


def main() -> int:
    os.environ.update({
        "GEMINI_API_KEY": "key-one",
        "GEMINI2_API_KEY": "key-two",
        "TRANSLATE_RPM": "0",
        "TRANSLATE_CHAIN": "gemini,gemini2",
    })

    p2 = providers.PROVIDERS["gemini2"]
    check("gemini2 is its own pool with its own key variable",
          p2.kind == "gemini" and p2.key_env == "GEMINI2_API_KEY", p2.key_env)
    check("and its own limits", p2.rpm == 12 and p2.batch == 15, f"{p2.rpm}/{p2.batch}")

    cfg = replace(Config.load(), provider="gemini", chain=["gemini", "gemini2"],
                  workdir="/tmp/selftest-pools")
    os.makedirs(cfg.workdir, exist_ok=True)
    tr = Metered(cfg)
    session = Keys()
    tr.session_for_test = session
    tr._pool = 1                        # the second account answers
    got = tr._translate_chunk([{"line": "hi"}])
    check("the second pool answers", got == ["مرحبا"], str(got))
    check("and the request carries the second account's key",
          session.keys and session.keys[-1] == "key-two", str(session.keys))

    session.keys.clear()
    tr._pool = 0
    tr._translate_chunk([{"line": "hi"}])
    check("the first pool still uses the first key",
          session.keys and session.keys[-1] == "key-one", str(session.keys))

    # the chain
    os.environ["TRANSLATE_CHAIN"] = "cloudflare,cloudflare2,gemini,groq"
    check("gemini2 is added right after gemini when its key exists",
          Config.load().chain == ["cloudflare", "cloudflare2", "gemini", "gemini2", "groq"],
          str(Config.load().chain))
    os.environ.pop("GEMINI2_API_KEY")
    check("and is not added when there is no key",
          Config.load().chain == ["cloudflare", "cloudflare2", "gemini", "groq"],
          str(Config.load().chain))
    os.environ["GEMINI2_API_KEY"] = "key-two"
    os.environ["TRANSLATE_CHAIN"] = "cloudflare,gemini2,gemini"
    check("a chain that already names it is not given it twice",
          Config.load().chain == ["cloudflare", "gemini2", "gemini"], str(Config.load().chain))

    print()
    if FAILS:
        print("%d check(s) failed: %s" % (len(FAILS), ", ".join(FAILS)))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
