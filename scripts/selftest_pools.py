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
  * a chain that already names gemini2 is not given it twice;
  * a pool that exists only as environment variables follows the same
    pacing rule as a pool in the table, its own name first.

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

    # a pool that exists only as environment variables follows the same rule as a
    # row in the table: its own <NAME>_RPM, else 12, with the global as a cap
    os.environ.update({
        "ENVPOOL_BASE_URL": "https://example.invalid/v1",
        "ENVPOOL_MODEL": "some-model",
        "ENVPOOL_API_KEY": "envpool-key",
    })
    os.environ.pop("ENVPOOL_RPM", None)
    os.environ["TRANSLATE_RPM"] = "0"
    env_only = providers.resolve("envpool", primary=False)
    check("a pool that lives only in the environment gets 12 a minute",
          env_only is not None and env_only.rpm == 12,
          str(env_only.rpm if env_only else None))
    os.environ["ENVPOOL_RPM"] = "8"
    env_only = providers.resolve("envpool", primary=False)
    check("and its own name sets its pace, as for any pool",
          env_only is not None and env_only.rpm == 8,
          str(env_only.rpm if env_only else None))
    os.environ["TRANSLATE_RPM"] = "5"
    env_only = providers.resolve("envpool", primary=False)
    check("with the global still a cap over it, never a floor",
          env_only is not None and env_only.rpm == 5,
          str(env_only.rpm if env_only else None))
    capped = providers.resolve("cloudflare")
    check("and the same cap holds a table pool down",
          capped is not None and capped.rpm == 5,
          str(capped.rpm if capped else None))
    for name in ("ENVPOOL_BASE_URL", "ENVPOOL_MODEL", "ENVPOOL_API_KEY", "ENVPOOL_RPM"):
        os.environ.pop(name, None)
    os.environ["TRANSLATE_RPM"] = "0"

    print()
    if FAILS:
        print("%d check(s) failed: %s" % (len(FAILS), ", ".join(FAILS)))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
