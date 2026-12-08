"""Offline checks for the parts of the translator that decide when to wait.

No network and no model call: every response is faked, so this runs anywhere and
costs nothing. Run it after touching the retry, cooldown, pacing or coalescing
code:

    python scripts/selftest_translate.py

Each check prints its own line and the script exits non-zero if any of them
disagree with what the pipeline expects.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mab.translate import Translator, _Coalescer  # noqa: E402

BURST = json.dumps({
    "error": {
        "code": 429,
        "message": "You exceeded your current quota, please check your plan and billing details. "
                   "Quota exceeded for metric: generate_content_free_tier_requests, limit: 15",
        "status": "RESOURCE_EXHAUSTED",
        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "12s"}],
    }
})
DAY = json.dumps({
    "error": {
        "code": 429,
        "message": "Quota exceeded for metric: generate_content_free_tier_requests, limit: 20, "
                   "description: Generate content requests per day limit exceeded on Free Tier. "
                   "Please retry in 16h58m51s.",
    }
})
OK = json.dumps({"candidates": [{"content": {"parts": [{"text": json.dumps(["مرحبا"])}]}}]})

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("ok   " if ok else "FAIL ") + name + ((" - " + detail) if detail else ""))
    if not ok:
        FAILS.append(name)


class Resp:
    def __init__(self, code: int, text: str):
        self.status_code = code
        self.text = text

    def json(self):
        return json.loads(self.text)


class FakeSession:
    def __init__(self, script):
        self.script = list(script)
        self.calls: list[str] = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append(url.split("/models/")[1].split(":")[0])
        return self.script.pop(0) if len(self.script) > 1 else self.script[0]


def translator(script):
    cfg = types.SimpleNamespace(
        provider="gemini", gemini_api_key="test", gemini_model="gemini-flash-lite-latest",
        proxy=None, workdir="/tmp/selftest-translate",
    )
    os.makedirs(cfg.workdir, exist_ok=True)
    t = Translator(cfg)
    t._local.session = FakeSession(script)
    return t


def main() -> int:
    os.environ["TRANSLATE_RPM"] = "0"          # pacing is checked separately
    os.environ["TRANSLATE_429_BUDGET"] = "2"   # do not sit out a real budget here
    os.environ["TRANSLATE_ROUNDS"] = "2"

    # a burst refusal parks that model briefly and the next model answers
    t = translator([Resp(429, BURST), Resp(200, OK)])
    out = t._gemini(["hi"])
    check("a burst 429 moves to the next model and still answers", out == ["مرحبا"])
    check("a burst 429 cools the model instead of retiring it",
          t._cooling("gemini-flash-lite-latest") and not getattr(t, "_dead_models", set()))
    check("a cooling model is skipped by the model list",
          "gemini-flash-lite-latest" not in t._live_models())
    t._cool_until["gemini-flash-lite-latest"] = time.time() - 1
    check("a cooled model comes back when its time is up",
          "gemini-flash-lite-latest" in t._live_models())

    # the day is spent on every model: fail inside the budget, and only for a while
    t2 = translator([Resp(429, DAY)])
    started = time.time()
    raised = False
    try:
        t2._gemini(["hi"])
    except RuntimeError:
        raised = True
    check("every model refusing raises instead of hanging", raised,
          "%.1fs" % (time.time() - started))
    check("the engine is marked down for a while, not forever",
          t2._gemini_down and 0 < t2._gemini_down_until - time.time() <= 121)
    check("a day refusal does not retire the model name",
          not getattr(t2, "_dead_models", set()))

    # a 404 does retire the name, because the key cannot call it at all
    t3 = translator([Resp(404, "{}")])
    t3._mark_dead("gemini-2.5-flash", Resp(404, "{}"))
    check("a 404 retires the model name", "gemini-2.5-flash" in t3._dead_models)

    # the pace holds calls to the budget instead of firing them at once
    os.environ["TRANSLATE_RPM"] = "3"
    t4 = translator([Resp(200, OK)])
    t4._pace_times = []
    t0 = time.time()
    for _ in range(3):
        t4._pace()
    fast = time.time() - t0
    check("three calls inside the budget do not wait", fast < 1.0, "%.2fs" % fast)

    # pages asking together share one call, and every line comes back in order
    sent: list[int] = []

    def send(items):
        sent.append(len(items))
        time.sleep(0.1)
        return ["ar:" + str(i["line"]) for i in items]

    co = _Coalescer(send, window=1.0, max_items=40)
    results: dict[int, list] = {}

    def worker(k: int) -> None:
        results[k] = co.ask([{"line": "%d-%d" % (k, i)} for i in range(10)])

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    check("four pages of ten lines leave as one call", sent == [40], str(sent))
    check("every page gets its own lines back in order",
          all(results[k] == ["ar:%d-%d" % (k, i) for i in range(10)] for k in range(4)))

    print()
    if FAILS:
        print("%d check(s) failed: %s" % (len(FAILS), ", ".join(FAILS)))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
