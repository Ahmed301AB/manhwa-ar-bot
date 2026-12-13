"""Offline checks for the parts of the translator that decide when to wait.

No network and no model call: every response is faked, so this runs anywhere and
costs nothing. Run it after touching the retry, cooldown, pacing, coalescing or
provider code:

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

# the provider table is built when mab.providers is imported, so a pool's own
# variables have to be in place first: a groq entry with no base URL is a pool
# that cannot be used at all
os.environ.setdefault("GROQ_BASE_URL", "https://api.groq.test/openai/v1")
os.environ.setdefault("GROQ_API_KEY", "secret-key")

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
GEMINI_OK = json.dumps({"candidates": [{"content": {"parts": [{"text": json.dumps(["مرحبا"])}]}}]})
CHAT_OK = json.dumps({"choices": [{"message": {"content": json.dumps(["مرحبا"])}}]})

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
        self.bodies: list[dict] = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append(url)
        self.bodies.append(json or {})
        return self.script.pop(0) if len(self.script) > 1 else self.script[0]


def translator(script, provider="gemini"):
    cfg = types.SimpleNamespace(
        provider=provider, gemini_api_key="test", gemini_model="gemini-flash-lite-latest",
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

    # --- the gemini path, unchanged -----------------------------------------
    t = translator([Resp(429, BURST), Resp(200, GEMINI_OK)])
    first = t._live_models()[0]          # whatever the chain tries first
    out = t._gemini(["hi"])
    check("a burst 429 moves to the next model and still answers", out == ["مرحبا"],
          "first model was " + first)
    check("a burst 429 cools the model instead of retiring it",
          t._cooling(first) and not getattr(t, "_dead_models", set()))
    check("a cooling model is skipped by the model list", first not in t._live_models())
    t._cool_until[t._ckey(first)] = time.time() - 1
    check("a cooled model comes back when its time is up", first in t._live_models())

    t2 = translator([Resp(429, DAY)])
    started = time.time()
    raised = False
    try:
        # the real entry point: a pool that refuses is judged there, which is
        # where "marked down for a while" is decided now that _gemini reports a
        # spent day as PoolFailed instead of acting on it itself
        t2._translate_chunk([{"line": "hi"}])
    except RuntimeError:
        raised = True
    check("every model refusing raises instead of hanging", raised,
          "%.1fs" % (time.time() - started))
    # a spent day is stronger than a mark-down: the pool leaves this chapter's
    # rotation on the spot (and a single-pool chain stops rather than hammering
    # it), while the model name itself is never retired for good
    check("a spent day takes the pool out of this chapter's rotation, not out of the table",
          t2._out("gemini") and not getattr(t2, "_dead_models", set()),
          "spent %s, retired %s" % (sorted(getattr(t2, "_spent", set())),
                                    sorted(getattr(t2, "_dead_models", set()))))
    check("a day refusal does not retire the model name",
          not getattr(t2, "_dead_models", set()))

    t3 = translator([Resp(404, "{}")])
    t3._mark_dead("gemini-2.5-flash", Resp(404, "{}"))
    check("a 404 retires the model name", t3._ckey("gemini-2.5-flash") in t3._dead_models)

    # --- the pace holds calls to a budget ----------------------------------
    os.environ["TRANSLATE_RPM"] = "3"
    t4 = translator([Resp(200, GEMINI_OK)])
    t0 = time.time()
    for _ in range(3):
        t4._pace()
    fast = time.time() - t0
    check("three calls inside the budget do not wait", fast < 1.0, "%.2fs" % fast)

    # --- pages asking together share one call -------------------------------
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

    # --- the sends overlap instead of queueing ------------------------------
    # Chapter 25 lost its whole forty-five minutes to thirty calls of about
    # seventy seconds each, run one after another by a single sender thread.
    # With four senders the same eight calls must take about two rounds.
    slow_sent: list[int] = []

    def slow_send(items):
        slow_sent.append(len(items))
        time.sleep(0.4)
        return ["ar:" + str(i["line"]) for i in items]

    co2 = _Coalescer(slow_send, window=0.2, max_items=10, parallel=4)
    res2: dict[int, list] = {}

    def worker2(k: int) -> None:
        res2[k] = co2.ask([{"line": "%d-%d" % (k, i)} for i in range(10)])

    t_start = time.time()
    threads = [threading.Thread(target=worker2, args=(k,)) for k in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    elapsed = time.time() - t_start
    check("eight pages ask in four parallel calls", len(slow_sent) == 8, str(slow_sent))
    check("their waits overlap instead of stacking", elapsed < 2.0, "%.2fs" % elapsed)
    check("every parallel page still gets its own lines",
          all(res2[k] == ["ar:%d-%d" % (k, i) for i in range(10)] for k in range(8)))

    # --- a provider added by environment alone ------------------------------
    os.environ.update({
        "TRANSLATE_RPM": "0",
        "TRANSLATE_BASE_URL": "https://api.example.test/v1",
        "TRANSLATE_MODEL": "test-model",
        "TRANSLATE_API_KEY": "secret-key",
    })
    other = translator([Resp(200, CHAT_OK)], provider="testprov")
    check("a provider named by environment resolves to a chat-completions spec",
          other._spec is not None and other._spec.kind == "openai")
    got = other._translate_chunk([{"line": "hi"}])
    check("that provider answers through the shared chat path", got == ["مرحبا"])
    url = other._local.session.calls[-1]
    check("it is called at its own base URL", url == "https://api.example.test/v1/chat/completions", url)
    body = other._local.session.bodies[-1]
    check("the request carries an output cap, so reasoning cannot eat the answer",
          body.get("max_tokens") == 4096, str(body.get("max_tokens")))

    # --- an object-mode pool has to be asked for an object ------------------
    # groq answered chapter 51 with HTTP 400 json_validate_failed on 35 calls:
    # response_format json_object was set, but the prompt still asked for a bare
    # JSON array, so the model answered an array and the service rejected it.
    os.environ.update({
        "TRANSLATE_RPM": "0",
        "GROQ_BASE_URL": "https://api.groq.test/openai/v1",
        "GROQ_API_KEY": "secret-key",
    })
    jm = translator([Resp(200, CHAT_OK)], provider="groq")
    check("a json-mode pool is recognised as one",
          jm._spec is not None and getattr(jm._spec, "json_mode", False), str(jm._spec))
    jm._translate_chunk([{"line": "hi"}])
    jbody = jm._local.session.bodies[-1]
    jmsg = (jbody.get("messages") or [{}])[0].get("content", "")
    check("an object-mode pool is asked for a JSON object in words",
          "JSON object" in jmsg and '{"lines"' in jmsg, jmsg[-100:])
    check("the request still carries json_object mode",
          jbody.get("response_format") == {"type": "json_object"}, str(jbody.get("response_format")))
    check("the same pool still answers", jm._translate_chunk([{"line": "hi"}]) == ["مرحبا"])

    # a request the pool refuses outright is not spent on the next batch
    JV = json.dumps({"error": {"message": "Failed to generate JSON. Please adjust your prompt.",
                               "code": "json_validate_failed", "failed_generation": "[]"}})
    refused = translator([Resp(400, JV)], provider="groq")
    rmsg = ""
    try:
        refused._translate_chunk([{"line": "hi"}])
    except RuntimeError as exc:
        rmsg = str(exc)
    check("a refused request names the pool and the status", "groq" in rmsg and "400" in rmsg, rmsg[:120])
    check("a refused request benches the pool instead of spending the next batch on it",
          refused._benched_until.get("groq", 0) > time.time(), str(refused._benched_until))
    check("the refusal reason survives into the message",
          "json_validate_failed" in rmsg, rmsg[:160])

    # a refusal belongs to the provider that gave it
    other._cool("test-model", 900)
    check("a refused model is cooled for its own provider", other._cooling("test-model"))
    check("another provider does not inherit that cooldown",
          not translator([Resp(200, GEMINI_OK)])._cooling("test-model"))

    # a rejected key says which variable to fix, and does not retry forever
    bad = translator([Resp(401, '{"error":{"message":"bad key"}}')], provider="testprov")
    msg = ""
    try:
        bad._translate_chunk([{"line": "hi"}])
    except RuntimeError as exc:
        msg = str(exc)
    check("a rejected key names the environment variable to fix",
          "TRANSLATE_API_KEY" in msg, msg[:80])

    print()
    if FAILS:
        print("%d check(s) failed: %s" % (len(FAILS), ", ".join(FAILS)))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
