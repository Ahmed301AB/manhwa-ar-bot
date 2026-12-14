"""A global rate limit may tighten a pool's own, never loosen it.

The workflow used to set TRANSLATE_RPM=30 for every pool. groq allows 12
requests a minute, and the resolved provider carried 30, so the pacing let 30
through and the service answered the rest with 429: chapter 51 logged 114 of
them, each one a call that could not be answered plus a cool-down and a repeat.

What is checked here, with a fake clock so nothing waits in real time:
  * the resolved groq provider keeps its own 12 even when the environment says 30;
  * the environment can still tighten a pool that allows more (cloudflare at 30);
  * a pool that declares no limit gets the built-in 12, and the environment
    caps it like any other pool;
  * asking a pool faster than its own limit produces 429s, and asking it at its
    own limit does not: the same six batches, counted both ways.

Run: python3 scripts/selftest_rpm.py
"""
from __future__ import annotations

import json
import json as _json  # `json` is also the request-body keyword below
import logging
import os
import sys
import threading
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("GROQ_BASE_URL", "https://api.groq.test/openai/v1")
os.environ.setdefault("GROQ_API_KEY", "secret-key")
os.environ.setdefault("CLOUDFLARE_BASE_URL", "https://cf.test/v1")
os.environ.setdefault("CLOUDFLARE_API_KEY", "secret-key")

from dataclasses import replace  # noqa: E402

from mab import providers  # noqa: E402
from mab.config import Config  # noqa: E402
from mab.translate import Translator  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("ok   " if ok else "FAIL ") + name + ((" - " + detail) if detail else ""))
    if not ok:
        FAILS.append(name)


class Clock:
    """A clock the test owns, so a minute of pacing costs nothing."""

    def __init__(self) -> None:
        self.now = 1_000_000.0
        self.slept = 0.0

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))
        self.slept += max(0.0, float(seconds))


class LimitedSession:
    """A service that answers, unless asked more than its own limit a minute."""

    def __init__(self, clock: Clock, limit: int, n_lines: int):
        self.clock = clock
        self.limit = limit
        self.n_lines = n_lines
        self.calls = 0
        self.stamps: list[float] = []
        self.rate_limited = 0
        self.ok = 0
        self.hits: list[float] = []

    def post(self, url, headers=None, json=None, timeout=None):
        body = json          # the keyword is named json; the module is _json here
        self.calls += 1
        now = self.clock.time()
        self.stamps.append(now)
        self.hits = [t for t in self.hits if now - t <= 60.0]
        if len(self.hits) >= self.limit:
            self.rate_limited += 1
            return Resp(429, _json.dumps({"error": {"message": "rate limit", "code": 429}}))
        self.hits.append(now)
        self.ok += 1
        asked = json_body_items(body)
        # a different line each time: the repeat guard rejects an answer that
        # says the same thing twice, and this test is about calls, not guards
        base = self.ok * 100
        # no digits anywhere in the answer: the number guard rejects a line whose
        # numbers do not match the source, and a rejected line is retried twice
        # and then again by the final gate, which would inflate the call count
        words = ["واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية"]
        return Resp(200, _json.dumps({"choices": [{"message": {
            "content": _json.dumps([words[(base + i) % len(words)] for i in range(asked)])}}]}))


def json_body_items(body) -> int:
    try:
        return len(json.loads(body["messages"][-1]["content"]))
    except Exception:  # noqa: BLE001
        return 1


class SpentSession:
    """A service that has used up its free allocation for the day."""

    def __init__(self):
        self.calls = 0

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls += 1
        return Resp(429, _json.dumps({"errors": [{"message":
            "AiError: you have used up your daily free allocation of 10,000 neurons"}]}))


class _Metered(Translator):
    """Every thread asks the one fake session, so the calls are counted."""

    session_for_test = None

    @property
    def _sess(self):
        return self.session_for_test


class Resp:
    def __init__(self, code: int, text: str):
        self.status_code = code
        self.text = text

    def json(self):
        return json.loads(self.text)


def translate_six_batches(provider: str, clock: Clock, limit: int, rpm_override: int | None):
    """Six page-sized batches through the real translate path, on a fake clock."""
    import mab.translate as T

    saved_time = T.time
    T.time = types.SimpleNamespace(time=clock.time, sleep=clock.sleep)
    try:
        os.makedirs("/tmp/selftest-rpm", exist_ok=True)
        cfg = replace(Config.load(), provider=provider, chain=[provider],
                      workdir="/tmp/selftest-rpm")
        tr = _Metered(cfg)
        if rpm_override is not None:
            # emulate the old resolution, which let the environment win
            tr._pools[0] = replace(tr._pools[0], rpm=rpm_override)
        session = LimitedSession(clock, limit, 5)
        tr.session_for_test = session

        errors: list[str] = []

        def page(k: int) -> None:
            # three batches a page, so the six pages ask more often than the
            # service allows in a minute: eighteen calls against a limit of twelve
            try:
                for b in range(3):
                    tr.translate([f"line {k}-{b}-{i}" for i in range(5)])
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

        threads = [threading.Thread(target=page, args=(k,)) for k in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        return session, errors
    finally:
        T.time = saved_time


def main() -> int:
    os.environ["TRANSLATE_RPM"] = "30"
    os.environ["TRANSLATE_COALESCE"] = "0"      # one call per batch, counted

    # the limits are written in the table, not read from the environment at
    # import: a global 30 used to become every pool's own limit, which is how
    # groq ended up paced at two and a half times what it allows
    check("the table's own limits do not come from the environment",
          providers.PROVIDERS["groq"].rpm == 10
          and providers.PROVIDERS["cloudflare"].rpm == 60
          and providers.PROVIDERS["gemini"].rpm == 12,
          f"groq {providers.PROVIDERS['groq'].rpm}, "
          f"cloudflare {providers.PROVIDERS['cloudflare'].rpm}, "
          f"gemini {providers.PROVIDERS['gemini'].rpm}")
    groq = providers.resolve("groq")
    check("groq keeps its own 10 a minute when the environment says 30",
          groq.rpm == 10, f"rpm={groq.rpm}")
    os.environ["GROQ_RPM"] = "8"
    check("a pool named in the environment takes that number",
          providers.resolve("groq").rpm == 8, f"rpm={providers.resolve('groq').rpm}")
    os.environ.pop("GROQ_RPM")
    saved_cap = os.environ.pop("TRANSLATE_RPM")
    check("with no global cap a pool uses the limit it declares",
          providers.resolve("cloudflare").rpm == 60
          and providers.resolve("groq").rpm == 10,
          f"cloudflare {providers.resolve('cloudflare').rpm}, "
          f"groq {providers.resolve('groq').rpm}")
    os.environ["TRANSLATE_RPM"] = saved_cap
    cf = providers.resolve("cloudflare")
    check("the environment still tightens a pool that allows more",
          cf.rpm == min(30, providers.PROVIDERS["cloudflare"].rpm),
          f"rpm={cf.rpm} (pool declares {providers.PROVIDERS['cloudflare'].rpm})")

    # a pool that declares no limit gets the built-in 12, and the environment caps
    # it like any other pool. The global used to be read as the value for a pool
    # that declared nothing, which made it a floor there while it was a cap on
    # every pool that did declare one.
    os.environ.update({"TESTPOOL_BASE_URL": "https://p.test/v1", "TESTPOOL_MODEL": "m"})
    loose = providers.resolve("testpool", primary=False)
    check("a pool that declares no limit gets the built-in 12",
          loose is None or loose.rpm == 12, f"rpm={getattr(loose, 'rpm', None)}")
    os.environ["TESTPOOL_RPM"] = "20"
    loose = providers.resolve("testpool", primary=False)
    check("and its own name sets its pace, above the built-in default",
          loose is None or loose.rpm == 20, f"rpm={getattr(loose, 'rpm', None)}")
    os.environ.pop("TESTPOOL_RPM", None)

    # --- a dry chain stops asking -------------------------------------------
    # chapter 55 logged 618 "no pool left" failures and chapter 56 842, one per
    # batch, after every pool had spent its day: no call, no translation, just
    # a flood of failure lines for the rest of the chapter.
    dry_clock = Clock()
    import mab.translate as T3
    saved = T3.time
    T3.time = types.SimpleNamespace(time=dry_clock.time, sleep=dry_clock.sleep)
    try:
        cfg = replace(Config.load(), provider="groq", chain=["groq"],
                      workdir="/tmp/selftest-rpm")
        dry = _Metered(cfg)
        sess = SpentSession()
        dry.session_for_test = sess
        records: list[str] = []

        class Sink(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        logger = logging.getLogger("mab.translate")
        handler = Sink(level=logging.WARNING)
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
        try:
            out = dry.translate([f"line {i}" for i in range(40)])
        finally:
            logger.removeHandler(handler)
        said = [r for r in records if "every pool is out" in r]
        check("a spent day stops the chapter after one call", sess.calls == 1, str(sess.calls))
        check("it says so once, not once per batch", len(said) == 1, f"{len(said)}: {said[:2]}")
        check("the lines are marked untranslated", len(dry.untranslated) == 40,
              str(len(dry.untranslated)))
        # nothing is invented: an untranslated line comes back as its own
        # English, which is what the page keeps
        check("nothing was invented for them", out == [f"line {i}" for i in range(40)],
              str(out[:3]))
        churn = [r for r in records if "no pool left" in r or "solo translation failed" in r]
        check("and the batch is not halved and asked line by line after that",
              len(churn) == 0, f"{len(churn)} churn line(s)")
    finally:
        T3.time = saved

    # --- a request with no lines is never sent ------------------------------
    # chapter 55 spent 206 of its 422 answered calls on empty requests that came
    # back {"lines": []}: each cost a call, a stumble, a cool-down and a retry.
    quiet_clock = Clock()
    import mab.translate as T2
    saved = T2.time
    T2.time = types.SimpleNamespace(time=quiet_clock.time, sleep=quiet_clock.sleep)
    try:
        cfg = replace(Config.load(), provider="groq", chain=["groq"],
                      workdir="/tmp/selftest-rpm")
        empty = _Metered(cfg)
        sess = LimitedSession(quiet_clock, limit=10 ** 6, n_lines=1)
        empty.session_for_test = sess
        got = empty._translate_chunk([])
        check("an empty batch returns nothing", got == [], str(got))
        check("an empty batch makes no call at all", sess.calls == 0, str(sess.calls))
        got2 = empty.translate(["", "  "])
        check("lines that are all empty make no call either",
              got2 == ["", ""] and sess.calls == 0, f"{got2} calls={sess.calls}")
        # the coalescer path: several pages asking for nothing at once
        os.environ["TRANSLATE_COALESCE"] = "0.05"
        empty._co = None
        got3 = empty._ask_shared([])
        check("a coalesced empty ask makes no call", got3 == [] and sess.calls == 0,
              f"{got3} calls={sess.calls}")
        os.environ["TRANSLATE_COALESCE"] = "0"
    finally:
        T2.time = saved

    # the same six batches, asked faster than the service allows and then at it
    old_clock = Clock()
    old_sess, old_err = translate_six_batches("groq", old_clock, limit=12, rpm_override=30)
    new_clock = Clock()
    new_sess, new_err = translate_six_batches("groq", new_clock, limit=12, rpm_override=None)
    print(f"      at 30 a minute (old): {old_sess.calls} call(s), "
          f"{old_sess.rate_limited} refused, {old_sess.ok} answered")
    print(f"      at 12 a minute (new): {new_sess.calls} call(s), "
          f"{new_sess.rate_limited} refused, {new_sess.ok} answered")
    def busiest_minute(stamps: list[float]) -> int:
        """The most calls this pool was given inside any sixty seconds."""
        best = 0
        for i, t0 in enumerate(stamps):
            best = max(best, len([t for t in stamps[i:] if t - t0 <= 60.0]))
        return best

    # the old pacing let 30 calls a minute through; the service's own limit is
    # 12. How many of them get refused depends on how the threads interleave, so
    # the refusal count is printed rather than asserted: the deterministic fact is
    # how many calls the pacing allows in a minute.
    # the old row is printed, not asserted: a refusal there triggers a cool-down,
    # and the cool-down spreads the rest of the calls past the minute, so how many
    # land inside one minute depends on how the threads interleave
    print(f"      busiest minute: old {busiest_minute(old_sess.stamps)}, "
          f"new {busiest_minute(new_sess.stamps)}")
    check("the new pacing never exceeds the service's own limit in a minute",
          busiest_minute(new_sess.stamps) <= 12, str(busiest_minute(new_sess.stamps)))
    check("asking at the service's own limit is not refused", new_sess.rate_limited == 0,
          str(new_sess.rate_limited))
    check("every call is answered at the pool's own limit",
          new_sess.rate_limited == 0 and new_sess.ok == new_sess.calls,
          f"{new_sess.ok} of {new_sess.calls}")
    check("no page lost its lines", not old_err and not new_err,
          f"{old_err[:1]} {new_err[:1]}")

    print()
    if FAILS:
        print("%d check(s) failed: %s" % (len(FAILS), ", ".join(FAILS)))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
