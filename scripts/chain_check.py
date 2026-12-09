"""Ask every pool in the chain directly, then prove a spent pool hands over.

Two things are worth knowing before a chapter spends thirty-four minutes
finding them out: which pools can answer at all, and whether a pool whose daily
allowance is gone actually moves the batch to the next one instead of retrying
itself. The second is the whole point of a chain, and it is invisible in a
normal run until the day the first pool is spent.

Run it as a workflow step with TRANSLATE_CHAIN set. One line per pool, then one
line from the chain itself. Exits non-zero when the chain produced no Arabic.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mab.config import Config  # noqa: E402
from mab.translate import PoolSpent, Translator  # noqa: E402

LINES = [
    "Good morning.",
    "She is hurt, so she could not have gone far!",
    "Do not move.",
]


def has_arabic(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in text or "")


def main() -> int:
    cfg = Config.load()
    translator = Translator(cfg)
    print("chain:", " -> ".join(translator._chain))
    payload = [{"before": "", "line": line, "after": ""} for line in LINES]

    for i, name in enumerate(translator._chain):
        translator._pool = i
        spec = translator._pools[i]
        head = "pool %d/%d %s:" % (i + 1, len(translator._chain), name)
        if spec is None and name not in ("stub", "google_free", "none", "pollinations"):
            print(head, "not configured (no base URL, model or key)")
            continue
        try:
            out = translator._dispatch(payload, spec)
        except PoolSpent as exc:
            print(head, "OUT OF DAILY ALLOCATION:", exc.detail[:160])
            continue
        except Exception as exc:  # noqa: BLE001
            print(head, "failed:", str(exc)[:200])
            continue
        print(head, "answered", repr(out[:1]))

    # and now the thing that matters: from the top, with every pool still in
    # the chain, a spent pool has to hand the batch over by itself
    translator._spent.clear()
    translator._pool = 0
    translator.cache.clear()
    try:
        out = translator.translate(LINES)
    except Exception as exc:  # noqa: BLE001
        print("CHAIN FAILED:", exc)
        return 1
    print("chain answered by:", translator.pool)
    print("translated:", out)
    if not any(has_arabic(x) for x in out if isinstance(x, str)):
        print("CHAIN FAILED: no Arabic came back")
        return 1
    print("chain check ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
