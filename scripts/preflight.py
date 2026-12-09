"""One tiny call to the configured provider before the chapter starts.

A wrong base URL, a missing key, or a model that will not answer should cost
thirty seconds, not a forty-five minute job that ends with no PDF. This runs the
real translation path once, with one short line, and says plainly what came back.

With TRANSLATE_CHAIN set, every pool is listed with what it is missing, the line
goes to the first pool that can answer, and the pool that answered is printed:
a spent first account is a handover, not a failed preflight.

Exits non-zero only when no pool in the chain answered, so the job stops before
it has spent the chapter's time.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mab.config import Config  # noqa: E402
from mab.providers import LOCAL_ENGINES, resolve  # noqa: E402
from mab.translate import Translator  # noqa: E402

LINE = "She is hurt, so she could not have gone far!"


def main() -> int:
    cfg = Config.load()
    names = cfg.chain or [cfg.provider]
    print("chain:", " -> ".join(names))
    local_only = True
    for i, name in enumerate(names):
        spec = resolve(name, primary=(i == 0))
        if spec is None:
            if name in LOCAL_ENGINES:
                print("  %-14s built-in engine, no key needed" % name)
                local_only = False
            else:
                print("  %-14s not configured (no base URL, model or key)" % name)
            continue
        local_only = False
        print("  %-14s model: %s | %s" % (name, spec.model or "-", spec.problem() or "ready"))
    if local_only:
        print("this engine needs no preflight")
        return 0
    translator = Translator(cfg)
    try:
        out = translator._translate_chunk([{"before": "", "line": LINE, "after": ""}])
    except Exception as exc:  # noqa: BLE001
        print("PREFLIGHT FAILED:", exc)
        return 1
    print("answered by:", translator.pool)
    print("answer:", out)
    if not out or not any(isinstance(x, str) and x.strip() for x in out):
        print("PREFLIGHT FAILED: the provider answered with nothing")
        return 1
    print("preflight ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
