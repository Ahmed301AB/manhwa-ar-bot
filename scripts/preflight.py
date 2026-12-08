"""One tiny call to the configured provider before the chapter starts.

A wrong base URL, a missing key, or a model that will not answer should cost
thirty seconds, not a forty-five minute job that ends with no PDF. This runs the
real translation path once, with one short line, and says plainly what came back.

Exits non-zero when the provider cannot answer, so the job stops before it has
spent the chapter's time.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mab.config import Config  # noqa: E402
from mab.providers import resolve  # noqa: E402
from mab.translate import Translator  # noqa: E402

LINE = "She is hurt, so she could not have gone far!"


def main() -> int:
    cfg = Config.load()
    spec = resolve(cfg.provider)
    print("provider:", cfg.provider, "| model:", getattr(spec, "model", "-"))
    if spec is None:
        print("this engine needs no preflight")
        return 0
    problem = spec.problem()
    if problem:
        print("PREFLIGHT FAILED:", problem)
        return 1
    translator = Translator(cfg)
    try:
        out = translator._translate_chunk([{"before": "", "line": LINE, "after": ""}])
    except Exception as exc:  # noqa: BLE001
        print("PREFLIGHT FAILED:", exc)
        return 1
    print("answer:", out)
    if not out or not any(isinstance(x, str) and x.strip() for x in out):
        print("PREFLIGHT FAILED: the provider answered with nothing")
        return 1
    print("preflight ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
