"""A chapter's log says which lines stayed English, and why, without a rerun.

The count on its own was useless after the fact: working out why chapters 51-53
shipped with English in them meant counting failures by hand out of the run log.
So the end of a chapter names every leftover line with the reason it was
recorded, then one line carries the skip counters.

What is checked here:
  * every leftover line is named, in order, with its index and the total;
  * the reason a line was recorded survives into the log verbatim, including the
    difference between a gate reason and a line seen on the finished page;
  * the counters line carries the block, translated, skip and balloon numbers,
    each in its own slot, so a shift in the arguments cannot pass unnoticed;
  * a chapter with no leftovers prints the counters and no leftover line;
  * nothing here is a count the reader sees: the caption is untouched.

Run: python3 scripts/selftest_coverage_log.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mab.pipeline import Report, _log_coverage  # noqa: E402


def capture(rep: Report, left: list[str]) -> list[str]:
    records: list[str] = []

    class Sink(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    logger = logging.getLogger("mab.pipeline")
    handler = Sink(level=logging.WARNING)
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    try:
        _log_coverage(rep, left)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
    return records


def main() -> int:
    fails: list[str] = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not ok:
            fails.append(name)

    rep = Report()
    rep.blocks = 126
    rep.translated = 65
    rep.skipped_no_arabic = 3
    rep.skipped_sfx = 50
    rep.skipped_no_bubble = 4
    rep.skipped_credit = 1
    rep.balloons_total = 73
    rep.balloons_arabic = 65
    rep.balloons_partial = 2
    rep.balloons_english = 8
    rep.balloons_blank = 1
    left = [
        "p1: FIND HER QUICKLY!! (no arabic)",
        "p12: BAM (seen on the finished page)",
        "p13: WE ARE LEAVING (transliteration)",
    ]
    got = capture(rep, left)

    print("      log:")
    for line in got:
        print(f"        {line}")

    lefts = [r for r in got if r.startswith("left in English ")]
    coverage = [r for r in got if r.startswith("coverage: ")]

    check("one log line per leftover", len(lefts) == len(left), f"{len(lefts)} of {len(left)}")
    check("the leftovers are numbered against the total",
          lefts and lefts[0].startswith("left in English 1/3: ")
          and lefts[-1].startswith("left in English 3/3: "),
          lefts[0] if lefts else "none")
    check("the line's own text and reason survive verbatim",
          all(t in r for t, r in zip(left, lefts)), "; ".join(lefts))
    check("a gate reason and a sweep reason stay distinguishable",
          "(no arabic)" in lefts[0] and "(seen on the finished page)" in lefts[1],
          f"{lefts[0]} | {lefts[1]}")
    check("exactly one counters line", len(coverage) == 1, f"{len(coverage)}")
    line = coverage[0] if coverage else ""
    for name, value in (
        ("blocks", 126), ("translated", 65), ("leftover", 3), ("no_arabic", 3),
        ("sfx", 50), ("no_bubble", 4), ("credit", 1), ("balloons", 73),
        ("arabic", 65), ("partial", 2), ("english", 8), ("blank", 1),
    ):
        check(f"the counters line carries {name} {value}", f"{name} {value} " in line + " ",
              line)

    empty = capture(Report(), [])
    check("no leftovers means no leftover line",
          not [r for r in empty if r.startswith("left in English ")], f"{len(empty)} line(s)")
    check("the counters still print for a clean chapter",
          any(r.startswith("coverage: blocks 0 ") for r in empty), "; ".join(empty))

    print()
    if fails:
        print(f"FAILED: {len(fails)} check(s): {', '.join(fails)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
