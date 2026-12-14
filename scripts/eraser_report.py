"""Count what an eraser run did, from its own log.

The erase is the part of the pipeline that decides whether a balloon can be
lettered at all: a balloon whose English the erase cannot clear keeps its
English, and the draw refuses to put Arabic on top of it. That decision is
logged, and reading it back by hand is what this does.

  python -m mab.cli --images <chapter dir> --pages 3-4 --provider stub \
      --out /tmp/x.pdf --verbose > /tmp/run.log
  python scripts/eraser_report.py /tmp/run.log

The stub provider letters every line with a fixed Arabic sentence and needs no
model and no key, so any balloon left in English in such a run is an erase or a
draw failure and nothing else. That makes it the cheap way to measure a change
to the eraser: same pages, same numbers, about forty seconds a page.

What it prints per log:
  balloons, arabic, partial, english  - from the run's coverage line
  rollbacks      - balloons the draw refused and put back to English
  guard refusals - balloons refused because English ink survived inside them
  ink lost       - the gate's own warnings: pixels lost from a box it watched
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

COVERAGE = re.compile(
    r"coverage: blocks (\d+) translated (\d+) leftover (\d+) no_arabic (\d+) "
    r"sfx (\d+) no_bubble (\d+) credit (\d+) balloons (\d+) arabic (\d+) "
    r"partial (\d+) english (\d+) blank (\d+)")


def report(path: Path) -> dict:
    text = path.read_text("utf-8", errors="replace")
    m = COVERAGE.search(text)
    out = {
        "log": path.name,
        "balloons": int(m.group(8)) if m else 0,
        "arabic": int(m.group(9)) if m else 0,
        "partial": int(m.group(10)) if m else 0,
        "english": int(m.group(11)) if m else 0,
        "rollbacks": text.count("no arabic drawn, balloon rolled back"),
        "guard": text.count("px of english still inside the box"),
        "dirty": text.count("was not cleared, its english kept"),
        "ink_lost": text.count("INK LOST"),
        "over_english": text.count("lettered with") - text.count("lettered anyway"),
    }
    return out


def main(argv: list[str]) -> int:
    paths = [Path(a) for a in argv[1:]]
    if not paths:
        print(__doc__)
        return 2
    rows = [report(p) for p in paths]
    keys = ["balloons", "arabic", "partial", "english", "rollbacks", "guard",
            "dirty", "over_english", "ink_lost"]
    print(f'{"log":28}' + "".join(f"{k:>14}" for k in keys))
    for r in rows:
        print(f'{r["log"]:28}' + "".join(f'{r[k]:>14}' for k in keys))
    print()
    print("over_english is Arabic drawn with English still visible under it: a "
          "change that raises it is a failure, not a trade-off.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
