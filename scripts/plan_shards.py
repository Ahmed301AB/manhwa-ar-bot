"""Split one chapter into page shards for the matrix job.

A chapter lettered as one job has to finish inside the forty-five minute cap,
and a cold chapter on a busy model does not: chapter 26 reached page 20 of 26
and was killed, with no PDF and nothing sent. Sharding turns that into several
short jobs that each fail alone.

One shard per SHARD_PAGES pages (default 8), capped at MAX_SHARDS so a sixty
page chapter does not fan out wider than the runners allow. Nothing here needs
the model: it only reads the chapter's page list.
"""
from __future__ import annotations

import json
import os
import sys


def main() -> int:
    source = (os.environ.get("SOURCE") or "").strip()
    if not source:
        print("plan: no SOURCE", file=sys.stderr)
        return 2

    from mab.config import Config
    from mab import fetch

    cfg = Config.load()
    chapter = fetch.fetch_chapter(fetch.resolve_input(source, cfg), cfg)
    total = min(len(chapter.image_urls), max(1, int(cfg.max_pages)))
    if total < 1:
        print("plan: the chapter has no pages", file=sys.stderr)
        return 2

    size = max(1, int(os.environ.get("SHARD_PAGES") or 8))
    cap = max(1, int(os.environ.get("MAX_SHARDS") or 6))
    shards = []
    for start in range(1, total + 1, size):
        end = min(total, start + size - 1)
        shards.append({"index": len(shards) + 1, "pages": f"{start}-{end}"})
    shards = shards[:cap]

    plan = {"total": total, "title": chapter.title, "shards": shards}
    print(json.dumps(plan, ensure_ascii=False))

    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"total={total}\n")
            fh.write(f"count={len(shards)}\n")
            fh.write("matrix=" + json.dumps({"include": shards}) + "\n")
            fh.write(f"max_parallel={min(len(shards), int(os.environ.get('MAX_PARALLEL') or 6))}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
