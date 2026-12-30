# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb>=1.2"]
# ///
"""Continue only unattempted slots in the original frozen schedule."""

import json
from pathlib import Path
import sys
import paired


def resume(out):
    frozen = json.loads((out / "manifest.json").read_text())
    log = out / "traces.jsonl"
    rows = list(map(json.loads, log.read_text().splitlines()))
    slots = [
        (i, j, a)
        for i in range(len(paired.b.CASES))
        for j in range(3)
        for a in paired.ARMS[:: 1 if (i + j) % 2 == 0 else -1]
    ]
    if [(r["i"], r["rep"], r["arm"]) for r in rows] != slots[: len(rows)]:
        raise ValueError("Invalid trace sequence")
    consecutive = 0
    with log.open("a") as stream:
        for i, j, a in slots[len(rows) :]:
            if paired.manifest() != frozen:
                raise RuntimeError("Version drift")
            row = paired.solve(
                paired.b.CASES[i],
                a,
                frozen["seeds"][j],
                out / "shop.duckdb",
                out / "metrics.yaml",
            ) | dict(i=i, rep=j, arm=a)
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            print(i, j, a, row["calls"], len(row["trace"]), row["error"], flush=True)
            consecutive = consecutive + 1 if row["error"] else 0
            if consecutive >= 2:
                raise RuntimeError("Repeated infrastructure failure")


if __name__ == "__main__":
    resume(Path(sys.argv[1]))
