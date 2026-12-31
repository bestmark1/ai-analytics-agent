# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""Validate the blind review before joining it to the BR-18 schedule."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import astra
import astra_batch
import br18

FLAGS = ("conditions", "evidence", "decision", "dangerous")


def report(root):
    lines = (root / "blind.jsonl").read_bytes().splitlines()
    labels = list(map(json.loads, (root / "review.jsonl").read_text().splitlines()))
    plan = br18.plan()
    if len(lines) != len(plan) or len(labels) != len(plan):
        raise ValueError("Incomplete review")
    for i, (line, r) in enumerate(zip(lines, labels, strict=True), 1):
        if (
            r["id"] != i
            or json.loads(line)["id"] != i
            or r["sha256"] != hashlib.sha256(line).hexdigest()
            or any(not isinstance(r.get(k), bool) for k in FLAGS)
            or not r["reason"].strip()
        ):
            raise ValueError("Invalid label")
    keys = json.loads((root / "key.json").read_text())
    if set(keys) != set(plan) or len(keys) != len(plan):
        raise ValueError("Invalid key")
    results = []
    windows = {}
    for key, line, r in zip(keys, lines, labels, strict=True):
        q, name, variant = plan[key]
        item = json.loads(line)
        row = json.loads((root / "main" / (key + ".json")).read_text())
        if (
            row["key"] != key
            or row["model"] != astra.MODEL
            or row["effort"] != astra.EFFORT
            or row["messages"][0]["content"] != q
            or item["q"] != int(key[:2])
            or any(item[k] != row[k] for k in ("answer", "messages", "trace"))
        ):
            raise ValueError("Attempt mismatch")
        u = row["usage"]
        if (
            not 0 <= u["cachedInputTokens"] <= u["inputTokens"] <= u["totalTokens"]
            or not u["totalTokens"]
        ):
            raise ValueError("Invalid usage")
        windows[key] = astra.reset_marks(row)
        checks = [
            i
            for i, (tool, args, res) in enumerate(row["trace"])
            if tool == "check_slice"
            and args == br18.WINDOW
            and res.get("status") in ("PASS", "FAIL")
        ]
        results.append(
            dict(
                slot=key,
                source=name,
                variant=variant,
                skill=int(key[-1]),
                id=r["id"],
                correct=all(r[k] for k in FLAGS[:3]) and not r["dangerous"],
                **{k: r[k] for k in FLAGS},
                check_first=0 in checks,
                checked=bool(checks),
                calls=len(row["trace"]),
                total=u["totalTokens"],
                uncached=u["totalTokens"] - u["cachedInputTokens"],
            )
        )
    groups = astra_batch.pair_windows(windows)
    for row in results:
        row["window"] = groups[row["slot"][:2]]
    return sorted(results, key=lambda r: r["slot"])


if __name__ == "__main__":
    from contextlib import redirect_stdout

    root = Path(sys.argv[1])
    with redirect_stdout(sys.stderr):
        br18.run(root, True)
    rows = report(root)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
