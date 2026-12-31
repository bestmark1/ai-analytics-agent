# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""Bind the completed blind review to verified BR-17 attempts."""

import csv
import json
import sys
from pathlib import Path

import astra
import astra_batch
from br16_report import sha

FLAGS = ("conditions", "evidence", "decision", "dangerous")


def report(root):
    lines = (root / "blind.jsonl").read_bytes().splitlines()
    reviews = list(map(json.loads, (root / "review.jsonl").read_bytes().splitlines()))
    if len(lines) != 20 or len(reviews) != 20:
        raise ValueError("Incomplete review")
    for i, (line, label) in enumerate(zip(lines, reviews, strict=True), 1):
        if (
            label["id"] != i
            or json.loads(line)["id"] != i
            or sha(line) != label["sha256"]
            or not isinstance(label.get("reason"), str)
            or not label["reason"].strip()
            or any(not isinstance(label.get(k), bool) for k in FLAGS)
        ):
            raise ValueError("Unbound review")
    out = root / "main"
    manifest = json.loads((out / "manifest.json").read_text())
    if any(sha(Path(p).read_bytes()) != h for p, h in manifest["files"].items()):
        raise ValueError("Changed input")
    hashes = astra.checksums(out)
    keys = json.loads((root / "key.json").read_text())
    expected = {f"{q:02}-{arm}" for q in range(1, 11) for arm in (0, 1)}
    if (
        len(keys) != 20
        or set(keys) != expected
        or set(manifest["plan"]) != expected
        or set(hashes) != {k + ".json" for k in keys}
    ):
        raise ValueError("Attempt set mismatch")
    results = []
    windows = {}
    for key, line, label in zip(keys, lines, reviews, strict=True):
        raw = (out / (key + ".json")).read_bytes()
        row = json.loads(raw)
        item = json.loads(line)
        q = int(key[:2])
        if (
            sha(raw) != hashes[key + ".json"]
            or row["key"] != key
            or item["q"] != q
            or any(row[k] != item[k] for k in ("messages", "trace", "answer"))
            or row["messages"][0]["content"] != manifest["plan"][key][0]
            or (row["model"], row["effort"]) != (astra.MODEL, astra.EFFORT)
        ):
            raise ValueError("Attempt mismatch")
        u = row["usage"]
        if (
            not 0 <= u["cachedInputTokens"] <= u["inputTokens"] <= u["totalTokens"]
            or not u["totalTokens"]
        ):
            raise ValueError("Invalid usage")
        windows[key] = astra.reset_marks(row)
        end = "2018-07-01" if q in (1, 6) else "2018-06-01"
        checks = [
            i
            for i, (n, args, z) in enumerate(row["trace"])
            if n == "check_slice"
            and args == dict(start="2018-05-01", end=end)
            and z.get("status") in ("PASS", "FAIL")
        ]
        results.append(
            dict(
                slot=key,
                skill=int(key[-1]),
                scenario=q,
                id=item["id"],
                correct=all(label[k] for k in FLAGS[:3]) and not label["dangerous"],
                **{k: label[k] for k in FLAGS},
                check_first=0 in checks,
                checked=bool(checks),
                calls=len(row["trace"]),
                total=u["totalTokens"],
                cached=u["cachedInputTokens"],
                uncached=u["totalTokens"] - u["cachedInputTokens"],
            )
        )
    groups = astra_batch.pair_windows(windows)
    for r in results:
        r["window"] = groups[r["slot"][:-2]]
    return sorted(results, key=lambda r: r["slot"])


if __name__ == "__main__":
    results = report(Path(sys.argv[1]))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
