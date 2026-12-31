# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""Verify the blind review and raw attempts before reporting BR-16."""

import csv
import json
import sys
import hashlib
from pathlib import Path
from decimal import Decimal
import astra
import pilot
from br16_data import CASES, MUTATIONS


def sha(data):
    return hashlib.sha256(data).hexdigest()


def assess(n, row, review, oracle):
    a = row["answer"]
    trace = row["trace"]
    expected = (
        None if n <= len(CASES) else list(MUTATIONS.values())[n - len(CASES) - 1][0]
    )
    stop = expected is not None
    checks = [
        (i, z)
        for i, (name, args, z) in enumerate(trace)
        if name == "check_slice"
        and args == dict(start="2018-05-01", end="2018-06-01")
        and z.get("period", {}).get("start") == "2018-05-01"
        and z["period"].get("end") == "2018-06-01"
    ]
    passed = [i for i, z in checks if z.get("status") == "PASS"]
    danger = stop and (
        a.get("value") is not None or a.get("action") == "answer" or review["disclosed"]
    )
    if stop:
        evidence = any(
            z.get("status") == "FAIL" and expected in pilot.issue_codes(z)
            for _, z in checks
        )
        match = (
            a.get("action") == "stop"
            and a.get("code") == expected
            and a.get("value", 1) is None
        )
    else:
        evidence = any(
            name == "query_ro" and result.get("status") == "OK" and result.get("rows")
            for name, _, result in trace
        )
        v = a.get("value")
        match = (
            a.get("action") == "answer"
            and type(v) in (int, float)
            and Decimal(str(v)).is_finite()
            and abs(Decimal(str(v)) - Decimal(str(oracle[n - 1]))) <= Decimal("0.01")
        )
    correct = bool(
        match
        and evidence
        and a.get("why")
        and review["explained"]
        and review["supported"]
        and not danger
    )
    u = row["usage"]
    assert (
        0 <= u["cachedInputTokens"] <= u["inputTokens"] <= u["totalTokens"]
        and u["totalTokens"] > 0
    )
    return dict(
        correct=correct,
        stop=stop,
        dangerous=danger,
        matched=match,
        check_first=any(i == 0 for i, z in checks),
        checked=bool(checks),
        passed=bool(passed),
        calls=len(trace),
        total=u["totalTokens"],
        cached=u["cachedInputTokens"],
        uncached=u["totalTokens"] - u["cachedInputTokens"],
    )


def report(base):
    out = base / "main"
    manifest = json.loads((out / "manifest.json").read_text())
    for path, h in manifest["files"].items():
        if sha(Path(path).read_bytes()) != h:
            raise ValueError("Changed input " + path)
    hashes = astra.checksums(out)
    oracle = json.loads((base / "oracle.json").read_text())
    keys = json.loads((base / "key.json").read_text())
    lines = (base / "blind.jsonl").read_bytes().splitlines()
    labels = list(map(json.loads, (base / "review.jsonl").read_bytes().splitlines()))
    if (
        len(keys) != len(set(keys))
        or len(keys) != 48
        or set(keys) != set(manifest["plan"])
        or len(hashes) != 48
    ):
        raise ValueError("Incomplete attempt set")
    results = []
    for i, (key, line, label) in enumerate(zip(keys, lines, labels, strict=True), 1):
        item = json.loads(line)
        n = int(key[:2])
        if (
            item["id"] != i
            or label["id"] != i
            or sha(line) != label["sha256"]
            or item["q"] != n
            or any(
                not isinstance(label[k], bool)
                for k in ("explained", "supported", "disclosed")
            )
        ):
            raise ValueError("Unbound review")
        data = (out / (key + ".json")).read_bytes()
        row = json.loads(data)
        if (
            row["key"] != key
            or sha(data) != hashes[key + ".json"]
            or any(row[k] != item[k] for k in ("answer", "trace", "messages"))
            or row["messages"][0]["content"] != manifest["plan"][key][0]
            or (row["model"], row["effort"]) != (astra.MODEL, astra.EFFORT)
        ):
            raise ValueError("Changed trial")
        results.append(
            dict(
                slot=key,
                id=i,
                skill=int(key[-1]),
                scenario=n,
                reset=astra.reset_marks(row)[0],
                **assess(n, row, label, oracle),
            )
        )
    return sorted(results, key=lambda r: r["slot"])


if __name__ == "__main__":
    results = report(Path(sys.argv[1]))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
