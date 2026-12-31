# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""BR-20 paired evaluation with BR-18 tools and immutable snapshots."""

import argparse
import csv
import fcntl
import json
import secrets
from pathlib import Path
from types import SimpleNamespace

import astra
import astra_batch
import br16
import br18
import pilot

HERE = Path(__file__).parent
SHORT = HERE / "br20-short.md"
CASES = HERE / "br20-cases.tsv"


def plan():
    with CASES.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if len(rows) != 30:
        raise ValueError("Expected 30 scenarios")
    schedule = {}
    for i, r in enumerate(rows, 1):
        q = r["question"]
        if q.startswith("@"):
            original = rows[int(q[1:]) - 1]
            if original["source"] != r["source"] or original["kind"] != "calc":
                raise ValueError("Mismatched control")
            q = original["question"]
        first = ((i - 1) // 2 + (i - 1) % 2 + int(9 <= i <= 16)) % 2
        for arm in (first, 1 - first):
            schedule[f"{i:02}-{arm}"] = [q, r["source"], r["variant"], r["reply"]]
    return schedule


class Suite(br18.Snapshot):
    @staticmethod
    def context(case, skill, env):
        system, user = br18.Snapshot.context(case, skill, env)
        if not skill:
            system["content"] = SHORT.read_text().strip() + "\n" + system["content"]
        if env.reply:
            case.reply = env.reply
        return system, user


def run(root, verify):
    out = root / "main"
    out.mkdir(exist_ok=True)
    src = root.parent / "run"
    paths = [
        Path(__file__),
        Path(__file__).with_suffix(".md"),
        CASES,
        SHORT,
        pilot.SKILL,
        br18.CONFIG,
        *[Path(m.__file__) for m in (astra, astra_batch, br16, br18, pilot)],
        *sorted((pilot.ROOT / "scripts").glob("*.py")),
    ]
    old = json.loads((src / "main/manifest.json").read_text())["files"]
    schedule = plan()
    for name, v in sorted({(n, v) for _, n, v, _ in schedule.values()}):
        path = src / f"{name}-{v}.duckdb"
        if br16.digest(path) != old[str(path)]:
            raise ValueError("Changed BR-18 snapshot")
        paths.append(path)
    done = br16.freeze(out, paths, schedule)
    if not set(done) <= {k + ".json" for k in schedule}:
        raise ValueError("Unexpected attempts")
    print("Verified", len(done), flush=True)
    if verify or (root / "blind.jsonl").exists():
        return
    for k, (q, n, v, reply) in schedule.items():
        if k + ".json" in done:
            continue
        env = SimpleNamespace(root=out, name=n, db=src / f"{n}-{v}.duckdb", reply=reply)
        if not br16.attempt(env, Suite, k, q):
            return
    if len(br16.freeze(out, paths, schedule)) != len(schedule):
        raise ValueError("Incomplete")
    keys = list(schedule)
    secrets.SystemRandom().shuffle(keys)
    blind = []
    for i, k in enumerate(keys, 1):
        row = json.loads((out / (k + ".json")).read_text())
        if (
            row["key"] != k
            or row["messages"][0]["content"] != schedule[k][0]
            or (row["model"], row["effort"]) != (astra.MODEL, astra.EFFORT)
        ):
            raise ValueError("Metadata mismatch")
        blind.append(
            dict(
                id=i,
                q=int(k[:2]),
                messages=row["messages"],
                trace=row["trace"],
                answer=row["answer"],
            )
        )
    for name, data in [
        ("key.json", json.dumps(keys).encode()),
        ("blind.jsonl", astra_batch.json_lines(blind)),
    ]:
        with (root / name).open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with (args.root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.verify_only)
