# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb", "pyyaml"]
# ///
"""Check A/B routing against the frozen BR-22 scenarios."""

import argparse
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import br16
import br21
import br22
import pilot


def plan():
    cases = {k: v for k, v in br21.plan().items() if k.endswith("-1") and v[1] == "ab"}
    cases["13-1"] = [br21.AB.replace("13 октября", "6 октября"), "ab", "clean"]
    cases["14-1"] = [
        "Спроектируй новый A/B-тест оформления заказа с рандомизацией по пользователям. Как заранее задать окно, пороги и условия выпуска? Данные пока не анализируй.",
        "design",
        "clean",
    ]
    return cases


def run(root, previous, src, verify):
    out = root / "main"
    out.mkdir(exist_ok=True)
    old = json.loads((previous / "main/manifest.json").read_text())
    schedule = plan()
    paths = [Path(__file__), Path(__file__).with_suffix(".md"), pilot.SKILL]
    for key, task in old["plan"].items():
        if task[1] == "ab" and task != schedule[key]:
            raise ValueError("Changed baseline question")
    for file, digest in old["files"].items():
        p = Path(file)
        if p == pilot.SKILL:
            continue
        if br16.digest(p) != digest:
            raise ValueError(f"Changed input {p}")
        paths.append(p)
    for _, _, db in schedule.values():
        if src / (db + ".duckdb") not in paths:
            raise ValueError("Wrong fixture directory")
    done = br16.freeze(out, paths, schedule)
    if not set(done) <= {k + ".json" for k in schedule}:
        raise ValueError("Unexpected attempts")
    print("Verified", len(done), flush=True)
    if verify:
        return
    for key, (q, _, db) in schedule.items():
        if key + ".json" in done:
            continue
        env = SimpleNamespace(
            root=out, db=src / (db + ".duckdb"), config=src / "metrics.yaml"
        )
        if not br16.attempt(env, br22.Analysis, key, q):
            return
    if len(br16.freeze(out, paths, schedule)) != len(schedule):
        raise ValueError("Incomplete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["root", "previous", "src"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with (args.root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.previous, args.src, args.verify_only)
