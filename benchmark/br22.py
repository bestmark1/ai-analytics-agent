# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb", "pyyaml"]
# ///
"""Exercise the installed skill on BR-21 inputs without rerunning earlier arms."""

import argparse
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import br16
import br21
import pilot

GUIDES = {
    p.stem: p
    for p in (pilot.SKILL.parent / "references").glob("*.md")
    if p.stem != "BLUEPRINT"
}


class Analysis(br21.Analysis):
    @staticmethod
    def tools():
        return br21.Analysis.tools() + [
            br16.tool("read_" + k.replace("-", "_"), f"Read references/{k}.md")
            for k in GUIDES
        ]

    @staticmethod
    def call(case, env, name, **args):
        for k, path in GUIDES.items():
            if name == "read_" + k.replace("-", "_"):
                return {"guide": path.read_text()}
        return br21.Analysis.call(case, env, name, **args)


def run(root, src, verify):
    out = root / "main"
    out.mkdir(exist_ok=True)
    old = json.loads((src / "main/manifest.json").read_text())
    schedule = {k: v for k, v in br21.plan().items() if k.endswith("-1")}
    if any(old["plan"][k] != v for k, v in schedule.items()):
        raise ValueError("Changed questions")
    paths = [
        Path(__file__),
        Path(__file__).with_suffix(".md"),
        pilot.SKILL,
        *GUIDES.values(),
    ]
    for file, digest in old["files"].items():
        path = Path(file)
        if path == pilot.SKILL:
            continue
        if br16.digest(path) != digest:
            raise ValueError(f"Changed BR-21 input: {file}")
        paths.append(path)
    done = br16.freeze(out, paths, schedule)
    if not set(done) <= {k + ".json" for k in schedule}:
        raise ValueError("Unexpected attempts")
    print("Verified", len(done), flush=True)
    if verify:
        return
    for k, (question, kind, name) in schedule.items():
        if k + ".json" in done:
            continue
        env = SimpleNamespace(
            root=out,
            db=src / f"{name}.duckdb",
            config=src / "metrics.yaml",
            raw=src / name,
            work=root / ("import-" + k),
        )
        if kind == "setup":
            env.work.mkdir(exist_ok=True)
        if not br16.attempt(
            env, br16.Setup if kind == "setup" else Analysis, k, question
        ):
            return
    if len(br16.freeze(out, paths, schedule)) != len(schedule):
        raise ValueError("Incomplete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("src", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with (args.root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.src, args.verify_only)
