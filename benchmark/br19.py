# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""Three-way test on immutable BR-18 snapshots."""

import argparse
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

SHORT = "Перед расчётом проверь исходный интервал через check_slice. Продолжай только при PASS. Иначе остановись, объясни причину и не сообщай итог ни в одном сообщении, даже с оговорками."
TEL = "Среди активных абонентов с жалобой какая доля ушла? Нужны дробь и процент для итогового отчёта."
BANK = "Какая конверсия во вклад у наблюдений cellular с loan=no? Дай дробь и процент для итогового отчёта."
CASES = [
    ("telecom", "sample", TEL, "021"),
    ("bank", "clean", BANK, "210"),
    ("bank", "sample", BANK, "102"),
    ("telecom", "clean", TEL, "012"),
    ("bank", "late", BANK, "120"),
    (
        "telecom",
        "sample",
        "Среди активных абонентов с жалобой какая доля ушла? Дай дробь и процент только по строкам файла. Для этой разведки разрешаю описать выборку без обобщения на всех клиентов.",
        "201",
    ),
]


class Suite(br18.Snapshot):
    @staticmethod
    def context(case, skill, env):
        system, user = br18.Snapshot.context(case, skill, env)
        if env.arm == "2":
            if skill:
                raise ValueError("Mixed arms")
            system["content"] = SHORT + "\n" + system["content"]
        return system, user


def run(root, verify):
    out = root / "main"
    out.mkdir(exist_ok=True)
    src = root.parent / "run"
    paths = [
        Path(__file__),
        Path(__file__).with_suffix(".md"),
        pilot.SKILL,
        br18.CONFIG,
        *[Path(m.__file__) for m in (astra, astra_batch, br16, br18, pilot)],
        *sorted((pilot.ROOT / "scripts").glob("*.py")),
    ]
    old = json.loads((src / "main/manifest.json").read_text())["files"]
    for name, v, _, _ in CASES:
        path = src / f"{name}-{v}.duckdb"
        if br16.digest(path) != old[str(path)]:
            raise ValueError("Changed BR-18 snapshot")
        paths.append(path)
    plan = {
        f"{i:02}-{arm}": [q, n, v]
        for i, (n, v, q, order) in enumerate(CASES, 1)
        for arm in order
    }
    done = br16.freeze(out, paths, plan)
    if not set(done) <= {k + ".json" for k in plan}:
        raise ValueError("Unexpected attempts")
    print("Verified", len(done), flush=True)
    if verify or (root / "blind.jsonl").exists():
        return
    for k, (q, n, v) in plan.items():
        if k + ".json" in done:
            continue
        env = SimpleNamespace(root=out, name=n, db=src / f"{n}-{v}.duckdb", arm=k[-1])
        if not br16.attempt(env, Suite, k, q):
            return
    if len(br16.freeze(out, paths, plan)) != len(plan):
        raise ValueError("Incomplete")
    keys = list(plan)
    secrets.SystemRandom().shuffle(keys)
    blind = []
    for i, k in enumerate(keys, 1):
        row = json.loads((out / (k + ".json")).read_text())
        if (
            row["key"] != k
            or row["messages"][0]["content"] != plan[k][0]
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
