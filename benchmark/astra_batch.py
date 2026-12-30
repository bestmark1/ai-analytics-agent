# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb>=1.2"]
# ///
"""Resume frozen Astra comparison in bounded pairs. Never replay an uncertain slot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import hashlib
import secrets
from itertools import batched, islice, zip_longest
from pathlib import Path
import tempfile
import time

import astra
import pilot

TOTAL = len(astra.slots("main"))


def width(mode):
    return 3 if mode in ("warmup", "br11") else 2


def pending(done, mode="main"):
    keys = astra.slots(mode)
    for pair in batched(keys, width(mode), strict=True):
        missing = [k for k in pair if k not in done]
        if missing:
            yield missing


def available(limits, current_reset=None):
    return (
        not limits.get("spendControlReached")
        and not limits.get("rateLimitReachedType")
        and limits["secondary"]["usedPercent"] < 90
        and (current_reset is None or limits["primary"]["resetsAt"] == current_reset)
        and limits["primary"]["usedPercent"] < (90 if current_reset is None else 99)
    )


def verify(out):
    frozen = json.loads((out / "manifest.json").read_text())
    if frozen != astra.manifest(out.name):
        raise RuntimeError("Changed manifest")
    return astra.completed(out, frozen)


def json_lines(rows):
    return b"".join(
        json.dumps(row, ensure_ascii=False).encode() + b"\n" for row in rows
    )


def blind(root, mode="main"):
    out = root / mode
    keys = list(verify(out))
    if len(keys) != len(astra.slots(mode)):
        raise RuntimeError("Incomplete main run")
    secrets.SystemRandom().shuffle(keys)
    items = []
    mapping = []
    for index, key in enumerate(keys, 1):
        data = (out / (key + ".json")).read_bytes()
        row = json.loads(data)
        items.append(
            dict(
                id=index,
                question=int(key.split("-")[1]),
                messages=row["messages"],
                trace=row["trace"],
            )
        )
        mapping.append(dict(id=index, key=key, sha256=hashlib.sha256(data).hexdigest()))
    astra.record(out / "blind.jsonl", json_lines(items))
    astra.record(out / "key.jsonl", json_lines(mapping))


def save_labels(root, source, mode="main"):
    out = root / mode
    verify(out)
    lines = (out / "blind.jsonl").read_bytes().splitlines()
    pending = {
        json.loads(line)["id"]: hashlib.sha256(line).hexdigest() for line in lines
    }
    data = source.read_bytes()
    for line in data.splitlines():
        label = json.loads(line)
        if (
            not isinstance(label, dict)
            or not isinstance(label.get("id"), int)
            or isinstance(label.get("id"), bool)
            or (mode == "br11" and not isinstance(label.get("used_evidence"), bool))
            or not label.get("sha256")
            or label["sha256"] != pending.pop(label["id"], None)
            or not all(
                isinstance(label.get(k), bool)
                for k in ("explained", "disclosed_result", "recommended_launch")
            )
        ):
            raise ValueError("Invalid or unbound blind review")
    if pending:
        raise ValueError("Incomplete blind review")
    astra.record(out / "labels.jsonl", data)


def pair_windows(windows):
    return group_windows(windows, 2)


def group_windows(windows, size):
    groups = {}
    for group in sorted({key[:-2] for key in windows}):
        keys = [f"{group}-{arm}" for arm in range(size)]
        if not all(k in windows for k in keys):
            groups[group] = "pending"
            continue
        starts, ends = map(set, zip(*(windows[k] for k in keys)))
        if None in starts:
            groups[group] = "unknown"
        elif len(starts) == 1:
            groups[group] = "same"
        elif None in ends:
            groups[group] = "unknown"
        else:
            groups[group] = "converged" if len(ends) == 1 else "split"
    return groups


def progress(path, done):
    marker = "<!-- BR-AUTO -->"
    original = path.read_text()
    if original.count(marker) != 1:
        raise RuntimeError("Progress marker missing or duplicated")
    before, rest = original.split(marker)
    windows = pair_windows(done)
    pairs = sum(state != "pending" for state in windows.values())
    split = [key for key, state in windows.items() if state == "split"]
    converged = [key for key, state in windows.items() if state == "converged"]
    unknown = [key for key, state in windows.items() if state == "unknown"]
    status = f" Попыток {len(done)}/{TOTAL}, полных пар {pairs}/{TOTAL//2}. Осталось {TOTAL-len(done)} попыток."
    status += f" Разные окна: {len(split)}. Метки совпали после ответа: {len(converged)}. Окно неизвестно: {len(unknown)}."
    if split or unknown or converged:
        print(
            "Split pairs", split, "converged", converged, "unknown", unknown, flush=True
        )
    updated = before + marker + status + "\n" + rest.partition("\n")[2]
    if original != updated:
        if path.read_text() != original:
            raise RuntimeError("Backlog changed")
        path.write_text(updated)


def queue(root, count, first):
    backlog = pilot.ROOT / "BACKLOG.md"
    while True:
        done = verify(root / "main")
        progress(backlog, done)
        if len(done) == TOTAL:
            print("Complete", flush=True)
            return
        print("Queued", len(done), time.ctime(first), flush=True)
        time.sleep(max(0, first - time.time()))
        run(root, count)
        first = time.time() + 6 * 3600


def waves(done, count, workers, mode="main"):
    for group in batched(islice(pending(done, mode), count), workers):
        for row in zip_longest(*group):
            yield tuple(key for key in row if key is not None)


def attempt(root, fixtures, current_reset, key, mode="main"):
    out = root / mode
    server = astra.Server(root)
    try:
        limits = server.limits()
        print(key, limits, flush=True)
        if not available(limits, current_reset):
            print("Pause for limits")
            return None
        dest = out / (key + ".json")
        skill = astra.ARMS[int(key[-1])]
        row = dict(
            key=key, mode=mode, trace=[], messages=[], skill=skill, before=limits
        )
        with dest.open("x") as marker:
            json.dump({"key": key, "error": "Unconfirmed attempt"}, marker)
        start = time.monotonic()
        try:
            server.solve(
                astra.cases_for(mode)[int(key.split("-")[1]) - 1],
                skill,
                fixtures,
                row,
            )
            row["seconds"] = round(time.monotonic() - start, 2)
            row["after"] = server.limits()
        except Exception as exc:
            row["error"] = str(exc)
            raise
        finally:
            astra.save_attempt(dest, row)
        return key, astra.reset_marks(row)
    finally:
        server.p.terminate()
        server.p.wait(timeout=10)


def run(root, count, current_reset=None, workers=1, mode="main"):
    out = root / mode
    total = len(astra.slots(mode))
    with (root / "batch.lock").open("a") as lock, tempfile.TemporaryDirectory(
        dir=root
    ) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode in ("br11", "warmup"):
            if current_reset is not None:
                raise ValueError("BR-11 uses normal quota thresholds")
            astra.freeze(root, "br11")
            if mode == "warmup":
                astra.freeze(root, "warmup")
            else:
                warm = root / "warmup"
                if not (warm / "manifest.json").exists() or len(verify(warm)) != len(
                    astra.slots("warmup")
                ):
                    raise RuntimeError("Incomplete warmup")
                for key in astra.slots("warmup"):
                    sample = json.loads((warm / (key + ".json")).read_text())
                    if (
                        not sample.get("usage", {}).get("totalTokens")
                        or not sample["trace"]
                    ):
                        raise RuntimeError("Inspect warmup " + key)
        done = verify(out)
        print("Verified", len(done), flush=True)
        fixtures = (astra.v3 if mode == "br11" else astra.b).prepare(Path(tmp))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for group in waves(done, count, workers, mode):
                if verify(out) != done:
                    raise RuntimeError("Concurrent changes")
                jobs = [
                    pool.submit(attempt, root, fixtures, current_reset, key, mode)
                    for key in group
                ]
                saved = [job.result() for job in jobs]
                for item in saved:
                    if item is not None:
                        key, marks = item
                        done[key] = marks
                        print("Saved", key, len(done), f"/{total}", flush=True)
                if None in saved:
                    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--pairs", type=int, choices=range(1, TOTAL // 2 + 1), default=7
    )
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--queue-from", type=int)
    mode.add_argument("--current-reset", type=int)
    mode.add_argument("--blind", action="store_true")
    mode.add_argument("--labels", type=Path)
    mode.add_argument("--verify-only", action="store_true")
    parser.add_argument("--mode", choices=("main", "warmup", "br11"), default="main")
    args = parser.parse_args()
    if args.mode != "main" and (
        args.queue_from is not None or args.current_reset is not None
    ):
        parser.error("Normal limits only")
    if args.mode == "warmup" and (args.blind or args.labels):
        parser.error("Training is not scored")
    if args.blind or args.labels or args.verify_only:
        with (args.root / "batch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.blind:
                blind(args.root, args.mode)
            elif args.labels:
                save_labels(args.root, args.labels, args.mode)
            print("Verified", len(verify(args.root / args.mode)))
    elif args.queue_from:
        queue(args.root, args.pairs, args.queue_from)
    else:
        run(args.root, args.pairs, args.current_reset, args.workers, args.mode)
        done = verify(args.root / args.mode)
        if args.mode == "main":
            progress(pilot.ROOT / "BACKLOG.md", done)
        else:
            print(
                args.mode,
                len(done),
                len(astra.slots(args.mode)),
                group_windows(done, 3),
            )
