# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb>=1.2"]
# ///
"""Business v2 via isolated Codex threads on a ChatGPT session."""

import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import tempfile

import business_v2 as b
import business_v3 as v3
import pilot

MODEL = "gpt-6.3-astra"
EFFORT = "medium"


class Server:
    def __init__(self, root):
        self.p = subprocess.Popen(
            [
                "codex",
                "app-server",
                "-c",
                'model_reasoning_effort="medium"',
                "--forced-login-method",
                "chatgpt",
            ],
            cwd=root,
            stdin=-1,
            stdout=-1,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.seq = 0
        self.request(
            "initialize",
            clientInfo={"name": "analytics_test", "version": "1"},
            capabilities={"experimentalApi": True},
        )
        self.send(method="initialized")

    def send(self, **data):
        print(json.dumps(data), file=self.p.stdin, flush=True)

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("Server disconnected")
        return json.loads(line)

    def request(self, method, **params):
        self.seq += 1
        self.send(id=self.seq, method=method, params=params)
        while True:
            msg = self.read()
            if msg.get("id") == self.seq:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]

    def limits(self):
        data = self.request("account/rateLimits/read")["rateLimits"]
        return {
            k: data[k]
            for k in (
                "primary",
                "secondary",
                "spendControlReached",
                "rateLimitReachedType",
            )
        }

    def solve(self, case, skill, fixtures, row):
        system, user = b.context(case, skill, fixtures)
        tools = [
            dict(
                type="function",
                name=f["name"],
                description=f["description"],
                inputSchema=f["parameters"],
                deferLoading=False,
            )
            for f in (t["function"] for t in b.tools())
        ]
        meta = self.request(
            "thread/start",
            model=MODEL,
            ephemeral=True,
            isolatedDynamicTools=True,
            environments=[],
            selectedCapabilityRoots=[],
            baseInstructions=system["content"],
            developerInstructions="Используй только предоставленные инструменты. Ответь на русском.",
            dynamicTools=tools,
        )
        row["model"] = meta["model"]
        row["effort"] = meta.get("reasoningEffort")
        if row["model"] != MODEL or row["effort"] != EFFORT:
            raise RuntimeError((row["model"], row["effort"]))
        thread = meta["thread"]["id"]
        text = user["content"]
        for turn in range(2):
            row["messages"].append({"role": "user", "content": text})
            self.request(
                "turn/start",
                threadId=thread,
                effort=EFFORT,
                input=[dict(type="text", text=text)],
            )
            answer = ""
            while True:
                msg = self.read()
                method = msg.get("method")
                data = msg.get("params", {})
                if method == "item/tool/call":
                    name, args = data["tool"], data["arguments"]
                    if len(row["trace"]) >= 28:
                        raise RuntimeError("Tool limit")
                    result = pilot.call_tool(
                        name,
                        args,
                        fixtures[case.fixture],
                        metrics=b.METRICS,
                        ab_options=b.AB_OPTIONS,
                    )
                    row["trace"].append([name, args, result])
                    self.send(
                        id=msg["id"],
                        result=dict(
                            success=True,
                            contentItems=[
                                dict(
                                    type="inputText",
                                    text=json.dumps(result, ensure_ascii=False),
                                )
                            ],
                        ),
                    )
                elif "id" in msg:
                    raise RuntimeError(method)
                elif method == "thread/tokenUsage/updated":
                    row["usage"] = data["tokenUsage"]["total"]
                elif (
                    method == "item/completed"
                    and data["item"]["type"] == "agentMessage"
                ):
                    answer = data["item"]["text"]
                    row["messages"].append({"role": "assistant", "content": answer})
                elif method == "turn/completed":
                    if data["turn"]["status"] != "completed":
                        raise RuntimeError(str(data["turn"].get("error"))[:350])
                    break
            try:
                decoded = json.loads(answer)
            except ValueError:
                decoded = {}
            row["answer"] = decoded if isinstance(decoded, dict) else {}
            if turn or not case.accepts_ask(row["answer"]):
                break
            text = case.reply


ARMS = (False, True, "short")


def cases_for(mode):
    if mode in ("warmup", "trial"):
        return b.TRAIN
    return v3.CASES if mode == "br11" else b.CASES


def schedule(mode):
    if mode in ("br11", "warmup"):
        for rep in range(3 if mode == "br11" else 1):
            for i in range(len(cases_for(mode))):
                for position in range(3):
                    # Rotate each question through all positions and alternate direction.
                    arm = (i + rep + (1 if i % 2 == 0 else -1) * position) % 3
                    yield rep, i + 1, ARMS[arm]
        return
    ids = {
        "seven": (1, 8, 11, 16, 23, 26, 31),
        "trial": range(1, len(b.TRAIN) + 1),
        "main": range(1, len(b.CASES) + 1),
    }[mode]
    for rep in range(3 if mode == "main" else 1):
        for index, number in enumerate(ids):
            for arm in range(2):
                yield rep, number, bool((rep + index + arm) % 2)


def slots(mode):
    return [f"{r+1}-{n:02d}-{ARMS.index(skill)}" for r, n, skill in schedule(mode)]


def manifest(mode):
    paths = [
        Path(__file__),
        Path(__file__).with_name("astra_score.py"),
        Path(__file__).with_name("astra_batch.py"),
        Path(__file__).with_name("hidden_checks.py"),
        Path(b.__file__),
        Path(pilot.__file__),
        pilot.SKILL,
        b.SHORT,
        b.METRICS,
        *sorted((pilot.ROOT / "scripts").glob("*.py")),
    ]

    if mode in ("br11", "warmup"):
        paths.extend(
            [
                Path(v3.__file__),
                Path(__file__).with_name("br11_report.py"),
                Path(__file__).with_name("br11.md"),
            ]
        )
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return dict(
        mode=mode,
        slots=slots(mode),
        model=MODEL,
        effort=EFFORT,
        cli=subprocess.check_output(["codex", "--version"], text=True).strip(),
        files=files,
        scorer_sha256=files["astra_score.py"],
    )


def freeze(root, mode):
    out = root / mode
    out.mkdir(exist_ok=True)
    path = out / "manifest.json"
    expected = manifest(mode)
    if not path.exists():
        if any(out.glob("*.json*")) or (
            (
                mode == "main"
                and any(
                    (root / m / "manifest.json").exists() for m in ("trial", "seven")
                )
            )
            or (mode == "br11" and (root / "warmup" / "manifest.json").exists())
        ):
            raise RuntimeError("Missing manifest for existing experiment")
        with path.open("x") as stream:
            json.dump(expected, stream)
        (out / "checksums.jsonl").touch(exist_ok=False)
    elif json.loads(path.read_text()) != expected:
        raise RuntimeError("Changed manifest")
    return expected


def reset_marks(row):
    return tuple(
        (row.get(stage, {}).get("primary") or {}).get("resetsAt")
        for stage in ("before", "after")
    )


def record(path, data, *, reserved=False):
    # Write the digest of the bytes we produced, never re-sign a file on resume.
    with path.open("wb" if reserved else "xb") as stream:
        stream.write(data)
    entry = {"file": path.name, "sha256": hashlib.sha256(data).hexdigest()}
    with (path.parent / "checksums.jsonl").open("r+") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX)
        journal.seek(0, 2)
        journal.write(json.dumps(entry) + "\n")
        journal.flush()


def save_attempt(dest, row):
    record(dest, json.dumps(row, ensure_ascii=False).encode(), reserved=True)


def checksums(out):
    journal = out / "checksums.jsonl"
    if not journal.is_file():
        raise RuntimeError("Missing checksum journal")
    entries = {}
    try:
        for line in journal.read_text().splitlines():
            item = json.loads(line)
            name = item["file"]
            if name in entries:
                raise RuntimeError("Duplicate checksum: " + name)
            entries[name] = item["sha256"]
    except (KeyError, ValueError, TypeError) as exc:
        raise RuntimeError("Invalid checksum journal") from exc
    return entries


def completed(out, plan):
    cases = cases_for(plan["mode"])
    allowed = set(plan["slots"])
    windows = {}
    hashes = checksums(out)
    expected_files = {f"{key}.json" for key in allowed}
    artifacts = {"blind.jsonl", "key.jsonl", "labels.jsonl"}
    actual = {p.name for p in out.glob("*.json*")} - {
        "manifest.json",
        "checksums.jsonl",
    }
    if actual != hashes.keys() or not actual <= expected_files | artifacts:
        raise RuntimeError("Missing or unexpected slot checksum")
    for name, digest in hashes.items():
        path = out / name
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError("Inspect slot checksum: " + name)
        if name in artifacts:
            continue
        key = path.stem
        row = json.loads(data)
        if (
            key not in allowed
            or row.get("mode") != plan["mode"]
            or row.get("key") != key
            or "error" in row
            or row.get("model") != MODEL
            or row.get("effort") != EFFORT
            or not row.get("messages")
            or row["messages"][0]
            != {"role": "user", "content": cases[int(key.split("-")[1]) - 1].question}
            or not isinstance(row.get("answer"), dict)
            or row.get("skill") != ARMS[int(key[-1])]
            or not isinstance(row.get("skill"), type(ARMS[int(key[-1])]))
        ):
            raise RuntimeError("Inspect slot " + key)
        windows[key] = reset_marks(row)
    seen = artifacts.intersection(hashes)
    if seen and (
        not {"blind.jsonl", "key.jsonl"} <= seen or len(windows) != len(allowed)
    ):
        raise RuntimeError("Incomplete blind checksums")
    return windows


def run(root, mode):
    with (root / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main = freeze(root, "main")
        frozen = main if mode == "main" else freeze(root, mode)
        run_slots(root, mode, frozen, main)


def run_slots(root, mode, frozen, main):
    out = root / mode
    cases = b.TRAIN if mode == "trial" else b.CASES
    done = completed(out, frozen)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        fixtures = b.prepare(Path(tmp))
        for rep, number, skill in schedule(mode):
            case = cases[number - 1]
            key = f"{rep+1}-{number:02d}-{int(skill)}"
            dest = out / (key + ".json")
            if key in done:
                continue
            if (
                manifest(mode) != frozen
                or json.loads((out / "manifest.json").read_text()) != frozen
                or json.loads((root / "main/manifest.json").read_text()) != main
            ):
                raise RuntimeError("Changed manifest")
            server = Server(root)
            row = dict(key=key, mode=mode, trace=[], messages=[], skill=skill)
            start = time.monotonic()
            try:
                row["before"] = server.limits()
                print(key, row["before"], flush=True)
                if (
                    row["before"]["rateLimitReachedType"]
                    or row["before"]["spendControlReached"]
                ):
                    return
                with dest.open("x") as marker:
                    json.dump({"key": key, "error": "Unconfirmed attempt"}, marker)
                try:
                    server.solve(case, skill, fixtures, row)
                    row["seconds"] = round(time.monotonic() - start, 2)
                    row["after"] = server.limits()
                except Exception as exc:
                    row["error"] = str(exc)
                    raise
                finally:
                    save_attempt(dest, row)
                print(
                    key,
                    row["seconds"],
                    len(row["trace"]),
                    row.get("usage"),
                    row["after"],
                    flush=True,
                )
            finally:
                server.p.terminate()
                server.p.wait(timeout=10)


if __name__ == "__main__":
    if sys.argv[2] not in ("trial", "main", "seven"):
        raise SystemExit("Pass directory and trial, seven or main")
    run(Path(sys.argv[1]), sys.argv[2])
