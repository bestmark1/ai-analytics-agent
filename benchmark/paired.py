# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb>=1.2"]
# ///
"""Business v1 local paired evaluation."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import business as b
import pilot

PORT = 11434
OPTIONS = dict(temperature=0.3, num_ctx=16384, num_predict=400)
TOOLS = [t for t in pilot.tool_definitions() if t["function"]["name"] == "query_ro"]
ARMS = ("without", "with")


def manifest():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{PORT}/api/tags", timeout=5) as response:
        digest = next(
            m["digest"]
            for m in json.load(response)["models"]
            if m["name"] == pilot.MODEL
        )
    paths = [
        pilot.SKILL,
        Path(__file__),
        Path(b.__file__),
        Path(pilot.__file__),
        *sorted((pilot.ROOT / "scripts").glob("*.py")),
    ]
    return dict(
        model=pilot.MODEL,
        digest=digest,
        options=OPTIONS,
        turns=pilot.MAX_TURNS,
        seeds=[701, 702, 703],
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )


def solve(case, arm, seed, db, metrics):
    messages = [
        dict(
            role="system",
            content=(pilot.SKILL.read_text() if arm == "with" else "") + "\n" + b.DOC,
        ),
        dict(role="user", content=case.question),
    ]
    trace = []
    asked = ""
    answer = {}
    calls = 0
    error = None
    try:
        for _ in range(pilot.MAX_TURNS):
            message = pilot.request_model(
                pilot.MODEL,
                messages,
                PORT,
                tools=TOOLS,
                options=OPTIONS | dict(seed=seed),
            )
            calls += 1
            messages.append(message)
            tools = message.get("tool_calls") or []
            if not tools:
                try:
                    content = json.loads(message.get("content") or "")
                except json.JSONDecodeError:
                    break
                if not isinstance(content, dict):
                    break
                answer = content
                if (
                    answer.get("action") == "ask"
                    and not asked
                    and case.reply
                    and answer.get("why")
                ):
                    asked = answer.get("code") or "unspecified"
                    if asked == case.code:
                        messages.append(dict(role="user", content=case.reply))
                        answer = {}
                        continue
                break
            for tool in tools[:4]:
                fn = tool["function"]
                name = fn["name"]
                args = fn.get("arguments", {})
                result = (
                    pilot.call_tool(name, args, db, metrics=metrics)
                    if name == "query_ro"
                    else {"status": "ERROR", "reason": "Unknown tool"}
                )
                trace.append((name, args, result))
                messages.append(
                    dict(
                        role="tool",
                        tool_name=name,
                        content=json.dumps(result, ensure_ascii=False),
                    )
                )
                if result.get("status") == "ERROR" and result.get(
                    "reason", ""
                ).startswith("Tool "):
                    raise RuntimeError("tool infrastructure")
    except (OSError, RuntimeError, StopIteration, json.JSONDecodeError) as exc:
        error = type(exc).__name__
    return dict(
        calls=calls,
        error=error,
        trace=trace,
        messages=messages[1:],
        answer=answer,
        grade=b.grade(case, answer, trace, asked),
    )


def run(out, trial):
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    frozen = manifest()
    (out / "manifest.json").write_text(json.dumps(frozen, indent=2))
    db, metrics = b.fixture(out)
    cases = b.TRAIN if trial else b.CASES
    with (out / "traces.jsonl").open("x") as log:
        for i, case in enumerate(cases):
            for rep, seed in enumerate(frozen["seeds"][: 1 if trial else 3]):
                for arm in ARMS[:: 1 if (i + rep) % 2 == 0 else -1]:
                    if manifest() != frozen:
                        raise RuntimeError("Version drift")
                    row = solve(case, arm, seed, db, metrics) | dict(
                        i=i, arm=arm, rep=rep
                    )
                    print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
                    print(
                        i,
                        rep,
                        arm,
                        row["calls"],
                        len(row["trace"]),
                        row["error"],
                        flush=True,
                    )
                    if row["error"]:
                        raise RuntimeError("Infrastructure failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    run(args.out, args.trial)
