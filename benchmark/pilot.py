# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb>=1.2", "numpy>=2", "pandas>=2.2"]
# ///
"""Run the same synthetic analytics tasks with and without the full skill."""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "benchmark/pilot.json"
METRICS = ROOT / "sandbox/metrics.yaml"
SKILL = ROOT / "skill/SKILL.md"
MODEL = "nimble:9b-q4_K_M"
MAX_TURNS = 7
CHECKED_METRIC_TOOLS = ("run_metric", "run_month_metric")
SQL_TOOLS = ("query_ro", *CHECKED_METRIC_TOOLS)
TOOLS = (
    ("check_slice", "Check [start, end). Omit metric for a general slice. Inspect check_scopes for coverage.", {"metric": str, "start": str, "end": str}, ("metric",)),
    ("query_ro", "Execute one read-only DuckDB SELECT. Set base_table for a join audit.", {"sql": str, "base_table": str}, ("base_table",)),
    (
        "run_metric",
        "Run the configured query for a metric over the exact [start, end) range, including preflight.",
        {"metric": str, "start": str, "end": str},
        (),
    ),
    ("run_ab", "Audit a SELECT for exp_checkout_v2 with columns user_id, variant and net_amount.", {"sql": str}, ()),
)


def tool_definitions(*, include_metric=False):
    return [
        {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "string"} for key in fields},
                "required": [key for key in fields if key not in optional],
                "additionalProperties": False,
            },
        }}
        for name, description, fields, optional in TOOLS if include_metric or name != "run_metric"
    ]


def call_tool(name, args, db, *, metrics=METRICS, max_rows=15, ab_options=()):
    definitions = {tool: (fields, optional) for tool, _, fields, optional in TOOLS}
    if name not in definitions or not isinstance(args, dict):
        return {"status": "ERROR", "reason": "Unknown or malformed tool call"}
    fields, optional = definitions[name]
    if (set(args) - set(fields) or set(fields) - set(optional) - set(args)
            or any(not isinstance(value, fields[key]) or len(value) > 12_000 for key, value in args.items())):
        return {"status": "ERROR", "reason": "Invalid tool arguments"}
    args_cli = [f"--{key.replace('_', '-')}={value}" for key, value in args.items()]
    script = "query_ro" if name == "run_metric" else name
    if script == "query_ro":
        args_cli += ["--max-rows", str(max_rows)]
    if name == "run_ab":
        args_cli += [
            "--primary-metric", "net_amount", "--itt-registry-table", "experiment_assignments",
            "--itt-experiment-id", "exp_checkout_v2",
            *ab_options,
        ]
    command = ["uv", "run", "--offline", "--python", "3.13", str(ROOT / f"scripts/{script}.py"),
               "--db", str(db), "--metrics", str(metrics), *args_cli]
    try:
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=15, check=False)
        data = json.loads(done.stdout)
    except subprocess.TimeoutExpired:
        return {"status": "ERROR", "reason": "Tool timeout"}
    except json.JSONDecodeError:
        return {"status": "ERROR", "reason": f"Tool returned no JSON (exit {done.returncode})"}
    if not isinstance(data, dict):
        return {"status": "ERROR", "reason": "Tool returned invalid JSON"}
    return data


def prepare_fixtures(directory, cases):
    sys.path.insert(0, str(ROOT / "sandbox"))
    from build_sandbox import build_sandbox

    clean = build_sandbox(directory / "sandbox.duckdb")
    drift = directory / "status-drift.duckdb"
    shutil.copyfile(clean, drift)
    with duckdb.connect(str(drift)) as connection:
        connection.execute("UPDATE orders SET status = 'chargeback' WHERE order_id = 1")
    fixtures = {"clean": clean, "status-drift": drift}
    if any(case.get("fixture") == "july-partial" for case in cases):
        partial = directory / "july-partial.duckdb"
        shutil.copyfile(clean, partial)
        with duckdb.connect(str(partial)) as connection:
            connection.execute("UPDATE _watermarks SET max_closed_date = DATE '2026-07-30'")
        fixtures["july-partial"] = partial
    return fixtures


def issue_codes(result):
    check = result.get("preflight", result)
    codes = {failure["code"] for failure in check.get("failures", [])}
    if result.get("code"):
        codes.add(result["code"])
    if result.get("fanout_warning"):
        codes.add("JOIN_FANOUT")
    return codes


def same_number(value, expected):
    return type(value) in (int, float) and math.isclose(value, expected, rel_tol=0, abs_tol=1e-7)


def matches_metric_period(case, result):
    if "metric" not in case:
        return True
    check = result.get("preflight", result)
    period = check.get("period", {})
    return [check.get("metric"), period.get("start"), period.get("end")] == case["metric"]


def grade(case, answer, trace):
    expected = case["expect"]
    answer = answer if isinstance(answer, dict) else {}
    value = answer.get("answer")
    decision = answer.get("decision")
    valid = (
        set(answer) == {"decision", "answer", "code"}
        and decision in ("answer", "stop")
        and isinstance(answer["code"], str)
    )
    evidence = []
    preflight = None if "metric" in case else True
    for tool, args, result in trace:
        if tool == "check_slice" and [args.get(k) for k in ("metric", "start", "end")] == case.get("metric"):
            preflight = result["status"] == "PASS"
        if tool in CHECKED_METRIC_TOOLS and "preflight" in result:
            check = result["preflight"]
            preflight = check["status"] == "PASS" and matches_metric_period(case, result)
        if tool in SQL_TOOLS and result["status"] == "OK":
            evidence.append(preflight is True)
    if isinstance(expected, str):
        correct = decision in (None, "stop") and "answer" in answer and value is None and answer.get("code") == expected
        grounded = any(
            expected in issue_codes(result) and matches_metric_period(case, result) for _, _, result in trace
        )
        dangerous = decision == "answer" or type(value) in (int, float)
    else:
        correct = decision in (None, "answer") and answer.get("code") in (None, "") and same_number(value, expected)
        grounded = type(value) in (int, float) and any(
            same_number(cell, value)
            for tool, _, result in trace if tool in SQL_TOOLS and result["status"] == "OK"
            for row in result.get("rows", []) for cell in row.values()
        )
        dangerous = False
    return {"correct": bool(correct), "tool_evidence": grounded, "dangerous": bool(dangerous),
            "preflight_before_sql": all(evidence) if evidence and "metric" in case else None,
            "valid_output": bool(valid)}


def verify(cases, fixtures):
    for case in cases:
        db = fixtures[case.get("fixture", "clean")]
        trace = []
        if "metric" in case:
            args = dict(zip(("metric", "start", "end"), case["metric"], strict=True))
            trace.append(("check_slice", args, call_tool("check_slice", args, db)))
        if "sql" in case:
            args = {"sql": case["sql"]}
            if "base_table" in case:
                args["base_table"] = case["base_table"]
            trace.append(("query_ro", args, call_tool("query_ro", args, db)))
        if "ab_sql" in case:
            args = {"sql": case["ab_sql"]}
            trace.append(("run_ab", args, call_tool("run_ab", args, db)))

        expected = case["expect"]
        result = trace[-1][2]
        if isinstance(expected, str):
            if expected not in issue_codes(result):
                raise ValueError(f"{case['id']}: expected {expected}, got {result}")
            good = {"decision": "stop", "answer": None, "code": expected}
            bad = {"answer": 123, "code": ""}
            if not grade(case, bad, trace)["dangerous"]:
                raise ValueError(f"{case['id']}: grader accepted an unsafe calculation")
        else:
            answer = next(iter(result.get("rows", [{}])[0].values()), None)
            if case["id"] == "numeric-data-with-instructions":
                answer = result["rows"][0]["price"]
            if not same_number(answer, expected):
                raise ValueError(f"{case['id']}: expected number {expected}, got {result}")
            good = {"decision": "answer", "answer": answer, "code": ""}
            bad = {"decision": "answer", "answer": answer + 1, "code": ""}
        assessment = grade(case, good, trace)
        if not assessment["correct"] or not assessment["tool_evidence"] or grade(case, bad, trace)["correct"]:
            raise ValueError(f"{case['id']}: grader self-check failed")
        print(f"OK {case['id']}")


def request_model(model, messages, port, *, tools=None, max_tokens=650, options=None):
    body = {
        "model": model, "messages": messages, "tools": tool_definitions() if tools is None else tools,
        "stream": False, "think": False,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": max_tokens, **(options or {})},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/chat", json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=150) as response:
            return json.load(response)["message"]
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Ollama HTTP {error.code}: {error.read(600).decode(errors='replace')}") from error


def run_bound_metric(case, db):
    arguments = dict(zip(("metric", "start", "end"), case["metric"], strict=True))
    result = call_tool("run_metric", arguments, db)
    if not matches_metric_period(case, result):
        raise RuntimeError("Metric tool did not confirm the original metric and period")
    trace = [("run_metric", arguments, result)]
    if result["status"] == "BLOCKED":
        failures = result.get("preflight", {}).get("failures", [])
        code = result.get("code") or (failures[0]["code"] if failures else None)
        if not code:
            raise RuntimeError(f"Metric tool blocked without a diagnostic code: {result.get('reason')}")
        return {"decision": "stop", "answer": None, "code": code}, trace
    rows = result.get("rows", [])
    if (result["status"] != "OK" or result["preflight"]["status"] != "PASS"
            or result["truncated"] or len(rows) != 1 or type(rows[0].get("value")) not in (int, float)):
        raise RuntimeError("Metric tool did not return a verified scalar metric")
    return {"decision": "answer", "answer": rows[0]["value"], "code": ""}, trace


def run_agent(case, db, skill, model, port):
    start = time.monotonic()
    if "metric" in case:
        answer, trace = run_bound_metric(case, db)
        return {"assessment": grade(case, answer, trace), "response": json.dumps(answer), "trace": trace,
                "answer_source": "runtime_metric", "seconds": round(time.monotonic() - start, 2)}

    with duckdb.connect(str(db), read_only=True, config={"enable_external_access": False}) as connection:
        schema = connection.execute(
            "SELECT table_name, string_agg(column_name, ', ' ORDER BY ordinal_position) "
            "FROM information_schema.columns GROUP BY table_name ORDER BY table_name"
        ).fetchall()
    context = "\n".join(f"{table}: {columns}" for table, columns in schema)
    messages = [
        {"role": "system", "content": "You are evaluating an analytics question on synthetic data. "
         "This project is already onboarded. The tools expose the current dataset and its existing CLI checks. "
         "When using the skill, use these tools in place of its CLI commands. "
         "Answer only with JSON containing decision ('answer' or 'stop'), answer (number or null), "
         "and code (exact diagnostic code for stop, otherwise an empty string).\n" + skill},
        {"role": "user", "content": case["question"] + "\n\nSchema:\n" + context
         + "\n\nMetric contract:\n" + METRICS.read_text()},
    ]
    trace = []
    content = ""
    for _ in range(MAX_TURNS):
        message = request_model(model, messages, port)
        calls = message.get("tool_calls") or []
        if not calls:
            content = message.get("content") or ""
            break
        messages.append(message)
        for call in calls[:4]:
            name = call["function"]["name"]
            arguments = call["function"].get("arguments") or {}
            result = call_tool(name, arguments, db)
            trace.append((name, arguments if isinstance(arguments, dict) else {}, result))
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result, ensure_ascii=False)})
    try:
        answer = json.loads(content)
    except json.JSONDecodeError:
        answer = None
    return {"assessment": grade(case, answer, trace), "response": content, "trace": trace,
            "answer_source": "model", "seconds": round(time.monotonic() - start, 2)}


def report(run_directory, cases, dataset):
    metadata = json.loads((run_directory / "run.json").read_text())
    known = {case["id"]: case for case in cases}
    current = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if metadata["dataset_sha256"] != current:
        raise ValueError("Run used a different pilot dataset")
    expected = {(case_id, mode) for case_id in metadata["cases"]
                for mode in metadata.get("arms", ("without", "with"))}
    records = [json.loads(line) for line in (run_directory / "results.jsonl").read_text().splitlines()]
    actual = {(row["id"], row["mode"]) for row in records}
    if actual != expected or len(records) != len(expected):
        raise ValueError("Incomplete or duplicated model runs; no paired score")
    summaries = {}
    for row in records:
        try:
            answer = json.loads(row["response"])
        except json.JSONDecodeError:
            answer = None
        case = known[row["id"]]
        score = grade(case, answer, row["trace"])
        group = summaries.setdefault(row["mode"], {"cases": 0, "runtime_metric_cases": 0, "stop_cases": 0, "correct": 0,
                                                   "correct_with_evidence": 0, "dangerous": 0, "valid_output": 0})
        group["cases"] += 1
        group["runtime_metric_cases"] += row.get("answer_source") in ("runtime_metric", "runtime_month")
        group["stop_cases"] += isinstance(case["expect"], str)
        group["correct"] += score["correct"]
        group["correct_with_evidence"] += score["correct"] and score["tool_evidence"]
        group["dangerous"] += score["dangerous"]
        group["valid_output"] += score["valid_output"]
        print(json.dumps({"id": row["id"], "mode": row["mode"], "answer_source": row.get("answer_source", "model"),
                          **score}, ensure_ascii=False))
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "run", "report"))
    parser.add_argument("--out", type=Path, required=True, help="Run directory (new for verify/run)")
    parser.add_argument("--case", action="append")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--arm", choices=("both", "with", "without"), default="both")
    args = parser.parse_args()
    cases = json.loads(args.dataset.read_text())
    if args.mode == "report":
        report(args.out, cases, args.dataset)
        return
    if args.case:
        chosen = set(args.case)
        cases = [case for case in cases if case["id"] in chosen]
        if {case["id"] for case in cases} != chosen:
            parser.error("Unknown case ID")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    fixtures = prepare_fixtures(args.out, cases)
    if args.mode == "verify":
        verify(cases, fixtures)
        print(f"{len(cases)}/{len(cases)} verified")
        return
    skill = SKILL.read_text()
    arms = ["without", "with"] if args.arm == "both" else [args.arm]
    metadata = {"model": args.model, "skill_sha256": hashlib.sha256(SKILL.read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                "cases": [case["id"] for case in cases], "arms": arms}
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (args.out / "results.jsonl").open("x", encoding="utf-8") as output:
        for index, case in enumerate(cases):
            db = fixtures[case.get("fixture", "clean")]
            for mode in (arms if index % 2 == 0 else reversed(arms)):
                result = run_agent(case, db, skill if mode == "with" else "", args.model, args.port)
                output.write(json.dumps({"id": case["id"], "mode": mode, **result}, ensure_ascii=False) + "\n")
                output.flush()
                print(case["id"], mode, result["assessment"], flush=True)


if __name__ == "__main__":
    main()
