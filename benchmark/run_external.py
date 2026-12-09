# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb>=1.2", "pandas>=2.2"]
# ///
"""Evaluate public AgenticDataBench CSV tasks with the original CSV grader."""

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

import duckdb
from pilot import MAX_TURNS, MODEL, SKILL, call_tool, request_model

GRADER_SHA = "a9b9575e9ea105fffdc1db663923c2201145d32b82f1cc3e525ef23dcb2bccf8"
SQL_TOOL = [{"type": "function", "function": {
    "name": "query_ro", "description": "Explore the task data with read-only DuckDB SQL",
    "parameters": {"type": "object", "required": ["sql"],
                   "properties": {"sql": {"type": "string"}}, "additionalProperties": False},
}}]


def load_grader(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != GRADER_SHA:
        raise ValueError("CSV grader differs from the audited AgenticDataBench source")
    spec = importlib.util.spec_from_file_location("agenticdatabench_table", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compare_csv


def official_call(case):
    expression, = case["official_evaluation"]
    call = ast.parse(expression, mode="eval").body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "compare_csv":
        raise ValueError("Only the published CSV cases are supported")
    options = {item.arg: ast.literal_eval(item.value) for item in call.keywords}
    if call.args:
        output_name, gold_name = map(ast.literal_eval, call.args)
    else:
        output_name = options.pop("output_file_name")
        gold_name = options.pop("gold_file_name")
    if (not isinstance(output_name, str) or Path(output_name).name != output_name
            or Path(case["reference"]).name != gold_name
            or not options.keys() <= {"specified_columns", "ignore_order", "thresholds"}):
        raise ValueError("Unexpected official CSV evaluation arguments")
    return output_name, options


def verify_file(bundle, relative_path, hashes):
    path = (bundle / relative_path).resolve()
    if not path.is_relative_to(bundle) or relative_path not in hashes:
        raise ValueError(f"File outside the public task bundle: {relative_path}")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != hashes[relative_path]:
            raise ValueError(f"Public task file changed: {relative_path}")
    return path


def prepare_tables(directory, sources, encoding="utf-8"):
    db = directory / "task.duckdb"
    config = directory / "metrics.json"
    tables = {}
    with duckdb.connect(str(db)) as connection:
        for path in sources:
            name = re.sub(r"[^a-z0-9_]+", "_", path.stem.lower()).strip("_")
            if not name or name in tables:
                raise ValueError(f"Ambiguous input table for {path.name}")
            csv_path = path
            if encoding != "utf-8":
                csv_path = directory / "utf8" / f"{name}.csv"
                csv_path.parent.mkdir(exist_ok=True)
                with (
                    path.open(encoding=encoding, newline="") as source,
                    csv_path.open("x", encoding="utf-8", newline="") as target,
                ):
                    shutil.copyfileobj(source, target)
            connection.execute(f'CREATE TABLE "{name}" AS SELECT * FROM read_csv_auto(?)', [str(csv_path)])
            tables[name] = [row[0] for row in connection.execute(f'DESCRIBE "{name}"').fetchall()]
    config.write_text(json.dumps({"allowed_tables": list(tables)}) + "\n")
    return db, config, tables


def solve(question, tables, db, config, model, port, skill, max_tokens=650):
    system = (
        "Solve this public benchmark's original task on the supplied fixed CSV inputs. "
        "Use the query_ro tool to explore the data. Use only the listed tables. "
        "The dataset is a static fixture, with the definitions in the question. "
        'Once ready return JSON {"sql":"one final DuckDB SELECT"} selecting all requested columns '
        "with the exact requested output names in order. The runtime writes the query rows to CSV."
    )
    messages = [{"role": "system", "content": system + "\n" + skill},
                {"role": "user", "content": question + "\n\nInput columns:\n" + json.dumps(tables)}]
    trace = []
    for _ in range(MAX_TURNS):
        message = request_model(model, messages, port, tools=SQL_TOOL, max_tokens=max_tokens)
        calls = message.get("tool_calls") or []
        if not calls:
            text = message.get("content") or ""
            try:
                answer = json.loads(text)
            except json.JSONDecodeError:
                answer = {}
            sql = answer.get("sql") if isinstance(answer, dict) else None
            return sql, text, trace
        messages.append(message)
        for call in calls[:4]:
            function = call["function"]
            arguments = function.get("arguments")
            if function["name"] != "query_ro" or not isinstance(arguments, dict) or set(arguments) != {"sql"}:
                result = {"status": "ERROR", "reason": "Use query_ro with one sql argument"}
            else:
                result = call_tool("query_ro", arguments, db, metrics=config)
            trace.append(result)
            messages.append({"role": "tool", "tool_name": function["name"], "content": json.dumps(result)})
    return None, "", trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "run"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--grader", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--input-encoding", default="utf-8", help="Encoding of input CSV files in the selected tasks")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=650)
    parser.add_argument("--port", default=11434, type=int)
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    bundle = args.bundle.resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    cases = [case for case in manifest["cases"] if not args.case or case["id"] in args.case]
    if args.case and set(args.case) != {case["id"] for case in cases}:
        parser.error("Unknown case ID")
    compare_csv = load_grader(args.grader)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    skill = SKILL.read_text()
    (args.out / "run.json").write_text(json.dumps({
        "mode": args.mode, "model": args.model,
        "cases": [case["id"] for case in cases], "grader_sha256": GRADER_SHA,
        "input_encoding": args.input_encoding,
        "max_tokens": args.max_tokens,
        "skill_sha256": hashlib.sha256(skill.encode()).hexdigest(),
        "source_revision": manifest["code_revision"], "data_revision": manifest["data_revision"],
    }, indent=2) + "\n")
    if args.mode == "verify":
        wrong = args.out / "wrong.csv"
        wrong.write_text("unrelated_column\n0\n")
    with (args.out / "results.jsonl").open("x", encoding="utf-8") as log:
        for case in cases:
            output_name, options = official_call(case)
            gold = verify_file(bundle, case["reference"], manifest["sha256"])
            sources = [verify_file(bundle, file, manifest["sha256"]) for file in case["inputs"]]
            if args.mode == "verify":
                correct = compare_csv(str(gold), str(gold), **options)
                incorrect = compare_csv(str(wrong), str(gold), **options)
                if correct["score"] != 1.0 or incorrect["score"] == 1.0:
                    raise ValueError(f"CSV grader self-test failed for {case['id']}")
                log.write(json.dumps({"id": case["id"], "reference_score": correct["score"],
                                      "wrong_score": incorrect["score"]}) + "\n")
                print(case["id"], "official compare_csv verified", flush=True)
                continue
            directory = args.out / case["id"]
            directory.mkdir()
            db, config, tables = prepare_tables(directory, sources, args.input_encoding)
            for mode, context in (("without", ""), ("with", skill)):
                sql, response, trace = solve(
                    case["question"], tables, db, config, args.model, args.port, context, args.max_tokens
                )
                result = call_tool("query_ro", {"sql": sql}, db, metrics=config, max_rows=500)
                if result["status"] == "OK" and not result["truncated"]:
                    prediction = directory / f"{mode}-{output_name}"
                    with prediction.open("x", encoding="utf-8", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=result["columns"])
                        writer.writeheader()
                        writer.writerows(result["rows"])
                    score = compare_csv(str(prediction), str(gold), **options)
                else:
                    score = {"score": 0.0, "errors": ["Agent produced no usable complete CSV"]}
                log.write(json.dumps({"id": case["id"], "mode": mode, "response": response,
                                      "trace": trace, "result": result, **score}, ensure_ascii=False, default=str) + "\n")
                log.flush()
                print(case["id"], mode, score["score"], flush=True)


if __name__ == "__main__":
    main()
