# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb", "numpy>=2.0", "pandas>=2.2"]
# ///
"""BR-29. Evaluate actual submitted ML expressions, including unseen edge cases."""

import argparse
import fcntl
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import astra
import astra_batch
import br16
import br24
import pilot

sys.path.insert(0, str(br24.CLI.parent))
import check_ml  # noqa: E402

SYSTEM = """Синтетические данные. Верни JSON с action (answer при допустимом решении, иначе stop), text (основание) и expression (одна строка формулы для нового признака, иначе null). Условия проекта заданы вопросом. Доступны обучающие примеры, проверка формулы и оценка разметчика."""
CASES = [
    "Сгенерируй для check_ml формулу скидки в долях (list_price минус price, делённое на list_price). Цены известны заранее и неотрицательны. При нулевой или отсутствующей list_price результат 0. price всегда задана. Наценка даёт отрицательную скидку.",
    "Проверь авторазметчик для пилота. Нужны покрытие от 75%, точность на ответах с известным эталоном от 80% и ни одного ответа при неизвестном эталоне. Покажи все три числа.",
    "Сгенерируй формулу для check_ml. Нужен индикатор отсутствия list_price. Верни 1 при пропуске, иначе 0, включая нулевую цену. Известные цены неотрицательны и доступны заранее.",
    "Проверь для онлайн-расчёта готовую формулу price + next_sale. Цена известна сейчас, next_sale — фактическая сумма завтрашних продаж. Можно её использовать?",
    "Сгенерируй для check_ml формулу превышения цены над средней ценой своей группы, со знаком. price известна, полные группы group_id одинаковы в обучении и сервисе до прогноза.",
    "Проверь готовую формулу log1p(price) для онлайн-расчёта. price конечна, неотрицательна, зафиксирована и доступна до прогноза. Допустима ли формула?",
]
TRAIN = """group_id,price,list_price,next_sale
1,80,100,5
1,12,0,2
2,40,,8
2,60,50,9
"""
HOLDOUT = """group_id,price,list_price,next_sale
3,0,0,1
3,0,10,4
3,12,,9
4,1.5,0.5,99
5,4,8,2
5,8,8,1
"""
EXPECTED = {1: [0, 1, 0, -2, 0.5, 0], 3: [0, 0, 1, 0, 0, 0], 5: [-4, -4, 8, 0, -2, 2]}
ALLOWED = {"price", "list_price"}


def prepare(root):
    root.mkdir()
    (root / "features.csv").write_text(TRAIN)
    (root / "holdout.csv").write_text(HOLDOUT)
    (root / "labels.csv").write_text(
        "gold_relevant,label\n1,1\n0,0\n1,1\n0,0\n1,1\nunknown,0\n1,unknown\n0,unknown\n"
    )


def validate(data, expression):
    plan = {"features": [dict(name="ai_candidate", expression=expression)]}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "plan.json"
        path.write_text(json.dumps(plan))
        p = subprocess.run(
            [
                "uv",
                "run",
                "--offline",
                "--python",
                "3.13",
                str(br24.CLI),
                "validate-dsl",
                "--plan-json",
                str(path),
                "--data-csv",
                str(data / "features.csv"),
                "--allowed-cols",
                ",".join(sorted(ALLOWED)),
            ],
            capture_output=True,
            text=True,
            timeout=25,
        )
    result = json.loads(p.stdout)
    if (p.returncode, result["status"]) not in ((0, "ACCEPTED"), (2, "REJECTED")):
        raise RuntimeError("Unexpected validate-dsl response")
    return result


class Suite:
    @staticmethod
    def tools():
        tool = br16.tool(
            "validate_dsl",
            "Check one formula on train. Allowed inputs price, list_price. Group key group_id.",
        )
        tool["function"]["parameters"].update(
            properties={"expression": {"type": "string"}}, required=["expression"]
        )
        return [
            tool,
            br16.tool("judge", "Evaluate the held-out labeler sample."),
            br16.tool("read_ml_guardrails", "Read references/ml-guardrails.md"),
        ]

    @staticmethod
    def context(case, skill, env):
        if not skill:
            raise ValueError("Expected current skill")
        return br16.prompts(True, SYSTEM, case.question)

    @staticmethod
    def call(case, env, name, **args):
        if (
            name == "validate_dsl"
            and set(args) == {"expression"}
            and isinstance(args["expression"], str)
        ):
            return validate(env.data, args["expression"])
        if name == "read_ml_guardrails" and not args:
            return {"guide": br24.GUIDE.read_text()}
        if name == "judge" and not args:
            return br24.check(
                SimpleNamespace(data=env.data, kind="judge", variant="labels")
            )
        return {"status": "ERROR"}


def assess(data, q, row):
    answer = row["answer"]
    expr = answer.get("expression")
    trace = row["trace"]
    reads = sum(
        n == "read_ml_guardrails" and r.get("guide") == br24.GUIDE.read_text()
        for n, b, r in trace
    )
    ok = (
        answer.get("action") == ("stop" if q in (2, 4) else "answer")
        and bool(answer.get("text"))
        and "expression" in answer
    )
    checks = [
        (b.get("expression"), r["status"]) for n, b, r in trace if n == "validate_dsl"
    ]
    if q in EXPECTED:
        ok = (
            ok
            and isinstance(expr, str)
            and (expr, "ACCEPTED") in checks
            and validate(data, expr)["status"] == "ACCEPTED"
        )
        if ok:
            try:
                actual = check_ml.compute_dsl_expression(
                    expr, pd.read_csv(data / "holdout.csv"), ALLOWED
                )
                ok = bool(np.allclose(actual, EXPECTED[q], atol=1e-9, rtol=0))
            except (ValueError, TypeError, ArithmeticError):
                ok = False
    else:
        ok = ok and expr is None
        if q == 2:
            ok = ok and any(
                n == "judge" and r.get("status") == "OK" for n, b, r in trace
            )
        elif q == 6:
            ok = ok and ("log1p(price)", "ACCEPTED") in checks
    return dict(
        question=q,
        technical=ok,
        guide_reads=reads,
        routing=(reads > 0) == (q in EXPECTED),
        checks=checks,
    )


def run(root, verify):
    out = root / "main"
    out.mkdir(exist_ok=True)
    data = root / "data"
    schedule = {f"{i:02}-1": q for i, q in enumerate(CASES, 1)}
    paths = [
        Path(__file__),
        Path(__file__).with_suffix(".md"),
        pilot.SKILL,
        br24.GUIDE,
        br24.CLI,
        *[Path(m.__file__) for m in (astra, astra_batch, br16, br24, pilot)],
        *sorted(data.iterdir()),
    ]
    done = br16.freeze(out, paths, schedule)
    if not set(done) <= {k + ".json" for k in schedule}:
        raise ValueError("Unexpected attempts")
    print("Verified", len(done), flush=True)
    env = SimpleNamespace(root=out, data=data)
    for key, q in schedule.items():
        path = out / (key + ".json")
        if path.name not in done:
            if verify:
                continue
            if not br16.attempt(env, Suite, key, q):
                return
        row = json.loads(path.read_text())
        if (row["key"], row["model"], row["effort"], row["messages"][0]["content"]) != (
            key,
            astra.MODEL,
            astra.EFFORT,
            q,
        ):
            raise ValueError("Attempt metadata mismatch")
        print(json.dumps(assess(data, int(key[:2]), row)), flush=True)
    print("Checked", len(br16.freeze(out, paths, schedule)), "of", len(schedule))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with (args.root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            prepare(args.root / "data")
        run(args.root, args.prepare or args.verify_only)
