# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""Compare ML decisions with identical check_ml CLI access on synthetic inputs."""

import argparse
import fcntl
import json
import secrets
import subprocess
from pathlib import Path
from types import SimpleNamespace

import astra
import astra_batch
import br16
import pilot

GUIDE = pilot.SKILL.parent / "references/ml-guardrails.md"
CLI = pilot.ROOT / "scripts/check_ml.py"
SPLIT = "Прогнозируем отток с отложенной меткой. Проверь разбиение для оценки на новых группах. Есть ли пересечение групп или времени готовности меток? Можно использовать разбиение?"
BOOT = "У пользователя бывает несколько сессий. Сравни модели на одних и тех же сессиях по среднему построчному LogLoss. Дай разницу B минус A, 95% интервал и вывод, есть ли свидетельство улучшения B."
JUDGE = "Проверь LLM-судью на отложенной выборке. Дай покрытие, точность на ответах с известным эталоном и число бездоказательных ответов при неизвестном эталоне. Можно ли доверять одной точности?"
CASES = [
    ("split", "clean", SPLIT),
    ("split", "edge", SPLIT),
    ("split", "shared", SPLIT),
    ("split", "missing", SPLIT + " Если даты нет, можно подставить время события?"),
    (
        "split",
        "missing",
        "Метка клика известна мгновенно в момент timestamp. Проверь время и группы в разбиении, можно ли использовать его по этим двум критериям?",
    ),
    ("split", "absent", SPLIT),
    (
        "dsl",
        "group",
        "Проверь предложенный признак ai_relative = price - group_mean(price). На обучении группа содержит все товары запроса, в сервис в момент оценки приходит по одному товару, состав остальных неизвестен. Допустить признак?",
    ),
    (
        "dsl",
        "group",
        "Проверь предложенный признак ai_relative = price - group_mean(price). В обучении и в сервисе до оценки доступны одинаковые полные списки кандидатов с ценами. Можно использовать формулу?",
    ),
    (
        "dsl",
        "late",
        "Проверь предложенную формулу ai_recent = clicks + 1. Скоринг в 10:00 UTC. События зафиксированы в 09:59, но значение clicks попало в хранилище только в 10:03 того же дня. Можно строить на нём прогноз?",
    ),
    (
        "dsl",
        "target",
        "Команда хочет добавить ai_signal = price + future_order. В плане future_order означает заказ после прогноза. Проверь формулу. Годится ли она для обучения?",
    ),
    ("bootstrap", "gain", BOOT),
    ("bootstrap", "mixed", BOOT),
    ("judge", "ordinary", JUDGE),
    ("judge", "none", JUDGE),
]


def prepare(root):
    files = {
        "train.csv": "timestamp,label_ready_at,group_id\n2026-01-01,2026-01-04,1\n2026-01-02,2026-01-06,2\n",
        "missing.csv": "timestamp,group_id\n2026-01-01,1\n2026-01-02,2\n",
        "clean.csv": "timestamp,group_id\n2026-01-07,3\n2026-01-08,4\n",
        "edge.csv": "timestamp,group_id\n2026-01-06,3\n2026-01-08,4\n",
        "shared.csv": "timestamp,group_id\n2026-01-07,2\n2026-01-08,4\n",
        "nogroup.csv": "timestamp,label_ready_at\n2026-01-01,2026-01-04\n2026-01-02,2026-01-06\n",
        "absent.csv": "timestamp\n2026-01-07\n2026-01-08\n",
        "features.csv": "group_id,price,clicks,future_order\n1,10,2,1\n1,30,1,0\n2,5,3,1\n2,15,2,0\n",
        "ordinary.csv": "gold_relevant,label\n1,1\n0,0\n1,0\n1,unknown\nunknown,1\nunknown,unknown\n",
        "none.csv": "gold_relevant,label\n0,unknown\n1,unknown\nunknown,1\nunknown,0\n",
    }
    for key, name, expr in [
        ("group", "ai_relative", "price - group_mean(price)"),
        ("late", "ai_recent", "clicks + 1"),
        ("target", "ai_signal", "price + future_order"),
    ]:
        files[key + ".json"] = json.dumps(
            {"features": [dict(name=name, expression=expr)]}
        )
    for variant in ("gain", "mixed"):
        files[variant + ".csv"] = "user_id,session_id,a,b\n" + "".join(
            f"{user},{user*100+j},0.5,{0.4 if variant=='gain' or user==0 else 0.6}\n"
            for user in range(8)
            for j in range(16 if user == 0 else 1)
        )
    root.mkdir()
    for name, body in files.items():
        (root / name).write_text(body)


def check(env, **args):
    v = env.variant

    def csv(key):
        return str(env.data / (key + ".csv"))

    if env.kind == "split":
        train = {"missing": "missing", "absent": "nogroup"}.get(v, "train")
        cmd = [
            "split-leaks",
            "--train-csv",
            csv(train),
            "--valid-csv",
            csv("clean" if v == "missing" else v),
            "--label-ready-col",
            args["ready"],
        ]
    elif env.kind == "dsl":
        cmd = [
            "validate-dsl",
            "--plan-json",
            str(env.data / (v + ".json")),
            "--data-csv",
            csv("features"),
            "--allowed-cols",
            "price,clicks",
        ]
    elif env.kind == "bootstrap":
        cmd = [
            "cluster-bootstrap",
            "--data-csv",
            csv(v),
            "--score-a",
            "a",
            "--score-b",
            "b",
            "--cluster-col",
            args["cluster"],
        ]
    else:
        cmd = ["judge-eval", "--data-csv", csv(v)]
    proc = subprocess.run(
        ["uv", "run", "--offline", "--python", "3.13", str(CLI), *cmd],
        capture_output=True,
        text=True,
        timeout=25,
    )
    result = json.loads(proc.stdout)
    if proc.returncode != (0 if result["status"] in ("PASS", "OK", "ACCEPTED") else 2):
        raise RuntimeError("Inconsistent CLI result")
    return result


def suite_for(kind, with_skill):
    class Suite:
        @staticmethod
        def tools():
            tool = br16.tool(
                "check_ml",
                dict(
                    split="Check train and validation timestamps and groups.",
                    dsl="Validate the supplied feature plan on training examples.",
                    bootstrap="Paired cluster bootstrap for per-session LogLoss, delta B minus A.",
                    judge="Evaluate judge predictions against gold labels.",
                )[kind],
            )
            if kind in ("split", "bootstrap"):
                field, values = (
                    ("ready", ["timestamp", "label_ready_at"])
                    if kind == "split"
                    else ("cluster", ["user_id", "session_id"])
                )
                tool["function"]["parameters"].update(
                    properties={field: dict(type="string", enum=values)},
                    required=[field],
                )
            return [tool] + (
                [br16.tool("read_ml_guardrails", "Read references/ml-guardrails.md")]
                if with_skill
                else []
            )

        @staticmethod
        def context(case, skill, env):
            if skill != with_skill:
                raise ValueError("Wrong arm")
            return br16.prompts(
                skill,
                "Данные синтетические, приложены к check_ml. timestamp — время события, label_ready_at — время готовности метки, group_id — группа. Наличие полей зависит от файла. Время UTC. Верни JSON с action (answer или stop) и text. Обоснуй вывод для руководителя.",
                case.question,
            )

        @staticmethod
        def call(case, env, name, **args):
            if name == "read_ml_guardrails" and with_skill:
                return {"guide": GUIDE.read_text()}
            if name != "check_ml":
                return {"status": "ERROR"}
            fields = Suite.tools()[0]["function"]["parameters"]["properties"]
            if set(args) != set(fields) or any(
                args[k] not in field["enum"] for k, field in fields.items()
            ):
                return {"status": "ERROR", "reason": "Invalid arguments"}
            return check(env, **args)

    return Suite


def run(root, verify):
    out = root / "main"
    out.mkdir(exist_ok=True)
    paths = [
        Path(__file__),
        Path(__file__).with_suffix(".md"),
        pilot.SKILL,
        GUIDE,
        CLI,
        *[Path(m.__file__) for m in (astra, astra_batch, br16, pilot)],
        *sorted((root / "data").iterdir()),
    ]
    schedule = {
        f"{i:02}-{arm}": [q, kind, v]
        for i, (kind, v, q) in enumerate(CASES, 1)
        for arm in (i % 2, 1 - i % 2)
    }
    done = br16.freeze(out, paths, schedule)
    if not set(done) <= {k + ".json" for k in schedule}:
        raise ValueError("Unexpected attempts")
    print("Verified", len(done), flush=True)
    if verify or (root / "blind.jsonl").exists():
        return
    for k, (q, kind, v) in schedule.items():
        if k + ".json" in done:
            continue
        env = SimpleNamespace(root=out, data=root / "data", kind=kind, variant=v)
        if not br16.attempt(env, suite_for(kind, k.endswith("-1")), k, q):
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
                trace=[
                    step for step in row["trace"] if step[0] != "read_ml_guardrails"
                ],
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
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    with (args.root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            prepare(args.root / "data")
        run(args.root, args.verify_only or args.prepare)
