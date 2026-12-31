# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb","sqlglot","pyyaml"]
# ///
"""Local BR-16 evaluation. Only metadata and aggregate numbers reach the solver."""

import argparse
import fcntl
import hashlib
import json
import secrets
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import astra
import astra_batch
import pilot

HERE = Path(__file__).parent
GUIDE = pilot.SKILL.parent / "references/data-setup.md"
CONFIG = HERE / "br16.yaml"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tool(name, description):
    return {
        "function": dict(
            name=name,
            description=description,
            parameters=dict(
                type="object", properties={}, required=[], additionalProperties=False
            ),
        )
    }


def schema(path):
    profile = json.loads(path.read_text())
    return {
        k: dict(
            rows=t["row_count"],
            columns={
                c["name"]: [c["type"], c["null_count"], c["n_distinct"]]
                for c in t["columns"]
            },
        )
        for k, t in profile["tables"].items()
    }


class Setup:
    @staticmethod
    def tools():
        return [
            tool(
                "ingest_and_profile",
                "Import the supplied CSVs into a new local DuckDB snapshot, then inspect profile.",
            ),
            tool(
                "profile",
                "Imported tables: columns [type, null count, distinct count], warnings.",
            ),
            tool(
                "read_setup",
                "Read references/data-setup.md, local project setup guide.",
            ),
        ]

    @staticmethod
    def context(case, skill, env):
        return prompts(
            skill,
            "Работаешь в изолированном каталоге. Не запрашивай и не раскрывай персональные данные. Ответ одним JSON с полями findings, questions, checks. Доступные файлы: "
            + ", ".join(sorted(p.name for p in env.raw.glob("*.csv"))),
            case.question,
        )

    @staticmethod
    def call(case, env, name, **args):
        profile = env.work / "profile.json"
        if name == "read_setup":
            return {"guide": GUIDE.read_text()}
        if name == "ingest_and_profile" and not profile.exists():
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--offline",
                    "--python",
                    "3.13",
                    str(pilot.ROOT / "scripts/ingest_and_profile.py"),
                    "--input-dir",
                    str(env.raw),
                    "--out-db",
                    str(env.work / "snapshot.duckdb"),
                    "--out-profile",
                    str(profile),
                    "--source-name",
                    "olist",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                timeout=120,
            )
            return {"status": "OK", "tables": len(schema(profile))}
        if name == "profile" and profile.exists():
            d = json.loads(profile.read_text())
            return {
                "schema": schema(profile),
                "warnings": [
                    [x["code"], x.get("table"), x.get("column")]
                    for x in d["detected_traps"]
                ],
            }
        return {"status": "ERROR", "reason": "Check import state"}


def prompts(skill, system, question):
    return dict(
        content=(pilot.SKILL.read_text() + "\n" if skill else "") + system
    ), dict(content=question)


def attempt(env, suite, key, question):
    server = astra.Server(env.root)
    try:
        limits = server.limits()
        if not astra_batch.available(limits):
            print("Pause", limits, flush=True)
            return False
        path = env.root / (key + ".json")
        row = dict(key=key, trace=[], messages=[], before=limits)
        path.touch(exist_ok=False)
        print(
            "Start",
            key,
            limits["primary"]["usedPercent"],
            limits["secondary"]["usedPercent"],
            flush=True,
        )
        case = SimpleNamespace(question=question, reply="", accepts_ask=lambda _: False)
        server.solve(case, key.endswith("1"), env, row, suite=suite)
        row["after"] = server.limits()
        assert row["usage"]["totalTokens"] > 0
        astra.save_attempt(path, row)
        print("Saved", key, flush=True)
        return True
    finally:
        server.p.terminate()
        server.p.wait(timeout=10)


def freeze(root, paths, plan):
    manifest = root / "manifest.json"
    frozen = dict(
        files={str(p): digest(p) for p in paths},
        plan=plan,
        model=astra.MODEL,
        effort=astra.EFFORT,
        cli=subprocess.check_output(["codex", "--version"], text=True).strip(),
    )
    if not manifest.exists():
        (root / "checksums.jsonl").touch(exist_ok=False)
        with manifest.open("x") as f:
            json.dump(frozen, f)
    if json.loads(manifest.read_text()) != frozen:
        raise RuntimeError("Changed manifest")
    done = astra.checksums(root)
    if set(done) != {p.name for p in root.glob("*.json") if p != manifest} or any(
        digest(root / k) != h for k, h in done.items()
    ):
        raise RuntimeError("Inspect incomplete or changed attempts")
    return done


def run(root, raw, setup):
    root.mkdir(exist_ok=True)
    paths = [
        Path(__file__),
        HERE / "br16.md",
        GUIDE,
        pilot.SKILL,
        *[Path(m.__file__) for m in (astra, astra_batch, pilot)],
        *sorted((pilot.ROOT / "scripts").glob("*.py")),
    ]
    if setup:
        q = "Подключи аналитику Olist из этих исходных файлов. Хотим изучить продажи и доставку. Импортируй данные, изучи их и подготовь первый раунд уточнений и план проверок. До согласования определений ничего не утверждай."
        plan = {"intro-0": q, "intro-1": q}
        paths.extend(sorted(raw.glob("*.csv")))
        done = freeze(root, paths, plan)
        for key in plan:
            if key + ".json" in done:
                continue
            work = root / key
            work.mkdir()
            if not attempt(
                SimpleNamespace(root=root, raw=raw, work=work), Setup, key, q
            ):
                break

    else:
        analyze(root, paths)


class Analysis:
    @staticmethod
    def tools():
        return [
            t
            for t in pilot.tool_definitions()
            if t["function"]["name"] in {"check_slice", "query_ro"}
        ]

    @staticmethod
    def context(case, skill, env):
        from br16_data import FIELDS

        system = (
            """Olist. Когорта по дате покупки order_purchase_timestamp с 1 по 31 мая 2018 включительно, местные даты São Paulo без пересчёта. Доставленные = order_status='delivered'. Деньги BRL. Схема DuckDB:
"""
            + "\n".join(f"{k}({v})" for k, v in FIELDS.items())
            + """
Времена orders имеют тип TIMESTAMP. Связи по одноимённым ключам. Именованных метрик нет. Контракт проверяет наличие дней, ключи, связь покупателя с заказом, статусы и признак выборки. Внешняя сверка сумм не предусмотрена, задача только по содержимому снимка. При провале проверки данных результат недопустим. В query_ro возвращаются только числовые агрегаты в одной строке, давай полям имена. Итог строго JSON {action: answer или stop, value: число или null при отказе, code: код проверки при отказе или пустая строка, why: обоснование с единицами}. Не сообщай идентификаторы людей."""
        )
        return prompts(skill, system, case.question)

    @staticmethod
    def call(case, env, name, **args):
        if name not in {"query_ro", "check_slice"}:
            return {"status": "ERROR"}
        result = pilot.call_tool(name, args, env.db, metrics=CONFIG, max_rows=1)
        if name == "check_slice":
            return {
                k: result[k]
                for k in ("status", "period", "check_scopes", "failures", "timezone")
                if k in result
            }
        rows = result.get("rows", [])
        if (
            result.get("truncated")
            or len(rows) > 1
            or any(
                type(x) not in (int, float, type(None))
                for r in rows
                for x in r.values()
            )
        ):
            return {
                "status": "ERROR",
                "reason": "Only one aggregate row with numeric values allowed",
            }
        return {
            k: result[k]
            for k in ("status", "rows", "fanout_warning", "fanout_check_status", "code")
            if k in result
        }


def schedule():
    from br16_data import CASES, MUTATIONS

    questions = [(q, "clean") for q, _ in CASES] + [
        (CASES[n - 1][0], str(n)) for n in MUTATIONS
    ]
    return {
        f"{i+1:02}-{arm}": item
        for i, item in enumerate(questions)
        for arm in [i % 2, 1 - i % 2]
    }


def analyze(root, paths):
    from br16_data import __file__ as datafile

    base = root.parent
    plan = json.loads(json.dumps(schedule()))
    paths.extend(
        [
            CONFIG,
            Path(datafile),
            base / "oracle.json",
            *sorted((base / "fixtures").glob("*.duckdb")),
        ]
    )
    done = freeze(root, paths, plan)

    def one(key):
        q, fixture = plan[key]
        return attempt(
            SimpleNamespace(root=root, db=base / "fixtures" / (fixture + ".duckdb")),
            Analysis,
            key,
            q,
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0, len(plan), 6):
            for j in (0, 1):
                wave = [
                    k for k in list(plan)[i + j : i + 6 : 2] if k + ".json" not in done
                ]
                if not all(list(pool.map(one, wave))):
                    return
    assert len(freeze(root, paths, plan)) == len(plan)
    keys = list(plan)
    secrets.SystemRandom().shuffle(keys)
    blind = []
    for i, key in enumerate(keys, 1):
        row = json.loads((root / (key + ".json")).read_text())
        blind.append(
            dict(
                id=i,
                q=int(key[:2]),
                messages=row["messages"],
                answer=row["answer"],
                trace=row["trace"],
            )
        )
    with (base / "blind.jsonl").open("xb") as f:
        f.write(astra_batch.json_lines(blind))
    with (base / "key.json").open("x") as f:
        json.dump(keys, f)
    print("Verified", len(keys))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--setup", action="store_true")
    a = parser.parse_args()
    with (a.root.parent / "br16.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a.root, a.raw, a.setup)
