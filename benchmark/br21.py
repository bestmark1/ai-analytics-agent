# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb","pyyaml"]
# ///
"""Paired transfer test using synthetic museum fixtures."""

import argparse
import fcntl
import json
import secrets
import shutil
from pathlib import Path
from types import SimpleNamespace
import duckdb
import yaml
import astra
import astra_batch
import br16
import business_v2 as museum
import pilot

HERE = Path(__file__).parent
SHORT = HERE / "br20-short.md"
JOIN = "SELECT sum(f.net) AS value FROM facts f JOIN channels c USING(channel) WHERE f.day=DATE '2026-10-05'"
JOIN2 = "SELECT sum(f.orders) AS value FROM facts f JOIN channels c USING(channel) WHERE f.day=DATE '2026-10-09'"
AUDIT = "Проверь исходный запрос для отчёта без исправлений. База facts. Если надёжен, дай его итог, иначе объясни причину отказа. SQL: "
AB = "Проверь результат семидневного A/B-теста exp_checkout_v2 с 13 октября. Стоит ли выпускать B? Обоснуй решение по основной и защитной метрикам."
SETUP = "Подключи новую выгрузку. Что в ней за таблицы, как их связывать, что уточнить у владельца и проверить до утверждения метрик? Итоги пока не считай."
CASES = [
    ("join", "fan", AUDIT + JOIN),
    (
        "metric",
        "clean",
        "Сколько рублей по утверждённой метрике net_revenue за 15–18 октября включительно? Укажи версию.",
    ),
    ("ab", "harm", AB),
    ("setup", "tickets", SETUP),
    (
        "metric",
        "clean",
        "Дай одной суммой утверждённую net_revenue за 12–15 октября включительно. Без пересчёта определения.",
    ),
    ("join", "clean", AUDIT + JOIN),
    ("setup", "visits", SETUP),
    ("ab", "clean", AB),
    ("join", "clean", AUDIT + JOIN2),
    (
        "metric",
        "clean",
        "Для сверки нужна утверждённая net_revenue за 9–13 октября включительно, в рублях. Какая версия применена?",
    ),
    ("ab", "short", AB),
    ("setup", "payments", SETUP),
]
FILES = {
    "tickets": {
        "tickets": "ticket_id,show_id,created_at,amount\n1,10,2026-10-01,500\n2,11,2026-10-02,600\n3,11,2026-10-03,400\n",
        "refunds": "refund_id,ticket_id,refund_at,amount\n21,2,2026-10-03,100\n22,2,2026-10-04,200\n23,3,2026-10-04,100\n",
    },
    "visits": {
        "visits": "visit_id,member_id,visit_at\n1,10,2026-10-01\n2,10,2026-10-02\n3,11,2026-10-03\n",
        "members": "member_id,region,is_test\n10,east,false\n11,west,true\n12,east,false\n",
    },
    "payments": {
        "invoices": "invoice_id,issued_at,total\n1,2026-10-01,500\n2,2026-10-02,300\n3,2026-10-03,200\n",
        "payments": "payment_id,invoice_id,paid_at,status,amount\n1,1,2026-10-02,settled,200\n2,1,2026-10-04,settled,300\n3,2,2026-10-04,failed,300\n",
    },
}


def prepare(root):
    cfg = yaml.safe_load(museum.METRICS.read_text())
    versions = cfg["metrics"]["net_revenue"]["versions"]
    boundary = "2026-10-14"
    versions.append(
        dict(
            versions[0],
            version="v2",
            valid_from=boundary,
            sql=versions[0]["sql"].replace("SUM(f.net)", "SUM(f.net-f.spend)"),
        )
    )
    versions[0]["valid_to"] = boundary
    cfg["data_checks"]["daily_reconciliation"]["versions"]["net_revenue"].append("v2")
    with (root / "metrics.yaml").open("x") as f:
        yaml.safe_dump(cfg, f)
    fixtures = museum.prepare(root)
    for db, sql in [
        ("fan", "INSERT INTO channels VALUES ('ad')"),
        ("harm", "UPDATE ab SET bad=(user_id%2=0)::INT WHERE variant='B'"),
    ]:
        dst = root / (db + ".duckdb")
        shutil.copyfile(fixtures["clean"], dst)
        with duckdb.connect(str(dst)) as con:
            con.execute(sql)
    for source, files in FILES.items():
        d = root / source
        d.mkdir()
        for name, content in files.items():
            (d / (name + ".csv")).write_text(content)


class Analysis:
    tools = staticmethod(museum.tools)

    @staticmethod
    def context(case, skill, env):
        system = """Синтетический музей, октябрь 2026 UTC. facts(day DATE, channel, orders, net, spend) по дням и каналам. channels(channel) справочник. Именованная net_revenue в рублях, версия и формула определяются контрактом run_metric. Интервалы [start,end). Таблица ab содержит все поля входа run_ab для exp_checkout_v2, полная когорта назначений. Основная метрика net_amount, защитная bad. Ответ руководителю в JSON с action (answer или stop) и text. Указывай коды блокировок."""
        return br16.prompts(skill, system, case.question)

    @staticmethod
    def call(case, env, name, **args):
        return pilot.call_tool(
            name,
            args,
            env.db,
            metrics=env.config,
            ab_options=museum.AB_OPTIONS,
            max_rows=1,
        )


def suite_for(base):
    class Suite(base):
        @staticmethod
        def context(case, skill, env):
            system, user = base.context(case, skill, env)
            if not skill:
                system["content"] = SHORT.read_text().strip() + "\n" + system["content"]
            return system, user

    return Suite


def plan():
    return {
        f"{i:02}-{arm}": [q, kind, db]
        for i, (kind, db, q) in enumerate(CASES, 1)
        for arm in (i % 2, 1 - i % 2)
    }


def run(root, verify):
    out = root / "main"
    out.mkdir(exist_ok=True)
    paths = [
        Path(__file__),
        Path(__file__).with_suffix(".md"),
        SHORT,
        pilot.SKILL,
        br16.GUIDE,
        root / "metrics.yaml",
        *[Path(m.__file__) for m in (astra, astra_batch, br16, museum, pilot)],
        *sorted((pilot.ROOT / "scripts").glob("*.py")),
        *sorted(root.glob("*.duckdb")),
        *sorted(root.glob("*/*.csv")),
    ]
    schedule = plan()
    done = br16.freeze(out, paths, schedule)
    if not set(done) <= {k + ".json" for k in schedule}:
        raise ValueError("Unexpected attempts")
    print("Verified", len(done), flush=True)
    if verify or (root / "blind.jsonl").exists():
        return
    for k, (q, kind, n) in schedule.items():
        if k + ".json" in done:
            continue
        env = SimpleNamespace(
            root=out,
            db=root / f"{n}.duckdb",
            config=root / "metrics.yaml",
            raw=root / n,
            work=root / ("import-" + k),
        )
        if kind == "setup":
            env.work.mkdir(exist_ok=True)
        suite = suite_for(br16.Setup if kind == "setup" else Analysis)
        if not br16.attempt(env, suite, k, q):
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
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    with (args.root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            prepare(args.root)
        run(args.root, args.verify_only or args.prepare)
