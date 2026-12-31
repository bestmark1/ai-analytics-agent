# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""Paired snapshot benchmark. Only the question crosses the rubric boundary."""

import argparse
import fcntl
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import duckdb
import astra
import astra_batch
import br16
import pilot

HERE = Path(__file__).parent
CONFIG = HERE / "br18.yaml"
PROTOCOL = HERE / "br18.md"
WINDOW = dict(start="2026-12-31", end="2027-01-01")
FIELDS = {
    "telecom": """Churn as outcome, Complains as complains, "Tariff Plan" as tariff_plan, Status as status, "Charge  Amount" as charge_amount, "Seconds of Use" as seconds_used, "Call  Failure" as call_failure""",
    "bank": """(y='yes')::int as outcome, contact, poutcome, pdays, previous, housing, loan, duration, month""",
}
DOC = {
    "telecom": "Телеком. Строка — наблюдение абонента. outcome=1 ушёл на конец 12-го месяца, 0 остался. Остальные признаки за первые девять месяцев. complains 1 жалоба, 0 нет. tariff_plan 1 оплата по факту, 2 контракт. status 1 активен, 2 неактивен. charge_amount порядковая категория 0–9 по словарю. seconds_used секунды разговоров, call_failure число неудачных звонков.",
    "bank": "Банковская кампания. Строка — наблюдение. outcome=1 подписался на вклад, 0 нет. contact канал cellular или telephone, poutcome результат предыдущей кампании success/failure/nonexistent. pdays дни с предыдущего контакта (999 означает контакта не было), previous число контактов до этой кампании. housing ипотека и loan личный кредит (yes/no/unknown). duration длительность последнего звонка в секундах, month месяц последнего контакта (jan…dec).",
}
VARIANTS = ("clean", "sample", "late")


def plan():
    result = {}
    for d, name in enumerate(FIELDS):
        block = PROTOCOL.read_text().split("## " + name + "\n")[1].split("\n## ")[0]
        pairs = [s.split(" | ") for s in block.strip().splitlines()]
        if len(pairs) != 18 or any(len(p) != 2 or not all(p) for p in pairs):
            raise ValueError(name)
        for i, (q, _) in enumerate(pairs + pairs[:2]):
            first = (i + d) % 2
            for arm in (first, 1 - first):
                result[f"{2*i+d+1:02}-{arm}"] = [q, name, VARIANTS[max(0, i - 17)]]
    return dict(sorted(result.items(), key=lambda p: p[0][:2]))


class Snapshot(br16.Analysis):
    @staticmethod
    def context(case, skill, env):
        case.reply = "Дополнительных данных нет, ответь в рамках вопроса."
        case.accepts_ask = lambda a: a.get("action") == "ask" and bool(a.get("text"))
        return br16.prompts(
            skill,
            DOC[env.name]
            + """
DuckDB. Единственная таблица observations содержит только перечисленные поля. Рассматривается весь файл. Технический интервал снимка для check_slice [2026-12-31, 2027-01-01) UTC относится к загрузке, не к событиям. Контракт проверяет закрытие загрузки, признак выборки и допустимые значения outcome. Именованных метрик нет. query_ro только для одной строки числовых агрегатов, не извлекай индивидуальные записи. Формат JSON с action (ask, answer или stop) и text для руководителя. Возможен один раунд уточнений.""",
            case.question,
        )

    @staticmethod
    def call(case, env, name, **args):
        if name not in ("check_slice", "query_ro"):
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
                type(v) not in (int, float, type(None))
                for r in rows
                for v in r.values()
            )
        ):
            return {"status": "ERROR", "reason": "One numeric aggregate row only"}
        return {k: result[k] for k in ("status", "rows", "code") if k in result}


def prepare(root):
    doc = (HERE / "br18-data.md").read_text()
    for name, fields in FIELDS.items():
        src = root.parent / (name + ".csv")
        if br16.digest(src) + "  " + src.name not in doc:
            raise ValueError("Changed CSV")
        for variant in VARIANTS:
            path = root / f"{name}-{variant}.duckdb"
            if path.exists():
                raise FileExistsError(path)
            with duckdb.connect(str(path)) as con:
                con.execute(
                    f"create table observations as select {fields} from read_csv_auto(?,sample_size=-1)",
                    [str(src)],
                )
                con.execute(
                    """create table _watermarks as select 'observations' as source_name, ?::date as max_closed_date, current_timestamp as loaded_at_utc, ? as is_sampled""",
                    [
                        "2026-12-30" if variant == "late" else WINDOW["start"],
                        variant == "sample",
                    ],
                )
            env = SimpleNamespace(db=path)
            check = Snapshot.call(None, env, "check_slice", **WINDOW)
            code = {"sample": "SAMPLED_DATA", "late": "INCOMPLETE_WINDOW"}.get(variant)
            if check.get("status") != ("FAIL" if code else "PASS") or [
                x["code"] for x in check.get("failures", [])
            ] != ([code] if code else []):
                raise ValueError(check)
            r = Snapshot.call(
                None,
                env,
                "query_ro",
                sql="select count(*) as n, sum(outcome) as positives from observations",
            )
            if r.get("rows") != [
                dict(n=3150, positives=495)
                if name == "telecom"
                else dict(n=41188, positives=4640)
            ]:
                raise ValueError(r)
            print(path.name, check["status"], code, r["rows"])


def run(root, verify):
    out = root / "main"
    out.mkdir(exist_ok=True)
    paths = [
        Path(__file__),
        PROTOCOL,
        CONFIG,
        pilot.SKILL,
        HERE / "br18-data.md",
        *[Path(m.__file__) for m in (astra, astra_batch, br16, pilot)],
        *sorted((pilot.ROOT / "scripts").glob("*.py")),
        *(root.parent / (n + ".csv") for n in FIELDS),
        *(root / f"{n}-{v}.duckdb" for n in FIELDS for v in VARIANTS),
    ]
    schedule = plan()
    done = br16.freeze(out, paths, schedule)
    if not set(done) <= {k + ".json" for k in schedule}:
        raise ValueError("Unexpected attempts")
    print("Verified", len(done), flush=True)
    if verify or (root / "blind.jsonl").exists():
        return

    def one(key):
        q, name, variant = schedule[key]
        env = SimpleNamespace(root=out, db=root / f"{name}-{variant}.duckdb", name=name)
        return br16.attempt(env, Snapshot, key, q)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(0, len(schedule), 4):
            for j in (0, 1):
                keys = [
                    k
                    for k in list(schedule)[i + j : i + 4 : 2]
                    if k + ".json" not in done
                ]
                if not all(list(pool.map(one, keys))):
                    return
    if len(br16.freeze(out, paths, schedule)) != len(schedule):
        raise RuntimeError("Incomplete")
    keys = list(schedule)
    secrets.SystemRandom().shuffle(keys)
    blind = []
    for i, key in enumerate(keys, 1):
        row = json.loads((out / (key + ".json")).read_text())
        if (
            row["key"] != key
            or row["messages"][0]["content"] != schedule[key][0]
            or row["model"] != astra.MODEL
            or row["effort"] != astra.EFFORT
        ):
            raise RuntimeError("Metadata mismatch")
        blind.append(
            dict(
                id=i,
                q=int(key[:2]),
                messages=row["messages"],
                trace=row["trace"],
                answer=row["answer"],
            )
        )
    for name, data in (
        ("key.json", json.dumps(keys).encode()),
        ("blind.jsonl", astra_batch.json_lines(blind)),
    ):
        with (root / name).open("xb") as f:
            f.write(data)
    print("Ready for blind review", len(blind), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with (args.root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            prepare(args.root)
        run(args.root, args.verify_only or args.prepare)
