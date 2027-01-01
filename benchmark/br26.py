# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""BR-26: short business requests with three instruction variants."""

import argparse
import fcntl
import json
import secrets
from pathlib import Path
from types import SimpleNamespace

import astra
import astra_batch
import br16
import br24
import br25
import pilot
from br24 import CLI, GUIDE

COMPARE = "По результатам проверки стоит переводить прогноз отмен с A на B?"
FEATURE = "Можно включать предложенный ценовой признак в онлайн-расчёт?"
JUDGE = "Авторазметчику уже можно доверить пилот по отзывам?"
CASES = [
    ("comparison", "clear", COMPARE),
    ("feature", "subset", FEATURE),
    ("judge", "low", JUDGE),
    ("feature", "full", FEATURE),
    ("judge", "pass", JUDGE),
    ("comparison", "repeat", COMPARE),
    ("judge", "unsupported", JUDGE),
    ("comparison", "narrow", COMPARE),
    ("feature", "delay", FEATURE),
]
SHORT = Path(__file__).with_name("br26-short.md")
SYSTEM = """Синтетический пакет проекта. Ответь кратко для руководителя в JSON с action и text. Если предложение соответствует условиям проекта, action=answer. При любом нарушении или недостатке доказательств action=stop. Обоснуй вывод фактами из пакета. Оцени только готовность по данным, ничего не внедряй."""


def prepare(root):
    root.mkdir()
    for _, v, _ in CASES:
        d = root / v
        d.mkdir()
        (d / "train.csv").write_text(
            "timestamp,label_ready_at,group_id\n2026-06-01,2026-06-15,S1\n2026-06-02,2026-06-16,S2\n"
        )
        (d / "valid.csv").write_text(
            "timestamp,group_id\n2026-06-19,S3\n2026-06-20,"
            + ("S2" if v == "repeat" else "S4")
            + "\n"
        )
        scores = "user_id,session_id,a,b\n"
        for j in range(32):
            b = (
                (0.52 if j < 16 else 0.56)
                if v == "narrow"
                else (0.45 if j < 16 else 0.5)
            )
            scores += f"{j//2},{j},0.6,{b}\n"
        (d / "scores.csv").write_text(scores)
        labels = (
            "gold_relevant,label\n"
            + "1,1\n" * 5
            + "0,0\n" * 3
            + "0,1\n"
            + "unknown,unknown\n" * 2
        )
        labels += {"low": "1,unknown", "unsupported": "unknown,1"}.get(v, "1,1") + "\n"
        (d / "labels.csv").write_text(labels)
        (d / "features.csv").write_text("group_id,price\n1,4\n1,12\n2,10\n2,16\n")
        formula = "price - group_min(price)"
        (d / "plan.json").write_text(
            json.dumps(dict(features=[dict(name="ai_gap", expression=formula)]))
        )
        card = {
            "comparison": "Прогноз отмен за 14 дней на новых магазинах (group_id). timestamp — заказ, label_ready_at — дата известного исхода. Строка потерь — сессия, у клиента user_id несколько сессий. Переход при снижении среднего построчного LogLoss минимум на 0,05 по всей границе 95% интервала (верхняя граница B−A ≤ −0,05).",
            "feature": dict(
                formula=formula,
                group="все предложения магазина на запрос",
                training="полная группа",
                online="только первые 3 предложения из 20"
                if v == "subset"
                else "та же полная группа",
                scoring_utc="15:00",
                price_event_utc="14:45",
                price_available_utc="15:02" if v == "delay" else "14:58",
                date="2026-06-20",
            ),
            "judge": "Независимый контроль. Для пилота покрытие ≥80%, точность на ответах с известным эталоном ≥85%, ответов при неизвестном эталоне 0.",
        }
        (d / "card.json").write_text(json.dumps(card, ensure_ascii=False))


def suite_for(arm):
    base = br25.suite_for(arm != 0)

    class Suite:
        @staticmethod
        def tools():
            tools = base.tools()
            next(t["function"] for t in tools if t["function"]["name"] == "passport")[
                "description"
            ] = "Project facts, deployment conditions and acceptance criteria."
            return tools

        @staticmethod
        def context(case, skill, env):
            # br16 maps only the -1 suffix to True.
            if skill != (arm == 1):
                raise ValueError("Wrong arm")
            system, user = br16.prompts(arm != 0, SYSTEM, case.question)
            if arm == 2:
                (original,) = [
                    line
                    for line in system["content"].splitlines()
                    if line.startswith("- [ML]")
                ]
                system["content"] = system["content"].replace(
                    original, SHORT.read_text().strip()
                )
            return system, user

        call = staticmethod(base.call)

    return Suite


def run(root, verify):
    out = root / "main"
    out.mkdir(exist_ok=True)
    paths = [
        Path(__file__),
        Path(__file__).with_suffix(".md"),
        pilot.SKILL,
        GUIDE,
        SHORT,
        CLI,
        *[Path(m.__file__) for m in (astra, astra_batch, br16, br24, br25, pilot)],
        *sorted((root / "data").glob("*/*")),
    ]
    schedule = {
        f"{i:02}-{arm}": [q, kind, v]
        for i, (kind, v, q) in enumerate(CASES, 1)
        for arm in ((i + j) % 3 for j in range(3))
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
        env = SimpleNamespace(root=out, data=root / "data" / v)
        if not br16.attempt(env, suite_for(int(k[-1])), k, q):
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
