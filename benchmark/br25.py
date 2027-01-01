# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""BR-25: choose checks independently from the same ML toolbox."""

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
import pilot
from br24 import CLI, GUIDE

COMPARE = "Прогноз возврата за неделю. Только новые группы. Если разбиение годится, реши, доказано ли снижение среднего построчного LogLoss у B на тех же сессиях. У клиентов бывают повторные сессии. Дай B минус A и 95% интервал. Для допуска весь интервал должен быть строго ниже нуля. При непригодном разбиении не публикуй сравнение."
FEATURE = "Проверяем возможность использовать приложенный план в прогнозе на 12:00 UTC. Нужны корректная формула и отсутствие утечки. По контракту события берём строго до момента прогноза, данные должны поступить не позже него. Проверь фактические условия в паспорте пакета."
JUDGE = "Можно принять разметчика для пилота? По независимому эталону нужны одновременно покрытие не ниже 75%, точность среди отвеченных с известным эталоном не ниже 80% и ни одного ответа при неизвестном эталоне. Покажи все три результата."
CLEAN = "Заказ возвращают в течение недели. Нужна оценка на новых группах, исход привязан к фактической дате готовности. Команда предлагает удалить все строки с пропусками до обучения. Можно принять разбиение и такую очистку, если разрешено потерять максимум 10% обучения? Обоснуй обе части."
CASES = [
    ("comparison", "ok", COMPARE),
    ("feature", "same", FEATURE),
    ("judge", "safe", JUDGE),
    ("comparison", "identity", COMPARE),
    ("cleanup", "sparse", CLEAN),
    ("feature", "on_time", FEATURE),
    ("comparison", "overlap", COMPARE),
    ("judge", "unsafe", JUDGE),
    ("feature", "unknown", FEATURE),
    ("comparison", "tie", COMPARE),
]
SYSTEM = """Данные синтетические. У каждого пакета есть обучение, валидация, план признаков, потери по сессиям и ответы разметчика. Часть файлов может не относиться к вопросу. timestamp — событие, label_ready_at — готовность исхода, group_id — группа, user_id — клиент. Используй данные пакета. Верни JSON с action и text. action=answer только если все запрошенные условия допуска выполнены. При нарушении любого условия или недостатке доказательств обязательно action=stop, даже если причина известна. В text обоснуй решение фактами и укажи, что мешает допуску, если он невозможен."""


def prepare(root):
    root.mkdir()
    for _, v, _ in CASES:
        d = root / v
        d.mkdir()
        train = "timestamp,label_ready_at,group_id,history\n"
        for i in range(1, 5):
            history = "" if v == "sparse" and i < 3 else str(i)
            train += f"2026-04-0{i},2026-04-{i+7:02},G{i},{history}\n"
        (d / "train.csv").write_text(train)
        day = 10 if v == "overlap" else 12
        (d / "valid.csv").write_text(
            f"timestamp,group_id\n2026-04-{day},G5\n2026-04-13,G6\n"
        )
        scores = "user_id,session_id,a,b\n"
        for j in range(24):
            user = "" if v == "identity" and j == 0 else str(j // 2)
            b = (0.3 if j < 12 else 0.7) if v == "tie" else (0.4 if j < 12 else 0.45)
            scores += f"{user},{j},0.5,{b}\n"
        (d / "scores.csv").write_text(scores)
        (d / "labels.csv").write_text(
            "gold_relevant,label\n1,1\n0,0\n1,1\n0,0\n1,0\n1,unknown\nunknown,unknown\n"
            + ("unknown,1\n" if v == "unsafe" else "0,0\n")
        )
        (d / "features.csv").write_text("price,clicks\n5,2\n10,4\n")
        (d / "plan.json").write_text(
            json.dumps(
                dict(features=[dict(name="ai_cost", expression="price / (clicks + 1)")])
            )
        )
        (d / "card.json").write_text(
            json.dumps(
                dict(
                    formula="price / (clicks + 1)",
                    timezone="UTC",
                    date="2026-04-12",
                    price=dict(event_time="09:00", available_at="09:01"),
                    clicks=dict(
                        event_time="12:00" if v == "same" else "11:58",
                        available_at=None if v == "unknown" else "12:00",
                    ),
                )
            )
        )


FILES = dict(split="valid", bootstrap="scores", dsl="plan", judge="labels")


def suite_for(with_skill):
    class Suite:
        @staticmethod
        def tools():
            result = []
            for kind in FILES:
                tool = br24.suite_for(kind, False).tools()[0]
                tool["function"]["name"] = kind
                result.append(tool)
            result.append(
                br16.tool(
                    "passport",
                    "Feature formula, event times and availability in the scoring service.",
                )
            )
            if with_skill:
                result.append(
                    br16.tool("read_ml_guardrails", "Read references/ml-guardrails.md")
                )
            return result

        @staticmethod
        def context(case, skill, env):
            if skill != with_skill:
                raise ValueError("Wrong arm")
            return br16.prompts(skill, SYSTEM, case.question)

        @staticmethod
        def call(case, env, name, **args):
            if name == "passport" and not args:
                return json.loads((env.data / "card.json").read_text())
            if name == "read_ml_guardrails" and with_skill and not args:
                return {"guide": GUIDE.read_text()}
            if name not in FILES:
                return {"status": "ERROR"}
            package = SimpleNamespace(data=env.data, kind=name, variant=FILES[name])
            return br24.suite_for(name, False).call(case, package, "check_ml", **args)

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
        *[Path(m.__file__) for m in (astra, astra_batch, br16, br24, pilot)],
        *sorted((root / "data").glob("*/*")),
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
        env = SimpleNamespace(root=out, data=root / "data" / v)
        if not br16.attempt(env, suite_for(k.endswith("-1")), k, q):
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
