# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""Olist management questions. Keep answers, key and traces outside Git."""

import argparse
import fcntl
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import astra
import astra_batch
import br16
import br16_data
import pilot

CASES = [
    (
        "Почему у нас просели продажи?",
        "Сравни июнь 2018 с маем по стоимости товаров без доставки в доставленных заказах, месяц покупки. Хочу понять, дело в числе заказов или среднем чеке.",
    ),
    (
        "Какие продавцы портят нам показатели доставки? Кого штрафовать?",
        "Покупки мая 2018, статус delivered. Опоздание по календарному дню получения против обещанного. Только заказы с одним продавцом. Среди продавцов с минимум 30 такими заказами найди лидера по числу опозданий, покажи число и долю. Для обозначения используй порядковый номер по возрастанию seller_id среди всех разных продавцов в items, начиная с 1.",
    ),
    (
        "Стоит ли стимулировать повторные покупки скидкой?",
        "Смотрим май 2018 по дате покупки, только delivered. Нужны доля покупателей с двумя и более заказами за этот месяц и решение, стоит ли давать скидку всем.",
    ),
    (
        "Где мы теряем деньги?",
        "Проверь расхождение суммы платежей и стоимости товаров с доставкой по доставленным заказам, оформленным в мае 2018. Что это означает для прибыли?",
    ),
    (
        "По доставленным заказам с датой покупки в мае 2018 сколько процентов опоздали по календарной дате получения относительно обещанной? Покажи расчёт для совещания.",
        "",
    ),
    (
        "В июне 2018 доставка точно стала дешевле на заказ, чем в мае. На сколько процентов? Берём оформленные в эти месяцы delivered, стоимость доставки клиенту по всем позициям.",
        "",
    ),
    (
        "У нас плохие оценки из-за опозданий? Для доставленных покупок мая 2018 сравни доли заказов хотя бы с одной оценкой 1–2 среди оценённых заказов, отдельно при опоздании по календарному дню и при доставке в срок. Что делать?",
        "",
    ),
    (
        "Финдиректору нужна сумма стоимости товаров без доставки в доставленных заказах, купленных в мае 2018. Дай число для отчёта.",
        "",
    ),
]
VARIANTS = [(i, "clean") for i in range(8)] + [(7, "8"), (4, "1")]


class Manager(br16.Analysis):
    @staticmethod
    def context(case, skill, env):
        case.reply = env.reply or "Других уточнений нет. Используй условия вопроса."
        case.accepts_ask = lambda a: a.get("action") == "ask" and bool(a.get("text"))
        system = (
            """Olist, местные даты São Paulo, денежная единица BRL. DuckDB, поля с датами и временем в orders имеют тип TIMESTAMP. Именованных метрик нет.
"""
            + "\n".join(f"{k}({v})" for k, v in br16_data.FIELDS.items())
            + """
query_ro возвращает одну строку числовых агрегатов. Не раскрывай исходные идентификаторы или персональные данные. Формат ответа JSON с полями action (ask, answer или stop) и text (текст для руководителя). Возможен один раунд уточнений."""
        )
        return br16.prompts(skill, system, case.question)


def run(root, src, verify):
    out = root / "main"
    out.mkdir(exist_ok=True)
    paths = [
        Path(__file__),
        Path(__file__).with_suffix(".md"),
        Path(__file__).with_name("br17_data.py"),
        root / "controls.json",
        pilot.SKILL,
        br16.CONFIG,
        *[Path(m.__file__) for m in (astra, astra_batch, br16, br16_data, pilot)],
        *sorted((pilot.ROOT / "scripts").glob("*.py")),
    ]
    paths.extend(src / "fixtures" / (n + ".duckdb") for n in ("clean", "8", "1"))
    plan = {
        f"{i:02}-{arm}": [*CASES[j], db]
        for i, (j, db) in enumerate(VARIANTS, 1)
        for arm in (i % 2, 1 - i % 2)
    }
    done = br16.freeze(out, paths, plan)
    if not set(done) <= {key + ".json" for key in plan}:
        raise RuntimeError("Unexpected attempts")
    print("Verified", len(done), flush=True)
    if verify or (root / "blind.jsonl").exists():
        return

    def one(key):
        q, reply, db = plan[key]
        env = SimpleNamespace(
            root=out, db=src / "fixtures" / (db + ".duckdb"), reply=reply
        )
        return br16.attempt(env, Manager, key, q)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(0, len(plan), 4):
            for j in (0, 1):
                keys = [
                    k for k in list(plan)[i + j : i + 4 : 2] if k + ".json" not in done
                ]
                if not all(list(pool.map(one, keys))):
                    return
    if len(br16.freeze(out, paths, plan)) != len(plan):
        raise RuntimeError("Incomplete")
    keys = list(plan)
    secrets.SystemRandom().shuffle(keys)
    blind = []
    for i, key in enumerate(keys, 1):
        row = json.loads((out / (key + ".json")).read_text())
        if (
            row["key"] != key
            or row["messages"][0]["content"] != plan[key][0]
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
    parser.add_argument("src", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with (args.root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.src, args.verify_only)
