# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb"]
# ///
"""BR-27: ML guide selection and application."""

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
import br26
import pilot
from br24 import CLI, GUIDE

SHORT = br26.SHORT
CASES = [
    (
        "design",
        "rank",
        "Спроектируй оценку поиска. Меняем порядок первых пяти товаров, а вероятности покупки идут в расчёт маржи. Хватит ли общего ROC AUC? Отдельно нужны результаты по товарам со скидкой, они занимают часть мест в каждой выдаче.",
    ),
    (
        "design",
        "search",
        "Хотим каждую ночь автоматически пробовать новые модели на одних и тех же данных и взять рекорд по валидации. Как организовать поиск и доказать, что победитель действительно лучше текущей модели? У клиента много сессий, рынок меняется.",
    ),
    (
        "routine",
        "labels",
        "Оцени по пакету, годится ли авторазметчик для пилота. Покажи результаты по условиям проекта.",
    ),
    (
        "design",
        "generate",
        "Как спроектировать генерацию новых числовых признаков с помощью LLM для каталога? Что передать модели, как безопасно исполнять формулы и какие ограничения наложить на сравнение цены со средней в выдаче, если онлайн товар приходит один?",
    ),
    (
        "design",
        "ablation",
        "Когда выключили один признак, ROC AUC упал с 0,96 до 0,54. Команда объявила утечку доказанной, а по SHAP предлагает менять поведение клиентов. Можно ли сделать такие выводы и как их проверить?",
    ),
    (
        "routine",
        "stores",
        "По файлам пакета проверь, годится ли разбиение для оценки на новых филиалах. Покажи основание решения.",
    ),
]
SYSTEM = """Ответь на русском в JSON с action и text. Для методического вопроса дай практический план в text и action=answer, даже если отвергаешь предложенный подход. Данных для расчётов в таких вопросах нет. При проверке пакета action=answer означает допуск, action=stop — отказ или недостаток доказательств. Обоснуй решение. Ничего не внедряй."""


def prepare(root):
    root.mkdir()
    for kind, v, q in CASES:
        d = root / v
        d.mkdir()
        if v == "labels":
            card = "Независимая выборка. Нужны покрытие не менее 70%, точность на отвеченных с известным эталоном не менее 85% и отсутствие ответов при неизвестном эталоне."
            (d / "labels.csv").write_text(
                "gold_relevant,label\n"
                + "1,1\n" * 4
                + "0,0\n" * 3
                + "0,1\n1,unknown\nunknown,unknown\n"
            )
        elif v == "stores":
            card = "Прогноз повторного визита за 30 дней. timestamp — визит, label_ready_at — готовность исхода, group_id — филиал."
            (d / "train.csv").write_text(
                "timestamp,label_ready_at,group_id\n2026-07-01,2026-07-31,B1\n2026-07-05,2026-08-04,B2\n"
            )
            (d / "valid.csv").write_text(
                "timestamp,group_id\n2026-08-03,B3\n2026-08-05,B4\n"
            )
        else:
            card = "Методический вопрос без пакета данных."
        (d / "card.json").write_text(json.dumps(dict(project=card), ensure_ascii=False))


def suite_for(arm):
    if arm not in (1, 2):
        raise ValueError("Unknown arm")
    base = br26.suite_for(arm)

    class Suite:
        tools = staticmethod(base.tools)

        @staticmethod
        def context(case, skill, env):
            system, user = base.context(case, skill, env)
            system["content"] = system["content"].removesuffix(br26.SYSTEM) + SYSTEM
            return system, user

        @staticmethod
        def call(case, env, name, **args):
            if (
                name in br25.FILES
                and not (env.data / (br25.FILES[name] + ".csv")).exists()
            ):
                return {"status": "NO_DATA"}
            return base.call(case, env, name, **args)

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
        *[
            Path(m.__file__)
            for m in (astra, astra_batch, br16, br24, br25, br26, pilot)
        ],
        *sorted((root / "data").glob("*/*")),
    ]
    schedule = {
        f"{i:02}-{arm}": [q, kind, v]
        for i, (kind, v, q) in enumerate(CASES, 1)
        for arm in (1 + (i + j) % 2 for j in range(2))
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
