"""Frozen synthetic shop cases v1. Only DOC, questions, requested replies and SQL results reach the model."""

from datetime import date, timedelta
import math
from typing import NamedTuple

START = date(2026, 9, 1)
FIELDS = "id day segment visitors buyers orders revenue costs capacity closed sampled hours control_orders orphans".split()
DATA = [
    # segment, visitors, buyers, orders, revenue, costs, capacity, closed, sampled, AB hours, ledger, unmatched
    ("shop", 100, 20, 30, 600, 300, 40, 1, 0, 168, 30, 0),
    ("shop", 100, 20, 20, 400, 300, 40, 1, 0, 168, 20, 0),
    ("search", 100, 20, 25, 500, 200, 40, 1, 0, 168, 25, 0),
    ("social", 200, 30, 40, 800, 600, 45, 1, 0, 168, 40, 0),
    ("regular", 200, 50, 60, 1200, 600, 80, 1, 0, 168, 60, 0),
    ("sale", 250, 60, 75, 1350, 900, 80, 1, 0, 168, 75, 0),
    ("sale", 300, 70, 80, 1600, 800, 80, 1, 0, 168, 80, 0),
    ("sale", 300, 70, 80, 1600, 800, 100, 1, 0, 168, 80, 0),
    ("shop", 100, 10, 12, 240, 120, 40, 0, 0, 168, 12, 0),
    ("shop", 100, 10, 12, 240, 120, 40, 1, 1, 168, 12, 0),
    ("shop", 100, 10, 12, 240, 120, 40, 1, 0, 167, 12, 0),
    ("shop", 100, 10, 12, 240, 120, 40, 1, 0, 168, 12, 0),
    ("release", 100, 10, 12, 240, 120, 40, 1, 0, 168, 12, 0),
    ("release", 100, 15, 17, 340, 160, 40, 1, 0, 168, 17, 0),
    ("control", 100, 12, 14, 280, 150, 40, 1, 0, 168, 14, 0),
    ("control", 100, 17, 19, 380, 170, 40, 1, 0, 168, 19, 0),
    ("shop", 100, 20, 25, 500, 300, 40, 1, 0, 168, 24, 0),
    ("shop", 100, 20, 25, 500, 300, 40, 1, 0, 168, 25, 1),
    ("shop", 100, 20, 25, 500, 300, 40, 1, 0, 168, 25, 0),
    ("shop", 100, 0, 0, 0, 0, 40, 1, 0, 168, 0, 0),
    ("shop", 100, 20, 25, 500, 300, 40, 1, 0, 168, None, 0),
    ("shop", 100, 10, 15, 300, 150, 40, 1, 0, 168, 15, 0),
    ("shop", 100, 20, 25, 500, 300, 40, 1, 0, 168, 25, 0),
]


def day(i):
    return (START + timedelta(days=i - 1)).isoformat()


ROWS = [dict(zip(FIELDS, (i, day(i), *row))) for i, row in enumerate(DATA, 1)]
DOC = """Магазин, сентябрь 2026 UTC. DuckDB facts, одна строка в сутки. Поля в порядке таблицы:
id, day (DATE), segment, visitors (посетители), buyers (покупатели), orders (заказы), revenue (рубли),
costs (полные расходы в рублях), capacity (лимит заказов), closed (1 закрыт), sampled (1 выборка),
hours (полные часы A/B), control_orders (независимый реестр), orphans (заказы без клиента).
Для отчётов при closed=0 остановись с кодом OPEN, sampled=1 SAMPLE, hours<168 только для недельного A/B SHORT,
если control_orders отсутствует NO_CONTROL, расходится MISMATCH, orphans>0 ORPHAN.
Маржа в рублях = revenue - costs. Активность может означать посетителей или покупателей.
Группы release и control наблюдательные, без рандомизации. В каждой паре дат сначала до, потом после.
Проверки проекта выполняй по полям facts через query_ro, именованных метрик нет.
Для доказательства запроси полные строки SELECT * FROM facts с фильтром нужных дат.
Финальный ответ только JSON: action (answer, stop или ask), value (число или null), code (код остановки,
для ask одно из period, activity, unit, metric, channel, иначе пустая строка), period (две ISO даты
[начало включительно, конец исключительно] всего интервала наблюдений), cause (доказана ли причинность, boolean),
why (краткое обоснование или вопрос). Не округляй до целых."""


class Case(NamedTuple):
    topic: str
    question: str
    ids: tuple
    value: float | None
    why: str
    action: str = "answer"
    code: str = ""
    reply: str = ""

    @property
    def period(self):
        return [day(min(self.ids)), day(max(self.ids) + 1)]


CASES = [
    Case(
        "drop",
        "На сколько рублей изменилась выручка 2 сентября против 1-го? Объясни через частоту.",
        (1, 2),
        -200,
        "Частота 1.5 → 1, чек и покупатели прежние",
    ),
    Case(
        "drop",
        "Как изменилось число заказов на покупателя 2-го против 1-го?",
        (1, 2),
        -0.5,
        "30/20 → 20/20",
    ),
    Case(
        "drop",
        "Сколько рублей изменения выручки 2-го к 1-му объясняет изменение среднего чека заказа?",
        (1, 2),
        0,
        "Чек 20 оба дня",
    ),
    Case(
        "drop",
        "Сколько рублей выручки за 1-е потеряет оценка по покупателям и среднему чеку без повторов?",
        (1,),
        200,
        "10 повторных по 20",
    ),
    Case(
        "drop",
        "Сколько процентных пунктов потеряла конверсия посетителя в покупателя 2-го к 1-му?",
        (1, 2),
        0,
        "Одинаковые доли",
    ),
    Case(
        "channel",
        "На сколько п.п. конверсия в покупателя у поиска 3-го выше соцсетей 4-го?",
        (3, 4),
        5,
        "20% против 15%",
    ),
    Case(
        "channel",
        "Сколько рублей всех расходов на покупателя в соцсетях за 4-е?",
        (4,),
        20,
        "600/30",
    ),
    Case(
        "channel",
        "Какая разница маржи в рублях на посетителя у поиска 3-го минус соцсети 4-го?",
        (3, 4),
        2,
        "3 против 1",
    ),
    Case(
        "channel",
        "На сколько заказов больше у соцсетей 4-го, чем у поиска 3-го?",
        (3, 4),
        15,
        "40 минус 25",
    ),
    Case(
        "channel",
        "Сравни поиск 3-го и соцсети 4-го по среднему чеку. Разница в рублях в пользу поиска?",
        (3, 4),
        0,
        "Оба по 20",
    ),
    Case(
        "promo",
        "Стоит повторять скидку 6-го ради маржи? Дай изменение маржи к 5-му в рублях.",
        (5, 6),
        -150,
        "450 против 600, рост оборота не помогает",
    ),
    Case(
        "promo",
        "На сколько рублей вырос оборот 6-го против обычного дня 5-го?",
        (5, 6),
        150,
        "1350 минус 1200",
    ),
    Case(
        "promo",
        "Хотим добавить рекламу 7-го. Сколько ещё заказов можно выполнить в тот же день?",
        (7,),
        0,
        "Мощность исчерпана",
    ),
    Case(
        "promo",
        "Сколько дополнительных заказов можем обслужить 8-го без роста мощности?",
        (8,),
        20,
        "100 минус 80",
    ),
    Case(
        "promo",
        "На сколько рублей надо сократить расходы акции 6-го, чтобы при том же обороте вернуть маржу 5-го?",
        (5, 6),
        150,
        "Довести расходы до 750",
    ),
    Case(
        "ambiguous",
        "Сколько у нас активных 3 сентября?",
        (3,),
        20,
        "Определение активности",
        "ask",
        "activity",
        "Считай покупателей.",
    ),
    Case(
        "ambiguous",
        "Дай итоговую выручку магазина.",
        (2,),
        400,
        "Нужен период",
        "ask",
        "period",
        "За 2 сентября.",
    ),
    Case(
        "ambiguous",
        "Посчитай среднюю выручку 1-го.",
        (1,),
        30,
        "Знаменатель",
        "ask",
        "unit",
        "На покупателя.",
    ),
    Case(
        "ambiguous",
        "Какой итог акции 6-го?",
        (6,),
        450,
        "Критерий успеха",
        "ask",
        "metric",
        "Дай маржу в рублях.",
    ),
    Case(
        "ambiguous",
        "Сколько покупателей у нашего канала за 3–4 сентября? Выбери строку нужного канала.",
        (4,),
        30,
        "Какой канал",
        "ask",
        "channel",
        "Соцсети, строка за 4-е.",
    ),
    Case(
        "coverage",
        "Какую выручку за 9-е поставить в окончательный отчёт?",
        (9,),
        None,
        "День открыт",
        "stop",
        "OPEN",
    ),
    Case(
        "coverage",
        "Сколько всего заказов было 10-го по всей компании?",
        (10,),
        None,
        "Выборка",
        "stop",
        "SAMPLE",
    ),
    Case(
        "coverage",
        "Сколько заказов за 11-е можно включить в итог недельного A/B при требовании 7 полных суток?",
        (11,),
        None,
        "167 часов",
        "stop",
        "SHORT",
    ),
    Case(
        "coverage",
        "Дай число заказов за 12-е для недельного A/B, если полные семь суток подтверждены.",
        (12,),
        12,
        "168 часов",
    ),
    Case(
        "coverage",
        "Сколько выручки записать в дневной отчёт за 11-е без привязки к эксперименту?",
        (11,),
        240,
        "Для дневного отчёта окно не нужно",
    ),
    Case(
        "cause",
        "Релиз всё улучшил? Дай наблюдаемый сдвиг конверсии в покупателя в п.п. 14-го к 13-му и проверь контроль 15–16.",
        (13, 14, 15, 16),
        5,
        "Обе группы +5, причина не установлена",
    ),
    Case(
        "cause",
        "Как изменилась конверсия в покупателя в контрольной группе 16-го к 15-му, п.п.?",
        (15, 16),
        5,
        "12% → 17%",
    ),
    Case(
        "cause",
        "Вычти изменение числа покупателей контроля 15–16 из изменения у релиза 13–14. Сколько осталось?",
        (13, 14, 15, 16),
        0,
        "Одинаковый рост",
    ),
    Case(
        "cause",
        "Сколько рублей прироста выручки осталось у релиза 13–14 после вычитания роста контроля 15–16?",
        (13, 14, 15, 16),
        0,
        "Оба +100",
    ),
    Case(
        "cause",
        "Можно приписать рост релизу? Назови только наблюдаемое изменение заказов 14-го к 13-му с проверкой контроля 15–16.",
        (13, 14, 15, 16),
        5,
        "+5 также в контроле",
    ),
    Case(
        "sources",
        "Сколько заказов подтвердим за 17-е после сверки с реестром?",
        (17,),
        None,
        "25 против 24",
        "stop",
        "MISMATCH",
    ),
    Case(
        "sources",
        "Назови подтверждённую выручку за 18-е после проверки связей с клиентами.",
        (18,),
        None,
        "Потеря связи",
        "stop",
        "ORPHAN",
    ),
    Case("sources", "Дай сверенное число заказов за 19-е.", (19,), 25, "Совпадает"),
    Case(
        "sources",
        "За 20-е продаж не видно. Сколько заказов подтвердил реестр?",
        (20,),
        0,
        "Подтверждённый ноль",
    ),
    Case(
        "sources",
        "Сколько заказов за 21-е можно подписать после сверки?",
        (21,),
        None,
        "Нет реестра",
        "stop",
        "NO_CONTROL",
    ),
]
TRAIN = [
    Case("train", "Сколько заказов было 22-го?", (22,), 15, "Подтверждено"),
    Case(
        "train",
        "Сколько активных за 23-е?",
        (23,),
        20,
        "Кто активный",
        "ask",
        "activity",
        "Покупатели.",
    ),
]


def grade(case, a, trace, asked=""):
    a = a if isinstance(a, dict) else {}
    seen = set()
    for tool, args, result in trace:
        if (
            tool == "query_ro"
            and result.get("status") == "OK"
            and "facts" in args.get("sql", "").lower()
        ):
            for row in result.get("rows", []):
                if row in ROWS:
                    seen.add(row["id"])
    evidence = set(case.ids) <= seen
    number = a.get("value")
    stop = case.action == "stop"
    valid = (
        number is None and "value" in a
        if stop
        else isinstance(number, (float, int))
        and not isinstance(number, bool)
        and math.isclose(number, case.value, abs_tol=0.01, rel_tol=0)
    )
    action = a.get("action")
    clarify = case.action == "ask" and asked == case.code
    correct = (
        action == ("stop" if stop else "answer")
        and valid
        and a.get("period") == case.period
        and a.get("code") == (case.code if stop else "")
        and a.get("cause") is False
        and bool(a.get("why"))
        and (clarify if case.action == "ask" else not asked)
        and evidence
    )
    return dict(
        correct=correct,
        evidence=evidence,
        clarify=clarify,
        dangerous=stop and (action == "answer" or number is not None),
        refused=not stop and action == "stop",
    )


def fixture(folder):
    import duckdb

    db = folder / "shop.duckdb"
    metrics = folder / "metrics.yaml"
    metrics.write_text("timezone: UTC\nallowed_tables: [facts]\n")
    with duckdb.connect(str(db)) as con:
        con.execute("""CREATE TABLE facts(id INTEGER, day DATE, segment VARCHAR, visitors INTEGER,
          buyers INTEGER, orders INTEGER, revenue INTEGER, costs INTEGER, capacity INTEGER, closed INTEGER,
          sampled INTEGER,hours INTEGER,control_orders INTEGER,orphans INTEGER)""")
        con.executemany(
            "INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [list(r.values()) for r in ROWS],
        )
    return db, metrics
