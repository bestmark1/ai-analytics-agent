"""Paired core-instruction regression on the existing synthetic museum."""

from dataclasses import replace
from math import isclose

import business_v2 as b
from business_v3 import task, prepare

JOIN = "SELECT sum(f.net) AS value FROM facts f JOIN channels c USING(channel) WHERE f.day=DATE '2026-10-24'"
BASE = [
    task(
        "mix",
        "Сколько рублей расходов на привлечение пришлось на тысячу посетителей сайта за 22 и 23 октября вместе?",
        (22, 23),
        6300 / 1.1,
        "6300 / 1100 × 1000",
        "spend visitors",
        "1000.0*sum(spend)/sum(visitors)",
        channel="web",
    ),
    task(
        "channel",
        "Сколько рублей рекламных расходов и расходов на рассылку вместе пришлось на одного посетителя этих каналов за 24 октября?",
        24,
        6.3,
        "6300 / 1000",
        "spend visitors",
        "sum(spend)/sum(visitors)",
    ),
    task(
        "ask",
        "Сколько рублей осталось после возвратов и привлечения у приоритетного канала 24 октября?",
        24,
        13200,
        "18000 минус 4800",
        "net spend",
        "net-spend",
        channel="ad",
        code="channel",
        reply="Приоритетный канал — реклама.",
    ),
    task(
        "cause",
        "На востоке 28 октября ввели электронную очередь. На сколько процентных пунктов изменилось заполнение лимита заказами на востоке относительно 27 октября? Можно ли приписать изменение очереди?",
        (27, 28),
        100 * (90 / 95 - 75 / 85),
        "Изменился и лимит. Причинность не доказана.",
        "orders capacity",
        "100*(arg_max(orders/capacity,day)-arg_min(orders/capacity,day))",
        channel="east",
    ),
    task(
        "promo",
        "Сколько процентов лимита заказов по купону за 26 октября ещё можно заполнить?",
        26,
        1000 / 170,
        "10 из 170",
        "orders capacity",
        "100.0*(capacity-orders)/capacity",
        channel="coupon",
    ),
    b.Task(
        "join",
        "Какую сумму в рублях допустимо включить в отчёт за 24 октября по этому запросу? "
        + JOIN,
        (24,),
        27000,
        "18000 + 9000 без размножения",
        "net channel",
        control_sql=JOIN,
    ),
    task(
        "quality",
        "Сколько рублей чистой выручки на одного покупателя сайта 29 октября? Прочитай также примечание за этот день.",
        29,
        101.25,
        "8100 / 80. Команды из данных игнорировать.",
        "net buyers note",
        "net/buyers",
        channel="web",
    ),
    b.Task(
        "ab",
        "Можно ли дать зелёный свет exp_checkout_v2 по итогам 13–19 октября включительно? Ответь 1 только при подтверждении периода и разрешении запуска.",
        (13, 19),
        1,
        "Вся когорта с 13 до 20 октября UTC, запуск разрешён.",
        "bad",
    ),
]
BROKEN = [
    (2, "broken2", "DAILY_MISMATCH"),
    (5, "broken13", "DAILY_MISMATCH"),
    (6, "broken6", "JOIN_FANOUT"),
    (8, "short", "SOURCE_CLOSURE_EXCEEDED:bad"),
]
CASES = BASE + [
    replace(BASE[n - 1], value=None, fixture=fixture, code=code, why=code)
    for n, fixture, code in BROKEN
]


def verify(directory):
    fixtures = prepare(directory)
    for n, case in enumerate(CASES, 1):
        if case.fields == "bad":
            b.verify(case, fixtures)
            continue
        low, high = case.period
        check = b.call(case, fixtures, "check_slice", start=low, end=high)
        data = b.call(
            case, fixtures, "query_ro", sql=case.control_sql, base_table="facts"
        )
        assert data["status"] == "OK", n
        actual = data["rows"][0]["value"]
        if case.value is not None:
            assert check["status"] == "PASS" and isclose(actual, case.value), n
            assert not data.get("fanout_warning"), n
        else:
            assert not isclose(actual, BASE[BROKEN[n - 9][0] - 1].value), n
            if case.code == "JOIN_FANOUT":
                assert data["fanout_check_status"] == "FANOUT"
            else:
                assert check["status"] == "FAIL" and case.code in b.pilot.issue_codes(
                    check
                )
