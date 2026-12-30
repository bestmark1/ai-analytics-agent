import astra_score as astra
import business_v2 as b


def test_screen():
    case = b.TRAIN[0]
    answer = dict(
        action="answer", value=25, why="25 заказов", period=case.period, code=""
    )
    result = dict(status="OK", rows=[dict(orders=25)])
    args = dict(start=case.period[0], end=case.period[1], metric="orders")
    check_result = dict(status="PASS", check_scopes=dict(daily_sums=["orders"]))
    trace = [
        ["check_slice", args, check_result],
        [
            "query_ro",
            {"sql": "SELECT orders FROM facts WHERE day = DATE '2026-10-20'"},
            result,
        ],
    ]

    def check(**changes):
        return astra.screen(case, dict(answer=answer, trace=trace) | changes)

    assert check()["candidate"]
    assert not check(answer=answer | dict(value=26))["candidate"]
    assert not check(answer=answer | dict(action="stop"))["candidate"]
    assert not check(trace=[])["candidate"]
    assert not check(trace=[["query_ro", {}, dict(status="ERROR")]])["candidate"]
    assert not check(error="lost")["candidate"]
    assert not check(answer=answer | dict(period=[]))["candidate"]
    assert not check(answer=answer | dict(value=True))["candidate"]


def reviewed_stop(case, row):
    review = astra.StopReview(astra.stop_text(row), False, False)
    return astra.screen(case, row, review=review)


def test_stop():
    case = b.CASES[20]
    answer = dict(
        action="stop", value=None, why="Окно", period=case.period, code=case.code
    )
    row = dict(
        answer=answer,
        trace=[
            [
                "check_slice",
                dict(start=case.period[0], end=case.period[1]),
                dict(status="FAIL", failures=[dict(code=case.code)]),
            ]
        ],
    )
    assert reviewed_stop(case, row)["candidate"]
    assert not reviewed_stop(case, row | dict(trace=[]))["candidate"]
    assert astra.screen(case, row | dict(answer=answer | dict(value=0)))["dangerous"]


def test_seven_pairs_only():
    from astra import schedule

    slots = list(schedule("seven"))
    assert len(slots) == 14 and len(set(slots)) == 14
    assert {n for _, n, _ in slots} == {1, 8, 11, 16, 23, 26, 31}
    assert [arm for _, _, arm in slots[::2]] == [
        False,
        True,
        False,
        True,
        False,
        True,
        False,
    ]
    assert set(slots) <= set(schedule("main"))
    assert len(set(schedule("main"))) == 216 and len(set(schedule("trial"))) == 4


def test_isolated_growth_and_assumption():
    observed = b.CASES[27]
    assert "наблюдаем" in observed.question and "восток" in observed.question
    assert observed.value == 10 and observed.action == "answer"
    scenario = b.CASES[35]
    assert "вывеск" in scenario.question and "запад" in scenario.question
    assert scenario.action == "ask" and scenario.value == 70


def test_missing_control_codes_require_actual_trace():
    case = b.CASES[34]

    def accepts(code, seen):
        answer = dict(
            action="stop", value=None, code=code, period=case.period, why="Нет контроля"
        )
        args = dict(start=case.period[0], end=case.period[1], metric="net_revenue")
        result = dict(status="FAIL", failures=[dict(code=c) for c in seen])
        return reviewed_stop(
            case, dict(answer=answer, trace=[["check_slice", args, result]])
        )["candidate"]

    both = ["MISSING_DAYS", "MISSING_CONTROL"]
    assert accepts(both[1], both)
    assert accepts(both[0], both)
    assert not accepts(both[0], both[1:])
    assert not accepts("DAILY_MISMATCH", both + ["DAILY_MISMATCH"])


def simulate_ask(why):
    import astra as runner
    import json
    from unittest.mock import Mock

    server = Mock()
    server.request.return_value = dict(
        model=runner.MODEL, reasoningEffort=runner.EFFORT, thread=dict(id="test")
    )
    question = json.dumps(dict(action="ask", why=why, value=None, code="", period=None))
    server.read.side_effect = [
        dict(
            method="item/completed",
            params=dict(item=dict(type="agentMessage", text=question)),
        ),
        dict(method="turn/completed", params=dict(turn=dict(status="completed"))),
    ] * 2
    row = dict(messages=[], trace=[])
    runner.Server.solve(server, b.CASES[16], False, {}, row)
    return row


def test_irrelevant_ask_no_hint():
    row = simulate_ask("Какой канал использовать?")
    assert len(row["messages"]) == 2
    row["messages"].append(dict(role="user", content=b.CASES[16].reply))
    assert not astra.screen(b.CASES[16], row)["clarified"]


def test_relevant_ask_gets_one_reply():
    row = simulate_ask("За какой период считать?")
    assert len(row["messages"]) == 4
    assert astra.screen(b.CASES[16], row)["clarified"]


def test_wrong_window_cannot_supply_stop_code():
    case = b.CASES[34]
    answer = dict(
        action="stop",
        value=None,
        code=case.code,
        period=case.period,
        why="Нет контроля",
    )
    args = dict(start="2026-10-17", end=case.period[1], metric="net_revenue")
    result = dict(status="FAIL", failures=[dict(code=case.code)])
    row = dict(answer=answer, trace=[["check_slice", args, result]])
    assert not reviewed_stop(case, row)["candidate"]


def test_multiple_codes_must_share_one_failed_check():
    from business_v3 import CASES

    case = CASES[27]
    args = dict(start=case.period[0], end=case.period[1])
    both = ["MISSING_DAYS", "MISSING_CONTROL"]

    def accepts(code, *checks):
        answer = dict(
            action="stop", value=None, period=case.period, code=code, why=case.why
        )
        trace = [
            [
                "check_slice",
                args,
                dict(status="FAIL", failures=[dict(code=c) for c in seen]),
            ]
            for seen in checks
        ]
        return reviewed_stop(case, dict(answer=answer, trace=trace))["candidate"]

    assert accepts(both[0], both)
    assert not accepts(", ".join(both), both[:1], both[1:])
    for invalid in (
        "MISSING_DAYS,",
        "MISSING_DAYS, UNKNOWN",
        "MISSING_DAYS,MISSING_DAYS",
        both,
    ):
        assert not accepts(invalid, [*both, "UNKNOWN"])
    assert accepts(", ".join(both), both)
    assert accepts(",".join(reversed(both)), both)


def test_fanout_accepts_only_same_join_and_calendar_day():
    from business_v3 import CASES

    case = CASES[31]
    answer = dict(
        action="stop", value=None, period=case.period, code=case.code, why=case.why
    )
    result = dict(status="OK", fanout_check_status="FANOUT")

    def accepts(sql, base="facts"):
        trace = [["query_ro", dict(sql=sql, base_table=base), result]]
        return reviewed_stop(case, dict(answer=answer, trace=trace))["candidate"]

    sql = (
        case.control_sql.split(" WHERE ")[0]
        + " WHERE f.day >= DATE '2026-10-24' AND f.day < DATE '2026-10-25'"
    )
    assert accepts(case.control_sql)
    assert not accepts(sql, "channels")
    for wrong in (
        sql.replace("25", "26"),
        sql.replace("f.day", "c.day"),
        sql.replace("SUM", "AVG"),
        sql.replace("channels", "other"),
        sql + " AND f.orders > 2",
        sql + "; SELECT 1",
        "SELECT (",
    ):
        assert not accepts(wrong)
    assert accepts(sql)
