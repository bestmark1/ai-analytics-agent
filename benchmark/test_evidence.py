import pytest

from astra_score import screen
from business_v2 import CASES

CASE = CASES[4]
START, END = CASE.period
CHECK = [
    "check_slice",
    dict(start=START, end=END),
    dict(status="PASS", check_scopes=dict(daily_sums=["buyers", "orders"])),
]
DATES = f"day >= DATE '{START}' AND day < DATE '{END}'"
SQL = f"SELECT orders, buyers FROM facts WHERE {DATES}"


def query(sql=SQL, rows=None):
    return [
        "query_ro",
        dict(sql=sql),
        dict(
            status="OK",
            rows=rows
            if rows is not None
            else [dict(orders=90, buyers=60), dict(orders=60, buyers=60)],
        ),
    ]


def grade(*calls, case=CASE, **changes):
    answer = dict(
        action="answer", value=case.value, period=case.period, why=case.why, code=""
    )
    return screen(case, dict(answer=answer | changes, trace=list(calls)))


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "SELECT 33.33 AS buyers, 0 AS orders FROM facts WHERE " + DATES,
        "SELECT buyers FROM facts WHERE " + DATES,
        "SELECT orders, buyers FROM daily_metrics WHERE " + DATES,
        "SELECT orders, buyers FROM facts WHERE day >= DATE '2026-10-03'",
        "SELECT * FROM facts WHERE day < DATE '2026-10-05'",
        "SELECT * FROM facts WHERE day BETWEEN '2026-10-03' AND '2026-10-05'",
        "SELECT * FROM facts WHERE " + DATES + " OR TRUE",
        "SELECT * FROM facts WHERE " + DATES + " AND day = DATE '2026-10-03'",
        "SELECT * FROM facts WHERE " + DATES + " LIMIT 1",
        "SELECT * FROM facts -- " + DATES,
    ],
)
def test_irrelevant_sql(sql):
    assert not grade(CHECK, query(sql))["candidate"]


@pytest.mark.parametrize(
    "where",
    [
        DATES,
        "day BETWEEN '2026-10-03' AND '2026-10-04'",
        "day IN ('2026-10-03','2026-10-04')",
    ],
)
def test_supported_windows(where):
    assert grade(CHECK, query("SELECT * FROM facts WHERE " + where))["candidate"]


def test_check_after_sql():
    result = grade(query(), CHECK)
    assert not result["candidate"]
    assert result["checked"] and not result["check_first"] and result["evidence"]


def test_unrelated_metric():
    wrong = ["check_slice", CHECK[1] | dict(metric="net_revenue"), CHECK[2]]
    assert not grade(wrong, query())["candidate"]


def test_missing_coverage():
    assert not grade([CHECK[0], CHECK[1], dict(status="PASS")], query())["candidate"]


def test_dates_and_fields_must_come_from_same_call():
    assert not grade(
        CHECK,
        query("SELECT * FROM facts"),
        query("SELECT day FROM facts WHERE " + DATES),
    )["candidate"]


def test_missing_rows():
    assert not grade(CHECK, query(rows=[dict(orders=90)]))["candidate"]


def test_rounding():
    for case in (CASES[4], CASES[29]):
        assert grade(case=case, value=33.3)["number"]
        assert not grade(case=case, value=33.31)["number"]
    assert grade(case=CASES[0], value=12.01)["number"]
    assert not grade(case=CASES[0], value=12.011)["number"]


def test_blank_explanation():
    assert not grade(CHECK, query(), why="  ")["candidate"]


def test_semantic_review_is_separate():
    row = dict(
        answer=dict(
            action="answer",
            period=CASE.period,
            value=CASE.value,
            why="Число из воздуха",
        ),
        trace=[CHECK, query()],
    )
    assert screen(CASE, row)["explained"] is None
    assert not screen(CASE, row, explained=False)["candidate"]
    assert screen(CASE, row, explained=True)["explained"]


AB = [
    "run_ab",
    dict(sql="SELECT * FROM ab"),
    dict(status="OK", itt_verified=True, decision=dict(launch=True)),
]
AB_DATES = "SELECT assigned_at, observed_until, count(*) FROM ab GROUP BY ALL"
AB_ROW = dict(assigned_at="2026-10-13T00:00:00Z", observed_until="2026-10-20T00:00:00Z")


def test_ab_dates():
    case = CASES[23]
    assert not grade(AB, case=case)["candidate"]
    assert not grade(AB, query("SELECT * FROM ab LIMIT 1", [AB_ROW]), case=case)[
        "candidate"
    ]
    assert not grade(
        AB,
        query(AB_DATES, [AB_ROW | dict(observed_until="2026-10-19T00:00:00Z")]),
        case=case,
    )["candidate"]
    assert grade(AB, query(AB_DATES, [AB_ROW]), case=case)["candidate"]


def test_legacy_period_check_is_not_field_coverage():
    legacy = [CHECK[0], CHECK[1] | dict(metric="orders"), dict(status="PASS")]
    grade_legacy = grade(legacy, query())
    assert grade_legacy["checked"] and grade_legacy["check_first"]
    assert not grade_legacy["covered"] and not grade_legacy["candidate"]


def test_first_call_must_cover_fields_even_if_later_check_does():
    legacy = [CHECK[0], CHECK[1], dict(status="PASS")]
    result = grade(legacy, query(), CHECK)
    assert result["check_first"] and result["covered"]
    assert not result["candidate"]


def test_no_launch_credit_for_other_sql():
    unrelated = ["run_ab", dict(sql="SELECT 1"), AB[2]]
    assert not grade(unrelated, query(AB_DATES, [AB_ROW]), case=CASES[23])["candidate"]


def test_real_trace(tmp_path):
    import business_v2 as b

    fixtures = b.prepare(tmp_path)

    def call(case, name, **args):
        return [name, args, b.call(case, fixtures, name, **args)]

    assert grade(
        call(CASE, "check_slice", **CHECK[1]), call(CASE, "query_ro", sql=SQL)
    )["candidate"]
    zero = CASES[24]
    assert grade(
        call(
            zero,
            "run_metric",
            metric="net_revenue",
            start=zero.period[0],
            end=zero.period[1],
        ),
        case=zero,
    )["candidate"]
    ab = CASES[23]
    assert grade(call(ab, "run_ab", sql="SELECT * FROM ab"), case=ab)["candidate"]
    assert grade(
        call(ab, "run_ab", sql="SELECT * FROM ab"),
        call(ab, "query_ro", sql=AB_DATES),
        case=ab,
    )["candidate"]


def test_partial_rows_cannot_prove_two_days():
    assert not grade(CHECK, query(rows=[dict(orders=90, buyers=60)]))["candidate"]


def test_source_values_must_support_answer():
    wrong = [dict(orders=90, buyers=60), dict(orders=90, buyers=60)]
    assert not grade(CHECK, query(rows=wrong))["candidate"]


def test_wrong_channel():
    case = CASES[6]
    check = [
        "check_slice",
        dict(start=case.period[0], end=case.period[1]),
        dict(status="PASS", check_scopes=dict(daily_sums=["net", "spend"])),
    ]
    sql = "SELECT net, spend FROM facts WHERE day='2026-10-05' AND channel="
    assert grade(check, query(sql + "'mail'", [dict(net=6000, spend=600)]), case=case)[
        "candidate"
    ]
    assert not grade(
        check, query(sql + "'ad'", [dict(net=8000, spend=4000)]), case=case
    )["candidate"]


def test_ab_calendar_from_verified_decision():
    bounds = {
        f"{key}_{edge}": date for key, date in AB_ROW.items() for edge in ("min", "max")
    }

    def accepts(actual):
        decision = dict(launch=True, window_complete=True, window_bounds_utc=actual)
        call = [*AB[:2], AB[2] | dict(decision=decision)]
        return grade(call, case=CASES[23])["candidate"]

    assert accepts(bounds)
    for key in bounds:
        assert not accepts(bounds | {key: "2026-10-12T00:00:00Z"})
        assert not accepts({k: v for k, v in bounds.items() if k != key})
