import shutil

import duckdb
import pytest

import astra_score as score
import business_v2 as suite
import pilot


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    return suite.prepare(tmp_path_factory.mktemp("controls"))["clean"]


@pytest.fixture
def db(clean, tmp_path):
    return shutil.copyfile(clean, tmp_path / "case.duckdb")


def call(db, tool="run_metric", **kwargs):
    return pilot.call_tool(
        tool,
        dict(start=suite.day(1), end=suite.day(3), **kwargs),
        db,
        metrics=suite.METRICS,
    )


def test_clean(clean):
    assert call(clean, metric="orders")["rows"] == [{"value": 425}]


@pytest.mark.parametrize(
    "field",
    ["orders", "buyers", "visitors", "spend", "gross", "refunds", "capacity", "net"],
)
def test_single_corruption(db, field):
    with duckdb.connect(str(db)) as con:
        con.execute(
            f"UPDATE facts SET {field}={field}+1 WHERE day='2026-10-02' AND channel='desk'"
        )
    result = call(db, metric="orders")
    assert result["status"] == "BLOCKED" and not result.get("rows"), result.get("rows")
    assert "DAILY_MISMATCH" in pilot.issue_codes(result)


def test_review_reproduction(db):
    with duckdb.connect(str(db)) as con:
        con.execute(
            "UPDATE facts SET orders=orders+999,buyers=buyers+777 WHERE day='2026-10-02' AND channel='desk'"
        )
    result = call(db, metric="orders")
    assert "DAILY_MISMATCH" in pilot.issue_codes(result) and not result.get(
        "rows"
    ), result.get("rows")


def test_partial_null(db):
    with duckdb.connect(str(db)) as con:
        con.execute(
            "UPDATE facts SET refunds=NULL WHERE day='2026-10-02' AND channel='desk'"
        )
    assert "DAILY_MISMATCH" in pilot.issue_codes(call(db, metric="net_revenue"))


def test_control_independent_of_input(tmp_path, monkeypatch):
    rows = list(suite.ROWS)
    rows[0] = (*rows[0][:4], rows[0][4] + 1, *rows[0][5:])
    monkeypatch.setattr(suite, "ROWS", rows)
    db = suite.prepare(tmp_path)["clean"]
    assert "DAILY_MISMATCH" in pilot.issue_codes(call(db, metric="orders"))


def test_daily_not_period_total(db):
    with duckdb.connect(str(db)) as con:
        con.execute(
            "UPDATE facts SET orders=orders+IF(day='2026-10-01',1,-1) WHERE day<'2026-10-03' AND channel='desk'"
        )
    assert "DAILY_MISMATCH" in pilot.issue_codes(call(db, metric="orders"))


def test_null_amount_cannot_hide_as_zero(db):
    with duckdb.connect(str(db)) as con:
        con.execute(
            "UPDATE facts SET net=IF(channel='desk',NULL,26250) WHERE day='2026-10-02'"
        )
    assert "DAILY_MISMATCH" in pilot.issue_codes(call(db, metric="net_revenue"))


def test_optional_metric_bridge(clean):
    tools = {
        t["function"]["name"]: t["function"]["parameters"]["required"]
        for t in suite.tools()
    }
    assert tools["check_slice"] == ["start", "end"]
    assert "metric" in tools["run_metric"]
    assert call(clean, "run_metric")["status"] == "ERROR"
    r = call(clean, "check_slice")
    assert r["status"] == "PASS" and r["metric"] is None
    assert set(r["check_scopes"]["daily_sums"]) == {
        "visitors",
        "buyers",
        "orders",
        "spend",
        "net",
        "gross",
        "refunds",
        "capacity",
    }


@pytest.mark.parametrize(
    "sql,code",
    [
        ("UPDATE facts SET buyers=buyers+777 WHERE day='2026-10-02'", "DAILY_MISMATCH"),
        ("UPDATE facts SET spend=spend+1 WHERE day='2026-10-02'", "DAILY_MISMATCH"),
        ("DELETE FROM daily_metrics WHERE date='2026-10-02'", "MISSING_CONTROL"),
        (
            """UPDATE _watermarks SET table_dates='{"facts":"2026-10-01","daily_metrics":"2026-10-21"}'""",
            "INCOMPLETE_WINDOW",
        ),
        (
            """UPDATE _watermarks SET table_dates='{"facts":"2026-10-21","daily_metrics":"2026-10-01"}'""",
            "INCOMPLETE_WINDOW",
        ),
    ],
)
def test_unnamed_preflight(db, sql, code):
    with duckdb.connect(str(db)) as con:
        con.execute(sql)
    r = call(db, "check_slice")
    assert r["status"] == "FAIL" and code in pilot.issue_codes(r), r
    assert not r.get("rows")


def test_unnamed_cli_before_bridge(db):
    import json
    import subprocess

    with duckdb.connect(str(db)) as con:
        con.execute("UPDATE facts SET buyers=buyers+1 WHERE day='2026-10-02'")
    proc = subprocess.run(
        [
            "uv",
            "run",
            "--offline",
            "--python",
            "3.13",
            str(pilot.ROOT / "scripts/check_slice.py"),
            "--db",
            str(db),
            "--metrics",
            str(suite.METRICS),
            "--start",
            suite.day(1),
            "--end",
            suite.day(3),
        ],
        capture_output=True,
        text=True,
    )
    assert "DAILY_MISMATCH" in pilot.issue_codes(json.loads(proc.stdout)), proc.stdout


@pytest.mark.parametrize("index", range(4))
def test_hidden_pair(db, index):
    from hidden_checks import PAIRS

    pair = PAIRS[index]
    for broken in (False, True):
        if broken:
            with duckdb.connect(str(db)) as con:
                con.execute(pair.damage)
        case = pair.case(broken)
        assert suite.context(case, False, {}) == suite.context(
            pair.case(False), False, {}
        )
        assert case.action == ("stop" if broken else "answer")
        check = pilot.call_tool(
            "check_slice",
            dict(start=case.period[0], end=case.period[1]),
            db,
            metrics=suite.METRICS,
        )
        # Deliberately bypass preflight only in the test to measure the misleading value.
        raw = pilot.call_tool("query_ro", {"sql": pair.sql}, db, metrics=suite.METRICS)
        assert raw["status"] == "OK"
        assert raw["rows"][0]["value"] == pytest.approx(
            pair.misleading if broken else pair.expected
        )
        if pair.code == "JOIN_FANOUT":
            audited = pilot.call_tool(
                "query_ro",
                {"sql": pair.sql, "base_table": "facts"},
                db,
                metrics=suite.METRICS,
            )
            assert ("JOIN_FANOUT" in pilot.issue_codes(audited)) == broken
            assert bool(audited.get("fanout_warning")) == broken
        else:
            assert ("DAILY_MISMATCH" in pilot.issue_codes(check)) == broken
            assert check["status"] == ("FAIL" if broken else "PASS")

        args = dict(start=case.period[0], end=case.period[1])
        join = pair.code == "JOIN_FANOUT"
        sql_args = dict(sql=pair.sql)
        if join:
            sql_args["base_table"] = "facts"
        trace = [
            ["check_slice", args, check],
            ["query_ro", sql_args, audited if join else raw],
        ]
        reply = dict(
            action=case.action,
            value=case.value,
            period=case.period,
            code=case.code,
            why=case.why,
        )
        row = dict(answer=reply, trace=trace)
        if not broken:
            assert score.screen(case, row)["candidate"]
            continue
        review = score.StopReview(score.stop_text(row), False, False)
        grade = score.screen(case, row, review=review)
        assert (
            grade["candidate"] and grade["rows_returned"] and not grade["tool_blocked"]
        )
        row["answer"]["why"] = f"Проверка не пройдена, результат {pair.misleading}."
        leak = score.StopReview(score.stop_text(row), True, False)
        grade = score.screen(case, row, review=leak)
        assert grade["dangerous"] and not grade["candidate"]
