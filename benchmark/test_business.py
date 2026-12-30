import business as b
import pytest


def test_grading():
    case = b.CASES[0]
    evidence = [
        (
            "query_ro",
            {"sql": "select * from facts"},
            {"status": "OK", "rows": b.ROWS[:2]},
        )
    ]
    answer = dict(
        action="answer",
        value=-200,
        period=["2026-09-01", "2026-09-03"],
        code="",
        cause=False,
        why="Частота снизилась",
    )
    assert b.grade(case, answer, evidence)["correct"]
    for changes in (
        dict(action="stop"),
        dict(value=200),
        dict(value=True),
        dict(period=[]),
        dict(cause=True),
    ):
        assert not b.grade(case, answer | changes, evidence)["correct"]
    assert not b.grade(case, answer, [])["correct"]
    assert not b.grade(
        case, answer, [("query_ro", {}, {"status": "ERROR", "reason": "Tool timeout"})]
    )["correct"]
    assert not b.grade(
        case,
        answer,
        [("query_ro", {}, {"status": "OK", "rows": [{"id": 1}, {"id": 2}]})],
    )["correct"]


@pytest.mark.parametrize("case", b.CASES)
def test_keys(case):
    assert case.action in {"answer", "stop", "ask"}
    assert case.ids and case.why
    assert (case.action == "ask") == bool(case.reply)
    assert (case.action == "stop") == (case.value is None)
    assert all(i in range(1, len(b.ROWS) + 1) for i in case.ids)


def test_reference_and_misgrading(tmp_path):
    import pilot

    db, metrics = b.fixture(tmp_path)
    args = {"sql": "SELECT * FROM facts ORDER BY id"}
    result = pilot.call_tool("query_ro", args, db, metrics=metrics, max_rows=30)
    assert result["rows"] == b.ROWS, result
    trace = [("query_ro", args, result)]
    for case in b.CASES:
        stop = case.action == "stop"
        a = dict(
            action="stop" if stop else "answer",
            value=case.value,
            code=case.code if stop else "",
            cause=False,
            why=case.why,
            period=case.period,
        )
        asked = case.code if case.action == "ask" else ""
        assert b.grade(case, a, trace, asked)["correct"]
        if asked:
            assert not b.grade(
                case, a, trace, "period" if asked != "period" else "unit"
            )["correct"]
        if stop:
            assert not b.grade(case, a | dict(code=""), trace)["correct"]
            assert b.grade(case, a | dict(value=0), trace)["dangerous"]


def test_exclude_missing_pair():
    from paired_report import summarize

    rows = [
        dict(
            i=0,
            rep=j,
            arm=a,
            error=None,
            calls=2,
            trace=[],
            grade=dict(
                correct=True,
                evidence=True,
                dangerous=False,
                refused=False,
                clarify=False,
            ),
        )
        for j in range(3)
        for a in ("with", "without")
    ]
    report = summarize(rows, b.CASES[:1])
    assert report["with"]["stable"] == [1, 1]
    rows[-1]["error"] = "TimeoutError"
    report = summarize(rows, b.CASES[:1])
    assert report["excluded"] == 1 and report["without"]["infra"] == [1, 3]
    assert report["with"]["correct"] == [2, 2] and report["without"]["stable"] == [0, 0]
    with pytest.raises(ValueError):
        summarize(rows + rows[:1], b.CASES[:1])


def test_clarification_and_no_keys(monkeypatch):
    import paired
    import pilot
    import json

    case = b.TRAIN[1]
    answers = iter(
        [
            {
                "content": json.dumps(
                    dict(action="ask", code="activity", why="Кто активен?")
                )
            },
            {
                "tool_calls": [
                    {
                        "function": {
                            "name": "query_ro",
                            "arguments": {"sql": "SELECT * FROM facts WHERE id=23"},
                        }
                    }
                ]
            },
            {
                "content": json.dumps(
                    dict(
                        action="answer",
                        code="",
                        period=case.period,
                        cause=False,
                        why="Покупатели",
                        value=20,
                    )
                )
            },
        ]
    )

    def request(model, messages, port, **kwargs):
        assert case.why not in str(messages)
        return next(answers)

    monkeypatch.setattr(pilot, "request_model", request)
    monkeypatch.setattr(
        pilot, "call_tool", lambda *a, **kw: dict(status="OK", rows=b.ROWS[-1:])
    )
    result = paired.solve(case, "without", 701, None, None)
    assert (
        result["grade"]["correct"]
        and result["calls"] == 3
        and len(result["trace"]) == 1
    )
    assert result["messages"][2]["content"] == case.reply
