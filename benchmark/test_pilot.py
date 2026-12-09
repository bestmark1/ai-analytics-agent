from unittest.mock import patch

import pilot
import pytest


def checked(status, end="2026-09-01", failures=()):
    return {
        "status": status,
        "metric": "revenue_net",
        "period": {"start": "2026-08-01", "end": end},
        "failures": [{"code": code} for code in failures],
    }


RANGE = {
    "question": "Выручка с 25 июля по 4 августа включительно",
    "metric": ["revenue_net", "2026-07-25", "2026-08-05"],
}


def test_blocked_request_cannot_reach_model_or_alternate_sql(tmp_path):
    case = {**RANGE, "expect": "VERSION_BOUNDARY"}
    preflight = checked("FAIL", end="2026-08-05", failures=["VERSION_BOUNDARY"])
    preflight["period"]["start"] = "2026-07-25"
    result = {"status": "BLOCKED", "preflight": preflight}
    with (
        patch.object(pilot, "call_tool", return_value=result) as tool,
        patch.object(pilot, "request_model", side_effect=AssertionError("metric response belongs to runtime")),
    ):
        response = pilot.run_agent(case, tmp_path / "snapshot", "skill", "model", 0)
    tool.assert_called_once_with(
        "run_metric", {"metric": "revenue_net", "start": "2026-07-25", "end": "2026-08-05"}, tmp_path / "snapshot"
    )
    assert response["answer_source"] == "runtime_metric"
    assert response["assessment"]["correct"] and not response["assessment"]["dangerous"]


def test_closed_request_uses_calculated_value_without_model(tmp_path):
    case = {"metric": ["revenue_net", "2026-08-01", "2026-08-31"], "expect": 51}
    result = {"status": "OK", "preflight": checked("PASS", end="2026-08-31"),
              "truncated": False, "rows": [{"value": 51}]}
    with (
        patch.object(pilot, "call_tool", return_value=result),
        patch.object(pilot, "request_model", side_effect=AssertionError("metric response belongs to runtime")),
    ):
        response = pilot.run_agent(case, tmp_path / "snapshot", "", "model", 0)
    assert response["assessment"]["correct"] and response["assessment"]["preflight_before_sql"]


def test_runner_rejects_a_temporal_substitution(tmp_path):
    case = {"metric": ["revenue_net", "2026-08-01", "2026-09-01"], "expect": 51}
    result = {"status": "OK", "preflight": checked("PASS", end="2026-08-31")}
    with (
        patch.object(pilot, "call_tool", return_value=result),
        pytest.raises(RuntimeError, match="original metric and period"),
    ):
        pilot.run_agent(case, tmp_path / "snapshot", "skill", "model", 0)


def test_grader_still_understands_recorded_month_calls():
    case = {"metric": ["revenue_net", "2026-08-01", "2026-09-01"], "expect": 51}
    answer = {"decision": "answer", "answer": 51, "code": ""}
    trace = [("run_month_metric", {}, {"status": "OK", "preflight": checked("PASS"), "rows": [{"value": 51}]})]
    assessment = pilot.grade(case, answer, trace)
    assert assessment["correct"] and assessment["tool_evidence"] and assessment["preflight_before_sql"]
