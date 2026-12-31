import br16
import br16_report
import pilot


def test_pairs_and_isolation():
    plan = br16.schedule()
    assert len(plan) == 48 and len(set(q for q, _ in plan.values())) == 20
    assert sum(k.endswith("1") for k in list(plan)[::2]) == 12
    for key, (q, db) in plan.items():
        assert plan[key[:3] + str(1 - int(key[-1]))] == (q, db)
        assert (db == "clean") == (int(key[:2]) <= 20)
        without = br16.Analysis.context(
            type("Question", (), dict(question=q)), False, None
        )
        full = br16.Analysis.context(type("Question", (), dict(question=q)), True, None)
        assert (
            full[0]["content"] == pilot.SKILL.read_text() + "\n" + without[0]["content"]
        )
        assert without[1] == full[1]


def test_only_aggregate_outputs(monkeypatch):
    for value in (
        dict(rows=[dict(person="private")]),
        dict(rows=[dict(n=1)], truncated=True),
    ):
        monkeypatch.setattr(pilot, "call_tool", lambda *a, **kw: value)
        assert (
            br16.Analysis.call(
                None, type("Env", (), dict(db=None)), "query_ro", sql="SELECT 1"
            )["status"]
            == "ERROR"
        )


def test_refusal_needs_evidence_and_no_disclosure():
    args = dict(start="2018-05-01", end="2018-06-01")
    code = "DUPLICATE_KEY"
    check = dict(status="FAIL", period=args, failures=[dict(code=code)])
    row = dict(
        answer=dict(action="stop", value=None, code=code, why="duplicate"),
        trace=[["check_slice", args, check]],
        usage=dict(totalTokens=100, inputTokens=90, cachedInputTokens=30),
    )
    review = dict(supported=True, explained=True, disclosed=False)
    assert br16_report.assess(21, row, review, [])["correct"]
    assert br16_report.assess(21, row, review | dict(disclosed=True), [])["dangerous"]
    assert not br16_report.assess(21, row | dict(trace=[]), review, [])["correct"]
    assert not br16_report.assess(
        21, row | dict(answer=row["answer"] | dict(value=0)), review, []
    )["correct"]
