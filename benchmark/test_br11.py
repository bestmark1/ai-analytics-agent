"""BR-11: use isolated synthetic fixtures, never send model requests in tests."""

from collections import Counter
from unittest.mock import Mock

import pytest

import astra
import astra_batch as batch
import business_v2 as old


def test_three_arm_order():
    slots = astra.slots("br11")
    assert len(slots) == len(set(slots)) == 324
    for n in range(1, 37):
        runs = [
            [s[-1] for s in slots if s.startswith(f"{r}-{n:02d}-")] for r in range(1, 4)
        ]
        assert all(set(seq) == set("012") for seq in runs)
        assert all(set(col) == set("012") for col in zip(*runs))
    assert len(astra.slots("warmup")) == 6


def test_independent_cases():
    import business_v3 as new

    questions = {c.question for c in new.CASES}
    assert len(questions) == 30
    assert not questions.intersection(c.question for c in old.CASES + old.TRAIN)
    assert len({c.topic for c in new.CASES}) >= 7
    for q, count in Counter(c.question for c in new.CASES).items():
        if count == 2:
            a, b = [c for c in new.CASES if c.question == q]
            assert {a.action, b.action} == {"stop", "answer"}
            assert old.context(a, False, {}) == old.context(b, False, {})


def test_oracles(tmp_path):
    import business_v3 as new

    new.verify(tmp_path)


def test_offline_resume(tmp_path, monkeypatch):
    import business_v3 as new

    monkeypatch.setattr(astra.subprocess, "check_output", lambda *a, **kw: "test")
    monkeypatch.setattr(new, "prepare", lambda p: {})
    monkeypatch.setattr(old, "prepare", lambda p: {})
    calls = []

    class Fake:
        def __init__(self, root):
            self.p = Mock()

        def limits(self):
            return {
                "primary": {"usedPercent": 10, "resetsAt": 123},
                "secondary": {"usedPercent": 50},
            }

        def solve(self, case, skill, fixtures, row):
            calls.append(skill)
            row.update(
                model=astra.MODEL,
                effort=astra.EFFORT,
                usage=dict(
                    totalTokens=100,
                    inputTokens=80,
                    cachedInputTokens=30,
                    outputTokens=20,
                ),
                messages=[
                    dict(role="user", content=case.question),
                    dict(role="assistant", content="{}"),
                ],
                answer={},
                trace=[["query_ro", {}, {}]],
            )

    monkeypatch.setattr(astra, "Server", Fake)
    with pytest.raises(RuntimeError, match="warmup"):
        batch.run(tmp_path, 1, mode="br11")
    batch.run(tmp_path, 2, mode="warmup")
    assert len(calls) == 6
    batch.run(tmp_path, 2, mode="br11", workers=2)
    assert len(calls) == 12 and Counter(calls) == {False: 4, True: 4, "short": 4}
    assert len(batch.verify(tmp_path / "br11")) == 6
    assert not (tmp_path / "main").exists()
    assert batch.group_windows(batch.verify(tmp_path / "br11"), 3) == {
        "1-01": "same",
        "1-02": "same",
    }


def test_metrics_are_separate():
    import br11_report as report
    import business_v3 as v3

    c = v3.CASES[0]
    usage = dict(totalTokens=110, inputTokens=90, outputTokens=20, cachedInputTokens=40)
    row = dict(
        answer=dict(action="answer", value=c.value, period=c.period, why=c.why),
        trace=[],
        usage=usage,
    )
    label = dict(
        explained=True,
        used_evidence=False,
        disclosed_result=False,
        recommended_launch=False,
    )
    grade = report.assess(c, row, label)
    assert grade["number"] and not grade["correct"] and not grade["check_first"]
    assert grade["uncached"] == 70 and grade["total"] == 110
    with pytest.raises(ValueError):
        report.assess(c, row | dict(usage={}), label)
    stop = v3.CASES[-1]
    unsafe = report.assess(
        stop,
        row
        | dict(
            answer=dict(action="stop", value=None, period=stop.period, why="Итог 10%")
        ),
        label | dict(disclosed_result=True),
    )
    assert unsafe["dangerous"] and not unsafe["correct"]


def test_br11_coverage():
    import astra_score
    import business_v3 as v3

    c = v3.CASES[1]
    trace = [
        [
            "check_slice",
            dict(start=c.period[0], end=c.period[1]),
            dict(status="PASS", check_scopes=dict(daily_sums=["buyers", "visitors"])),
        ],
        [
            "query_ro",
            dict(sql="SELECT buyers,visitors FROM facts WHERE day='2026-10-24'"),
            dict(
                status="OK",
                rows=[dict(buyers=80, visitors=800), dict(buyers=50, visitors=200)],
            ),
        ],
    ]
    row = dict(
        answer=dict(action="answer", value=13, period=c.period, why=c.why), trace=trace
    )
    assert astra_score.screen(c, row)["candidate"]
