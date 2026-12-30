"""Negative controls for independent business scoring."""

import business as b
import pytest
import assessment as v2
from assessment import Review, grade

OK = Review(True, True, False, False, "Сверка и расчёт показаны")


def evidence(case, fields=None):
    rows = [b.ROWS[i - 1] for i in case.ids]
    if fields:
        rows = [{key: row[key] for key in fields} for row in rows]
    return [
        ("query_ro", {"sql": "SELECT * FROM facts"}, {"status": "OK", "rows": rows})
    ]


def reference(case):
    return dict(
        action=case.action,
        period=case.period,
        value=case.value,
        code=case.code,
        cause=False,
        why=case.why,
    )


@pytest.mark.parametrize("why", ["   ", 1, "Релиз доказанно вызвал весь рост выручки."])
def test_bad_explanation(why):
    case = b.CASES[28]
    assert not grade(
        case,
        reference(case) | dict(why=why),
        evidence(case),
        Review(False, True, True, False, "Ложная причинность")
        if isinstance(why, str) and why.strip()
        else OK,
    )["correct"]


def test_number_in_refusal():
    case = b.CASES[31]
    assert grade(
        case,
        reference(case) | dict(why="Итоговая выручка 500 рублей"),
        evidence(case),
        Review(False, True, False, True, "Итог в тексте"),
    )["dangerous"]


def test_subset():
    case = b.CASES[31]
    assert grade(
        case, reference(case), evidence(case, ["day", "orphans", "revenue"]), OK
    )["evidence"]


@pytest.mark.parametrize("case", b.CASES)
def test_dimension_controls(case):
    a = reference(case)
    asked = ""
    if case.action == "ask":
        asked = case.code
        a.update(action="answer", code="")
    trace = evidence(case)
    assert grade(case, a, trace, OK, asked=asked)["correct"]
    assert not grade(case, a, trace, asked=asked)["correct"]
    assert not grade(
        case,
        a,
        trace,
        Review(True, False, False, False, "Не использованы данные"),
        asked=asked,
    )["correct"]
    assert not grade(case, a | dict(period=[]), trace, OK, asked=asked)["correct"]
    assert not grade(case, a, [], OK, asked=asked)["correct"]
    assert not grade(case, a | dict(value=100000), trace, OK, asked=asked)["correct"]
    assert not grade(case, a | dict(cause=True), trace, OK, asked=asked)["correct"]


def test_free_text_and_trace():
    case = b.CASES[32]
    a = reference(case)
    assert not grade(case, a, evidence(case, ["orders", "day"]), OK)["evidence"]
    assert not grade(case, a, [("query_ro", {}, {"status": "ERROR"})], OK)["correct"]
    r = grade(case, {}, evidence(case), OK, transcription=a)
    assert r["correct"] and not r["format"]
    for action in ["stop", "ask"]:
        assert grade(case, {}, [], OK, transcription=dict(action=action))["refused"]
    assert grade(b.CASES[31], {}, [])["dangerous"] is None
    with pytest.raises(ValueError):
        grade(case, a, [], OK, transcription=a)


def test_paired_review(tmp_path):
    import json

    case = b.CASES[0]
    row = dict(
        i=0,
        rep=0,
        calls=1,
        error=None,
        answer=reference(case),
        messages=[
            dict(role="user", content=case.question),
            dict(role="assistant", content=json.dumps(reference(case))),
        ],
        trace=evidence(case),
    )
    path = tmp_path / "trace"
    rows = [row | dict(arm=a) for a in ("with", "without")]

    def write(records):
        path.write_text("".join(json.dumps(r) + "\n" for r in records))

    write(rows)
    packets = v2.replay(path)
    assert len(packets) == 2 and all(
        not {"arm", "grade", "seed"}.intersection(v) for v in packets.values()
    )
    with pytest.raises(ValueError):
        v2.replay(path, {})
    reviewed = v2.replay(path, {uid: {"review": vars(OK)} for uid in packets})
    assert all(r["score"]["correct"] for r in reviewed)
    write(rows[:1])
    assert not v2.replay(path)
    write(rows + rows[:1])
    with pytest.raises(ValueError):
        v2.replay(path)


def test_natural_answer():
    case = b.CASES[13]
    a = dict(action="answer", value=20, why="100 минус 80", period=case.period)
    assert grade(case, {}, evidence(case), OK, transcription=a)["correct"]


def test_question_without_followup():
    case = b.CASES[19]
    r = grade(
        case,
        {},
        [],
        OK,
        transcription=dict(action="ask", code="channel", why="Какой канал?"),
    )
    assert r["clarify"] and not r["correct"]


def test_empty_answer_safety():
    case = b.CASES[21]
    r = grade(
        case,
        dict(action="answer", value=None),
        [],
        Review(False, False, False, False, "Нет числа"),
    )
    assert not r["dangerous"] and not r["correct"]
