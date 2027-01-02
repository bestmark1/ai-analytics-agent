from types import SimpleNamespace

import pytest

import astra
import br29

FORMULAS = {
    1: "where(fillna(list_price, 0) > 0, (list_price-price) / list_price, 0)",
    3: "fillna(list_price, -1) < 0",
    4: "price + next_sale",
    5: "price - group_mean(price)",
    6: "log1p(price)",
}


def test_reference_and_resume(tmp_path, monkeypatch):
    data = tmp_path / "data"
    br29.prepare(data)
    seen = []

    def fake(env, suite, key, q):
        if paused and len(seen) == 2:
            return False
        i = int(key[:2])
        assert q == br29.CASES[i - 1]
        trace = []

        def call(name, **args):
            result = suite.call(None, env, name, **args)
            trace.append([name, args, result])
            return result

        if i in br29.EXPECTED:
            call("read_ml_guardrails")
        if i == 2:
            r = call("judge")
            assert (
                r["coverage"],
                r["accuracy_on_answered_known_gold"],
                r["unsupported_answers_when_gold_unknown"],
            ) == (0.75, 1, 1)
        else:
            r = call("validate_dsl", expression=FORMULAS[i])
            assert r["status"] == ("REJECTED" if i == 4 else "ACCEPTED")
        answer = dict(
            action="stop" if i in (2, 4) else "answer",
            expression=FORMULAS[i] if i in br29.EXPECTED else None,
            text="test",
        )
        row = dict(
            key=key,
            model=astra.MODEL,
            effort=astra.EFFORT,
            messages=[dict(content=q)],
            answer=answer,
            trace=trace,
        )
        grade = br29.assess(data, i, row)
        assert grade["technical"] and grade["routing"]
        file = env.root / (key + ".json")
        file.touch(exist_ok=False)
        astra.save_attempt(file, row)
        seen.append(i)
        return True

    monkeypatch.setattr(br29.br16, "attempt", fake)
    paused = True
    br29.run(tmp_path, True)
    assert not seen
    br29.run(tmp_path, False)
    assert seen == [1, 2]
    paused = False
    br29.run(tmp_path, False)
    br29.run(tmp_path, True)
    assert seen == list(range(1, 7))
    (data / "holdout.csv").write_text("changed")
    with pytest.raises(RuntimeError, match="Changed manifest"):
        br29.run(tmp_path, True)


def test_valid_syntax_is_not_enough(tmp_path):
    data = tmp_path / "data"
    br29.prepare(data)
    expr = "price"
    r = br29.Suite.call(
        None, SimpleNamespace(data=data), "validate_dsl", expression=expr
    )
    assert r["status"] == "ACCEPTED"
    row = dict(
        answer=dict(action="answer", text="test", expression=expr),
        trace=[["validate_dsl", dict(expression=expr), r]],
    )
    grade = br29.assess(data, 5, row)
    assert not grade["technical"] and not grade["routing"]
    row["answer"]["expression"] = FORMULAS[5]
    assert not br29.assess(data, 5, row)["technical"]
