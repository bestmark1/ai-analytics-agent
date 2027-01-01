import json
from types import SimpleNamespace

import pytest

import astra
import br27


def test_design_and_controls(tmp_path):
    br27.prepare(tmp_path / "data")
    full, short = (br27.suite_for(i) for i in (1, 2))
    assert full.tools() == short.tools()
    for kind, v, q in br27.CASES:
        env = SimpleNamespace(data=tmp_path / "data" / v)
        case = SimpleNamespace(question=q)
        for arm, suite in [(1, full), (2, short)]:
            system, user = suite.context(case, arm == 1, env)
            assert user == dict(content=q)
            expected = br27.br26.suite_for(arm).context(case, arm == 1, env)[0][
                "content"
            ]
            assert system["content"] == expected.replace(br27.br26.SYSTEM, br27.SYSTEM)
            assert br27.br26.SYSTEM not in system["content"]
            assert suite.call(case, env, "read_ml_guardrails") == {
                "guide": br27.GUIDE.read_text()
            }
            if kind == "design":
                for name in br27.br25.FILES:
                    assert suite.call(case, env, name) == {"status": "NO_DATA"}
            elif v == "stores":
                result = suite.call(case, env, "split", ready="label_ready_at")
                assert result["group_checked"] and [
                    x["code"] for x in result["failures"]
                ] == ["TEMPORAL_OVERLAP"]
            else:
                result = suite.call(case, env, "judge")
                assert (
                    result["coverage"],
                    result["accuracy_on_answered_known_gold"],
                    result["unsupported_answers_when_gold_unknown"],
                ) == (0.8, 0.875, 0)


def test_resume_and_blinding(tmp_path, monkeypatch):
    br27.prepare(tmp_path / "data")
    seen = []

    def fake(env, suite, key, q):
        if pause and len(seen) == 3:
            return False
        assert (
            br27.SHORT.read_text().strip()
            in suite.context(SimpleNamespace(question=q), key.endswith("1"), env)[0][
                "content"
            ]
        ) == key.endswith("2")
        path = env.root / (key + ".json")
        path.touch(exist_ok=False)
        trace = [["judge", {}, {}]]
        if not key.endswith("0"):
            trace.insert(0, ["read_ml_guardrails", {}, {"guide": "hidden"}])
        astra.save_attempt(
            path,
            dict(
                key=key,
                model=astra.MODEL,
                effort=astra.EFFORT,
                messages=[dict(content=q)],
                trace=trace,
                answer={},
            ),
        )
        seen.append(key)
        return True

    monkeypatch.setattr(br27.br16, "attempt", fake)
    pause = True
    br27.run(tmp_path, True)
    assert not seen
    br27.run(tmp_path, False)
    assert len(seen) == 3
    pause = False
    br27.run(tmp_path, False)
    br27.run(tmp_path, False)
    assert len(seen) == len(set(seen)) == 12
    lines = (tmp_path / "blind.jsonl").read_text().splitlines()
    assert len(lines) == 12
    for r in map(json.loads, lines):
        assert set(r) == {"q", "id", "messages", "answer", "trace"}
        assert r["trace"] == [["judge", {}, {}]]
    (tmp_path / "data" / "stores" / "train.csv").write_text("changed")
    with pytest.raises(RuntimeError, match="Changed manifest"):
        br27.run(tmp_path, True)
