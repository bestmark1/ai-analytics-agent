import json
from types import SimpleNamespace

import pytest

import astra
import br24


def test_ml_arms():
    for kind, variant, q in br24.CASES:
        case = SimpleNamespace(question=q)
        base = br24.suite_for(kind, False)
        full = br24.suite_for(kind, True)
        assert base.tools() == full.tools()[:1]
        assert base.call(case, None, "read_ml_guardrails")["status"] == "ERROR"
        assert (
            full.call(case, None, "read_ml_guardrails")["guide"]
            == br24.GUIDE.read_text()
        )
        a, user = base.context(case, False, None)
        b, other = full.context(case, True, None)
        assert b["content"] == br24.pilot.SKILL.read_text() + "\n" + a["content"]
        assert user == other == dict(content=q)
        assert full.call(case, None, "check_ml", path="no")["status"] == "ERROR"


def test_resume_and_blinding(tmp_path, monkeypatch):
    br24.prepare(tmp_path / "data")
    seen = []

    def fake(env, suite, key, q):
        if pause and len(seen) == 3:
            return False
        path = env.root / (key + ".json")
        path.touch(exist_ok=False)
        trace = [["check_ml", {}, {}]]
        if key.endswith("1"):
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

    monkeypatch.setattr(br24.br16, "attempt", fake)
    pause = True
    br24.run(tmp_path, True)
    assert not seen
    br24.run(tmp_path, False)
    assert len(seen) == 3
    pause = False
    br24.run(tmp_path, False)
    br24.run(tmp_path, False)
    assert len(seen) == len(set(seen)) == 28
    lines = (tmp_path / "blind.jsonl").read_text().splitlines()
    assert len(lines) == 28
    for r in map(json.loads, lines):
        assert set(r) == {"q", "id", "messages", "answer", "trace"}
        assert r["trace"] == [["check_ml", {}, {}]]
    (tmp_path / "data" / "train.csv").write_text("changed")
    with pytest.raises(RuntimeError, match="Changed manifest"):
        br24.run(tmp_path, True)
