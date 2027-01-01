import json
from types import SimpleNamespace

import pytest

import astra
import br25


def test_menu_and_package(tmp_path):
    br25.prepare(tmp_path / "data")
    base, full = (br25.suite_for(flag) for flag in (False, True))
    assert base.tools() == full.tools()[:-1]
    assert {t["function"]["name"] for t in base.tools()} == {*br25.FILES, "passport"}
    for _, v, q in br25.CASES:
        env = SimpleNamespace(data=tmp_path / "data" / v)
        case = SimpleNamespace(question=q)
        a, user = base.context(case, False, env)
        b, other = full.context(case, True, env)
        assert user == other == dict(content=q)
        assert b["content"] == br25.pilot.SKILL.read_text() + "\n" + a["content"]
        assert base.call(case, env, "read_ml_guardrails")["status"] == "ERROR"
        assert base.call(case, env, "bootstrap", cluster="unknown")["status"] == "ERROR"
        assert base.call(case, env, "passport") == full.call(case, env, "passport")
    assert (
        base.call(
            None, SimpleNamespace(data=tmp_path / "data" / "unknown"), "passport"
        )["clicks"]["available_at"]
        is None
    )


def test_resume_and_blinding(tmp_path, monkeypatch):
    br25.prepare(tmp_path / "data")
    seen = []

    def fake(env, suite, key, q):
        if pause and len(seen) == 3:
            return False
        path = env.root / (key + ".json")
        path.touch(exist_ok=False)
        trace = [["judge", {}, {}]]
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

    monkeypatch.setattr(br25.br16, "attempt", fake)
    pause = True
    br25.run(tmp_path, True)
    assert not seen
    br25.run(tmp_path, False)
    assert len(seen) == 3
    pause = False
    br25.run(tmp_path, False)
    br25.run(tmp_path, False)
    assert len(seen) == len(set(seen)) == 20
    lines = (tmp_path / "blind.jsonl").read_text().splitlines()
    assert len(lines) == 20
    for r in map(json.loads, lines):
        assert set(r) == {"q", "id", "messages", "answer", "trace"}
        assert r["trace"] == [["judge", {}, {}]]
    (tmp_path / "data" / "ok" / "train.csv").write_text("changed")
    with pytest.raises(RuntimeError, match="Changed manifest"):
        br25.run(tmp_path, True)
