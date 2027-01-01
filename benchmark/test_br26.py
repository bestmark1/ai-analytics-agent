import json
from types import SimpleNamespace

import pytest

import astra
import br26


def test_arms(tmp_path):
    br26.prepare(tmp_path / "data")
    base, full, short = (br26.suite_for(i) for i in range(3))
    assert base.tools() == full.tools()[:-1] == short.tools()[:-1]
    assert full.tools() == short.tools()
    for _, v, q in br26.CASES:
        env = SimpleNamespace(data=tmp_path / "data" / v)
        case = SimpleNamespace(question=q)
        a, user = base.context(case, False, env)
        b, other = full.context(case, True, env)
        c, last = short.context(case, False, env)
        assert user == other == last == dict(content=q)
        assert b["content"] == br26.pilot.SKILL.read_text() + "\n" + a["content"]
        changes = [
            (x, y)
            for x, y in zip(
                b["content"].splitlines(), c["content"].splitlines(), strict=True
            )
            if x != y
        ]
        assert (
            len(changes) == 1
            and changes[0][0].startswith("- [ML]")
            and changes[0][1] == br26.SHORT.read_text().strip()
        )
        assert base.call(case, env, "read_ml_guardrails")["status"] == "ERROR"
        assert (
            full.call(case, env, "read_ml_guardrails")
            == short.call(case, env, "read_ml_guardrails")
            == {"guide": br26.GUIDE.read_text()}
        )
        assert (
            base.call(case, env, "passport")
            == full.call(case, env, "passport")
            == short.call(case, env, "passport")
        )


def test_resume_and_blinding(tmp_path, monkeypatch):
    br26.prepare(tmp_path / "data")
    seen = []

    def fake(env, suite, key, q):
        if pause and len(seen) == 3:
            return False
        assert (
            br26.SHORT.read_text().strip()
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

    monkeypatch.setattr(br26.br16, "attempt", fake)
    pause = True
    br26.run(tmp_path, True)
    assert not seen
    br26.run(tmp_path, False)
    assert len(seen) == 3
    pause = False
    br26.run(tmp_path, False)
    br26.run(tmp_path, False)
    assert len(seen) == len(set(seen)) == 27
    lines = (tmp_path / "blind.jsonl").read_text().splitlines()
    assert len(lines) == 27
    for r in map(json.loads, lines):
        assert set(r) == {"q", "id", "messages", "answer", "trace"}
        assert r["trace"] == [["judge", {}, {}]]
    (tmp_path / "data" / "clear" / "train.csv").write_text("changed")
    with pytest.raises(RuntimeError, match="Changed manifest"):
        br26.run(tmp_path, True)
