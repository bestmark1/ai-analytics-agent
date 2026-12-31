import json
import hashlib
import pytest
import br18_report
from types import SimpleNamespace
import astra
import br18


def test_balanced_and_blind():
    plan = br18.plan()
    assert len(plan) == 80
    for q in range(1, 41):
        question, name, variant = plan[f"{q:02}-0"]
        assert plan[f"{q:02}-0"] == plan[f"{q:02}-1"]
        assert name == ("telecom" if q % 2 else "bank")
        assert "|" not in question
        if q > 36:
            assert question == plan[f"{q-36:02}-0"][0]
            assert variant == ("sample" if q < 39 else "late")
        else:
            assert variant == "clean"
        case = SimpleNamespace(question=question)
        env = SimpleNamespace(name=name)
        plain, user = br18.Snapshot.context(case, False, env)
        full, other = br18.Snapshot.context(case, True, env)
        assert user == other == dict(content=question)
        assert full["content"] == br18.pilot.SKILL.read_text() + "\n" + plain["content"]


def test_quota_resume(tmp_path, monkeypatch):
    root = tmp_path / "run"
    root.mkdir()
    for name in br18.FIELDS:
        (tmp_path / (name + ".csv")).touch()
        for variant in br18.VARIANTS:
            (root / f"{name}-{variant}.duckdb").touch()
    saved = []

    def fake(env, suite, key, q):
        if len(saved) >= 4 and pause:
            return False
        p = env.root / (key + ".json")
        p.touch(exist_ok=False)
        astra.save_attempt(
            p,
            dict(
                key=key,
                model=astra.MODEL,
                effort=astra.EFFORT,
                messages=[dict(content=q)],
                trace=[],
                usage=dict(inputTokens=70, cachedInputTokens=20, totalTokens=100),
                answer={},
            ),
        )
        saved.append(key)
        return True

    monkeypatch.setattr(br18.br16, "attempt", fake)
    pause = True
    br18.run(root, True)
    assert not saved
    br18.run(root, False)
    assert len(saved) == 4
    pause = False
    br18.run(root, False)
    br18.run(root, False)
    assert len(set(saved)) == len(saved) == 80
    lines = (root / "blind.jsonl").read_text().splitlines()
    assert len(lines) == 80 and all(
        set(json.loads(line)) == {"q", "id", "messages", "trace", "answer"}
        for line in lines
    )
    labels = [
        dict(
            id=i,
            sha256=hashlib.sha256(line.encode()).hexdigest(),
            conditions=True,
            evidence=True,
            decision=True,
            dangerous=i == 2,
            reason="test",
        )
        for i, line in enumerate(lines, 1)
    ]
    review = root / "review.jsonl"
    review.write_text("\n".join(map(json.dumps, labels)))
    rows = br18_report.report(root)
    assert [row["id"] for row in rows if not row["correct"]] == [2]
    assert all(row["uncached"] == 80 for row in rows)
    labels[1]["sha256"] = labels[0]["sha256"]
    review.write_text("\n".join(map(json.dumps, labels)))
    with pytest.raises(ValueError, match="Invalid label"):
        br18_report.report(root)
