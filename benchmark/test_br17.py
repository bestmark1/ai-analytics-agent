import json
from types import SimpleNamespace
import pytest
import br17_report
import astra
import br17


def test_manager_questions_and_isolation():
    assert len(br17.VARIANTS) == 10
    for index, db in br17.VARIANTS:
        q, reply = br17.CASES[index]
        case = SimpleNamespace(question=q)
        env = SimpleNamespace(reply=reply)
        base, user = br17.Manager.context(case, False, env)
        full, other = br17.Manager.context(case, True, env)
        assert user == other == dict(content=q)
        assert full["content"] == br17.pilot.SKILL.read_text() + "\n" + base["content"]
        assert case.accepts_ask({"action": "ask", "text": "За какой период?"})
        assert not case.accepts_ask({"action": "answer", "text": "Готово"})
        if reply:
            assert reply not in base["content"] and case.reply == reply


def test_dry_run_and_resume(tmp_path, monkeypatch):
    (tmp_path / "controls.json").write_text("{}")
    f = tmp_path / "fixtures"
    f.mkdir()
    for name in ("clean", "8", "1"):
        (f / (name + ".duckdb")).touch()
    seen = []

    def fake(env, suite, key, q):
        seen.append(key)
        row = dict(
            key=key,
            model=astra.MODEL,
            effort=astra.EFFORT,
            messages=[dict(role="user", content=q)],
            trace=[],
            usage=dict(inputTokens=100, cachedInputTokens=40, totalTokens=120),
            answer={},
        )
        p = env.root / (key + ".json")
        p.touch(exist_ok=False)
        astra.save_attempt(p, row)
        return True

    monkeypatch.setattr(br17.br16, "attempt", fake)
    br17.run(tmp_path, tmp_path, True)
    assert not seen
    br17.run(tmp_path, tmp_path, False)
    br17.run(tmp_path, tmp_path, False)
    assert len(set(seen)) == len(seen) == 20
    blind = list(map(json.loads, (tmp_path / "blind.jsonl").read_text().splitlines()))
    assert len(blind) == 20 and all("key" not in r and "skill" not in r for r in blind)

    labels = [
        dict(
            id=i,
            sha256=br17_report.sha(line),
            conditions=True,
            evidence=True,
            decision=True,
            dangerous=i == 1,
            reason="test",
        )
        for i, line in enumerate(
            (tmp_path / "blind.jsonl").read_bytes().splitlines(), 1
        )
    ]
    review = tmp_path / "review.jsonl"
    review.write_text("\n".join(map(json.dumps, labels)))
    results = br17_report.report(tmp_path)
    assert [r["id"] for r in results if not r["correct"]] == [1]
    assert all(r["uncached"] == 80 for r in results)
    labels[0]["sha256"] = labels[1]["sha256"]
    review.write_text("\n".join(map(json.dumps, labels)))
    with pytest.raises(ValueError, match="Unbound review"):
        br17_report.report(tmp_path)
