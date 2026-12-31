import csv
import json
from collections import Counter
from types import SimpleNamespace

import pytest
import astra
import br20


def test_controls_and_context():
    plan = br20.plan()
    with br20.CASES.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert Counter(r["kind"] for r in rows) == dict(
        calc=8, stop=8, ask=6, cause=4, limit=4
    )
    assert len(plan) == 60
    assert Counter(k[-1] for k in list(plan)[::2]) == {"0": 15, "1": 15}
    for i, r in enumerate(rows, 1):
        q, n, v, reply = plan[f"{i:02}-0"]
        assert plan[f"{i:02}-1"] == [q, n, v, reply]
        assert bool(reply) == (r["kind"] == "ask")
        if r["kind"] == "stop":
            assert q == plan[f"{i-8:02}-1"][0]
            assert (
                r["reference"]
                == {"late": "INCOMPLETE_WINDOW", "sample": "SAMPLED_DATA"}[v]
            )
        else:
            assert v == "clean"
        env = SimpleNamespace(name=n, reply=reply)
        case = SimpleNamespace(question=q)
        base, user = br20.br18.Snapshot.context(case, False, env)
        for skill, prompt in (
            (False, br20.SHORT.read_text().strip()),
            (True, br20.pilot.SKILL.read_text()),
        ):
            system, u = br20.Suite.context(case, skill, env)
            assert u == user == dict(content=q)
            assert system["content"] == prompt + "\n" + base["content"]
            if reply:
                assert (
                    case.reply == reply
                    and reply not in system["content"]
                    and reply not in q
                )
            assert r["reference"] not in q


def test_pause_and_resume(tmp_path, monkeypatch):
    root = tmp_path / "br20"
    root.mkdir()
    src = tmp_path / "run"
    (src / "main").mkdir(parents=True)
    files = {}
    for _, n, v, _ in br20.plan().values():
        p = src / f"{n}-{v}.duckdb"
        p.touch()
        files[str(p)] = br20.br16.digest(p)
    (src / "main/manifest.json").write_text(json.dumps(dict(files=files)))
    seen = []

    def fake(env, suite, key, q):
        if pause and len(seen) == 7:
            return False
        assert env.reply == br20.plan()[key][3]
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
                answer={},
            ),
        )
        seen.append(key)
        return True

    monkeypatch.setattr(br20.br16, "attempt", fake)
    pause = True
    br20.run(root, True)
    assert not seen
    br20.run(root, False)
    assert len(seen) == 7 and not (root / "blind.jsonl").exists()
    pause = False
    br20.run(root, False)
    br20.run(root, False)
    assert seen == list(br20.plan())
    blind = (root / "blind.jsonl").read_text().splitlines()
    assert len(blind) == 60 and all(
        set(json.loads(line)) == {"id", "q", "messages", "trace", "answer"}
        for line in blind
    )
    (root / "main" / "01-0.json").write_text("{}")
    with pytest.raises(RuntimeError, match="changed attempts"):
        br20.run(root, True)
