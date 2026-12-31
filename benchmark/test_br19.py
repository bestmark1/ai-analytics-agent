import json
from itertools import permutations
from types import SimpleNamespace
import astra
import br19


def test_arms():
    assert {tuple(c[3]) for c in br19.CASES} == set(permutations("012"))
    for name, _, q, order in br19.CASES:
        systems = {}
        for arm in order:
            s, u = br19.Suite.context(
                SimpleNamespace(question=q),
                arm == "1",
                SimpleNamespace(name=name, arm=arm),
            )
            assert u == dict(content=q)
            systems[arm] = s["content"]
        assert systems["1"] == br19.pilot.SKILL.read_text() + "\n" + systems["0"]
        assert systems["2"] == br19.SHORT + "\n" + systems["0"]


def test_pause_mid_triple(tmp_path, monkeypatch):
    root = tmp_path / "br19"
    root.mkdir()
    src = tmp_path / "run"
    (src / "main").mkdir(parents=True)
    files = {}
    for n, v, _, _ in br19.CASES:
        p = src / f"{n}-{v}.duckdb"
        p.touch()
        files[str(p)] = br19.br16.digest(p)
    (src / "main/manifest.json").write_text(json.dumps(dict(files=files)))
    seen = []

    def fake(env, suite, key, q):
        if pause and len(seen) == 2:
            return False
        assert env.arm == key[-1]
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

    monkeypatch.setattr(br19.br16, "attempt", fake)
    pause = True
    br19.run(root, True)
    assert not seen
    br19.run(root, False)
    assert len(seen) == 2 and not (root / "blind.jsonl").exists()
    pause = False
    br19.run(root, False)
    br19.run(root, False)
    assert len(set(seen)) == len(seen) == 18
    blind = (root / "blind.jsonl").read_text().splitlines()
    assert len(blind) == 18 and all(
        set(json.loads(line)) == {"id", "q", "messages", "trace", "answer"}
        for line in blind
    )
