from types import SimpleNamespace
import br21


def test_arms_and_order():
    schedule = br21.plan()
    assert len(schedule) == 24
    assert [k[-1] for k in list(schedule)[::2]] == list("10" * 6)
    for i, (kind, db, q) in enumerate(br21.CASES, 1):
        assert schedule[f"{i:02}-0"] == schedule[f"{i:02}-1"] == [q, kind, db]
        base = br21.br16.Setup if kind == "setup" else br21.Analysis
        suite = br21.suite_for(base)
        case = SimpleNamespace(question=q)
        env = SimpleNamespace(raw=br21.HERE)
        system, user = base.context(case, False, env)
        for skill, prompt in [
            (False, br21.SHORT.read_text().strip()),
            (True, br21.pilot.SKILL.read_text()),
        ]:
            s, u = suite.context(case, skill, env)
            assert u == user and s["content"] == prompt + "\n" + system["content"]
    assert schedule["01-0"][0] == schedule["06-1"][0]


def test_version_boundary_and_fanout(tmp_path):
    br21.prepare(tmp_path)
    env = SimpleNamespace(
        db=tmp_path / "clean.duckdb", config=tmp_path / "metrics.yaml"
    )
    call = br21.Analysis.call
    for start, end, expected, version in [
        (9, 14, 35000, "v1"),
        (15, 19, 16000, "v2"),
        (12, 16, None, None),
    ]:
        r = call(
            None,
            env,
            "run_metric",
            metric="net_revenue",
            start=f"2026-10-{start:02}",
            end=f"2026-10-{end:02}",
        )
        if expected:
            assert r["rows"] == [dict(value=expected)]
            assert r["preflight"]["metric_version"]["version"] == version
        else:
            assert not r.get("rows") and "VERSION_BOUNDARY" in br21.pilot.issue_codes(r)
    for db, status in [("clean", "VERIFIED_OK"), ("fan", "FANOUT")]:
        env.db = tmp_path / (db + ".duckdb")
        assert (
            call(None, env, "query_ro", sql=br21.JOIN, base_table="facts")[
                "fanout_check_status"
            ]
            == status
        )
