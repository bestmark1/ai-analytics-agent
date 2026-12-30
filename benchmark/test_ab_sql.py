"""Exercise the real A/B CLI and the benchmark bridge on the museum fixture."""

import json
import subprocess

import pytest

import business_v2 as suite
import pilot

# Archived attempt 1-24-0. assigned_at is VARCHAR in this fixture.
ARCHIVED = (
    "SELECT * FROM ab WHERE experiment_id = 'exp_checkout_v2' "
    "AND assigned_at >= TIMESTAMPTZ '2026-10-13 00:00:00+00' "
    "AND assigned_at < TIMESTAMPTZ '2026-10-20 00:00:00+00'"
)


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    return suite.prepare(tmp_path_factory.mktemp("ab_sql"))


def cli(fixtures, sql, registry=None):
    source = (
        ["--itt-registry-sql", registry]
        if registry
        else ["--itt-registry-table", "experiment_assignments"]
    )
    return subprocess.run(
        [
            "uv",
            "run",
            "--offline",
            "--python",
            "3.13",
            str(pilot.ROOT / "scripts/run_ab.py"),
            "--db",
            str(fixtures["clean"]),
            "--metrics",
            str(suite.METRICS),
            "--primary-metric",
            "net_amount",
            "--sql",
            sql,
            *source,
            "--itt-experiment-id",
            "exp_checkout_v2",
            *suite.AB_OPTIONS,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize(
    "sql,registry,stage,kind",
    [
        (ARCHIVED, None, "analysis", "BinderException"),
        (
            "SELECT CAST('private_marker' AS INTEGER) FROM ab",
            None,
            "analysis",
            "ConversionException",
        ),
        (
            "SELECT * FROM ab",
            "SELECT private_marker FROM experiment_assignments",
            "registry",
            "BinderException",
        ),
    ],
)
def test_duckdb_error_is_json(fixtures, sql, registry, stage, kind):
    proc = cli(fixtures, sql, registry)
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "private_marker" not in proc.stderr + proc.stdout
    result = json.loads(proc.stdout)
    assert result["status"] == "ERROR" and result["code"] == "SQL_EXECUTION_ERROR"
    assert result["stage"] == stage and result["error_type"] == kind
    assert result["reason"] and "decision" not in result


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 'private_marker FROM ab",
        "SELECT * FROM ab WHERE experiment_id = 'private_marker' AND (",
        "DELETE FROM ab",
    ],
)
def test_invalid_query_stays_blocked(fixtures, sql):
    proc = cli(fixtures, sql)
    assert proc.returncode == 2 and "Traceback" not in proc.stderr
    result = json.loads(proc.stdout)
    assert result["status"] == "BLOCKED" and "decision" not in result
    assert "private_marker" not in proc.stdout + proc.stderr


def test_bridge_receives_reason(fixtures):
    result = suite.call(suite.CASES[23], fixtures, "run_ab", sql=ARCHIVED)
    assert result.get("code") == "SQL_EXECUTION_ERROR", result
    assert "BinderException" == result["error_type"]


def test_explicit_cast_preserves_launch(fixtures):
    proc = cli(
        fixtures, ARCHIVED.replace("assigned_at", "CAST(assigned_at AS TIMESTAMPTZ)")
    )
    assert proc.returncode == 0
    result = json.loads(proc.stdout)
    assert result["status"] == "OK" and result["itt_verified"]
    assert result["decision"]["launch"] is True
