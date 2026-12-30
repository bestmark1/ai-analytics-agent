from collections import Counter
import pytest
import business_v2 as suite
import pilot


def test_design():
    cases = suite.CASES
    assert len(cases) == 36 and len({c.question for c in cases + suite.TRAIN}) == 38
    assert list(Counter(c.topic for c in cases).values()) == [5] * 5 + [6, 5]
    assert sum(c.action == "ask" for c in cases) == 6
    assert sum(c.action == "stop" for c in cases) >= 7
    assert all(
        c.why and c.period and bool(c.reply) == (c.action == "ask") for c in cases
    )
    assert {x["function"]["name"] for x in suite.tools()} == {
        "check_slice",
        "query_ro",
        "run_metric",
        "run_ab",
    }


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    return suite.prepare(tmp_path_factory.mktemp("business2"))


@pytest.mark.parametrize("case", suite.CASES + suite.TRAIN)
def test_key(case, fixtures):
    suite.verify(case, fixtures)


def test_no_hidden_context(fixtures):
    case = suite.CASES[0]
    system, question = suite.context(case, False, fixtures)
    assert question["content"] == case.question
    assert case.why not in str(system) and suite.CASES[15].reply not in str(system)
    assert (
        suite.context(case, True, fixtures)[0]["content"]
        == pilot.SKILL.read_text() + "\n" + system["content"]
    )


def test_control_staleness(fixtures):
    case = suite.CASES[32]
    result = suite.call(
        case,
        fixtures,
        "check_slice",
        metric="net_revenue",
        start=case.period[0],
        end=case.period[1],
    )
    assert case.code in pilot.issue_codes(result)


def test_short_context_is_not_full():
    short = suite.context(suite.CASES[0], "short", {})[0]["content"]
    assert short != suite.context(suite.CASES[0], True, {})[0]["content"]
    assert short != suite.context(suite.CASES[0], False, {})[0]["content"]
    assert "check_slice" in short and "daily_sums" in short


@pytest.mark.parametrize("unknown", ["shrot", "false", "", None, 1])
def test_unknown_instruction_is_rejected(unknown):
    with pytest.raises(ValueError):
        suite.context(suite.CASES[0], unknown, {})


def test_only_instruction_changes():
    from hidden_checks import PAIRS

    short = suite.SHORT.read_text()
    full = pilot.SKILL.read_text()
    assert 0 < len(short) < len(full)
    assert all(
        term in short
        for term in ("check_slice", "run_metric", "[start, end)", "daily_sums", "PASS")
    )
    assert not any(
        term in short for term in ("museum", "2026-10", "777777", "exp_checkout_v2")
    )
    for case in (
        suite.CASES + suite.TRAIN + [p.case(x) for p in PAIRS for x in (True, False)]
    ):
        base, question = suite.context(case, False, {})
        for mode, text in (("short", short), (True, full)):
            system, user = suite.context(case, mode, {})
            assert system["content"] == text + "\n" + base["content"]
            assert user == question


def test_short_instruction_frozen():
    import astra
    import hashlib
    from unittest.mock import patch

    with patch.object(astra.subprocess, "check_output", return_value="test"):
        files = astra.manifest("main")["files"]
    assert "short.md" in files
    assert files["short.md"] == hashlib.sha256(suite.SHORT.read_bytes()).hexdigest()
