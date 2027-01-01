import br21
import br23


def test_ab_comparison_keeps_baseline_and_changes_requested_week():
    schedule = br23.plan()
    assert set(schedule) == {"03-1", "08-1", "11-1", "13-1", "14-1"}
    for key in ("03-1", "08-1", "11-1"):
        assert schedule[key] == br21.plan()[key]
    question, kind, fixture = schedule["13-1"]
    assert question != schedule["08-1"][0] and "6 октября" in question
    assert [kind, fixture] == schedule["08-1"][1:]
    assert schedule["14-1"][1] == "design"
