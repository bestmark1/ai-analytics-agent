from types import SimpleNamespace

import br22


def test_live_guide_routing():
    case = SimpleNamespace(question="test")
    system, _ = br22.Analysis.context(case, True, None)
    assert system["content"].startswith(br22.pilot.SKILL.read_text() + "\n")
    names = [t["function"]["name"] for t in br22.Analysis.tools()]
    for guide, path in br22.GUIDES.items():
        name = "read_" + guide.replace("-", "_")
        assert names.count(name) == 1 and f"references/{guide}.md" in system["content"]
        assert br22.Analysis.call(case, None, name) == {"guide": path.read_text()}
