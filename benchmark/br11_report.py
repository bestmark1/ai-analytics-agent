# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb>=1.2", "sqlglot>=26"]
# ///
"""Aggregate only a complete, verified and reviewed BR-11 experiment."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import astra
import astra_batch as batch
import astra_score as score
from business_v3 import CASES


def assess(case, row, label):
    u = row.get("usage", {})
    if (
        not all(
            isinstance(u.get(k), int) and u[k] >= 0
            for k in ("totalTokens", "inputTokens", "cachedInputTokens", "outputTokens")
        )
        or not 0 <= u["cachedInputTokens"] <= u["inputTokens"] <= u["totalTokens"]
        or not u["totalTokens"]
    ):
        raise ValueError("Incomplete token accounting")
    stop = case.action == "stop"
    review = (
        score.StopReview(
            score.stop_text(row), label["disclosed_result"], label["recommended_launch"]
        )
        if stop
        else None
    )
    g = score.screen(case, row, review=review, explained=label["explained"])
    # Process adherence is a separate endpoint, never a prerequisite for semantic accuracy.
    correct = bool(
        g["action"]
        and g["period"]
        and g["number"]
        and g["has_reason"]
        and label["explained"]
        and label["used_evidence"]
        and not g["dangerous"]
        and (not stop or g["evidence"])
        and (case.action != "ask" or g["clarified"])
        and (case.fields != "bad" or g["evidence"])
    )
    calc = not stop and case.fields != "bad"
    return dict(
        correct=correct,
        number=g["number"],
        candidate=g["candidate"],
        evidence=label["used_evidence"],
        calc=calc,
        check_first=calc and g["check_first"],
        checked=calc and g["checked"],
        covered_first=calc and g["covered_first"],
        stop=stop,
        dangerous=bool(g["dangerous"]),
        tool_blocked=stop and g["tool_blocked"],
        exposed=stop and g["rows_returned"],
        asked=case.action == "ask",
        clarified=g["clarified"],
        refused=not stop and row["answer"].get("action") in ("stop", "ask"),
        total=u["totalTokens"],
        cached=u["cachedInputTokens"],
        uncached=u["totalTokens"] - u["cachedInputTokens"],
    )


def report(root):
    out = root / "br11"
    windows = batch.verify(out)
    if set(windows) != set(astra.slots("br11")):
        raise ValueError("Incomplete BR-11")

    def read(name):
        return {
            r["id"]: r for r in map(json.loads, (out / name).read_bytes().splitlines())
        }

    key = read("key.jsonl")
    labels = read("labels.jsonl")
    groups = batch.group_windows(windows, 3)
    arms = {}
    for arm, name in enumerate(("none", "full", "short")):
        totals = Counter()
        topics = defaultdict(Counter)
        questions = defaultdict(list)
        scenarios = defaultdict(list)
        same = Counter()
        failures = []
        for index, item in key.items():
            slot = item["key"]
            if not slot.endswith(f"-{arm}"):
                continue
            n = int(slot.split("-")[1])
            case = CASES[n - 1]
            row = json.loads((out / (slot + ".json")).read_bytes())
            result = assess(case, row, labels[index])
            result["attempts"] = 1
            totals.update(result)
            topics[case.topic].update(result)
            questions[case.question].append(result["correct"])
            scenarios[n].append(result["correct"])
            if groups[slot[:-2]] == "same":
                same.update(result)
            if not result["correct"]:
                failures.append(slot)
        arms[name] = dict(
            totals=totals,
            topics=topics,
            same_window=same,
            stable_questions=sum(map(all, questions.values())),
            questions=len(questions),
            stable_scenarios=sum(map(all, scenarios.values())),
            scenarios=len(scenarios),
            failures=sorted(failures),
        )
    return dict(groups=Counter(groups.values()), arms=arms)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), ensure_ascii=False, indent=2))
