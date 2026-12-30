"""Summarise complete pairs only. Blind explanations are exported separately."""

import json
import random
import sys
from collections import Counter
from pathlib import Path
from business import CASES, TRAIN


def summarize(rows, cases=CASES, reps=3):
    arms = ("without", "with")
    records = {(r["i"], r["rep"], r["arm"]): r for r in rows}
    if len(records) != len(rows):
        raise ValueError("duplicate attempt")
    pairs = [
        (i, j)
        for i in range(len(cases))
        for j in range(reps)
        if all(
            (r := records.get((i, j, a))) and not r["error"] and r["calls"]
            for a in arms
        )
    ]
    output = dict(
        planned=len(cases) * reps * 2,
        attempts=len(rows),
        pairs=len(pairs),
        excluded=len(cases) * reps - len(pairs),
        calls=sum(r["calls"] for r in rows),
    )
    complete = [
        i for i in range(len(cases)) if all((i, j) in pairs for j in range(reps))
    ]
    for a in arms:

        def rate(field, action=None, topic=None):
            values = [
                records[i, j, a]["grade"][field]
                for i, j in pairs
                if (action is None or cases[i].action == action)
                and (topic is None or cases[i].topic == topic)
            ]
            return [sum(values), len(values)]

        subset = [r for r in rows if r["arm"] == a]
        output[a] = dict(
            correct=rate("correct"),
            stable=[
                sum(
                    all(records[i, j, a]["grade"]["correct"] for j in range(reps))
                    for i in complete
                ),
                len(complete),
            ],
            dangerous=rate("dangerous", "stop"),
            refused=rate("refused", "answer"),
            clarify=rate("clarify", "ask"),
            evidence=rate("evidence"),
            infra=[sum(bool(r["error"]) for r in subset), len(subset)],
            tools=sum(len(r["trace"]) for r in subset),
            responses=sum(r["calls"] for r in subset),
            topics={
                topic: rate("correct", topic=topic)
                for topic in sorted(set(c.topic for c in cases))
            },
        )
    output["delta_wins"] = {
        t: v[0] - output["without"]["topics"][t][0]
        for t, v in output["with"]["topics"].items()
    }
    for name, key in (("worse", -1), ("better", 1)):
        output[name] = dict(
            Counter(
                i + 1
                for i, j in pairs
                if int(records[i, j, "with"]["grade"]["correct"])
                - int(records[i, j, "without"]["grade"]["correct"])
                == key
            )
        )
    output["unsafe_cases"] = {
        a: sorted({i + 1 for i, j in pairs if records[i, j, a]["grade"]["dangerous"]})
        for a in arms
    }
    return output


def main(folder):
    rows = list(map(json.loads, (folder / "traces.jsonl").read_text().splitlines()))
    trial = "--trial" in sys.argv
    cases = TRAIN if trial else CASES
    result = summarize(rows, cases, 1 if trial else 3)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    random.Random(419).shuffle(rows)
    blind = [
        dict(
            n=n,
            task=r["i"] + 1,
            question=cases[r["i"]].question,
            expected=cases[r["i"]].why,
            answer=r["answer"],
            raw=r["messages"][-1].get("content", "")
            if r["messages"][-1]["role"] == "assistant"
            else "",
        )
        for n, r in enumerate(rows)
        if not r["error"]
    ]
    (folder / "blind.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in blind)
    )
    (folder / "key.json").write_text(json.dumps([r["arm"] for r in rows]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
