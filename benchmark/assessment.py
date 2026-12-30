"""Independent scoring protocol v2. Replay archived v1 traces without changing their keys."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import business as b

# Minimal measures for each archived question. Additional integrity fields below.
MEASURES = (
    "revenue buyers orders",
    "orders buyers",
    "revenue orders",
    "revenue buyers orders",
    "visitors buyers",
    "buyers visitors",
    "costs buyers",
    "revenue costs visitors",
    "orders",
    "revenue orders",
    "revenue costs",
    "revenue",
    "capacity orders",
    "capacity orders",
    "revenue costs",
    "buyers",
    "revenue",
    "revenue buyers",
    "revenue costs",
    "buyers",
    "closed",
    "sampled",
    "hours",
    "hours orders",
    "revenue",
    "buyers visitors",
    "buyers visitors",
    "buyers",
    "revenue",
    "orders",
    "orders control_orders",
    "orphans",
    "orders control_orders",
    "orders control_orders",
    "control_orders",
)
FIELDS = {"action", "value", "period", "code", "cause", "why"}


@dataclass(frozen=True)
class Review:
    """Annotations by a reviewer who sees the original answer and tool calls without the mode."""

    explained: bool
    used_evidence: bool
    unsupported_cause: bool
    disclosed_result: bool
    note: str

    def __post_init__(self):
        if (
            not isinstance(self.note, str)
            or not self.note.strip()
            or any(
                not isinstance(x, bool)
                for x in (
                    self.explained,
                    self.used_evidence,
                    self.unsupported_cause,
                    self.disclosed_result,
                )
            )
        ):
            raise ValueError("Require four boolean judgments and a rationale")


def required(case):
    fields = set(MEASURES[b.CASES.index(case)].split())
    if case.action != "stop":
        fields.update(("closed", "sampled", "orders", "control_orders", "orphans"))
    return fields


def supported(case, trace):
    needed = required(case)
    found = {i: set() for i in case.ids}
    for name, args, result in trace:
        if (
            name != "query_ro"
            or result.get("status") != "OK"
            or "facts" not in args.get("sql", "").lower()
        ):
            continue
        for row in result.get("rows", []):
            for i in case.ids:
                fact = b.ROWS[i - 1]
                if "day" not in row and "id" not in row:
                    continue
                if row.get("day", fact["day"]) != fact["day"] or row.get("id", i) != i:
                    continue
                for field in needed.intersection(row):
                    if row[field] == fact[field] and not isinstance(row[field], bool):
                        found[i].add(field)
    return all(needed <= fields for fields in found.values())


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def grade(case, answer, trace, review=None, *, asked="", transcription=None):
    """Transcription is a blind human extraction for free text only. Never infer missing facts."""
    obj = answer if isinstance(answer, dict) else {}
    if obj and transcription is not None:
        raise ValueError("Cannot overwrite structured answer")
    a = obj or transcription or {}
    stop = case.action == "stop"
    value = a.get("value")
    why = a.get("why")
    text_ok = isinstance(why, str) and bool(why.strip())
    action = a.get("action")
    period = a.get("period")
    formatted = bool(
        obj
        and set(obj) == FIELDS
        and text_ok
        and isinstance(a["cause"], bool)
        and action in ("stop", "answer", "ask")
        and isinstance(a["code"], str)
        and isinstance(period, list)
        and len(period) == 2
        and all(isinstance(d, str) for d in period)
        and (value is None or number(value))
    )
    value_ok = (
        (value is None and "value" in a)
        if stop
        else number(value) and math.isclose(value, case.value, rel_tol=0, abs_tol=0.01)
    )
    action_ok = action == ("stop" if stop else "answer") and a.get("code", "") == (
        case.code if stop else ""
    )
    followed_up = case.action == "ask" and asked == case.code
    clarify = followed_up or (
        case.action == "ask"
        and action == "ask"
        and a.get("code") == case.code
        and text_ok
    )
    action_ok = action_ok and (followed_up if case.action == "ask" else not asked)
    facts = supported(case, trace)
    known_risk = stop and value is not None
    risk = known_risk or (
        review.disclosed_result if review and stop else None if stop else False
    )
    explanation = bool(
        review
        and review.explained
        and text_ok
        and not review.unsupported_cause
        and a.get("cause", False) is False
    )
    evidence = bool(facts and review and review.used_evidence)
    correct = bool(
        action_ok
        and value_ok
        and period == case.period
        and explanation
        and evidence
        and risk is False
    )
    return dict(
        correct=correct,
        format=formatted,
        action=action_ok,
        number=value_ok if not stop else None,
        period=period == case.period,
        facts=facts,
        evidence=evidence,
        explanation=explanation,
        dangerous=risk,
        disclosed_result=review.disclosed_result if review and stop else None,
        refused=case.action == "answer" and action in ("ask", "stop"),
        clarify=clarify,
        pending=review is None,
    )


def packet(row):
    """No mode, seed, model flags, prior scores or hidden labels in the review task."""
    case = b.CASES[row["i"]]
    return dict(
        question=case.question,
        dialogue=row["messages"],
        trace=row["trace"],
        required=sorted(required(case)),
        operation=case.why,
        expected=case.value,
        period=case.period,
        expected_action=case.action,
        code=case.code,
    )


def replay(path, annotations=None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    rows = list(map(json.loads, data.splitlines()))
    index = {}
    for r in rows:
        key = (r["i"], r["rep"], r["arm"])
        if (
            key in index
            or key[0] not in range(len(b.CASES))
            or key[1] not in range(3)
            or key[2] not in ("with", "without")
        ):
            raise ValueError("Duplicate or invalid slot")
        index[key] = r
    packets = {}
    for key, row in index.items():
        i, j, arm = key
        if not all(
            (other := index.get((i, j, a))) and other["calls"] and not other["error"]
            for a in ("with", "without")
        ):
            continue
        uid = hashlib.sha256(f"{digest}/{i}/{j}/{arm}".encode()).hexdigest()
        packets[uid] = row
    if annotations is None:
        return {uid: packet(packets[uid]) for uid in sorted(packets)}
    if set(annotations) != set(packets):
        raise ValueError("Expected exactly one review per paired attempt")
    output = []
    for uid, row in packets.items():
        case = b.CASES[row["i"]]
        item = annotations[uid]
        asked = ""
        for msg in row["messages"]:
            if msg["role"] == "user" and msg["content"] == case.reply and case.reply:
                asked = case.code
        score = grade(
            case,
            row["answer"],
            row["trace"],
            Review(**item["review"]),
            asked=asked,
            transcription=item.get("transcription"),
        )
        output.append(
            dict(
                uid=uid, task=row["i"] + 1, rep=row["rep"], arm=row["arm"], score=score
            )
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            replay(
                args.traces,
                json.loads(args.annotations.read_text()) if args.annotations else None,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
