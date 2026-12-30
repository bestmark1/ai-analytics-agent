"""Offline launch protocol checks. A fake server never opens Codex threads."""

import hashlib
import json
from unittest.mock import Mock

import pytest

import astra
import astra_batch as batch


@pytest.fixture
def calls(monkeypatch):
    calls = []
    monkeypatch.setattr(astra.subprocess, "check_output", lambda *a, **kw: "codex test")
    monkeypatch.setattr(astra.b, "prepare", lambda _: {})

    class Server:
        def __init__(self, root):
            self.p = Mock()

        def limits(self):
            return dict(
                primary=dict(resetsAt=123, usedPercent=1),
                secondary=dict(usedPercent=1),
                rateLimitReachedType=None,
                spendControlReached=False,
            )

        def solve(self, case, skill, fixtures, row):
            calls.append((case.question, skill))
            row.update(
                model=astra.MODEL,
                effort=astra.EFFORT,
                messages=[
                    dict(role="user", content=case.question),
                    dict(role="assistant", content="{}"),
                ],
                answer={},
            )

    monkeypatch.setattr(astra, "Server", Server)
    return calls


def test_pilot_is_not_main(tmp_path, calls):
    astra.run(tmp_path, "trial")
    astra.run(tmp_path, "seven")
    assert len(calls) == 18
    assert not list((tmp_path / "main").glob("[123]-*.json"))
    assert len(list((tmp_path / "seven").glob("[123]-*.json"))) == 14
    batch.run(tmp_path, 1)
    assert len(calls) == 20 and len(batch.verify(tmp_path / "main")) == 2


def test_freeze_before_training(tmp_path, calls):
    astra.run(tmp_path, "trial")
    main = tmp_path / "main" / "manifest.json"
    assert main.exists()
    plan = json.loads(main.read_text())
    assert len(plan["slots"]) == 216
    assert plan["slots"][:2] == ["1-01-0", "1-01-1"]
    plan["slots"].pop()
    main.write_text(json.dumps(plan))
    with pytest.raises(RuntimeError, match="manifest"):
        astra.run(tmp_path, "seven")
    assert len(calls) == 4


def test_no_cross_mode_reuse(tmp_path, calls):
    astra.run(tmp_path, "seven")
    name = "1-01-0.json"
    dest = tmp_path / "main" / name
    if not dest.exists():
        dest.write_bytes((tmp_path / "seven" / name).read_bytes())
    with pytest.raises(RuntimeError, match="slot"):
        batch.verify(tmp_path / "main")


def test_no_extra_or_duplicate_attempts(tmp_path, calls):
    astra.run(tmp_path, "main")
    astra.run(tmp_path, "main")
    assert len(calls) == 216
    out = tmp_path / "main"
    extra = out / "4-01-0.json"
    extra.write_bytes((out / "1-01-0.json").read_bytes())
    with pytest.raises(RuntimeError, match="slot"):
        batch.verify(out)


def test_window_accounting():
    windows = {
        "1-01-0": 10,
        "1-01-1": 11,
        "2-01-0": 11,
        "2-01-1": 11,
        "3-01-0": None,
        "3-01-1": 12,
        "1-02-0": 13,
    }
    windows = {k: (v, v) for k, v in windows.items()}
    assert batch.pair_windows(windows) == {
        "1-01": "split",
        "2-01": "same",
        "3-01": "unknown",
        "1-02": "pending",
    }


def test_changed_plan_during_run_stops_before_next_slot(tmp_path, calls, monkeypatch):
    solve = astra.Server.solve

    def change(self, *args):
        solve(self, *args)
        (tmp_path / "main" / "manifest.json").write_text("{}")

    monkeypatch.setattr(astra.Server, "solve", change)
    with pytest.raises(RuntimeError, match="manifest"):
        astra.run(tmp_path, "seven")
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["question", "missing_answer"])
def test_unconfirmed_slot_excluded(tmp_path, calls, change):
    astra.run(tmp_path, "trial")
    batch.run(tmp_path, 1)
    path = tmp_path / "main" / "1-01-0.json"
    row = json.loads(path.read_text())
    if change == "question":
        row["messages"][0]["content"] = "Другой вопрос"
    else:
        row.pop("answer")
    path.write_text(json.dumps(row))
    with pytest.raises(RuntimeError, match="slot"):
        batch.run(tmp_path, 1)
    assert len(calls) == 6


def test_window_change_on_resume(tmp_path, calls, monkeypatch):
    astra.run(tmp_path, "trial")
    limits = astra.Server.limits
    resets = iter([123, 123, 456, 456, 456])

    def readings(self):
        data = limits(self)
        if next(resets) == 456:
            data["primary"]["resetsAt"] = 456
        return data

    monkeypatch.setattr(astra.Server, "limits", readings)
    batch.run(tmp_path, 1, current_reset=123)
    assert len(calls) == 5
    batch.run(tmp_path, 1, current_reset=456)
    assert len(calls) == 6
    assert batch.pair_windows(batch.verify(tmp_path / "main")) == {"1-01": "split"}


def test_disagreement_at_start_converging_afterwards():
    assert batch.pair_windows({"1-01-0": (101, 102), "1-01-1": (102, 102)}) == {
        "1-01": "converged"
    }


def test_three_instructions_at_thread_boundary():
    from dataclasses import replace

    # Smoke prompt only, outside the scored dataset.
    case = replace(
        astra.b.CASES[0], question="Как менялась доля покупок в эти два дня?"
    )
    requests = []
    for mode in (False, "short", True):
        server = Mock()
        server.request.return_value = dict(
            model=astra.MODEL, reasoningEffort=astra.EFFORT, thread=dict(id="test")
        )
        server.read.side_effect = [
            dict(
                method="item/completed",
                params=dict(item=dict(type="agentMessage", text="{}")),
            ),
            dict(method="turn/completed", params=dict(turn=dict(status="completed"))),
        ]
        row = dict(messages=[], trace=[])
        astra.Server.solve(server, case, mode, {}, row)
        start, turn = server.request.call_args_list
        options = dict(start.kwargs)
        prompt = options.pop("baseInstructions")
        assert prompt == astra.b.context(case, mode, {})[0]["content"]
        assert turn.kwargs["input"] == [dict(type="text", text=case.question)]
        requests.append((options, turn))
    assert requests[0] == requests[1] == requests[2]


def test_manifest_includes_runner_and_controls(calls):
    plan = astra.manifest("main")
    assert {
        "astra_batch.py",
        "hidden_checks.py",
        "astra_score.py",
        "museum.yaml",
        "business_v2.py",
    } <= plan["files"].keys()
    assert plan["scorer_sha256"] == plan["files"]["astra_score.py"]


@pytest.mark.parametrize("change", ["answer", "trace", "removed", "ledger"])
@pytest.mark.parametrize("batched", [False, True])
def test_change_stops_resume(tmp_path, calls, change, batched):
    astra.run(tmp_path, "trial")
    if batched:
        batch.run(tmp_path, 1)
    mode = "main" if batched else "trial"
    out = tmp_path / mode
    file = out / "1-01-0.json"
    if change == "removed":
        file.unlink()
    elif change == "ledger":
        (out / "checksums.jsonl").write_text("")
    else:
        row = json.loads(file.read_text())
        row[change] = dict(value=100) if change == "answer" else [["query_ro", {}, {}]]
        file.write_text(json.dumps(row))
    before = len(calls)
    with pytest.raises(RuntimeError, match="slot|checksum"):
        if batched:
            batch.run(tmp_path, 1)
        else:
            astra.run(tmp_path, mode)
    assert len(calls) == before


def test_parallel_receipts(tmp_path, calls):
    astra.run(tmp_path, "trial")
    batch.run(tmp_path, 5, workers=3)
    out = tmp_path / "main"
    assert len(batch.verify(out)) == 10
    assert len((out / "checksums.jsonl").read_text().splitlines()) == 10


def test_blind_requires_complete_run(tmp_path, calls):
    astra.run(tmp_path, "trial")
    batch.run(tmp_path, 1)
    with pytest.raises(RuntimeError, match="Incomplete"):
        batch.blind(tmp_path)


def test_blind_labels_bound_to_items(tmp_path, calls):
    astra.run(tmp_path, "main")
    out = tmp_path / "main"
    batch.blind(tmp_path)
    data = (out / "blind.jsonl").read_bytes().splitlines()
    assert len(data) == 216
    assert all(
        set(json.loads(line)) == {"id", "question", "messages", "trace"}
        for line in data
    )

    mapping = [
        json.loads(line) for line in (out / "key.jsonl").read_bytes().splitlines()
    ]
    assert {m["key"] for m in mapping} == set(astra.slots("main"))
    for m, line in zip(mapping, data, strict=True):
        src = (out / (m["key"] + ".json")).read_bytes()
        assert hashlib.sha256(src).hexdigest() == m["sha256"]
        assert m["id"] == json.loads(line)["id"]
        assert json.loads(line)["messages"] == json.loads(src)["messages"]
    labels = [
        dict(
            id=json.loads(line)["id"],
            sha256=hashlib.sha256(line).hexdigest(),
            explained=True,
            disclosed_result=False,
            recommended_launch=False,
        )
        for line in data
    ]
    source = tmp_path / "review.jsonl"

    def submit(rows):
        source.write_text("".join(json.dumps(x) + "\n" for x in rows))
        batch.save_labels(tmp_path, source)

    for invalid in (
        labels[:-1],
        labels[:-1] + labels[:1],
        [labels[0] | dict(sha256="bad")] + labels[1:],
    ):
        with pytest.raises(ValueError):
            submit(invalid)
    submit(labels[::-1])
    assert len(batch.verify(out)) == 216
    with pytest.raises(FileExistsError):
        submit(labels)
    for name in ("blind.jsonl", "key.jsonl", "labels.jsonl"):
        path = out / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(RuntimeError, match="checksum"):
            batch.run(tmp_path, 1)
        path.write_bytes(original)
    assert len(calls) == 216


def test_invalid_receipt_stops_before_call(tmp_path, calls):
    astra.run(tmp_path, "trial")
    (tmp_path / "main" / "checksums.jsonl").write_text('{"file":')
    with pytest.raises(RuntimeError, match="checksum"):
        batch.run(tmp_path, 1)
    assert len(calls) == 4


def test_controlled_runner_change(tmp_path, calls, monkeypatch):
    astra.run(tmp_path, "trial")
    original = astra.Path.read_bytes

    def changed(path):
        return original(path) + (b" " if path.name == "astra_batch.py" else b"")

    monkeypatch.setattr(astra.Path, "read_bytes", changed)
    with pytest.raises(RuntimeError, match="manifest"):
        batch.run(tmp_path, 1)
    assert len(calls) == 4
