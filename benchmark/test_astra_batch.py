import astra_batch as batch


def test_skip():
    slots = list(batch.pending(set()))
    assert len(slots) == 108
    done = {k for pair in slots[:7] for k in pair}
    assert list(batch.pending(done)) == slots[7:]
    assert next(batch.pending({slots[0][0]})) == [slots[0][1]]
    assert not list(batch.pending({k for pair in slots for k in pair}))


def test_budget():
    limits = dict(primary={"usedPercent": 85}, secondary={"usedPercent": 60})
    assert batch.available(limits)
    assert not batch.available(limits | dict(primary={"usedPercent": 91}))
    assert not batch.available(limits | dict(secondary={"usedPercent": 91}))
    assert not batch.available(limits | dict(spendControlReached=True))


def test_status_preserves_text(tmp_path):
    p = tmp_path / "BACKLOG.md"
    p.write_text("owner\n<!-- BR-AUTO -->old\nmore\n")
    batch.progress(p, {"1-01-0": (10, 10), "1-01-1": (11, 11), "1-02-1": (11, 11)})
    assert "Разные окна: 1" in p.read_text()
    assert p.read_text().startswith("owner\n<!-- BR-AUTO -->")
    assert p.read_text().endswith("\nmore\n")
    assert "3/216" in p.read_text() and "1/108" in p.read_text()


def test_current_window_only():
    limits = dict(
        primary={"usedPercent": 98, "resetsAt": 123}, secondary={"usedPercent": 61}
    )
    assert batch.available(limits, 123)
    assert not batch.available(limits)
    assert not batch.available(limits, 122)
    assert not batch.available(
        limits | dict(primary={"usedPercent": 99, "resetsAt": 123}), 123
    )
    assert not batch.available(
        limits | dict(primary={"usedPercent": 0, "resetsAt": 456}), 123
    )
    assert not batch.available(limits | dict(secondary={"usedPercent": 90}), 123)
    assert not batch.available(limits | dict(rateLimitReachedType="primary"), 123)


def test_parallel_waves():
    pairs = list(batch.pending(set()))
    done = {key for pair in pairs[:79] for key in pair}
    done.add(pairs[79][0])
    waves = list(batch.waves(done, 29, 3))
    keys = [key for group in waves for key in group]
    assert len(keys) == len(set(keys)) == 57
    assert set(keys) == {key for pair in pairs for key in pair} - done
    assert all(1 <= len(g) <= 3 and len({k[:-1] for k in g}) == len(g) for g in waves)
    assert all(keys.index(a) < keys.index(b) for a, b in pairs[80:])
    assert list(batch.waves(set(), 2, 1)) == [(k,) for pair in pairs[:2] for k in pair]
