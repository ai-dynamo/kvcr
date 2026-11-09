# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Faults must preserve native ownership and the original admission budget."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_nixlmosaic_g3 import AgentDouble, backend, event, options
from test_nixlmosaic_local import finish, publish
from test_nixlmosaic_local import local_backend as local_backend

from kvcr.core import _KVCRCore
from kvcr.g3_adapters.nixlmosaic import backend as mosaic
from kvcr.types import BlockKey


@pytest.mark.parametrize("kind", ["store", "load"])
@pytest.mark.parametrize("waiting", ["handles", "native-busy"])
def test_queued_native_work_expires_without_new_access(monkeypatch, kind, waiting):
    adapter, agent = backend(monkeypatch)
    now = [0.0]
    objects = tuple({"key": f"{i:04x}".encode()} for i in range(129))
    op = mosaic._NativeBatchOp(
        ("queued", 1), frozenset(), adapter, kind, objects, 1.0, clock=lambda: now[0]
    )
    holder = None
    if waiting == "handles":
        holder = mosaic._NativeBatchOp(
            ("holder", 1),
            frozenset(),
            adapter,
            "exists",
            ({"key": b"ffff"},),
            10.0,
            clock=lambda: now[0],
        )
        holder.progress(None, None)
    else:
        setattr(agent, "batch_" + kind, Mock(side_effect=RuntimeError("native busy")))
    submitted = len(agent.submitted)
    try:
        assert not op.progress(None, None)[0]
        assert op.deadline == 1.0 and not op.results
        now[0] = 1.0
        assert op.progress(None, None)[0]
        assert op.deadline == 1.0 and len(op.results) == 129
        assert not any(entry.success for entry in op.results.values())
        assert len(agent.submitted) == submitted and op.handle is None
    finally:
        if holder is not None:
            finish(holder)
        adapter.close_progress()
        adapter.close_main()


def test_poll_and_cancel_faults_keep_accepted_handle_until_terminal(monkeypatch):
    adapter, agent = backend(monkeypatch)
    objects = tuple({"key": f"{i:04x}".encode()} for i in range(129))
    op = mosaic._NativeBatchOp(
        ("fault", 1), frozenset(), adapter, "load", objects, 10.0, clock=lambda: 0.0
    )
    op.progress(None, None)
    handle = op.handle
    poll, cancel = agent.poll, agent.cancel
    agent.poll = Mock(side_effect=RuntimeError("transport poll failed"))
    try:
        with pytest.raises(RuntimeError, match="transport poll failed"):
            op.progress(None, None)
        assert (
            op.handle == handle
            and handle in agent.handles
            and handle in adapter._handles
        )
        assert handle not in agent.released
        agent.cancel = Mock(side_effect=RuntimeError("cancel failed"))
        with pytest.raises(RuntimeError, match="cancel failed"):
            op.close(None)
        assert op.handle == handle and handle in agent.handles
        agent.poll, agent.cancel = poll, cancel
        agent.pending = True
        assert not op.close(None) and not op.progress(None, None)[0]
        agent.pending = False
        finish(op)
        assert agent.released.count(handle) == 1
        assert not adapter._handles and not agent.handles
        assert len(agent.submitted) == 2  # Replay marker + complete request.
        assert agent.submitted[-1] == list(objects)
        assert op.failed and all(result.success for result in op.results.values())
    finally:
        agent.poll, agent.cancel = poll, cancel
        adapter.close_progress()
        adapter.close_main()


@pytest.mark.parametrize("accepted", [False, True])
def test_replay_timeout_retains_only_accepted_marker_until_cleanup(
    monkeypatch, accepted
):
    created = []
    now = [0.0]

    def create(config):
        agent = AgentDouble(config)
        agent.cancel = Mock(wraps=agent.cancel)
        if accepted:
            agent.pending = True
        else:
            agent.batch_exists = Mock(side_effect=RuntimeError("queue busy"))
        created.append(agent)
        return agent

    monkeypatch.setattr(
        mosaic, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    monkeypatch.setattr(
        mosaic,
        "time",
        SimpleNamespace(
            monotonic=lambda: now[0],
            sleep=lambda delay: now.__setitem__(0, now[0] + 0.5),
        ),
    )
    core = SimpleNamespace(
        config=SimpleNamespace(startup_timeout_seconds=1), _memory_regions=({}, {})
    )
    adapter = mosaic._create_backend(core, options(), 4096)
    with pytest.raises(RuntimeError, match="startup/registration failed"):
        adapter.initialize_progress(None)
    agent = created[0]
    assert not adapter._startup_reconciled
    assert bool(adapter._handles) == accepted
    assert not agent.closed
    agent.pending = False
    adapter.close_progress()
    adapter.close_main()
    assert adapter.is_quiescent() and agent.closed
    assert len(agent.released) == int(accepted)
    assert agent.cancel.call_count == int(accepted)


def test_inventory_sink_exception_does_not_drop_later_native_callbacks(local_backend):
    adapter, _, core, _ = local_backend
    core._inventory_sink_callback = Mock(side_effect=RuntimeError("sink unavailable"))
    core._key_history_enabled = False
    core._publish_inventory = lambda *args, **kwargs: _KVCRCore._publish_inventory(
        core, *args, **kwargs
    )
    first, second = BlockKey(b"first"), BlockKey(b"second")
    publish(adapter, first)
    publish(adapter, second)
    publish(adapter, first, "REMOVED")
    assert not adapter.is_ready(first) and adapter.is_ready(second)
    assert not adapter._handoff.incomplete.is_set()
    assert adapter._sequence == 3
    assert core._inventory_sink_callback.call_count == 3


def test_callback_burst_during_close_is_bounded_and_discarded(monkeypatch):
    adapter, agent = backend(
        monkeypatch, options(callback_queue_capacity=1, callback_enqueue_timeout_ms=1)
    )
    close = agent.close

    def close_with_callbacks():
        def produce():
            for sequence in range(1, 20):
                agent.config["key_change_callback"]([event(adapter, sequence=sequence)])

        thread = threading.Thread(target=produce)
        thread.start()
        thread.join(timeout=1)
        assert not thread.is_alive(), "callback delivery deadlocked native close"
        close()

    agent.close = close_with_callbacks
    adapter.close_progress()
    adapter.close_main()
    assert agent.closed and adapter.is_quiescent()
    assert adapter._handoff.queue.empty()
