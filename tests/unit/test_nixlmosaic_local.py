# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Deterministic native local-tier ordering and memory ownership checks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_nixlmosaic_g3 import backend, event

from kvcr.core import _KVCRCore
from kvcr.g3_adapters.nixlmosaic.backend import _CallbackBatch
from kvcr.progress import _MemDescriptor, _TransferRef
from kvcr.types import (
    BlockKey,
    CacheTier,
    OpEntryStatus,
    PlacementAction,
    TransferError,
)


@pytest.fixture
def local_backend(monkeypatch):
    adapter, agent = backend(monkeypatch)
    core = adapter._kvcr
    core._outstanding_operations = 0
    core._add_block_dependencies = lambda op, **kw: _KVCRCore._add_block_dependencies(
        core, op, **kw
    )
    core._remove_block_dependencies = lambda op: _KVCRCore._remove_block_dependencies(
        core, op
    )
    core._address_descriptor = lambda ref: _MemDescriptor(
        "DRAM", 4096 + 4096 * ref.element_index, 4096, 0
    )
    core._clock = lambda: 0
    core._timer = lambda: None
    core._next_fill_handle = -10
    core.config.operation_timeout_ms = 10
    core.config.abandon_timeout_ms = 20
    core._record_transfer = Mock()
    core._record_access = Mock()
    core._complete = Mock()
    core._complete_local_dram_fill = Mock()
    core._policy = SimpleNamespace(decide_recovery=Mock())
    core._local_dram = SimpleNamespace(
        retire_sources=Mock(),
        abandon_capacity_eviction=Mock(),
        source_refs=lambda source, indices: [_TransferRef("target", 0)],
    )
    core._claim_local_dram_sources = lambda op, keys: dict.fromkeys(keys, object())
    core._release_local_dram_sources = Mock()
    submitted = []
    core._progress = SimpleNamespace(submit=submitted.append)
    core._publish_inventory = Mock(return_value=True)
    yield adapter, agent, core, submitted
    assert not agent.handles
    adapter.close_progress()
    adapter.close_main()


def publish(adapter, key=b"\x00\xff", kind="STORED", sequence=None):
    value = event(adapter)
    value.update(
        key=bytes(key).hex().encode(),
        kind=kind,
        sequence=sequence or adapter._sequence + 1,
    )
    adapter._handoff([value])
    adapter.poll_main(())


def finish(op):
    for _ in range(10):
        if op.progress(None, None)[0]:
            return
    raise AssertionError("operation did not terminate")


def test_replay_only_creates_g3_and_duplicates_do_not_publish(local_backend):
    adapter, _, core, _ = local_backend
    key = BlockKey(b"\x00\xff")
    publish(adapter, key)
    publish(adapter, key, sequence=1)
    assert adapter.is_ready(key)
    assert core._block_record_map[key].local_dram is None
    assert core._publish_inventory.call_count == 1
    publish(adapter, key, "REMOVED")
    assert key not in core._block_record_map
    assert core._publish_inventory.call_args.kwargs == {"removed": True}


@pytest.mark.parametrize("callback_first", [True, False])
def test_store_completion_and_callback_order(local_backend, callback_first):
    adapter, agent, core, submitted = local_backend
    key = BlockKey(b"\x00\xff")
    record = core._block_record(key)
    record.local_dram = object()
    decision = (PlacementAction.MOVE_TO, CacheTier.G3)
    assert adapter.resolve_eviction(
        core._block_meta(key, record, 4096), CacheTier.LOCAL_G2, decision, 10
    )[1]
    op = submitted[0]
    agent.pending = True
    assert not op.progress(None, None)[0]
    core._release_local_dram_sources.assert_not_called()
    if callback_first:
        publish(adapter, key)
        publish(adapter, key, "REMOVED")
    agent.pending = False
    finish(op)
    adapter.poll_main([op])
    core._local_dram.retire_sources.assert_called_once_with(op.keys)
    core._release_local_dram_sources.assert_called_once_with(op.op_id)
    if not callback_first:
        assert not adapter.is_ready(key)
        publish(adapter, key)
    assert adapter.is_ready(key) is not callback_first
    assert core._outstanding_operations == 0


@pytest.mark.parametrize("kind", ["fill", "deliver"])
def test_partial_read_results_are_joined_per_key(local_backend, kind):
    adapter, agent, core, submitted = local_backend
    keys = tuple(BlockKey(bytes([i])) for i in range(3))
    for key in keys:
        publish(adapter, key)
    original = agent.get_results

    def mixed(handle):
        result = original(handle)
        for (_, item), status in zip(
            result["objects"], ["SUCCESS", "NOT_FOUND", "ERROR"]
        ):
            item["status"] = status
        return result

    agent.get_results = mixed
    assert adapter._start_read(
        kind, 7, {key: _TransferRef("target", i) for i, key in enumerate(keys)}, 10
    )
    op = submitted[0]
    finish(op)
    adapter.poll_main([op])
    assert adapter.is_ready(keys[0]) and not adapter.is_ready(keys[1])
    assert adapter.is_ready(keys[2])
    if kind == "fill":
        outcomes = {
            call.args[0][0]: call.kwargs["success"]
            for call in core._complete_local_dram_fill.call_args_list
        }
        assert outcomes == dict(zip(keys, [True, False, False]))
    else:
        results = core._complete.call_args.args[1]
        assert [results[key].status for key in keys] == [
            OpEntryStatus.SUCCESS,
            OpEntryStatus.FAILED,
            OpEntryStatus.FAILED,
        ]


def test_old_miss_cannot_withdraw_new_stored_observation(local_backend):
    adapter, agent, core, submitted = local_backend
    key = BlockKey(b"x")
    publish(adapter, key)
    adapter.start_deliver(3, {key: _TransferRef("target", 0)}, 10)
    op = submitted[0]
    op.progress(None, None)
    publish(adapter, key, "REMOVED")
    publish(adapter, key)
    original = agent.get_results

    def missing(handle):
        result = original(handle)
        result["objects"][0][1]["status"] = "NOT_FOUND"
        return result

    agent.get_results = missing
    finish(op)
    adapter.poll_main([op])
    assert adapter.is_ready(key)


@pytest.mark.parametrize("accepted", [False, True])
def test_gap_withdraws_only_g3_and_stops_unsubmitted_store(local_backend, accepted):
    adapter, agent, core, submitted = local_backend
    key = BlockKey(b"\x00\xff")
    publish(adapter, key)
    record = core._block_record_map[key]
    record.local_dram = object()
    adapter._start_transfer("store", key, {key: _TransferRef("target", 0)}, 10)
    op = submitted[0]
    if accepted:
        agent.pending = True
        assert not op.progress(None, None)[0]
    publish(adapter, key, sequence=3)
    assert not adapter.is_ready(key)
    assert core._block_record_map[key].local_dram is not None
    if accepted:
        assert not op.progress(None, None)[0]
        core._release_local_dram_sources.assert_not_called()
        agent.pending = False
    finish(op)
    assert not op.backend._handles
    adapter.poll_main([op])
    core._policy.decide_recovery.assert_not_called()
    core._local_dram.retire_sources.assert_not_called()
    core._release_local_dram_sources.assert_called_once_with(op.op_id)


def test_old_lifetime_and_duplicate_sequence_are_ignored(local_backend):
    adapter, _, core, _ = local_backend
    value = event(adapter)
    adapter._handoff.queue.put(_CallbackBatch("old", (value,)))
    adapter.poll_main(())
    assert not core._block_record_map
    publish(adapter)
    value.update(kind="REMOVED", owner="old")
    adapter._handoff([value])
    adapter.poll_main(())
    assert adapter.is_ready(BlockKey(b"\x00\xff"))


def test_deliver_deadline_holds_memory_until_terminal(local_backend):
    adapter, agent, core, submitted = local_backend
    key = BlockKey(b"x")
    publish(adapter, key)
    adapter.start_deliver(4, {key: _TransferRef("target", 0)}, 10)
    op = submitted[0]
    now = [0]
    op.clock = lambda: now[0]
    progress = SimpleNamespace(_completed_backlog=[])
    agent.pending = True
    op.progress(progress, None)
    now[0] = 11
    assert not op.progress(progress, None)[0]
    assert op.handle in agent.handles
    reports = progress._completed_backlog
    assert isinstance(reports[0], TransferError) and reports[0].state == "uncertain"
    adapter.poll_main([reports[1]])
    core._complete.assert_called_once()
    assert core._outstanding_operations == 1
    agent.pending = False
    assert op.progress(progress, None)[0]
    assert reports[-1].state == "quiesced"
    adapter.poll_main([op])
    assert core._outstanding_operations == 0
    core._complete.assert_called_once()


def test_guarded_native_selection_reaches_guard_claim(monkeypatch):
    from test_nixlmosaic_g3 import options

    from kvcr import api
    from kvcr.api import KVCR
    from kvcr.config import KVCRBackendConfigs, KVCRConfig

    claim = Mock(side_effect=RuntimeError("claim reached"))
    monkeypatch.setattr(api._recovery, "claim_guarded_pool", claim)
    monkeypatch.setattr(api, "_check_g3_backend", lambda config: None)
    with pytest.raises(RuntimeError, match="claim reached"):
        KVCR(
            KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 4096)]),
            None,
            KVCRBackendConfigs(nixlmosaic_g3=options()),
            guard_config=object(),
        )
    claim.assert_called_once()


def test_abandoned_later_batch_preserves_completed_keys(local_backend):
    adapter, agent, core, submitted = local_backend
    keys = tuple(BlockKey(i.to_bytes(2, "big")) for i in range(129))
    for key in keys:
        publish(adapter, key)
    adapter.start_deliver(
        5, {key: _TransferRef("target", i) for i, key in enumerate(keys)}, 10
    )
    op = submitted[0]
    now = [0]
    op.clock = lambda: now[0]
    progress = SimpleNamespace(_completed_backlog=[])
    op.progress(progress, None)
    assert not op.progress(progress, None)[0]
    assert len(op.results) == 128
    op.progress(progress, None)
    agent.pending = True
    now[0] = 11
    op.progress(progress, None)
    snapshot = progress._completed_backlog[1]
    assert snapshot.results is not op.results
    adapter.poll_main([snapshot])
    joined = core._complete.call_args.args[1]
    assert all(joined[key].success for key in keys[:128])
    assert not joined[keys[-1]].success
    assert agent.handles
    agent.pending = False
    assert op.progress(progress, None)[0]
    adapter.poll_main([op])
    core._complete.assert_called_once()


def test_submission_failure_recovers_placement_and_releases_claim(local_backend):
    adapter, _, core, submitted = local_backend
    key = BlockKey(b"x")
    record = core._block_record(key)
    record.local_dram = object()
    core._progress.submit = Mock(side_effect=RuntimeError("queue full"))
    decision, pending = adapter.resolve_eviction(
        core._block_meta(key, record, 4096),
        CacheTier.LOCAL_G2,
        (PlacementAction.MOVE_TO, CacheTier.G3),
        10,
    )
    assert decision == (PlacementAction.KEEP, None) and not pending
    core._policy.decide_recovery.assert_called_once()
    core._local_dram.retire_sources.assert_called_once_with((key,))
    core._release_local_dram_sources.assert_called_once_with(("g3_store", key))
    assert not adapter._active and core._outstanding_operations == 0
