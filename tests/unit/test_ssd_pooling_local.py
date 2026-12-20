# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Deterministic native local-tier ordering and memory ownership checks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _kvcr_test_utils import _PrefixAdapter
from test_ssd_pooling_g3 import backend, event

from kvcr.g3_adapters.ssd_pooling.backend import _CallbackBatch
from kvcr.runtime.core import _KVCRCore
from kvcr.runtime.progress import _MemDescriptor, _TransferRef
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
    core._local_dram = SimpleNamespace(_pools=core._local_dram)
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
    identity = (value["namespace"], value["key"])
    if kind == "STORED":
        adapter.agent.local_keys.add(identity)
    else:
        adapter.agent.local_keys.discard(identity)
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
    record.local_dram = SimpleNamespace(state=None)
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
    if not callback_first:
        assert not adapter.is_ready(key)
        core._local_dram._pools.retire_sources.assert_not_called()
        core._release_local_dram_sources.assert_not_called()
        assert core._outstanding_operations == 1

        def check_metadata_order(*args, **kwargs):
            # A consumer can drain inventory after each poll. Publish the G3
            # store before G2 drops its last metadata reference.
            core._local_dram._pools.retire_sources.assert_not_called()

        core._publish_inventory.side_effect = check_metadata_order
        publish(adapter, key)

    if callback_first:
        core._local_dram._pools.retire_sources.assert_not_called()
        core._local_dram._pools.abandon_capacity_eviction.assert_called_once_with(key)
    else:
        core._local_dram._pools.retire_sources.assert_called_once_with(op.keys)
    core._release_local_dram_sources.assert_called_once_with(op.op_id)
    assert adapter.is_ready(key) is not callback_first
    assert core._outstanding_operations == 0


@pytest.mark.parametrize("disposition", ["callback_gap", "close"])
def test_unobserved_spill_releases_claim_without_removing_g2(
    local_backend, disposition
):
    adapter, _, core, submitted = local_backend
    key = BlockKey(b"pending")
    record = core._block_record(key)
    record.local_dram = SimpleNamespace(state=None)
    assert adapter.resolve_eviction(
        core._block_meta(key, record, 4096),
        CacheTier.LOCAL_G2,
        (PlacementAction.MOVE_TO, CacheTier.G3),
        10,
    )[1]
    op = submitted[0]
    finish(op)
    adapter.poll_main([op])
    core._release_local_dram_sources.assert_not_called()

    if disposition == "close":
        adapter.close_progress()
        adapter.close_main()
    else:
        publish(adapter, key, sequence=3)
        publish(adapter, key)

    assert not adapter.is_ready(key)
    core._publish_inventory.assert_not_called()
    core._policy.decide_recovery.assert_not_called()
    core._local_dram._pools.retire_sources.assert_not_called()
    core._local_dram._pools.abandon_capacity_eviction.assert_called_once_with(key)
    core._release_local_dram_sources.assert_called_once_with(op.op_id)
    assert core._outstanding_operations == 0


@pytest.mark.parametrize("expired_on_first_poll", [False, True])
def test_spill_observation_timeout_preserves_other_inventory_and_late_callback(
    local_backend, expired_on_first_poll
):
    adapter, _, core, submitted = local_backend
    resident = BlockKey(b"resident")
    publish(adapter, resident)
    key = BlockKey(b"pending")
    record = core._block_record(key)
    source = SimpleNamespace(state=None)
    record.local_dram = source
    decision = (PlacementAction.MOVE_TO, CacheTier.G3)
    assert adapter.resolve_eviction(
        core._block_meta(key, record, 4096), CacheTier.LOCAL_G2, decision, 10
    )[1]

    op = submitted[0]
    finish(op)
    if expired_on_first_poll:
        op.clock = lambda: op.deadline
        adapter.poll_main([op])
    else:
        adapter.poll_main([op])
        core._release_local_dram_sources.assert_not_called()
        op.clock = lambda: op.deadline
        adapter.poll_main(())

    assert adapter.is_ready(resident)
    assert not adapter.is_ready(key)
    assert record.local_dram is source
    assert not adapter._handoff.incomplete.is_set()
    core._publish_inventory.assert_called_once_with(
        (resident,), CacheTier.G3, removed=False
    )
    core._policy.decide_recovery.assert_not_called()
    core._local_dram._pools.retire_sources.assert_not_called()
    core._local_dram._pools.abandon_capacity_eviction.assert_called_once_with(key)
    core._release_local_dram_sources.assert_called_once_with(op.op_id)
    assert core._outstanding_operations == 0

    next_key = BlockKey(b"next")
    next_record = core._block_record(next_key)
    next_record.local_dram = SimpleNamespace(state=None)
    assert adapter.resolve_eviction(
        core._block_meta(next_key, next_record, 4096),
        CacheTier.LOCAL_G2,
        decision,
        10,
    )[1]
    next_op = submitted[1]
    finish(next_op)
    adapter.poll_main([next_op])

    publish(adapter, key)
    assert adapter.is_ready(key)
    assert adapter.is_ready(resident)
    assert record.local_dram is source
    core._publish_inventory.assert_called_with((key,), CacheTier.G3, removed=False)
    core._local_dram._pools.retire_sources.assert_not_called()
    core._release_local_dram_sources.assert_called_once_with(op.op_id)

    publish(adapter, next_key)
    assert adapter.is_ready(next_key)
    core._local_dram._pools.retire_sources.assert_called_once_with(next_op.keys)
    assert core._outstanding_operations == 0


def test_failed_spill_applies_recovery_without_waiting_for_callback(local_backend):
    adapter, agent, core, submitted = local_backend
    key = BlockKey(b"failed")
    record = core._block_record(key)
    record.local_dram = SimpleNamespace(state=None)
    assert adapter.resolve_eviction(
        core._block_meta(key, record, 4096),
        CacheTier.LOCAL_G2,
        (PlacementAction.MOVE_TO, CacheTier.G3),
        10,
    )[1]
    op = submitted[0]
    get_results = agent.get_results

    def failed_result(handle):
        result = get_results(handle)
        result["objects"][0][1]["status"] = "ERROR"
        return result

    agent.get_results = failed_result
    finish(op)
    adapter.poll_main([op])

    assert not adapter.is_ready(key)
    core._publish_inventory.assert_not_called()
    core._policy.decide_recovery.assert_called_once()
    core._local_dram._pools.retire_sources.assert_called_once_with(op.keys)
    core._release_local_dram_sources.assert_called_once_with(op.op_id)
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
    record.local_dram = SimpleNamespace(state=None)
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
    core._local_dram._pools.retire_sources.assert_not_called()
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


@pytest.mark.parametrize(
    ("mode", "effective_mode", "compatibility_digest"),
    [(None, "shared", "example-model-layout"), ("disk", "disk", "64" * 32)],
)
def test_guard_claim_derives_ordered_ssd_assignment(
    monkeypatch, mode, effective_mode, compatibility_digest
):
    from test_ssd_pooling_g3 import options

    from kvcr import api
    from kvcr.api import KVCR
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, KVCRGuardConfig
    from kvcr.guard_ssd import SSDDevice, ssd_compatibility_digest

    claim = Mock(side_effect=RuntimeError("claim reached"))
    monkeypatch.setattr(api._recovery, "claim_guarded_pool", claim)
    monkeypatch.setattr(api, "_check_g3_backend", lambda config: None)
    disks = [{"path": "/test/ssd1"}, {"path": "/test/ssd0"}]
    devices = {
        path: SSDDevice(
            bytes([i]) * 32, b"i" * 16, 65536, 4096, 4096, 256, 7, 4096, 4096
        )
        for i, path in enumerate(("/test/ssd0", "/test/ssd1"), 1)
    }
    monkeypatch.setattr("kvcr.guard_ssd.read_ssd_device", devices.__getitem__)
    backend_config = options(agent_config={"disks": disks})
    with pytest.raises(RuntimeError, match="claim reached"):
        KVCR(
            KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 4096)]),
            SimpleNamespace(key_adapter=_PrefixAdapter()),
            KVCRBackendConfigs(ssd_pooling_g3=backend_config),
            guard_config=KVCRGuardConfig(
                "/unused.sock", 3, compatibility_digest, ssd_mode=mode
            ),
        )
    claim.assert_called_once()
    guard = claim.call_args.args[1]
    assert guard.ssd_mode == effective_mode
    assert guard.ssd_assignment.group == b"pool_3"
    assert guard.ssd_assignment.namespace == backend_config.namespace.encode()
    assert guard.ssd_assignment.compatibility_digest == ssd_compatibility_digest(
        compatibility_digest
    )
    assert guard.ssd_assignment.devices == (
        devices["/test/ssd1"],
        devices["/test/ssd0"],
    )


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("group", b"pool_9", "group"),
        ("namespace", b"other", "namespace"),
        ("compatibility_digest", b"x" * 32, "compatibility digest"),
    ],
)
def test_guard_rejects_mismatched_explicit_ssd_assignment(
    monkeypatch, field, value, error
):
    import msgspec
    from test_ssd_pooling_g3 import options

    from kvcr import api
    from kvcr.api import KVCR
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, KVCRGuardConfig
    from kvcr.guard_ssd import SSDAssignment, SSDDevice, ssd_compatibility_digest

    claim = Mock()
    monkeypatch.setattr(api._recovery, "claim_guarded_pool", claim)
    backend = options(agent_config={"disks": [{"path": "/test/ssd"}]})
    digest = "example-model-layout"
    device = SSDDevice(b"d" * 32, b"i" * 16, 65536, 4096, 4096, 256, 7, 4096, 4096)
    assignment = SSDAssignment(
        b"pool_3",
        backend.namespace.encode(),
        ssd_compatibility_digest(digest),
        (device,),
    )
    assignment = msgspec.structs.replace(assignment, **{field: value})

    with pytest.raises(ValueError, match=f"SSD assignment {error} does not match"):
        KVCR(
            KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 4096)]),
            SimpleNamespace(key_adapter=_PrefixAdapter()),
            KVCRBackendConfigs(ssd_pooling_g3=backend),
            guard_config=KVCRGuardConfig(
                "/unused.sock", 3, digest, ssd_mode="shared", ssd_assignment=assignment
            ),
        )
    claim.assert_not_called()


def test_abandoned_large_request_retains_handle_until_terminal(local_backend):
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
    assert len(agent.handles[op.handle]) == len(keys)
    agent.pending = True
    now[0] = 11
    op.progress(progress, None)
    snapshot = progress._completed_backlog[1]
    assert snapshot.results is not op.results
    adapter.poll_main([snapshot])
    joined = core._complete.call_args.args[1]
    assert all(not joined[key].success for key in keys)
    assert agent.handles
    agent.pending = False
    assert op.progress(progress, None)[0]
    adapter.poll_main([op])
    core._complete.assert_called_once()


def test_submission_failure_recovers_placement_and_releases_claim(local_backend):
    adapter, _, core, submitted = local_backend
    key = BlockKey(b"x")
    record = core._block_record(key)
    record.local_dram = SimpleNamespace(state=None)
    core._progress.submit = Mock(side_effect=RuntimeError("queue full"))
    decision, pending = adapter.resolve_eviction(
        core._block_meta(key, record, 4096),
        CacheTier.LOCAL_G2,
        (PlacementAction.MOVE_TO, CacheTier.G3),
        10,
    )
    assert decision == (PlacementAction.KEEP, None) and not pending
    core._policy.decide_recovery.assert_called_once()
    core._local_dram._pools.retire_sources.assert_called_once_with((key,))
    core._release_local_dram_sources.assert_called_once_with(("g3_store", key))
    assert not adapter._active and core._outstanding_operations == 0


def test_native_lookup_is_independent_of_observations_and_transient_retry(
    local_backend,
):
    from kvcr.types import QueryStatus

    adapter, agent, core, _ = local_backend
    key, absent = BlockKey(b"ssd"), BlockKey(b"absent")
    agent.local_keys.add((adapter._config.namespace, b"737364"))
    core._g3 = adapter
    core._remote_delivery_keys = {}
    core._query_diagnostics = None
    assert adapter._residency(key) is None
    assert _KVCRCore.query(core, [key, absent]) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.MISS, None),
    ]
    agent.local_contains = lambda namespace, encoded: None
    assert _KVCRCore.query(core, [key]) == [(QueryStatus.FETCHING, CacheTier.G3)]
    assert adapter.local_contains(key) is None
    agent.local_contains = lambda namespace, encoded: False
    publish(adapter, key)
    assert _KVCRCore.query(core, [key]) == [(QueryStatus.MISS, None)]


@pytest.mark.parametrize("advertised", [False, True])
def test_spill_rechecks_native_membership_for_stale_residency(
    local_backend, advertised
):
    adapter, agent, core, submitted = local_backend
    key = BlockKey(b"stale")
    record = core._block_record(key)
    record.local_dram = SimpleNamespace(state=None)
    if advertised:
        publish(adapter, key)
        agent.local_keys.clear()
    decision = (PlacementAction.MOVE_TO, CacheTier.G3)
    result = adapter.resolve_eviction(
        core._block_meta(key, record, 4096), CacheTier.LOCAL_G2, decision, 10
    )
    assert result == ((PlacementAction.KEEP, None), True)
    assert (record.g3 is not None) == advertised
    assert len(submitted) == 1
    finish(submitted[0])
    publish(adapter, key)
    adapter.poll_main([submitted[0]])


def test_pending_store_blocks_drop_until_callback(local_backend):
    adapter, agent, core, submitted = local_backend
    key = BlockKey(b"pending-fence")
    record = core._block_record(key)
    record.local_dram = SimpleNamespace(state=None)
    decision = (PlacementAction.MOVE_TO, CacheTier.G3)
    meta = core._block_meta(key, record, 4096)
    assert adapter.resolve_eviction(meta, CacheTier.LOCAL_G2, decision, 10)[1]
    op = submitted[0]
    agent.local_keys.add((adapter._config.namespace, key.hex().encode()))
    assert adapter.resolve_eviction(meta, CacheTier.LOCAL_G2, decision, 10) == (
        (PlacementAction.KEEP, None),
        False,
    )
    finish(op)
    op.clock = lambda: op.deadline
    adapter.poll_main([op])
    assert adapter.resolve_eviction(meta, CacheTier.LOCAL_G2, decision, 10) == (
        (PlacementAction.KEEP, None),
        False,
    )
    agent.local_keys.clear()
    publish(adapter, key, "REMOVED")
    assert adapter.resolve_eviction(meta, CacheTier.LOCAL_G2, decision, 10) == (
        (PlacementAction.KEEP, None),
        False,
    )
    publish(adapter, key)
    assert adapter.resolve_eviction(meta, CacheTier.LOCAL_G2, decision, 10) == (
        (PlacementAction.DROP, None),
        False,
    )


@pytest.mark.parametrize("state_name", ["FILLING", "DISCARDING"])
def test_live_removal_during_pending_fill_excludes_the_incomplete_g2_copy(
    local_backend, state_name
):
    from kvcr.backends.local_dram_pools import _LocalDramState

    adapter, _, core, _ = local_backend
    core._policy.on_ingest = Mock()
    core._policy.on_remove = Mock()
    key = BlockKey(b"live-fill")
    publish(adapter, key)
    core._publish_inventory.reset_mock()
    core._block_record(key).local_dram = SimpleNamespace(
        state=getattr(_LocalDramState, state_name)
    )
    publish(adapter, key, "REMOVED")
    core._policy.on_remove.assert_called_once()
    assert (
        CacheTier.LOCAL_G2
        not in core._policy.on_remove.call_args.args[0].resident_tiers
    )
    core._publish_inventory.assert_called_once_with((key,), CacheTier.G3, removed=True)


@pytest.mark.parametrize("owner", ["local", "remote"])
def test_successful_read_does_not_index_native_residency(local_backend, owner):
    adapter, agent, core, submitted = local_backend
    key = BlockKey(b"recovered")
    agent.local_keys.add((adapter._config.namespace, key.hex().encode()))
    core._on_ingest = Mock()
    original_results = agent.get_results
    if owner == "remote":

        def remote_result(handle):
            result = original_results(handle)
            for _, entry in result["objects"]:
                entry["owner"] = "peer"
            return result

        agent.get_results = remote_result
    assert adapter.start_deliver(73, {key: _TransferRef("target", 0)}, 10)
    op = submitted[-1]
    finish(op)
    adapter.poll_main([op])
    assert adapter._residency(key) is None
    core._on_ingest.assert_not_called()
    core._publish_inventory.assert_not_called()


def test_removed_callback_prevents_old_success_resurrection(local_backend):
    adapter, agent, core, submitted = local_backend
    key = BlockKey(b"removed-in-flight")
    agent.local_keys.add((adapter._config.namespace, key.hex().encode()))
    assert adapter.start_deliver(74, {key: _TransferRef("target", 0)}, 10)
    op = submitted[-1]
    finish(op)
    publish(adapter, key, "REMOVED")
    # Simulate a newer native copy whose callback has not yet been delivered.
    agent.local_keys.add((adapter._config.namespace, key.hex().encode()))
    adapter.poll_main([op])
    assert adapter._residency(key) is None
    core._publish_inventory.assert_not_called()
