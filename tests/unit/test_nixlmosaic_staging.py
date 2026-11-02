# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Controlled stage completion proves scratch ownership and per-key joining."""

import pytest
from test_nixlmosaic_g3 import backend, options
from test_nixlmosaic_local import local_backend as local_backend
from test_nixlmosaic_local import publish

from kvcr.g3_adapters.nixlmosaic.backend import _StagedDeliveryOp
from kvcr.g3_adapters.nixlmosaic.staging import _StagingPool
from kvcr.progress import _MemDescriptor, _TransferRef
from kvcr.types import BlockKey, OpEntryStatus, TransferError


class CopyProgress:
    def __init__(self):
        self.nixl_agent_name = "target"
        self._completed_backlog = []
        self.copies = {}
        self.submitted = []
        self.pending = True
        self.success = True
        self.accepted = True

    def submit_transfer(self, operation, destination, source, **kwargs):
        assert operation == "READ"
        assert destination[0].mem_type == "VRAM"
        assert source[0].mem_type == "DRAM"
        handle = len(self.submitted) + 1
        self.submitted.append((destination[0], source[0]))
        self.copies[handle] = source[0]
        return handle, self.accepted

    def poll_transfer(self, handle, *, require_completion=False):
        assert require_completion
        assert handle in self.copies
        if self.pending:
            return None
        del self.copies[handle]
        return self.success, None


@pytest.fixture
def staged(local_backend):
    adapter, agent, core, submitted = local_backend
    adapter._max_inflight = 2
    clock = [0.0]
    core._clock = lambda: clock[0]
    core._address_descriptor = lambda ref: _MemDescriptor(
        "VRAM" if ref.framework else "DRAM", 1048576 + ref.element_index * 4096, 4096, 0
    )
    copy = CopyProgress()
    yield adapter, agent, core, submitted, copy, clock
    assert not copy.copies
    assert adapter._staging.leased == 0


def start(staged, count=1, *, cpu=False, deadline=10.0):
    adapter, _, _, submitted, _, _ = staged
    keys = tuple(BlockKey(bytes([index])) for index in range(count))
    for key in keys:
        if not adapter.is_ready(key):
            publish(adapter, key)
    refs = {
        key: _TransferRef("target", index, framework=not (cpu and index == 0))
        for index, key in enumerate(keys)
    }
    assert adapter.start_deliver(7 + len(submitted), refs, deadline)
    return submitted[-1], keys


def advance(op, copy, limit=30):
    for _ in range(limit):
        if op.progress(copy, None)[0]:
            return
    raise AssertionError("staged operation did not finish")


def test_pool_pads_physical_extent_and_preserves_logical_length():
    pool = _StagingPool(4103, 2)
    try:
        slots = [pool.acquire(), pool.acquire()]
        assert pool.acquire() is None
        first, second = [pool.descriptor(slot) for slot in slots]
        assert first.addr % 4096 == second.addr % 4096 == 0
        assert second.addr - first.addr == pool.stride == 8192
        assert first.size == second.size == 4103
        assert pool.size == 16384
        with pytest.raises(RuntimeError, match="leased"):
            pool.close()
        for slot in slots:
            pool.release(slot)
    finally:
        pool.close()


def test_read_then_copy_success_only_after_copy_terminal(staged):
    adapter, agent, core, _, copy, _ = staged
    op, keys = start(staged)
    assert isinstance(op, _StagedDeliveryOp)
    agent.pending = True
    assert not op.progress(copy, None)[0]
    assert adapter._staging.leased == 1
    assert not copy.submitted
    assert not op.progress(copy, None)[0]
    agent.pending = False
    assert not op.progress(copy, None)[0]
    assert len(copy.submitted) == 1
    assert adapter._staging.leased == 1
    core._complete.assert_not_called()
    assert not op.progress(copy, None)[0]
    copy.pending = False
    advance(op, copy)
    adapter.poll_main([op])
    assert core._complete.call_args.args[1][keys[0]].status is OpEntryStatus.SUCCESS
    assert adapter._staging.leased == 0
    core._complete_local_dram_fill.assert_not_called()
    core._publish_inventory.assert_called_once()  # Only the SSD observation.


def test_failed_ssd_read_never_starts_gpu_copy(staged):
    adapter, agent, core, _, copy, _ = staged
    op, keys = start(staged)
    original = agent.get_results

    def miss(handle):
        result = original(handle)
        result["status"] = "NOT_FOUND"
        for _, item in result["objects"]:
            item["status"] = "NOT_FOUND"
        return result

    agent.get_results = miss
    agent.poll = lambda handle: "NOT_FOUND"
    advance(op, copy)
    assert not copy.submitted
    adapter.poll_main([op])
    assert core._complete.call_args.args[1][keys[0]].status is OpEntryStatus.FAILED
    assert not adapter.is_ready(keys[0])


@pytest.mark.parametrize("accepted", [True, False])
def test_gpu_failure_does_not_report_success(staged, accepted):
    adapter, _, core, _, copy, _ = staged
    op, keys = start(staged)
    copy.accepted = accepted
    copy.success = False
    copy.pending = False
    advance(op, copy)
    adapter.poll_main([op])
    assert core._complete.call_args.args[1][keys[0]].status is OpEntryStatus.FAILED
    assert adapter.is_ready(keys[0])


def test_two_slots_bound_five_concurrent_requests(staged):
    adapter, agent, core, _, copy, _ = staged
    operations = [start(staged)[0] for _ in range(5)]
    agent.pending = True
    for op in operations:
        assert not op.progress(copy, None)[0]
    assert adapter._staging.leased == len(agent.handles) == 2
    assert not copy.submitted
    agent.pending = False
    for op in operations:
        op.progress(copy, None)
    assert adapter._staging.leased == len(copy.copies) == 2
    assert not agent.handles
    copy.pending = False
    for op in operations:
        advance(op, copy)
        adapter.poll_main([op])
        assert adapter._staging.leased <= 2
    assert len(copy.submitted) == core._complete.call_count == 5


def test_waiting_request_keeps_original_deadline(staged):
    adapter, agent, core, _, copy, clock = staged
    operations = [start(staged, deadline=1.0)[0] for _ in range(5)]
    agent.pending = True
    for op in operations:
        op.progress(copy, None)
    clock[0] = 1.0
    for op in operations[2:]:
        assert op.progress(copy, None)[0]
        adapter.poll_main([op])
    assert adapter._staging.leased == len(agent.handles) == 2
    assert len(agent.submitted) == 3  # Replay plus two accepted reads.
    agent.pending = False
    for op in operations[:2]:
        advance(op, copy)
        adapter.poll_main([op])
    assert not copy.submitted
    assert all(
        call.args[1][BlockKey(b"\x00")].status is OpEntryStatus.FAILED
        for call in core._complete.call_args_list
    )


@pytest.mark.parametrize("stage", ["read", "copy"])
def test_deadline_and_close_retain_slot_until_accepted_access_stops(staged, stage):
    adapter, agent, core, _, copy, clock = staged
    op, keys = start(staged, deadline=1.0)
    agent.pending = stage == "read"
    op.progress(copy, None)
    if stage == "copy":
        op.progress(copy, None)
        assert copy.copies
    clock[0] = 2.0
    assert not op.close(copy)
    assert not op.progress(copy, None)[0]
    assert adapter._staging.leased == 1
    reports = [
        item for item in copy._completed_backlog if isinstance(item, TransferError)
    ]
    assert [item.state for item in reports] == ["uncertain"]
    snapshot = next(
        item for item in copy._completed_backlog if isinstance(item, _StagedDeliveryOp)
    )
    adapter.poll_main([snapshot])
    assert op.op_id in adapter._active
    assert core._complete.call_args.args[1][keys[0]].status is OpEntryStatus.FAILED
    agent.pending = False
    copy.pending = False
    advance(op, copy)
    adapter.poll_main([op])
    assert adapter._staging.leased == 0
    assert core._complete.call_count == 1
    reports = [
        item for item in copy._completed_backlog if isinstance(item, TransferError)
    ]
    assert [item.state for item in reports] == ["uncertain", "quiesced"]
    if stage == "read":
        assert not copy.submitted


def test_mixed_cpu_gpu_destinations_join_without_staging_cpu(staged):
    adapter, agent, core, _, copy, _ = staged
    op, keys = start(staged, 3, cpu=True)
    copy.pending = False
    advance(op, copy)
    adapter.poll_main([op])
    assert len(copy.submitted) == 2
    results = core._complete.call_args.args[1]
    assert set(results) == set(keys)
    assert all(item.status is OpEntryStatus.SUCCESS for item in results.values())
    assert core._complete.call_count == 1
    destinations = [obj["buffer"][0] for batch in agent.submitted for obj in batch]
    assert 1048576 in destinations
    assert 1052672 not in destinations and 1056768 not in destinations
    core._local_dram.retire_sources.assert_not_called()
    core._complete_local_dram_fill.assert_not_called()


def test_mixed_cpu_gpu_partial_results_keep_successful_sibling(staged):
    adapter, agent, core, _, copy, _ = staged
    op, keys = start(staged, 3, cpu=True)
    original = agent.get_results

    def mixed(handle):
        result = original(handle)
        for identity, item in result["objects"]:
            if identity[1] != keys[1].hex().encode():
                item["status"] = "NOT_FOUND"
        return result

    agent.get_results = mixed
    copy.pending = False
    advance(op, copy)
    adapter.poll_main([op])
    results = core._complete.call_args.args[1]
    assert [results[key].status for key in keys] == [
        OpEntryStatus.FAILED,
        OpEntryStatus.SUCCESS,
        OpEntryStatus.FAILED,
    ]
    assert len(copy.submitted) == 1
    assert core._complete.call_count == 1


@pytest.mark.parametrize("prepare", [False, True])
def test_private_registration_owned_by_both_agents_but_not_catalogs(
    monkeypatch, prepare
):
    from _kvcr_test_utils import FakeNixlAgent

    from kvcr.g3_adapters.nixlmosaic import backend as mosaic
    from kvcr.progress import _KVCRProgress

    adapter, _ = backend(monkeypatch)
    adapter.close_progress()
    adapter.close_main()
    adapter = mosaic._create_backend(adapter._kvcr, options(), 4096)
    native = FakeNixlAgent()
    progress = _KVCRProgress(
        adapter.initialize_progress,
        lambda p, items: ({}, False),
        lambda: [],
        adapter.close_progress,
    )
    progress._nixl_agent = native
    adapter._kvcr._progress = progress
    if prepare:
        progress.prepare()
    progress.start(startup_pump=adapter.pump_startup)
    assert len(progress._memory_registrations) == 1
    assert adapter.agent.register_calls == 1
    assert progress._memory_regions == ({}, {})
    assert not progress._catalogs
    assert adapter._staging._mapping is not None
    progress.close()
    assert progress.is_quiescent() and adapter.is_quiescent()
    assert adapter._staging._mapping is not None
    adapter.close_main()
    assert adapter._staging._mapping is None


def test_failed_common_deregistration_keeps_staging_mapping(monkeypatch):
    from _kvcr_test_utils import FakeNixlAgent

    from kvcr.g3_adapters.nixlmosaic import backend as mosaic
    from kvcr.progress import _KVCRProgress

    adapter, _ = backend(monkeypatch)
    adapter.close_progress()
    adapter.close_main()
    adapter = mosaic._create_backend(adapter._kvcr, options(), 4096)
    native = FakeNixlAgent()
    original = native.deregister_memory
    native.deregister_memory = lambda registration: False
    progress = _KVCRProgress(
        adapter.initialize_progress,
        lambda p, items: ({}, False),
        lambda: [],
        adapter.close_progress,
    )
    progress._nixl_agent = native
    adapter._kvcr._progress = progress
    progress.start(startup_pump=adapter.pump_startup)
    with pytest.raises(RuntimeError, match="registrations did not close"):
        progress.close()
    assert adapter.is_quiescent()
    assert not progress.is_quiescent()
    with pytest.raises(RuntimeError, match="still owned by KVCR NIXL"):
        adapter.close_main()
    assert adapter._staging._mapping is not None
    native.deregister_memory = original
    progress.close()
    assert progress.is_quiescent()
    adapter.close_main()
    assert adapter._staging._mapping is None


@pytest.mark.parametrize("cleanup_owner", ["native", "common"])
def test_failed_private_registration_retains_mapping(monkeypatch, cleanup_owner):
    from types import SimpleNamespace

    from _kvcr_test_utils import FakeNixlAgent
    from test_nixlmosaic_g3 import AgentDouble

    from kvcr.g3_adapters.nixlmosaic import backend as mosaic
    from kvcr.progress import _KVCRProgress

    adapter, _ = backend(monkeypatch)
    adapter.close_progress()
    adapter.close_main()
    created = []

    def create(config):
        native = AgentDouble(config)
        native.fail_close = cleanup_owner == "native"
        created.append(native)
        return native

    monkeypatch.setattr(
        mosaic, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    adapter = mosaic._create_backend(adapter._kvcr, options(), 4096)
    common = FakeNixlAgent()

    def fail_registration(*args, **kwargs):
        raise RuntimeError("private registration failed")

    common.register_memory = fail_registration
    original_deregister = common.deregister_memory
    if cleanup_owner == "common":
        common.deregister_memory = lambda registration: False
    progress = _KVCRProgress(
        adapter.initialize_progress,
        lambda p, items: ({}, False),
        lambda: [],
        adapter.close_progress,
    )
    progress._nixl_agent = common
    adapter._kvcr._progress = progress
    with pytest.raises(RuntimeError, match="startup/registration failed"):
        progress.start(startup_pump=adapter.pump_startup)
    with pytest.raises(RuntimeError):
        progress.close()
    assert not (adapter.is_quiescent() and progress.is_quiescent())
    assert adapter._staging._mapping is not None
    assert adapter._staging.leased == 0
    with pytest.raises(RuntimeError, match="still owned by"):
        adapter.close_main()
    created[0].fail_close = False
    common.deregister_memory = original_deregister
    with pytest.raises(RuntimeError, match="startup/registration failed"):
        progress.close()
    assert adapter.is_quiescent() and progress.is_quiescent()
    adapter.close_main()
    assert adapter._staging._mapping is None
