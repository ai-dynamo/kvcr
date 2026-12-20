# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Existing DRAM operations hand terminal misses and their hint to native G3."""

import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_ssd_pooling_g3 import pooling_module
from test_ssd_pooling_local import finish, publish
from test_ssd_pooling_local import local_backend as local_backend
from test_ssd_pooling_peers import directory

from kvcr.backends.remote_fw_dram import (
    _RemoteFWDram,
    _RequestHint,
    _TargetPullOp,
    _TargetPullState,
)
from kvcr.config import RemoteFWDramOptions, SsdPoolingG3Options
from kvcr.g3_adapters.backend import _OwnershipHint
from kvcr.g3_adapters.ssd_pooling.backend import _NativeTransferOp
from kvcr.g3_adapters.ssd_pooling.peers import _Peer
from kvcr.runtime.core import _KVCRCore, _RemoteReadContext, _StoppedRemoteRead
from kvcr.runtime.progress import _MemDescriptor, _TransferRef
from kvcr.types import BlockKey


@pytest.fixture
def remote(local_backend):
    adapter, agent, core, submitted = local_backend
    core._g3 = adapter
    core._ownership_hints = {"req": _OwnershipHint("source", frozenset((1,)))}
    core._remote_reads = {}
    core._read_hint = lambda request_id: _KVCRCore._read_hint(core, request_id)
    core._query_remote = lambda key, request_id: _KVCRCore._query_remote(
        core, key, request_id
    )
    core._hint_key_adapter = SimpleNamespace(encode_to_router=lambda key: 1)
    core._hint_opportunistic = False
    core.config.enable_telemetry = False
    core.framework_control = SimpleNamespace(endpoint="local")
    core._remote_delivery_keys = {}
    core._record_duration = Mock()
    core._record_transfer_counters = Mock()
    core._request_pin_callback = None
    core._poll_pin_results_callback = None
    core._release_pin_callback = None
    core._cancel_pin_request_callback = None
    core._nvtx_operations = {}
    core._key_adapter = core._hint_key_adapter
    core._discard_local_dram_fill = Mock()
    core._key_history_enabled = False
    core._joined_completions = {}
    core._completion_queue = []
    core._schedule_poll_callback = None
    core._complete = lambda handle, entries: _KVCRCore._complete(core, handle, entries)
    core._start_g3_read = lambda *args, **kwargs: _KVCRCore._start_g3_read(
        core, *args, **kwargs
    )
    core._descriptor_bytes = lambda refs: sum(4096 for _ in refs)
    backend = _RemoteFWDram(core, RemoteFWDramOptions())
    core._remote_fw_dram = backend
    backend._request_hints["req"] = _RequestHint("source", frozenset((1,)), None)
    clock = [0.0]
    core._clock = lambda: clock[0]
    adapter._peers.capability = directory(1).capability
    capability = directory(2).capability
    peer = _Peer(
        capability["owner"],
        capability["lifetime"],
        "2" * 32,
        capability["endpoint"],
        ready=True,
    )
    adapter._peers.current["source"] = peer
    yield adapter, agent, core, backend, submitted, clock
    assert not adapter._active


def admit(remote, keys, *, handle=7):
    _, _, _, backend, submitted, _ = remote
    blocks = {key: [_TransferRef("target", index)] for index, key in enumerate(keys)}
    backend.deliver(handle, blocks, "req", deadline=10.0)
    operation = next(
        item for item in reversed(submitted) if isinstance(item, _TargetPullOp)
    )
    assert operation.op_id == ("target", handle)
    remote[2]._remote_reads[operation.op_id] = _RemoteReadContext(
        blocks, 10.0, remote[2]._read_hint("req"), False
    )
    return operation


def dram_done(
    remote,
    operation,
    successful=(),
    *,
    state=_TargetPullState.FINISHED,
    canceled=False,
    uncertain=False,
):
    operation.success = bool(successful)
    operation.completed_keys = set(successful)
    operation.state = state
    operation.uncertain = uncertain
    items = ([_StoppedRemoteRead(operation.op_id)] if canceled else []) + [operation]
    remote[3].poll_main(_KVCRCore._finish_remote_reads(remote[2], items))


def native_done(remote, *, operation=None, statuses=None):
    adapter, agent, _, _, submitted, _ = remote
    if operation is None:
        operation = next(
            item for item in reversed(submitted) if isinstance(item, _NativeTransferOp)
        )
    original = agent.get_results

    def mixed(handle):
        result = original(handle)
        for identity, entry in result["objects"]:
            key = BlockKey(bytes.fromhex(identity[1].decode()))
            entry["status"] = (statuses or {}).get(key, "SUCCESS")
        return result

    agent.get_results = mixed
    try:
        finish(operation)
    finally:
        agent.get_results = original
    adapter.poll_main([operation])
    return operation


def test_dram_path_runs_first_then_only_terminal_misses_enter_g3(remote):
    adapter, agent, core, backend, submitted, _ = remote
    keys = tuple(BlockKey(bytes([index])) for index in range(3))
    operation = admit(remote, keys)
    assert len(agent.submitted) == 0  # Ordinary DRAM queued.
    assert not any(isinstance(item, _NativeTransferOp) for item in submitted)
    dram_done(remote, operation, keys[:1])
    assert not core._completion_queue
    native = native_done(remote, statuses={keys[2]: "NOT_FOUND"})
    assert native.keys == frozenset(keys[1:])
    assert all(
        obj["location_hints"] == [adapter.owner, directory(2).capability["owner"]]
        for batch in agent.submitted
        for obj in batch
    )
    assert len(core._completion_queue) == 1
    handle, results = core._completion_queue[0]
    assert handle == 7 and [results[key].success for key in keys] == [True, True, False]
    assert core._query_remote(keys[1], "req")
    assert keys[1] not in backend._request_hints["req"].missing_keys
    assert not core._joined_completions


def test_g3_is_not_called_when_dram_completes_every_key(remote):
    adapter, _, core, _, _, _ = remote
    key = BlockKey(b"dram")
    operation = admit(remote, [key])
    dram_done(remote, operation, [key])
    assert not adapter._active
    assert core._completion_queue[0][1][key].success


@pytest.mark.parametrize("raw", [b"", b"x" * 129])
def test_ineligible_key_does_not_disable_eligible_ssd_sibling(remote, raw):
    _, _, core, _, _, _ = remote
    good, bad = BlockKey(b"ssd"), BlockKey(raw)
    operation = admit(remote, [good, bad])
    dram_done(remote, operation)
    assert native_done(remote).keys == {good}
    assert [core._completion_queue[0][1][key].success for key in (good, bad)] == [
        True,
        False,
    ]


def test_original_deadline_and_internal_cancellation_stop_fallback(remote):
    adapter, _, core, _, _, clock = remote
    key = BlockKey(b"key")
    operation = admit(remote, [key])
    operation.deadline = (
        999.0  # Existing DRAM cleanup grace must not become new budget.
    )
    clock[0] = 10.0
    dram_done(remote, operation)
    assert not adapter._active and not core._completion_queue[0][1][key].success
    core._completion_queue.clear()
    clock[0] = 0.0
    remote[3]._request_hints["req"] = _RequestHint("source", frozenset((1,)), None)
    operation = admit(remote, [key], handle=8)
    dram_done(remote, operation, canceled=True)
    assert not adapter._active and not core._completion_queue[0][1][key].success


def test_fallback_uses_admitted_hint_after_discard_and_reuse(remote):
    adapter, _, core, backend, _, _ = remote
    key = BlockKey(b"key")
    operation = admit(remote, [key])
    snapshot = core._remote_reads[operation.op_id].hint
    backend.discard_hint("req")
    core._ownership_hints.pop("req", None)
    replacement = _RequestHint("new-source", frozenset((1,)), 5.0)
    backend._request_hints["req"] = replacement
    dram_done(remote, operation)
    native = next(iter(adapter._active.values()))
    assert native.remote_endpoint == snapshot.source == "source"
    assert backend._request_hints["req"] is replacement
    native_done(remote)
    assert backend._request_hints["req"] is replacement
    assert core._completion_queue[0][1][key].success


def test_normal_g3_load_receives_hint_and_allows_local_and_remote_owners(remote):
    adapter, agent, core, backend, _, _ = remote
    key = BlockKey(b"local-ssd")
    publish(adapter, key)
    hint = core._read_hint("req")
    assert adapter.start_deliver(7, {key: _TransferRef("target", 0)}, 10.0, hint=hint)
    native_done(remote)
    assert agent.submitted[-1][0]["location_hints"] == [
        adapter.owner,
        directory(2).capability["owner"],
    ]
    assert core._completion_queue[0][1][key].success


@pytest.mark.parametrize("hint_state", ["unresolved", "unavailable", "self"])
def test_advisory_hint_cannot_disable_known_local_g3(remote, hint_state):
    adapter, agent, core, backend, _, _ = remote
    key = BlockKey(b"local-ssd")
    publish(adapter, key)
    if hint_state == "self":
        backend._request_hints["req"] = _RequestHint("local", frozenset((1,)), None)
        core._ownership_hints["req"] = _OwnershipHint("local", frozenset((1,)))
    else:
        adapter._peers.current.clear()
        if hint_state == "unavailable":
            adapter._peers.unavailable["source"] = None
    assert adapter.start_deliver(
        7, {key: _TransferRef("target", 0)}, 10.0, hint=core._read_hint("req")
    )
    native_done(remote)
    assert "location_hints" not in agent.submitted[-1][0]
    assert core._completion_queue[0][1][key].success


def test_local_and_fallback_g3_keep_distinct_ids_and_join_once(remote):
    adapter, _, core, backend, _, _ = remote
    local, dram, ssd = (BlockKey(value) for value in (b"local", b"dram", b"ssd"))
    publish(adapter, local)
    core._joined_completions[7] = ({local, dram, ssd}, {})
    assert adapter.start_deliver(
        7, {local: _TransferRef("target", 0)}, 10.0, hint=core._read_hint("req")
    )
    local_op = next(iter(adapter._active.values()))
    operation = admit(remote, [dram, ssd])
    dram_done(remote, operation, [dram])
    assert len(adapter._active) == 2
    assert all(op.op_id[0] == "g3_deliver" for op in adapter._active.values())
    assert all(op.completion_handle == 7 for op in adapter._active.values())
    native_done(remote, operation=local_op)
    assert not core._completion_queue
    native_done(remote)
    assert len(core._completion_queue) == 1
    assert all(result.success for result in core._completion_queue[0][1].values())


def test_close_before_native_admission_releases_pinned_peer(remote):
    adapter, _, core, backend, _, _ = remote
    key = BlockKey(b"key")
    operation = admit(remote, [key])
    dram_done(remote, operation)
    native = next(iter(adapter._active.values()))
    adapter._max_inflight = 0
    assert not native.progress(None, None)[0]
    assert adapter._peers.current["source"].users == 1 and native.handle is None
    assert native.close(None)
    assert adapter._peers.current["source"].users == 0
    assert native.progress(None, None)[0]
    adapter.poll_main([native])
    assert not core._completion_queue[0][1][key].success
    assert backend.query(key, "req")


def test_fallback_preserves_fill_slots_until_native_read_is_terminal(remote):
    adapter, agent, core, _, _, _ = remote
    key = BlockKey(b"key")
    admitted = core._start_g3_read(
        7,
        {key: [_TransferRef("target", 0)]},
        {key},
        10.0,
        hint=remote[2]._read_hint("req"),
        local_fill=True,
    )
    assert admitted == {key}
    native = next(iter(adapter._active.values()))
    agent.pending = True
    assert not native.progress(None, None)[0]
    core._complete_local_dram_fill.assert_not_called()
    agent.pending = False
    native_done(remote, operation=native)
    core._complete_local_dram_fill.assert_called_once_with((key,), success=True)


def test_query_stays_hint_only_and_source_order_option_is_removed(remote):
    _, agent, _, backend, submitted, _ = remote
    before = len(submitted)
    assert backend.query(BlockKey(b"key"), "req")
    assert len(agent.submitted) == 0 and len(submitted) == before
    with pytest.raises(TypeError, match="remote_source_order"):
        SsdPoolingG3Options(
            agent_config={}, namespace="x.hex-v1", remote_source_order="g3_then_dram"
        )


def test_actual_local_dram_quarantine_retains_slot_until_terminal(monkeypatch):
    from _kvcr_test_utils import (
        FakeBytesControl,
        FakeNixlAgent,
        FakePrimaryPinning,
        _ConstantHashAdapter,
        _decode_control_message,
        _poll_until,
        _router_hint,
        _use_nixl_agent,
        _wait_until,
        _write_done_notification,
    )
    from test_ssd_pooling_g3 import AgentDouble, options

    from kvcr import KVCR, KVCRBindings
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
    from kvcr.g3_adapters.ssd_pooling import backend as ssd_pooling
    from kvcr.types import MemoryRef, RegionDescriptor

    monkeypatch.setattr(
        ssd_pooling, "import_module", lambda name: pooling_module(AgentDouble)
    )
    primary, local = (
        ctypes.create_string_buffer(4096),
        ctypes.create_string_buffer(4096),
    )
    common, pinning, control = FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl()
    common.state = "DONE"
    with _use_nixl_agent(common):
        target = KVCR(
            KVCRConfig(
                "target",
                [("", 4096)],
                nixl_listen_port=1,
                operation_timeout_ms=1000,
                abandon_timeout_ms=2000,
            ),
            KVCRBindings(
                pinning.request_pin,
                pinning.poll_pin_results,
                pinning.release_pin,
                framework_control=control,
                key_adapter=_ConstantHashAdapter(),
            ),
            KVCRBackendConfigs(
                framework_regions=[
                    RegionDescriptor(addr=ctypes.addressof(primary), size=4096)
                ],
                local_dram=LocalDramOptions([("", ctypes.addressof(local), 4096)]),
                ssd_pooling_g3=options(),
            ),
        )
    clock = [0.0]
    target._core._clock = lambda: clock[0]
    key, other = BlockKey(b"pending"), BlockKey(b"replacement")
    target.submit_hint(_router_hint("tcp://source:1"), request_id="req")
    handle = target.fetch([key], request_id="req")
    _wait_until(
        lambda: any(
            _decode_control_message(raw).get("type") == "start_write"
            for _, raw in control.sent
        )
    )
    message = next(
        _decode_control_message(raw)
        for _, raw in control.sent
        if _decode_control_message(raw).get("type") == "start_write"
    )
    fill_handle = message["op_handle"]
    clock[0] = 1.5
    completed = _poll_until(target, bool)
    assert completed[0][0] == handle and not completed[0][1][key].success
    clock[0] = 2.0
    _wait_until(
        lambda: (
            target._core._progress._in_flight_ops[("target", fill_handle)].state
            is _TargetPullState.QUARANTINED
        )
    )
    list(target.poll_completed())
    residency = target._core._block_record_map[key].local_dram
    assert residency.remote_indices is not None
    replacement = target.deposit(
        {other: [MemoryRef(end_point_name="target", element_index=0)]}
    )
    assert not _poll_until(target, bool)[0][1][other].success
    assert residency.remote_indices is not None
    common.notifs["source"] = [_write_done_notification(fill_handle)]
    _poll_until(target, lambda _: target._core._outstanding_operations == 0)
    assert target._core._block_record_map.get(key) is None
    retry = target.deposit(
        {other: [MemoryRef(end_point_name="target", element_index=0)]}
    )
    assert _poll_until(target, bool)[0][0] == retry
    assert replacement != retry
    target.close()


def test_bad_destination_does_not_disable_valid_fallback_sibling(remote):
    _, _, core, _, _, _ = remote
    first, second = BlockKey(b"valid"), BlockKey(b"invalid")
    core._address_descriptor = lambda ref: _MemDescriptor(
        "DRAM", 4096, 4096 if ref.element_index == 0 else 1, 0
    )
    operation = admit(remote, [first, second])
    dram_done(remote, operation)
    assert native_done(remote).keys == {first}
    assert [core._completion_queue[0][1][key].success for key in (first, second)] == [
        True,
        False,
    ]


def test_normal_known_local_read_preserves_ready_hint_without_forced_refresh(remote):
    adapter, _, core, backend, submitted, _ = remote
    from kvcr.g3_adapters.backend import _PeerMetadataRequest

    key = BlockKey(b"local-ssd")
    publish(adapter, key)
    assert adapter.start_deliver(
        7, {key: _TransferRef("target", 0)}, 10.0, hint=core._read_hint("req")
    )
    refresh = next(item for item in submitted if isinstance(item, _PeerMetadataRequest))
    assert refresh.endpoint == "source" and not refresh.refresh
    native_done(remote)


def test_hinted_native_not_found_withdraws_matching_stale_local_observation(remote):
    adapter, _, core, backend, _, _ = remote
    key = BlockKey(b"stale-local")
    publish(adapter, key)
    assert adapter.start_deliver(
        7, {key: _TransferRef("target", 0)}, 10.0, hint=core._read_hint("req")
    )
    native_done(remote, statuses={key: "NOT_FOUND"})
    assert not adapter.is_ready(key)
    assert not core._completion_queue[0][1][key].success
    assert core._publish_inventory.call_args.kwargs == {"removed": True}


def test_hinted_delayed_miss_cannot_withdraw_newer_stored_observation(remote):
    adapter, _, core, backend, _, _ = remote
    key = BlockKey(b"newer-local")
    publish(adapter, key)
    assert adapter.start_deliver(
        7, {key: _TransferRef("target", 0)}, 10.0, hint=core._read_hint("req")
    )
    publish(adapter, key)
    native_done(remote, statuses={key: "NOT_FOUND"})
    assert adapter.is_ready(key)
    assert not core._completion_queue[0][1][key].success
    assert all(
        not call.kwargs["removed"] for call in core._publish_inventory.call_args_list
    )


@pytest.mark.parametrize("kind", ["fill", "deliver"])
def test_normal_hinted_read_admits_remote_key_without_local_inventory(remote, kind):
    adapter, _, core, backend, _, _ = remote
    key = BlockKey(b"remote-only")
    assert not adapter.is_ready(key)
    method = adapter.start_fill if kind == "fill" else adapter.start_deliver
    assert method(71, {key: _TransferRef("target", 0)}, 10.0) == frozenset()
    assert method(
        71, {key: _TransferRef("target", 0)}, 10.0, hint=core._read_hint("req")
    ) == frozenset((key,))
    native_done(remote)
    assert not adapter.is_ready(key)
    assert key not in core._block_record_map
    core._publish_inventory.assert_not_called()
    publish(adapter, key)
    assert adapter.is_ready(key)
    core._publish_inventory.assert_called_once()
    publish(adapter, key, "REMOVED")
    assert not adapter.is_ready(key)


@pytest.mark.parametrize("kind", ["fill", "deliver"])
def test_normal_reads_report_per_key_admission_and_refusal(remote, kind):
    adapter, _, core, backend, _, clock = remote
    good, empty, oversized, bad_layout = (
        BlockKey(value) for value in (b"good", b"", b"x" * 129, b"bad-layout")
    )
    descriptor = core._address_descriptor
    core._address_descriptor = lambda ref: (
        _MemDescriptor("DRAM", 4096, 2048, 0)
        if ref.element_index == 3
        else descriptor(ref)
    )
    blocks = {
        key: _TransferRef("target", i)
        for i, key in enumerate((good, empty, oversized, bad_layout))
    }
    method = adapter.start_fill if kind == "fill" else adapter.start_deliver
    hint = core._read_hint("req")
    assert method(71, blocks, 10.0, hint=hint) == frozenset((good,))
    native_done(remote)
    clock[0] = 10.0
    assert method(72, blocks, 10.0, hint=hint) == frozenset()
    clock[0] = 0.0
    adapter._closing = True
    assert method(72, blocks, 10.0, hint=hint) == frozenset()
    adapter._closing = False


def test_uncertain_native_snapshot_completes_public_handle_once(remote):
    adapter, agent, core, backend, _, clock = remote
    key = BlockKey(b"delayed")
    assert adapter.start_deliver(
        7100,
        {key: _TransferRef("target", 0)},
        10.0,
        hint=core._read_hint("req"),
    ) == frozenset((key,))
    op = next(iter(adapter._active.values()))
    assert op.op_id[1] != op.completion_handle == 7100
    backlog = SimpleNamespace(_completed_backlog=[])
    agent.pending = True
    assert not op.progress(backlog, None)[0]
    clock[0] = op.abandon_deadline
    assert not op.progress(backlog, None)[0]
    snapshot = next(
        item
        for item in backlog._completed_backlog
        if isinstance(item, _NativeTransferOp)
    )
    assert snapshot.completion_handle == 7100 and snapshot.completion_snapshot
    adapter.poll_main([snapshot])
    assert core._completion_queue[0][0] == 7100
    assert not core._completion_queue[0][1][key].success
    assert op.op_id in adapter._active
    agent.pending = False
    assert op.progress(backlog, None)[0]
    adapter.poll_main([op])
    assert len(core._completion_queue) == 1


def test_mixed_normal_read_unresolved_hint_does_not_delay_known_local_key(remote):
    adapter, agent, core, backend, _, clock = remote
    local, unknown = BlockKey(b"local"), BlockKey(b"unknown")
    publish(adapter, local)
    adapter._peers.current.clear()
    adapter._peers.begin("source")
    core._joined_completions[7100] = ({local, unknown}, {})
    assert adapter.start_deliver(
        7100,
        {local: _TransferRef("target", 0), unknown: _TransferRef("target", 1)},
        10.0,
        hint=core._read_hint("req"),
    ) == frozenset((local, unknown))
    local_op = next(op for op in adapter._active.values() if local in op.keys)
    remote_op = next(op for op in adapter._active.values() if unknown in op.keys)
    assert local_op.op_id != remote_op.op_id
    assert not remote_op.progress(None, None)[0]
    native_done(remote, operation=local_op)
    assert core._joined_completions[7100][1][local].success
    assert not core._completion_queue
    assert "location_hints" not in agent.submitted[-1][0]
    clock[0] = 10.0
    native_done(remote, operation=remote_op)
    assert core._completion_queue[0][0] == 7100
    results = core._completion_queue[0][1]
    assert results[local].success and not results[unknown].success


@pytest.mark.parametrize("stopping", ["none", "nonterminal", "merged", "shutdown"])
def test_core_progress_classifies_original_dram_notifications(remote, stopping):
    adapter, _, core, backend, _, _ = remote
    key = BlockKey(b"ssd")
    operation = admit(remote, [key])
    operation.state = _TargetPullState.WAITING_WRITE_DONE
    core._control_dispatcher = None
    core._g3_control = None
    core._stopped_read_ids = set()
    core._read_progress_events = []
    # The original DRAM decoder sets cancelled=True for every failed terminal
    # result too. That ordinary miss must still reach native G3.
    event = {
        "success": stopping == "merged",
        "cancelled": True,
        "terminal": stopping != "nonterminal",
    }
    backend.poll_progress = Mock(return_value=({operation.op_id: event}, True))
    backend._dangling_ops.probe = Mock(return_value=False)
    progress = SimpleNamespace(
        _in_flight_ops={operation.op_id: operation},
        _stop_requested=stopping == "shutdown",
    )
    events, _ = _KVCRCore._poll_progress(core, progress, [])
    terminal, _ = operation.progress(progress, events[operation.op_id])
    messages = _KVCRCore._flush_progress(core)
    if stopping == "nonterminal":
        assert not terminal and operation.state is _TargetPullState.WAITING_TERMINAL
        backend.poll_main(_KVCRCore._finish_remote_reads(core, messages))
        assert not core._remote_reads and not adapter._active
        terminal, _ = operation.progress(progress, {"success": False, "terminal": True})
        assert terminal
        messages = []
    else:
        assert terminal
    backend.poll_main(_KVCRCore._finish_remote_reads(core, [*messages, operation]))
    if stopping == "none":
        assert adapter._active
        native_done(remote)
        assert core._completion_queue[0][1][key].success
    else:
        assert not adapter._active
        assert not core._completion_queue[0][1][key].success
    assert not core._remote_reads


def test_g3_advisory_survives_original_dram_hint_failure(remote):
    _, _, core, backend, _, _ = remote
    key = BlockKey(b"remote-ssd")
    backend._fail_request_hint("req")
    assert not backend.query(key, "req")
    assert core._query_remote(key, "req")
    core._ownership_hints.pop("req")
    assert not core._query_remote(key, "req")


def test_independent_g3_hint_preserves_original_single_source_recovery(remote):
    from _kvcr_test_utils import _router_hint

    from kvcr.hints.dispatcher import HintDispatcher

    _, _, core, backend, _, _ = remote
    core._independent_hint_handler = Mock()
    core._hints_dispatcher = HintDispatcher(core)
    core._progress.raise_if_failed = Mock()
    core._record_g3_hint = lambda *args: _KVCRCore._record_g3_hint(core, *args)
    for source, expected_failed in (
        ("source", False),
        ("other", True),
        ("source", False),
    ):
        _KVCRCore.submit_hint(core, _router_hint(source), "req")
        own = core._read_hint("req")
        original = backend._request_hints["req"]
        assert own.source == original.source == "source"
        assert own.failed == original.failed == expected_failed
    backend._fail_request_hint("req")
    assert not core._read_hint("req").failed


def test_unobserved_local_and_transient_reads_preserve_peer_routing(remote):
    adapter, agent, core, _, _, clock = remote
    local, transient = BlockKey(b"unobserved"), BlockKey(b"transient")
    adapter._peers.current.clear()
    adapter._peers.begin("source")
    agent.local_contains = lambda namespace, key: (
        True if key == b"756e6f62736572766564" else None
    )
    core._joined_completions[7200] = ({local, transient}, {})
    assert adapter.start_deliver(
        7200,
        {local: _TransferRef("target", 0), transient: _TransferRef("target", 1)},
        10.0,
        hint=core._read_hint("req"),
    ) == frozenset((local, transient))
    local_op = next(op for op in adapter._active.values() if local in op.keys)
    transient_op = next(op for op in adapter._active.values() if transient in op.keys)
    assert adapter._residency(local) is None and local_op.known_local
    assert not transient_op.known_local
    assert not transient_op.progress(None, None)[0]
    native_done(remote, operation=local_op)
    assert core._joined_completions[7200][1][local].success
    clock[0] = 10.0
    native_done(remote, operation=transient_op)
    assert len(core._completion_queue) == 1
    assert not core._completion_queue[0][1][transient].success


def preferred_read(remote, keys, *, handle=7):
    adapter, _, core, _, _, _ = remote
    core._ownership_hints["req"] = _OwnershipHint(
        "source", frozenset((1,)), source_tier="ssd"
    )
    core._preferred_ssd_hint = lambda request_id: _KVCRCore._preferred_ssd_hint(
        core, request_id
    )
    core._ssd_advertises = lambda hint, key: _KVCRCore._ssd_advertises(core, hint, key)
    core._start_preferred_ssd_read = lambda *a, **kw: (
        _KVCRCore._start_preferred_ssd_read(core, *a, **kw)
    )
    blocks = {key: [_TransferRef("target", index)] for index, key in enumerate(keys)}
    _KVCRCore._start_remote_read(core, handle, blocks, "req", 10.0, local_fill=False)
    return blocks


def test_preferred_ssd_partial_miss_retries_dram_with_distinct_handle(remote):
    _, _, core, backend, submitted, _ = remote
    hit, miss = BlockKey(b"hit"), BlockKey(b"miss")
    preferred_read(remote, [hit, miss])
    assert not any(isinstance(op, _TargetPullOp) for op in submitted)
    native_done(remote, statuses={miss: "NOT_FOUND"})
    retry = next(op for op in submitted if isinstance(op, _TargetPullOp))
    assert retry.keys == {miss}
    assert retry.op_id != ("target", 7)
    assert retry.completion_handle == 7 and retry.deadline == 10.0
    assert not core._completion_queue
    dram_done(remote, retry, [miss])
    assert len(core._completion_queue) == 1
    handle, results = core._completion_queue[0]
    assert handle == 7 and results[hit].success and results[miss].success
    assert not core._joined_completions


@pytest.mark.parametrize("change", ["discard", "replace", "deadline"])
def test_preferred_ssd_miss_does_not_retry_stale_advice(remote, change):
    _, _, core, _, submitted, clock = remote
    key = BlockKey(b"stale")
    preferred_read(remote, [key])
    if change == "discard":
        core._ownership_hints.pop("req")
    elif change == "replace":
        core._ownership_hints["req"] = _OwnershipHint(
            "other", frozenset((1,)), source_tier="ssd"
        )
    else:
        clock[0] = 10.0
    native_done(remote, statuses={key: "NOT_FOUND"})
    assert not any(isinstance(op, _TargetPullOp) for op in submitted)
    assert len(core._completion_queue) == 1
    assert not core._completion_queue[0][1][key].success


def test_preferred_ssd_uncertain_snapshot_never_retries(remote):
    adapter, agent, core, _, submitted, clock = remote
    key = BlockKey(b"uncertain")
    preferred_read(remote, [key])
    op = next(op for op in submitted if isinstance(op, _NativeTransferOp))
    backlog = SimpleNamespace(_completed_backlog=[])
    agent.pending = True
    assert not op.progress(backlog, None)[0]
    clock[0] = op.abandon_deadline
    assert not op.progress(backlog, None)[0]
    snapshot = next(
        item
        for item in backlog._completed_backlog
        if isinstance(item, _NativeTransferOp)
    )
    adapter.poll_main([snapshot])
    assert len(core._completion_queue) == 1
    agent.pending = False
    assert op.progress(backlog, None)[0]
    adapter.poll_main([op])
    assert not any(isinstance(item, _TargetPullOp) for item in submitted)
    assert len(core._completion_queue) == 1


def test_only_advertised_keys_take_preferred_ssd_path(remote):
    _, _, core, _, submitted, _ = remote
    preferred, other = BlockKey(b"preferred"), BlockKey(b"outside")
    core._hint_key_adapter = SimpleNamespace(
        encode_to_router=lambda key: 1 if key == preferred else 2
    )
    preferred_read(remote, [preferred, other])
    native = next(op for op in submitted if isinstance(op, _NativeTransferOp))
    dram = next(op for op in submitted if isinstance(op, _TargetPullOp))
    assert native.keys == {preferred}
    assert dram.keys == {other}
    native_done(remote, operation=native)
    assert not core._completion_queue
    dram_done(remote, dram, [other])
    assert len(core._completion_queue) == 1
    assert all(result.success for result in core._completion_queue[0][1].values())


def test_preferred_fill_deadline_reports_failure_before_native_retires(remote):
    adapter, agent, core, _, submitted, clock = remote
    key = BlockKey(b"stalled-fill")
    hint = _OwnershipHint("source", frozenset((1,)), source_tier="ssd")
    core._ownership_hints["req"] = hint
    core._start_preferred_ssd_read = lambda *a, **kw: (
        _KVCRCore._start_preferred_ssd_read(core, *a, **kw)
    )
    _KVCRCore._start_preferred_ssd_read(
        core,
        adapter,
        7,
        {key: [_TransferRef("target", 0)]},
        "req",
        10.0,
        hint=hint,
        local_fill=True,
    )
    op = next(item for item in submitted if isinstance(item, _NativeTransferOp))
    backlog = SimpleNamespace(_completed_backlog=[])
    agent.pending = True
    assert not op.progress(backlog, None)[0]
    clock[0] = 10.0
    assert not op.progress(backlog, None)[0]
    adapter.poll_main(backlog._completed_backlog)
    core._discard_local_dram_fill.assert_called_once()
    assert op.op_id in adapter._active
    core._complete_local_dram_fill.assert_not_called()
    agent.pending = False
    assert op.progress(backlog, None)[0]
    adapter.poll_main([op])
    core._complete_local_dram_fill.assert_called_once()
    assert not any(isinstance(item, _TargetPullOp) for item in submitted)


def test_local_only_mosaic_keeps_peer_dram_first(remote):
    adapter, _, core, _, submitted, _ = remote
    adapter._peers.capability = None
    key = BlockKey(b"local-only")
    preferred_read(remote, [key])
    assert not any(isinstance(item, _NativeTransferOp) for item in submitted)
    op = next(item for item in submitted if isinstance(item, _TargetPullOp))
    dram_done(remote, op, [key])
    assert core._completion_queue[0][1][key].success


def test_preferred_retry_success_at_deadline_fails(remote):
    _, _, core, _, submitted, clock = remote
    key = BlockKey(b"deadline")
    preferred_read(remote, [key])
    native_done(remote, statuses={key: "NOT_FOUND"})
    op = next(item for item in submitted if isinstance(item, _TargetPullOp))
    op.state = _TargetPullState.WAITING_WRITE_DONE
    clock[0] = op.deadline
    done, _ = op.progress(None, {"success": True, "terminal": True})
    assert done and not op.success and not op.completed_keys
    dram_done(remote, op)
    assert not core._completion_queue[0][1][key].success


def test_identical_ssd_advice_refresh_preserves_retry(remote):
    _, _, core, _, submitted, _ = remote
    key = BlockKey(b"refreshed")
    preferred_read(remote, [key])
    original = core._ownership_hints["req"]
    _KVCRCore._record_g3_hint(core, "source", frozenset((1,)), "req", "ssd")
    assert core._ownership_hints["req"] is original
    native_done(remote, statuses={key: "NOT_FOUND"})
    retry = next(item for item in submitted if isinstance(item, _TargetPullOp))
    dram_done(remote, retry, [key])
    assert core._completion_queue[0][1][key].success
