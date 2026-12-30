# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import ctypes
import logging
import os
from unittest.mock import Mock, patch

import msgspec
import pytest
from _kvcr_test_utils import (
    _OPEN_KVCRS,
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    FakeTelemetryStats,
    _buffer_region,
    _ConstantHashAdapter,
    _decode_control_message,
    _has_outstanding_operations,
    _invalidate,
    _mem_descriptor,
    _new_kvcr,
    _op_entries,
    _poll_until,
    _recovered_record,
    _router_hint,
    _start_write_message,
    _wait_until,
    _write_done_notification,
)

from kvcr import (
    DURATION_METRIC,
    STATE_METRIC,
    TRANSFER_BLOCKS_METRIC,
    TRANSFER_BYTES_METRIC,
)
from kvcr.backends.local_disk import _G3, _G3Residency
from kvcr.backends.local_dram_pools import _LocalDramState
from kvcr.backends.remote_ops import _FetchGroup, _KeysToFetch
from kvcr.config import (
    G3Options,
    KVCRConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
)
from kvcr.policy import FIFOPolicy, G3FIFOPolicy, G3LRUPolicy
from kvcr.runtime.core import _BlockRecord
from kvcr.service.recovery_journal import install_recovery_records
from kvcr.types import (
    BlockKey,
    CacheTier,
    InventoryEvent,
    OpEntryStatus,
    PlacementAction,
    QueryStatus,
    RegionDescriptor,
)


class _FakeG3Agent(FakeNixlAgent):
    def __init__(self, *, fail_file_writes: bool = False):
        super().__init__()
        self.state = "DONE"
        self.backends = {}
        self._xfer_backends = {}
        self._file_data = {}
        self._fail_file_writes = fail_file_writes

    def get_plugin_list(self):
        return ["MOCK"]

    def create_backend(self, backend, options):
        self.backends[backend] = dict(options)

    def get_backend_params(self, backend):
        return self.backends[backend]

    def register_memory(self, descs, mem_type="DRAM", backends=None):
        if mem_type == "DRAM" and "MOCK" not in self.backends:
            raise RuntimeError("G3 backend must exist before DRAM registration")
        self.registrations.append((list(descs), mem_type))
        return len(self.registrations)

    def deregister_memory(self, handle, backends=None):
        self.deregistered.append(handle)

    def initialize_xfer(
        self,
        op,
        local_descs,
        remote_descs,
        remote_agent,
        notif_msg=b"",
        backends=None,
    ):
        handle = super().initialize_xfer(
            op,
            local_descs,
            remote_descs,
            remote_agent,
            notif_msg,
            backends,
        )
        self._xfer_backends[handle] = tuple(backends or ())
        return handle

    def transfer(self, handle):
        backend = self._xfer_backends[handle]
        if backend != ("MOCK",):
            return super().transfer(handle)
        self.transfers.append(handle)
        operation = self.xfers[handle - 1][0]
        if self._fail_file_writes and operation == "WRITE":
            return "ERR"
        _, local_descs, local_indices, remote_descs, _, _ = self.xfers[handle - 1]
        for index in local_indices:
            local_addr, local_size, _ = local_descs[index]
            file_offset, file_size, file_fd = remote_descs[index]
            size = min(local_size, file_size)
            file_key = (file_fd, file_offset)
            if operation == "WRITE":
                self._file_data[file_key] = ctypes.string_at(local_addr, size)
            else:
                ctypes.memmove(local_addr, self._file_data[file_key], size)
        return self.state


class _MoveLocalToG3Policy(FIFOPolicy):
    def __init__(self):
        self.move = True
        self.keep_g3 = False
        self.failures = []

    def decide_eviction(self, meta, source):
        if self.keep_g3 and source is CacheTier.G3:
            return (PlacementAction.KEEP, None)
        if self.move and source is CacheTier.LOCAL_G2:
            return (PlacementAction.MOVE_TO, CacheTier.G3)
        return super().decide_eviction(meta, source)

    def decide_recovery(self, meta, failure):
        self.failures.append((meta, failure))
        return super().decide_recovery(meta, failure)


class _RecordingG3LRUPolicy(G3LRUPolicy):
    def __init__(self):
        self.scored = []

    def eviction_score(self, meta, source):
        self.scored.append((meta, source))
        return super().eviction_score(meta, source)


class _RequiresG3Policy(FIFOPolicy):
    required_tiers = frozenset({CacheTier.G3})


def _new_g3_kvcr(
    tmp_path,
    local,
    *,
    agent=None,
    policy=None,
    slot_count=1,
    g3_slot_count=2,
    g3_capacity_bytes_per_file=None,
    control=None,
    telemetry=False,
    key_adapter=None,
    remote_options=None,
    inventory_sink=None,
    g3_paths=None,
    framework_regions=None,
    on_resilience_event=None,
):
    page_size = os.sysconf("SC_PAGE_SIZE")
    return _new_kvcr(
        agent or _FakeG3Agent(),
        FakePrimaryPinning(),
        control or FakeBytesControl(),
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", len(local) // slot_count)],
            enable_telemetry=telemetry,
        ),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        g3=G3Options(
            paths=((tmp_path / "g3.data",) if g3_paths is None else tuple(g3_paths)),
            capacity_bytes_per_file=(
                page_size * g3_slot_count
                if g3_capacity_bytes_per_file is None
                else g3_capacity_bytes_per_file
            ),
            backend="MOCK",
            backend_options={"threads": "2"},
        ),
        policy=policy,
        inventory_sink=inventory_sink,
        key_adapter=key_adapter,
        remote_options=remote_options,
        framework_regions=framework_regions,
        on_resilience_event=on_resilience_event,
    )


def _deposit(kvcr, key, index):
    handle = kvcr.deposit({key: [_mem_descriptor(index)]})
    return dict(_poll_until(kvcr, bool))[handle][key]


def _multi_pool_g3(
    tmp_path,
    *,
    layout=("full", "swa:a", "swa:b"),
    disk_units=8,
    agent=None,
    policy=None,
    file_count=1,
    deposits=2,
    **config_options,
):
    page = os.sysconf("SC_PAGE_SIZE")
    primary = {name: ctypes.create_string_buffer(6 * page) for name in ("full", "swa")}
    local = {name: ctypes.create_string_buffer(2 * page) for name in primary}
    primary["full"].raw = b"f" * page + b"g" * page + b"F" * page + b"G" * page
    primary["swa"].raw = b"a" * page + b"b" * page + b"A" * page + b"B" * page
    kvcr = _new_kvcr(
        agent or _FakeG3Agent(),
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("full", 2 * page), ("swa", page)],
            **config_options,
        ),
        policy=policy,
        framework_regions=[
            _buffer_region(primary["full"], 2 * page, "full"),
            _buffer_region(
                primary["swa"], page, "swa:*" if ":" in layout[1] else "swa"
            ),
        ],
        local_dram=LocalDramOptions(
            [(name, ctypes.addressof(buf), len(buf)) for name, buf in local.items()]
        ),
        g3=G3Options(
            paths=tuple(
                tmp_path / f"hybrid-{index}.data" for index in range(file_count)
            ),
            capacity_bytes_per_file=((disk_units + file_count - 1) // file_count)
            * page,
            backend="MOCK",
        ),
    )
    keys = [BlockKey(f"key-{index}".encode()) for index in range(3)]
    for index, key in enumerate(keys[:deposits]):
        handle = kvcr.deposit({key: _hybrid_refs(index, layout)})
        assert dict(_poll_until(kvcr, bool))[handle][key].success
    return kvcr, primary, local, keys


def _hybrid_refs(index, layout=("full", "swa:a", "swa:b")):
    return [
        _mem_descriptor(index, layout[0]),
        _mem_descriptor(2 * index, layout[1]),
        _mem_descriptor(2 * index + 1, layout[2]),
    ]


def _queue_prefetch(core, *groups):
    encode = core._key_adapter.encode_to_router
    request = _KeysToFetch(
        action_id="a",
        message_id="m",
        move=False,
        sender_control_endpoint="tcp://source:1",
        sender_incarnation="source",
        groups=tuple(
            _FetchGroup(keys, tuple(map(encode, keys)), labels, sizes)
            for keys, labels, sizes in groups
        ),
    )
    core.framework_control.incoming.append(msgspec.msgpack.encode(request))


def test_deferred_waiter_without_capacity_leaves_other_pool_available(tmp_path):
    page = os.sysconf("SC_PAGE_SIZE")
    kvcr, primary, local, (victim, waiting, other) = _multi_pool_g3(
        tmp_path, deposits=0
    )
    core, agent = kvcr._core, kvcr._core._progress._nixl_agent
    now = 0.0
    core._clock = lambda: now
    spare = BlockKey(b"spare")
    full, swa = _hybrid_refs(0)[:2]
    for key, refs in ((victim, [full]), (spare, [swa])):
        deposit = kvcr.deposit({key: refs})
        assert dict(_poll_until(kvcr, bool))[deposit][key].success
    held = kvcr.fetch((spare,), expected_layout=["swa:a"])
    spare_claim = dict(_poll_until(kvcr, bool))[held][spare].release_handle
    _invalidate(kvcr, (spare,))
    agent.state = "PROC"  # Hold the spill until the victim is claimed.
    _queue_prefetch(core, ((waiting,), ("full", "swa:a"), (2 * page, page)))
    _wait_until(lambda: len(core._local_dram._capacity_waiters) == 1)
    hold = kvcr.fetch((victim,), expected_layout=["full"])
    claim = dict(_poll_until(kvcr, bool))[hold][victim].release_handle
    agent.state = "DONE"
    _wait_until(lambda: core._block_record_map[victim].g3 is not None)
    early = BlockKey(b"early")  # The head is not deferred yet: SWA stays usable.
    deposit = kvcr.deposit({early: [swa]})
    assert dict(_poll_until(kvcr, bool))[deposit][early].success
    with core._state_lock:
        # The freed SWA slot defers the hint, which still lacks the full pool.
        kvcr.release((spare_claim,))
        other_op = kvcr.deposit({other: [swa]})
    assert dict(_poll_until(kvcr, bool))[other_op][other].success
    now = 2.0  # The hint's source does not exist; let the hint expire.
    _wait_until(lambda: not core._independent_hint_handler._pending_operations)
    kvcr.release((claim,))


@pytest.mark.parametrize("same_layout", [True, False])
def test_hint_does_not_pin_a_spill_victim_while_waiting_for_space(
    tmp_path, same_layout
):
    page = os.sysconf("SC_PAGE_SIZE")
    kvcr, primary, local, (victim, waiting, newcomer) = _multi_pool_g3(
        tmp_path, deposits=1
    )
    core, agent = kvcr._core, kvcr._core._progress._nixl_agent
    core.framework_control.answers = False
    now = 0.0
    core._clock = lambda: now
    agent.state = "PROC"
    blocked = kvcr.deposit({newcomer: [_mem_descriptor(0, "full")]})
    _wait_until(lambda: core._local_dram._pools._capacity_eviction_key == victim)
    layout = ("full", "swa:a", "swa:b"), (2 * page, page, page)
    if same_layout:
        _queue_prefetch(core, ((victim, waiting), *layout))
    else:
        _queue_prefetch(core, ((victim,), *layout), ((waiting,), ("swa:a",), (page,)))
    _wait_until(lambda: len(core._local_dram._capacity_waiters) == 2)
    agent.state = "DONE"
    assert dict(_poll_until(kvcr, bool))[blocked][newcomer].success
    now = 2.0  # No source answers the second group; let the hint expire.
    _wait_until(lambda: not core._independent_hint_handler._pending_operations)
    _wait_until(lambda: not core._progress._in_flight_ops)


def test_batched_deposits_limit_admission_retries(tmp_path):
    count, page = 32, os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page)
    local = ctypes.create_string_buffer(count * page)
    policy = G3LRUPolicy()
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        policy=policy,
        slot_count=count,
        g3_slot_count=count,
        framework_regions=[_buffer_region(primary, page)],
    )
    with patch.object(policy, "decide_ingest", wraps=policy.decide_ingest) as ingest:
        for prefix in (b"old", b"new"):
            ingest.reset_mock()
            keys = [BlockKey(prefix + bytes([i])) for i in range(count)]
            deposit = kvcr.deposit({key: [_mem_descriptor(0)] for key in keys})
            results = dict(_poll_until(kvcr, bool))[deposit]
            assert all(result.success for result in results.values())
        assert ingest.call_count <= 8 * count


@pytest.mark.parametrize("layout", [("full", "swa:a", "swa:b"), ("full", "swa", "swa")])
@pytest.mark.parametrize("file_count", [1, 3])
def test_g3_multi_pool_round_trip_and_eviction(tmp_path, layout, file_count):
    page = os.sysconf("SC_PAGE_SIZE")
    kvcr, primary, local, keys = _multi_pool_g3(
        tmp_path,
        layout=layout,
        disk_units=4,
        file_count=file_count,
    )
    assert kvcr.query(keys[:1]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    handle = kvcr.deliver({keys[0]: _hybrid_refs(2, layout)})
    assert dict(_poll_until(kvcr, bool))[handle][keys[0]].success
    assert primary["full"].raw[4 * page :] == b"f" * page + b"g" * page
    assert primary["swa"].raw[4 * page :] == b"a" * page + b"b" * page

    handle = kvcr.fetch(keys[:1], expected_layout=list(layout))
    result = dict(_poll_until(kvcr, bool))[handle][keys[0]]
    assert result.success and result.release_handle is not None
    assert local["full"].raw == b"f" * page + b"g" * page
    assert local["swa"].raw == b"a" * page + b"b" * page
    kvcr.release((result.release_handle,))

    # Replace the disk entry with a local share that excludes a peer's piece.
    share = [*layout, "!peer:c"]
    for index in (1, 2):
        handle = kvcr.deposit(
            {keys[index]: _hybrid_refs(index, layout)}, expected_layout=share
        )
        assert dict(_poll_until(kvcr, bool))[handle][keys[index]].success
    assert kvcr.query(keys[:2]) == [
        (QueryStatus.MISS, None),
        (QueryStatus.FETCHABLE, CacheTier.G3),
    ]
    handle = kvcr.deliver({keys[1]: _hybrid_refs(2, layout)})
    assert dict(_poll_until(kvcr, bool))[handle][keys[1]].success
    assert primary["full"].raw[4 * page :] == b"F" * page + b"G" * page
    assert primary["swa"].raw[4 * page :] == b"A" * page + b"B" * page
    g3 = kvcr._core._g3
    assert len(g3._free_slots) == g3._total_slots - 4
    probe = kvcr.probe([keys[1]])
    assert (
        dict(kvcr.poll_completed())[probe][keys[1]].status is OpEntryStatus.UNAVAILABLE
    )
    handle = kvcr.fetch([keys[1]], expected_layout=share)
    result = dict(_poll_until(kvcr, bool))[handle][keys[1]]
    assert result.success and [ref.label for ref in result.descriptors] == list(layout)
    kvcr.release([result.release_handle])


def test_delivery_combines_local_and_g3_pieces(tmp_path, make_blocks):
    kvcr, primary, _, keys = _multi_pool_g3(tmp_path)
    resident = keys[:2]
    assert kvcr.query(resident) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    handle = kvcr.deliver(make_blocks(resident, ("swa:b",), (4, 5)))
    [(completed, results)] = _poll_until(kvcr, bool)
    assert completed == handle
    assert results.keys() == set(resident) and all(r.success for r in results.values())
    page = os.sysconf("SC_PAGE_SIZE")
    assert primary["swa"].raw[4 * page :] == b"b" * page + b"B" * page


def test_g3_multi_pool_partial_reservation_rolls_back(tmp_path):
    policy = _MoveLocalToG3Policy()
    policy.keep_g3 = True
    kvcr, primary, local, keys = _multi_pool_g3(
        tmp_path,
        disk_units=6,
        policy=policy,
        file_count=3,
        deposits=3,
    )
    assert kvcr.query(keys[:2]) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.MISS, None),
    ]
    g3 = kvcr._core._g3
    assert sorted(g3._free_slots) == [4, 5]
    assert not g3._pending_keys
    assert g3.telemetry_state()["g3_evictable_slots"] == 4


def test_g3_multi_pool_partial_read_and_layout_mismatch(tmp_path):
    page = os.sysconf("SC_PAGE_SIZE")
    kvcr, primary, local, keys = _multi_pool_g3(tmp_path, disk_units=12, deposits=3)
    first = keys[0]
    handle = kvcr.deliver(
        {
            first: [_mem_descriptor(4, "swa:b"), _mem_descriptor(5, "swa:a")],
            keys[1]: [_mem_descriptor(0, "swa:missing")],
        }
    )
    result = dict(_poll_until(kvcr, bool))[handle]
    assert result[first].success and not result[keys[1]].success
    assert kvcr._core._block_record_map[keys[1]].g3.claim_count == 0
    assert primary["swa"].raw[4 * page :] == b"b" * page + b"a" * page
    handle = kvcr.deliver({first: [_mem_descriptor(4, "swa:missing")]})
    assert not dict(_poll_until(kvcr, bool))[handle][first].success
    assert kvcr._core._block_record_map[first].g3.claim_count == 0
    assert primary["swa"].raw[4 * page :] == b"b" * page + b"a" * page
    with patch.object(kvcr._core._remote_fw_dram, "query", return_value=True) as query:
        for request_id in (None, "peer"):
            with pytest.raises(ValueError, match="existing G3 key layout"):
                kvcr.fetch((first,), request_id=request_id, expected_layout=["swa:b"])
        query.assert_not_called()
    with pytest.raises(ValueError, match="existing G3 key layout"):
        kvcr.deposit({first: [_mem_descriptor(0, "swa:b")]})

    # A peer cannot reserve a different local share alongside the disk copy.
    subset = ["!full", "!swa:a", "swa:b"]
    prefetch = kvcr._core.fetch(
        (first,), expected_layout=subset, source_endpoint="tcp://source:1"
    )
    assert dict(kvcr.poll_completed())[prefetch] == _op_entries({first: False})

    # Probe the selected G3 layout without reading disk or contacting a peer.
    layout = ["full", "swa:a", "swa:b"]
    with (
        patch.object(kvcr._core._g3, "_start_read") as read_g3,
        patch.object(kvcr._core._remote_fw_dram, "probe") as probe_peer,
    ):
        for probe_layout, expected in (
            (None, True),
            (layout, True),
            (["swa:b"], True),
            (["swa:missing"], (OpEntryStatus.FAILED, "layout_mismatch")),
        ):
            probe = kvcr.probe(
                (first,), request_id="peer", expected_layout=probe_layout
            )
            assert dict(kvcr.poll_completed())[probe] == _op_entries({first: expected})
        read_g3.assert_not_called()
        probe_peer.assert_not_called()

    # G3 fills the missing pieces of an incrementally deposited key.
    handle = kvcr.deposit({first: [_mem_descriptor(0, "full")]}, expected_layout=layout)
    assert dict(_poll_until(kvcr, bool))[handle][first].success
    with pytest.raises(ValueError, match="existing G3 key layout"):
        kvcr.fetch((first,), expected_layout=["swa:b"])
    for probe_layout, expected in (
        (["full"], True),
        (layout, (OpEntryStatus.UNAVAILABLE, "not_resident")),
        (None, (OpEntryStatus.UNAVAILABLE, "not_resident")),
    ):
        probe = kvcr.probe((first,), expected_layout=probe_layout)
        assert dict(_poll_until(kvcr, bool))[probe] == _op_entries({first: expected})
    handle = kvcr.deposit({first: [_mem_descriptor(0, "swa:a")]})
    assert dict(_poll_until(kvcr, bool))[handle][first].success
    # The same subset can fill an existing reservation without changing it.
    handle = kvcr.fetch((first,), expected_layout=subset)
    piece = dict(_poll_until(kvcr, bool))[handle][first]
    assert piece.success and [ref.label for ref in piece.descriptors] == ["swa:b"]
    kvcr.release((piece.release_handle,))
    handle = kvcr.fetch((first,), expected_layout=layout)
    result = dict(_poll_until(kvcr, bool))[handle][first]
    assert result.success and result.release_handle is not None
    assert local["swa"].raw == b"a" * page + b"b" * page
    assert local["full"].raw == b"f" * page + b"g" * page
    kvcr.release((result.release_handle,))


def test_g3_multi_pool_impossible_spill_preserves_disk_entries(tmp_path):
    kvcr, primary, local, keys = _multi_pool_g3(tmp_path, disk_units=6, deposits=0)
    small, pinned = BlockKey(b"small"), BlockKey(b"pinned")
    install_recovery_records(
        kvcr._core,
        {
            small: _BlockRecord(g3=_G3Residency(("full",), (0, 1))),
            pinned: _BlockRecord(
                g3=_G3Residency(("full", "swa:a", "swa:b"), (2, 3, 4, 5))
            ),
        },
    )
    g3 = kvcr._core._g3
    claims, rejected = g3._claim((pinned,))
    assert not rejected
    for index, key in enumerate(keys[:2]):
        handle = kvcr.deposit({key: _hybrid_refs(index)})
        assert dict(_poll_until(kvcr, bool))[handle][key].success
    assert kvcr.query((small, pinned)) == [(QueryStatus.FETCHABLE, CacheTier.G3)] * 2
    assert not g3._free_slots and not g3._pending_keys
    g3._release_claims(claims)


@pytest.mark.parametrize("failure", ["capacity", "submission"])
def test_g3_multi_pool_failed_spill_does_not_publish_partial_key(tmp_path, failure):
    agent = _FakeG3Agent()
    kvcr, primary, local, keys = _multi_pool_g3(
        tmp_path,
        disk_units=3 if failure == "capacity" else 8,
        agent=agent,
        deposits=1,
    )
    if failure == "submission":
        original = agent.initialize_xfer

        def reject_write(*args, **kwargs):
            if args[0] == "WRITE" and kwargs.get("backends") == ["MOCK"]:
                raise RuntimeError("injected submission failure")
            return original(*args, **kwargs)

        agent.initialize_xfer = reject_write
    handle = kvcr.deposit({keys[1]: _hybrid_refs(1)})
    assert dict(_poll_until(kvcr, bool))[handle][keys[1]].success
    assert kvcr.query(keys[:1]) == [(QueryStatus.MISS, None)]
    g3 = kvcr._core._g3
    assert not g3._pending_keys and not g3._active
    assert sorted(g3._free_slots) == list(range(g3._total_slots))


def test_g3_multi_pool_recovery_adopts_all_units_and_validates_layout(tmp_path):
    kvcr, primary, local, keys = _multi_pool_g3(tmp_path, file_count=2, deposits=0)
    g3 = kvcr._core._g3
    disk = _G3Residency(("full", "swa:a", "swa:b"), (1, 3, 5, 7))
    install_recovery_records(kvcr._core, {keys[0]: _BlockRecord(g3=disk)})
    assert kvcr.query(keys[:1]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    assert tuple(g3._free_slots) == (0, 2, 4, 6)
    for bad in (
        _G3Residency((), (0,)),
        _G3Residency(("full",), (0, 0)),
        _G3Residency(("full",), (0,)),
        _G3Residency(("full",), (0, 8)),
        _G3Residency(("missing",), (0,)),
    ):
        with pytest.raises(ValueError):
            g3.adopt_recovery_slots({keys[0]: _BlockRecord(g3=bad)})
        assert tuple(g3._free_slots) == (0, 2, 4, 6)


def _metric_totals(stats):
    totals = {}
    for kind, name, value, labels in stats.records:
        key = (kind, name, *labels)
        totals[key] = totals.get(key, 0) + value
    return totals


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({}, {}),
        ({"backend": "POSIX"}, {"use_aio": "true"}),
        (
            {"backend": "POSIX", "backend_options": {"use_aio": "true"}},
            {"use_aio": "true"},
        ),
        (
            {"backend": "POSIX", "backend_options": {"use_uring": "true"}},
            {"use_uring": "true"},
        ),
        (
            {"backend": "POSIX", "backend_options": {"use_uring": "false"}},
            {"use_uring": "false"},
        ),
        (
            {"backend": "POSIX", "backend_options": {"kernel_queue_size": "32"}},
            {"use_aio": "true", "kernel_queue_size": "32"},
        ),
    ],
)
@pytest.mark.parametrize("existing", [False, True])
def test_g3_backend_defaults_and_overrides(tmp_path, settings, expected, existing):
    original = dict(settings.get("backend_options", {}))
    config = G3Options(
        paths=(tmp_path / "g3.data",),
        capacity_bytes_per_file=os.sysconf("SC_PAGE_SIZE"),
        **settings,
    )
    assert config.backend == settings.get("backend", "GDS_MT")
    assert dict(config.backend_options) == original
    agent = Mock(
        backends={config.backend: expected} if existing else {},
        get_plugin_list=Mock(return_value=[config.backend]),
        get_backend_params=Mock(return_value=expected),
    )
    g3 = _G3(Mock(), config, os.sysconf("SC_PAGE_SIZE"))
    try:
        g3.initialize_progress(Mock(nixl_agent=agent))
        if existing:
            agent.create_backend.assert_not_called()
        else:
            agent.create_backend.assert_called_once_with(config.backend, expected)
        g3.close_progress()
        if existing and expected:
            agent.get_backend_params.return_value = {}
            with pytest.raises(ValueError, match="incompatible options"):
                g3.initialize_progress(Mock(nixl_agent=agent))
        assert dict(config.backend_options) == original
    finally:
        g3.close_progress()
        g3.close_main()
    assert settings.get("backend_options", {}) == original


@pytest.mark.parametrize(
    ("policy", "moved_index"),
    [(G3FIFOPolicy(), 1), (G3LRUPolicy(), 0), (None, 0)],
    ids=["fifo", "lru", "default-lru"],
)
def test_g3_builtin_policy_eviction_order(
    tmp_path,
    policy: FIFOPolicy | None,
    moved_index: int,
) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 3)
    local = ctypes.create_string_buffer(page_size * 2)
    events: list[InventoryEvent] = []
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        slot_count=2,
        policy=policy,
        inventory_sink=events.append,
        framework_regions=[_buffer_region(primary, page_size)],
    )
    now = 0.0
    kvcr._core._clock = lambda: now
    keys = tuple(BlockKey(f"k{index}".encode()) for index in range(3))

    for index, key in enumerate(keys[:2]):
        assert _deposit(kvcr, key, index).success

    now = 1.0
    first_fetch = kvcr.fetch((keys[0],))
    first_claim = dict(kvcr.poll_completed())[first_fetch][keys[0]].release_handle
    now = 2.0
    second_fetch = kvcr.fetch((keys[1],))
    second_claim = dict(kvcr.poll_completed())[second_fetch][keys[1]].release_handle
    assert first_claim is not None and second_claim is not None
    kvcr.release((second_claim, first_claim))

    now = 3.0
    assert _deposit(kvcr, keys[2], 2).success
    statuses = kvcr.query(keys)
    assert statuses.pop(moved_index) == (QueryStatus.FETCHABLE, CacheTier.G3)
    assert statuses == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    assert InventoryEvent((keys[moved_index],), CacheTier.G3, False) in events


@pytest.mark.parametrize("policy", [G3FIFOPolicy(), G3LRUPolicy(), _RequiresG3Policy()])
def test_policy_required_tiers_must_be_configured(policy) -> None:
    with pytest.raises(ValueError, match="requires configured G3"):
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            policy=policy,
        )


@pytest.mark.parametrize("alias_kind", ["duplicate", "symlink"])
def test_g3_rejects_paths_that_resolve_to_the_same_location(
    tmp_path, alias_kind
) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    local = ctypes.create_string_buffer(page_size)
    path = tmp_path / "g3.data"
    if alias_kind == "symlink":
        path.touch()
        alias = tmp_path / "g3-link.data"
        alias.symlink_to(path)
    else:
        alias = path

    with pytest.raises(ValueError, match="G3 file paths must be unique"):
        _new_g3_kvcr(tmp_path, local, g3_paths=(path, alias))


def test_g3_rejects_hard_linked_paths_and_releases_the_first_lock(
    tmp_path,
) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    local = ctypes.create_string_buffer(page_size)
    path = tmp_path / "g3.data"
    alias = tmp_path / "g3-hard-link.data"
    path.touch()
    os.link(path, alias)

    capacity = 3 * page_size - 1
    with pytest.raises(ValueError, match="must not alias the same file"):
        _new_g3_kvcr(
            tmp_path, local, g3_paths=(path, alias), g3_capacity_bytes_per_file=capacity
        )

    # Reopening with the same budget checks rounded size and failure cleanup.
    assert (
        _new_g3_kvcr(
            tmp_path, local, g3_paths=(path,), g3_capacity_bytes_per_file=capacity
        )._core._g3
        is not None
    )


def test_g3_stripes_slots_across_files_and_reuses_an_evicted_slot(
    tmp_path,
) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 10)
    payloads = tuple(bytes((ord("a") + index,)) * page_size for index in range(5))
    primary.raw = b"".join(payloads)
    local = ctypes.create_string_buffer(page_size)
    destination = (ctypes.c_char * (page_size * 4)).from_buffer(primary, page_size * 5)
    replacement_destination = (ctypes.c_char * page_size).from_buffer(
        primary, page_size * 9
    )
    agent = _FakeG3Agent()
    paths = (tmp_path / "g3-0.data", tmp_path / "g3-1.data")
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        g3_paths=paths,
        g3_capacity_bytes_per_file=3 * page_size - 1,
        framework_regions=[
            _buffer_region(primary, page_size),
        ],
    )
    keys = tuple(BlockKey(f"k{index}".encode()) for index in range(5))

    for index, key in enumerate(keys):
        assert _deposit(kvcr, key, index).success

    assert kvcr.query(keys) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    g3 = kvcr._core._g3
    assert g3 is not None
    assert all(path.stat().st_size == 2 * page_size for path in paths)
    file_descriptors = next(
        descriptors
        for descriptors, mem_type in agent.registrations
        if mem_type == "FILE"
    )
    assert [size for _, size, _, _ in file_descriptors] == [2 * page_size] * len(paths)
    first_fd, second_fd = g3._direct_fds
    locations = []
    for key in keys[:4]:
        residency = kvcr._core._block_record_map[key].g3
        assert residency is not None
        descriptor = g3._descriptor(residency.slots[0])
        locations.append((descriptor.device_Id, descriptor.addr))
    assert locations == [
        (first_fd, 0),
        (second_fd, 0),
        (first_fd, page_size),
        (second_fd, page_size),
    ]

    deliver = kvcr.deliver(
        {key: [_mem_descriptor(index + 5)] for index, key in enumerate(keys[:4])}
    )
    deliver_result = dict(_poll_until(kvcr, lambda done: deliver in dict(done)))[
        deliver
    ]
    assert all(entry.success for entry in deliver_result.values())
    assert destination.raw == b"".join(payloads[:4])

    evicted = kvcr._core._block_record_map[keys[1]].g3
    assert evicted is not None
    evicted_slot = evicted.slots[0]
    fetch = kvcr.fetch((keys[0],))
    fetch_result = dict(_poll_until(kvcr, lambda done: fetch in dict(done)))[fetch][
        keys[0]
    ]
    assert fetch_result.success
    assert fetch_result.descriptors == [_mem_descriptor()]
    assert kvcr.query((keys[1], keys[4])) == [
        (QueryStatus.MISS, None),
        (QueryStatus.FETCHABLE, CacheTier.G3),
    ]
    replacement = kvcr._core._block_record_map[keys[4]].g3
    assert replacement is not None and replacement.slots[0] == evicted_slot
    replacement_deliver = kvcr.deliver({keys[4]: [_mem_descriptor(9)]})
    replacement_result = dict(
        _poll_until(kvcr, lambda done: replacement_deliver in dict(done))
    )[replacement_deliver][keys[4]]
    assert replacement_result.success
    assert replacement_destination.raw == payloads[4]


def test_g3_rejects_capacity_smaller_than_one_slot(tmp_path) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    local = ctypes.create_string_buffer(page_size)
    with pytest.raises(ValueError, match="at least one complete slot"):
        _new_g3_kvcr(tmp_path, local, g3_capacity_bytes_per_file=page_size - 1)
    assert not (tmp_path / "g3.data").exists()


@pytest.mark.parametrize("policy", [G3FIFOPolicy(), G3LRUPolicy()], ids=["fifo", "lru"])
def test_g3_recovery_rebuilds_free_slots_and_a_tier_recovered_full_frees_one(
    tmp_path,
    policy,
) -> None:
    """Recovery rebuilds free slots and spills observably evict recovered blocks."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 4)
    local = ctypes.create_string_buffer(page_size)
    destination = (ctypes.c_char * page_size).from_buffer(primary, page_size * 3)
    agent = _FakeG3Agent()
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        policy=policy,
        g3_paths=tuple(tmp_path / f"g3-{i}.data" for i in range(3)),
        g3_capacity_bytes_per_file=2 * page_size - 1,
        framework_regions=[
            _buffer_region(primary, page_size),
        ],
    )
    g3 = kvcr._core._g3
    assert g3 is not None
    first, second = BlockKey(b"first"), BlockKey(b"second")

    install_recovery_records(
        kvcr._core,
        {
            first: _BlockRecord(
                g3=_G3Residency(("",), (0,)), last_access=3.0, block_hash=7
            ),
            second: _BlockRecord(
                g3=_G3Residency(("",), (2,)), last_access=1.0, block_hash=7
            ),
        },
    )
    assert kvcr._core.resolve_hashes((7,)) == ({}, {7: "ambiguous_hash"})
    # _free_slots is the allocator's free list: recovery must rebuild it as the
    # complement of the adopted slots, excluding the unused tails in each file.
    assert tuple(g3._free_slots) == (1,)
    assert kvcr._core._block_record_map[first].g3 == _G3Residency(("",), (0,))
    assert kvcr._core._block_record_map[second].g3 == _G3Residency(("",), (2,))
    kvcr._core._clock = lambda: 5.0
    survivor = g3._descriptor(2)
    agent._file_data[(survivor.device_Id, survivor.addr)] = b"s" * page_size

    observed: list[tuple[BlockKey, int | None]] = []

    def observe(key: BlockKey, record: _BlockRecord) -> None:
        observed.append((key, None if record.g3 is None else record.g3.slots[0]))

    g3.observe_residency(observe)
    # Alignment publishes positions and refreshes LRU scores, preserving FIFO.
    kvcr.align_sequence([second, first])
    assert observed == [(second, 2), (first, 0)]
    observed.clear()

    # The first spill lands in the rebuilt free slot; the next can only land by
    # evicting a recovered block, and every move is reported before exposure.
    spilled, fresh, last = (
        BlockKey(b"spilled"),
        BlockKey(b"fresh"),
        BlockKey(b"last"),
    )
    for index, key in enumerate((spilled, fresh, last)):
        assert _deposit(kvcr, key, index).success
    assert observed == [
        (spilled, 1),
        (first, None),
        (fresh, 0),
    ]
    assert kvcr.query((spilled, first, second)) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.MISS, None),
        (QueryStatus.FETCHABLE, CacheTier.G3),
    ]
    assert kvcr._core.resolve_hashes((7,)) == ({}, {7: "source_not_transferable"})

    deliver = kvcr.deliver({second: [_mem_descriptor(3)]})
    assert dict(_poll_until(kvcr, bool))[deliver][second].success
    assert destination.raw == b"s" * page_size


@pytest.mark.parametrize("slots", [(0, 0), (0, 4)])
def test_g3_recovery_rejects_invalid_slots(tmp_path, slots: tuple[int, int]) -> None:
    """Duplicate or out-of-range recovered slots are refused and none adopted."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    local = ctypes.create_string_buffer(page_size)
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        g3_paths=(tmp_path / "first.data", tmp_path / "second.data"),
        g3_capacity_bytes_per_file=3 * page_size - 1,
    )
    g3 = kvcr._core._g3
    assert g3 is not None

    with pytest.raises(ValueError, match="invalid G3 recovery slots"):
        g3.adopt_recovery_slots(
            {
                BlockKey(b"first"): _BlockRecord(g3=_G3Residency(("",), (slots[0],))),
                BlockKey(b"second"): _BlockRecord(g3=_G3Residency(("",), (slots[1],))),
            }
        )

    assert kvcr._core._block_record_map == {}
    assert tuple(g3._free_slots) == (0, 1, 2, 3)


@pytest.mark.parametrize("slots", [[("", 0), ("", 1)], [(":part", 0)]])
def test_g3_recovery_accepts_multi_block_local_residency(tmp_path, slots) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    local = ctypes.create_string_buffer(2 * page_size)
    kvcr = _new_g3_kvcr(tmp_path, local, slot_count=2)

    key = BlockKey(b"multi")
    install_recovery_records(kvcr._core, {key: _recovered_record(g2=slots)})
    assert kvcr.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert kvcr._core._block_record_map[key].local_dram.slots == tuple(slots)


@pytest.mark.parametrize("mem_type, device_id", [("DRAM", 0), ("DRAM", 1), ("cpu", 1)])
def test_overlapping_framework_and_pool_memory_rejected_before_g3_open(
    tmp_path, mem_type, device_id
):
    local = ctypes.create_string_buffer(os.sysconf("SC_PAGE_SIZE"))
    region = RegionDescriptor(
        addr=ctypes.addressof(local),
        size=len(local),
        mem_type=mem_type,
        device_Id=device_id,
    )
    with pytest.raises(ValueError, match="registrations must not overlap"):
        _new_g3_kvcr(tmp_path, local, framework_regions=[region])
    assert not (tmp_path / "g3.data").exists()


def test_g3_spill_deliver_and_fill_reuse_existing_progress(tmp_path) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 5)
    primary.raw = b"a" * page_size + b"\0" * page_size + b"b" * page_size
    local = ctypes.create_string_buffer(page_size)
    destination = (ctypes.c_char * (page_size * 3)).from_buffer(primary, page_size * 2)
    first, second = BlockKey(b"first"), BlockKey(b"second")
    policy = _RecordingG3LRUPolicy()
    agent = _FakeG3Agent()
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        policy=policy,
        telemetry=True,
        framework_regions=[
            RegionDescriptor(
                addr=ctypes.addressof(primary),
                size=page_size,
                stride=2 * page_size,
                count=3,
            ),
        ],
    )
    now = 0.0
    kvcr._core._clock = lambda: now

    assert agent.backends == {"MOCK": {"threads": "2"}}
    assert [mem_type for _, mem_type in agent.registrations] == [
        "FILE",
        "DRAM",
        "DRAM",
    ]
    assert _deposit(kvcr, first, 0).success

    assert _deposit(kvcr, second, 1).success
    assert kvcr.query((first,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    assert kvcr._core._block_record_map[first].local_dram is None
    destination.raw = b"\0" * len(destination)
    local_deliver = kvcr.deliver({second: [_mem_descriptor(2)]})
    assert dict(_poll_until(kvcr, bool))[local_deliver][second].success
    now = 1.0
    deliver = kvcr.deliver({first: [_mem_descriptor(2)]})
    assert dict(_poll_until(kvcr, bool))[deliver][first].success
    assert destination.raw == b"\0" * (2 * page_size) + b"a" * page_size
    assert kvcr.query((first,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]

    now = 2.0
    fetch = kvcr.fetch((first,))
    fetch_result = dict(_poll_until(kvcr, bool))[fetch][first]
    assert fetch_result.success and fetch_result.release_handle is not None
    assert local.raw == b"a" * page_size
    record = kvcr._core._block_record_map[first]
    assert record.local_dram is not None and record.g3 is not None
    assert [
        (meta.access_count, meta.last_access)
        for meta, source in policy.scored
        if meta.block_key == first and source is CacheTier.G3
    ] == [(0, 0.0), (1, 1.0), (2, 2.0)]

    stats = kvcr.get_stats()
    assert isinstance(stats, FakeTelemetryStats)
    metrics = _metric_totals(stats)
    assert {
        ("gauge", STATE_METRIC, "local_g2_total_slots"): 1,
        ("gauge", STATE_METRIC, "local_g2_free_slots"): 0,
        ("gauge", STATE_METRIC, "local_g2_allocated_slots"): 1,
        ("gauge", STATE_METRIC, "local_g2_evictable_slots"): 0,
        ("gauge", STATE_METRIC, "g3_total_slots"): 2,
        ("gauge", STATE_METRIC, "g3_free_slots"): 0,
        ("gauge", STATE_METRIC, "g3_allocated_slots"): 2,
        ("gauge", STATE_METRIC, "g3_evictable_slots"): 2,
        ("gauge", STATE_METRIC, "g3_pending_stores"): 0,
        ("counter", TRANSFER_BLOCKS_METRIC, "local_fill"): 2,
        ("counter", TRANSFER_BLOCKS_METRIC, "local_deliver"): 1,
        ("counter", TRANSFER_BLOCKS_METRIC, "g3_store"): 2,
        ("counter", TRANSFER_BLOCKS_METRIC, "g3_fill"): 1,
        ("counter", TRANSFER_BLOCKS_METRIC, "g3_deliver"): 1,
        ("counter", TRANSFER_BYTES_METRIC, "local_fill"): page_size * 2,
        ("counter", TRANSFER_BYTES_METRIC, "local_deliver"): page_size,
        ("counter", TRANSFER_BYTES_METRIC, "g3_store"): page_size * 2,
        ("counter", TRANSFER_BYTES_METRIC, "g3_fill"): page_size,
        ("counter", TRANSFER_BYTES_METRIC, "g3_deliver"): page_size,
    }.items() <= metrics.items()
    for scope in (
        "local_fill",
        "local_deliver",
        "g3_store",
        "g3_fill",
        "g3_deliver",
    ):
        assert ("histogram", DURATION_METRIC, scope, "success") in metrics


def test_delayed_remote_fill_waves_use_private_transfer_ids(tmp_path) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 2)
    local = ctypes.create_string_buffer(page_size * 2)
    residents = (BlockKey(b"resident-0"), BlockKey(b"resident-1"))
    remotes = (BlockKey(b"remote-0"), BlockKey(b"remote-1"))
    agent = _FakeG3Agent()
    control = FakeBytesControl()
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        slot_count=2,
        control=control,
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
        framework_regions=[_buffer_region(primary, page_size)],
    )

    for index, key in enumerate(residents):
        assert _deposit(kvcr, key, index).success
    kvcr.submit_hint(_router_hint("tcp://source:1"), request_id="req")
    fetch = kvcr.fetch(remotes, request_id="req")

    _poll_until(
        kvcr,
        lambda _: (
            len(
                [
                    message
                    for _, raw in control.sent
                    if (message := _decode_control_message(raw)).get("type")
                    == "start_write"
                ]
            )
            == 2
        ),
    )
    messages = [
        message
        for _, raw in control.sent
        if (message := _decode_control_message(raw)).get("type") == "start_write"
    ]
    fill_ids = {message["op_handle"] for message in messages}
    assert len(fill_ids) == 2 and all(fill_id < 0 for fill_id in fill_ids)
    assert fetch not in dict(kvcr.poll_completed())

    agent.notifs["source"] = [_write_done_notification(fill_id) for fill_id in fill_ids]
    result = dict(_poll_until(kvcr, lambda done: fetch in dict(done)))
    assert all(entry.success for entry in result[fetch].values())
    assert kvcr.query(residents) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.FETCHABLE, CacheTier.G3),
    ]


def test_waiting_g3_fetch_source_is_not_evicted(tmp_path) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 4)
    local = ctypes.create_string_buffer(page_size * 2)
    first, second, third, fourth = (
        BlockKey(b"first"),
        BlockKey(b"second"),
        BlockKey(b"third"),
        BlockKey(b"fourth"),
    )
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        slot_count=2,
        framework_regions=[_buffer_region(primary, page_size)],
    )

    for index, key in enumerate((first, second, third, fourth)):
        assert _deposit(kvcr, key, index).success
    assert kvcr.query((first, second)) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.FETCHABLE, CacheTier.G3),
    ]

    fetch = kvcr.fetch((first,))
    result = dict(_poll_until(kvcr, lambda done: fetch in dict(done)))
    assert result[fetch][first].success
    assert kvcr.query((first,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert kvcr.query((second,)) == [(QueryStatus.MISS, None)]


def test_delayed_g3_fill_waves_use_private_transfer_ids(tmp_path) -> None:
    class _DelayedReadAgent(_FakeG3Agent):
        def __init__(self):
            super().__init__()
            self.allow_reads = False

        def transfer(self, handle):
            result = super().transfer(handle)
            operation = self.xfers[handle - 1][0]
            if operation == "READ" and self._xfer_backends[handle] == ("MOCK",):
                return "PROC"
            return result

        def check_xfer_state(self, handle):
            operation = self.xfers[handle - 1][0]
            if (
                operation == "READ"
                and self._xfer_backends[handle] == ("MOCK",)
                and not self.allow_reads
            ):
                return "PROC"
            return "DONE"

    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 4)
    local = ctypes.create_string_buffer(page_size * 2)
    first, second, third, fourth = (
        BlockKey(b"first"),
        BlockKey(b"second"),
        BlockKey(b"third"),
        BlockKey(b"fourth"),
    )
    agent = _DelayedReadAgent()
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        slot_count=2,
        g3_slot_count=4,
        framework_regions=[_buffer_region(primary, page_size)],
    )

    for index, key in enumerate((first, second, third, fourth)):
        assert _deposit(kvcr, key, index).success
    now = 0.0
    kvcr._core._clock = lambda: now
    fetch = kvcr.fetch((first, second))
    assert (
        len([op for op in kvcr._core._g3._active.values() if op.kind == "store"]) == 1
    )
    assert len(kvcr._core._local_dram._capacity_waiters) == 2

    _poll_until(
        kvcr,
        lambda _: (
            len([op for op in kvcr._core._g3._active.values() if op.kind == "fill"])
            == 2
        ),
    )
    fill_ids = {op.op_id for op in kvcr._core._g3._active.values() if op.kind == "fill"}
    assert len(fill_ids) == 2
    assert all(op_id[1] < 0 for op_id in fill_ids)
    assert fetch not in dict(kvcr.poll_completed())

    now = 0.75
    agent.allow_reads = True
    # Progress finalizes cache fills; only the caller's public result stays queued.
    _wait_until(lambda: fetch in dict(kvcr._core._completion_queue))
    now = 1.5
    result = dict(_poll_until(kvcr, lambda done: fetch in dict(done)))
    assert all(entry.success for entry in result[fetch].values())


def test_failed_g3_spill_recovers_by_dropping_source(tmp_path, caplog) -> None:
    caplog.set_level(logging.WARNING, logger="kvcr.policy")
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 2)
    local = ctypes.create_string_buffer(page_size)
    first, second = BlockKey(b"first"), BlockKey(b"second")
    agent = _FakeG3Agent()
    policy = _MoveLocalToG3Policy()
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        policy=policy,
        telemetry=True,
        framework_regions=[_buffer_region(primary, page_size)],
    )

    assert _deposit(kvcr, first, 0).success
    assert _deposit(kvcr, second, 1).success
    agent._fail_file_writes = True

    fetch = kvcr.fetch((first,))
    result = dict(_poll_until(kvcr, lambda done: fetch in dict(done)))
    assert result[fetch][first].success
    assert kvcr.query((first,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert kvcr.query((second,)) == [(QueryStatus.MISS, None)]
    assert len(policy.failures) == 1
    meta, failure = policy.failures[0]
    assert meta.block_key == second
    assert failure.attempted == (PlacementAction.MOVE_TO, CacheTier.G3)
    assert failure.source is CacheTier.LOCAL_G2
    assert failure.reason == "transfer failed"
    assert failure.failure_count == 1
    assert any(
        "KVCR placement failed" in record.getMessage() for record in caplog.records
    )
    stats = kvcr.get_stats()
    assert isinstance(stats, FakeTelemetryStats)
    metrics = _metric_totals(stats)
    assert ("histogram", DURATION_METRIC, "g3_store", "failed") in metrics
    assert metrics[("counter", TRANSFER_BLOCKS_METRIC, "g3_store")] == 1


def test_full_g3_does_not_hide_a_synchronously_freed_local_slot(tmp_path) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(3 * page_size)
    local = ctypes.create_string_buffer(page_size)
    policy = _MoveLocalToG3Policy()
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        policy=policy,
        g3_slot_count=1,
        framework_regions=[_buffer_region(primary, page_size)],
    )
    first, second, third = (BlockKey(bytes((index,))) for index in range(3))

    for index, key in enumerate((first, second, third)):
        policy.keep_g3 = index == 2
        assert _deposit(kvcr, key, index).success

    assert kvcr.query((first, second, third)) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]


@pytest.mark.parametrize("fetch_head", [False, True], ids=["deposit", "fetch"])
def test_blocked_spill_waiter_allows_progress_in_another_pool(tmp_path, fetch_head):
    kvcr, primary, local, keys = _multi_pool_g3(tmp_path, deposits=0)
    core = kvcr._core
    core._clock = lambda: 0.0
    victim, head_key, other = keys
    blocker = BlockKey(b"swa-blocker")
    full, *swa = _hybrid_refs(0)
    for batch in ({head_key: [full]}, {victim: [full], blocker: swa}):
        handle = kvcr.deposit(batch)  # The victim spills head_key to G3.
        assert all(e.success for e in dict(_poll_until(kvcr, bool))[handle].values())
    with core._state_lock:  # Claim the victim before progress can retire it.
        head = (
            kvcr.fetch((head_key,), expected_layout=["full"])
            if fetch_head
            else kvcr.deposit({head_key: [full]})
        )
        hold = kvcr.fetch((victim,), expected_layout=["full"])
        claim = dict(kvcr.poll_completed())[hold][victim].release_handle
    behind = kvcr.deposit({other: swa})
    same_pool = kvcr.deposit({head_key: [full]})
    duplicate = kvcr.deposit({other: swa})  # Queued on the far side of same_pool.
    assert not _poll_until(
        kvcr, lambda _: core._block_record_map[victim].g3 is not None
    )
    assert kvcr.query((victim,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    policy = core._policy
    wrapped = patch.object(policy, "decide_ingest", wraps=policy.decide_ingest)
    with core._state_lock, wrapped as ingest:
        core._local_dram._resume_capacity_waiters()
    assert ingest.call_count <= 1  # Full pools only need the head retried.
    _invalidate(kvcr, (blocker,))  # Frees the swa slots; the full pool stays blocked.
    done = dict(_poll_until(kvcr, lambda done: len(done) == 2))
    assert done.keys() == {behind, duplicate} and all(
        res[other].success for res in done.values()
    )
    assert kvcr.release((claim,)) == [(claim, True)]
    done = dict(_poll_until(kvcr, lambda done: len(done) == 2))
    result = done[head][head_key]
    assert result.success and done[same_pool][head_key].success
    if fetch_head:
        assert kvcr.release([result.release_handle]) == [(result.release_handle, True)]
    assert kvcr.query((victim,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]


@pytest.mark.parametrize("retire_first", [False, True])
def test_partial_peer_read_racing_g3_retirement(tmp_path, retire_first) -> None:
    agent = _FakeG3Agent()
    kvcr, primary, local, (first, second, _) = _multi_pool_g3(
        tmp_path, agent=agent, deposits=1, partial_delivery_grace_ms=10
    )
    now = 0.0
    kvcr._core._clock = lambda: now
    agent.state = "PROC"
    deposit = kvcr.deposit({second: _hybrid_refs(1)})
    fetch = kvcr.fetch((first,), expected_layout=["full", "swa:a", "swa:b"])
    held = dict(_poll_until(kvcr, bool))[fetch][first].release_handle
    _wait_until(lambda: len(agent.transfers) == 2)
    if retire_first:
        agent.state = "DONE"
        assert not _poll_until(kvcr, lambda _: kvcr._core._g3.is_ready(first))
    # The framework can still serve the layer after the DRAM copy starts retiring.
    poll_pins = kvcr._core._poll_pin_results_callback
    kvcr._core._poll_pin_results_callback = lambda: [
        (request, ("pin", {first: _hybrid_refs(0)})) for request, _ in poll_pins()
    ]

    read = _decode_control_message(_start_write_message(1, first, target_agent="peer"))
    read["dst_descriptors"][0][0]["label"] = "swa:a"
    read["target_regions"] = kvcr._core._memory_regions
    kvcr._core.framework_control.incoming.append(msgspec.msgpack.encode(read))
    _poll_until(kvcr, lambda _: len(agent.transfers) == 3)
    expected_source = primary if retire_first else local
    assert agent.xfers[-1][1][0][0] == ctypes.addressof(expected_source["swa"])
    assert kvcr.release((held,)) == [(held, True)]
    agent.state = "DONE"
    assert dict(_poll_until(kvcr, bool))[deposit][second].success == retire_first
    if not retire_first:
        assert kvcr.query((first,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        now += kvcr._core.config.partial_delivery_grace_ms / 1000
        retry = kvcr.deposit({second: _hybrid_refs(1)})
        assert dict(_poll_until(kvcr, bool))[retry][second].success

    assert kvcr.query((first,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]


@pytest.mark.parametrize(
    "queued_deposit,submission", [(False, "PROC"), (True, "PROC"), (False, "ERR")]
)
def test_fetch_falls_back_to_g3_while_a_local_fill_is_discarding(
    tmp_path,
    queued_deposit,
    submission,
) -> None:
    class _StuckReadAgent(_FakeG3Agent):
        """Keep a G3 read in flight while its fill is discarded."""

        def __init__(self):
            super().__init__()
            self.stuck = True

        def _is_stuck_read(self, handle):
            return (
                self.stuck
                and self.xfers[handle - 1][0] == "READ"
                and self._xfer_backends.get(handle) == ("MOCK",)
            )

        def transfer(self, handle):
            result = super().transfer(handle)
            return submission if self._is_stuck_read(handle) else result

        def check_xfer_state(self, handle):
            return "PROC" if self._is_stuck_read(handle) else "DONE"

    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 2)
    primary.raw = b"a" * page_size + b"b" * page_size
    local = ctypes.create_string_buffer(page_size * 2)
    first, second = BlockKey(b"first"), BlockKey(b"second")
    third, other_key = BlockKey(b"third"), BlockKey(b"other")
    fourth = BlockKey(b"fourth")
    agent = _StuckReadAgent()
    policy = _MoveLocalToG3Policy()
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        policy=policy,
        slot_count=2,
        g3_slot_count=4,
        framework_regions=[_buffer_region(primary, page_size)],
    )

    assert _deposit(kvcr, first, 0).success
    assert _deposit(kvcr, second, 1).success
    assert _deposit(kvcr, third, 0).success
    assert _deposit(kvcr, fourth, 0).success
    _poll_until(kvcr, lambda _: kvcr._core._block_record_map[first].g3 is not None)
    policy.move = queued_deposit

    now = [0.0]
    kvcr._core._clock = lambda: now[0]
    fetch = kvcr.fetch((first,))
    if queued_deposit:
        # Public claims hold both spill victims until the waiters are queued.
        hold = kvcr.fetch((third,))
        claim = dict(kvcr.poll_completed())[hold][third].release_handle
        now[0] = 0.5
        other = kvcr.fetch((second,))
        deposit = kvcr.deposit({first: [_mem_descriptor(0)]})
        _poll_until(kvcr, lambda _: kvcr._core._block_record_map[third].g3 is not None)
        kvcr.release((claim,))
        hold = kvcr.fetch((fourth,))
        claim = dict(kvcr.poll_completed())[hold][fourth].release_handle
        _poll_until(kvcr, lambda _: kvcr._core._block_record_map[fourth].g3 is not None)
    result = dict(
        _poll_until(
            kvcr,
            lambda _: any(
                agent.xfers[handle - 1][0] == "READ" for handle in agent.transfers
            ),
        )
    )
    native_handle = next(
        handle for handle in agent.transfers if agent.xfers[handle - 1][0] == "READ"
    )
    now[0] = 1.1
    if fetch not in result:
        result.update(_poll_until(kvcr, lambda done: fetch in dict(done)))
    assert not result[fetch][first].success

    record = kvcr._core._block_record_map[first]
    assert record.local_dram.state is _LocalDramState.DISCARDING
    assert native_handle not in agent.released_xfers
    assert any(op.kind == "fill" for op in kvcr._core._g3._active.values())
    assert record.g3 is not None
    assert kvcr.query((first,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]

    # The abandoned fill still owns the slot, so the retry waits for it.
    retry = kvcr.fetch((first,))
    assert retry not in dict(kvcr.poll_completed())
    if queued_deposit:
        # Finishing the second spill must not fail the queued deposit early.
        kvcr.release((claim,))
        completed = kvcr.poll_completed()
        agent.stuck = False
        assert completed == []
        completed = dict(
            _poll_until(kvcr, lambda done: {other, deposit, retry} <= dict(done).keys())
        )
        assert completed[deposit][first].success
        assert completed[other][second].success
        assert completed[retry][first].release_handle is not None
        assert local.raw == primary.raw
        return
    # An unrelated spill must not fail this retry or be blocked behind it.
    policy.move = True
    other = kvcr.deposit({other_key: [_mem_descriptor(0)]})
    completed = dict(_poll_until(kvcr, lambda done: other in dict(done)))
    agent.stuck = False
    assert set(completed) == {other}
    assert completed[other][other_key].success
    retry_result = dict(_poll_until(kvcr, lambda done: retry in dict(done)))[retry][
        first
    ]
    assert retry_result.success and retry_result.release_handle is not None
    assert local.raw == b"a" * len(local)


def test_closing_a_pending_spill_retains_its_memory_and_file_registration(
    tmp_path,
) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 2)
    local = ctypes.create_string_buffer(page_size)
    first, second = BlockKey(b"first"), BlockKey(b"second")
    agent = _FakeG3Agent()
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        framework_regions=[_buffer_region(primary, page_size)],
    )

    assert _deposit(kvcr, first, 0).success
    agent.state = "PEND"
    kvcr.deposit({second: [_mem_descriptor(1)]})
    local_dram = kvcr._core._local_dram
    _poll_until(kvcr, lambda _: local_dram._pools._capacity_eviction_key == first)
    g3 = kvcr._core._g3
    op = next(iter(g3._active.values()))
    _poll_until(kvcr, lambda _: op.transfer_id is not None)
    assert not op.close(kvcr._core._progress)
    assert local_dram._pools._capacity_eviction_key == first
    assert first in kvcr._core._local_dram_sources_by_op[op.op_id]
    assert op.reservations
    registration = g3._file_registration
    with pytest.raises(RuntimeError, match="active transfers"):
        g3.close_progress()
    assert g3._file_registration == registration
    assert registration not in agent.deregistered
    agent.state = "DONE"

    _OPEN_KVCRS.remove(kvcr)
    kvcr.close()
    assert local_dram._pools._capacity_eviction_key is None
    assert registration in agent.deregistered


@pytest.mark.parametrize(
    ("abandon", "close_on_quiesced"), [(False, False), (True, False), (True, True)]
)
def test_timed_out_g3_delivery_retains_memory_until_native_completion(
    tmp_path,
    abandon,
    close_on_quiesced,
):
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 3)
    local = ctypes.create_string_buffer(page_size)
    first, second = BlockKey(b"first"), BlockKey(b"second")
    errors = []
    agent = _FakeG3Agent()

    def notify(error):
        errors.append(error)
        if close_on_quiesced and error.state == "quiesced":
            kvcr.close()

    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        framework_regions=[_buffer_region(primary, page_size)],
        on_resilience_event=notify,
    )
    assert _deposit(kvcr, first, 0).success
    assert _deposit(kvcr, second, 1).success
    now = [0.0]
    kvcr._core._clock = lambda: now[0]
    agent.state = "PEND"
    deliver = kvcr.deliver({first: [_mem_descriptor(2)]})
    g3 = kvcr._core._g3
    op = g3._active[("g3_deliver", deliver)]
    _poll_until(kvcr, lambda _: op.transfer_id is not None)
    native_handle = agent.transfers[-1]
    now[0] = 2.0
    assert _poll_until(kvcr, lambda _: op.failure_latched) == []
    assert errors == []
    if not abandon:
        # Native completion before abandonment must still report timeout failure.
        agent.state = "DONE"
        result = dict(_poll_until(kvcr, lambda done: deliver in dict(done)))
        assert not result[deliver][first].success
        assert errors == []
        return
    now[0] = 5.0
    result = dict(_poll_until(kvcr, lambda done: deliver in dict(done)))
    assert not result[deliver][first].success
    assert native_handle not in agent.released_xfers
    assert g3._active[op.op_id] is op
    assert op.claims[0].residency.claim_count == 1
    assert [error.state for error in errors] == ["uncertain"]
    assert errors[0].op_handle < 0
    assert errors[0].destination_owner == "framework"
    assert errors[0].destination_regions[0].element_index == 2
    assert kvcr.poll_completed() == []
    agent.state = "DONE"
    assert _poll_until(kvcr, lambda _: op.op_id not in g3._active) == []
    assert agent.released_xfers.count(native_handle) == 1
    assert op.claims[0].residency.claim_count == 0
    assert [error.state for error in errors] == ["uncertain", "quiesced"]
    assert errors[0].op_handle == errors[1].op_handle
    if close_on_quiesced:
        assert kvcr._core._closed and kvcr._core.is_quiescent()


def test_waiting_g3_fetch_obeys_original_deadline(tmp_path) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 2)
    local = ctypes.create_string_buffer(page_size)
    first, second = BlockKey(b"first"), BlockKey(b"second")
    agent = _FakeG3Agent()
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        framework_regions=[_buffer_region(primary, page_size)],
    )

    assert _deposit(kvcr, first, 0).success
    assert _deposit(kvcr, second, 1).success
    now = [0.0]
    kvcr._core._clock = lambda: now[0]
    agent.state = "PROC"
    fetch = kvcr.fetch((first,))
    now[0] = 2.0

    result = dict(kvcr.poll_completed())
    assert fetch in result and not result[fetch][first].success
    # Progress may have submitted the spill before the clock advanced.
    agent.state = "DONE"
    _poll_until(kvcr, lambda _: not _has_outstanding_operations(kvcr))
    assert kvcr.query((first,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    assert kvcr.query((second,)) == [(QueryStatus.MISS, None)]
