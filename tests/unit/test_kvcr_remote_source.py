# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""KVCR remote framework-DRAM source-side tests."""

import ctypes
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import msgspec
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    FakeTelemetryStats,
    PendingPrimaryPinning,
    _buffer_region,
    _decode_control_message,
    _decode_notif,
    _has_outstanding_operations,
    _hold_transfers,
    _invalidate,
    _mem_descriptor,
    _new_kvcr,
    _op_entries,
    _poll_until,
    _recovered_record,
    _start_write_message,
    _wait_until,
)
from nixl import nixlRemoteDisconnectError

from kvcr import (
    DURATION_METRIC,
    TRANSFER_BLOCKS_METRIC,
    TRANSFER_BYTES_METRIC,
    UNSERVED_BLOCKS_METRIC,
)
from kvcr.backends import remote_fw_dram as remote_fw_dram_module
from kvcr.backends.local_dram_pools import _LocalDramResidency, _LocalDramState
from kvcr.backends.remote_fw_dram import _RemoteFWDram
from kvcr.backends.remote_ops import (
    _CONTROL_DECODER,
    _failed_result,
    _Invalidate,
    _TargetMetadata,
)
from kvcr.backends.remote_sources import _FwMemResidency, _RemoteSources, _SourcePinOp
from kvcr.config import KVCRConfig, LocalDramOptions
from kvcr.policy import FIFOPolicy
from kvcr.runtime.core import _BlockRecord, _KVCRCore
from kvcr.runtime.progress import (
    _IDLE_WAIT_SECONDS,
    _STOP,
    _DeliveryBatch,
    _TransferRef,
    _wait_for_wake,
)
from kvcr.service.recovery_journal import install_recovery_records
from kvcr.types import (
    BlockKey,
    OpEntryResult,
    OpEntryStatus,
    PinHandle,
    PinRequestId,
    QueryStatus,
    RegionDescriptor,
)


@pytest.mark.parametrize("second", [123, ValueError("encoding failed")])
def test_resolve_hashes_after_deposit_and_invalidation(second):
    policy = FIFOPolicy()
    adapter = Mock(encode_to_router=Mock(side_effect=(123, second)))
    kvcr, agent, _, _ = _dram_source(32, key_adapter=adapter, policy=policy)
    at_remove = []
    policy.on_remove = lambda meta: at_remove.append(kvcr._core.resolve_hashes((123,)))
    agent.state = "DONE"
    for key in (b"a", b"b"):
        kvcr.deposit({key: [_mem_descriptor(end_point_name="source")]})
        _poll_until(kvcr, bool)
    unique, shared = ({(("",), (16,)): {b"a": 123}}, {}), ({}, {123: "ambiguous_hash"})
    assert kvcr._core.resolve_hashes((123,)) == (shared if second == 123 else unique)
    _invalidate(kvcr, (b"b",))
    kvcr.poll_completed()
    _invalidate(kvcr, (b"a",))
    assert kvcr._core.resolve_hashes((123,)) == ({}, {123: "source_not_transferable"})
    kvcr.poll_completed()
    assert at_remove == [unique, ({}, {123: "not_found"})]


@pytest.mark.parametrize("level", [logging.DEBUG, logging.INFO])
@pytest.mark.parametrize("custom_argument", [False, True])
@pytest.mark.parametrize(
    "result,reason",
    [
        ((None, {}), "invalid framework pin result"),
        (("pin", {}), "request_pin returned incomplete descriptors"),
        (("pin", {b"key": None}), "framework_pin_empty keys=1"),
        (("pin", {b"key": []}), "descriptor normalization or installation failed"),
    ],
)
def test_framework_pin_rejection_diagnostic(
    result, reason, level, custom_argument, caplog
):
    caplog.set_level(level, logger="kvcr.runtime.core")
    remote = Mock()
    argument = "private callback data"
    if custom_argument:
        argument = MagicMock()
        argument.__eq__.return_value = True
        argument.__str__.return_value = "private callback data"
    remote._kvcr._normalize_descriptors.side_effect = ValueError(argument)
    rejected = reason != "framework_pin_empty keys=1"
    assert _RemoteSources._install_framework_pin(remote, [b"key"], result) == (
        None,
        rejected,
    )
    remote._discard_pin_result.assert_called_once_with(result, [b"key"])
    assert (reason in caplog.text) == (level == logging.DEBUG)
    assert "private callback data" not in caplog.text
    if custom_argument:
        argument.__eq__.assert_not_called()
        argument.__str__.assert_not_called()


def _write_probe_message(op_handle: int, incarnation=None) -> bytes:
    return msgspec.msgpack.encode(
        {
            "type": "write_probe",
            "source_incarnation": incarnation,
            "op_handle": op_handle,
            "target_agent": "target",
            "sender_control_endpoint": "tcp://target:1",
            "source_control_endpoint": "tcp://source:1",
        }
    )


@pytest.mark.parametrize(
    "keys,completed_indices,source_case,unserved,expected",
    [
        ([b"local"], [0], "ready", {}, "success"),
        (
            [b"missing", b"local", b"absent"],
            [1],
            "ready",
            {"not_resident": [0, 2]},
            "partial",
        ),
        ([b"missing"], [], "ready", {"not_resident": [0]}, "miss"),
        ([b"local"], [], "no_local", {"not_resident": [0]}, "miss"),
        ([b"local"], [], "key_layout", {"layout_mismatch": [0]}, "failed"),
        ([b"local"], [], "requested_labels", {"layout_mismatch": [0]}, "failed"),
    ],
)
def test_framework_pinning_disabled(
    keys, completed_indices, source_case, unserved, expected, kvcr_caplog
):
    kvcr_caplog.set_level(logging.DEBUG, logger="kvcr.backends.local_dram_pools")
    pinning = SimpleNamespace(
        request_pin=None,
        poll_pin_results=None,
        release_pin=None,
    )
    memory = ctypes.create_string_buffer(b"a" * 16, 16)
    local = ctypes.create_string_buffer(16)
    agent, control = FakeNixlAgent(), FakeBytesControl()
    source = _new_kvcr(
        agent,
        pinning,
        control,
        KVCRConfig(
            nixl_agent_name="source", pool_layouts=[("", 16)], enable_telemetry=True
        ),
        name="source",
        framework_regions=[_buffer_region(memory, 16)],
        local_dram=(
            None
            if source_case == "no_local"
            else LocalDramOptions([("", ctypes.addressof(local), 16)])
        ),
    )
    agent.state = "DONE"
    if source_case != "no_local":
        with patch.object(
            agent, "make_prepped_xfer", side_effect=RuntimeError("failed")
        ):
            failed = source.deposit(
                {b"missing": [_mem_descriptor(end_point_name="source")]}
            )
            assert _poll_until(source, bool) == [
                (failed, _op_entries({b"missing": False}))
            ]
        deposit = source.deposit({b"local": [_mem_descriptor(end_point_name="source")]})
        assert _poll_until(source, bool) == [(deposit, _op_entries({b"local": True}))]
    request = msgspec.msgpack.decode(_start_write_message(12, *keys))
    if source_case == "key_layout":
        request["key_layout"] = ["", ":other"]
    elif source_case == "requested_labels":
        request["target_regions"] = ({":*": _buffer_region(memory, 16, ":*")}, {})
        request["dst_descriptors"] = [[_TransferRef("target", 0, ":other")]]
    with source._core._state_lock:
        control.incoming.append(msgspec.msgpack.encode(request))
        _wait_until(lambda: len(agent.xfers) == 2 or bool(agent.sent_notifs))
    notification = agent.xfers[-1][5] if completed_indices else agent.sent_notifs[0][1]
    assert _decode_notif(notification) == {
        "type": "write_done",
        "op_handle": 12,
        "success": True,
        "completed_indices": completed_indices,
        **({"unserved": unserved} if unserved else {}),
    }
    if completed_indices:
        assert agent.xfers[-1][3] == [(128 + 16 * completed_indices[0], 16, 0)]
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    records = source.get_stats().records
    # The source labels its own view: a layout mismatch is its fault, a block it
    # does not hold is a miss. Undelivered blocks are counted on the target only.
    assert ("source_write", expected) in {
        labels for _, name, _, labels in records if name == DURATION_METRIC
    }
    assert not any(name == UNSERVED_BLOCKS_METRIC for _, name, _, _ in records)
    source.close()
    assert "framework pin result polling failed" not in kvcr_caplog.text
    assert ("start_write layout mismatch" in kvcr_caplog.text) == (
        source_case in ("key_layout", "requested_labels")
    )


def _dram_source(size=16, *, pinning=None, framework_size=None, **kwargs):
    """Source with one local DRAM buffer and optional framework pinning."""
    memory = ctypes.create_string_buffer(framework_size or size)
    local = ctypes.create_string_buffer(size)
    agent, control = FakeNixlAgent(), FakeBytesControl()
    source = _new_kvcr(
        agent,
        pinning
        or SimpleNamespace(request_pin=None, poll_pin_results=None, release_pin=None),
        control,
        name="source",
        framework_regions=[_buffer_region(memory, 16)],
        local_dram=LocalDramOptions([("", ctypes.addressof(local), size)]),
        **kwargs,
    )
    return source, agent, control, (memory, local)


def test_capacity_callback_evicts_a_just_completed_fill():
    events, nested = [], []
    ref = _mem_descriptor(end_point_name="source")
    source, agent, control, _memory = _dram_source(
        48,
        config=KVCRConfig("source", [("", 16)], capacity_low_watermark_percent=50),
        inventory_sink=events.append,
        capacity_needed_callback=lambda _: nested.append(source.deposit({b"c": [ref]})),
    )
    install_recovery_records(
        source._core,
        {k: _recovered_record(g2=[("", i)]) for i, k in enumerate((b"x", b"y"))},
    )
    agent.state = "DONE"
    writer = source.deposit({b"a": [ref]})
    dram = source._core._local_dram
    finish = dram._finish_copy

    def finish_with_readers(copy):
        if copy.ordered_keys != (b"a",):
            return finish(copy)
        # Hold the other two slots between pressure checks. Once A is ready,
        # it is the only victim the capacity callback can choose for C.
        with patch.object(agent, "state", "PROC"):
            control.incoming.append(
                _start_write_message(12, b"x", b"y", target_agent="peer")
            )
            _wait_until(lambda: len(agent.transfers) == 2)
            finish(copy)

    with patch.object(dram, "_finish_copy", side_effect=finish_with_readers):
        rows = dict(_poll_until(source, lambda rows: len(rows) == 2))
    [replacement] = nested
    assert rows[writer][b"a"].success and rows[replacement][b"c"].success
    assert source.query([b"a"]) == [(QueryStatus.MISS, None)]
    assert [event.removed for event in events if b"a" in event.keys] == [False, True]


@pytest.mark.parametrize(
    "keys,invalid_index,invalid_pool,accepted,validated",
    [
        (2, 0, "", True, 1),  # Invalid destination belongs to a missing key.
        (2, 1, "", False, 1),
        (2, 0, "unknown", True, 1),
        (1, 0, "unknown", False, 0),  # Nothing claimed: whole request is checked.
    ],
)
def test_pinless_write_validates_only_claimed_destinations(
    keys, invalid_index, invalid_pool, accepted, validated, kvcr_caplog
):
    kvcr_caplog.set_level(logging.DEBUG, logger="kvcr.runtime.core")
    source, agent, control, _memory = _dram_source()
    agent.state = "DONE"
    deposit = source.deposit({b"local": [_mem_descriptor(end_point_name="source")]})
    assert _poll_until(source, bool) == [(deposit, _op_entries({b"local": True}))]
    residency = source._core._block_record_map[b"local"].local_dram
    payload = msgspec.msgpack.decode(
        _start_write_message(12, b"local", target_agent="target")
    )
    payload["keys"] = [b"missing", b"local"][:keys]
    rows = [(_TransferRef("target", i),) for i in range(keys)]
    rows[invalid_index] = (_TransferRef("target", 1024, invalid_pool),)
    if invalid_pool:
        payload["dst_descriptors"] = rows
    else:
        payload["dst_descriptors"] = {
            "endpoint": "target",
            "labels": [""],
            "indices": [ref.element_index for (ref,) in rows],
        }
    with patch.object(
        source._core, "_validate_descriptors", wraps=source._core._validate_descriptors
    ) as validate:
        with source._core._state_lock:
            control.incoming.append(msgspec.msgpack.encode(payload))
            _wait_until(
                lambda: (
                    len(agent.xfers) == 2
                    or bool(agent.sent_notifs)
                    or source._core._progress._failure is not None
                )
            )
            source._core._progress.raise_if_failed()
        notification = agent.xfers[-1][5] if accepted else agent.sent_notifs[-1][1]
        decoded = _decode_notif(notification)
        assert decoded["success"] is accepted
        if not accepted:
            # The target reports the refusal under its own reason, not a bare failure.
            assert decoded["reason"] == "invalid_result"
            assert _failed_result("invalid_result") == OpEntryResult(
                OpEntryStatus.FAILED, reason="invalid_result"
            )
        assert [call.args[0] for call in validate.call_args_list] == [rows[validated]]
        assert len(agent.xfers) == (2 if accepted else 1)  # Deposit [+ one WRITE].
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    assert residency.source_readers == 0


def test_pinless_write_refused_when_validation_expires_a_deadline():
    source, agent, control, _memory = _dram_source()
    agent.state = "DONE"
    deposit = source.deposit({b"local": [_mem_descriptor(end_point_name="source")]})
    assert _poll_until(source, bool) == [(deposit, _op_entries({b"local": True}))]
    residency = source._core._block_record_map[b"local"].local_dram
    stalled_for = 0.0
    validate = source._core._validate_descriptors
    clock = source._core._clock

    def slow_validate(*args, **kwargs):
        nonlocal stalled_for
        validate(*args, **kwargs)
        stalled_for = 3600.0  # Validation consumed the request's remaining budget.

    with (
        patch.object(source._core, "_clock", lambda: clock() + stalled_for),
        patch.object(source._core, "_validate_descriptors", slow_validate),
    ):
        control.incoming.append(
            _start_write_message(12, b"local", target_agent="target")
        )
        _poll_until(source, lambda _: bool(agent.sent_notifs))
    assert not _decode_notif(agent.sent_notifs[-1][1])["success"]
    assert len(agent.xfers) == 1  # Only the deposit; no native WRITE.
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    assert residency.source_readers == 0


def test_pending_pinless_source_validates_before_native_submission():
    source, agent, control, _memory = _dram_source(32)
    source.deposit(
        {b"pending": [_mem_descriptor(i, end_point_name="source") for i in range(2)]}
    )
    _wait_until(lambda: len(agent.xfers) == 1)
    backend = source._core._remote_fw_dram
    bad = [_TransferRef("target", 0), _TransferRef("foreign", 1)]
    good = [_TransferRef("target", 0), _TransferRef("target", 1)]
    payload = msgspec.msgpack.decode(
        _start_write_message(12, b"pending", target_agent="target")
    )
    # Op 12 is invalid for the block it selects; op 13 only has an invalid
    # destination for a key the source does not hold, so it is not inspected.
    payload["dst_descriptors"] = [bad]
    refused = msgspec.msgpack.encode(payload)
    payload.update(op_handle=13, keys=[b"missing", b"pending"])
    payload["dst_descriptors"] = [bad, good]
    accepted = msgspec.msgpack.encode(payload)
    with patch.object(
        source._core, "_validate_descriptors", wraps=source._core._validate_descriptors
    ) as validate:
        control.incoming.extend([refused, accepted])
        # Wait until both are queued behind the filling block, then poll more:
        # a queued op must not validate while it waits.
        _poll_until(source, lambda _: len(backend._sources._source_pin_ops) == 2)
        for _ in range(5):
            source.poll_completed()
        assert validate.call_count == 0
        agent.state = "DONE"
        _poll_until(source, lambda _: bool(agent.sent_notifs) and len(agent.xfers) == 2)
        # Op 12 is refused; op 13 reaches a native write (its success notification
        # rides on that write, not on sent_notifs).
        assert [_decode_notif(n)["op_handle"] for _, n in agent.sent_notifs] == [12]
        assert not _decode_notif(agent.sent_notifs[0][1])["success"]
        assert validate.call_count == 2  # Once per op, after selection.
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    assert source._core._block_record_map[b"pending"].local_dram.claim_count == 0


@pytest.mark.parametrize("transfer_state,recovered", [("PROC", False), ("DONE", True)])
def test_local_source_starts_inline_and_holds_its_slot(transfer_state, recovered):
    primary = ctypes.create_string_buffer(b"a" * 16, 16)
    parts = ctypes.create_string_buffer(b"b" * 16 + b"c" * 16, 32)
    memory = ctypes.create_string_buffer(48)
    descriptors = [
        _mem_descriptor(i, label=label, end_point_name="source")
        for i, label in ((0, ""), (0, ":b"), (1, ":c"))
    ]
    agent, pinning, control = FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl()
    callbacks = []
    source = _new_kvcr(
        agent,
        pinning,
        control,
        KVCRConfig(
            nixl_agent_name="source",
            pool_layouts=[("", 16)],
            capacity_low_watermark_percent=100,
        ),
        name="source",
        framework_regions=[
            _buffer_region(primary, 16),
            _buffer_region(parts, 16, ":*"),
        ],
        local_dram=LocalDramOptions([("", ctypes.addressof(memory), len(memory))]),
        capacity_needed_callback=lambda request: callbacks.append(
            (threading.get_ident(), request)
        ),
    )
    key = BlockKey(b"local")
    try:
        agent.state = "DONE"
        if recovered:
            memory.raw = primary.raw + parts.raw
            install_recovery_records(
                source._core,
                {
                    key: _BlockRecord(
                        local_dram=_LocalDramResidency(
                            [("", 0), (":b", 1), (":c", 2)],
                            _LocalDramState.READY,
                            refs=tuple(
                                _TransferRef("old-agent", i, label, framework=False)
                                for i, label in enumerate(("", ":b", ":c"))
                            ),
                        )
                    )
                },
            )
        else:
            deposit = source.deposit(
                {key: [descriptors[0], descriptors[2]]},
                expected_layout=["", ":b", ":c"],
            )
            assert _poll_until(source, bool) == [(deposit, _op_entries({key: True}))]
        prior_transfers = len(agent.xfers)
        residency = source._core._block_record_map[key].local_dram
        assert residency.indices_by_label == {"": 0, ":b": 1, ":c": 2}
        request = msgspec.msgpack.decode(_start_write_message(12, key))
        request.update(
            target_regions=(
                {
                    label: RegionDescriptor(
                        addr=4096 + i * 16,
                        size=16,
                        mem_type="VRAM",
                        device_Id=7,
                        label=label,
                    )
                    for i, label in enumerate((":*", ""))
                },
                {},
            ),
            dst_descriptors=[
                [_TransferRef("target", 0, label) for label in (":c", "")]
            ],
        )
        if not recovered:
            # Ready pieces still read through the caller until the block is complete.
            control.incoming.extend(
                [
                    msgspec.msgpack.encode(dict(request, op_handle=11)),
                    _write_probe_message(99),
                ]
            )
            _wait_until(lambda: bool(control.sent))
            assert len(agent.xfers) == prior_transfers
            _poll_until(
                source,
                lambda _: (
                    len(agent.released_xfers) == prior_transfers + 1
                    and not _has_outstanding_operations(source)
                ),
            )
            assert [
                ctypes.string_at(addr, size) for addr, size, _ in agent.xfers[-1][1]
            ] == [b"c" * 16, b"a" * 16]
            deposit = source.deposit({key: descriptors[1:2]})
            assert _poll_until(source, bool) == [(deposit, _op_entries({key: True}))]
            prior_transfers = len(agent.xfers)
        callbacks.clear()
        agent.state = transfer_state
        with (
            # A resident-source request must not re-enter the submission queue.
            patch.object(source._core._progress, "submit", side_effect=AssertionError),
            source._core._state_lock,
        ):
            control.incoming.append(msgspec.msgpack.encode(request))
            _wait_until(lambda: len(agent.xfers) == prior_transfers + 1)
        if transfer_state == "PROC":
            assert residency.source_readers == 1

        # The peer request must be served without another caller-side poll.
        assert residency.claim_count == 0
        assert [
            ctypes.string_at(addr, size) for addr, size, _ in agent.xfers[-1][1]
        ] == [
            b"c" * 16,
            b"a" * 16,
        ]
        assert agent.xfers[-1][3] == [(4096, 16, 7), (4112, 16, 7)]
        assert pinning.searches == []
        assert not source._core._remote_fw_dram._sources._source_pin_ops
        assert callbacks == []
        if transfer_state == "PROC":
            assert list(source.poll_completed()) == []
            assert callbacks == [(threading.get_ident(), [("", 3)])]

        agent.state = "DONE"
        _wait_until(lambda: len(agent.released_xfers) == prior_transfers + 1)
        assert _poll_until(source, lambda _: residency.source_readers == 0) == []
        assert not source._core._local_dram_sources_by_op

        # The caller-queued path reuses the same parts without pinning the framework.
        request["op_handle"] = 13
        agent.state = "PROC"
        with patch.object(
            source._core._remote_fw_dram, "_try_local_source_write", return_value=False
        ):
            control.incoming.append(msgspec.msgpack.encode(request))
            _poll_until(source, lambda _: len(agent.transfers) == prior_transfers + 2)
            assert _invalidate(source, (key,)) == (key,)
            agent.state = "DONE"
            _poll_until(
                source,
                lambda _: (
                    len(agent.released_xfers) == prior_transfers + 2
                    and residency.claim_count == 0
                ),
            )
        assert agent.xfers[-1][1] == agent.xfers[-2][1]
        assert pinning.searches == []
    finally:
        agent.state = "DONE"
        source.close()


def test_pending_invalidation_allows_other_evictions_and_framework_fallback():
    primary, local = ctypes.create_string_buffer(32), ctypes.create_string_buffer(48)
    parts = ctypes.create_string_buffer(32)
    agent, control = FakeNixlAgent(), FakeBytesControl()
    pinning = PendingPrimaryPinning()
    source = _new_kvcr(
        agent,
        pinning,
        control,
        KVCRConfig("target", [("", 16)], partial_delivery_grace_ms=10),
        framework_regions=[
            _buffer_region(primary, 16),
            _buffer_region(parts, 16, ":*"),
        ],
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
    )
    agent.state = "DONE"
    key = BlockKey(b"layers")
    control.incoming.append(_start_write_message(1, key, target_agent="peer"))
    _poll_until(source, lambda _: bool(pinning.pending))

    # Fill all three slots while the framework pin is pending.
    deposit = source.deposit({key: [_mem_descriptor(), _mem_descriptor(1, ":tail")]})
    assert dict(_poll_until(source, bool))[deposit][key].success
    other = source.deposit({b"other": [_mem_descriptor()]})
    assert dict(_poll_until(source, bool))[other][b"other"].success
    assert _invalidate(source, (key,)) == (key,)

    # Rescoring must leave only the other key eligible for eviction.
    source.align_sequence([key])
    extra = source.deposit({b"new": [_mem_descriptor(1)]})
    assert dict(_poll_until(source, bool))[extra][b"new"].success
    assert source.query((b"other",)) == [(QueryStatus.MISS, None)]

    pinning.complete(0)
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    assert agent.xfers[-1][1] == [(ctypes.addressof(primary), 16, 0)]
    assert pinning.unpins == ["pin"]


def test_partial_delivery_grace_is_shared_across_overlapping_reads():
    pinning = PendingPrimaryPinning()
    key = BlockKey(b"layers")
    removals = []
    source, agent, control, _memory = _dram_source(
        32,
        pinning=pinning,
        config=KVCRConfig(
            "source",
            [("", 16)],
            partial_delivery_grace_ms=20,
            capacity_low_watermark_percent=50,
        ),
        capacity_needed_callback=lambda _: removals.append(_invalidate(source, (key,))),
    )
    pools = source._core._local_dram._pools
    install_recovery_records(
        source._core, {key: _recovered_record(g2=[("", 0), (":tail", 1)])}
    )
    now = 0.0
    source._core._clock = lambda: now
    agent.state = "DONE"
    control.incoming.append(
        _start_write_message(1, key, b"missing", target_agent="peer")
    )
    _poll_until(source, lambda _: bool(pinning.pending))
    assert removals == [()]  # Already protected when the capacity callback ran.

    # One read finishes while the other waits for a framework pin on a different key.
    control.incoming.append(_start_write_message(2, key, target_agent="peer"))
    _poll_until(
        source, lambda _: len(agent.transfers) == 1 and not pools.source_operations
    )
    now = 0.030
    assert not _invalidate(source, (key,))
    agent.state = "PROC"
    pinning.complete(0, missing_indices=(0,))
    _poll_until(source, lambda _: len(agent.xfers) == 2)
    now = 0.060  # The write itself outlasts the configured grace.
    agent.state = "DONE"
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    now = 0.075
    assert pools._evictable.score(key) is None
    assert pools.telemetry_state()["local_g2_evictable_slots"] == 0
    assert not _invalidate(source, (key,))

    # A read at 75 ms renews the existing deadline from 80 to 95 ms.
    control.incoming.append(_start_write_message(3, key, target_agent="peer"))
    _poll_until(
        source,
        lambda _: len(agent.transfers) == 3 and not _has_outstanding_operations(source),
    )
    now = 0.081
    assert not _invalidate(source, (key,))
    now = 0.096
    source.poll_completed()
    assert pools.telemetry_state()["local_g2_evictable_slots"] == 2
    assert _invalidate(source, (key,)) == (key,)


@pytest.mark.parametrize(
    "first_piece_ready,mixed,framework_pinning",
    [(False, False, False), (True, False, False), (True, True, True)],
)
@pytest.mark.parametrize("timeout", [False, True])
def test_local_source_waits_for_declared_pieces(
    first_piece_ready, timeout, mixed, framework_pinning, caplog, request
) -> None:
    primary = ctypes.create_string_buffer(b"a" * 16 + b"b" * 16, 32)
    pinned = ctypes.create_string_buffer(16)
    local = ctypes.create_string_buffer(32)
    agent, pinning, control = FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl()
    if not framework_pinning:
        pinning.request_pin = pinning.poll_pin_results = None
        pinning.release_pin = pinning.cancel_pin_request = None
    request.addfinalizer(lambda: setattr(agent, "state", "DONE"))
    source = _new_kvcr(
        agent,
        pinning,
        control,
        name="source",
        framework_regions=[
            _buffer_region(pinned, 16),
            _buffer_region(primary, 16, ":*"),
        ],
        local_dram=LocalDramOptions([("", ctypes.addressof(local), 32)]),
    )
    now = 0.0
    source._core._clock = lambda: now
    backend = source._core._remote_fw_dram
    key = BlockKey(b"partial")
    layout = [":a", ":b"]
    first = source.deposit(
        {key: [_mem_descriptor(0, label=":a", end_point_name="source")]},
        expected_layout=layout + ["!peer:c"],
    )
    _wait_until(lambda: len(agent.xfers) == 1)
    if first_piece_ready:
        agent.state = "DONE"
        assert dict(_poll_until(source, bool))[first][key].success
        agent.state = "PROC"

    message = msgspec.msgpack.decode(_start_write_message(12, key))
    rejected = (BlockKey(b"wrong-before"), BlockKey(b"wrong-after")) if mixed else ()
    keys = [rejected[0], key, rejected[1]] if mixed else [key]
    target = ctypes.create_string_buffer(32 * len(keys))
    message.update(
        keys=keys,
        key_layout=layout + ["peer:c"],
        target_regions=({":*": _buffer_region(target, 16, ":*")}, {}),
        dst_descriptors=[
            [
                _TransferRef("target", i, label)
                for i, label in enumerate(layout, 2 * row)
            ]
            for row in range(len(keys))
        ],
    )
    control.incoming.append(msgspec.msgpack.encode(message))
    _poll_until(source, lambda _: bool(backend._sources._source_pin_ops))
    assert len(agent.xfers) == 1
    residency = source._core._block_record_map[key].local_dram
    producer_claims = int(not first_piece_ready)
    if mixed:
        _poll_until(
            source,
            lambda _: pinning.searches and not backend._sources._pending_pin_ops,
        )
        assert pinning.unpins == ["pin"]
        for rejected_key in rejected:
            assert rejected_key not in source._core._block_record_map
        for _ in range(3):
            assert source.poll_completed() == []
    assert residency.claim_count == producer_claims + 1

    if timeout:
        now = 2.0
        _poll_until(source, lambda _: bool(agent.sent_notifs))
        notification = agent.sent_notifs[-1][1]
        _poll_until(source, lambda _: not source._core._local_dram_sources_by_op)
        assert residency.claim_count == producer_claims
        assert len(agent.xfers) == 1
        agent.state = "DONE"
        _poll_until(source, lambda _: not _has_outstanding_operations(source))
    else:
        second = source.deposit(
            {key: [_mem_descriptor(1, label=":b", end_point_name="source")]}
        )
        _wait_until(lambda: len(agent.xfers) == 2)
        agent.state = "DONE"
        completed = dict(
            _poll_until(source, lambda _: not _has_outstanding_operations(source))
        )
        assert completed[second][key].success
        assert len(agent.xfers) == 3
        assert [
            ctypes.string_at(addr, size) for addr, size, _ in agent.xfers[-1][1]
        ] == [b"a" * 16, b"b" * 16]
        notification = agent.xfers[-1][5]
        assert _decode_notif(notification)["completed_indices"] == [1 if mixed else 0]
    assert _decode_notif(notification)["success"] is not timeout
    assert not backend._sources._source_pin_ops
    assert not source._core._local_dram_sources_by_op
    assert residency.claim_count == 0
    assert pinning.searches == ([rejected] if mixed else [])
    # One warning per operation, without key bytes.
    assert [
        record.args[1]
        for record in caplog.records
        if "start_write layout mismatch" in record.message
    ] == ([len(rejected)] if rejected else [])


@pytest.mark.parametrize(
    "outcome", ["write", "framework", "deadline", "cancel", "route", "shutdown"]
)
def test_local_source_retries_after_reader_contention(monkeypatch, outcome):
    memory = ctypes.create_string_buffer(16)
    primary = ctypes.create_string_buffer(16)
    descriptor = _mem_descriptor(end_point_name="source")
    agent, pinning, control = FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl()
    # Lets the idle progress thread back off, as it does with a real channel.
    control.wait_for_input = _wait_for_wake
    if outcome != "framework":
        pinning.request_pin = pinning.poll_pin_results = None
        pinning.release_pin = pinning.cancel_pin_request = None
    source = _new_kvcr(
        agent,
        pinning,
        control,
        name="source",
        local_dram=LocalDramOptions([("", ctypes.addressof(memory), len(memory))]),
        framework_regions=[_buffer_region(primary, 16)],
    )
    now = 0.0
    source._core._clock = lambda: now
    local = source._core._local_dram._pools
    backend = source._core._remote_fw_dram
    progress = source._core._progress
    waits: list[float] = []
    attempts: list[object] = []
    wait_for_work, acquire_readers = progress._wait_for_work, local.acquire_readers

    def record_wait(timeout: float) -> None:
        waits.append(timeout)
        wait_for_work(timeout)

    def record_attempt(*args, **kwargs):
        attempts.append(args)
        return acquire_readers(*args, **kwargs)

    monkeypatch.setattr(progress, "_wait_for_work", record_wait)
    monkeypatch.setattr(local, "acquire_readers", record_attempt)
    key = BlockKey(b"local")
    requested_key = BlockKey(b"framework-only") if outcome == "framework" else key
    try:
        agent.state = "DONE"
        deposit = source.deposit({key: [descriptor]})
        assert _poll_until(source, bool) == [(deposit, _op_entries({key: True}))]
        agent.state = "PROC"
        with local._source_state.lock:
            control.incoming.extend(
                [
                    _start_write_message(12, requested_key, target_agent="target"),
                    _write_probe_message(99),
                ]
            )
            _wait_until(
                lambda: any(
                    _decode_control_message(raw).get("type") == "write_probe_ack"
                    for _, raw in control.sent
                )
            )
            _wait_until(lambda: bool(backend._pending_local_sources))
            if outcome == "write":
                # Releasing the lock sends no wakeup, so contended retries must keep
                # the loop polling instead of backing off past the deadline.
                waits.clear()
                retried = len(attempts)
                _wait_until(lambda: len(attempts) >= retried + 3)
                assert waits and all(wait <= _IDLE_WAIT_SECONDS for wait in waits)
            assert len(agent.xfers) == 1
            assert source._core._block_record_map[key].local_dram.claim_count == 0
            if outcome == "deadline":
                now = 2.0
            elif outcome == "cancel":
                control.incoming.append(_write_probe_message(12))
            elif outcome == "route":
                backend._route_generation["target"] = 1
            elif outcome == "shutdown":
                source._core._progress._submissions.put(_STOP)
            if outcome not in ("write", "framework"):
                _wait_until(lambda: bool(agent.sent_notifs))
                assert _decode_notif(agent.sent_notifs[0][1]) == {
                    "type": "write_done",
                    "op_handle": 12,
                    "success": False,
                    "reason": {
                        "deadline": "deadline",
                        "cancel": "cancelled",
                        "route": "route_changed",
                        "shutdown": "shutdown",
                    }[outcome],
                }
                assert len(agent.xfers) == 1

        # Ready local sources retry without another caller-side poll.
        if outcome == "write":
            _wait_until(lambda: len(agent.xfers) == 2)
            assert source._core._block_record_map[key].local_dram.source_readers == 1
            assert local.telemetry_state()["local_g2_evictable_slots"] == 0
        elif outcome == "framework":
            assert _poll_until(source, lambda _: len(agent.xfers) == 2) == []
        assert pinning.searches == (
            [(requested_key,)] if outcome == "framework" else []
        )
        agent.state = "DONE"
        _poll_until(source, lambda _: not _has_outstanding_operations(source))
        assert len(agent.xfers) == (2 if outcome in ("write", "framework") else 1)
        assert pinning.unpins == (["pin"] if outcome == "framework" else [])
        assert source._core._outstanding_operations == 0
        assert source._core._block_record_map[key].local_dram.claim_count == 0
    finally:
        agent.state = "DONE"
        source.close()
    assert not backend._pending_local_sources
    if outcome not in ("write", "framework"):
        assert (
            sum(_decode_notif(raw)["op_handle"] == 12 for _, raw in agent.sent_notifs)
            == 1
        )


@pytest.mark.parametrize(
    "remaining_ms,source_timeout_ms", [(100, 10_000), (10_000, 100)]
)
@pytest.mark.parametrize("pin_before_deadline", [True, False])
def test_kvcr_start_write_respects_framework_pin_deadline(
    pin_before_deadline: bool,
    remaining_ms: int,
    source_timeout_ms: int,
    caplog,
) -> None:
    """Receipt starts the smaller budget, including owner and framework-pin waits."""
    caplog.set_level(logging.DEBUG, logger="kvcr.runtime.core")
    source_agent = FakeNixlAgent(metadata=b"source-md")
    pinning = PendingPrimaryPinning()
    control = FakeBytesControl()
    source = _new_kvcr(
        source_agent,
        pinning,
        control,
        KVCRConfig(
            nixl_agent_name="source",
            pool_layouts=[("", 16)],
            operation_timeout_ms=source_timeout_ms,
            abandon_timeout_ms=20_000,
        ),
        name="source",
    )
    now = 0.05  # Handling starts 50 ms after the transport received the request.
    source._core._clock = lambda: now
    control._clock = lambda: 0.0
    key = BlockKey(b"k0")
    control.incoming.append(
        _start_write_message(9, key, remaining_timeout_ms=remaining_ms)
    )
    if pin_before_deadline:
        _poll_until(source, lambda _: bool(pinning.pending))
    else:
        _wait_until(
            lambda: bool(source._core._remote_fw_dram._dangling_ops.source_writes)
        )

    now = 0.11  # Both caps expire at receipt + 0.1, not handler entry + 0.1.
    assert _poll_until(source, lambda _: bool(source_agent.sent_notifs)) == []

    assert source_agent.xfers == []
    assert pinning.searches == ([(key,)] if pin_before_deadline else [])
    assert pinning.cancelled == ([PinRequestId(0)] if pin_before_deadline else [])
    assert caplog.text.count("framework_pin_timeout") == pin_before_deadline
    assert _decode_notif(source_agent.sent_notifs[0][1]) == {
        "type": "write_done",
        "op_handle": 9,
        "success": False,
        "reason": "deadline",
    }


def test_start_write_batch_keeps_each_received_deadline(request):
    source, agent, control, _memory = _dram_source()
    agent.state = "DONE"
    deposit = source.deposit({b"local": [_mem_descriptor(end_point_name="source")]})
    assert _poll_until(source, bool) == [(deposit, _op_entries({b"local": True}))]
    agent.state = "PROC"
    request.addfinalizer(lambda: setattr(agent, "state", "DONE"))
    now = 0.0
    source._core._clock = lambda: now
    backend = source._core._remote_fw_dram
    expired = msgspec.msgpack.decode(
        _start_write_message(12, b"local", remaining_timeout_ms=100)
    )
    expired["move"] = True
    metadata_handled = []

    def earlier_message(_progress, _payload):
        nonlocal now
        now = 0.2
        metadata_handled.append(True)

    with patch.object(backend, "_handle_target_metadata_ack", earlier_message):
        # Expired moves must be refused without waiting for owner-side invalidation.
        with source._core._state_lock:
            control.incoming.extend(
                [
                    msgspec.msgpack.encode({"type": "target_metadata_ack"}),
                    msgspec.msgpack.encode(expired),
                    _start_write_message(13, b"local", remaining_timeout_ms=500),
                    _start_write_message(13, b"local", remaining_timeout_ms=100),
                    msgspec.msgpack.encode({"type": "target_metadata_ack"}),
                ]
            )
            _wait_until(lambda: len(metadata_handled) == 2)
            # The expired duplicate must not terminate the already submitted WRITE.
            assert [_decode_notif(raw) for _, raw in agent.sent_notifs] == [
                {
                    "type": "write_done",
                    "op_handle": 12,
                    "success": False,
                    "reason": "deadline",
                }
            ]
            assert len(agent.xfers) == 2
            assert _decode_notif(agent.xfers[-1][5])["op_handle"] == 13
            assert not source._core._invalidation_handler._pending
    agent.state = "DONE"
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    assert source._core._block_record_map[b"local"].local_dram.source_readers == 0


@pytest.mark.parametrize("incarnation", [None, "matching", "other"])
@pytest.mark.parametrize("before_start", [False, True])
def test_write_probe_fences_write_waiting_on_framework_pin(
    incarnation, before_start
) -> None:
    agent = FakeNixlAgent(metadata=b"source-md")
    pinning = PendingPrimaryPinning()
    control = FakeBytesControl("tcp://source:1")
    source = _new_kvcr(agent, pinning, control, name="source")
    start = _start_write_message(9, BlockKey(b"k0"), target_agent="target")
    if not before_start:
        control.incoming.append(start)
        _poll_until(source, lambda _: bool(pinning.pending))

    if incarnation == "matching":
        incarnation = source._core._remote_fw_dram._dangling_ops.incarnation
    control.incoming.append(_write_probe_message(9, incarnation))
    _wait_until(lambda: bool(control.sent))
    assert _decode_control_message(control.sent[-1][1])["terminal"] is (
        incarnation != "other"
    )

    if before_start:
        if incarnation != "other":
            for metadata in (b"target-md", b"reconnected-target-md"):
                payload = msgspec.msgpack.decode(start)
                payload["target_agent_metadata"] = metadata
                control.incoming.append(msgspec.msgpack.encode(payload))
                _wait_until(lambda: not control.incoming)
                time.sleep(0.01)
                assert list(source.poll_completed()) == []
                assert pinning.searches == []
            assert agent.xfers == []
            return
        control.incoming.append(start)
        _poll_until(source, lambda _: bool(pinning.pending))
    pinning.complete(0)
    if incarnation == "other":
        assert _poll_until(source, lambda _: bool(agent.xfers)) == []
        agent.state = "DONE"
    assert _poll_until(source, lambda _: bool(pinning.unpins)) == []
    assert len(agent.xfers) == (1 if incarnation == "other" else 0)


@pytest.mark.parametrize("active", [False, True])
def test_fresh_source_write_survives_progress_gap(active):
    agent = FakeNixlAgent(metadata=b"source-md")
    pinning = PendingPrimaryPinning()
    control = FakeBytesControl()
    agent.state = "DONE"
    errors = []
    source = _new_kvcr(
        agent, pinning, control, name="source", on_resilience_event=errors.append
    )
    now = 0.0
    source._core._clock = lambda: now
    real_monotonic = time.monotonic
    with patch("time.monotonic", lambda: real_monotonic() + now):
        control.incoming.append(_write_probe_message(99))
        _wait_until(lambda: bool(control.sent))
        if active:
            control.incoming.append(_start_write_message(1, b"old"))
            _poll_until(source, lambda _: bool(pinning.pending))
        now = 2.0
        if active:
            pinning.complete(0)
            _poll_until(source, lambda _: bool(agent.sent_notifs))
            assert _decode_notif(agent.sent_notifs[0][1])["success"] is False
        control.incoming.append(_start_write_message(2, b"fresh"))
        _poll_until(source, lambda _: len(pinning.searches) == 1 + active)
        pinning.complete(int(active))
        _poll_until(source, lambda _: bool(agent.xfers))
    assert _decode_notif(agent.xfers[0][5])["op_handle"] == 2
    assert errors == []


def test_kvcr_close_cleans_pending_pin_operations():
    agent = FakeNixlAgent(metadata=b"source-md")
    pinning = PendingPrimaryPinning()
    control = FakeBytesControl()
    key = BlockKey(b"k0")
    control.incoming.append(_start_write_message(1, key))

    source = _new_kvcr(agent, pinning, control, name="source")
    assert (
        _poll_until(
            source,
            lambda _: bool(source._core._remote_fw_dram._sources._pending_pin_ops),
        )
        == []
    )
    assert source._core._remote_fw_dram._sources._pending_pin_ops

    # The second request is accepted but has not reached main-thread pinning.
    control.incoming.append(_start_write_message(2, key))
    _wait_until(
        lambda: len(source._core._remote_fw_dram._dangling_ops.source_writes) == 2
    )
    notifications_at_close = []
    control.close = lambda: notifications_at_close.extend(
        _decode_notif(raw) for _, raw in agent.sent_notifs
    )
    source.close()

    assert notifications_at_close == [
        {
            "type": "write_done",
            "op_handle": handle,
            "success": False,
            "reason": "shutdown",
        }
        for handle in (1, 2)
    ]
    assert agent.xfers == []
    assert pinning.cancelled == [PinRequestId(0)]
    assert not source._core._remote_fw_dram._sources._source_pin_ops
    assert not source._core._remote_fw_dram._sources._pending_pin_ops
    assert not source._core._framework_pin_keys


@pytest.mark.parametrize(
    "field,value",
    [
        ("remaining_timeout_ms", msgspec.UNSET),
        ("remaining_timeout_ms", True),
        ("remaining_timeout_ms", 0),
        ("remaining_timeout_ms", float("nan")),
        ("remaining_timeout_ms", float("inf")),
        ("key_layout", "yes"),
        ("keys", [b"k0", b"k0"]),
        ("keys", []),
        ("keys", ["k0"]),
        ("dst_descriptors", []),
        ("dst_descriptors", "invalid"),
        ("dst_descriptors", {"endpoint": "target", "labels": [""], "indices": [-1]}),
        ("dst_descriptors", {"endpoint": "target", "labels": [""], "indices": [0, 1]}),
        ("framework", 1),
        ("label", 1),
        ("element_index", -1),
        ("end_point_name", "other"),
    ],
)
def test_kvcr_malformed_start_write_notifies_failure(kvcr_caplog, field, value):
    source_agent = FakeNixlAgent(metadata=b"source-md")
    control = FakeBytesControl()
    pinning = FakePrimaryPinning()
    _new_kvcr(source_agent, pinning, control, name="source")
    request = msgspec.msgpack.decode(
        _start_write_message(6, BlockKey(b"k0"), target_agent="target")
    )
    if value is msgspec.UNSET:
        request.pop(field)
    elif field in ("framework", "label", "element_index", "end_point_name"):
        descriptors = request["dst_descriptors"][0]
        descriptors.append({**descriptors[0], field: value})
    else:
        request[field] = value
        if field == "keys":
            request["dst_descriptors"] *= len(value)
    control.incoming.append(msgspec.msgpack.encode(request))
    _wait_until(lambda: bool(source_agent.sent_notifs))

    assert not pinning.searches
    assert not source_agent.xfers
    notification = _decode_notif(source_agent.sent_notifs[0][1])
    assert notification.pop("reason") in ("malformed", "setup_failed")
    assert notification == {
        "type": "write_done",
        "op_handle": 6,
        "success": False,
    }
    assert any(
        "malformed start_write" in record.getMessage()
        or "start_write setup failed" in record.getMessage()
        for record in kvcr_caplog.records
        if record.levelno == logging.WARNING
    )


@pytest.mark.parametrize(
    "field,cached,with_metadata",
    [
        ("sender_incarnation", False, False),
        ("sender_incarnation", True, False),
        ("target_regions", True, True),
    ],
)
def test_malformed_peer_preserves_route(kvcr_caplog, field, cached, with_metadata):
    agent, control, pinning = FakeNixlAgent(), FakeBytesControl(), FakePrimaryPinning()
    source = _new_kvcr(agent, pinning, control, name="source")
    tier = source._core._remote_fw_dram
    request = msgspec.msgpack.decode(
        _start_write_message(6, b"k0", target_agent="target")
    )
    if cached:
        control.incoming.append(
            msgspec.msgpack.encode({**request, "type": "target_metadata"})
        )
        _wait_until(lambda: "target" in tier._remote_agents_by_target)
        cached_route = tier._remote_agents_by_target["target"]
    request.update(
        sender_control_endpoint="tcp://target:1",
        source_control_endpoint="tcp://source:1",
    )
    request[field] = 1
    if not with_metadata:
        del request["target_agent_metadata"]
    control.incoming.append(msgspec.msgpack.encode(request))
    _wait_until(lambda: bool(agent.sent_notifs or control.sent))

    assert not pinning.searches
    assert not agent.xfers
    if cached and not with_metadata:
        assert not control.sent
        assert _decode_notif(agent.sent_notifs[0][1]) == {
            "type": "write_done",
            "op_handle": 6,
            "success": False,
            "reason": "malformed",
        }
    else:
        assert not agent.sent_notifs
        endpoint, raw = control.sent[0]
        reply = _decode_control_message(raw)
        assert endpoint == "tcp://target:1"
        assert reply["type"] == "write_refused"
        assert reply["op_handle"] == 6
        assert reply["sender_control_endpoint"] == "tcp://source:1"
        assert reply.get("reason") == (None if with_metadata else "metadata_required")
    if cached:
        assert tier._remote_agents_by_target["target"] == cached_route
        assert agent.remote_agents == [b"target-md"]
    assert field in kvcr_caplog.text


def test_kvcr_notification_send_failure_is_logged(kvcr_caplog):
    class FailingNotificationAgent(FakeNixlAgent):
        def send_notif(self, agent_name, notif_msg):
            raise RuntimeError("notification failed")

    source_agent = FailingNotificationAgent(metadata=b"source-md")
    control = FakeBytesControl()
    kvcr = _new_kvcr(
        source_agent,
        FakePrimaryPinning(prefix_length=0),
        control,
        name="source",
    )
    control.incoming.append(
        _start_write_message(7, BlockKey(b"k0"), target_agent="target")
    )
    assert (
        _poll_until(
            kvcr,
            lambda _: any(
                "write_done notification failed" in record.getMessage()
                for record in kvcr_caplog.records
            ),
        )
        == []
    )

    assert any(
        "write_done notification failed" in record.getMessage()
        for record in kvcr_caplog.records
        if record.levelno == logging.WARNING
    )


@pytest.mark.parametrize("failure", ["initialize", "error", "exception", "async"])
@pytest.mark.parametrize("local_source", [False, True], ids=["framework", "local"])
def test_kvcr_source_transfer_error_notifies_failure_and_cleans_up(
    failure: str,
    local_source: bool,
    monkeypatch,
) -> None:
    """Every source-transfer failure reports failure and releases its state."""

    if failure == "exception":
        # A failed warning must not turn an ambiguous write into a creation error.
        monkeypatch.setattr(
            "kvcr.backends.remote_ops.logger.warning",
            Mock(side_effect=[OSError("log full"), None]),
        )

    class FailingTransferAgent(FakeNixlAgent):
        def initialize_xfer(self, *args, **kwargs):
            if failure == "initialize":
                raise RuntimeError("invalid descriptors")
            return super().initialize_xfer(*args, **kwargs)

        def transfer(self, handle):
            self.transfers.append(handle)
            if failure == "exception":
                raise RuntimeError("ambiguous submission")
            return "PROC" if failure == "async" else "ERR"

    source_agent = FailingTransferAgent(metadata=b"source-md")
    pinning = FakePrimaryPinning()
    control = FakeBytesControl()
    key = BlockKey(b"k0")
    memory = ctypes.create_string_buffer(32)
    kvcr = _new_kvcr(
        source_agent,
        pinning,
        control,
        KVCRConfig(
            nixl_agent_name="source",
            pool_layouts=[("", 16)],
            enable_telemetry=True,
            partial_delivery_grace_ms=10,
        ),
        name="source",
        local_dram=(
            LocalDramOptions([("", ctypes.addressof(memory), len(memory))])
            if local_source
            else None
        ),
    )
    if local_source:
        install_recovery_records(
            kvcr._core, {key: _recovered_record(g2=[("", 0), (":tail", 1)])}
        )
        residency = kvcr._core._block_record_map[key].local_dram
    kvcr._core._clock = lambda: 0.0  # Failure must come from ERR, not a timeout.
    control.incoming.append(_start_write_message(5, key))

    if failure == "async":
        assert _poll_until(kvcr, lambda _: bool(source_agent.xfers)) == []
        assert source_agent.sent_notifs == []
        source_agent.state = "ERR"
    if failure != "initialize":
        assert _poll_until(kvcr, lambda _: bool(source_agent.sent_notifs)) == []
        assert _decode_notif(source_agent.sent_notifs[0][1])["terminal"] is False
        assert pinning.unpins == []
        assert source_agent.released_xfers == []
        if local_source:
            assert residency.source_readers == 1
            assert kvcr._core._local_dram._pools.source_operations == 1
        source_agent.state = "DONE"
    completed = _poll_until(
        kvcr,
        lambda _: source_agent.sent_notifs and not _has_outstanding_operations(kvcr),
    )
    assert completed == []

    assert pinning.unpins == ([] if local_source else ["pin"])
    assert source_agent.transfers == ([] if failure == "initialize" else [1])
    agent_name, notif = source_agent.sent_notifs[-1]
    assert agent_name == "remote-1"
    assert _decode_notif(notif) == {
        "type": "write_done",
        "op_handle": 5,
        "success": False,
        "reason": "create_error" if failure == "initialize" else "transfer_failed",
    }
    # The source reports its own fault; only the target counts undelivered blocks.
    records = kvcr.get_stats().records
    assert ("histogram", DURATION_METRIC, ("source_write", "failed")) in {
        (kind, name, labels) for kind, name, _, labels in records
    }
    assert not any(name == UNSERVED_BLOCKS_METRIC for _, name, _, _ in records)
    assert source_agent.released_xfers == ([] if failure == "initialize" else [1])
    assert not _has_outstanding_operations(kvcr)
    if local_source:
        assert residency.source_readers == 0
        assert _invalidate(kvcr, (key,)) == (key,)


def test_kvcr_source_ignores_malformed_control_messages():
    """Malformed control payloads never crash the scheduler or cause effects."""
    source_agent = FakeNixlAgent(metadata=b"source-md")
    pinning = FakePrimaryPinning()
    control = FakeBytesControl()
    control.incoming.append(b"\xff\xff\xff not msgpack")
    control.incoming.append(msgspec.msgpack.encode(b"top-level-not-dict"))
    control.incoming.append(msgspec.msgpack.encode({"type": "unknown"}))
    control.incoming.append(_write_probe_message(True))
    for op_handle in (float("inf"), True):
        control.incoming.append(_start_write_message(op_handle, b"invalid"))
    key = BlockKey(b"valid")
    control.incoming.append(_start_write_message(1, key))
    kvcr = _new_kvcr(source_agent, pinning, control, name="source")

    assert _poll_until(kvcr, lambda _: bool(source_agent.xfers)) == []
    assert pinning.searches == [(key,)]
    assert len(source_agent.xfers) == 1
    assert source_agent.sent_notifs == []
    assert pinning.unpins == []
    source_agent.state = "DONE"
    assert _poll_until(kvcr, lambda _: bool(pinning.unpins)) == []
    assert pinning.unpins == ["pin"]


@pytest.mark.parametrize(
    ("terminal_state", "abandon", "raises"),
    [
        ("DONE", False, False),
        ("DONE", True, False),
        ("DONE", True, True),
        ("shutdown", True, False),
    ],
)
def test_kvcr_source_timeout_releases_pins_on_completion_or_abandonment(
    terminal_state,
    abandon,
    raises,
):
    now = 0.0
    agent, pinning, control = FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl()
    errors = []

    def on_resilience_event(error):
        if not errors:
            assert pinning.unpins == []
        errors.append(error)
        if raises:
            raise RuntimeError("callback failed")

    kvcr = _new_kvcr(
        agent, pinning, control, name="source", on_resilience_event=on_resilience_event
    )
    kvcr._core._clock = lambda: now
    key = BlockKey(b"k0")
    try:
        control.incoming.append(_start_write_message(12, key, target_agent="target"))
        assert _poll_until(kvcr, lambda _: bool(agent.xfers)) == []
        source_handle = next(iter(kvcr._core._progress._in_flight_ops))[1]
        now = 1.5  # A late first poll must not restart the abandonment deadline.
        _wait_until(lambda: bool(agent.sent_notifs))
        assert _decode_notif(agent.sent_notifs[0][1]).get("terminal", True) is False
        # Releasing a PROC handle is not evidence that the native write stopped.
        assert agent.released_xfers == []
        assert pinning.unpins == []
        if abandon:
            now = 5.0
            if raises:
                with pytest.raises(RuntimeError, match="callback failed"):
                    _poll_until(kvcr, lambda _: bool(errors))
                assert pinning.unpins == []
            assert _poll_until(kvcr, lambda _: bool(pinning.unpins)) == []
            assert [error.state for error in errors] == ["uncertain"]
            assert agent.released_xfers == []
            control.incoming.append(_write_probe_message(12))
            _wait_until(lambda: bool(control.sent))
            assert _decode_control_message(control.sent[-1][1])["terminal"] is False
        if terminal_state == "shutdown":
            kvcr._core._progress._submissions.put(_STOP)
            _wait_until(lambda: kvcr._core._progress._startup_stage == "cleanup")
            assert agent.released_xfers == []
        agent.state = "DONE"
        if terminal_state == "shutdown":
            kvcr.close()
            assert not kvcr._core._framework_pin_keys
            assert not kvcr._core._local_dram_sources_by_op
        else:
            if raises:
                with pytest.raises(RuntimeError, match="callback failed"):
                    _poll_until(kvcr, lambda _: len(errors) == 2)
            assert (
                _poll_until(kvcr, lambda _: not _has_outstanding_operations(kvcr)) == []
            )
        assert pinning.unpins == ["pin"]
        assert agent.released_xfers == [1]
        assert [error.state for error in errors] == (
            ["uncertain", "quiesced"] if abandon else []
        )
        for error in errors:
            assert error.op_handle == source_handle
            assert error.source_blocks == {
                key: [_mem_descriptor(end_point_name="source")]
            }
            assert error.source_owners == {key: "framework"}
            assert error.destination_regions is None
            assert error.destination_owner is None
    finally:
        agent.state = "DONE"
        kvcr.close()


@pytest.mark.parametrize("local_source", [False, True], ids=["framework", "local"])
def test_source_lifecycles_distinguish_targets_reusing_the_same_handle(local_source):
    now = 0.0
    agent, control, errors, done = FakeNixlAgent(), FakeBytesControl(), [], set()
    agent.check_xfer_state = lambda handle: "DONE" if handle in done else "PROC"
    memory = ctypes.create_string_buffer(16)
    primary = ctypes.create_string_buffer(16)
    source = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        name="source",
        on_resilience_event=errors.append,
        framework_regions=[_buffer_region(primary, 16)],
        local_dram=(
            LocalDramOptions([("", ctypes.addressof(memory), len(memory))])
            if local_source
            else None
        ),
    )
    source._core._clock = lambda: now
    key = BlockKey(b"shared")
    if local_source:
        install_recovery_records(source._core, {key: _recovered_record(g2=[("", 0)])})
        residency = source._core._block_record_map[key].local_dram
    try:
        for target in ("target-a", "target-b"):
            control.incoming.append(_start_write_message(12, key, target_agent=target))
        _poll_until(source, lambda _: len(agent.xfers) == 2)
        if local_source:
            assert residency.source_readers == 2
            assert source._core._local_dram._pools.source_operations == 2
        now = 5.0
        _poll_until(source, lambda _: len(errors) == 2)
        pending = {error.op_handle for error in errors}
        assert len(pending) == 2
        assert [error.state for error in errors] == ["uncertain", "uncertain"]
        assert (
            errors[0].source_blocks
            == errors[1].source_blocks
            == {key: [_mem_descriptor(end_point_name="source")]}
        )
        owner = "kvcr" if local_source else "framework"
        assert errors[0].source_owners == errors[1].source_owners == {key: owner}
        for native_handle in (1, 2):
            done.add(native_handle)
            _poll_until(source, lambda _: len(errors) == 2 + native_handle)
            event = errors[-1]
            assert event.state == "quiesced"
            assert event.source_blocks == errors[0].source_blocks
            assert event.source_owners == errors[0].source_owners
            pending.remove(event.op_handle)
            assert len(pending) == 2 - native_handle
            if local_source:
                assert residency.source_readers == 2 - native_handle
                assert (
                    source._core._local_dram._pools.source_operations
                    == 2 - native_handle
                )
                if native_handle == 1:
                    replacement = BlockKey(b"replacement")
                    blocked = source.deposit(
                        {replacement: [_mem_descriptor(end_point_name="source")]}
                    )
                    assert source.poll_completed() == [
                        (blocked, _op_entries({replacement: False}))
                    ]
                    assert len(agent.xfers) == 2
        assert not _has_outstanding_operations(source)
    finally:
        done.update((1, 2))
        source.close()


@pytest.mark.parametrize("mixed", [False, True])
def test_abandoned_source_keeps_local_slot_claimed_until_quiescence(mixed):
    now = 0.0
    descriptor = _mem_descriptor(end_point_name="source")
    errors = []
    source, agent, control, _memory = _dram_source(
        pinning=FakePrimaryPinning(missing_indices=(0,)),
        on_resilience_event=errors.append,
    )
    source._core._clock = lambda: now
    key, replacement = BlockKey(b"k0"), BlockKey(b"k1")
    missing, framework_hit = BlockKey(b"missing"), BlockKey(b"framework-hit")
    expected_sources = {key: [descriptor]}
    expected_owners = {key: "kvcr"}
    if mixed:
        expected_sources[framework_hit] = [descriptor]
        expected_owners[framework_hit] = "framework"
    try:
        agent.state = "DONE"
        deposit = source.deposit({key: [descriptor]})
        assert _poll_until(source, bool) == [(deposit, _op_entries({key: True}))]
        agent.state = "PROC"
        keys = (key, missing, framework_hit) if mixed else (key,)
        message = _start_write_message(12, *keys, target_agent="target")
        if mixed:
            payload = _decode_control_message(message)
            payload["dst_descriptors"] = _DeliveryBatch("target", ("",), (2, 1, 0))
            message = msgspec.msgpack.encode(payload)
        control.incoming.append(message)
        _poll_until(source, lambda _: len(agent.xfers) == 2)
        if mixed:
            assert agent.xfers[-1][3] == [(128 + 16 * i, 16, 0) for i in (2, 0)]
        now = 5.0
        assert _poll_until(source, lambda _: bool(errors)) == []
        assert [error.state for error in errors] == ["uncertain"]
        assert errors[0].source_blocks == expected_sources
        blocked = source.deposit({replacement: [descriptor]})
        assert list(source.poll_completed()) == [
            (blocked, _op_entries({replacement: False}))
        ]
        residency = source._core._block_record_map[key].local_dram
        assert residency.claim_count + residency.source_readers == 1
        agent.state = "DONE"
        assert _poll_until(source, lambda _: len(errors) == 2) == []
        assert [error.state for error in errors] == ["uncertain", "quiesced"]
        assert residency.claim_count + residency.source_readers == 0
        assert errors[1].source_blocks == expected_sources
        for error in errors:
            assert error.source_owners == expected_owners
            assert error.destination_regions is error.destination_owner is None
        deposit = source.deposit({replacement: [descriptor]})
        assert _poll_until(source, bool) == [
            (deposit, _op_entries({replacement: True}))
        ]
    finally:
        agent.state = "DONE"
        source.close()


@pytest.mark.parametrize("failure", [False, None, 1, RuntimeError("release failed")])
def test_kvcr_pin_release_failure_is_logged_and_retried(kvcr_caplog, failure):
    class FailingPinRelease(FakePrimaryPinning):
        def release_pin(self, pin_handle):
            self.unpins.append(pin_handle)
            if isinstance(failure, Exception):
                raise failure
            return failure

    source_agent = FakeNixlAgent(metadata=b"source-md")
    pinning = FailingPinRelease()
    control = FakeBytesControl()
    kvcr = _new_kvcr(source_agent, pinning, control, name="source")
    control.incoming.append(_start_write_message(14, BlockKey(b"k0")))
    assert _poll_until(kvcr, lambda _: bool(source_agent.xfers)) == []
    source_agent.state = "DONE"
    assert (
        _poll_until(
            kvcr,
            lambda _: pinning.unpins == ["pin"],
        )
        == []
    )

    assert pinning.unpins == ["pin"]
    assert "pin" in kvcr._core._framework_pin_keys
    assert not kvcr._core._block_record_map
    warnings = [record.getMessage() for record in kvcr_caplog.records]
    assert any("release_pin failed" in message for message in warnings)

    failure = True
    kvcr.poll_completed()
    assert pinning.unpins == ["pin", "pin"]
    assert not kvcr._core._framework_pin_keys


@pytest.mark.parametrize("expires", [False, True])
def test_framework_reacquisition_waits_for_pin_release(expires: bool) -> None:
    now = 0.0
    agent = FakeNixlAgent()
    agent.state = "DONE"
    pinning = FakePrimaryPinning()
    pinning.release_pin = Mock(return_value=False)
    control = FakeBytesControl()
    source = _new_kvcr(agent, pinning, control, name="source")
    source._core._clock = lambda: now
    backend = source._core._remote_fw_dram
    key = BlockKey(b"k0")

    control.incoming.append(_start_write_message(1, key))
    _poll_until(source, lambda _: pinning.release_pin.called)
    control.incoming.append(_start_write_message(2, key))
    _poll_until(
        source, lambda _: backend._sources._source_pin_ops or len(agent.xfers) > 1
    )
    assert pinning.searches == [(key,)]
    assert len(agent.xfers) == 1

    if expires:
        now = 2.0
        _poll_until(source, lambda _: bool(agent.sent_notifs))
        assert _decode_notif(agent.sent_notifs[-1][1]) == {
            "type": "write_done",
            "op_handle": 2,
            "success": False,
            "reason": "deadline",
        }
        assert pinning.searches == [(key,)]

    pinning.release_pin.return_value = True
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    assert pinning.searches == ([(key,)] if expires else [(key,), (key,)])
    assert len(agent.xfers) == (1 if expires else 2)
    assert not source._core._framework_pin_keys


@pytest.mark.parametrize("late", [False, True], ids=["invalid-result", "late-result"])
def test_discarded_framework_pin_release_is_retried(late: bool) -> None:
    now = 0.0
    agent = FakeNixlAgent()
    pinning = PendingPrimaryPinning()
    pinning.release_pin = Mock(return_value=False)
    control = FakeBytesControl()
    source = _new_kvcr(agent, pinning, control, name="source")
    source._core._clock = lambda: now
    key = BlockKey(b"k0")
    control.incoming.append(_start_write_message(1, key))
    _poll_until(source, lambda _: pinning.searches)
    if late:
        now = 2.0
        _poll_until(source, lambda _: pinning.cancelled)
    pinning.complete(0, missing_indices=() if late else (0,))
    _poll_until(source, lambda _: pinning.release_pin.called)
    assert "pin" in source._core._framework_pin_keys
    assert agent.xfers == []

    pinning.release_pin.return_value = True
    source.poll_completed()
    assert pinning.release_pin.call_count >= 2
    assert not source._core._framework_pin_keys


def test_framework_pin_poll_failures_are_logged_without_escaping(kvcr_caplog):
    class FailingPinPoll(FakePrimaryPinning):
        def __init__(self):
            super().__init__()
            self.poll_attempts = 0

        def poll_pin_results(self):
            self.poll_attempts += 1
            raise RuntimeError("poll failed")

    pinning = FailingPinPoll()
    kvcr = _new_kvcr(
        FakeNixlAgent(),
        pinning,
        FakeBytesControl(),
    )

    assert list(kvcr.poll_completed()) == []
    kvcr.close()

    assert pinning.poll_attempts == 2
    warnings = [record.getMessage() for record in kvcr_caplog.records]
    assert any("framework pin result polling failed" in message for message in warnings)


@pytest.mark.parametrize("ending", ["cleanup", "shutdown", "disconnect"])
def test_kvcr_source_poll_failure_waits_for_quiescence_and_is_logged(
    kvcr_caplog, ending
):
    class RaisingAgent(FakeNixlAgent):
        def check_xfer_state(self, handle):
            if self.state != "DONE":
                if ending == "disconnect":
                    raise nixlRemoteDisconnectError("gone")
                raise RuntimeError("boom")
            return self.state

    source_agent = RaisingAgent(metadata=b"source-md")
    pinning = FakePrimaryPinning()
    control = FakeBytesControl()
    key = BlockKey(b"k0")
    kvcr = _new_kvcr(source_agent, pinning, control, name="source")
    now = 0.0
    kvcr._core._clock = lambda: now

    control.incoming.append(_start_write_message(5, key))
    _poll_until(
        kvcr,
        lambda _: any(
            "transfer progress failed" in rec.getMessage()
            for rec in kvcr_caplog.records
        ),
    )
    if ending == "disconnect":
        # Terminal at once, with no earlier cause to retain.
        _poll_until(kvcr, lambda _: not _has_outstanding_operations(kvcr))
        notices = [_decode_notif(raw) for _, raw in source_agent.sent_notifs]
        assert [n["reason"] for n in notices] == ["transfer_failed"]
        return
    assert source_agent.released_xfers == []
    assert pinning.unpins == []
    # Cleanup past the deadline must not change the cause already reported.
    now = 1e6
    if ending == "shutdown":
        # Nor may shutdown replace a recorded cause.
        kvcr._core._progress._submissions.put(_STOP)
        _wait_until(lambda: kvcr._core._progress._startup_stage == "cleanup")
        source_agent.state = "DONE"
        kvcr.close()
    else:
        source_agent.state = "DONE"
        assert _poll_until(kvcr, lambda _: not _has_outstanding_operations(kvcr)) == []
    assert source_agent.released_xfers == [1]
    assert pinning.unpins == ["pin"]
    notices = [_decode_notif(raw) for _, raw in source_agent.sent_notifs]
    assert [(n.get("terminal", True), n["reason"]) for n in notices] == [
        (False, "transfer_failed"),
        (True, "transfer_failed"),
    ]
    assert notices[-1] == {
        "type": "write_done",
        "op_handle": 5,
        "success": False,
        "reason": "transfer_failed",
    }
    warnings = [rec for rec in kvcr_caplog.records if rec.levelno == logging.WARNING]
    assert any("transfer progress failed" in rec.getMessage() for rec in warnings)


class _ReentrantPinning(PendingPrimaryPinning):
    """Run a callback before KVCR can register the returned request ID."""

    def __init__(self, on_request):
        super().__init__()
        self.on_request = on_request

    def request_pin(self, keys):
        request = super().request_pin(keys)
        self.on_request(request)
        return request


@pytest.mark.parametrize("ready", [False, True])
def test_request_pin_rejects_close_before_registration(ready):
    def on_request(request):
        if ready:
            pinning.complete(request, "pin-ready")
        with pytest.raises(RuntimeError, match="pin"):
            source.close()

    pinning = _ReentrantPinning(on_request)
    agent, control = FakeNixlAgent(), FakeBytesControl()
    agent.state = "DONE"
    source = _new_kvcr(agent, pinning, control, name="source")
    control.incoming.append(_start_write_message(1, b"a"))
    _poll_until(source, lambda _: bool(pinning.searches))
    if ready:
        _poll_until(source, lambda _: not _has_outstanding_operations(source))
        assert _decode_notif(agent.xfers[0][5])["success"]
    source.close()
    assert pinning.cancelled == ([] if ready else [0])
    assert pinning.unpins == (["pin-ready"] if ready else [])


@pytest.mark.parametrize("move", [False, True], ids=["partial-read", "move"])
def test_expired_source_in_nested_poll_does_not_exclude_next_request(move):
    def on_request(request):
        if request == 0:
            source.poll_completed()
        pinning.complete(request, f"pin-{request}", missing_indices=(0,))

    pinning = _ReentrantPinning(on_request)
    source, agent, control, _memory = _dram_source(
        32,
        pinning=pinning,
        config=KVCRConfig(
            "source", [("", 16)], partial_delivery_grace_ms=0 if move else 20
        ),
    )
    now = 0.0
    source._core._clock = lambda: now
    agent.state = "DONE"
    key = BlockKey(b"k")
    layout = [("", 0)] if move else [("", 0), (":tail", 1)]
    install_recovery_records(source._core, {key: _recovered_record(g2=layout)})
    keys = (key,) if move else (key, b"missing")
    expired_request = _start_write_message(
        2, *keys, target_agent="peer", remaining_timeout_ms=100
    )
    if move:
        payload = _decode_control_message(expired_request)
        payload.update(move=True, g2_only=True, key_layout=[""])
        expired_request = msgspec.msgpack.encode(payload)
        followup = _start_write_message(3, key, b"missing", target_agent="peer")
    else:
        followup = msgspec.msgpack.encode(
            _Invalidate(keys=(key,), key_layout=("", ":tail"))
        )
    control.incoming.extend(
        [
            _start_write_message(1, b"outer", target_agent="peer"),
            expired_request,
            followup,
        ]
    )
    # The outer poll takes the connection update and two writes. The nested
    # poll admits the follow-up while the first pin is registering.
    progress = source._core._progress
    _wait_until(lambda: progress._completed.qsize() == 4)
    now = 0.2
    with patch.object(progress, "_batch_size", 3):
        source.poll_completed()
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    replies = [_decode_notif(raw) for _, raw in agent.sent_notifs]
    [expired] = [row for row in replies if row["op_handle"] == 2]
    assert not expired["success"] and expired["reason"] == "deadline"
    if move:
        [write] = [_decode_notif(xfer[5]) for xfer in agent.xfers]
        assert write["op_handle"] == 3 and write["completed_indices"] == [0]
        assert source.query((key,))[0][0] is QueryStatus.HIT
    else:
        assert source.query((key,)) == [(QueryStatus.MISS, None)]


@pytest.mark.parametrize(
    ("late", "expire"),
    [(False, False), (True, False), (True, True)],
    ids=["present", "while-queued", "expired"],
)
def test_nested_mixed_read_releases_obsolete_pin_while_waiting(request, late, expire):
    now = 0.0

    class Pins(_ReentrantPinning):
        def release_pin(self, handle):
            nonlocal now
            if expire and handle == "pin-k":
                now = 0.2
            return super().release_pin(handle)

    def deposit():
        put = source.deposit({key: [_mem_descriptor(end_point_name="source")]})
        assert dict(_poll_until(source, bool))[put][key].success

    def on_request(pin_id):
        if pin_id == 0:
            pinning.complete(pin_id, "pin-k")
        elif pin_id == 1:
            source.poll_completed()
            if late:
                deposit()
            pinning.complete(pin_id, "pin-outer", missing_indices=(0,))

    pinning = Pins(on_request)
    source, agent, control, (framework, local) = _dram_source(pinning=pinning)
    request.addfinalizer(lambda: setattr(agent, "state", "DONE"))
    source._core._clock = lambda: now
    key = BlockKey(b"k")
    control.incoming.append(_start_write_message(1, key))
    _poll_until(source, lambda _: bool(agent.transfers))
    if not late:
        # Keep the first write alive while a G2 copy of K becomes available.
        with _hold_transfers(agent, {agent.transfers[-1]}):
            deposit()
    assert not pinning.unpins

    # The nested poll sees the mixed read before the old writer finishes.
    progress = source._core._progress
    control.incoming.extend(
        [
            _start_write_message(2, b"outer"),
            _start_write_message(3, key, b"l", remaining_timeout_ms=100),
        ]
    )
    _wait_until(lambda: progress._completed.qsize() == 2)
    agent.state = "DONE"
    _wait_until(lambda: progress._completed.qsize() == 3)
    with patch.object(progress, "_batch_size", 2):
        source.poll_completed()
    # L can reuse the sole framework slot only after K has been released.
    assert "pin-k" in pinning.unpins
    if expire:
        assert pinning.searches == [(key,), (b"outer",)]
        _poll_until(source, lambda _: not _has_outstanding_operations(source))
        replies = [_decode_notif(raw) for _, raw in agent.sent_notifs]
        [reply] = [row for row in replies if row["op_handle"] == 3]
        assert not reply["success"] and reply["reason"] == "deadline"
        return
    assert pinning.searches == [(key,), (b"outer",), (b"l",)]
    pinning.complete(2, "pin-l")
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    write = _decode_notif(agent.xfers[-1][5])
    assert write["op_handle"] == 3 and write["completed_indices"] == [0, 1]
    assert [d[0] for d in agent.xfers[-1][1]] == [
        ctypes.addressof(local),
        ctypes.addressof(framework),
    ]


def test_resumed_read_borrows_late_pin_before_capacity_poll(request):
    armed = False
    observed = []

    def capacity(_):
        if armed:
            # Complete the write that supplied K while the mixed read claims M.
            agent.state = "DONE"
            _poll_until(
                source, lambda _: not any("pin-k" in p for p in writes.values())
            )
            observed.append(list(pins.unpins))

    pins = PendingPrimaryPinning()
    source, agent, control, (framework, local) = _dram_source(
        pinning=pins,
        framework_size=48,
        config=KVCRConfig("source", [("", 16)], capacity_low_watermark_percent=50),
        capacity_needed_callback=capacity,
    )
    request.addfinalizer(lambda: setattr(agent, "state", "DONE"))
    source._core._clock = lambda: 0.0
    writes = source._core._remote_fw_dram._sources._fw_pins_by_op
    control.incoming.extend(
        [_start_write_message(1, b"l"), _start_write_message(2, b"k", b"l", b"m")]
    )
    _poll_until(source, lambda _: len(pins.pending) == 2)
    assert pins.pending == {0: (b"l",), 1: (b"k", b"m")}
    pins.complete(1, "pin-miss", missing_indices=(0, 1))
    source.poll_completed()
    # While read 2 waits on L, read 3 pins K and M arrives in G2.
    control.incoming.append(_start_write_message(3, b"k"))
    _poll_until(source, lambda _: 2 in pins.pending)
    pins.complete(2, "pin-k")
    _poll_until(source, lambda _: bool(agent.transfers))
    with _hold_transfers(agent, {agent.transfers[-1]}):
        put = source.deposit({b"m": [_mem_descriptor(2, end_point_name="source")]})
        assert dict(_poll_until(source, bool))[put][b"m"].success

    assert pins.pending.pop(0) == (b"l",)
    desc = _mem_descriptor(1, end_point_name="source")
    pins.completed.append((0, ("pin-l", {b"l": [desc]})))
    armed = True
    source.poll_completed()
    assert observed == [["pin-miss"]]
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    [write] = [x for x in agent.xfers if x[5] and _decode_notif(x[5])["op_handle"] == 2]
    assert _decode_notif(write[5])["completed_indices"] == [0, 1, 2]
    assert [ref[0] for ref in write[1]] == [
        ctypes.addressof(framework),
        ctypes.addressof(framework) + 16,
        ctypes.addressof(local),
    ]
    assert sorted(pins.unpins) == ["pin-k", "pin-l", "pin-miss"]


def test_request_pin_poll_keeps_overlapping_writes() -> None:
    nested = []

    def on_request(request):
        if request == 0:
            pinning.complete(request, "pin-a")
            nested.append(source.poll_completed())

    agent = FakeNixlAgent(metadata=b"source-md")
    agent.state = "DONE"
    control = FakeBytesControl()
    pinning = _ReentrantPinning(on_request)
    source = _new_kvcr(agent, pinning, control, name="source")
    a, b = BlockKey(b"a"), BlockKey(b"b")
    control.incoming.extend(
        _start_write_message(i, key) for i, key in enumerate((a, a, b), 1)
    )
    # The connection update and both writes of A reach the outer poll.
    # B makes the nested poll nonempty before A's pin is registered.
    progress = source._core._progress
    _wait_until(lambda: progress._completed.qsize() == 4)
    with patch.object(progress, "_batch_size", 3):
        assert source.poll_completed() == []
    assert nested == [[]]
    assert pinning.searches == [(a,), (b,)]

    pinning.complete(1, "pin-b")
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    writes = [_decode_notif(xfer[5]) for xfer in agent.xfers]
    assert sorted(row["op_handle"] for row in writes) == [1, 2, 3]
    assert all(row["completed_indices"] == [0] for row in writes)
    assert sorted(pinning.unpins) == ["pin-a", "pin-b"]


@pytest.mark.parametrize(
    ("shared_key_hit", "second_has_uncovered_key"),
    [(True, True), (False, True), (False, False)],
)
def test_pending_pin_waiters_share_partial_results_and_request_uncovered_keys(
    shared_key_hit: bool,
    second_has_uncovered_key: bool,
) -> None:
    agent = FakeNixlAgent(metadata=b"source-md")
    pinning = PendingPrimaryPinning()
    control = FakeBytesControl()
    keys = (BlockKey(b"k0"), BlockKey(b"k1"), BlockKey(b"k2"))
    source = _new_kvcr(agent, pinning, control, name="source")
    second_keys = keys[1:] if second_has_uncovered_key else keys[1:2]
    for op_handle, op_keys in ((1, keys[:2]), (2, second_keys)):
        control.incoming.append(_start_write_message(op_handle, *op_keys))

    expected_searches = [keys[:2]]
    if second_has_uncovered_key:
        expected_searches.append(keys[2:])
    assert (
        _poll_until(source, lambda _: len(pinning.searches) == len(expected_searches))
        == []
    )
    assert pinning.searches == expected_searches

    pinning.complete(
        0,
        "pin-ab",
        missing_indices=() if shared_key_hit else (1,),
    )
    if not shared_key_hit:
        agent.state = "DONE"
    if second_has_uncovered_key:
        pinning.complete(1, "pin-c")
    else:
        wait = source._core._remote_fw_dram._sources._pending_pin_ops[0]
        second_op = ("source", 2)
        first_op = ("source", 1)
        # Exercise the legal order where the missing-only waiter resolves first.
        with patch.object(wait, "op_ids", (second_op, first_op)):
            assert (
                _poll_until(source, lambda _: not _has_outstanding_operations(source))
                == []
            )

    if shared_key_hit:
        assert _poll_until(source, lambda _: len(agent.xfers) == 2) == []
        assert [xfer[2] for xfer in agent.xfers] == [[0, 1], [0, 1]]
    else:
        assert (
            _poll_until(source, lambda _: not _has_outstanding_operations(source)) == []
        )
        assert [xfer[2] for xfer in agent.xfers] == [[0]] * (
            2 if second_has_uncovered_key else 1
        )
        expected_unpins = (
            {"pin-ab", "pin-c"} if second_has_uncovered_key else {"pin-ab"}
        )
        assert set(pinning.unpins) == expected_unpins
    assert pinning.searches == expected_searches
    agent.state = "DONE"
    _poll_until(source, lambda _: not _has_outstanding_operations(source))


@pytest.mark.parametrize(
    "evict_on_finish,stats_factory",
    [(False, FakeTelemetryStats), (True, FakeTelemetryStats), (False, None)],
)
def test_source_telemetry_precedes_release_and_is_not_duplicated(
    evict_on_finish, stats_factory
) -> None:
    """Only capture telemetry when a recorder exists, once before release."""

    class LifecycleAgent(FakeNixlAgent):
        def __init__(self):
            super().__init__(metadata=b"source-md")
            self.lifecycle: list[tuple[str, int]] = []
            self.fail_release = True

        def get_xfer_telemetry(self, handle):
            self.lifecycle.append(("telemetry", handle))
            return super().get_xfer_telemetry(handle)

        def release_xfer_handle(self, handle):
            self.lifecycle.append(("release", handle))
            if self.fail_release:
                self.fail_release = False
                raise RuntimeError("busy")
            super().release_xfer_handle(handle)

    agent = LifecycleAgent()
    agent.state = "DONE"
    pinning = FakePrimaryPinning()
    control = FakeBytesControl()
    request = _decode_control_message(_start_write_message(15, BlockKey(b"k0")))
    request["move"] = evict_on_finish
    control.incoming.append(msgspec.msgpack.encode(request))
    source = _new_kvcr(
        agent,
        pinning,
        control,
        KVCRConfig(
            nixl_agent_name="source",
            pool_layouts=[("", 16)],
            enable_telemetry=True,
        ),
        name="source",
        stats_factory=stats_factory,
    )

    assert _poll_until(source, lambda _: pinning.unpins == ["pin"]) == []
    assert not _has_outstanding_operations(source)  # Framework-only writes need no ACK.
    if stats_factory is None:
        assert agent.lifecycle == [("release", 1), ("release", 1)]
        assert source.get_stats() is None
        return
    assert agent.lifecycle == [
        ("telemetry", 1),
        ("release", 1),
        ("release", 1),
    ]
    assert agent.telemetry_handles == [1]

    stats = source.get_stats()
    assert isinstance(stats, FakeTelemetryStats)
    transfer_durations = [
        record
        for record in stats.records
        if record[0] == "histogram"
        and record[1] == DURATION_METRIC
        and record[3] == ("transfer", "success")
    ]
    assert len(transfer_durations) == 1
    assert (
        "counter",
        TRANSFER_BYTES_METRIC,
        32,
        ("source_write",),
    ) in stats.records
    assert (
        "counter",
        TRANSFER_BLOCKS_METRIC,
        1,
        ("source_write",),
    ) in stats.records


@pytest.mark.parametrize(
    ("parts", "selected"),
    [("abc", (0, 1, 2)), ("ca", (2, 0)), ("x", ())],
    ids=["whole", "partial", "unknown"],
)
@pytest.mark.parametrize("g2_only", [False, True])
def test_a_resumed_write_holds_a_pin_another_operation_acquired(
    parts, selected, g2_only
) -> None:
    """fw_mem belongs to the block; G2-only writes must not borrow its pin."""
    if g2_only:
        selected = ()
    backend = object.__new__(_RemoteFWDram)
    backend._framework_pinning = True
    kvcr = object.__new__(_KVCRCore)
    kvcr._block_record_map = {}
    kvcr._framework_pin_keys = {}
    kvcr._local_dram_sources_by_op = {}
    kvcr._progress = Mock()
    kvcr._add_block_dependencies = Mock()
    kvcr._remove_block_dependencies = Mock()
    backend._kvcr = kvcr
    backend._sources = _RemoteSources(backend, kvcr)
    released: list[PinHandle] = []
    backend._sources._release_framework_pins = released.extend

    key = BlockKey(b"shared")
    borrowed = PinHandle("pinned-by-the-other-operation")
    sources = [
        _TransferRef("target", i, "pool:" + label) for i, label in enumerate("abc")
    ]
    destinations = tuple(_TransferRef("target", 0, "pool:" + label) for label in parts)
    kvcr._block_record_map[key] = _BlockRecord(
        fw_mem=_FwMemResidency(sources, borrowed)
    )

    # This operation acquired a pin of its own for a key it no longer needs.
    stale = PinHandle("acquired-here")
    waiting = _SourcePinOp(
        started_at=0.0,
        deadline=10.0,
        remote_agent="peer",
        op_handle=1,
        ordered_keys=(key,),
        dst_descriptors=(destinations,),
        op_id=("source", 1),
        keys=frozenset((key,)),
        framework_pins={stale},
        g2_only=g2_only,
    )
    backend._sources._source_pin_ops[waiting.op_id] = waiting

    expected_pins = {borrowed} if selected else set()

    def release_local(op_id, keys):
        # Inventory callbacks may poll before the write is submitted.
        assert expected_pins <= backend._sources._source_pin_ops[op_id].framework_pins

    kvcr._release_local_dram_sources = release_local
    backend._sources._submit_prepared_source_write(waiting)

    submitted = kvcr._progress.submit.call_args.args[0]
    assert submitted.src_descriptors == (
        (tuple(sources[i] for i in selected),) if selected else ()
    )
    assert submitted.dst_descriptors == ((destinations,) if selected else ())
    assert submitted.completed_indices == ((0,) if selected else ())
    assert backend._sources._fw_pins_by_op[submitted.op_id] == expected_pins
    # And the one it acquired but does not read through is handed back.
    assert released == [stale]


def test_a_replacement_reusing_its_predecessors_name_refreshes_the_route() -> None:
    """Busy routes survive refresh requests and can be replaced after draining."""
    agent, pinning, control = FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl()
    removed = []
    agent.remove_remote_agent = removed.append
    source = _new_kvcr(agent, pinning, control, name="source")
    try:
        progress = source._core._progress
        tier = source._core._remote_fw_dram
        payload = _CONTROL_DECODER.decode(
            _start_write_message(1, b"key", target_agent="worker-a")
        )
        payload.target_agent_metadata = b"gen-1"
        payload.sender_control_endpoint = "tcp://target:1"
        payload.source_control_endpoint = "tcp://source:1"
        with patch.object(
            remote_fw_dram_module,
            "_validate_memory_regions",
            wraps=remote_fw_dram_module._validate_memory_regions,
        ) as validate:
            first = tier._remote_agent(progress, payload)
            assert first == ("worker-a", "remote-1")
            assert validate.call_count == 1
            repeat = _CONTROL_DECODER.decode(msgspec.msgpack.encode(payload))
            assert tier._remote_agent(progress, repeat) == first
            assert validate.call_count == 1
        assert agent.remote_agents == [b"gen-1"]

        def interleaved(v_addr):
            return {
                label: RegionDescriptor(
                    addr=addr, size=16, stride=48, count=2, label=label
                )
                for label, addr in (("", 128), (":k", 144), (":v", v_addr))
            }

        # Reject malformed replacement geometry or names before changing the route.
        for catalog in (
            {"": RegionDescriptor(addr=128, size=0)},
            {"wrong-name": RegionDescriptor(addr=128, size=16)},
            interleaved(161),  # :v overlaps the next row by one byte.
            interleaved(176),  # :v starts at the next row's first element.
            # Different strides put both second elements at address 160.
            {
                "": RegionDescriptor(
                    addr=128, size=16, stride=32, count=2, mem_type="VRAM"
                ),
                ":v": RegionDescriptor(
                    addr=144, size=16, stride=16, count=2, mem_type="cuda", label=":v"
                ),
            },
        ):
            with pytest.raises(ValueError):
                tier._remote_agent(
                    progress,
                    msgspec.structs.replace(payload, target_regions=(catalog, {})),
                )
        assert agent.remote_agents == [b"gen-1"]
        assert removed == []

        control.incoming.append(msgspec.msgpack.encode(payload))
        _poll_until(source, lambda _: len(agent.xfers) == 1)
        old_catalog = progress._catalogs[first[1]]
        old_prepared = progress._prepared[first[1]]
        old_transfers = progress._active_transfers.copy()
        payload.op_handle = 2
        payload.target_agent_metadata = b"gen-2"
        control.sent.clear()
        control.incoming.extend(
            [
                msgspec.msgpack.encode(
                    {"type": "target_metadata", **msgspec.structs.asdict(payload)}
                ),
                msgspec.msgpack.encode(payload),
                _write_probe_message(99),
            ]
        )
        _wait_until(
            lambda: (
                progress._failure is not None
                or any(
                    _decode_control_message(raw)["type"] == "write_probe_ack"
                    for _, raw in control.sent
                )
            )
        )
        progress.raise_if_failed()
        assert [_decode_control_message(raw)["type"] for _, raw in control.sent] == [
            "write_refused",
            "write_probe_ack",
        ]
        assert _decode_control_message(control.sent[0][1])["op_handle"] == 2
        assert progress._thread.is_alive()
        assert progress._active_transfers == old_transfers
        assert progress._catalogs[first[1]] is old_catalog
        assert progress._prepared[first[1]] is old_prepared
        assert (
            tier._remote_agent(progress, _TargetMetadata(target_agent="worker-a"))
            == first
        )
        assert tier._route_generation == {}
        assert agent.remote_agents == [b"gen-1"]
        assert removed == agent.released_xfers == []

        agent.state = "DONE"
        _poll_until(source, lambda _: not _has_outstanding_operations(source))
        # Native bindings may return str directly rather than bytes.
        add_remote_agent = agent.add_remote_agent
        agent.add_remote_agent = lambda metadata: add_remote_agent(metadata).decode()
        control.incoming.append(msgspec.msgpack.encode(payload))
        _poll_until(
            source,
            lambda _: len(agent.xfers) == 2 and not _has_outstanding_operations(source),
        )
        assert agent.remote_agents == [b"gen-1", b"gen-2"]
        assert removed == [first[1]]
        assert first[1] not in progress._catalogs
        assert agent.xfers[-1][4] == "remote-2"
        # The bump is what fences queued predecessor operations off the new route.
        assert tier._route_generation == {"worker-a": 1}

        # Geometry can change without changing the allocation metadata.
        payload.target_regions = (interleaved(160), {})
        replaced = tier._remote_agent(progress, payload)
        assert tier._route_generation == {"worker-a": 2}
        assert progress._catalogs[replaced[1]][1] == payload.target_regions
        # A payload carrying no metadata still reuses whatever route is cached.
        assert (
            tier._remote_agent(progress, _TargetMetadata(target_agent="worker-a"))
            == replaced
        )
        assert agent.remote_agents == [b"gen-1", b"gen-2", b"gen-2"]
    finally:
        agent.state = "DONE"


def test_route_setup_cleans_failed_agents_and_preserves_existing_routes() -> None:
    """Cache only prepared routes without disturbing an established peer."""
    agent = FakeNixlAgent()
    removed = []
    agent.remove_remote_agent = removed.append
    progress = SimpleNamespace(
        nixl_agent=agent,
        prepare_memory=Mock(),
        release_prepared=Mock(),
        _prepared={},
        _active_transfers={},
        _stop_requested=False,
        _disconnected_remote_agents=set(),
    )
    tier = SimpleNamespace(
        _kvcr=SimpleNamespace(_timer=time.monotonic),
        _record_progress_duration=lambda *_args: None,
        _remote_agents_by_target={},
        _route_generation={},
    )
    _RemoteFWDram._remote_agent(
        tier,
        progress,
        _TargetMetadata(target_agent="worker-a", target_agent_metadata=b"gen-1"),
    )
    progress.prepare_memory.side_effect = [RuntimeError("prep failed"), None]
    payload = _TargetMetadata(target_agent="worker-b", target_agent_metadata=b"gen-3")
    with pytest.raises(RuntimeError, match="prep failed"):
        _RemoteFWDram._remote_agent(tier, progress, payload)
    assert "worker-b" not in tier._remote_agents_by_target
    assert removed == ["remote-2"]
    progress.release_prepared.assert_called_with("remote-2")
    assert not progress._stop_requested
    assert _RemoteFWDram._remote_agent(tier, progress, payload) == (
        "worker-b",
        "remote-3",
    )
    assert agent.remote_agents == [b"gen-1", b"gen-3", b"gen-3"]

    # A repeated native name still belongs to the established peer.
    agent.add_remote_agent = lambda _: "remote-1"
    progress.prepare_memory.reset_mock(side_effect=True)
    progress.release_prepared.reset_mock()
    with pytest.raises(RuntimeError, match="already initialized"):
        _RemoteFWDram._remote_agent(
            tier,
            progress,
            _TargetMetadata(target_agent="worker-c", target_agent_metadata=b"gen-4"),
        )
    assert "worker-c" not in tier._remote_agents_by_target
    progress.prepare_memory.assert_not_called()
    progress.release_prepared.assert_not_called()
    assert removed == ["remote-2"]
    assert _RemoteFWDram._remote_agent(
        tier, progress, _TargetMetadata(target_agent="worker-a")
    ) == ("worker-a", "remote-1")

    # After a typed disconnect, reload only if NIXL dropped native metadata.
    payload = _TargetMetadata(target_agent="worker-a", target_agent_metadata=b"gen-1")
    agent.add_remote_agent = Mock(return_value="remote-1")
    agent.check_remote_metadata = Mock(return_value=True)
    progress._disconnected_remote_agents.add("remote-1")
    assert _RemoteFWDram._remote_agent(tier, progress, payload) == (
        "worker-a",
        "remote-1",
    )
    agent.check_remote_metadata.return_value = False
    progress._disconnected_remote_agents.add("remote-1")
    progress.release_prepared.side_effect = RuntimeError("active transfers")
    with pytest.raises(RuntimeError, match="active transfers"):
        _RemoteFWDram._remote_agent(tier, progress, payload)
    assert progress._disconnected_remote_agents == {"remote-1"}
    assert tier._route_generation == {}
    progress.release_prepared.side_effect = None
    assert _RemoteFWDram._remote_agent(tier, progress, payload) == (
        "worker-a",
        "remote-1",
    )
    assert not progress._disconnected_remote_agents
    agent.add_remote_agent.assert_called_once_with(b"gen-1")
    assert removed == ["remote-2"]
    assert tier._route_generation == {"worker-a": 1}


@pytest.mark.parametrize(
    "message_type", ["target_metadata", "start_write", "malformed"]
)
def test_route_setup_propagates_cleanup_errors(message_type) -> None:
    """Let progress handle fatal cleanup errors from each control path."""

    class StickyAgent(FakeNixlAgent):
        def remove_remote_agent(self, handle: str) -> None:
            raise RuntimeError("route busy")

    sticky = StickyAgent()
    control = FakeBytesControl()
    source = _new_kvcr(sticky, FakePrimaryPinning(), control, name="source")
    progress = source._core._progress
    tier = source._core._remote_fw_dram
    tier._remote_agent(
        progress,
        _TargetMetadata(target_agent="worker-a", target_agent_metadata=b"gen-1"),
    )
    payload = msgspec.msgpack.decode(
        _start_write_message(1, b"key", target_agent="worker-a")
    )
    payload["target_agent_metadata"] = b"gen-2"
    if message_type == "target_metadata":
        payload["type"] = message_type
    elif message_type == "malformed":
        del payload["keys"]

    control.incoming.append(msgspec.msgpack.encode(payload))
    _wait_until(lambda: not progress._thread.is_alive())
    with pytest.raises(RuntimeError, match="cleanup failed") as error:
        source.close()
    assert progress._failure is error.value
    assert str(error.value.__cause__) == "route busy"
    assert sticky.remote_agents == [b"gen-1"]
    assert tier._route_generation == {}


@pytest.mark.parametrize(
    "incarnation,with_metadata,stopping,reason",
    [
        ("old", False, False, "metadata_required"),
        ("old", True, False, "source_restarted"),
        ("unknown", False, False, "metadata_required"),
        ("unknown", True, False, "source_restarted"),
        ("guard", False, True, None),
        ("guard", True, False, None),
    ],
)
def test_start_write_refusal_names_why(incarnation, with_metadata, stopping, reason):
    """Missing metadata, or a quote of some other process, is refused over
    control with a reason before anything is submitted; a stopping source
    refuses without one, and our own quote with metadata is served."""
    agent = FakeNixlAgent(metadata=b"guard-md")
    control = FakeBytesControl("tcp://guard:1")
    source = _new_kvcr(agent, FakePrimaryPinning(), control, name="guard")
    tier = source._core._remote_fw_dram
    tier._dangling_ops.incarnation = "guard"
    tier._dangling_ops.dead_incarnations.add("old")
    payload = msgspec.msgpack.decode(
        _start_write_message(17, b"k", target_agent="target")
    )
    payload.update(
        sender_control_endpoint="tcp://target:1",
        source_control_endpoint="tcp://guard:1",
        source_incarnation=incarnation,
    )
    if not with_metadata:
        del payload["target_agent_metadata"]
    progress = source._core._progress
    delivered = []

    def recv():  # Stop and the request land in one poll, on the progress thread.
        if delivered:
            return []
        delivered.append(True)
        progress._stop_requested = stopping
        return [(msgspec.msgpack.encode(payload), control._clock())]

    def refusals():
        return [
            message
            for _, raw in control.sent
            if (message := _decode_control_message(raw))["type"] == "write_refused"
        ]

    control.recv = recv
    if stopping:
        _wait_until(lambda: not progress._thread.is_alive())
    elif reason:
        _wait_until(lambda: bool(refusals()))  # A metadata ACK may go out first.
    else:
        _wait_until(lambda: bool(tier._dangling_ops.source_writes))

    refusals = refusals()
    assert [(m.get("reason"), m["sender_incarnation"]) for m in refusals] == (
        [(reason, "guard")] if reason or stopping else []
    )
    assert not agent.sent_notifs
    assert bool(tier._dangling_ops.source_writes) is (reason is None and not stopping)
