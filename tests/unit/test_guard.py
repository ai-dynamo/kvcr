# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Private Guard lifecycle tests."""

import concurrent.futures
import errno
import logging
import os
import queue
import select
import signal
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
from _kvcr_test_utils import _recovered_record, _wait_until

from kvcr.backends.dangling_ops import _DanglingOps
from kvcr.backends.local_disk import _G3Residency
from kvcr.backends.local_dram_pools import _LocalDramState
from kvcr.backends.remote_ops import _WriteProbe
from kvcr.config import LocalDramOptions
from kvcr.runtime.control_channels import KVCRServiceError, ZmqPeerControlChannel
from kvcr.runtime.core import _BlockRecord, _KVCRCore
from kvcr.runtime.progress import _KVCRProgress
from kvcr.service import guard as guard_module
from kvcr.service.guard import (
    _Command,
    _Guard,
    _Phase,
    _PoolLease,
)
from kvcr.service.memory import KVCRPoolSpec
from kvcr.service.protocol import _G3Config, _TierConfig
from kvcr.service.recovery_journal import (
    _RECORD_BLOCK,
    _RECOVERY_ENCODER,
    RecoveryJournalError,
    RecoveryMirrorError,
    _project_recovery_record,
    _RecoveryBlock,
    _RecoveryMirror,
)
from kvcr.types import BlockKey, CacheTier, InventoryEvent, RegionDescriptor

_TEST_SPEC = KVCRPoolSpec(
    pool_id="pool_0",
    path="/tmp/kvcr-pool_0-" + "a" * 32,
    generation="a" * 32,
    device=0,
    inode=0,
    mapping_bytes=8192 + 32,
    journal_bytes=8192,
)
_TEST_DIGEST = "opaque digest: Preserve-Me EXACTLY"
# The scalar claim path validates G3 geometry, so tests that carry G3 use
# page-aligned block sizes over a page-sized pool.
_PAGE_BLOCK_SIZE_BYTES = os.sysconf("SC_PAGE_SIZE")
_PAGE_SPEC = msgspec.structs.replace(
    _TEST_SPEC, mapping_bytes=8192 + 2 * _PAGE_BLOCK_SIZE_BYTES
)


def _tier(
    block_size_bytes: int,
    g3: _G3Config | None = None,
    backend: str = "UCX",
) -> _TierConfig:
    return _TierConfig([("", block_size_bytes)], g3, backend)


@contextmanager
def _phase_clock(*ticks: float):
    """Drive the four promotion clock readings with known values.

    Scoped to guard's own module reference so the real clock stays in place for
    anything else, including the background thread checked later.
    """
    original = guard_module.time
    guard_module.time = SimpleNamespace(monotonic=iter(ticks).__next__)
    try:
        yield
    finally:
        guard_module.time = original


def _guard(spec: KVCRPoolSpec = _TEST_SPEC, failure_callback=None, **kwargs) -> _Guard:
    return _Guard(
        spec,
        failure_callback,
        compatibility_digest=_TEST_DIGEST,
        pool_sizes_bytes=(spec.data_bytes,),
        **kwargs,
    )


def _fake_attachment() -> Mock:
    """A stand-in with the pool-tail surface a Guard reaches for."""
    attachment = Mock(
        address=1234,
        _spec=_TEST_SPEC,
    )
    attachment.mapped_snapshot.return_value = nullcontext(None)
    return attachment


class _Journal:
    def __init__(self, pending=()) -> None:
        self.reset_called = False
        self.pending = list(pending)

    def reset(self) -> None:
        self.reset_called = True

    def read_next(self):
        return self.pending.pop(0) if self.pending else None

    def drain(self):
        while (record := self.read_next()) is not None:
            yield record


def _frame(key: BlockKey, record: _BlockRecord) -> tuple[int, bytes, bytes]:
    """One journal frame, exactly as a primary would publish it."""
    payload = _RECOVERY_ENCODER.encode(_project_recovery_record(record))
    return (_RECORD_BLOCK, bytes(key), payload)


def _give_serving_core(guard: _Guard) -> Mock:
    """A serving core still holding one READY G2 block."""
    records = {BlockKey(b"warm"): _recovered_record(g2=[("", 0)])}
    core = Mock(_block_record_map=records)
    guard._core = core
    guard._serving = True
    return core


def _configurable_guard(**kwargs) -> _Guard:
    """A Guard past preparation, with nothing held and no thread running."""
    guard = _guard(**kwargs)
    guard._phase = _Phase.IDLE
    return guard


def test_guard_rejects_too_short_heartbeat_timeout() -> None:
    with pytest.raises(ValueError, match="at least 1 s"):
        _configurable_guard(heartbeat_timeout_seconds=0.01)


def test_a_wait_timeout_racing_the_answer_returns_the_answer() -> None:
    """A slow command's success must never be reported back as a timeout."""
    guard = object.__new__(_Guard)
    guard._commands = queue.Queue()

    # The wait times out; the actor answers before the re-check.
    command = _Command("claim")
    command.future = Mock(
        result=Mock(side_effect=[concurrent.futures.TimeoutError, "the-grant"]),
        done=Mock(return_value=True),
        exception=Mock(return_value=None),
    )
    assert guard._submit(command) == "the-grant"

    # The handler's own TimeoutError is the answer and must propagate.
    error = TimeoutError("hand-back timed out")
    command = _Command("release")
    command.future = Mock(
        result=Mock(side_effect=error),
        done=Mock(return_value=True),
        exception=Mock(return_value=error),
    )
    with pytest.raises(TimeoutError, match="hand-back timed out"):
        guard._submit(command)


def test_a_command_reaching_a_dead_actor_is_answered_with_a_typed_error() -> None:
    """Nothing may wait forever on a thread that will never answer."""
    guard = object.__new__(_Guard)
    guard._thread = Mock()
    guard._thread.is_alive.return_value = False
    guard._commands = queue.Queue()

    with pytest.raises(KVCRServiceError, match="closed"):
        guard._submit(_Command("release", (object(),)))


def test_a_close_beginning_mid_poll_still_blocks_the_promotion(monkeypatch) -> None:
    """The one window the first gate cannot see: closing set while poll ran."""
    guard = _configurable_guard()
    guard._phase = _Phase.PRIMARY
    guard._pool_lease.current = Mock(fileno=lambda: 7)
    guard._promote_for = Mock()
    poller = Mock()

    def poll_during_which_close_begins(_timeout):
        guard._closing = True
        return [(7, select.POLLIN)]

    poller.poll.side_effect = poll_during_which_close_begins
    monkeypatch.setattr("kvcr.service.guard.select.poll", Mock(return_value=poller))

    guard._observe_holder()

    guard._promote_for.assert_not_called()
    assert guard._reserved is None
    assert guard._phase is _Phase.PRIMARY


def _stub_fence(monkeypatch) -> Mock:
    """Heartbeat promotion SIGKILLs its primary; tests must not really signal."""
    fence = Mock()
    monkeypatch.setattr("kvcr.service.guard.signal.pidfd_send_signal", fence)
    return fence


def test_missed_heartbeats_promote_before_pidfd_readiness(monkeypatch) -> None:
    fence = _stub_fence(monkeypatch)
    guard = _configurable_guard(heartbeat_timeout_seconds=1.0)
    lease = Mock(incarnation="primary")
    guard._phase = _Phase.PRIMARY
    guard._pool_lease.current = lease
    guard._pool_lease.poll_pidfd = Mock(return_value=None)
    guard._promote = Mock(side_effect=lambda: setattr(guard, "_serving", True))
    now = [10.0]
    monkeypatch.setattr("kvcr.service.guard.time.monotonic", lambda: now[0])

    now[0] += 2.0
    guard._observe_holder()
    guard._promote.assert_not_called()
    guard.heartbeat(lease)
    now[0] += 0.75
    guard._observe_holder()
    guard._promote.assert_not_called()
    now[0] += 0.251
    # A heartbeat landing during the poll is seen by the deadline check under it.
    guard._pool_lease.poll_pidfd = Mock(
        side_effect=lambda _lease: (guard.heartbeat(lease), None)[1]
    )
    guard._observe_holder()
    guard._promote.assert_not_called()
    guard._pool_lease.poll_pidfd = Mock(return_value=None)
    now[0] += 1.1
    # A primary that cannot be fenced may still be writing: stay put.
    fence.side_effect = PermissionError("not permitted")
    guard._observe_holder()
    guard._promote.assert_not_called()
    fence.side_effect = None

    guard._observe_holder()

    guard._promote.assert_called_once_with()
    assert fence.call_args_list[-1].args == (lease.fileno(), signal.SIGKILL)
    assert guard._pool_lease.current is lease
    assert guard._phase is _Phase.PRIMARY
    guard._pool_lease.poll_pidfd.return_value = select.POLLIN
    guard._observe_holder()
    guard._promote.assert_called_once_with()
    assert guard._pool_lease.current is None


def test_live_release_during_speculative_promotion_is_honored() -> None:
    guard = _configurable_guard(heartbeat_timeout_seconds=1.0)
    lease = Mock(incarnation="primary")
    guard._phase = _Phase.PRIMARY
    guard._reserved = _Phase.PROMOTING
    guard._pool_lease.current = lease
    # Promotion closed the pidfd without clearing the lease: polling it here
    # would be service-fatal.
    guard._pool_lease.poll_pidfd = Mock(side_effect=ValueError("pidfd is closed"))
    guard._release = Mock()
    guard._submit = Mock(
        side_effect=lambda command: guard._ops[command.operation](*command.args)
    )

    guard.release(lease)

    guard._release.assert_called_once_with()
    assert guard._pool_lease.current is None


@pytest.mark.parametrize("operation", ["release", "abort"])
def test_delayed_lease_end_cannot_touch_a_replacement(operation) -> None:
    guard = _configurable_guard(heartbeat_timeout_seconds=1.0)
    lease = Mock(incarnation="old")
    replacement = Mock(incarnation="replacement")
    guard._phase = _Phase.PRIMARY
    guard._reserved = _Phase.PROMOTING
    guard._serving = True
    guard._pool_lease.current = lease
    guard._pool_lease.poll_pidfd = Mock(return_value=None)
    guard._release = Mock()
    guard._close_resources = Mock()
    held: list = []
    guard._submit = held.append

    guard._end_lease(lease, operation)

    # Promotion finishes, then death allows a replacement to commit while the
    # old handler has not yet published its command.
    guard._reserved = None
    guard._pool_lease.poll_pidfd.return_value = select.POLLIN
    guard._observe_holder()
    guard._reserve_claim()
    guard._pool_lease.current = replacement
    guard._phase = _Phase.PRIMARY
    # The replacement's own release has reserved, but not queued, work.
    guard._reserved = _Phase.RELEASING
    guard._commands.put(held[0])
    guard._started = True
    guard._thread.start()
    try:
        held[0].future.result(timeout=2)

        guard._release.assert_not_called()
        assert guard._pool_lease.current is replacement
        assert guard._phase is _Phase.PRIMARY
        assert guard._reserved is _Phase.RELEASING
    finally:
        guard.close()


def test_default_guard_waits_for_pidfd_without_heartbeats() -> None:
    guard = _configurable_guard()
    lease = Mock(incarnation="primary")
    guard._phase = _Phase.PRIMARY
    guard._pool_lease.current = lease
    guard._pool_lease.poll_pidfd = Mock(return_value=None)
    guard._promote = Mock()

    guard.heartbeat(lease)
    guard._observe_holder()

    guard._promote.assert_not_called()
    assert guard._last_heartbeat is None


@pytest.mark.parametrize("serving", [True, False])
def test_a_serving_guard_reports_a_poll_failure_and_fences_its_core(
    caplog, serving
) -> None:
    """A mirror failure retires its journal, fences the core, and is reported."""
    error = RecoveryMirrorError("recovery record is malformed")
    core = Mock()
    core.poll_completed.side_effect = error
    # A standby polls its background preparation instead.
    core._progress.raise_if_failed.side_effect = error
    core.close.side_effect = OSError("close failed")
    control = Mock()
    journal = Mock()
    failure_callback = Mock()
    guard = _guard(failure_callback=failure_callback)
    guard._control = control
    guard._configured = _tier(16)
    guard._recovery._journal = journal
    guard._serving = serving
    guard._core = core
    caplog.set_level(logging.ERROR, logger="kvcr.service.guard")

    guard._poll()
    guard._poll()

    assert guard._failure is error
    assert caplog.messages == [
        "KVCR Guard background polling failed",
        "Failed to fence a failed KVCR Guard endpoint",
    ]
    assert caplog.records[0].exc_info is not None
    assert caplog.records[0].exc_info[1] is error
    core.close.assert_called_once_with()
    control.close.assert_not_called()
    journal.invalidate.assert_called_once_with()
    failure_callback.assert_called_once_with(guard, error)


def test_standby_guard_failure_releases_adopted_listener() -> None:
    """A standby that has failed must stop holding the pool's endpoint."""
    listener = socket.create_server(("127.0.0.1", 0))
    port = int(listener.getsockname()[1])
    control = ZmqPeerControlChannel.from_shared_listener(
        socket.socket(fileno=os.dup(listener.fileno()))
    )
    failure_callback = Mock()
    error = RuntimeError("journal poll failed")
    journal = Mock()
    journal.read_next.side_effect = error
    guard = _guard(failure_callback=failure_callback)
    guard._control = control
    guard._configured = _tier(16)
    guard._recovery._journal = journal
    guard._recovery.mirror = Mock()

    guard._poll()

    failure_callback.assert_called_once_with(guard, error)
    listener.close()
    # Only the Guard's duplicate could still be holding this now.
    with socket.socket() as replacement:
        replacement.bind(("127.0.0.1", port))


def test_guard_lives_out_adopt_promote_and_readopt_in_ownership_order(
    tmp_path, monkeypatch, caplog
) -> None:
    """The Guard's whole life: each stage hands the next exactly what it left."""
    _stub_fence(monkeypatch)
    caplog.set_level(logging.INFO, logger="kvcr.service.guard")
    first, second, g3_only, fresh = (
        BlockKey(b"first"),
        BlockKey(b"second"),
        BlockKey(b"g3-only"),
        BlockKey(b"fresh"),
    )
    on_disk = _BlockRecord(g3=_G3Residency(("",), (9,)), position=3, block_hash=98)
    journal = _Journal(
        [
            _frame(first, _recovered_record(g2=[("", 0)], g3=7)),
            _frame(second, _recovered_record(g2=[("", 1)])),
            _frame(g3_only, on_disk),
        ]
    )
    closed: list[str] = []
    order: list[object] = []
    agent_names: list[str] = []
    cores: list[Mock] = []
    channels: list[Mock] = []
    attachment = _fake_attachment()
    attachment.close.side_effect = lambda: closed.append("attachment")

    # The seeding mechanics live on the core (adopt_recovery_records); this
    # test orders the Guard's calls around it, not what happens inside it.
    def new_core(config, bindings, backends) -> Mock:
        agent_names.append(config.nixl_agent_name)
        assert config.nixl_listen_port == 0
        assert bindings.framework_control is channels[-1]
        assert backends.local_dram == LocalDramOptions(
            [("", 1234 + 8192, 2 * _PAGE_BLOCK_SIZE_BYTES)],
            "REMOTE",
        )
        assert backends.remote_fw_dram.backend == "REMOTE"
        # A Guard serves G2 and holds G3 records for the returning primary.
        assert backends.g3 is None
        core = Mock(_local_dram=Mock(), _g3=None, _block_record_map={})
        core._remote_fw_dram._dangling_ops = _DanglingOps(core._remote_fw_dram)

        def adopt(records) -> None:
            core._block_record_map = records
            order.append(("adopt", tuple(records)))

        core.adopt_recovery_records.side_effect = adopt
        core.start.side_effect = lambda: order.append("start")
        label = f"core{len(cores) + 1}"
        core.close.side_effect = lambda: closed.append(label)
        cores.append(core)
        return core

    def new_channel() -> Mock:
        channel = Mock()
        label = f"control{len(channels) + 1}"
        channel.close.side_effect = lambda: closed.append(label)
        channels.append(channel)
        return channel

    attach = Mock(return_value=attachment)
    monkeypatch.setattr("kvcr.service.guard.KVCRPoolAttachment.attach", attach)
    monkeypatch.setattr(
        "kvcr.service.guard.RecoveryJournal", Mock(return_value=journal)
    )
    monkeypatch.setattr("kvcr.service.guard._KVCRCore", new_core)
    attachment.release_snapshot_region.side_effect = lambda: order.append("clear")
    g3_config = _G3Config(
        paths=(str(tmp_path / "g3.data"),),
        capacity_bytes_per_file=10 * _PAGE_BLOCK_SIZE_BYTES,
        backend="FILE",
        backend_options={},
    )
    tier = _tier(_PAGE_BLOCK_SIZE_BYTES, g3_config, "REMOTE")
    guard = _guard(_PAGE_SPEC, heartbeat_timeout_seconds=1.0)
    # Driven directly, then the thread starts already busy: the actor blocks
    # on an empty mailbox when idle, so mutating around a sleeping thread
    # would race its wakeup instead of testing the ordering.
    guard._started = True
    guard._recovery.prepare()
    # Unclaimed, so any tier shape is still available; the first claim fixes it.
    guard._refuse_incompatible(_tier(16))
    guard._adopt(new_channel(), tier)
    try:
        attach.assert_called_once_with(_PAGE_SPEC, collapse=True)
        assert journal.reset_called
        # Adoption registers the Guard transport without starting it.
        assert len(cores) == 1
        cores[0]._progress.prepare.assert_called_once_with(wait=False)
        cores[0].start.assert_not_called()
        with pytest.raises(RecoveryMirrorError, match="another tier configuration"):
            guard._refuse_incompatible(_tier(16))

        promoted_records = guard._recovery.mirror._records
        lease = Mock(incarnation="primary")
        guard._pool_lease.current = lease
        guard._pool_lease.poll_pidfd = Mock(return_value=None)
        guard._phase = _Phase.PRIMARY
        guard._last_heartbeat = 8.0
        with _phase_clock(10.0, 10.0, 10.25, 10.75, 11.5):
            guard._observe_holder()

        assert journal.pending == []
        assert order == [
            ("adopt", (first, second, g3_only)),
            # Dropped before a slot moves: it describes rows about to be overwritten.
            "clear",
            "start",
        ]
        assert cores[0].adopt_recovery_records.call_args.args[0] is promoted_records
        assert set(guard._recovery._g3_records) == {first, g3_only}
        assert promoted_records[g3_only].g3 is None
        assert promoted_records[g3_only].block_hash == on_disk.block_hash

        # Speculative serving cannot certify death, but the same core must
        # publish the tombstone once pidfd confirms the primary has exited.
        backend = cores[0]._remote_fw_dram
        probe = _WriteProbe(
            target_agent="target",
            op_handle=1,
            sender_control_endpoint="tcp://target:1",
            source_control_endpoint="tcp://source:1",
            source_incarnation="primary",
        )
        backend._dangling_ops.handle_probe(Mock(), probe)
        assert backend._send_control.call_args.args[2].dead_incarnation is None
        guard._pool_lease.poll_pidfd.return_value = select.POLLIN
        guard._observe_holder()
        assert guard._core is cores[0] and len(cores) == 1
        backend._dangling_ops.handle_probe(Mock(), probe)
        assert backend._send_control.call_args.args[2].dead_incarnation == "primary"

        # A replacement claims the pool. What is kept must be what a replay
        # gives: the half-written G2 slot is dropped and the G3 halves restored.
        retained_g3 = guard._recovery._g3_records[first]
        records = cores[0]._block_record_map
        first_residency = records[first].local_dram
        assert first_residency is not None
        first_residency.state = _LocalDramState.FILLING
        records[first].position = 2
        write_handback = Mock()
        guard._recovery._write_handback = write_handback
        guard._adopt(new_channel(), tier)
        assert write_handback.call_args.args[0] is records
        assert guard._recovery.mirror._records is records
        assert guard._recovery.mirror._records[first].g3 is retained_g3
        assert guard._recovery.mirror._records == {
            first: _BlockRecord(g3=_G3Residency(("",), (7,)), position=2),
            second: _recovered_record(g2=[("", 1)]),
            g3_only: on_disk,
        }
        assert guard._recovery._g3_records == {}

        # The replacement dies too, having dropped the first generation's
        # blocks and spilled a different one into the slot that freed.
        guard._recovery._journal = _Journal(
            [
                _frame(first, _BlockRecord()),
                _frame(g3_only, _BlockRecord()),
                _frame(fresh, _recovered_record(g2=[("", 0)], g3=7)),
            ]
        )
        with _phase_clock(10.0, 10.25, 10.75, 11.5):
            guard._promote()

        assert len(set(agent_names)) == 2
        assert set(guard._recovery._g3_records) == {fresh}
        assert guard._recovery._g3_records[fresh].slots[0] == 7
        assert order[3:] == [("adopt", (second, fresh)), "clear", "start"]
        events = [
            message
            for message in caplog.messages
            if message.startswith("KVCR_EVENT guard_promoted ")
        ]
        assert len(events) == 2
        assert all("recovered_blocks=2" in event for event in events)
        # Fixed readings pin the arithmetic and units, not just the field names.
        # They cannot catch a reading moved across the work it brackets.
        assert all(
            "recovery_ms=250.000 setup_ms=500.000 start_ms=750.000 "
            "promotion_ms=1500.000" in event
            for event in events
        )

        guard._thread.start()
        _wait_until(lambda: cores[-1].poll_completed.call_count > 0, timeout=2)
    finally:
        guard.close()

    # Each generation's core went before its channel; the pool went last.
    assert closed == ["core1", "control1", "core2", "control2", "attachment"]


def _registering_core(monkeypatch, step) -> Mock:
    """A Guard core whose startup steps run through `step(name)`."""
    progress = _KVCRProgress(
        lambda _: step("initialize"),
        lambda _, __: ({}, False),
        list,
        lambda: None,
        nixl_agent_name="guard",
        memory_regions=({}, {"": RegionDescriptor(addr=128, size=128)}),
    )
    progress._nixl_agent = Mock()
    progress._nixl_agent.register_memory.side_effect = lambda *_, **__: step("register")
    monkeypatch.setattr(progress, "_initialize_nixl", lambda: step("nixl"))
    monkeypatch.setattr(progress, "_capture_agent_metadata", lambda: None)
    core = Mock(_block_record_map={}, _progress=progress)
    core.configure_mock(
        start=progress.start, close=progress.close, is_quiescent=progress.is_quiescent
    )
    return core


_PREPARED_ORDER = ["nixl", "register", "initialize"]


@pytest.mark.parametrize("promote", [True, False])
@pytest.mark.parametrize("blocked", ["register", "nixl"])
def test_only_promotion_waits_for_a_guard_registration(
    monkeypatch, blocked, promote
) -> None:
    """Promotion waits out a background preparation, in one fixed order, and a
    release never does."""
    events, entered, release = [], threading.Event(), threading.Event()

    def step(name: str) -> None:
        events.append(name)
        if name == blocked:
            entered.set()
            assert release.wait(5)

    core = _registering_core(monkeypatch, step)
    monkeypatch.setattr("kvcr.service.guard._KVCRCore", Mock(return_value=core))
    guard = _configurable_guard()
    guard._recovery.attachment = _fake_attachment()
    guard._recovery._journal = _Journal()
    guard._adopt(Mock(), _tier(16))
    with ThreadPoolExecutor(1) as pool:
        try:
            assert entered.wait(1)
            action = pool.submit(guard._promote if promote else guard._release)
            # A release must not wait out the registration (or fail the service).
            if promote:
                with pytest.raises(FutureTimeoutError):
                    action.result(0.1)
            else:
                action.result(1)
            assert action.running() is promote and not guard._serving
            assert events == _PREPARED_ORDER[: _PREPARED_ORDER.index(blocked) + 1]
        finally:
            release.set()
        action.result(5)
    if promote:
        assert guard._serving and events == _PREPARED_ORDER
        core._progress.close()
    else:
        _wait_until(core._progress._prepare_ready.is_set)
        guard._poll()
        assert guard._orphans == [] and guard._failure is None
        assert core.is_quiescent() and "initialize" not in events


def test_every_released_core_is_kept_until_it_has_registered(monkeypatch) -> None:
    """Claims released while registering are all kept: closing the pool under
    an unowned registration would fault the process."""
    entered, release = threading.Semaphore(0), threading.Event()

    def step(name: str) -> None:
        if name == "register":
            entered.release()
            assert release.wait(5)

    cores = [_registering_core(monkeypatch, step) for _ in range(2)]
    monkeypatch.setattr("kvcr.service.guard._KVCRCore", Mock(side_effect=cores))
    guard = _configurable_guard()
    guard._recovery.attachment = _fake_attachment()
    guard._recovery._journal = _Journal()
    try:
        for _ in range(2):
            guard._adopt(Mock(), _tier(16))
            assert entered.acquire(timeout=1)
            guard._release()
        assert guard._orphans == cores
        guard._poll()
        assert guard._orphans == cores and guard._failure is None
        # Once registered, the actor closes each orphan without a command.
        guard._started = True
        guard._thread.start()
        release.set()
        _wait_until(lambda: not guard._orphans, timeout=5)
    finally:
        release.set()
        guard.close()
    assert guard._failure is None
    assert all(core.is_quiescent() for core in cores)


def test_claim_preparation_failure_closes_transport(monkeypatch) -> None:
    core = Mock(_block_record_map={})
    monkeypatch.setattr("kvcr.service.guard._KVCRCore", Mock(return_value=core))
    guard = _configurable_guard(startup_timeout_seconds=600)
    guard._recovery.attachment = _fake_attachment()
    guard._recovery._journal = _Journal()

    core._progress.prepare.side_effect = RuntimeError("registration failed")
    control = Mock()
    with pytest.raises(RuntimeError, match="registration failed"):
        guard._adopt(control, _tier(16))
    control.close.assert_called_once_with()
    core.close.assert_called_once_with()
    assert guard._failure is core._progress.prepare.side_effect
    core._progress.prepare.assert_called_once_with(wait=False)
    core.start.assert_not_called()
    assert guard._serving is False
    # The service's budget reaches the Guard core; the default stays None.
    assert guard_module._KVCRCore.call_args.args[0].startup_timeout_seconds == 600


@pytest.mark.parametrize("configured", [False, True])
def test_configured_inventory_sink_appends_json_lines(
    monkeypatch, tmp_path, configured
) -> None:
    core = Mock(_block_record_map={})
    monkeypatch.setattr("kvcr.service.guard._KVCRCore", Mock(return_value=core))
    path = tmp_path / "inventory.jsonl"
    guard = _configurable_guard(inventory_sink_path=str(path) if configured else None)
    guard._recovery.attachment = _fake_attachment()
    guard._recovery._journal = _Journal()
    core._progress.prepare.side_effect = RuntimeError("stop after core init")
    with pytest.raises(RuntimeError, match="stop after core init"):
        guard._adopt(Mock(), _tier(16))
    sink = guard_module._KVCRCore.call_args.args[1].inventory_sink
    if not configured:
        assert sink is None
        return
    keys = (BlockKey(b"\x01"), BlockKey(b"\x02"), BlockKey(b"\x03"))
    sink(InventoryEvent(keys, CacheTier.LOCAL_G2, False, (7, b"\xab", None)))
    sink(InventoryEvent(keys[:1], CacheTier.LOCAL_G2, True))
    guard._close_inventory_sink()
    lines = [msgspec.json.decode(line) for line in path.read_text().splitlines()]
    assert lines == [
        {
            "guard_index": 0,
            "keys": ["01", "02", "03"],
            "tier": "DRAM",
            "removed": False,
            "block_hashes": [7, "ab", None],
        },
        {
            "guard_index": 0,
            "keys": ["01"],
            "tier": "DRAM",
            "removed": True,
            "block_hashes": None,
        },
    ]


def test_inventory_sink_open_failure_is_logged_not_raised(tmp_path, caplog) -> None:
    caplog.set_level(logging.WARNING, logger="kvcr.service.guard")
    path = tmp_path / "dir"
    path.mkdir()
    sink = guard_module._JsonlInventorySink(str(path), 3)
    sink(InventoryEvent((BlockKey(b"\x01"),), CacheTier.LOCAL_G2, False))
    sink.close()
    assert sink.failed == 1
    assert any("cannot open" in message for message in caplog.messages)


def test_unavailable_inventory_writer_cannot_stall_the_caller(
    monkeypatch, tmp_path, caplog
) -> None:
    caplog.set_level(logging.WARNING, logger="kvcr.service.guard")
    release = threading.Event()
    real_open = os.open
    path = tmp_path / "inventory.jsonl"

    def blocking_open(file, *args, **kwargs):
        # The writer opens the sink with os.open; stall only that call.
        if file == str(path):
            release.wait(10)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(os, "open", blocking_open)
    monkeypatch.setattr(guard_module, "_SINK_QUEUE_MAX", 4)
    sink = guard_module._JsonlInventorySink(str(path), 0)
    callers: list[int] = []
    caller_records = []

    class _CallerLogs(logging.Handler):
        def emit(self, record):
            if record.thread in callers:
                caller_records.append(record)

    handler = _CallerLogs()
    core = SimpleNamespace(
        _state_lock=threading.RLock(),
        _inventory_sink_callback=sink,
        _block_record_map={},
        _key_history_enabled=False,
    )

    def publish_under_lock():
        callers.append(threading.get_ident())
        with core._state_lock:
            for _ in range(10):
                assert _KVCRCore._publish_inventory(
                    core, (BlockKey(b"\x01"),), CacheTier.LOCAL_G2, removed=False
                )

    publisher = threading.Thread(target=publish_under_lock)
    guard_module.logger.addHandler(handler)
    try:
        publisher.start()
        # The writer is stalled in open(); the lock holder must still finish.
        publisher.join(timeout=10)
    finally:
        guard_module.logger.removeHandler(handler)
    assert not publisher.is_alive()
    assert core._state_lock.acquire(blocking=False)
    core._state_lock.release()
    assert sink.dropped == 6
    assert caller_records == []
    release.set()
    _wait_until(lambda: any("queue full" in m for m in caplog.messages))
    sink.close()
    assert sink.lost_at_close == 0
    assert len(path.read_text().splitlines()) == 4


def test_inventory_sink_counts_the_in_flight_event_as_lost(tmp_path) -> None:
    entered = threading.Event()
    dequeued = threading.Event()
    release = threading.Event()
    sink = guard_module._JsonlInventorySink(str(tmp_path / "inventory.jsonl"), 0)
    real_get = sink._queue.get

    def stalled_get(*args, **kwargs):
        entered.set()
        item = real_get(*args, **kwargs)
        dequeued.set()
        # No timeout: only the test releases the writer, which holds the
        # event between dequeue and handling, where a qsize() sample misses it.
        release.wait()
        return item

    sink._queue.get = stalled_get
    event = InventoryEvent((BlockKey(b"\x01"),), CacheTier.LOCAL_G2, False)
    try:
        assert entered.wait(10)
        sink(event)
        assert dequeued.wait(10)
        sink(event)
        sink.close()
        assert sink.lost_at_close == 2
    finally:
        release.set()
        sink._thread.join(timeout=10)
    assert not sink._thread.is_alive()


def test_inventory_sink_suppressed_drop_report_is_logged_at_next_emit(
    monkeypatch, caplog
) -> None:
    caplog.set_level(logging.WARNING, logger="kvcr.service.guard")
    monkeypatch.setattr(guard_module, "_SINK_QUEUE_MAX", 1)
    sink = guard_module._JsonlInventorySink("/nonexistent/dir/inventory.jsonl", 0)
    sink._stop.set()
    sink._thread.join(timeout=10)
    # Writer thread has exited; drive the reporter directly.
    sink._last_log = time.monotonic()
    sink.dropped = 3
    sink._report_drops()
    assert sink._reported_dropped == 0
    assert not any("queue full" in m for m in caplog.messages)
    sink._last_log = float("-inf")
    sink._report_drops()
    assert sink._reported_dropped == 3
    assert any("dropped 3 events" in m for m in caplog.messages)


@pytest.mark.parametrize(
    ("reader", "malformed_record"),
    [
        ("poll", False),
        ("poll", True),
        ("release", False),
        ("release", True),
        ("promote", False),
        ("promote", True),
        ("cold-promote", False),
    ],
)
def test_a_pool_that_lost_its_recovery_stays_claimable_on_every_path(
    reader: str,
    malformed_record: bool,
) -> None:
    """Which reader finds the invalid journal is a race; none may take the service."""
    guard = _configurable_guard()
    # Every one of these readers runs on a pool a primary has already claimed.
    guard._configured = _tier(16)
    guard._recovery.mirror = _RecoveryMirror(("",))
    guard._recovery.attachment = Mock()
    guard._control = None
    journal = Mock()
    error = RecoveryJournalError("recovery journal is invalid")
    if malformed_record:
        frame = (_RECORD_BLOCK, b"broken", b"invalid")
        journal.read_next.return_value = frame
        journal.drain.return_value = iter([frame])
    else:
        journal.read_next.side_effect = error
        journal.drain.side_effect = error
    guard._recovery._journal = journal
    written: list[object] = []
    guard._recovery._write_handback = lambda records: written.append(records)
    served: list[dict] = []
    guard._serve = lambda records, *_timing: served.append(records)
    reported: list[BaseException] = []
    guard._failure_callback = lambda _guard, failure: reported.append(failure)

    if reader == "poll":
        # Dropped rather than served: what is left of it is incomplete.
        assert guard._poll() is False
        assert guard._recovery.mirror is None
        assert served == []
    elif reader == "release":
        guard._release()
        # A standby that gave up recovery keeps nothing and serves nothing.
        assert guard._recovery.mirror is None
        assert served == []
    elif reader == "promote":
        guard._promote()
        # Promotion still happens, with nothing in it: the endpoint has to answer.
        # A Guard that declined to serve would leave the dead primary's peers
        # sending into an address nobody reads, waiting on a reply never sent.
        assert served == [{}]
    else:
        # No mirror at all -- recovery was never there, or already given up.
        guard._recovery.mirror = None
        guard._promote()
        assert served == [{}]
        # A handover after this still needs somewhere to put the core's records.
        assert guard._recovery.mirror is not None

    # A primary outrunning its Guard is not a Guard failure.
    assert reported == []
    assert guard._failure is None
    # Nothing is handed on: a prefix of what the primary published would name
    # slots it has since reused.
    assert written == []


def test_the_same_g3_paths_in_another_order_are_another_configuration() -> None:
    """A slot names its file by position, so reordering renames every slot."""
    guard = _configurable_guard()
    guard._configured = _tier(
        _PAGE_BLOCK_SIZE_BYTES,
        _G3Config(("/a", "/b"), _PAGE_BLOCK_SIZE_BYTES, "MOCK", {}),
    )
    with pytest.raises(RecoveryMirrorError, match="another tier configuration"):
        guard._refuse_incompatible(
            _tier(
                _PAGE_BLOCK_SIZE_BYTES,
                _G3Config(("/b", "/a"), _PAGE_BLOCK_SIZE_BYTES, "MOCK", {}),
            )
        )


def test_guard_closes_control_when_its_thread_does_not_start(monkeypatch) -> None:
    """A start that never got a thread must not keep the pool or its endpoint."""
    control = Mock()
    attachment = _fake_attachment()
    monkeypatch.setattr(
        "kvcr.service.guard.KVCRPoolAttachment.attach", Mock(return_value=attachment)
    )
    monkeypatch.setattr("kvcr.service.guard.RecoveryJournal", Mock())
    guard = _guard()
    guard._control = control
    guard._configured = _tier(16)
    guard._thread.start = Mock(side_effect=RuntimeError("thread start failed"))

    with pytest.raises(RuntimeError, match="thread start failed"):
        guard.start()
    guard.close()

    control.close.assert_called_once_with()
    # The pool was attached before the thread was asked for, so close gives it back.
    attachment.close.assert_called_once_with()


def test_pool_lease_closes_listener_after_holder_failure_and_retries_holder() -> None:
    """One failed resource must not skip the other or lose the failed holder."""
    holder_error = RuntimeError("holder close failed")
    holder = Mock(close=Mock(side_effect=[holder_error, None]))
    listener = Mock()
    lease = _PoolLease(0)
    lease.current = holder
    lease.listener = listener
    lease.bind_address = ("127.0.0.1", 1234)

    with pytest.raises(RuntimeError) as raised:
        lease.close()

    assert raised.value is holder_error
    assert lease.current is holder
    assert lease.listener is None
    assert lease.bind_address is None
    listener.close.assert_called_once_with()

    lease.close()
    assert lease.current is None
    assert holder.close.call_count == 2
    listener.close.assert_called_once_with()


def test_recovery_close_error_stays_first_while_lease_cleanup_continues() -> None:
    """Recovery stays on failed unmap, then drops before later cleanup."""
    attachment_error = RuntimeError("attachment close failed")
    attachment = Mock(close=Mock(side_effect=[attachment_error, None]))
    holder = Mock(close=Mock(side_effect=RuntimeError("holder close failed")))
    owner = Mock(close=Mock(side_effect=OSError("reclaim failed")))
    guard = _guard(owner=owner)
    guard._recovery.attachment = attachment
    mirror = guard._recovery.mirror = _RecoveryMirror(("",))
    g3_records = guard._recovery._g3_records = {
        BlockKey(b"g3"): _G3Residency(("",), (0,))
    }
    guard._pool_lease.current = holder

    with pytest.raises(RuntimeError) as first:
        guard.close()

    assert first.value is attachment_error
    assert guard._recovery.attachment is attachment
    assert guard._recovery.mirror is mirror
    assert guard._recovery._g3_records is g3_records
    holder.close.assert_called_once_with()
    owner.close.assert_not_called()

    with pytest.raises(RuntimeError, match="holder close failed"):
        guard.close()

    assert guard._recovery.mirror is None
    assert guard._recovery._g3_records == {}
    # Reclamation ran and failed too; the cleanup error above still surfaces.
    owner.close.assert_called_once_with()


@pytest.mark.parametrize("orphaned", [False, True, "with_successor"])
def test_a_close_refused_by_a_moving_core_retains_the_pool_until_quiescent(
    caplog, orphaned
) -> None:
    """Close keeps everything while the core moves; once quiescent it contains."""
    control = Mock()
    attachment = Mock()
    core = Mock()
    error = RuntimeError("close failed")
    core.close.side_effect = error
    core.is_quiescent.return_value = False
    guard = _guard()
    guard._configured = _tier(16)
    guard._recovery.attachment = attachment
    caplog.set_level(logging.WARNING, logger="kvcr.service.guard")
    if orphaned:
        # A released core whose close failed in polling stays owned. (The
        # failure fences the control channel, so none is attached here.)
        guard._orphans.append(core)
        guard._poll()
        assert guard._failure is error and guard._orphans == [core]
        caplog.clear()
    else:
        guard._control = control
        guard._core = core
    if orphaned == "with_successor":
        # A newer core serving the pool while the released one still registers.
        guard._core = successor = Mock()

    # Still moving bytes: nothing may be unmapped under it.
    with pytest.raises(RuntimeError) as raised:
        guard.close()
    assert raised.value is error
    attachment.close.assert_not_called()
    if orphaned == "with_successor":
        # The refused orphan must not leave the successor polling.
        successor.close.assert_called_once_with()

    # Quiescent: the same failure is contained and everything goes back.
    core.is_quiescent.return_value = True
    guard.close()
    assert caplog.messages == ["KVCR Guard core close failed after reaching quiescence"]
    assert caplog.records[0].exc_info is not None
    assert caplog.records[0].exc_info[1] is error
    attachment.close.assert_called_once_with()
    if not orphaned:
        control.close.assert_called_once_with()


@pytest.mark.parametrize("refused_by", ["geometry", "handback", "hand-over"])
def test_only_a_claim_refused_before_the_pool_moves_costs_nothing(
    monkeypatch,
    refused_by: str,
) -> None:
    """Refusals before the pool moves leave it choosable; failures after are fatal."""
    reported: list[BaseException] = []
    guard = _configurable_guard()
    guard._recovery.attachment = _fake_attachment()
    guard._recovery._journal = Mock()
    guard._failure_callback = lambda _guard, error: reported.append(error)
    control = Mock()

    if refused_by == "hand-over":
        # A hand-back that fails cannot be reported as a refused claim.
        guard._configured = _tier(16)
        guard._serving = True
        guard._recovery.mirror = _RecoveryMirror(("",))
        guard._core = Mock(_block_record_map={})
        failure = OSError("no space left on device")
        guard._hand_back = Mock(side_effect=failure)

        with pytest.raises(OSError, match="no space left"):
            guard._adopt(control, _tier(16))

        assert reported == [failure]
        assert guard._failure is failure
    else:
        guard._hand_back = Mock(
            side_effect=AssertionError("stood down for a bad claim")
        )
        if refused_by == "geometry":
            expected: type[Exception] = ValueError
            tier_config = _tier(_TEST_SPEC.mapping_bytes)
            handback = Mock(return_value=_RecoveryMirror(("",)))
        else:
            expected = RecoveryJournalError
            tier_config = _tier(16)
            handback = Mock(side_effect=RecoveryJournalError("written for other terms"))
        monkeypatch.setattr("kvcr.service.guard.read_handback", handback)

        with pytest.raises(expected):
            guard._adopt(control, tier_config)

        # The service survives these claims, so the pool they failed on must too.
        assert reported == []
        assert guard._failure is None
        assert guard._serving is False
        guard._hand_back.assert_not_called()
        # Nothing was chosen, so a corrected claim can still have this pool.
        assert guard._configured is None
        guard._refuse_incompatible(_tier(32))
    control.close.assert_called_once_with()


def test_a_handback_with_an_unexpected_storage_error_fails() -> None:
    """Only capacity errors (ENOSPC/EDQUOT/ENOMEM) survive at the handback writer."""
    guard = _configurable_guard()
    guard._recovery.mirror = _RecoveryMirror(("",))
    _give_serving_core(guard)
    error = OSError(errno.EIO, "I/O error")
    guard._recovery._write_handback = Mock(side_effect=error)

    with pytest.raises(OSError) as raised:
        guard._hand_back()

    assert raised.value is error


def test_a_handback_without_a_mirror_does_not_close_the_core() -> None:
    """Validate both halves before stopping a core that recovery cannot accept."""
    guard = _configurable_guard()
    core = _give_serving_core(guard)

    with pytest.raises(RecoveryMirrorError, match="no state to hand back"):
        guard._hand_back()

    core.close.assert_not_called()


def test_a_handback_the_filesystem_refuses_leaves_a_cold_pool() -> None:
    """ENOSPC at the pool tail drops the mirror with the handback it refused."""
    guard = _configurable_guard()
    guard._recovery.mirror = _RecoveryMirror(("",))
    _give_serving_core(guard)
    guard._recovery._write_handback = Mock(
        side_effect=OSError(errno.ENOSPC, "No space left on device")
    )

    guard._hand_back()

    assert guard._serving is False
    assert guard._core is None
    assert guard._recovery.mirror is None


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT, errno.ENOMEM])
def test_a_dropped_handback_still_leaves_the_new_lease_mirrored(
    code: int, monkeypatch
) -> None:
    """A capacity-refused handback goes cold, one generation only, never fatal."""
    guard = _configurable_guard()
    guard._control = None
    guard._failure_callback = lambda *_args: None
    guard._configured = _tier(16)
    guard._recovery.mirror = _RecoveryMirror(("",))
    guard._recovery.attachment = _fake_attachment()
    _give_serving_core(guard)
    guard._recovery._journal = _Journal()
    guard._recovery._write_handback = Mock(side_effect=OSError(code, "No space left"))
    prepared = Mock(_block_record_map={})
    monkeypatch.setattr("kvcr.service.guard._KVCRCore", Mock(return_value=prepared))

    guard._adopt(Mock(), _tier(16))

    # The pool went cold, not fatal: a fresh standby is ready but not serving.
    assert guard._serving is False
    assert guard._core is prepared
    prepared._progress.prepare.assert_called_once_with(wait=False)
    prepared.start.assert_not_called()
    # The claimant was told cold; the new lease is still mirrored, so this
    # primary's deposits survive its own death.
    assert guard._recovery.mirror is not None
    # And the grant is retractable: the Guard it stood down can resume.
    assert guard._resumable is True
    guard._recovery._journal.pending = [
        (
            _RECORD_BLOCK,
            b"fresh",
            _RECOVERY_ENCODER.encode(_RecoveryBlock(g2=[("", 1)])),
        )
    ]
    guard._poll()
    assert BlockKey(b"fresh") in guard._recovery.mirror._records


def test_a_grant_that_never_arrived_resumes_the_guard_it_stood_down() -> None:
    """An aborted grant re-promotes after a hand-back; otherwise it releases."""
    guard = _configurable_guard()
    guard._resumable = True
    guard._recovery.mirror = _RecoveryMirror(("",))
    outcomes: list[str] = []
    guard._promote = lambda: outcomes.append("promote")
    guard._release = lambda: outcomes.append("release")

    lease = Mock()
    guard._pool_lease.current = lease
    guard._abort(lease)
    assert outcomes == ["promote"]
    lease.close.assert_called_once_with()
    assert guard._pool_lease.current is None
    assert guard._phase is _Phase.STANDBY

    guard._resumable = False
    stale = Mock()
    guard._pool_lease.current = stale
    guard._abort(stale)
    assert outcomes == ["promote", "release"]
    assert guard._phase is _Phase.IDLE


@pytest.mark.parametrize("mode", ["accepts", "refuses", "serving"])
def test_a_release_drops_its_mirror_after_handing_back_what_it_can(
    mode: str,
) -> None:
    """A mirror the next primary is never told about is a mirror that lies."""
    guard = _configurable_guard()
    control = Mock()
    guard._control = control
    guard._configured = _tier(16)
    guard._recovery.mirror = _RecoveryMirror(("",))
    if mode == "serving":
        _give_serving_core(guard)
    else:
        guard._recovery.mirror.apply(
            *_frame(BlockKey(b"published"), _recovered_record(g2=[("", 0)]))
        )
        tail = _frame(BlockKey(b"tail"), _recovered_record(g2=[("", 1)]))
        guard._recovery._journal = _Journal(pending=[tail])
    guard._recovery._write_handback = Mock(
        side_effect=OSError(errno.ENOSPC, "No space left")
        if mode == "refuses"
        else None
    )

    guard._release()

    assert guard._recovery.mirror is None
    control.close.assert_called_once_with()
    if mode == "accepts":
        (records,) = guard._recovery._write_handback.call_args.args
        assert set(records) == {BlockKey(b"published"), BlockKey(b"tail")}
    elif mode == "serving":
        assert guard._serving is False
        assert guard._core is None


@pytest.mark.parametrize("advertise", [None, "10.1.2.3"])
def test_claim_passes_the_advertise_host_to_the_guard_endpoint(advertise) -> None:
    """The claim's advertise host becomes the Guard's control endpoint; absent,
    the endpoint stays None as before."""
    guard = _configurable_guard()
    guard._adopt = Mock(side_effect=RuntimeError("stop after adopt"))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(RuntimeError, match="stop after adopt"):
        guard._claim(Mock(), _tier(16), ("127.0.0.1", port), advertise)
    control = guard._adopt.call_args.args[0]
    try:
        assert control.endpoint == (
            None if advertise is None else f"tcp://{advertise}:{port}"
        )
    finally:
        control.close()
    # The failed claim gave its listener back.
    assert guard._pool_lease.listener is None
