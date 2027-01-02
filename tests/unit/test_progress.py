# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import fcntl
import logging
import os
import resource
import select
import socket
import threading
import time
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import zmq
from _kvcr_test_utils import _wait_until, free_port
from nixl import nixlRemoteDisconnectError

from kvcr.runtime import progress as progress_module
from kvcr.runtime.control_channels import ZmqPeerControlChannel
from kvcr.runtime.progress import (
    _KVCRProgress,
    _MemDescriptor,
    _ProgressOp,
    _TransferRef,
    _wait_for_wake,
)
from kvcr.types import RegionDescriptor


class _TransferAgent:
    name = "transfer-test"

    def __init__(self) -> None:
        self.state = "DONE"
        self.submit_exception = False
        self.transfer_result = "PROC"
        self.release_failures = 0
        self.check_exception = False
        self.events: list[str] = []
        self.deregistered: list[int] = []
        self.prepared: set[str] = set()
        self.prep_calls: list[tuple[str, str, list[list[int]]]] = []
        self.make_calls: list[tuple[str, list[int], str, list[int]]] = []
        self.prep_failure: str | None = None
        self.dlist_release_failures = 0
        self._next = 0

    def prep_xfer_dlist(self, agent_name, descriptors, *, mem_type, backends):
        assert isinstance(descriptors, np.ndarray)
        assert descriptors.dtype == np.uint64
        assert descriptors.flags.c_contiguous and descriptors.shape[1] == 5
        if mem_type == self.prep_failure:
            raise RuntimeError("preparation failed")
        call = (agent_name, mem_type, descriptors.tolist())
        self.prep_calls.append(call)
        handle = f"dlist-{len(self.prep_calls)}"
        self.prepared.add(handle)
        return handle

    def make_prepped_xfer(
        self,
        operation,
        local_handle,
        local_indices,
        remote_handle,
        remote_indices,
        *,
        notif_msg,
        backends,
    ):
        self.make_calls.append(
            (local_handle, local_indices, remote_handle, remote_indices)
        )

        self._next += 1
        self.events.append(f"make:{operation}:{backends}:{notif_msg!r}")
        return self._next

    def release_dlist_handle(self, handle):
        self.events.append(f"release-dlist:{handle}")
        if self.dlist_release_failures:
            self.dlist_release_failures -= 1
            return False
        self.prepared.remove(handle)

    def get_xfer_descs(
        self, descriptors: list[tuple[int, int, int]], mem_type: str
    ) -> tuple[str, list[tuple[int, int, int]]]:
        self.events.append(f"describe:{mem_type}")
        return mem_type, descriptors

    def initialize_xfer(
        self,
        operation: str,
        local_descriptors: tuple[str, list[tuple[int, int, int]]],
        remote_descriptors: tuple[str, list[tuple[int, int, int]]],
        remote_side_agent: str | bytes,
        *,
        notif_msg: bytes,
        backends: list[str] | None = None,
    ) -> int:
        self._next += 1
        self.events.append(
            "initialize:"
            f"{operation}:{local_descriptors[0]}:{remote_descriptors[0]}:"
            f"{remote_side_agent!r}:{backends}:{notif_msg!r}"
        )
        return self._next

    def transfer(self, handle: int) -> str:
        self.events.append(f"submit:{handle}")
        if self.submit_exception:
            raise RuntimeError("ambiguous submission")
        return self.transfer_result

    def check_xfer_state(self, handle: int) -> str:
        self.events.append(f"check:{handle}")
        if self.check_exception:
            raise RuntimeError("transfer failed")
        return self.state

    def get_xfer_telemetry(self, handle: int) -> SimpleNamespace:
        self.events.append(f"telemetry:{handle}")
        return SimpleNamespace(totalBytes=128)

    def release_xfer_handle(self, handle: int) -> bool:
        self.events.append(f"release-transfer:{handle}")
        if self.release_failures:
            self.release_failures -= 1
            return False
        return True

    def deregister_memory(self, handle: int) -> None:
        assert not self.prepared
        self.deregistered.append(handle)


def _mem(
    element_index: int, *, owner="transfer-test", label="", framework=True
) -> _TransferRef:
    return _TransferRef(owner, element_index, label, framework)


def _transfer_progress(agent: _TransferAgent, *, prepare: bool = True) -> _KVCRProgress:
    progress = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        nixl_agent_name=agent.name,
    )
    progress._nixl_agent = agent
    if prepare:
        regions = (
            {
                "": RegionDescriptor(addr=128, size=128, count=4),
                "small": RegionDescriptor(
                    addr=256, size=64, mem_type="VRAM", label="small"
                ),
            },
            {},
        )
        for name in ("", agent.name, "remote-agent"):
            progress.prepare_memory(name, regions)
    return progress


@pytest.mark.parametrize("fail_post", [False, True])
@pytest.mark.parametrize("error_type", [nixlRemoteDisconnectError, RuntimeError])
def test_typed_disconnect_marks_peer_and_releases_handle(
    monkeypatch, fail_post, error_type
) -> None:
    agent = _TransferAgent()
    progress = _transfer_progress(agent)
    # NIXL keeps a failed handle's status, so every later check fails the same way.
    fail = Mock(side_effect=error_type("failed"))
    monkeypatch.setattr(agent, "check_xfer_state", fail)
    if fail_post:
        monkeypatch.setattr(agent, "transfer", fail)
    transfer_id, _ = progress.submit_transfer(
        "WRITE",
        [_mem(0)],
        [_mem(1, owner="remote-agent")],
        remote_side_agent="remote-agent",
    )
    assert progress._disconnected_remote_agents == (
        {"remote-agent"}
        if fail_post and error_type is nixlRemoteDisconnectError
        else set()
    )
    result = progress.poll_transfer(transfer_id, require_completion=True)
    if error_type is RuntimeError:
        # An untyped failure may leave DMA running, so the handle stays.
        assert result is None and transfer_id in progress._active_transfers
        assert not progress._disconnected_remote_agents
    else:
        assert result == (False, None)
        assert progress._disconnected_remote_agents == {"remote-agent"}
        progress.release_prepared("remote-agent")


@pytest.mark.parametrize("activate", [False, True])
@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG])
def test_prepare_registers_memory_before_backend_activation(
    monkeypatch, caplog, activate, level
) -> None:
    caplog.set_level(level, logger="kvcr.runtime.progress")
    monkeypatch.setattr(progress_module, "_STARTUP_TIMEOUT_SECONDS", 0)
    clock_reads = []
    monkeypatch.setattr(
        progress_module,
        "time",
        SimpleNamespace(
            **{
                **vars(progress_module.time),
                "monotonic_ns": lambda: clock_reads.append(1) or 123,
                "thread_time_ns": lambda: clock_reads.append(1) or 123,
            }
        ),
    )
    events: list[str] = []
    agent = _TransferAgent()
    agent.register_memory = Mock(
        side_effect=lambda *args, **kwargs: events.append("register") or 1
    )

    progress = _KVCRProgress(
        lambda _: events.append("initialize"),
        lambda _, __: ({}, False),
        list,
        lambda: events.append("close"),
        nixl_agent_name=agent.name,
        memory_regions=({}, {"": RegionDescriptor(addr=128, size=128, count=4)}),
        startup_timeout_seconds=1,
    )
    progress._nixl_agent = agent
    monkeypatch.setattr(
        progress, "_capture_agent_metadata", lambda: events.append("metadata")
    )

    progress.prepare()
    assert events == ["register"]
    assert set(progress._prepared) == {"", agent.name}

    if activate:
        progress.start()
    progress.close()
    assert events == (
        ["register", "initialize", "metadata", "close"]
        if activate
        else ["register", "close"]
    )
    assert agent.deregistered == [1]
    assert progress.is_quiescent()
    with pytest.raises(RuntimeError, match="once"):
        progress.start()
    # Stages are tracked either way; only DEBUG reads clocks and logs them.
    assert progress._startup_stage == "cleanup"
    stages = [m for m in caplog.messages if "progress_startup_stage " in m]
    assert bool(stages) is bool(clock_reads) is (level == logging.DEBUG)


@pytest.mark.parametrize("prepared", [False, True])
def test_instance_startup_budget_remains_bounded(monkeypatch, prepared) -> None:
    """A longer default must not hide a blocked instance's shorter deadline."""
    join_timeout = progress_module._JOIN_TIMEOUT_SECONDS
    entered, release = threading.Event(), threading.Event()

    def initialize_agent():
        entered.set()
        assert release.wait(5)

    progress = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        startup_timeout_seconds=0.001,
    )
    monkeypatch.setattr(progress, "_initialize_nixl", initialize_agent)
    try:
        with pytest.raises(RuntimeError, match="timed out after 0.001s"):
            (progress.prepare if prepared else progress.start)()
        assert entered.wait(1)
        # Close cannot cancel initialization, so nothing may be released yet.
        monkeypatch.setattr(progress_module, "_JOIN_TIMEOUT_SECONDS", 0.01)
        with pytest.raises(RuntimeError, match="did not stop"):
            progress.close()
        assert not progress.is_quiescent()
    finally:
        monkeypatch.setattr(progress_module, "_JOIN_TIMEOUT_SECONDS", join_timeout)
        release.set()
        progress.close()
    assert progress.is_quiescent()


def test_start_bounds_its_wait_for_a_background_preparation(monkeypatch) -> None:
    """A stalled registration fails start() instead of parking its caller."""
    entered, release = threading.Event(), threading.Event()

    def register() -> None:
        entered.set()
        assert release.wait(5)

    progress = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        startup_timeout_seconds=0.001,
    )
    monkeypatch.setattr(progress, "_initialize_nixl", lambda: None)
    monkeypatch.setattr(progress, "_register_memory_regions", register)
    progress.prepare(wait=False)
    assert entered.wait(1)
    try:
        with pytest.raises(RuntimeError, match="preparation timed out after 0.001s"):
            progress.start()
        # The registration is still running: nothing was activated or released.
        assert not progress._activate.is_set()
        assert not progress.is_quiescent()
    finally:
        release.set()
    progress.close()
    assert progress.is_quiescent()


@pytest.mark.parametrize("wait", [progress_module._wait_for_wake, None])
def test_close_drains_queued_submissions(monkeypatch, wait) -> None:
    entered, resume, stopping = (threading.Event() for _ in range(3))
    received = []
    schedule_poll = Mock()
    flushed = ["teardown"]

    def poll(_progress, items):
        entered.set()
        assert resume.wait(5)
        received.extend(items)
        return {}, False

    progress = _KVCRProgress(
        lambda _: None,
        poll,
        lambda: [flushed.pop()] if progress._close_requested and flushed else [],
        lambda: None,
        wait_for_input=wait,
        schedule_poll=schedule_poll,
    )
    progress.start()
    assert entered.wait(5)
    progress.submit("queued")
    monkeypatch.setattr(progress._activate, "set", stopping.set)
    closer = threading.Thread(target=progress.close)
    closer.start()
    try:
        assert stopping.wait(5)
    finally:
        resume.set()
        closer.join(5)
    assert not closer.is_alive()
    assert received == ["queued"]
    assert progress.take_completed() == ["teardown"]
    schedule_poll.assert_not_called()


@pytest.mark.parametrize(
    ("transfer_result", "polls_state"),
    [("PROC", True), ("DONE", False)],
    ids=["async", "sync"],
)
def test_progress_submits_and_completes_transfer(
    transfer_result: str, polls_state: bool
) -> None:
    agent = _TransferAgent()
    agent.transfer_result = transfer_result
    progress = _transfer_progress(agent)
    transfer_id, submitted = progress.submit_transfer(
        "WRITE",
        (_mem(0),),
        (_mem(1, owner="remote-agent"),),
        remote_side_agent="remote-agent",
        notif_msg=b"done",
        capture_telemetry=True,
    )

    assert submitted
    assert "make:WRITE:[]:b'done'" in agent.events
    result = progress.poll_transfer(transfer_id)
    assert result is not None
    success, telemetry_result = result
    assert success
    assert any(event.startswith("check:") for event in agent.events) is polls_state
    assert telemetry_result is not None
    assert telemetry_result.totalBytes == 128
    telemetry = agent.events.index("telemetry:1")
    release = agent.events.index("release-transfer:1")
    assert telemetry < release


@pytest.mark.parametrize("submit_exception", [False, True])
def test_progress_retries_release_while_operation_is_active(
    monkeypatch, submit_exception: bool
) -> None:
    warning = Mock(side_effect=OSError("log full"))
    monkeypatch.setattr(progress_module.logger, "warning", warning)
    agent = _TransferAgent()
    agent.state = "PROC"
    agent.submit_exception = submit_exception
    agent.transfer_result = "UNKNOWN"
    release = Mock(side_effect=[RuntimeError("release failed"), False, True])
    monkeypatch.setattr(agent, "release_xfer_handle", release)
    progress = _transfer_progress(agent)
    transfer_id, submitted = progress.submit_transfer(
        "READ",
        (_mem(0),),
        (_mem(1, owner="remote-agent"),),
        remote_side_agent="remote-agent",
    )

    assert not submitted
    warning.assert_called_once()
    assert progress.poll_transfer(transfer_id) is None
    release.assert_not_called()
    agent.state = "ERR"
    assert progress.poll_transfer(transfer_id) is None
    assert progress.poll_transfer(transfer_id) is None
    assert progress.poll_transfer(transfer_id) == (False, None)
    assert release.call_args_list == [call(1)] * 3


def test_progress_reports_rejected_transfer_submission() -> None:
    agent = _TransferAgent()
    agent.transfer_result = "ERR"
    progress = _transfer_progress(agent)
    transfer_id, submitted = progress.submit_transfer(
        "READ",
        (_mem(0),),
        (_mem(1, owner="remote-agent"),),
        remote_side_agent="remote-agent",
    )

    assert not submitted
    result = progress.poll_transfer(transfer_id)
    assert result is not None
    success, _ = result
    assert not success


def test_progress_treats_poll_exception_as_terminal_failure(monkeypatch) -> None:
    monkeypatch.setattr(
        progress_module.logger, "warning", Mock(side_effect=OSError("log full"))
    )
    agent = _TransferAgent()
    agent.check_exception = True
    progress = _transfer_progress(agent)
    transfer_id, _ = progress.submit_transfer(
        "WRITE",
        (_mem(0),),
        (_mem(1, owner="remote-agent"),),
        remote_side_agent="remote-agent",
    )

    result = progress.poll_transfer(transfer_id)
    assert result is not None
    success, _ = result
    assert not success
    assert agent.events[-1] == "release-transfer:1"


def test_progress_supports_backend_scoped_local_g3_descriptors() -> None:
    agent = _TransferAgent()
    progress = _transfer_progress(agent)
    transfer_id, _ = progress.submit_transfer(
        "READ",
        (_MemDescriptor("DRAM", 128, 128, 0),),
        (_MemDescriptor("FILE", 0, 128, 7),),
        remote_side_agent=agent.name,
        backend="MOCK",
    )

    assert "initialize:READ:DRAM:FILE:'transfer-test':['MOCK']:b''" in agent.events
    result = progress.poll_transfer(transfer_id)
    assert result is not None
    success, _ = result
    assert success


@pytest.mark.parametrize(
    ("local", "remote", "remote_agent", "message"),
    [
        ((), (_mem(0, owner="remote-agent"),), "remote-agent", "non-empty"),
        ((_mem(0),), (_mem(0),), "", "remote-side agent"),
        (
            (_mem(0, label="missing"),),
            (_mem(0, owner="remote-agent"),),
            "remote-agent",
            "framework registration",
        ),
        (
            (_mem(0, label=":part"),),
            (_mem(0, owner="remote-agent"),),
            "remote-agent",
            "framework registration",
        ),
        (
            (_mem(0, label="small", framework=False),),
            (_mem(0, label="small", owner="remote-agent"),),
            "remote-agent",
            "KVCR registration",
        ),
        (
            (_mem(0), _mem(0, label="small")),
            (_mem(0, owner="remote-agent"), _mem(1, owner="remote-agent")),
            "remote-agent",
            "cannot mix memory types",
        ),
        ((_mem(0, framework=1),), (_mem(0),), "remote-agent", "framework"),
        ((_mem(0, label=None),), (_mem(0),), "remote-agent", "label"),
        (
            (_MemDescriptor("DRAM", 128, 128, 0),),
            (_mem(0),),
            "remote-agent",
            "_TransferRef",
        ),
        ((_mem(0),), (_mem(0),), "remote-agent", "owning agent"),
        *[
            (prefix + (_mem(index),), (_mem(0),), "remote-agent", "element_index")
            for index in (-1, 4, True, 0.0)
            for prefix in ((), (_mem(0),))
        ],
    ],
)
def test_progress_rejects_invalid_transfer(
    local, remote, remote_agent, message
) -> None:
    agent = _TransferAgent()
    progress = _transfer_progress(agent)

    with pytest.raises(ValueError, match=message):
        progress.submit_transfer("WRITE", local, remote, remote_side_agent=remote_agent)

    assert not agent.make_calls
    assert not agent.events
    assert not progress._active_transfers


@pytest.mark.parametrize(
    ("local", "remote"),
    [
        ((_mem(0),), (_mem(0, label="small", owner="remote-agent"),)),
        ((_mem(0), _mem(1)), (_mem(2, owner="remote-agent"),)),
    ],
    ids=["size", "count"],
)
def test_progress_delegates_descriptor_alignment_to_nixl(local, remote) -> None:
    agent = _TransferAgent()
    agent.make_prepped_xfer = Mock(side_effect=RuntimeError("NIXL rejected unaligned"))
    progress = _transfer_progress(agent)

    with pytest.raises(RuntimeError, match="NIXL rejected unaligned"):
        progress.submit_transfer(
            "WRITE", local, remote, remote_side_agent="remote-agent"
        )

    agent.make_prepped_xfer.assert_called_once()
    assert progress._active_transfers == {}


def test_progress_reuses_strided_catalogs_with_physical_indices() -> None:
    agent = _TransferAgent()
    progress = _transfer_progress(agent, prepare=False)
    regions = (
        {
            "gpu": RegionDescriptor(
                addr=5000,
                size=16,
                mem_type="VRAM",
                device_Id=3,
                label="gpu",
                stride=32,
                count=8,
            ),
            "pool:*": RegionDescriptor(
                addr=1000, size=16, label="pool:*", stride=64, count=3
            ),
            "pool:k": RegionDescriptor(
                addr=2000, size=16, label="pool:k", stride=32, count=2
            ),
        },
        {"pool": RegionDescriptor(addr=3000, size=16, label="pool", count=4)},
    )
    progress.prepare_memory("", regions)
    progress.prepare_memory(
        "native-peer",
        (dict(reversed(regions[0].items())), regions[1]),
        owner_name="remote-agent",
    )
    with pytest.raises(RuntimeError, match="already initialized"):
        progress.prepare_memory("native-peer", ({}, {}))
    # Repeat framework labels with different indices to verify cached offsets.
    local = (
        _mem(1, label="pool:k"),
        _mem(2, label="pool:v"),
        _mem(3, label="pool:k", framework=False),
        _mem(0, label="pool:k"),
    )
    remote = (
        _mem(1, owner="remote-agent", label="pool:v", framework=False),
        _mem(0, owner="remote-agent", label="pool:k"),
        _mem(1, owner="remote-agent", label="pool:v"),
        _mem(1, owner="remote-agent", label="pool:k"),
    )
    for _ in range(2):
        transfer_id, submitted = progress.submit_transfer(
            "WRITE", local, remote, remote_side_agent="native-peer", backend="UCX"
        )
        assert submitted
        progress.poll_transfer(transfer_id)
    assert agent.prep_calls == [
        ("", "VRAM", [[5000, 16, 3, 32, 8]]),
        (
            "",
            "DRAM",
            [[1000, 16, 0, 64, 3], [2000, 16, 0, 32, 2], [3000, 16, 0, 16, 4]],
        ),
        (
            "native-peer",
            "DRAM",
            [[2000, 16, 0, 32, 2], [1000, 16, 0, 64, 3], [3000, 16, 0, 16, 4]],
        ),
        ("native-peer", "VRAM", [[5000, 16, 3, 32, 8]]),
    ]
    assert agent.make_calls == [
        ("dlist-2", [4, 2, 8, 3], "dlist-3", [6, 0, 3, 1]),
        ("dlist-2", [4, 2, 8, 3], "dlist-3", [6, 0, 3, 1]),
    ]
    assert agent.events.count("make:WRITE:['UCX']:b''") == 2


@pytest.mark.parametrize("release_failures", [0, 2])
def test_progress_preparation_failure_is_fatal(release_failures) -> None:
    agent = _TransferAgent()
    progress = _transfer_progress(agent, prepare=False)
    progress._memory_regions = (
        {"": RegionDescriptor(addr=128, size=128)},
        {"gpu": RegionDescriptor(addr=256, size=128, mem_type="VRAM", label="gpu")},
    )
    agent.register_memory = Mock(side_effect=[7, 8])
    agent.prep_failure = "VRAM"
    agent.dlist_release_failures = release_failures

    with pytest.raises(RuntimeError, match="prepar"):
        progress.start()
    with pytest.raises(RuntimeError, match="prepar"):
        progress.close()

    assert bool(agent.prepared) == bool(release_failures)
    if release_failures:
        assert agent.deregistered == []
        assert progress.nixl_agent is agent
        assert not progress.is_quiescent()
        progress._close_nixl()
    assert not agent.prepared
    assert agent.deregistered == [8, 7]
    assert progress.is_quiescent()


def test_progress_close_retries_operations_until_they_release() -> None:
    class Operation(_ProgressOp):
        close_attempts = 0

        def progress(
            self,
            _progress: _KVCRProgress,
            _event: object | None,
        ) -> tuple[bool, bool]:
            return False, False

        def close(self, _progress: _KVCRProgress) -> bool:
            self.close_attempts += 1
            return self.close_attempts == 2

    progress = _transfer_progress(_TransferAgent())
    operation = Operation(op_id=("test", 1), keys=frozenset())
    progress._in_flight_ops[operation.op_id] = operation

    progress._close_progress_ops()

    assert operation.close_attempts == 2
    assert progress._in_flight_ops == {}


@pytest.mark.parametrize(
    "attribute",
    ["_active_transfers", "_in_flight_ops", "_memory_registrations", "_prepared"],
)
def test_progress_quiescence_tracks_native_state(attribute: str) -> None:
    """Quiescence requires every native-state container to be empty."""
    progress = _transfer_progress(_TransferAgent(), prepare=False)
    held = getattr(progress, attribute)
    if isinstance(held, dict):
        held[0] = object()
    else:
        held.append(object())

    assert not progress.is_quiescent()
    held.clear()
    assert progress.is_quiescent()


def test_progress_cleanup_continues_after_operation_close_failure(
    monkeypatch,
) -> None:
    cleaned = []
    progress = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: cleaned.append("backend"),
    )
    progress._stop_requested = True
    progress._activate.set()

    def fail_operation_cleanup() -> None:
        raise RuntimeError("operation cleanup failed")

    monkeypatch.setattr(progress, "_close_progress_ops", fail_operation_cleanup)
    monkeypatch.setattr(progress, "_close_nixl", lambda: cleaned.append("nixl"))

    progress._run()

    assert cleaned == ["backend", "nixl"]


def test_progress_does_not_deregister_memory_with_an_active_transfer() -> None:
    agent = _TransferAgent()
    progress = _transfer_progress(agent)
    progress._memory_registrations.append(7)
    transfer_id, _ = progress.submit_transfer(
        "WRITE",
        (_mem(0),),
        (_mem(1, owner="remote-agent"),),
        remote_side_agent="remote-agent",
    )
    agent.release_failures = 1
    assert progress.poll_transfer(transfer_id) is None

    with pytest.raises(RuntimeError, match="active transfers"):
        progress._close_nixl()
    with pytest.raises(RuntimeError, match="active transfers"):
        progress.release_prepared("remote-agent")

    assert progress.nixl_agent is agent
    assert agent.deregistered == []
    assert len(agent.prepared) == 6
    assert progress.poll_transfer(transfer_id) == (True, None)

    progress._close_nixl()
    assert agent.deregistered == [7]
    assert progress._nixl_agent is None


@pytest.mark.parametrize(
    ("batch_size", "first_count"),
    [(2, 2), (0, 3)],
    ids=["bounded", "unlimited"],
)
def test_iteration_batching(batch_size: int, first_count: int) -> None:
    submitted = [object() for _ in range(3)]
    published = [object() for _ in range(3)]
    seen: list[object] = []
    outbound: list[object] = []
    schedule_calls: list[None] = []

    def poll(
        _progress: _KVCRProgress,
        items: list[object],
    ) -> tuple[dict[object, object], bool]:
        if not seen:
            outbound.extend(published)
        seen.extend(items)
        return {}, bool(items)

    def flush() -> list[object]:
        items = list(outbound)
        outbound.clear()
        return items

    progress = _KVCRProgress(
        lambda _: None,
        poll,
        flush,
        lambda: None,
        batch_size=batch_size,
        schedule_poll=lambda: schedule_calls.append(None),
    )
    for item in submitted:
        progress.submit(item)

    assert progress._run_one_iteration()
    assert seen == submitted[:first_count]
    assert progress.has_poll_work()
    assert len(schedule_calls) == 1
    assert progress.take_completed() == published[:first_count]
    assert not progress.has_poll_work()

    has_more = first_count < len(submitted)
    assert progress._run_one_iteration() is has_more
    assert seen == submitted
    assert len(schedule_calls) == (2 if has_more else 1)
    assert progress.take_completed() == published[first_count:]
    assert progress.take_completed() == []


def test_real_thread_owns_lifecycle_and_transfers_same_object() -> None:
    main_thread = threading.get_ident()
    lifecycle_threads: list[int] = []
    stepped = threading.Event()
    update = object()
    outbound: list[object] = []

    def initialize(_progress: _KVCRProgress) -> None:
        lifecycle_threads.append(threading.get_ident())

    class Operation(_ProgressOp):
        def progress(
            self,
            _progress: _KVCRProgress,
            event: object | None,
        ) -> tuple[bool, bool]:
            assert event is None
            lifecycle_threads.append(threading.get_ident())
            outbound.append(update)
            stepped.set()
            return True, True

        def close(self, _progress: _KVCRProgress) -> bool:
            lifecycle_threads.append(threading.get_ident())
            return True

    item = Operation(op_id=("test", 1), keys=frozenset())
    assert isinstance(item, _ProgressOp)

    def poll(
        _progress: _KVCRProgress,
        items: list[object],
    ) -> tuple[dict[object, object], bool]:
        assert items == []
        return {}, False

    def flush() -> list[object]:
        items = list(outbound)
        outbound.clear()
        return items

    def close() -> None:
        lifecycle_threads.append(threading.get_ident())

    progress = _KVCRProgress(initialize, poll, flush, close)
    progress.start()
    progress.submit(item)
    assert stepped.wait(timeout=1)
    progress.close()

    completed = progress.take_completed()
    assert completed == [update, item]
    assert completed[1] is item
    assert lifecycle_threads
    assert len(set(lifecycle_threads)) == 1
    assert lifecycle_threads[0] != main_thread


@pytest.mark.parametrize("prepared", [False, True])
def test_startup_failure_is_reported_to_main(monkeypatch, prepared) -> None:
    expected = RuntimeError("startup failed")

    def initialize(_progress: _KVCRProgress) -> None:
        raise expected

    wakes: list[None] = []
    progress = _KVCRProgress(
        initialize,
        lambda _, items: ({}, False),
        lambda: [],
        lambda: None,
        schedule_poll=lambda: wakes.append(None),
    )
    if prepared:
        # A preparer that already died is not restarted.
        monkeypatch.setattr(progress, "_initialize_nixl", Mock(side_effect=expected))
        progress.prepare(wait=False)
        progress._thread.join(5)

    with pytest.raises(RuntimeError, match="startup failed") as exc_info:
        progress.start()
    assert exc_info.value is expected
    assert wakes == []


@pytest.mark.parametrize("fail_in", ["init", "create_backend"])
def test_failed_nixl_init_releases_temporary_agent_resource(
    monkeypatch, fail_in: str
) -> None:
    bound_ports: list[int] = []

    class _SocketAgent:
        def __init__(self, _name: str, _cfg: dict[str, object]) -> None:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.bind(("127.0.0.1", 0))
            self._sock.listen(1)
            bound_ports.append(self._sock.getsockname()[1])
            if fail_in == "init":
                raise RuntimeError("agent init failed")

        def create_backend(self, _backend: str, _options: dict[str, str]) -> None:
            raise RuntimeError("backend init failed")

        def __del__(self) -> None:
            self._sock.close()

    monkeypatch.setattr(
        "kvcr.runtime.progress.nixl_agent_config", lambda **kwargs: kwargs
    )
    monkeypatch.setattr("kvcr.runtime.progress.nixl_agent", _SocketAgent)

    progress = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        dram_backends={"LIBFABRIC": {"num_threads": "8"}},
        nixl_agent_name="failed-agent",
        nixl_listen_port=0,
    )
    expected_msg = "agent init failed" if fail_in == "init" else "backend init failed"
    with pytest.raises(RuntimeError, match=expected_msg):
        progress.start()
    assert progress._nixl_agent is None
    assert len(bound_ports) == 1

    # Rebinding verifies that the stored exception didn't retain the listener.
    rebound = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        rebound.bind(("127.0.0.1", bound_ports[0]))
    finally:
        rebound.close()


@pytest.mark.parametrize("wait", [progress_module._wait_for_wake, None])
def test_loop_failure_is_reported_to_main(monkeypatch, wait) -> None:
    expected = RuntimeError("loop failed")
    wake_write_started = threading.Event()
    wakes: list[None] = []

    def poll(
        _progress: _KVCRProgress,
        items: list[object],
    ) -> tuple[dict[object, object], bool]:
        if items:
            assert wake_write_started.wait(5)
            raise expected
        return {}, False

    progress = _KVCRProgress(
        lambda _: None,
        poll,
        lambda: [],
        lambda: None,
        wait_for_input=wait,
        schedule_poll=lambda: wakes.append(None),
    )
    progress.start()
    reader_ref, writer_ref = map(weakref.ref, progress._wake_pipe[:2])
    writer_fd = progress._wake_pipe[2]
    write = os.write

    def write_after_exit(fd, data):
        if fd == writer_fd:
            # The worker consumes the queued item and exits before this wake write.
            wake_write_started.set()
            progress._thread.join(5)
            assert not progress._thread.is_alive()
        return write(fd, data)

    with monkeypatch.context() as patch:
        patch.setattr(os, "write", write_after_exit)
        progress.submit(object())
    assert wake_write_started.is_set()
    assert reader_ref() is None and writer_ref() is None
    assert progress.has_poll_work()
    assert len(wakes) == 1

    with pytest.raises(RuntimeError, match="loop failed") as exc_info:
        progress.close()
    assert exc_info.value is expected


class _WaitRecorder:
    """Record the progress thread's waits and signal when a long idle wait begins."""

    LONG_WAIT_SECONDS = 0.5

    def __init__(self, monkeypatch, wait_for_input=_wait_for_wake) -> None:
        self.waits: list[float] = []
        self.long_wait_woken: list[bool] = []
        self.long_wait = threading.Event()

        def wait(wake_fd: int, timeout: float) -> bool:
            self.waits.append(timeout)
            long = timeout >= self.LONG_WAIT_SECONDS
            if long:
                # Only a wakeup ends the wait, however late the test thread runs.
                timeout = progress_module._IDLE_WAIT_MAX_SECONDS
                self.long_wait.set()
            woken = wait_for_input(wake_fd, timeout)
            if long:
                self.long_wait_woken.append(woken)
            return woken

        self.wait_for_input = wait
        # Let an idle wait back off far enough that only a wakeup ends it early.
        monkeypatch.setattr(progress_module, "_IDLE_WAIT_MAX_SECONDS", 10.0)


@pytest.mark.parametrize("wake", ["submit", "peer"])
def test_idle_wait_backs_off_until_a_wakeup(monkeypatch, wake) -> None:
    # Peer control traffic arrives on a socket only the progress thread reads, so it
    # must end an idle wait just as a local submission does.
    channel = ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1")
    waits = _WaitRecorder(monkeypatch, channel.wait_for_input)
    received = threading.Event()

    def poll(_progress, items):
        if not channel.recv() and not items:
            return {}, False
        received.set()
        return {}, True

    progress = _KVCRProgress(
        lambda _: channel.initialize(),
        poll,
        list,
        channel.close,
        wait_for_input=waits.wait_for_input,
    )
    progress.start()
    push = zmq.Context.instance().socket(zmq.PUSH)
    push.linger = 0
    try:
        assert waits.long_wait.wait(5)
        if wake == "submit":
            progress.submit("item")
        else:
            push.connect(channel.endpoint)
            push.send(b"peer")
        assert received.wait(5)
        # The wakeup, not the timeout, ended the long wait.
        assert waits.long_wait_woken[:1] == [True]
    finally:
        progress.close()
        push.close()


@pytest.mark.parametrize("work", ["operation", "backend_retry"])
def test_pending_work_keeps_the_short_poll_interval(monkeypatch, work) -> None:
    # Work that only advances when polled, such as a retry nothing will signal, must
    # not let the loop back off.
    waits = _WaitRecorder(monkeypatch)
    pending, retrying, woke_on_submit = (threading.Event() for _ in range(3))
    polled_at: list[int] = []

    class Operation(_ProgressOp):
        def progress(self, _progress, _event) -> tuple[bool, bool]:
            polled_at.append(len(waits.waits))
            return not pending.is_set(), False

    def poll(_progress, items):
        if "wake" in items:
            woke_on_submit.set()
        if retrying.is_set():
            polled_at.append(len(waits.waits))
        return {}, bool(items)

    progress = _KVCRProgress(
        lambda _: None,
        poll,
        list,
        lambda: None,
        wait_for_input=waits.wait_for_input,
        needs_poll=retrying.is_set,
    )
    progress.start()
    try:
        assert waits.long_wait.wait(5)
        pending.set()
        if work == "operation":
            progress.submit(Operation(op_id=("test", 1), keys=frozenset()))
        else:
            retrying.set()
            progress.submit("retry")
        _wait_until(lambda: len(polled_at) >= 20, timeout=5)
        while_pending = waits.waits[polled_at[0] : polled_at[19]]
        assert len(while_pending) >= 15
        assert set(while_pending) == {progress_module._IDLE_WAIT_SECONDS}

        # While active work is still pending, a new submission interrupts the wait.
        short_wait = progress_module._IDLE_WAIT_SECONDS
        waits.long_wait.clear()
        waits.long_wait_woken.clear()
        monkeypatch.setattr(progress_module, "_IDLE_WAIT_SECONDS", 10.0)
        assert waits.long_wait.wait(5)
        monkeypatch.setattr(progress_module, "_IDLE_WAIT_SECONDS", short_wait)
        progress.submit("wake")
        assert woke_on_submit.wait(5)
        assert waits.long_wait_woken == [True]

        # With nothing pending, the loop backs off again.
        waits.long_wait.clear()
        pending.clear()
        retrying.clear()
        assert waits.long_wait.wait(5)
    finally:
        progress.close()


def test_close_exits_without_another_idle_wait(monkeypatch) -> None:
    # The iteration that consumes the stop request finds no other work, so the
    # loop must exit then rather than start another idle wait.
    waits = _WaitRecorder(monkeypatch)
    progress = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        wait_for_input=waits.wait_for_input,
    )
    progress.start()
    assert waits.long_wait.wait(5)
    started = len(waits.waits)
    progress.close()
    # close() ended the long wait, and the loop exited without another.
    assert waits.long_wait_woken[:1] == [True]
    assert waits.waits[started:] == []


def test_wake_wait_accepts_descriptors_past_the_select_limit() -> None:
    # A process with many open files can get a wake pipe numbered past FD_SETSIZE,
    # which select() rejects; the idle wait must still work.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    high, limit = 1500, 1600
    if hard != resource.RLIM_INFINITY and hard < limit:
        pytest.skip(f"open-file limit {hard} cannot reach descriptor {high}")
    if soft != resource.RLIM_INFINITY and soft < limit:
        resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    read, write = os.pipe()
    duplicate = None
    try:
        duplicate = fcntl.fcntl(read, fcntl.F_DUPFD, high)
        assert not _wait_for_wake(duplicate, 0)
        os.write(write, b"\0")
        assert _wait_for_wake(duplicate, 1)

        progress = _KVCRProgress(
            lambda _: None,
            lambda *_: ({}, False),
            list,
            lambda: None,
            wait_for_input=None,
        )
        progress._wake_pipe = (Mock(fileno=lambda: duplicate), None, write)
        progress._local_poller.register(duplicate, select.POLLIN)
        progress._wait_for_work(progress_module._IDLE_WAIT_SECONDS)
        assert not _wait_for_wake(duplicate, 0)
    finally:
        for descriptor in (read, write, duplicate):
            if descriptor is not None:
                os.close(descriptor)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.mark.parametrize("failed", [True, False])
def test_cuda_completion_keeps_other_copies_polling_briefly(monkeypatch, failed):
    progress = _transfer_progress(_TransferAgent(), prepare=False)
    now = 1.0
    waits = []
    clock = Mock(wraps=progress_module.time, monotonic=lambda: now, sleep=waits.append)
    monkeypatch.setattr(progress_module, "time", clock)
    progress._cuda = Mock()
    progress._cuda.poll.side_effect = [True, False, False, False, True]
    for i in range(2):
        stream = progress_module._CudaStream(0, i, None)
        progress._active_transfers[i] = progress_module._TransferState(stream, "gpu")
    if failed:
        progress._active_transfers[0].outcome = False
    assert progress.poll_transfer(0) == (not failed, None)

    # Check the wait immediately, then at 3.9 and 4.1 ms after completion.
    elapsed = iter((0, 0.0039, 0.0041))

    def poll(p, _):
        nonlocal now
        if p.poll_transfer(1) is not None:
            p._stop_requested = True
        else:
            now = 1.0 + next(elapsed)
        return {}, False

    progress._poll = poll
    progress._wait_for_work = waits.append
    progress._activate.set()
    progress._run()
    progress.raise_if_failed()
    assert waits == ([0.001] * 3 if failed else [50e-6, 50e-6, 0.001])


def test_idle_sweep_failure_interrupts_progress(monkeypatch):
    waits = _WaitRecorder(monkeypatch)
    progress = _KVCRProgress(
        lambda _: None,
        lambda *_: ({}, False),
        list,
        lambda: None,
        wait_for_input=waits.wait_for_input,
    )
    progress.start()
    try:
        assert waits.long_wait.wait(3)
        progress.fail_idle_sweep(RuntimeError("sweep failed"))
        _wait_until(progress.has_poll_work)
        assert waits.long_wait_woken[0]
        with pytest.raises(RuntimeError, match="sweep failed"):
            progress.raise_if_failed()
    finally:
        with pytest.raises(RuntimeError, match="sweep failed"):
            progress.close()


def test_local_pipe_drains_wakes_across_batches(monkeypatch):
    seen = []
    done, waiting, resume = (threading.Event() for _ in range(3))

    def poll(_, items):
        seen.extend(items)
        if len(seen) == 2:
            done.set()
        return {}, bool(items)

    progress = _KVCRProgress(
        lambda _: None, poll, list, lambda: None, batch_size=1, wait_for_input=None
    )
    wait = progress._wait_for_work

    def delay_wait(_):
        waiting.set()
        assert resume.wait(5)
        wait(5)

    monkeypatch.setattr(progress, "_wait_for_work", delay_wait)
    progress.start()
    try:
        assert waiting.wait(2)
        progress.submit("first")
        progress.submit("second")
        resume.set()
        assert done.wait(2)
        assert seen == ["first", "second"]
    finally:
        resume.set()
        progress.close()


@pytest.mark.parametrize("failed", [True, False])
def test_local_pipe_interrupts_idle_wait(monkeypatch, failed):
    progress = _KVCRProgress(
        lambda _: None, lambda *_: ({}, False), list, lambda: None, wait_for_input=None
    )
    waiting, woken = threading.Event(), threading.Event()
    wait = progress._wait_for_work

    def long_wait(_):
        waiting.set()
        started = time.monotonic()
        wait(5)
        if time.monotonic() - started < 3:
            woken.set()

    monkeypatch.setattr(progress, "_wait_for_work", long_wait)
    progress.start()
    try:
        assert waiting.wait(2)
        if failed:
            progress.fail_idle_sweep(RuntimeError("worker failed"))
        else:
            progress.close()
        assert woken.wait(2)
    finally:
        if failed:
            with pytest.raises(RuntimeError, match="worker failed"):
                progress.close()
        else:
            progress.close()
