# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CUDA IPC eligibility, peer delivery and cleanup."""

import ctypes
import mmap
import multiprocessing
import threading
from contextlib import closing
from functools import partial
from itertools import cycle
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock

import msgspec
import pytest
from _kvcr_test_utils import (
    _OPEN_KVCRS,
    _buffer_region,
    _decode_control_message,
    _fake_cuda_runtime,
    _mem_descriptor,
    _poll_until,
    _PrefixAdapter,
    _router_hint,
    _start_write_sent,
    _write_done_notification,
    free_port,
)
from test_kvcr_remote_target import _Pair, _probe_ack

from kvcr import KVCR, KVCRBindings
from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
from kvcr.runtime import local_cuda, progress
from kvcr.runtime.control_channels import ZmqPeerControlChannel
from kvcr.runtime.core import DURATION_METRIC, TRANSFER_BYTES_METRIC
from kvcr.service.memory import KVCRPoolAttachment, KVCRPoolSpec, _KVCRPoolOwner
from kvcr.service.protocol import _GuardLeaseRefused, _PoolAccess
from kvcr.types import BlockKey, OpEntryStatus, RegionDescriptor


def test_cuda_ipc_requires_another_process_on_the_same_boot(monkeypatch):
    _fake_cuda_runtime(monkeypatch)
    monkeypatch.setenv("KVCR_CUDA_IPC", "1")
    boot = Mock(return_value="a" * 32)
    monkeypatch.setattr(local_cuda.Path, "read_text", boot)
    copier = local_cuda._CudaCopier.create(({}, {}), Mock())
    assert not copier.is_ipc_peer(local_cuda._ipc_identity())
    # A fork inherits the module's random token, a container can reuse a PID.
    monkeypatch.setattr(local_cuda.os, "getpid", lambda: 123456789)
    assert copier.is_ipc_peer(local_cuda._ipc_identity())
    boot.return_value = "b" * 32
    assert not copier.is_ipc_peer(local_cuda._ipc_identity())
    boot.side_effect = OSError()
    assert local_cuda._ipc_identity() is None


_IPC_KEY = BlockKey((123).to_bytes(8, "big"))
_SOURCE = (b"n" * 16, b"s" * 16)
_TARGET = (b"n" * 16, b"t" * 16)


def _ipc_pair(
    monkeypatch,
    identity=_SOURCE,
    *,
    mapped_size=48,
    source_devices=(1, 0),
    source_config=None,
):
    rt = _fake_cuda_runtime(monkeypatch)
    rt.cudaGetDeviceCount = Mock(side_effect=[(0, len(source_devices)), (0, 2)])
    monkeypatch.setenv("KVCR_CUDA_IPC", "1")
    monkeypatch.setattr(
        local_cuda, "_ipc_identity", Mock(side_effect=[identity, _TARGET])
    )

    class Handle(ctypes.Structure):
        _fields_ = [("data", ctypes.c_char * 64)]

        def getPtr(self):
            return ctypes.addressof(self)

    # The importing process sees the same allocation at a different address.
    mapped = ctypes.create_string_buffer(b"?" * 48, 48)

    def device_uuid(ordinal):
        # Each peer can have a different CUDA_VISIBLE_DEVICES order.
        if threading.current_thread() is source.kvcr._core._progress._thread:
            ordinal = source_devices[ordinal]
        return 0, SimpleNamespace(bytes=bytes([ordinal + 1]) * 16)

    def address_range(addr):
        if addr == ctypes.addressof(mapped):
            return 0, addr, mapped_size
        return 0, ctypes.addressof(target.primary), len(target.primary)

    def open_handle(handle, flags):
        assert handle.data == b"ticket" and flags == rt.cudaIpcMemLazyEnablePeerAccess
        mapped.raw = target.primary.raw
        return 0, ctypes.addressof(mapped)

    def close_handle(addr):
        assert addr == ctypes.addressof(mapped)
        target.primary.raw = mapped.raw
        return (0,)

    rt.cudaIpcMemHandle_t = Handle
    rt.CUDA_IPC_HANDLE_SIZE = 64
    rt.cudaIpcMemLazyEnablePeerAccess = 1
    rt.cuDeviceGetUuid = device_uuid
    rt.cuMemGetAddressRange = address_range
    rt.cudaIpcGetMemHandle = Mock(return_value=(0, Handle(b"ticket")))
    rt.cudaIpcOpenMemHandle = Mock(side_effect=open_handle)
    rt.cudaIpcCloseMemHandle = Mock(side_effect=close_handle)
    pair = _Pair(source_config=source_config, gpu_target=True)
    source, target = pair.source, pair.target
    source.agent.state = "DONE"
    source.kvcr.deposit({_IPC_KEY: [source.ref(1, ":k"), source.ref(0, ":v")]})
    assert _poll_until(source.kvcr, bool)[0][1][_IPC_KEY].success
    target.kvcr.submit_hint(_router_hint(source.control.endpoint, (123, 124)), "req")
    return pair, rt


def _deliver_and_wait(pair, refs):
    target = pair.target
    handle = target.kvcr.deliver({_IPC_KEY: refs}, "req")
    pair.until(lambda: handle in target.results and pair.idle())
    return target.results[handle][_IPC_KEY]


def _edit_ipc_offer(monkeypatch, target, edit):
    send = target.control.send

    def send_edited(endpoint, raw):
        message = _decode_control_message(raw)
        if message["type"] == "start_write":
            edit(message["cuda_ipc"]["allocations"])
            raw = msgspec.msgpack.encode(message)
        return send(endpoint, raw)

    monkeypatch.setattr(target.control, "send", send_edited)


def test_cuda_ipc_delivery_waits_for_stream_and_reuses_route(monkeypatch):
    config = KVCRConfig(
        nixl_agent_name="source", pool_layouts=[("", 16)], enable_telemetry=True
    )
    pair, rt = _ipc_pair(monkeypatch, source_config=config)
    source, target = pair.source, pair.target
    # This DRAM-only source needs CUDA solely for peer writes.
    assert source.kvcr._core._progress.cuda_copier_for("UCX") is None
    # Only the target has an active primary context before the import.
    rt.cuDevicePrimaryCtxGetState.side_effect = lambda device: (0, 0, device == 1)
    previous = object()
    rt.cuCtxGetCurrent = Mock(side_effect=cycle([(0, previous), (0, 11)]))
    rt.cudaStreamQuery.return_value = (rt.cudaError_t.cudaErrorNotReady,)
    try:
        first = target.kvcr.deliver({_IPC_KEY: [target.ref(1, ":k")]}, "req")
        pair.until(lambda: rt.cudaStreamQuery.called or first in target.results)
        rt.cudaSetDevice.assert_called_with(0)
        assert not source.agent.sent_notifs and first not in target.results
        rt.cudaIpcCloseMemHandle.assert_not_called()
    finally:
        rt.cudaStreamQuery.return_value = (0,)
    pair.until(lambda: first in target.results and pair.idle())
    assert target.results[first][_IPC_KEY].success
    assert target.primary.raw == b"?" * 32 + b"b" * 16
    target.primary[32:48] = b"?" * 16
    refs = [target.ref(0, ":v"), target.ref(1, ":k")]
    assert _deliver_and_wait(pair, refs).success
    assert target.primary.raw == b"a" * 16 + b"?" * 16 + b"b" * 16
    assert source.agent.remote_agents == [b"target"]
    assert source.agent.transfers == [1]  # Only the initial local deposit.
    # The exact :v view and the wildcard :k view share one backing allocation.
    offer = _start_write_sent(target.control, 1)["cuda_ipc"]
    (allocation,) = msgspec.convert(offer, type=local_cuda._IpcWrite).allocations
    assert allocation.base == ctypes.addressof(target.primary)
    rt.cudaIpcGetMemHandle.assert_called_once_with(allocation.base)
    rt.cuCtxSetCurrent.assert_called_with(previous)
    assert rt.cuCtxSetCurrent.call_count == rt.cudaSetDevice.call_count
    assert (
        rt.cudaIpcOpenMemHandle.call_count == rt.cudaIpcCloseMemHandle.call_count == 2
    )
    assert len(source.agent.sent_notifs) == 2

    sizes, durations = [], []

    def metrics_received():
        for _, name, value, labels in source.kvcr.get_stats().records:
            if name == TRANSFER_BYTES_METRIC and labels == ("source_write",):
                sizes.append(value)
            elif name == DURATION_METRIC and labels == ("transfer", "success"):
                durations.append(value)
        return len(sizes) >= 2

    pair.until(metrics_received)
    assert sizes == [16, 32]
    assert len(durations) == 2 and min(durations) > 0


def test_cuda_ipc_partial_delivery_from_pinned_framework_memory(
    monkeypatch, make_blocks
):
    load = Mock(side_effect=OSError)
    monkeypatch.setattr(ctypes, "CDLL", load)
    pair, rt = _ipc_pair(monkeypatch, source_devices=(1,))
    source, target = pair.source, pair.target
    # A missed key's allocation sorts before the served key's GPU.
    unused = local_cuda._IpcAllocation(b"x" * 64, 4096, 48, b"x" * 16)
    _edit_ipc_offer(monkeypatch, target, lambda offers: offers.insert(0, unused))
    pinned = BlockKey((124).to_bytes(8, "big"))
    # Only the pinned key has a matching layout. Its completed index is 1.
    blocks = make_blocks([_IPC_KEY, pinned], [""], [0, 1])
    handle = target.kvcr.deliver(blocks, "req")
    pair.until(lambda: handle in target.results and pair.idle())
    assert not target.results[handle][_IPC_KEY].success
    assert target.results[handle][pinned].success
    assert target.primary.raw == b"?" * 32 + b"a" * 16
    load.assert_not_called()  # The source can see the target GPU directly.
    rt.cudaMemcpyBatchAsync.assert_called_once()
    rt.cudaIpcOpenMemHandle.assert_called_once()
    assert source.agent.transfers == [1]


def _check_discovery(pair, rt, *, fallbacks):
    target = pair.target
    for index in (0, 1):
        assert _deliver_and_wait(pair, [target.ref(index, ":k")]).success
        assert rt.cudaIpcOpenMemHandle.call_count == max(0, index + 1 - fallbacks)
    assert len(pair.source.agent.transfers) == 1 + fallbacks  # Initial deposit.
    assert target.primary.raw == (b"?" * 8 + b"b" * 16) * 2


@pytest.mark.parametrize("case", ["slow_export", "extent", "uuid"])
def test_cuda_ipc_retries_failed_discovery(monkeypatch, case):
    pair, rt = _ipc_pair(monkeypatch)
    if case == "slow_export":

        def slow_export(_):
            # The source ACK expires during export, before the operation deadline.
            pair.target.now += 0.25
            return DEFAULT

        rt.cudaIpcGetMemHandle.side_effect = slow_export
    elif case == "extent":
        primary = pair.target.primary
        short = (0, ctypes.addressof(primary), len(primary) - 1)
        rt.cuMemGetAddressRange = Mock(
            wraps=rt.cuMemGetAddressRange, side_effect=[short, DEFAULT, DEFAULT]
        )
    else:
        # The first scan misses the target, the second misses only its neighbor.
        rt.cuDeviceGetUuid = Mock(
            wraps=rt.cuDeviceGetUuid,
            side_effect=[DEFAULT, (1, None), DEFAULT, DEFAULT, (1, None)],
        )
    _check_discovery(pair, rt, fallbacks=1)


@pytest.mark.parametrize(
    "case",
    ["inactive", "second_gpu", "pcie", "no_write", "query_error", "unknown", "missing"],
)
def test_cuda_ipc_hidden_gpu_requires_nvlink_writes(monkeypatch, case):
    # The target exports GPU 1, which is hidden from the source.
    devices = (0, 2) if case in ("second_gpu", "inactive", "query_error") else (0,)
    pair, rt = _ipc_pair(monkeypatch, source_devices=devices)
    if case in ("inactive", "query_error"):
        # Both GPUs have NVLink, but the framework uses only the second primary.
        pair.source.kvcr._core._progress._cuda.has_vram = True
        rt.cuDevicePrimaryCtxGetState.side_effect = lambda device: (0, 0, device == 1)

    def handle(name, out):
        out._obj.value = {
            b"GPU-01010101-0101-0101-0101-010101010101": 1,
            b"GPU-02020202-0202-0202-0202-020202020202": 2,
            b"GPU-03030303-0303-0303-0303-030303030303": 3,
        }[name]
        return 0

    def status(src, dst, capability, out):
        assert dst.value == 2
        if case == "unknown" and load.call_count == 1:
            out._obj.value = 6  # NVML_P2P_STATUS_UNKNOWN
            return 0
        pcie = case == "pcie" or (case == "second_gpu" and src.value == 1)
        out._obj.value = {1: case == "no_write", 2: pcie}[capability]
        return int(case == "query_error" and src.value == 3 and load.call_count == 1)

    nvml = Mock(nvmlDeviceGetHandleByUUID=handle, nvmlDeviceGetP2PStatus=status)
    nvml.nvmlInit_v2.return_value = 0
    load = Mock(return_value=nvml, side_effect=OSError if case == "missing" else None)
    monkeypatch.setattr(ctypes, "CDLL", load)
    if case in ("second_gpu", "inactive"):
        _check_discovery(pair, rt, fallbacks=0)
        rt.cudaSetDevice.assert_called_with(1)
    elif case in ("query_error", "unknown"):
        _check_discovery(pair, rt, fallbacks=1)
    else:
        _check_discovery(pair, rt, fallbacks=2)
    assert load.call_count == (
        2 if case in ("query_error", "unknown", "missing") else 1
    )
    if case != "missing":
        assert nvml.nvmlShutdown.call_count == load.call_count


@pytest.mark.parametrize(
    "case",
    [
        "other_boot",
        "same_process",
        "no_capability",
        "inactive",
        "custom_context",
        "wrong_device",
        "open",
        "short_import",
        "conflict",
        "overlap",
    ],
)
def test_cuda_ipc_falls_back_before_launch(monkeypatch, case):
    identity = {
        "other_boot": (b"x" * 16, _SOURCE[1]),
        "same_process": _TARGET,
        "no_capability": None,
    }.get(case, _SOURCE)
    size = 47 if case == "short_import" else 48
    pair, rt = _ipc_pair(monkeypatch, identity, mapped_size=size)
    source, target = pair.source, pair.target
    if case == "inactive":
        rt.cuDevicePrimaryCtxGetState.return_value = (0, 0, 0)
    elif case == "custom_context":
        rt.cuPointerGetAttribute.return_value = (0, 22)
    elif case == "wrong_device":
        rt.cuPointerGetAttribute.return_value = (0, 0)
        rt.cudaPointerGetAttributes.return_value = (
            0,
            SimpleNamespace(device=0, type=2),
        )
    elif case == "open":
        rt.cudaIpcOpenMemHandle.side_effect = None
        rt.cudaIpcOpenMemHandle.return_value = (1, None)
    elif case in ("conflict", "overlap"):

        def add_ambiguous_allocation(allocations):
            first = msgspec.convert(allocations[0], type=local_cuda._IpcAllocation)
            if case == "conflict":
                # Reuse one handle for disjoint ranges.
                other = msgspec.structs.replace(first, base=first.base + first.size)
            else:
                other = msgspec.structs.replace(
                    first, base=first.base + 4, handle=b"x" * 64
                )
            allocations.append(other)

        _edit_ipc_offer(monkeypatch, target, add_ambiguous_allocation)
    refs = [target.ref(0, ":v"), target.ref(1, ":k")]
    assert _deliver_and_wait(pair, refs).success
    assert target.primary.raw == b"a" * 16 + b"?" * 16 + b"b" * 16
    assert source.agent.transfers == source.agent.released_xfers == [1, 2]
    if case == "open":
        rt.cudaIpcOpenMemHandle.assert_called_once()
        rt.cudaIpcCloseMemHandle.assert_not_called()
    elif case == "short_import":
        rt.cudaIpcCloseMemHandle.assert_called_once()
    elif case in ("conflict", "overlap"):
        rt.cudaIpcOpenMemHandle.assert_not_called()
    else:
        assert "cuda_ipc" not in _start_write_sent(target.control)
        rt.cudaIpcGetMemHandle.assert_not_called()
        if case in ("custom_context", "wrong_device"):
            rt.cuCtxPushCurrent.assert_not_called()
            rt.cuCtxSetCurrent.assert_called_once_with(11)
        else:
            rt.cudaSetDevice.assert_not_called()
    rt.cudaMemcpyBatchAsync.assert_not_called()


@pytest.mark.parametrize("export_fails", [False, True])
def test_cuda_ipc_refreshes_replaced_target_metadata(monkeypatch, export_fails):
    pair, rt = _ipc_pair(monkeypatch)
    source, target = pair.source, pair.target
    pair.until(lambda: bool(source.control.sent))
    # A delayed registration from the previous process uses the same agent
    # name but a different offset into the allocation.
    old = _decode_control_message(target.control.sent[0][1])
    old.update(
        sender_incarnation="old",
        sender_control_endpoint="tcp://old:1",
        target_agent_metadata=b"old",
    )
    old["target_regions"][0][":*"]["addr"] -= 8
    source.control.incoming.append(msgspec.msgpack.encode(old))
    pair.until(lambda: len(source.agent.remote_agents) == 2)
    if export_fails:
        rt.cudaIpcGetMemHandle.return_value = (1, None)
    assert _deliver_and_wait(pair, [target.ref(0, ":k")]).success
    assert target.primary.raw == b"?" * 8 + b"b" * 16 + b"?" * 24
    assert source.agent.remote_agents == [b"target", b"old", b"target"]
    rt.cudaIpcOpenMemHandle.assert_not_called()


@pytest.mark.parametrize("stage", ["export", "before_import", "activate", "fallback"])
def test_cuda_ipc_setup_cannot_extend_deadline(monkeypatch, stage):
    pair, rt = _ipc_pair(monkeypatch)
    source, target = pair.source, pair.target
    peer = target if stage == "export" else source
    call = {
        "export": rt.cudaIpcGetMemHandle,
        "fallback": rt.cudaIpcOpenMemHandle,
    }.get(stage, rt.cuCtxPushCurrent)

    def expire(*_):
        if stage == "activate" and not rt.cudaIpcOpenMemHandle.called:
            return call.return_value
        peer.now = peer.kvcr.config.operation_timeout_ms / 1000
        if stage == "fallback":
            return 1, None
        return call.return_value

    call.side_effect = expire
    result = _deliver_and_wait(pair, [target.ref(0, ":k")])
    assert result.status is OpEntryStatus.TIMEOUT
    assert target.primary.raw == b"?" * 48
    assert source.agent.transfers == [1]
    rt.cudaMemcpyBatchAsync.assert_not_called()
    assert rt.cudaIpcOpenMemHandle.called == (stage in ("activate", "fallback"))
    assert rt.cudaIpcCloseMemHandle.called == (stage == "activate")


@pytest.mark.parametrize("stage", ["export", "acquire", "import"])
def test_cuda_ipc_lost_context_stops_progress(monkeypatch, stage):
    monkeypatch.setattr(progress, "_NONQUIESCENT_PROGRESS", [])
    pair, rt = _ipc_pair(monkeypatch)
    source, target = pair.source, pair.target
    failed = target if stage == "export" else source
    if stage == "import":
        rt.cuCtxPopCurrent.side_effect = RuntimeError("driver failure")
    else:
        rt.cuCtxSetCurrent.side_effect = [(1,)] if stage == "export" else [(0,), (1,)]
        # The failed restore left the selected device current.
        rt.cuCtxGetCurrent = lambda: (0, rt.cudaSetDevice.call_count)
        rt.cuPointerGetAttribute.return_value = (0, 1)
    handle = target.kvcr.deliver({_IPC_KEY: [target.ref(0, ":k")]}, "req")
    with pytest.raises(RuntimeError, match="CUDA context"):
        pair.until(lambda: handle in target.results)
    _OPEN_KVCRS.remove(failed.kvcr)
    with pytest.raises(RuntimeError, match="CUDA context"):
        failed.kvcr.close()
    assert not failed.kvcr._core.is_quiescent()
    assert source.agent.transfers == [1] and not source.agent.sent_notifs
    rt.cudaMemcpyBatchAsync.assert_not_called()
    assert rt.cudaIpcOpenMemHandle.called == (stage == "import")
    rt.cudaIpcCloseMemHandle.assert_not_called()
    if failed is source:
        # Let the surviving fake peer shut down after the simulated source loss.
        target.agent.notifs["peer"] = [_write_done_notification(handle, success=False)]
        _poll_until(target.kvcr, bool)


@pytest.mark.parametrize("stage", ["import", "submit", "after_launch"])
def test_cuda_ipc_quarantines_until_import_closes(monkeypatch, stage):
    pair, rt = _ipc_pair(monkeypatch, mapped_size=47 if stage == "import" else 48)
    if stage == "submit":
        # Activate the context for import, then fail before launching the copy.
        pushes = iter((0, 1))
        rt.cuCtxPushCurrent.side_effect = lambda _: (next(pushes, 0),)
    source, target = pair.source, pair.target
    events = []
    target.kvcr._core._on_resilience_event_callback = events.append
    close = rt.cudaIpcCloseMemHandle.side_effect
    rt.cudaIpcCloseMemHandle.side_effect = lambda addr: (1,)
    try:
        handle = target.kvcr.deliver({_IPC_KEY: [target.ref(0, ":k")]}, "req")
        pair.until(lambda: rt.cudaIpcCloseMemHandle.call_count > 1)
        # Guard can confirm the original process died, but not that its import closed.
        original = _start_write_sent(target.control)["source_incarnation"]
        target.control.incoming.append(
            _probe_ack(handle, sender_incarnation="guard", dead_incarnation=original)
        )
        sources = target.kvcr._core._remote_fw_dram._dangling_ops.sources
        pair.until(lambda: sources.get(source.control.endpoint) == "guard")
        assert handle not in target.results
        target.now = target.kvcr.config.abandon_timeout_ms / 1000
        pair.until(lambda: handle in target.results)
        assert not target.results[handle][_IPC_KEY].success
        assert [e.state for e in events] == ["uncertain"]
    finally:
        rt.cudaIpcCloseMemHandle.side_effect = close
    pair.until(lambda: len(events) == 2 and pair.idle())
    assert events[-1].state == "quiesced"
    assert rt.cudaMemcpyBatchAsync.call_count == (1 if stage == "after_launch" else 0)
    assert source.agent.transfers == [1]


def test_cuda_ipc_retries_only_unclosed_imports(monkeypatch):
    rt = _fake_cuda_runtime(monkeypatch)
    monkeypatch.setenv("KVCR_CUDA_IPC", "1")
    copier = local_cuda._CudaCopier.create(({}, {}), Mock())
    stream = copier._acquire(0)
    stream.imports = {b"k": 123, b"v": 456}
    rt.cudaIpcCloseMemHandle = Mock(side_effect=[(0,), (1,), (0,)])
    with pytest.raises(RuntimeError, match="cudaIpcCloseMemHandle"):
        copier.poll(stream)
    assert copier.poll(stream)
    closed, failed, retried = rt.cudaIpcCloseMemHandle.call_args_list
    assert closed != failed and retried == failed


@pytest.fixture
def guard_pair(tmp_path, monkeypatch):
    rt = _fake_cuda_runtime(monkeypatch)
    rt.cudaGetDeviceCount = Mock(side_effect=[(0, 2), (0, 0)])
    rt.cudaHostRegisterPortable = 1
    rt.cudaHostRegister = Mock(return_value=(0,))
    rt.cudaHostUnregister = Mock(return_value=(0,))
    monkeypatch.setenv("KVCR_CUDA_IPC", "1")
    monkeypatch.setattr(
        local_cuda, "_ipc_identity", Mock(side_effect=[_SOURCE, _TARGET])
    )
    page = mmap.PAGESIZE
    owner = _KVCRPoolOwner.allocate(
        pool_id="pool_0",
        pool_size_bytes=3 * page,
        journal_bytes=2 * page,
        pool_dir=tmp_path,
    )
    with closing(owner), closing(KVCRPoolAttachment.attach(owner.spec)) as attachment:
        access = _PoolAccess("/guard.sock", 0, b"token")

        def attach(request, timeout):
            assert request == access and 0 < timeout < 1
            return KVCRPoolAttachment.attach(owner.spec)

        monkeypatch.setattr(_PoolAccess, "attach", attach)
        monkeypatch.setattr(_PoolAccess, "check", Mock())
        pool = (ctypes.c_char * page).from_address(attachment.data_address)
        pair = _Pair(gpu_source=True, target_pool=pool)
        source, target = pair.source, pair.target
        with closing(target.kvcr), closing(source.kvcr):
            source.agent.state = "DONE"
            source.primary[8:24] = b"a" * 16
            backend = target.kvcr._core._remote_fw_dram
            backend._guard_write = local_cuda._IpcWrite.for_guard(access)
            yield pair, rt


@pytest.mark.parametrize("revoked", [False, True])
def test_cuda_guard_fetch_reuses_mapping_while_lease_is_live(guard_pair, revoked):
    pair, rt = guard_pair
    source, target = pair.source, pair.target
    target.kvcr.submit_hint(_router_hint(source.control.endpoint, (123, 124)), "req")
    rt.cudaStreamQuery.return_value = (rt.cudaError_t.cudaErrorNotReady,)
    try:
        first = target.kvcr.fetch((_IPC_KEY,), "req")
        pair.until(lambda: rt.cudaStreamQuery.called or first in target.results)
        assert first not in target.results and not source.agent.sent_notifs
        rt.cudaHostUnregister.assert_not_called()
    finally:
        rt.cudaStreamQuery.return_value = (0,)
    pair.until(lambda: first in target.results and pair.idle())
    assert target.results[first][_IPC_KEY].success
    mapped = rt.cudaHostRegister.call_args.args[0]
    assert mapped != ctypes.addressof(target.local)
    if revoked:
        _PoolAccess.check.side_effect = _GuardLeaseRefused("released")
    # The next block lands at an offset within the same page.
    source.primary[8:24] = b"b" * 16
    key = BlockKey((124).to_bytes(8, "big"))
    second = target.kvcr.fetch((key,), "req")
    pair.until(lambda: second in target.results and pair.idle())
    assert target.results[second][key].success is not revoked
    assert target.local[:32] == b"a" * 16 + (bytes(16) if revoked else b"b" * 16)
    assert not source.agent.transfers
    rt.cudaHostRegister.assert_called_once_with(
        mapped, mmap.PAGESIZE, rt.cudaHostRegisterPortable
    )
    rt.cudaHostUnregister.assert_not_called()
    source.kvcr.close()
    rt.cudaHostUnregister.assert_called_once_with(mapped)


def test_cuda_guard_retries_unregister_without_replaying_write(guard_pair):
    pair, rt = guard_pair
    source, target = pair.source, pair.target
    rt.cudaHostUnregister.side_effect = [(1,), (0,)]
    target.kvcr.submit_hint(_router_hint(source.control.endpoint, (123,)), "req")
    handle = target.kvcr.fetch((_IPC_KEY,), "req")
    pair.until(lambda: handle in target.results and pair.idle())
    assert target.results[handle][_IPC_KEY].success
    # The peer catalog owns the registration even when its release fails.
    with pytest.raises(RuntimeError, match="cudaHostUnregister"):
        source.kvcr._core._progress.release_prepared("remote-1")
    source.kvcr.close()
    first, retry = rt.cudaHostUnregister.call_args_list
    assert first == retry and not source.agent.transfers
    rt.cudaMemcpyBatchAsync.assert_called_once()


@pytest.mark.parametrize(
    "case",
    ["disabled", "other_boot", "unavailable", "short", "register", "expired"],
)
def test_cuda_guard_fetch_fallback_before_launch(guard_pair, monkeypatch, case):
    pair, rt = guard_pair
    source, target = pair.source, pair.target
    cuda = source.kvcr._core._progress._cuda
    if case == "disabled":
        cuda.ipc_identity = None
    elif case == "other_boot":
        cuda.ipc_identity = (b"x" * 16, _SOURCE[1])
    elif case == "unavailable":
        monkeypatch.setattr(_PoolAccess, "attach", Mock(side_effect=TimeoutError))
    elif case == "short":
        monkeypatch.setattr(KVCRPoolSpec, "data_bytes", property(lambda _: 8))
    else:

        def register(*_):
            if case == "expired":
                source.now = source.kvcr.config.operation_timeout_ms / 1000
                return (0,)
            return (1,)

        rt.cudaHostRegister.side_effect = register
    target.kvcr.submit_hint(_router_hint(source.control.endpoint, (123,)), "req")
    handle = target.kvcr.fetch((_IPC_KEY,), "req")
    pair.until(lambda: handle in target.results and pair.idle())
    offered = "cuda_ipc" in _start_write_sent(target.control)
    assert offered == (case not in ("disabled", "other_boot"))
    assert rt.cudaHostRegister.called == (case in ("register", "expired"))
    rt.cudaMemcpyBatchAsync.assert_not_called()
    if case == "expired":
        assert target.results[handle][_IPC_KEY].status is OpEntryStatus.TIMEOUT
        assert not source.agent.transfers and target.local[:16] == bytes(16)
    else:
        assert target.results[handle][_IPC_KEY].success
        assert source.agent.transfers == [1] and target.local[:16] == b"a" * 16


_KEY = BlockKey(b"k")
_PAYLOAD = bytes(range(256)) * 16
_SIZE = len(_PAYLOAD)


def _peer(name, port, region, local=None):
    return KVCR(
        KVCRConfig(
            nixl_agent_name=name,
            pool_layouts=[("", _SIZE)],
            nixl_listen_port=0,
            operation_timeout_ms=10000,
            abandon_timeout_ms=20000,
        ),
        KVCRBindings(
            key_adapter=_PrefixAdapter(),
            framework_control=ZmqPeerControlChannel("127.0.0.1", port, "127.0.0.1"),
        ),
        KVCRBackendConfigs(framework_regions=[region], local_dram=local),
    )


def _source(pipe):
    from cuda.bindings import runtime as rt

    # A successful NIXL fallback would produce the same bytes.
    calls = []
    expected = ["cudaIpcOpenMemHandle", "cudaMemcpyBatchAsync", "cudaIpcCloseMemHandle"]

    def record(fn, *args):
        result = fn(*args)
        if not result[0]:
            calls.append(fn.__name__)
        return result

    for name in expected:
        setattr(rt, name, partial(record, getattr(rt, name)))

    data = ctypes.create_string_buffer(_PAYLOAD, _SIZE)
    region = _buffer_region(data, _SIZE)
    port = free_port()
    with mmap.mmap(-1, _SIZE) as pool:
        addr = ctypes.addressof(ctypes.c_char.from_buffer(pool))
        local = LocalDramOptions([("", addr, _SIZE)])
        with closing(_peer("source", port, region, local)) as source:
            op = source.deposit({_KEY: [_mem_descriptor(end_point_name="source")]})
            assert dict(_poll_until(source, bool, timeout=10))[op][_KEY].success
            pipe.send(f"tcp://127.0.0.1:{port}")
            _poll_until(source, lambda _: pipe.poll(), timeout=90)
    assert calls == expected, f"expected successful CUDA calls {expected}, got {calls}"


def test_cuda_ipc_peer_delivery(monkeypatch):
    """Deliver from a peer's mmap-backed DRAM to an offset in a CUDA allocation."""
    rt = pytest.importorskip("cuda.bindings.runtime")
    if rt.CUDART_VERSION < 13000 or not rt.cudaGetDeviceCount()[1]:
        pytest.skip("requires CUDA 13 and a visible GPU")
    monkeypatch.setenv("KVCR_CUDA_IPC", "1")
    monkeypatch.delenv("KVCR_LOCAL_CUDA_BATCH", raising=False)
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    source = ctx.Process(target=_source, args=(child,))
    err, device = rt.cudaGetDevice()
    assert not err
    err, base = rt.cudaMalloc(2 << 20)
    assert not err
    source.start()
    child.close()
    try:
        assert not rt.cudaMemset(base, 0, 2 * _SIZE)[0]
        assert not rt.cudaDeviceSynchronize()[0]
        assert parent.poll(90), "source did not finish registering its pool"
        endpoint = parent.recv()
        region = RegionDescriptor(
            addr=base + _SIZE, size=_SIZE, mem_type="VRAM", device_Id=device
        )
        with closing(_peer("target", free_port(), region)) as target:
            target.submit_hint(_router_hint(endpoint, (_KEY[0],)), "req")
            op = target.deliver({_KEY: [_mem_descriptor()]}, request_id="req")
            assert dict(_poll_until(target, bool, timeout=15))[op][_KEY].success
            result = ctypes.create_string_buffer(2 * _SIZE)
            kind = rt.cudaMemcpyKind.cudaMemcpyDeviceToHost
            (err,) = rt.cudaMemcpy(ctypes.addressof(result), base, len(result), kind)
            assert not err
            assert result.raw == bytes(_SIZE) + _PAYLOAD
    finally:
        parent.close()
        source.join(15)
        if source.is_alive():
            source.kill()
            source.join(5)
        assert not source.is_alive()
        assert not rt.cudaFree(base)[0]
    assert source.exitcode == 0
