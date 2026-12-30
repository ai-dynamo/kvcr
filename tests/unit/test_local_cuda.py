# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Local copies through the public deposit and delivery operations."""

import ctypes
import gc
import logging
import mmap
import sys
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
from _kvcr_test_utils import (
    _OPEN_KVCRS,
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _mem_descriptor,
    _new_kvcr,
    _new_local_kvcr,
    _op_entries,
    _poll_until,
    _PrefixAdapter,
    _wait_until,
)

from kvcr import KVCR, KVCRBindings
from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
from kvcr.runtime import progress as progress_module
from kvcr.types import BlockKey, MemoryRefBatch, RegionDescriptor

A, B = BlockKey(b"a"), BlockKey(b"b")


@pytest.fixture
def runtime(monkeypatch):
    def query(stream):
        return (rt.first_stream_status if stream == "first" else 0,)

    def copy(dst, src, sizes, count, attrs, indices, num_attrs, stream):
        assert len(dst) == len(src) == len(sizes) == count
        assert num_attrs == 1 and indices == [0] and attrs[0].srcAccessOrder == 1
        for d, s, size in zip(dst, src, sizes):
            ctypes.memmove(d, s, size)
        return (0,)

    rt = SimpleNamespace(
        CUDART_VERSION=13000,
        cudaGetDeviceCount=lambda: (0, 2),
        cuDevicePrimaryCtxGetState=Mock(return_value=(0, 0, 1)),
        CUpointer_attribute=SimpleNamespace(CU_POINTER_ATTRIBUTE_CONTEXT=1),
        cuPointerGetAttribute=Mock(return_value=(0, 11)),
        cudaMemoryType=SimpleNamespace(cudaMemoryTypeDevice=2),
        cudaPointerGetAttributes=Mock(),
        cuCtxGetCurrent=lambda: (0, 11),
        cuCtxSetCurrent=Mock(return_value=(0,)),
        cuCtxPushCurrent=lambda context: (0,),
        cuCtxPopCurrent=lambda: (0, None),
        cudaSetDevice=Mock(return_value=(0,)),
        cudaHostRegisterPortable=1,
        cudaHostRegister=Mock(return_value=(0,)),
        cudaHostUnregister=Mock(return_value=(0,)),
        cudaMemcpyAttributes=SimpleNamespace,
        cudaMemcpySrcAccessOrder=SimpleNamespace(cudaMemcpySrcAccessOrderStream=1),
        cudaStreamNonBlocking=1,
        cudaStreamCreateWithFlags=Mock(side_effect=[(0, "first"), (0, "second")]),
        cudaMemcpyBatchAsync=Mock(side_effect=copy),
        cudaError_t=SimpleNamespace(
            cudaErrorNotReady=600, cudaErrorHostMemoryAlreadyRegistered=712
        ),
        first_stream_status=0,
        cudaStreamQuery=Mock(side_effect=query),
        cudaStreamDestroy=Mock(return_value=(0,)),
    )
    monkeypatch.setitem(
        sys.modules, "cuda.bindings", SimpleNamespace(runtime=rt, driver=rt)
    )
    monkeypatch.delenv("KVCR_LOCAL_CUDA_BATCH", raising=False)
    yield rt
    # Let close drain pending copies even if an assertion failed.
    rt.first_stream_status = 0


@pytest.fixture
def gpu():
    return ctypes.create_string_buffer(b"aaaa....bbbb....cccc....dddd....", 32)


def _region(addr, device, size=4, stride=8, label=":*"):
    return RegionDescriptor(
        addr=addr,
        mem_type="VRAM",
        device_Id=device,
        size=size,
        stride=stride,
        count=4,
        label=label,
    )


def _expect(kvcr, handle, entries, timeout=1):
    assert _poll_until(kvcr, bool, timeout=timeout) == [(handle, _op_entries(entries))]


def _round_trip(kvcr):
    # Reverse all four rows, requesting pieces in the opposite order.
    deposit = {
        A: [_mem_descriptor(2, ":k"), _mem_descriptor(0, ":v")],
        B: [_mem_descriptor(3, ":k"), _mem_descriptor(1, ":v")],
    }
    deliver = {
        A: [_mem_descriptor(3, ":v"), _mem_descriptor(1, ":k")],
        B: [_mem_descriptor(2, ":v"), _mem_descriptor(0, ":k")],
    }
    _expect(kvcr, kvcr.deposit(deposit), {A: True, B: True}, timeout=10)
    _expect(kvcr, kvcr.deliver(deliver), {A: True, B: True}, timeout=10)


@pytest.mark.parametrize("registration", ["default", "already-pinned", "failed"])
def test_cuda_round_trip_strides_and_wildcard(runtime, gpu, caplog, registration):
    caplog.set_level(logging.INFO, logger="kvcr.runtime")
    if registration == "already-pinned":
        runtime.cudaHostRegister.return_value = (
            runtime.cudaError_t.cudaErrorHostMemoryAlreadyRegistered,
        )
    elif registration == "failed":
        runtime.cudaHostRegister.return_value = (2,)
    runtime.cuCtxGetCurrent = Mock(side_effect=[(0, None), (0, 11)] * 2)
    host = ctypes.create_string_buffer(16)
    agent = FakeNixlAgent()
    region = _region(ctypes.addressof(gpu), 1)
    kvcr = _new_local_kvcr(
        agent, host, 4, local_dram_backend="LIBFABRIC", framework_regions=[region]
    )
    assert ("registration pools=1" in caplog.text) == (registration == "default")
    assert ("cudaHostRegister failed" in caplog.text) == (registration == "failed")
    _round_trip(kvcr)
    runtime.cudaHostRegister.assert_called_once_with(
        ctypes.addressof(host), len(host), runtime.cudaHostRegisterPortable
    )
    message = "KVCR local cudaMemcpyBatchAsync completed agent=target device=1"
    assert caplog.messages.count(message) == 1
    assert host.raw == b"ccccaaaaddddbbbb"
    assert gpu.raw == b"dddd....cccc....bbbb....aaaa...."
    assert not agent.transfers
    assert [c.args[3] for c in runtime.cudaMemcpyBatchAsync.call_args_list] == [4, 4]
    runtime.cudaStreamCreateWithFlags.assert_called_once_with(
        runtime.cudaStreamNonBlocking
    )
    assert runtime.cuDevicePrimaryCtxGetState.call_args_list == [call(1)] * 2
    runtime.cuPointerGetAttribute.assert_called_once_with(1, region.addr)
    assert runtime.cudaSetDevice.call_args_list == [call(1)] * 2
    assert runtime.cuCtxSetCurrent.call_args_list == [call(None)] * 2
    runtime.cudaHostUnregister.assert_not_called()

    kvcr.close()
    runtime.cudaStreamDestroy.assert_called_once()
    if registration == "default":
        runtime.cudaHostUnregister.assert_called_once_with(ctypes.addressof(host))
    else:
        runtime.cudaHostUnregister.assert_not_called()


def test_cuda_batch_delivery_preserves_order_and_snapshots_pending_rows(runtime):
    gpu = ctypes.create_string_buffer(b"aaaaeeeebbbbffffccccggggddddhhhh", 32)
    host = ctypes.create_string_buffer(16)
    agent = FakeNixlAgent()
    kvcr = _new_local_kvcr(
        agent,
        host,
        4,
        register_dram_for_gpu=False,
        framework_regions=[
            _region(ctypes.addressof(gpu), 1),
            _region(ctypes.addressof(gpu) + 4, 1, label=":b"),
        ],
    )
    layout = [":a", ":b"]
    _expect(
        kvcr,
        kvcr.deposit(
            {A: [_mem_descriptor(0, ":a")], B: [_mem_descriptor(1, ":a")]},
            expected_layout=layout,
        ),
        {A: True, B: True},
    )
    keys, labels, indices = [A, B], layout[::-1], [3, 2]
    delivery = kvcr.deliver(
        MemoryRefBatch(
            end_point_name="target", keys=keys, labels=labels, element_indices=indices
        )
    )
    assert not kvcr.poll_completed()
    keys.clear()
    labels.clear()
    indices[:] = [0, 0]
    deposit = kvcr.deposit(
        {A: [_mem_descriptor(0, ":b")], B: [_mem_descriptor(1, ":b")]}
    )
    expected = _op_entries({A: True, B: True})
    assert dict(_poll_until(kvcr, lambda entries: len(entries) == 2)) == {
        delivery: expected,
        deposit: expected,
    }
    assert gpu.raw == b"aaaaeeeebbbbffffbbbbffffaaaaeeee"
    assert not agent.transfers
    runtime.cudaHostRegister.assert_not_called()
    assert [call.args[3] for call in runtime.cudaMemcpyBatchAsync.call_args_list] == [
        2,
        2,
        4,
    ]


def test_cuda_polling_returns_to_interruptible_waits(runtime, gpu, monkeypatch):
    host = ctypes.create_string_buffer(4)
    region = _region(ctypes.addressof(gpu), 1, label="")
    kvcr = _new_local_kvcr(FakeNixlAgent(), host, 1, framework_regions=[region])
    progress = kvcr._core._progress
    interval = progress_module._IDLE_WAIT_SECONDS
    normal_wait = progress._wait_for_work

    # Advance half an interval per sleep, independent of OS timer precision.
    sleeps = []
    clock = SimpleNamespace(
        monotonic=lambda: len(sleeps) * interval / 2, sleep=sleeps.append
    )
    monkeypatch.setattr(progress_module, "time", clock)

    def wait(seconds):
        if runtime.cudaStreamQuery.called:
            runtime.first_stream_status = 0
        normal_wait(seconds)

    monkeypatch.setattr(progress, "_wait_for_work", wait)
    runtime.first_stream_status = runtime.cudaError_t.cudaErrorNotReady
    _expect(kvcr, kvcr.deposit({A: [_mem_descriptor()]}), {A: True})
    assert len(sleeps) == 2
    assert all(0 < seconds < interval for seconds in sleeps)


@pytest.mark.parametrize("case", ["disabled", "cuda12", "inactive", "mixed"])
def test_cuda_falls_back_before_launch(runtime, monkeypatch, gpu, case):
    if case == "disabled":
        monkeypatch.setenv("KVCR_LOCAL_CUDA_BATCH", "0")
    elif case == "cuda12":
        runtime.CUDART_VERSION = 12090
    elif case == "inactive":
        runtime.cuDevicePrimaryCtxGetState.return_value = (0, 0, 0)
    host = ctypes.create_string_buffer(8)
    agent = FakeNixlAgent()
    agent.state = "DONE"
    addr = ctypes.addressof(gpu)
    regions = [_region(addr, 1)]
    if case == "mixed":
        regions.append(_region(addr, 0, label=":b"))
    kvcr = _new_local_kvcr(agent, host, 2, framework_regions=regions)
    blocks = {A: [_mem_descriptor(0, ":a")], B: [_mem_descriptor(1, ":b")]}
    _expect(kvcr, kvcr.deposit(blocks), {A: True, B: True})
    assert host.raw == b"aaaabbbb"
    assert agent.xfer_backends == [["UCX"]]
    if case != "mixed":
        runtime.cudaSetDevice.assert_not_called()
        runtime.cudaHostRegister.assert_not_called()
    runtime.cudaMemcpyBatchAsync.assert_not_called()
    assert agent.transfers == agent.released_xfers == [1]


@pytest.mark.parametrize(
    "owner, device, kind",
    [
        pytest.param(22, 1, 2, id="custom-context"),
        pytest.param(0, 0, 2, id="wrong-device"),
        pytest.param(0, 1, 0, id="unknown-memory"),
    ],
)
def test_cuda_checks_each_allocation_on_stream_reuse(runtime, gpu, owner, device, kind):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    host = ctypes.create_string_buffer(12)
    addr = ctypes.addressof(gpu)
    regions = [_region(addr, 1, label=":a"), _region(addr + 4, 1, label=":b")]
    kvcr = _new_local_kvcr(
        agent, host, 3, local_dram_backend="LIBFABRIC", framework_regions=regions
    )
    # The CUDA bindings' null context for VMM allocations is truthy.
    null_context = Mock(__int__=lambda _: 0)
    runtime.cuPointerGetAttribute.side_effect = lambda _, ptr: (
        0,
        null_context if ptr == addr else owner,
    )
    runtime.cudaPointerGetAttributes.side_effect = [
        (0, SimpleNamespace(device=1, type=2)),
        (0, SimpleNamespace(device=device, type=kind)),
        (0, SimpleNamespace(device=device, type=kind)),
    ]
    first = {A: [_mem_descriptor(0, ":a")]}
    compact_dep = MemoryRefBatch(
        end_point_name="target", keys=[B], labels=[":a", ":b"], element_indices=[1]
    )
    _expect(kvcr, kvcr.deposit(first), {A: True})
    assert not agent.transfers
    _expect(kvcr, kvcr.deposit(compact_dep), {B: True})
    assert host.raw == b"aaaabbbb...."
    assert agent.transfers == agent.released_xfers == [1]
    _expect(kvcr, kvcr.deliver(first), {A: True})
    compact = MemoryRefBatch(
        end_point_name="target", keys=[B], labels=[":a", ":b"], element_indices=[2]
    )
    gpu[16:24] = b"_" * 8
    _expect(kvcr, kvcr.deliver(compact), {B: True})
    assert agent.transfers == agent.released_xfers == [1, 2]
    assert agent.xfer_backends == [["LIBFABRIC"], ["LIBFABRIC"]]
    assert gpu.raw[16:24] == b"bbbb...."
    assert runtime.cudaMemcpyBatchAsync.call_count == 2
    runtime.cudaStreamCreateWithFlags.assert_called_once()


@pytest.mark.parametrize(
    "call, result, expire",
    [
        ("cuDevicePrimaryCtxGetState", (1, 0, 0), False),
        ("cuPointerGetAttribute", (1, None), False),
        ("cudaStreamCreateWithFlags", (1, None), False),
        ("cuCtxSetCurrent", (1,), False),
        ("cuCtxPushCurrent", (1,), False),
        pytest.param("cuDevicePrimaryCtxGetState", (0, 0, 0), True, id="expired-nixl"),
        pytest.param("cuCtxPushCurrent", (0,), True, id="expired-push"),
    ],
)
def test_cuda_setup_failure_releases_slot_without_retry(
    runtime, gpu, call, result, expire
):
    host = ctypes.create_string_buffer(4)
    agent = FakeNixlAgent()
    agent.state = "DONE"
    region = _region(ctypes.addressof(gpu), 1, label="")
    kvcr = _new_local_kvcr(agent, host, 1, framework_regions=[region])
    with patch.object(runtime, call, return_value=result) as setup:
        if expire:
            deadline = kvcr.config.operation_timeout_ms / 1000
            kvcr._core._clock = lambda: deadline if setup.called else 0.0
        _expect(kvcr, kvcr.deposit({A: [_mem_descriptor()]}), {A: False})
        setup.assert_called_once()
    assert host.raw == bytes(4)
    runtime.cudaMemcpyBatchAsync.assert_not_called()
    runtime.cudaStreamQuery.assert_not_called()
    _expect(kvcr, kvcr.deposit({B: [_mem_descriptor(1)]}), {B: True})
    assert host.raw == b"bbbb"
    assert not agent.transfers
    runtime.cudaStreamCreateWithFlags.assert_called_once()


@pytest.mark.parametrize("stage", ["restore", "pop", "query", "unregister"])
def test_cuda_failed_close_retains_resources(runtime, gpu, stage, monkeypatch, caplog):
    monkeypatch.setattr(progress_module, "_NONQUIESCENT_PROGRESS", [])
    host = ctypes.create_string_buffer(12)
    addr = ctypes.addressof(host)
    agent = FakeNixlAgent()
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        None,
        KVCRConfig("target", [("full", 4), ("swa", 4), ("cpu", 4)]),
        framework_regions=[
            _region(ctypes.addressof(gpu), 1, label="full"),
            _region(ctypes.addressof(gpu) + 4, 1, label="swa"),
        ],
        local_dram=LocalDramOptions(
            [("full", addr, 4), ("swa", addr + 4, 4), ("cpu", addr + 8, 4)]
        ),
    )
    if stage == "restore":
        # The failed restore left a different context current.
        runtime.cuCtxGetCurrent = lambda: (0, runtime.cudaSetDevice.call_count)
        runtime.cuCtxSetCurrent.return_value = (1,)
    elif stage == "pop":
        runtime.cuCtxPopCurrent = Mock(side_effect=RuntimeError)
    elif stage == "unregister":
        runtime.cudaHostUnregister.side_effect = [(1,), (0,)]
    else:
        # A captured query traceback would itself keep the agent alive.
        caplog.set_level(logging.ERROR, logger=progress_module.__name__)
        monkeypatch.setattr(progress_module, "_OP_CLEANUP_TIMEOUT_SECONDS", 0.01)
        runtime.first_stream_status = 1
        abandon = kvcr.config.abandon_timeout_ms / 1000
        kvcr._core._clock = lambda: abandon if runtime.cudaStreamQuery.called else 0.0
    handle = kvcr.deposit({A: [_mem_descriptor(label="full")]})
    if stage == "query":
        _expect(kvcr, handle, {A: False})
        error = "active transfers"
    elif stage == "unregister":
        _expect(kvcr, handle, {A: True})
        error = "cudaHostUnregister"
    else:
        error = "CUDA context"
        with pytest.raises(RuntimeError, match=error):
            _poll_until(kvcr, bool)
    _OPEN_KVCRS.remove(kvcr)
    with pytest.raises(RuntimeError, match=error):
        kvcr.close()
    assert not kvcr._core.is_quiescent()
    assert not agent.transfers and not agent.deregistered
    assert runtime.cudaStreamQuery.called == (stage in ("query", "unregister"))
    if stage == "unregister":
        registered = [c.args[0] for c in runtime.cudaHostRegister.call_args_list]
        assert sorted(registered) == [addr, addr + 4]
        runtime.cudaHostUnregister.assert_has_calls(
            [call(addr), call(addr + 4)], any_order=True
        )
        runtime.cudaStreamDestroy.assert_called_once()
    else:
        runtime.cudaHostUnregister.assert_not_called()
        runtime.cudaStreamDestroy.assert_not_called()
    retained = weakref.ref(agent)
    del kvcr, agent
    gc.collect()
    assert retained() is not None


def test_cuda_concurrent_deliveries(runtime, gpu):
    agent = FakeNixlAgent()
    host = ctypes.create_string_buffer(8)
    addr = ctypes.addressof(gpu)
    regions = [_region(addr, 1)]
    kvcr = _new_local_kvcr(agent, host, 2, framework_regions=regions)
    layers = {A: [_mem_descriptor(0, ":a"), _mem_descriptor(1, ":b")]}
    _expect(kvcr, kvcr.deposit(layers), {A: True})

    runtime.first_stream_status = runtime.cudaError_t.cudaErrorNotReady
    first = kvcr.deliver({A: [_mem_descriptor(2, ":a")]})
    second = kvcr.deliver({A: [_mem_descriptor(3, ":b")]})
    _expect(kvcr, second, {A: True})
    assert gpu.raw[24:28] == b"bbbb"
    runtime.first_stream_status = 0
    _expect(kvcr, first, {A: True})
    assert gpu.raw[16:28] == b"aaaa....bbbb"
    runtime.cudaStreamDestroy.side_effect = [RuntimeError("destroy failed"), (0,)]
    kvcr.close()
    assert runtime.cudaStreamDestroy.call_count == 2


@pytest.mark.parametrize("failure", ["launch", "query"])
def test_cuda_error_drains_independently_of_other_copies(runtime, gpu, failure):
    host = ctypes.create_string_buffer(8)
    agent = FakeNixlAgent()
    region = _region(ctypes.addressof(gpu), 1, label="")
    kvcr = _new_local_kvcr(agent, host, 2, framework_regions=[region])
    copy = runtime.cudaMemcpyBatchAsync.side_effect
    if failure == "launch":
        runtime.cudaMemcpyBatchAsync.side_effect = RuntimeError("ambiguous launch")
        runtime.first_stream_status = runtime.cudaError_t.cudaErrorNotReady
    else:
        runtime.first_stream_status = 1
    first = kvcr.deposit({A: [_mem_descriptor()]})
    _wait_until(lambda: runtime.cudaStreamQuery.called)
    runtime.cudaMemcpyBatchAsync.side_effect = copy
    second = kvcr.deposit({B: [_mem_descriptor(1)]})
    _expect(kvcr, second, {B: True})
    assert host.raw[4:] == b"bbbb"
    assert not agent.transfers
    # A successful query after an error proves quiescence only.
    runtime.first_stream_status = 0
    _expect(kvcr, first, {A: False})


def test_cuda_native_round_trip(monkeypatch):
    rt = pytest.importorskip("cuda.bindings.runtime")
    driver = pytest.importorskip("cuda.bindings.driver")
    torch = pytest.importorskip("torch")
    if rt.CUDART_VERSION < 13000 or not torch.cuda.is_available():
        pytest.skip("requires CUDA 13 and a visible GPU")
    monkeypatch.delenv("KVCR_LOCAL_CUDA_BATCH", raising=False)
    size, stride = 4096, 4160
    expected = torch.randint(256, (4, stride), dtype=torch.uint8)
    gpu = expected.cuda(device=min(1, torch.cuda.device_count() - 1))
    torch.cuda.synchronize(gpu.device)
    submit = rt.cudaMemcpyBatchAsync
    devices = []

    def copy(*args):
        error, device = driver.cuCtxGetDevice()
        devices.append(None if error else int(device))
        return submit(*args)

    monkeypatch.setattr(rt, "cudaMemcpyBatchAsync", copy)
    region = _region(gpu.data_ptr(), gpu.device.index, size, stride)
    host = mmap.mmap(-1, 4 * size)
    address = ctypes.addressof(ctypes.c_char.from_buffer(host))
    error, before = rt.cudaPointerGetAttributes(address)
    assert not error
    kvcr = KVCR(
        KVCRConfig(
            "target",
            [("", size)],
            nixl_listen_port=0,
            operation_timeout_ms=10000,
            abandon_timeout_ms=20000,
        ),
        KVCRBindings(key_adapter=_PrefixAdapter()),
        KVCRBackendConfigs([region], LocalDramOptions([("", address, len(host))])),
    )
    try:
        error, supported = rt.cudaDeviceGetAttribute(
            rt.cudaDeviceAttr.cudaDevAttrHostRegisterSupported, gpu.device.index
        )
        assert not error
        if supported:
            error, attrs = rt.cudaPointerGetAttributes(address)
            assert not error and attrs.type == rt.cudaMemoryType.cudaMemoryTypeHost
        _round_trip(kvcr)
        expected[:, :size] = expected.flip(0)[:, :size]
        assert torch.equal(gpu.cpu(), expected)
        batch_keys = (BlockKey(b"c"), BlockKey(b"d"))

        def _batch(indices):
            return MemoryRefBatch(
                end_point_name="target",
                keys=batch_keys,
                labels=(":k",),
                element_indices=indices,
            )

        _expect(kvcr, kvcr.deposit(_batch((0, 1))), dict.fromkeys(batch_keys, True), 10)
        _expect(kvcr, kvcr.deliver(_batch((1, 0))), dict.fromkeys(batch_keys, True), 10)
        expected[:2, :size] = expected[:2, :size].flip(0)
        assert torch.equal(gpu.cpu(), expected)
        assert devices == [gpu.device.index] * 4
    finally:
        kvcr.close()
        error, after = rt.cudaPointerGetAttributes(address)
        host.close()
    assert not error and after.type == before.type


def _hetero_kvcr(
    agent,
    runtime,
    *,
    enable_telemetry=False,
    framework_control=None,
    on_resilience_event=None,
):
    """Two pools with distinct piece sizes (4, 8) and DRAM capacities (4, 2)."""
    gpu_a = ctypes.create_string_buffer(b"a0a0a1a1a2a2a3a3")
    gpu_b = ctypes.create_string_buffer(b"B0B0B0B0B1B1B1B1B2B2B2B2B3B3B3B3")
    host_a, host_b = ctypes.create_string_buffer(16), ctypes.create_string_buffer(16)
    batch_sizes = []
    orig_copy = runtime.cudaMemcpyBatchAsync.side_effect
    runtime.cudaMemcpyBatchAsync.side_effect = lambda dst, src, sizes, *rest: (
        batch_sizes.append(list(sizes)),
        orig_copy(dst, src, sizes, *rest),
    )[1]
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        framework_control,
        config=KVCRConfig(
            "target",
            [("a", 4), ("b", 8)],
            nixl_listen_port=1,
            enable_telemetry=enable_telemetry,
        ),
        framework_regions=[
            _region(ctypes.addressof(gpu_a), 1, size=4, stride=4, label="a"),
            _region(ctypes.addressof(gpu_b), 1, size=8, stride=8, label="b"),
        ],
        local_dram=LocalDramOptions(
            [("a", ctypes.addressof(host_a), 16), ("b", ctypes.addressof(host_b), 16)]
        ),
        on_resilience_event=on_resilience_event,
    )
    return kvcr, gpu_a, gpu_b, batch_sizes, (host_a, host_b)


def _byte_counters(kvcr):
    return [
        (val, labels)
        for kind, name, val, labels in kvcr._core._stats.records
        if kind == "counter" and "bytes" in name
    ]


def _ref(keys, labels, indices):
    return MemoryRefBatch(
        end_point_name="target", keys=keys, labels=labels, element_indices=indices
    )


def test_compact_round_trip_hetero_sizes_telemetry_and_lru(runtime, monkeypatch):
    from kvcr.runtime import local_cuda as local_cuda_module
    from kvcr.runtime.progress import _CompactCopy

    agent = FakeNixlAgent()
    kvcr, gpu_a, gpu_b, batch_sizes, _hosts = _hetero_kvcr(
        agent, runtime, enable_telemetry=True
    )
    cuda = kvcr._core._progress._cuda
    assert cuda is not None
    orig_build, build_calls = cuda._build_compact_geometry, []
    monkeypatch.setattr(
        cuda,
        "_build_compact_geometry",
        lambda ep, lbl: (build_calls.append((ep, lbl)), orig_build(ep, lbl))[1],
    )

    _expect(kvcr, kvcr.deposit(_ref((A, B), ("a", "b"), (0, 1))), {A: True, B: True})
    _expect(kvcr, kvcr.deliver(_ref((A, B), ("a", "b"), (2, 3))), {A: True, B: True})
    assert build_calls == [("target", ("a", "b"))]
    assert not agent.transfers and batch_sizes == [[4, 8, 4, 8], [4, 8, 4, 8]]
    assert gpu_a.raw[8:16] == b"a0a0a1a1" and gpu_b.raw[16:32] == b"B0B0B0B0B1B1B1B1"
    assert _byte_counters(kvcr) == [(24, ("local_fill",)), (24, ("local_deliver",))]

    # Nonzero-offset partial delivery exercises #286's slice(1, 2) return.
    _expect(kvcr, kvcr.deliver(_ref((A,), ("b",), (3,))), {A: True})
    assert batch_sizes[-1] == [8] and gpu_b.raw[24:32] == b"B0B0B0B0"

    # True LRU eviction: touching :x1 before inserting :x3 evicts :x2 (not :x1).
    miss_calls = []
    monkeypatch.setattr(
        cuda, "_region_pair", lambda g, h, d: (miss_calls.append(g.label), None)[1]
    )
    monkeypatch.setattr(local_cuda_module, "_MAX_GEOMETRY_CACHE", 2)
    cuda._geometry_cache.clear()
    for lbl in (":x1", ":x2", ":x1", ":x3"):
        assert (
            cuda.prepare_compact_batch(
                _CompactCopy("target", (lbl,), (0,), (((lbl, 0),),), True)
            )
            is None
        )
    assert list(cuda._geometry_cache) == [("target", (":x1",)), ("target", (":x3",))]
    assert miss_calls == [":x1", ":x2", ":x3"]


def test_compact_hetero_bounds_and_quarantine(runtime):
    from kvcr.runtime.progress import _CompactCopy

    events = []
    kvcr, _gpu_a, _gpu_b, _sizes, _hosts = _hetero_kvcr(
        FakeNixlAgent(),
        runtime,
        enable_telemetry=True,
        on_resilience_event=events.append,
    )
    cuda = kvcr._core._progress._cuda
    assert cuda is not None
    # Real pool registrations enforce distinct DRAM capacities: a=4, b=2.
    copy = lambda fw, d0, d1: _CompactCopy(  # noqa: E731
        "target", ("a", "b"), (fw,), ((("a", d0), ("b", d1)),), False
    )
    stream, *_ = cuda.prepare_compact_batch(copy(0, 3, 1))
    cuda.release(stream)
    for fw, d0, d1 in ((-1, 0, 0), (4, 0, 0), (0, -1, 0), (0, 3, 2), (0, 4, 1)):
        with pytest.raises(ValueError, match="outside its region"):
            cuda.prepare_compact_batch(copy(fw, d0, d1))

    # Timed-out compact deposit reports both sides on quarantine and no bytes counter.
    not_ready, release_stream = threading.Event(), threading.Event()
    runtime.cudaStreamQuery.side_effect = lambda _: (
        (not_ready.set(), (runtime.cudaError_t.cudaErrorNotReady,))[1]
        if not release_stream.is_set()
        else (0,)
    )
    kvcr._core._clock = lambda: 10.0 if not_ready.is_set() else 0.0
    _expect(kvcr, kvcr.deposit(_ref((A, B), ("a", "b"), (0, 1))), {A: False, B: False})
    release_stream.set()
    _poll_until(kvcr, lambda _: any(e.state == "quiesced" for e in events))
    dep_err = next(e for e in events if e.state == "uncertain")
    assert [r.label for r in dep_err.source_blocks[A]] == ["a", "b"]
    assert [(r.label, r.element_index) for r in dep_err.destination_regions] == [
        ("a", 0),
        ("b", 0),
        ("a", 1),
        ("b", 1),
    ]
    assert _byte_counters(kvcr) == []


def test_compact_partial_split_and_framework_control(runtime):
    kvcr, gpu_a, gpu_b, batch_sizes, _hosts = _hetero_kvcr(
        FakeNixlAgent(), runtime, framework_control=FakeBytesControl()
    )
    partial = _ref((A,), ("a",), (0,))
    _expect(kvcr, kvcr.deposit(partial, expected_layout=["b", "a"]), {A: True})
    gpu_a.raw = b"XXXX" + gpu_a.raw[4:]
    batch_sizes.clear()
    _expect(kvcr, kvcr.deposit(_ref((A, B), ("a", "b"), (0, 1))), {A: True, B: True})
    assert sorted(batch_sizes) == [[4, 8], [8]]
    residency = kvcr._core._block_record_map[B].local_dram
    assert residency is not None
    assert [(r.label, r.element_index) for r in residency.refs] == [
        ("a", 1),
        ("b", 1),
    ]
    _expect(kvcr, kvcr.deliver(_ref((A,), ("a", "b"), (2,))), {A: True})
    assert gpu_a.raw[8:12] == b"a0a0" and gpu_b.raw[16:24] == b"B0B0B0B0"
    with pytest.raises(ValueError, match="local key layout"):
        kvcr.deposit(partial, expected_layout=["b"])
