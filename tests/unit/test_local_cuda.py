# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Local copies through the public deposit and delivery operations."""

import ctypes
import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _kvcr_test_utils import (
    FakeNixlAgent,
    _mem_descriptor,
    _new_local_kvcr,
    _op_entries,
    _poll_until,
    _PrefixAdapter,
    _wait_until,
)

from kvcr import KVCR, KVCRBindings
from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
from kvcr.runtime import progress as progress_module
from kvcr.types import BlockKey, RegionDescriptor

A, B = BlockKey(b"a"), BlockKey(b"b")


@pytest.fixture
def runtime(monkeypatch):
    def copy(dst, src, sizes, count, attrs, indices, num_attrs, stream):
        assert len(dst) == len(src) == len(sizes) == count
        assert num_attrs == 1 and indices == [0] and attrs[0].srcAccessOrder == 1
        for d, s, size in zip(dst, src, sizes):
            ctypes.memmove(d, s, size)
        return (0,)

    rt = SimpleNamespace(
        CUDART_VERSION=13000,
        cudaGetDeviceCount=lambda: (0, 2),
        cuCtxGetCurrent=lambda: (0, None),
        cuCtxSetCurrent=Mock(return_value=(0,)),
        cudaSetDevice=Mock(return_value=(0,)),
        cudaMemcpyAttributes=SimpleNamespace,
        cudaMemcpySrcAccessOrder=SimpleNamespace(cudaMemcpySrcAccessOrderStream=1),
        cudaStreamNonBlocking=1,
        cudaStreamCreateWithFlags=Mock(side_effect=lambda flags: (0, object())),
        cudaMemcpyBatchAsync=Mock(side_effect=copy),
        cudaError_t=SimpleNamespace(cudaErrorNotReady=600),
        cudaStreamQuery=Mock(return_value=(0,)),
        cudaStreamDestroy=Mock(return_value=(0,)),
    )
    monkeypatch.setitem(
        sys.modules, "cuda.bindings", SimpleNamespace(runtime=rt, driver=rt)
    )
    monkeypatch.delenv("KVCR_LOCAL_CUDA_BATCH", raising=False)
    return rt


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


def test_cuda_round_trip_strides_and_wildcard(runtime, gpu, caplog):
    caplog.set_level(logging.INFO, logger=progress_module.__name__)
    host = ctypes.create_string_buffer(16)
    agent = FakeNixlAgent()
    region = _region(ctypes.addressof(gpu), 1)
    kvcr = _new_local_kvcr(agent, host, 4, framework_regions=[region])
    _round_trip(kvcr)
    message = "KVCR local cudaMemcpyBatchAsync completed agent=target device=1"
    assert caplog.messages.count(message) == 1
    assert host.raw == b"ccccaaaaddddbbbb"
    assert gpu.raw == b"dddd....cccc....bbbb....aaaa...."
    assert not agent.transfers
    assert [c.args[3] for c in runtime.cudaMemcpyBatchAsync.call_args_list] == [4, 4]
    runtime.cudaStreamCreateWithFlags.assert_called_once_with(
        runtime.cudaStreamNonBlocking
    )
    runtime.cudaSetDevice.assert_called_once_with(1)
    runtime.cuCtxSetCurrent.assert_called_once_with(None)

    # CUDA can reorder writes. Send aliased destinations through NIXL.
    agent.state = "DONE"
    for label in (":k", ":v"):
        overlap = {A: [_mem_descriptor(0, ":k")], B: [_mem_descriptor(0, label)]}
        _expect(kvcr, kvcr.deliver(overlap), {A: True, B: True})
    assert agent.transfers == agent.released_xfers == [1, 2]
    kvcr.close()
    runtime.cudaStreamDestroy.assert_called_once()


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
            runtime.cudaStreamQuery.return_value = (0,)
        normal_wait(seconds)

    monkeypatch.setattr(progress, "_wait_for_work", wait)
    runtime.cudaStreamQuery.return_value = (runtime.cudaError_t.cudaErrorNotReady,)
    try:
        _expect(kvcr, kvcr.deposit({A: [_mem_descriptor()]}), {A: True})
        assert len(sleeps) == 2
        assert all(0 < seconds < interval for seconds in sleeps)
    finally:
        runtime.cudaStreamQuery.return_value = (0,)


@pytest.mark.parametrize("case", ["disabled", "cuda12", "setup", "mixed", "backend"])
def test_cuda_falls_back_before_launch(runtime, monkeypatch, gpu, case, caplog):
    caplog.set_level(logging.INFO, logger=progress_module.__name__)
    if case == "disabled":
        monkeypatch.setenv("KVCR_LOCAL_CUDA_BATCH", "0")
    elif case == "cuda12":
        runtime.CUDART_VERSION = 12090
    elif case == "setup":
        runtime.cudaStreamCreateWithFlags.side_effect = RuntimeError("no stream")
    host = ctypes.create_string_buffer(8)
    agent = FakeNixlAgent()
    agent.state = "DONE"
    addr = ctypes.addressof(gpu)
    regions = [
        _region(addr, 1, label=":a"),
        _region(addr, 0 if case == "mixed" else 1, label=":b"),
    ]
    kvcr = _new_local_kvcr(
        agent,
        host,
        2,
        local_dram_backend="CUSTOM" if case == "backend" else "UCX",
        framework_regions=regions,
    )
    blocks = {A: [_mem_descriptor(0, ":a")], B: [_mem_descriptor(1, ":b")]}
    _expect(kvcr, kvcr.deposit(blocks), {A: True, B: True})
    assert host.raw == b"aaaabbbb"
    runtime.cudaMemcpyBatchAsync.assert_not_called()
    assert "local cudaMemcpyBatchAsync" not in caplog.text
    assert agent.transfers == agent.released_xfers == [1]


def test_cuda_overlapping_deliveries_complete_out_of_order_and_reuse_streams(
    runtime, gpu
):
    agent = FakeNixlAgent()
    host = ctypes.create_string_buffer(8)
    region = _region(ctypes.addressof(gpu), 1)
    kvcr = _new_local_kvcr(agent, host, 2, framework_regions=[region])
    layers = {A: [_mem_descriptor(0, ":a"), _mem_descriptor(1, ":b")]}
    _expect(kvcr, kvcr.deposit(layers), {A: True})

    def query(stream):
        nonlocal pending
        if pending is None:
            pending = stream
        return (runtime.cudaError_t.cudaErrorNotReady if stream is pending else 0,)

    # Swap destination rows on reuse so stale bytes cannot satisfy the next wave.
    for a, b in ((2, 3), (3, 2)):
        pending = None
        runtime.cudaStreamQuery.side_effect = query
        try:
            first = kvcr.deliver({A: [_mem_descriptor(a, ":a")]})
            _wait_until(lambda: pending is not None)
            second = kvcr.deliver({A: [_mem_descriptor(b, ":b")]})
            _expect(kvcr, second, {A: True})
            assert gpu.raw[8 * b : 8 * b + 8] == b"bbbb...."
        finally:
            runtime.cudaStreamQuery.side_effect = None
        _expect(kvcr, first, {A: True})
        assert gpu.raw[8 * a : 8 * a + 8] == b"aaaa...."
    assert runtime.cudaStreamCreateWithFlags.call_count == 2
    assert not agent.transfers


@pytest.mark.parametrize("failure", ["launch", "query"])
def test_cuda_error_drains_independently_of_other_copies(runtime, gpu, failure):
    host = ctypes.create_string_buffer(8)
    agent = FakeNixlAgent()
    region = _region(ctypes.addressof(gpu), 1, label="")
    kvcr = _new_local_kvcr(agent, host, 2, framework_regions=[region])
    pending = object()
    runtime.cudaStreamCreateWithFlags.side_effect = [(0, pending), (0, object())]
    copy = runtime.cudaMemcpyBatchAsync.side_effect
    if failure == "launch":
        runtime.cudaMemcpyBatchAsync.side_effect = RuntimeError("ambiguous launch")
    status = runtime.cudaError_t.cudaErrorNotReady if failure == "launch" else 1
    runtime.cudaStreamQuery.side_effect = lambda stream: (
        status if stream is pending else 0,
    )
    try:
        first = kvcr.deposit({A: [_mem_descriptor()]})
        _wait_until(lambda: runtime.cudaStreamQuery.called)
        runtime.cudaMemcpyBatchAsync.side_effect = copy
        second = kvcr.deposit({B: [_mem_descriptor(1)]})
        _expect(kvcr, second, {B: True})
        assert host.raw[4:] == b"bbbb"
        assert not agent.transfers
    finally:
        runtime.cudaStreamQuery.side_effect = None
    # A successful query after an error proves quiescence only.
    _expect(kvcr, first, {A: False})


def test_cuda_native_round_trip(monkeypatch):
    rt = pytest.importorskip("cuda.bindings.runtime")
    torch = pytest.importorskip("torch")
    if rt.CUDART_VERSION < 13000 or not torch.cuda.is_available():
        pytest.skip("requires CUDA 13 and a visible GPU")
    monkeypatch.delenv("KVCR_LOCAL_CUDA_BATCH", raising=False)
    size, stride = 4096, 4160
    host = torch.empty(4 * size, dtype=torch.uint8, pin_memory=True)
    expected = torch.randint(256, (4, stride), dtype=torch.uint8)
    gpu = expected.cuda(device=min(1, torch.cuda.device_count() - 1))
    torch.cuda.synchronize(gpu.device)
    region = _region(gpu.data_ptr(), gpu.device.index, size, stride)
    kvcr = KVCR(
        KVCRConfig(
            "target",
            [("", size)],
            nixl_listen_port=0,
            operation_timeout_ms=10000,
            abandon_timeout_ms=20000,
        ),
        KVCRBindings(key_adapter=_PrefixAdapter()),
        KVCRBackendConfigs(
            [region], LocalDramOptions([("", host.data_ptr(), host.numel())])
        ),
    )
    try:
        submit = Mock(wraps=rt.cudaMemcpyBatchAsync)
        monkeypatch.setattr(rt, "cudaMemcpyBatchAsync", submit)
        _round_trip(kvcr)
        expected[:, :size] = expected.flip(0)[:, :size]
        assert torch.equal(gpu.cpu(), expected)
        assert submit.call_count == 2
    finally:
        kvcr.close()
