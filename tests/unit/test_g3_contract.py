# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public cache and lifetime contracts are shared by all backend selections."""

import ctypes
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _buffer_region,
    _poll_until,
    _PrefixAdapter,
    _use_nixl_agent,
    _wait_until,
)
from test_g3 import _FakeG3Agent
from test_ssd_pooling_g3 import AgentDouble, options, pooling_module

from kvcr import KVCR, KVCRBindings
from kvcr.config import G3Options, KVCRBackendConfigs, KVCRConfig, LocalDramOptions
from kvcr.g3_adapters.ssd_pooling import backend as ssd_pooling
from kvcr.types import BlockKey, CacheTier, MemoryRef, QueryStatus


@pytest.fixture(params=["disabled", "file", "native"])
def runner(request, tmp_path, monkeypatch):
    selection = request.param
    primary = ctypes.create_string_buffer(4096 * 3)
    local = ctypes.create_string_buffer(4096 * 2)
    payload = bytes(range(256)) * 16
    ctypes.memmove(ctypes.addressof(primary), payload, 4096)
    ctypes.memset(ctypes.addressof(primary) + 4096, 0xCC, 8192)
    common = _FakeG3Agent() if selection == "file" else FakeNixlAgent()
    common.state = "DONE"
    created = []

    def create(config):
        agent = AgentDouble(config)
        agent.cancel = Mock(wraps=agent.cancel)
        created.append(agent)
        return agent

    create.local_contains = AgentDouble.local_contains
    monkeypatch.setattr(
        ssd_pooling, "import_module", lambda name: pooling_module(create)
    )
    events, sink_failure = [], [False]

    def inventory(event):
        events.append(event)
        if sink_failure[0]:
            raise RuntimeError("inventory unavailable")

    pinning = FakePrimaryPinning()
    with _use_nixl_agent(common):
        cache = KVCR(
            KVCRConfig("target", [("", 4096)], nixl_listen_port=1),
            KVCRBindings(
                pinning.request_pin,
                pinning.poll_pin_results,
                pinning.release_pin,
                framework_control=FakeBytesControl(),
                inventory_sink=inventory,
                key_adapter=_PrefixAdapter(),
            ),
            KVCRBackendConfigs(
                framework_regions=[_buffer_region(primary, 4096)],
                local_dram=LocalDramOptions(
                    [("", ctypes.addressof(local), len(local))]
                ),
                g3=G3Options(
                    paths=(tmp_path / "file.data",),
                    capacity_bytes_per_file=8192,
                    backend="MOCK",
                )
                if selection == "file"
                else None,
                ssd_pooling_g3=options() if selection == "native" else None,
            ),
        )
    cache._core._clock = lambda: 0.0
    yield SimpleNamespace(
        cache=cache,
        common=common,
        native=created,
        primary=primary,
        local=local,
        payload=payload,
        sink_failure=sink_failure,
        events=events,
    )
    cache.close()


def ref(index):
    return MemoryRef(end_point_name="target", element_index=index)


def deposit(runner):
    key = BlockKey(b"present")
    handle = runner.cache.deposit({key: [ref(0)]})
    assert dict(_poll_until(runner.cache, bool))[handle][key].success
    return key


def test_public_data_miss_and_release_contract_survives_inventory_sink_failure(runner):
    runner.sink_failure[0] = True
    key = deposit(runner)
    assert runner.cache.query([key]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    fetch = runner.cache.fetch([key])
    result = dict(_poll_until(runner.cache, bool))[fetch][key]
    assert result.success and result.release_handle is not None
    assert runner.cache.release([result.release_handle]) == [
        (result.release_handle, True)
    ]
    handle = runner.cache.deliver({key: [ref(1)], BlockKey(b"absent"): [ref(2)]})
    results = dict(_poll_until(runner.cache, bool))[handle]
    assert results[key].success and not results[BlockKey(b"absent")].success
    assert runner.primary.raw[4096:8192] == runner.payload
    assert runner.primary.raw[8192:] == bytes([0xCC]) * 4096


def test_public_abort_before_during_and_after_partial_completion_does_not_cancel(
    runner,
):
    key = deposit(runner)
    missing = BlockKey(b"absent")
    predicted = runner.cache._core._next_op_handle
    assert runner.cache.abort(predicted) is False
    runner.common.state = "PROC"
    handle = runner.cache.deliver({key: [ref(1)], missing: [ref(2)]})
    assert handle == predicted
    _wait_until(lambda: bool(runner.cache._core._progress._active_transfers))
    assert runner.cache.abort(handle, [key]) is False
    assert not list(runner.cache.poll_completed())
    joined = runner.cache._core._joined_completions[handle][1]
    assert not joined[missing].success and key not in joined
    assert runner.cache.abort(handle) is False
    if runner.native:
        runner.native[0].cancel.assert_not_called()
    runner.common.state = "DONE"
    results = dict(_poll_until(runner.cache, bool))[handle]
    assert results[key].success and not results[missing].success
    assert runner.primary.raw[4096:8192] == runner.payload


@pytest.mark.parametrize("runner", ["native"], indirect=True)
@pytest.mark.parametrize("owner", ["native", "common"])
def test_public_close_retries_failed_retirement_without_reinitializing(runner, owner):
    native = runner.native[0]
    hold = SimpleNamespace(release=Mock())
    runner.cache._pool_hold = hold
    control = runner.cache._core.framework_control
    control.close = Mock()
    calls = []
    close = native.close

    def close_native():
        calls.append(threading.current_thread())
        close()

    native.close = close_native
    deregister = runner.common.deregister_memory
    if owner == "native":
        native.fail_close = True
    else:
        runner.common.deregister_memory = lambda registration: False
    old_worker = runner.cache._core._progress._thread
    try:
        with pytest.raises(RuntimeError):
            runner.cache.close()
        assert not old_worker.is_alive()
        assert not runner.cache._core.is_quiescent()
        assert runner.cache._core._g3._staging._mapping is not None
        hold.release.assert_not_called()
    finally:
        native.fail_close = False
        runner.common.deregister_memory = deregister
    runner.cache.close()
    assert runner.cache._core.is_quiescent()
    assert runner.cache._core._g3._staging._mapping is None
    assert native.register_calls == 1 and len(runner.native) == 1
    assert calls[0] is old_worker
    if owner == "native":
        assert len(calls) == 2 and calls[1] is not old_worker
    else:
        assert len(calls) == 1  # Successful native retirement is never repeated.
    assert all(thread is not threading.current_thread() for thread in calls)
    hold.release.assert_called_once_with()
    runner.cache.close()
    hold.release.assert_called_once_with()
    control.close.assert_called_once_with()


def test_public_abort_keeps_accepted_large_native_load(monkeypatch):
    terminal = threading.Event()
    created = []
    payloads = {index: bytes([index]) * 4096 for index in range(129)}

    class ControlledLoadAgent(AgentDouble):
        def batch_load(self, objects):
            handle = super().batch_load(objects)
            for obj in objects:
                index = int(bytes.fromhex(obj["key"].decode()).decode())
                address, size, _ = obj["buffer"]
                ctypes.memmove(address, payloads[index], size)
            return handle

        def poll(self, handle):
            if self.handles[handle] and not terminal.is_set():
                return "IN_PROG"
            return "SUCCESS"

    def create(config):
        agent = ControlledLoadAgent(config)
        agent.cancel = Mock(wraps=agent.cancel)
        created.append(agent)
        return agent

    create.local_contains = AgentDouble.local_contains
    monkeypatch.setattr(
        ssd_pooling, "import_module", lambda name: pooling_module(create)
    )
    primary, local = (
        ctypes.create_string_buffer(4096 * 129),
        ctypes.create_string_buffer(4096),
    )
    common, pinning = FakeNixlAgent(), FakePrimaryPinning()
    common.state = "DONE"
    with _use_nixl_agent(common):
        cache = KVCR(
            KVCRConfig("target", [("", 4096)], nixl_listen_port=1),
            KVCRBindings(
                pinning.request_pin,
                pinning.poll_pin_results,
                pinning.release_pin,
                framework_control=FakeBytesControl(),
                key_adapter=_PrefixAdapter(),
            ),
            KVCRBackendConfigs(
                framework_regions=[_buffer_region(primary, 4096)],
                local_dram=LocalDramOptions([("", ctypes.addressof(local), 4096)]),
                ssd_pooling_g3=options(),
            ),
        )
    cache._core._clock = lambda: 0.0
    native = created[0]
    keys = tuple(BlockKey(str(index).encode()) for index in range(129))
    native.local_keys.update(
        (cache._core._g3._config.namespace, key.hex().encode()) for key in keys
    )
    native.config["key_change_callback"](
        [
            {
                "kind": "STORED",
                "namespace": cache._core._g3._config.namespace,
                "key": key.hex().encode(),
                "owner": native.config["name"],
                "sequence": index + 1,
            }
            for index, key in enumerate(keys)
        ]
    )
    list(cache.poll_completed())
    predicted = cache._core._next_op_handle
    assert cache.abort(predicted) is False
    handle = cache.deliver({key: [ref(index)] for index, key in enumerate(keys)})
    operation = next(iter(cache._core._g3._active.values()))
    try:
        _wait_until(lambda: operation.handle is not None)
        accepted = operation.handle
        assert cache.abort(handle, keys[:1]) is False
        assert accepted in native.handles
        assert not list(cache.poll_completed())
        assert len(native.handles[accepted]) == len(keys)
        assert cache.abort(handle) is False
        assert not list(cache.poll_completed())
        assert not operation.results
        native.cancel.assert_not_called()
        terminal.set()
        results = dict(_poll_until(cache, bool))[handle]
        assert len(results) == 129 and all(entry.success for entry in results.values())
        for index in range(129):
            assert primary.raw[index * 4096 : (index + 1) * 4096] == payloads[index]
        assert len(native.released) == len(set(native.released)) == 1
        assert not native.handles and not cache._core._g3._handles
    finally:
        terminal.set()
        cache.close()


def test_failed_control_close_retains_hold_until_every_cleanup_stage_finishes(runner):
    cache = runner.cache
    hold = SimpleNamespace(release=Mock())
    cache._pool_hold = hold
    control = cache._core.framework_control
    control.close = Mock(side_effect=RuntimeError("control close failed"))
    try:
        with pytest.raises(RuntimeError, match="control close failed"):
            cache.close()
        assert not cache._core._closed
        assert not cache._core.is_quiescent()
        hold.release.assert_not_called()
        if runner.native:
            assert runner.native[0].closed
            assert cache._core._g3._staging._mapping is not None
    finally:
        control.close.side_effect = None
    cache.close()
    assert cache._core.is_quiescent()
    hold.release.assert_called_once_with()
    assert control.close.call_count == 2
    cache.close()
    assert control.close.call_count == 2
    if runner.native:
        assert runner.native[0].lifecycle.count("close") == 1
