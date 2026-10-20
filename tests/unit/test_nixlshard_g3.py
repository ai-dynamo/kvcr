# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 doubles establish adapter ownership, not native storage correctness."""

import ctypes
import threading
import time
from types import SimpleNamespace

import pytest

from kvcr import nixlshard_g3 as shard
from kvcr.config import NixlShardG3Options
from kvcr.progress import _KVCRProgress
from kvcr.types import BlockKey, RegionDescriptor


class AgentDouble:
    def __init__(self, config):
        self.config = config
        self.registrations = []
        self.handles = {}
        self.submitted = []
        self.released = []
        self.pending = False
        self.fail_close = False
        self.fail_retire = False
        self.next_handle = 1
        self.closed = False

    def endpoint(self):
        return {"host": "127.0.0.1", "port": 12345}

    def register_memory(self, address, length, **kwargs):
        assert isinstance(address, ctypes.c_void_p)
        self.registrations.append((address.value, length, kwargs))
        return object()

    def deregister_memory(self, address, length):
        if self.fail_retire:
            raise RuntimeError("retirement failed")
        for entry in list(self.registrations):
            if entry[:2] == (address.value, length):
                self.registrations.remove(entry)

    def batch_exists(self, objects):
        handle = self.next_handle
        self.next_handle += 1
        self.submitted.append(list(objects))
        self.handles[handle] = list(objects)
        return handle

    batch_store = batch_load = batch_exists

    def poll(self, handle):
        assert handle in self.handles
        return "IN_PROG" if self.pending else "SUCCESS"

    def get_results(self, handle):
        assert not self.pending
        return {
            "status": "SUCCESS",
            "objects": {
                (obj.get("namespace", ""), obj["key"].encode()): {
                    "status": "SUCCESS",
                    "owner": self.config["name"],
                }
                for obj in self.handles[handle]
            },
        }

    def release(self, handle):
        assert not self.pending
        self.released.append(handle)
        del self.handles[handle]

    def cancel(self, handle):
        assert handle in self.handles

    def close(self):
        if self.fail_close:
            raise RuntimeError("close failed")
        assert not self.registrations
        self.closed = True


def options(**kwargs):
    native = {
        "name": "worker",
        "disks": [{"path": "/assigned/cache", "unit_bytes": 4096}],
        "staging_slot_bytes": 4096,
        "numa_node": 3,
        "max_inflight": 1,
    }
    native.update(kwargs.pop("agent_config", {}))
    namespace = kwargs.pop("namespace", "model.layout.hex-v1")
    return NixlShardG3Options(agent_config=native, namespace=namespace, **kwargs)


def backend(monkeypatch, config=None, regions=None):
    created = []

    def create(config):
        agent = AgentDouble(config)
        created.append(agent)
        return agent

    monkeypatch.setattr(
        shard, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    core = SimpleNamespace(
        config=SimpleNamespace(startup_timeout_seconds=1),
        _memory_regions=regions or ({}, {}),
    )
    result = shard._create_backend(core, config or options(), 4096)
    result.initialize_progress(None)
    return result, created[0]


@pytest.mark.parametrize("raw", [b"\x00", b"\x00\xff\x80binary", bytes(range(128))])
def test_full_binary_codec_round_trip(raw):
    encoded = shard._encode_key(BlockKey(raw))
    assert shard._decode_key(encoded.encode()) == raw


@pytest.mark.parametrize("raw", [b"", b"x" * 129])
def test_ineligible_keys_do_not_alias(raw):
    assert shard._encode_key(BlockKey(raw)) is None


@pytest.mark.parametrize("encoded", [b"00FF", b"0", b"", b"gg", b"00 "])
def test_noncanonical_callback_key_is_rejected(encoded):
    with pytest.raises(ValueError, match="canonical"):
        shard._decode_key(encoded)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"namespace": "bad/hex-v1"},
        {"namespace": "missing-version"},
        {"callback_queue_capacity": 0},
        {"callback_enqueue_timeout_ms": 1001},
        {"gpu_staging_slots": -1},
        {"remote_source_order": "unknown"},
        {"agent_config": {"metadata_provider": None}},
        {"agent_config": {"staging_slot_bytes": 1024}},
        {"agent_config": {"disks": []}},
        {"agent_config": {"disks": [{"path": "/cache", "key_bytes": 128}]}},
        {"agent_config": {"disks": [{"path": "/cache", "max_object_bytes": 512}]}},
    ],
)
def test_configuration_validation(kwargs):
    with pytest.raises(ValueError):
        shard._validate_options(options(**kwargs), 4096)


def test_live_lifecycle_configuration_and_actual_extents(monkeypatch):
    regions = (
        {
            "host": RegionDescriptor(addr=8192, size=128, count=3, stride=256),
            "gpu": RegionDescriptor(addr=16384, size=4096, mem_type="VRAM"),
        },
        {},
    )
    first, agent = backend(monkeypatch, regions=regions)
    second, another = backend(monkeypatch)
    try:
        assert first.owner != second.owner
        assert first.endpoint == agent.endpoint()
        assert agent.config["metadata_provider"] is None
        assert agent.config["replay_existing_keys"] is True
        assert agent.config["migration_policy"] == {"type": None}
        assert agent.config["placement_policy"] == {"type": "ALWAYS_LOCAL"}
        assert agent.registrations == [(8192, 640, {"numa_node": 3})]
        assert agent.released == [1]
        assert not first._handles
        first.pump_startup()
        assert first._startup_reconciled
    finally:
        first.close_progress()
        second.close_progress()
    assert agent.closed and another.closed
    assert first.is_quiescent()


def event(backend, sequence=1, **kwargs):
    return {
        "kind": "STORED",
        "namespace": backend._config.namespace,
        "key": b"00ff",
        "owner": backend.owner,
        "numa_node": 3,
        "sequence": sequence,
        **kwargs,
    }


def test_callbacks_only_enqueue_and_owner_consumes(monkeypatch):
    adapter, agent = backend(monkeypatch)
    try:
        thread = threading.Thread(
            target=agent.config["key_change_callback"], args=([event(adapter)],)
        )
        thread.start()
        thread.join()
        assert adapter._observations == {}
        adapter.poll_main(())
        assert BlockKey(b"\x00\xff") in adapter._observations
        adapter._handoff.queue.put(
            shard._CallbackBatch("old-lifetime", (event(adapter, 2),))
        )
        adapter.poll_main(())
        assert adapter._sequence == 1
        agent.config["key_change_callback"]([event(adapter, 3)])
        adapter.poll_main(())
        assert adapter._handoff.incomplete.is_set()
        assert not adapter._observations
    finally:
        adapter.close_progress()


def test_callback_overflow_is_bounded(monkeypatch):
    adapter, agent = backend(
        monkeypatch, options(callback_queue_capacity=1, callback_enqueue_timeout_ms=1)
    )
    try:
        callback = agent.config["key_change_callback"]
        callback([event(adapter)])
        callback([event(adapter, 2)])
        assert adapter._handoff.incomplete.is_set()
        adapter.poll_main(())
        assert not adapter._observations
        with pytest.raises(RuntimeError, match="incomplete"):
            adapter.pump_startup()
    finally:
        adapter.close_progress()


@pytest.mark.parametrize(
    "count, sizes", [(0, []), (1, [1]), (129, [128, 1]), (300, [128, 128, 44])]
)
def test_native_batches_split_join_and_release(monkeypatch, count, sizes):
    adapter, agent = backend(monkeypatch)
    agent.submitted.clear()
    objects = tuple({"key": f"{index:04x}"} for index in range(count))
    operation = shard._NativeBatchOp(
        ("test", 1), frozenset(), adapter, "exists", objects, time.monotonic() + 10
    )
    try:
        for _ in range(12):
            done, _ = operation.progress(None, None)
            if done:
                break
        assert done
        assert [len(batch) for batch in agent.submitted] == sizes
        assert len(operation.results) == count
        assert all(result.success for result in operation.results.values())
        assert not adapter._handles and not agent.handles
    finally:
        adapter.close_progress()


def test_retained_handles_block_admission_and_cancellation_drains(monkeypatch):
    adapter, agent = backend(monkeypatch)
    first = shard._NativeBatchOp(
        ("test", 1),
        frozenset(),
        adapter,
        "exists",
        ({"key": "01"},),
        time.monotonic() + 10,
    )
    second = shard._NativeBatchOp(
        ("test", 2),
        frozenset(),
        adapter,
        "exists",
        ({"key": "02"},),
        time.monotonic() + 10,
    )
    try:
        first.progress(None, None)
        assert agent.poll(first.handle) == "SUCCESS"
        assert second.progress(None, None) == (False, False)
        agent.pending = True
        assert not first.close(None)
        assert not first.progress(None, None)[0]
        assert first.handle is not None and adapter._handles
        agent.pending = False
        assert first.progress(None, None)[0]
        assert first.failed
        assert first.results[BlockKey(b"\x01")].success
        assert not adapter._handles
    finally:
        adapter.close_progress()


@pytest.mark.parametrize("failure", ["fail_close", "fail_retire"])
def test_failed_close_retains_native_ownership(monkeypatch, failure):
    adapter, agent = backend(
        monkeypatch, regions=({}, {"host": RegionDescriptor(addr=8192, size=4096)})
    )
    setattr(agent, failure, True)
    with pytest.raises(RuntimeError):
        adapter.close_progress()
    assert not adapter.is_quiescent()
    with pytest.raises(RuntimeError, match="still owned"):
        adapter.close_main()
    setattr(agent, failure, False)
    adapter.close_progress()
    assert adapter.is_quiescent()


def test_namespace_fingerprint_separates_layouts(monkeypatch):
    one, _ = backend(monkeypatch)
    two, _ = backend(monkeypatch, options(namespace="other.hex-v1"))
    try:
        assert one.fingerprint != two.fingerprint
    finally:
        one.close_progress()
        two.close_progress()


def test_startup_pump_runs_while_progress_initializes():
    consumed = threading.Event()
    owner = threading.get_ident()
    callers = []

    def initialize(progress):
        assert threading.get_ident() != owner
        assert consumed.wait(1), "owner failed to pump while initialization waited"

    def pump():
        callers.append(threading.get_ident())
        consumed.set()

    progress = _KVCRProgress(
        initialize, lambda p, items: ({}, False), lambda: [], lambda: None
    )
    progress.start(startup_pump=pump)
    progress.close()
    assert callers and set(callers) == {owner}


@pytest.mark.parametrize("kind", ["store", "load", "exists"])
def test_partial_success_and_deadline_preserve_results(monkeypatch, kind):
    adapter, agent = backend(monkeypatch)
    objects = tuple({"key": f"{index:04x}"} for index in range(129))
    operation = shard._NativeBatchOp(
        ("test", 3), frozenset(), adapter, kind, objects, time.monotonic() + 10
    )
    original = agent.get_results

    def partial(handle):
        result = original(handle)
        for index, item in enumerate(result["objects"].values()):
            item["status"] = ("SUCCESS", "NOT_FOUND", "ERROR")[index % 3]
        return result

    agent.get_results = partial
    try:
        operation.progress(None, None)
        operation.deadline = 0
        done, _ = operation.progress(None, None)
        assert done
        assert len(operation.results) == 129
        assert operation.results[BlockKey(bytes.fromhex("0000"))].success
        assert not operation.results[BlockKey(bytes.fromhex("0001"))].success
        assert not operation.results[BlockKey(bytes.fromhex("0080"))].success
        assert not agent.handles and not adapter._handles
    finally:
        adapter.close_progress()


def test_terminal_result_conversion_failure_still_releases(monkeypatch):
    adapter, agent = backend(monkeypatch)
    operation = shard._NativeBatchOp(
        ("test", 3),
        frozenset(),
        adapter,
        "exists",
        ({"key": "01"},),
        time.monotonic() + 10,
    )
    try:
        operation.progress(None, None)
        agent.get_results = lambda handle: {"objects": []}
        with pytest.raises(RuntimeError, match="invalid object"):
            operation.progress(None, None)
        assert operation.handle is None
        assert not adapter._handles and not agent.handles
    finally:
        adapter.close_progress()


def test_release_failure_retains_handle_for_retry(monkeypatch):
    adapter, agent = backend(monkeypatch)
    operation = shard._NativeBatchOp(
        ("test", 3),
        frozenset(),
        adapter,
        "exists",
        ({"key": "01"},),
        time.monotonic() + 10,
    )
    release = agent.release

    def fail(handle):
        raise RuntimeError("release failed")

    try:
        operation.progress(None, None)
        agent.release = fail
        with pytest.raises(RuntimeError, match="release failed"):
            operation.progress(None, None)
        assert operation.handle in adapter._handles
        agent.release = release
        assert operation.progress(None, None)[0]
        assert not adapter._handles and not agent.handles
        assert len(operation.results) == 1
    finally:
        agent.release = release
        adapter.close_progress()


@pytest.mark.parametrize(
    "failure_stage", ["construct", "shard_register", "kvcr_register"]
)
def test_public_startup_registration_failures_unwind(monkeypatch, failure_stage):
    from _kvcr_test_utils import FakeNixlAgent, FakePrimaryPinning, _use_nixl_agent

    from kvcr import KVCR, KVCRBindings
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions

    created = []
    allocation = ctypes.create_string_buffer(4096)
    native = FakeNixlAgent()

    def create(config):
        if failure_stage == "construct":
            raise RuntimeError("construct failed")
        agent = AgentDouble(config)
        created.append(agent)
        if failure_stage == "shard_register":
            agent.register_memory = lambda *args, **kwargs: (_ for _ in ()).throw(
                RuntimeError("register failed")
            )
        return agent

    monkeypatch.setattr(
        shard, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    if failure_stage == "kvcr_register":
        native.register_memory = lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("register failed")
        )
    pinning = FakePrimaryPinning()
    with _use_nixl_agent(native), pytest.raises(RuntimeError):
        KVCR(
            KVCRConfig("target", [("", 4096)], nixl_listen_port=1),
            KVCRBindings(
                pinning.request_pin, pinning.poll_pin_results, pinning.release_pin
            ),
            KVCRBackendConfigs(
                local_dram=LocalDramOptions([("", ctypes.addressof(allocation), 4096)]),
                nixlshard_g3=options(),
            ),
        )
    assert all(agent.closed and not agent.registrations for agent in created)


def test_public_startup_and_g2_accept_ineligible_keys(monkeypatch):
    from _kvcr_test_utils import FakeNixlAgent, FakePrimaryPinning, _use_nixl_agent

    from kvcr import KVCR, KVCRBindings
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
    from kvcr.types import CacheTier, QueryStatus

    created = []

    def create(config):
        agent = AgentDouble(config)
        created.append(agent)
        return agent

    monkeypatch.setattr(
        shard, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    allocation = ctypes.create_string_buffer(4096)
    pinning = FakePrimaryPinning()
    with _use_nixl_agent(FakeNixlAgent()):
        runner = KVCR(
            KVCRConfig("target", [("", 4096)], nixl_listen_port=1),
            KVCRBindings(
                pinning.request_pin, pinning.poll_pin_results, pinning.release_pin
            ),
            KVCRBackendConfigs(
                local_dram=LocalDramOptions([("", ctypes.addressof(allocation), 4096)]),
                nixlshard_g3=options(),
            ),
        )
    try:
        assert runner._core._g3._startup_reconciled
        assert runner.query([BlockKey(b""), BlockKey(b"x" * 129)]) == [
            (QueryStatus.MISS, None),
            (QueryStatus.MISS, None),
        ]
        assert CacheTier.G3 not in [tier for _, tier in runner.query([BlockKey(b"x")])]
    finally:
        runner.close()
    assert len(created) == 1 and created[0].closed


def test_startup_replay_larger_than_queue_drains_during_registration(monkeypatch):
    from _kvcr_test_utils import FakeNixlAgent, FakePrimaryPinning, _use_nixl_agent

    from kvcr import KVCR, KVCRBindings
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions

    begin = threading.Event()
    replay_done = threading.Event()
    created = []
    threads = []

    def create(config):
        agent = AgentDouble(config)
        created.append(agent)
        register = agent.register_memory

        def replay():
            assert begin.wait(1)
            for index in range(20):
                config["key_change_callback"](
                    [
                        {
                            "kind": "STORED",
                            "namespace": "model.layout.hex-v1",
                            "key": f"{index:04x}".encode(),
                            "owner": config["name"],
                            "numa_node": 3,
                            "sequence": index + 1,
                        }
                    ]
                )
            replay_done.set()

        def registration(*args, **kwargs):
            register(*args, **kwargs)
            begin.set()
            assert replay_done.wait(1), "startup callback pump deadlocked"

        agent.register_memory = registration
        worker = threading.Thread(target=replay)
        worker.start()
        threads.append(worker)
        return agent

    monkeypatch.setattr(
        shard, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    allocation = ctypes.create_string_buffer(4096)
    pinning = FakePrimaryPinning()
    with _use_nixl_agent(FakeNixlAgent()):
        runner = KVCR(
            KVCRConfig("target", [("", 4096)], nixl_listen_port=1),
            KVCRBindings(
                pinning.request_pin, pinning.poll_pin_results, pinning.release_pin
            ),
            KVCRBackendConfigs(
                local_dram=LocalDramOptions([("", ctypes.addressof(allocation), 4096)]),
                nixlshard_g3=options(callback_queue_capacity=2),
            ),
        )
    try:
        assert len(runner._core._g3._observations) == 20
        assert runner._core._g3._startup_reconciled
        assert not runner._core._g3._handoff.incomplete.is_set()
    finally:
        runner.close()
        for worker in threads:
            worker.join(timeout=1)
            assert not worker.is_alive()


def test_failed_startup_native_close_retains_core_and_caller_memory(monkeypatch):
    from _kvcr_test_utils import FakeNixlAgent, FakePrimaryPinning, _use_nixl_agent

    from kvcr import KVCR, KVCRBindings
    from kvcr.api import _NONQUIESCENT_STARTUP_RESOURCES
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
    from kvcr.types import KVCRStartupError

    created = []

    def create(config):
        agent = AgentDouble(config)
        agent.fail_close = True
        created.append(agent)
        return agent

    monkeypatch.setattr(
        shard, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    allocation = ctypes.create_string_buffer(4096)
    native = FakeNixlAgent()

    def fail_registration(*args, **kwargs):
        raise RuntimeError("KVCR registration failed")

    native.register_memory = fail_registration
    pinning = FakePrimaryPinning()
    initial = len(_NONQUIESCENT_STARTUP_RESOURCES)
    with _use_nixl_agent(native), pytest.raises(KVCRStartupError):
        KVCR(
            KVCRConfig("target", [("", 4096)], nixl_listen_port=1),
            KVCRBindings(
                pinning.request_pin, pinning.poll_pin_results, pinning.release_pin
            ),
            KVCRBackendConfigs(
                local_dram=LocalDramOptions([("", ctypes.addressof(allocation), 4096)]),
                nixlshard_g3=options(),
            ),
        )
    assert len(_NONQUIESCENT_STARTUP_RESOURCES) == initial + 1
    core, hold = _NONQUIESCENT_STARTUP_RESOURCES[-1]
    assert hold is None
    assert not core.is_quiescent()
    assert core._local_dram is not None
    created[0].fail_close = False
    # Fake-only cleanup of intentionally retained resources. Real nonquiescent
    # startup is terminal for the process; it must keep its pool hold until exit.
    core._g3.close_progress()
    assert core.is_quiescent()
    _NONQUIESCENT_STARTUP_RESOURCES.pop()


def test_startup_result_failure_releases_handle_then_closes(monkeypatch):
    created = []

    def create(config):
        agent = AgentDouble(config)
        created.append(agent)

        def fail_result(handle):
            raise RuntimeError("result conversion failed")

        agent.get_results = fail_result
        return agent

    monkeypatch.setattr(
        shard, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    core = SimpleNamespace(
        config=SimpleNamespace(startup_timeout_seconds=1), _memory_regions=({}, {})
    )
    adapter = shard._create_backend(core, options(), 4096)
    with pytest.raises(RuntimeError, match="startup/registration"):
        adapter.initialize_progress(None)
    assert created[0].released == [1]
    assert not adapter._handles
    adapter.close_progress()
    assert adapter.is_quiescent() and created[0].closed


def test_native_operation_owned_by_real_progress_thread(monkeypatch):
    calls = []
    owner = threading.get_ident()
    created = []

    def create(config):
        agent = AgentDouble(config)
        created.append(agent)
        for name in ("batch_exists", "poll", "get_results", "release", "close"):
            original = getattr(agent, name)

            def record(*args, _original=original, _name=name, **kwargs):
                calls.append((_name, threading.get_ident()))
                return _original(*args, **kwargs)

            setattr(agent, name, record)
        return agent

    monkeypatch.setattr(
        shard, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    core = SimpleNamespace(
        config=SimpleNamespace(startup_timeout_seconds=1), _memory_regions=({}, {})
    )
    adapter = shard._create_backend(core, options(), 4096)
    progress = _KVCRProgress(
        adapter.initialize_progress,
        lambda p, items: ({}, False),
        lambda: [],
        adapter.close_progress,
    )
    progress.start(startup_pump=adapter.pump_startup)
    objects = tuple({"key": f"{index:04x}"} for index in range(129))
    operation = shard._NativeBatchOp(
        ("native", 1), frozenset(), adapter, "exists", objects, time.monotonic() + 10
    )
    try:
        progress.submit(operation)
        completed = progress._completed.get(timeout=1)
        assert completed is operation
        assert len(operation.results) == 129
        assert all(result.success for result in operation.results.values())
        assert not adapter._handles
    finally:
        progress.close()
    assert adapter.is_quiescent()
    assert calls and len({thread for _, thread in calls}) == 1
    assert all(thread != owner for _, thread in calls)
