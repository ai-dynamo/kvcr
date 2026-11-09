# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 doubles establish adapter ownership, not native storage correctness."""

import ctypes
import itertools
import os
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvcr.config import NixlMosaicG3Options
from kvcr.g3_adapters.nixlmosaic import backend as mosaic
from kvcr.progress import _KVCRProgress
from kvcr.types import BlockKey, RegionDescriptor

_DISK_IDENTITIES = itertools.count()


class AgentDouble:
    def __init__(self, config):
        self.config = config
        for disk in config.get("disks", []):
            if disk.get("create"):
                Path(disk["path"]).touch(exist_ok=True)
        self.registrations = []
        self.handles = {}
        self.submitted = []
        self.released = []
        self.pending = False
        self.fail_close = False
        self.next_handle = 1
        self.closed = False
        self.lifecycle = []
        self.register_calls = 0

    def info(self):
        return {
            "name": self.config["name"],
            "incarnation": "native-instance",
            **(
                {"transfer": {"backend": "UCX", "metadata": b"opaque"}}
                if self.register_calls
                else {}
            ),
        }

    def register_memory(self, regions):
        self.register_calls += 1
        assert self.register_calls == 1
        assert isinstance(regions, list)
        self.lifecycle.append("register")
        self.registrations.extend(regions)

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
            "objects": [
                (
                    (obj.get("namespace", ""), obj["key"]),
                    {"status": "SUCCESS", "owner": self.config["name"]},
                )
                for obj in self.handles[handle]
            ],
        }

    def release(self, handle):
        assert not self.pending
        self.lifecycle.append("release")
        self.released.append(handle)
        del self.handles[handle]

    def cancel(self, handle):
        assert handle in self.handles

    def close(self):
        self.lifecycle.append("close")
        if self.fail_close:
            raise RuntimeError("close failed")
        assert not self.handles
        self.registrations.clear()
        self.closed = True


def options(**kwargs):
    native = {
        "name": "worker",
        "disks": [
            {
                "path": str(
                    Path(tempfile.gettempdir())
                    / f"kvcr-unit-{os.getpid()}-{next(_DISK_IDENTITIES)}.bin"
                ),
                "unit_bytes": 4096,
                "create": True,
            }
        ],
        "staging_slot_bytes": 4096,
        "numa_node": 3,
        "max_inflight": 1,
    }
    native.update(kwargs.pop("agent_config", {}))
    namespace = kwargs.pop("namespace", "model.layout.hex-v1")
    return NixlMosaicG3Options(agent_config=native, namespace=namespace, **kwargs)


def staging_region(adapter):
    return (
        adapter._staging.address,
        adapter._staging.size,
        0,
        adapter._native_config.get("numa_node"),
    )


def backend(monkeypatch, config=None, regions=None):
    created = []

    def create(config):
        agent = AgentDouble(config)
        created.append(agent)
        return agent

    monkeypatch.setattr(
        mosaic, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    core = SimpleNamespace(
        config=SimpleNamespace(startup_timeout_seconds=1),
        _memory_regions=regions or ({}, {}),
    )
    from kvcr.core import _KVCRCore

    core._block_record_map = {}
    core._block_record = lambda key: _KVCRCore._block_record(core, key)
    core._block_meta = lambda key, record, size: _KVCRCore._block_meta(
        core, key, record, size
    )
    core._prune_block_record = lambda key: _KVCRCore._prune_block_record(core, key)
    core._on_ingest = lambda *args: None
    core._on_remove = lambda *args: None
    core._publish_inventory = lambda *args, **kwargs: True
    result = mosaic._create_backend(core, config or options(), 4096)
    result.initialize_progress(None)
    result.pump_startup()
    return result, created[0]


@pytest.mark.parametrize("raw", [b"\x00", b"\x00\xff\x80binary", bytes(range(128))])
def test_full_binary_codec_round_trip(raw):
    encoded = mosaic._encode_key(BlockKey(raw))
    assert mosaic._decode_key(encoded) == raw


@pytest.mark.parametrize("raw", [b"", b"x" * 129])
def test_ineligible_keys_do_not_alias(raw):
    assert mosaic._encode_key(BlockKey(raw)) is None


@pytest.mark.parametrize("encoded", [b"00FF", b"0", b"", b"gg", b"00 "])
def test_noncanonical_callback_key_is_rejected(encoded):
    with pytest.raises(ValueError, match="canonical"):
        mosaic._decode_key(encoded)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"namespace": "bad/hex-v1"},
        {"namespace": "missing-version"},
        {"callback_queue_capacity": 0},
        {"callback_enqueue_timeout_ms": 1001},
        {"gpu_staging_slots": -1},
        {"agent_config": {"metadata_provider": None}},
        {"agent_config": {"staging_slot_bytes": 1024}},
        {"agent_config": {"disks": []}},
        {"agent_config": {"disks": [{"path": "/cache", "key_bytes": 128}]}},
        {"agent_config": {"disks": [{"path": "/cache", "max_object_bytes": 512}]}},
    ],
)
def test_configuration_validation(kwargs):
    with pytest.raises(ValueError):
        mosaic._validate_options(options(**kwargs), 4096)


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
        assert first.endpoint == {"transfer": agent.info()["transfer"]}
        assert agent.config["metadata_provider"] is None
        assert agent.config["replay_existing_keys"] is True
        assert agent.config["migration_policy"] == {"type": None}
        assert agent.config["placement_policy"] == {"type": "ALWAYS_LOCAL"}
        assert agent.registrations == [(8192, 640, 0, 3), staging_region(first)]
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
            mosaic._CallbackBatch("old-lifetime", (event(adapter, 2),))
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


@pytest.mark.parametrize("kind", ["store", "load", "exists"])
@pytest.mark.parametrize("count", [0, 1, 128, 129, 300, 2048])
def test_native_request_is_submitted_whole_and_released(monkeypatch, count, kind):
    adapter, agent = backend(monkeypatch)
    agent.submitted.clear()
    objects = tuple({"key": f"{index:04x}".encode()} for index in range(count))
    operation = mosaic._NativeBatchOp(
        ("test", 1), frozenset(), adapter, kind, objects, time.monotonic() + 10
    )
    try:
        for _ in range(2):
            done, _ = operation.progress(None, None)
            if done:
                break
        assert done
        assert agent.submitted == ([list(objects)] if count else [])
        assert len(operation.results) == count
        assert all(result.success for result in operation.results.values())
        assert not adapter._handles and not agent.handles
    finally:
        adapter.close_progress()


def test_retained_handles_block_admission_and_cancellation_drains(monkeypatch):
    adapter, agent = backend(monkeypatch)
    first = mosaic._NativeBatchOp(
        ("test", 1),
        frozenset(),
        adapter,
        "exists",
        ({"key": b"01"},),
        time.monotonic() + 10,
    )
    second = mosaic._NativeBatchOp(
        ("test", 2),
        frozenset(),
        adapter,
        "exists",
        ({"key": b"02"},),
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


def test_failed_close_retains_native_ownership(monkeypatch):
    adapter, agent = backend(
        monkeypatch, regions=({}, {"host": RegionDescriptor(addr=8192, size=4096)})
    )
    agent.fail_close = True
    with pytest.raises(RuntimeError):
        adapter.close_progress()
    assert not adapter.is_quiescent()
    assert adapter._storage_ownership.active
    with pytest.raises(RuntimeError, match="still owned"):
        adapter.close_main()
    agent.fail_close = False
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
    objects = tuple({"key": f"{index:04x}".encode()} for index in range(129))
    operation = mosaic._NativeBatchOp(
        ("test", 3), frozenset(), adapter, kind, objects, time.monotonic() + 10
    )
    original = agent.get_results

    def partial(handle):
        result = original(handle)
        for index, (_, item) in enumerate(result["objects"]):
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
    operation = mosaic._NativeBatchOp(
        ("test", 3),
        frozenset(),
        adapter,
        "exists",
        ({"key": b"01"},),
        time.monotonic() + 10,
    )
    try:
        operation.progress(None, None)
        agent.get_results = lambda handle: {"status": "SUCCESS", "objects": {}}
        with pytest.raises(RuntimeError, match="invalid object"):
            operation.progress(None, None)
        assert operation.handle is None
        assert not adapter._handles and not agent.handles
    finally:
        adapter.close_progress()


def test_release_failure_retains_handle_for_retry(monkeypatch):
    adapter, agent = backend(monkeypatch)
    operation = mosaic._NativeBatchOp(
        ("test", 3),
        frozenset(),
        adapter,
        "exists",
        ({"key": b"01"},),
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
    "failure_stage", ["construct", "mosaic_register", "kvcr_register"]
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
        if failure_stage == "mosaic_register":
            agent.register_memory = lambda *args, **kwargs: (_ for _ in ()).throw(
                RuntimeError("register failed")
            )
        return agent

    monkeypatch.setattr(
        mosaic, "import_module", lambda name: SimpleNamespace(Agent=create)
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
                nixlmosaic_g3=options(),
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
        mosaic, "import_module", lambda name: SimpleNamespace(Agent=create)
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
                nixlmosaic_g3=options(),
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
        mosaic, "import_module", lambda name: SimpleNamespace(Agent=create)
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
                nixlmosaic_g3=options(callback_queue_capacity=2),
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


def test_failed_startup_cleanup_retains_core_and_caller_memory(monkeypatch):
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
        mosaic, "import_module", lambda name: SimpleNamespace(Agent=create)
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
                nixlmosaic_g3=options(),
            ),
        )
    assert len(_NONQUIESCENT_STARTUP_RESOURCES) == initial + 1
    core, hold = _NONQUIESCENT_STARTUP_RESOURCES[-1]
    assert hold is None
    assert not core.is_quiescent()
    assert core._local_dram is not None
    assert core._g3._registration_pending
    assert core._g3._registrations
    assert created[0].lifecycle[-1] == "close"
    created[0].fail_close = False
    # Retry the complete owner cleanup; the original startup failure remains
    # visible even when all retained native resources have now retired.
    with pytest.raises(RuntimeError, match="startup/registration failed"):
        core.close()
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
        mosaic, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    core = SimpleNamespace(
        config=SimpleNamespace(startup_timeout_seconds=1), _memory_regions=({}, {})
    )
    adapter = mosaic._create_backend(core, options(), 4096)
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
        for name in (
            "info",
            "register_memory",
            "batch_exists",
            "poll",
            "get_results",
            "release",
            "close",
        ):
            original = getattr(agent, name)

            def record(*args, _original=original, _name=name, **kwargs):
                calls.append((_name, threading.get_ident()))
                return _original(*args, **kwargs)

            setattr(agent, name, record)
        return agent

    monkeypatch.setattr(
        mosaic, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    core = SimpleNamespace(
        config=SimpleNamespace(startup_timeout_seconds=1), _memory_regions=({}, {})
    )
    adapter = mosaic._create_backend(core, options(), 4096)
    progress = _KVCRProgress(
        adapter.initialize_progress,
        lambda p, items: ({}, False),
        lambda: [],
        adapter.close_progress,
    )
    from _kvcr_test_utils import FakeNixlAgent

    progress._nixl_agent = FakeNixlAgent()
    progress.start(startup_pump=adapter.pump_startup)
    objects = tuple({"key": f"{index:04x}".encode()} for index in range(129))
    operation = mosaic._NativeBatchOp(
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


@pytest.mark.parametrize("closed", [False, True])
def test_agent_initialization_occurs_once_per_lifetime(monkeypatch, closed):
    adapter, agent = backend(monkeypatch)
    if closed:
        adapter.close_progress()
    try:
        with pytest.raises(RuntimeError, match="initialized twice"):
            adapter.initialize_progress(None)
        assert agent.next_handle == 2  # Only the first replay marker was admitted.
    finally:
        adapter.close_progress()


def test_native_admission_waits_for_owner_startup_reconciliation(monkeypatch):
    adapter, agent = backend(monkeypatch)
    adapter._startup_reconciled = False
    operation = mosaic._NativeBatchOp(
        ("startup-gated", 1),
        frozenset(),
        adapter,
        "exists",
        ({"key": b"01"},),
        time.monotonic() + 10,
    )
    try:
        assert operation.progress(None, None) == (False, False)
        assert agent.next_handle == 2
        adapter.pump_startup()
        assert not operation.progress(None, None)[0]
        assert operation.progress(None, None)[0]
    finally:
        adapter.close_progress()


def test_native_work_cannot_start_after_close_begins(monkeypatch):
    adapter, agent = backend(monkeypatch)
    operation = mosaic._NativeBatchOp(
        ("close-gated", 1),
        frozenset(),
        adapter,
        "exists",
        ({"key": b"01"},),
        time.monotonic() + 10,
    )
    adapter.close_progress()
    # The owning progress scheduler normally closes unadmitted operations first.
    assert operation.close(None)
    assert agent.next_handle == 2


@pytest.mark.parametrize("node", [None, 4])
def test_bulk_host_registration_preserves_extents_numa_and_deduplicates(
    monkeypatch, node
):
    host = RegionDescriptor(addr=8192, size=128, count=3, stride=256)
    regions = (
        {"host": host, "gpu": RegionDescriptor(addr=32768, size=4096, mem_type="VRAM")},
        {"duplicate": host, "other": RegionDescriptor(addr=16384, size=4096)},
    )
    config = options(agent_config={"numa_node": node})
    if node is None:
        config = NixlMosaicG3Options(
            agent_config={
                k: v for k, v in config.agent_config.items() if k != "numa_node"
            },
            namespace=config.namespace,
        )
    adapter, agent = backend(monkeypatch, config, regions)
    assert agent.register_calls == 1
    assert agent.registrations == [
        (8192, 640, 0, node),
        (16384, 4096, 0, node),
        staging_region(adapter),
    ]
    adapter.close_progress()
    adapter.close_progress()
    assert agent.lifecycle.count("close") == 1
    assert agent.lifecycle == ["register", "release", "close"]
    assert adapter.is_quiescent()


def test_empty_host_set_registers_and_closes_once(monkeypatch):
    adapter, agent = backend(monkeypatch)
    assert agent.register_calls == 1
    assert agent.registrations == [staging_region(adapter)]
    assert adapter._registration_pending
    adapter.close_progress()
    adapter.close_progress()
    assert agent.lifecycle.count("close") == 1
    assert not adapter._registration_pending
    assert agent.lifecycle == ["register", "release", "close"]


def test_failed_close_retains_registrations_staging_and_storage_until_retry(
    monkeypatch,
):
    adapter, agent = backend(
        monkeypatch, regions=({}, {"host": RegionDescriptor(addr=8192, size=4096)})
    )
    agent.fail_close = True
    with pytest.raises(RuntimeError, match="close failed"):
        adapter.close_progress()
    assert adapter._registration_pending
    assert adapter._registrations == [(8192, 4096, 0, 3), staging_region(adapter)]
    assert agent.registrations == adapter._registrations
    assert adapter._storage_ownership.active
    assert adapter._staging._mapping is not None
    assert not adapter.is_quiescent()
    with pytest.raises(RuntimeError, match="still owned by Agent"):
        adapter.close_main()
    agent.fail_close = False
    adapter.close_progress()
    adapter.close_progress()
    assert not adapter._registration_pending
    assert not adapter._registrations and not agent.registrations
    assert not adapter._storage_ownership.active
    assert adapter.is_quiescent()
    assert agent.lifecycle == ["register", "release", "close", "close"]
    adapter.close_main()
    assert adapter._staging._mapping is None


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_failed_bulk_registration_retains_possible_partial_resources(
    monkeypatch, cleanup_fails
):
    created = []

    def create(config):
        agent = AgentDouble(config)
        created.append(agent)
        original = agent.register_memory

        def partial(regions):
            original(regions[:1])
            raise RuntimeError("uncertain registration rollback")

        agent.register_memory = partial
        agent.fail_close = cleanup_fails
        return agent

    monkeypatch.setattr(
        mosaic, "import_module", lambda name: SimpleNamespace(Agent=create)
    )
    core = SimpleNamespace(
        config=SimpleNamespace(startup_timeout_seconds=1),
        _memory_regions=(
            {},
            {
                "one": RegionDescriptor(addr=8192, size=4096),
                "two": RegionDescriptor(addr=16384, size=4096),
            },
        ),
    )
    adapter = mosaic._create_backend(core, options(), 4096)
    with pytest.raises(RuntimeError, match="startup/registration"):
        adapter.initialize_progress(None)
    agent = created[0]
    assert agent.register_calls == 1
    assert adapter._registration_pending
    assert len(adapter._registrations) == 3
    assert adapter._registrations[-1] == staging_region(adapter)
    assert not adapter.is_quiescent()
    with pytest.raises(RuntimeError, match="initialized twice"):
        adapter.initialize_progress(None)
    if cleanup_fails:
        with pytest.raises(RuntimeError, match="close failed"):
            adapter.close_progress()
        assert agent.lifecycle[-1] == "close"
        assert adapter._registrations
        assert adapter._storage_ownership.active
        assert not adapter.is_quiescent()
        agent.fail_close = False
    adapter.close_progress()
    assert adapter.is_quiescent() and agent.closed
    assert agent.register_calls == 1


def test_close_waits_for_all_accepted_handles_to_release(monkeypatch):
    adapter, agent = backend(monkeypatch)
    operation = mosaic._NativeBatchOp(
        ("drain", 1),
        frozenset(),
        adapter,
        "exists",
        ({"key": b"01"},),
        time.monotonic() + 10,
    )
    operation.progress(None, None)
    agent.pending = True
    with pytest.raises(RuntimeError, match="retained handles"):
        adapter.close_progress()
    assert "close" not in agent.lifecycle
    assert not operation.close(None)
    assert not operation.progress(None, None)[0]
    assert "close" not in agent.lifecycle
    agent.pending = False
    assert operation.progress(None, None)[0]
    adapter.close_progress()
    assert agent.lifecycle == ["register", "release", "release", "close"]
    assert adapter.is_quiescent()


@pytest.mark.parametrize(
    "objects",
    [
        [
            (("", b"01"), {"status": "SUCCESS", "owner": None}),
            (("", b"01"), {"status": "SUCCESS", "owner": None}),
        ],
        [],
        [(("wrong", b"01"), {"status": "SUCCESS", "owner": None})],
    ],
)
def test_native_result_identity_must_be_complete_and_unambiguous(objects):
    with pytest.raises(RuntimeError, match="identity"):
        mosaic._normalize_results(
            {"status": "SUCCESS", "objects": objects}, [("", b"01")]
        )


def test_successful_agent_close_is_not_repeated_after_storage_cleanup_failure(
    monkeypatch,
):
    adapter, agent = backend(monkeypatch)
    release_storage = adapter._storage_ownership.close

    def fail_storage_cleanup():
        raise RuntimeError("storage cleanup failed")

    monkeypatch.setattr(adapter._storage_ownership, "close", fail_storage_cleanup)
    with pytest.raises(RuntimeError, match="storage cleanup failed"):
        adapter.close_progress()
    assert agent.closed and not agent.registrations
    assert adapter._agent is None
    assert not adapter._registration_pending and not adapter._registrations
    assert adapter._storage_ownership.active
    assert not adapter.is_quiescent()
    monkeypatch.setattr(adapter._storage_ownership, "close", release_storage)
    adapter.close_progress()
    adapter.close_progress()
    assert agent.lifecycle.count("close") == 1
    assert adapter.is_quiescent()
    adapter.close_main()
