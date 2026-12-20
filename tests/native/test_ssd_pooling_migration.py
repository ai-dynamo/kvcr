# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the migrated KVCR public path on real SSD Pooling Agents."""

import ctypes
import os
import socket
import time
from contextlib import contextmanager

import pytest
import zmq

from kvcr import KVCR, KVCRBindings
from kvcr.config import (
    KVCRBackendConfigs,
    KVCRConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
    SsdPoolingG3Options,
)
from kvcr.hints.hint_types import KvHintsEnvelope, _HintAction
from kvcr.policy import G3FIFOPolicy
from kvcr.runtime.control_channels import ZmqPeerControlChannel
from kvcr.types import BlockKey, CacheTier, MemoryRef, QueryStatus, RegionDescriptor

pytestmark = pytest.mark.skipif(
    os.environ.get("KVCR_RUN_SSD_POOLING_NATIVE") != "1",
    reason="requires a matching NIXL SSD Pooling build",
)

BLOCK = 4096
SENTINEL = b"\xa5" * BLOCK
G3 = (QueryStatus.FETCHABLE, CacheTier.G3)
MISS = (QueryStatus.MISS, None)
NAMESPACE = "kvcr.migration.hex-v1"
# Superblock, two authority blocks and two two-block snapshot regions.
METADATA_BLOCKS = 7


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


class Control:
    def __init__(self, port=None):
        self.port = port

    def initialize(self):
        self.context = zmq.Context()
        self.input = self.context.socket(zmq.PULL)
        if self.port is None:
            port = self.input.bind_to_random_port("tcp://127.0.0.1")
        else:
            port = self.port
            self.input.bind(f"tcp://127.0.0.1:{port}")
        self.endpoint = f"tcp://127.0.0.1:{port}"
        self.outputs = {}

    def send(self, endpoint, message):
        if endpoint not in self.outputs:
            output = self.context.socket(zmq.PUSH)
            output.connect(endpoint)
            self.outputs[endpoint] = output
        self.outputs[endpoint].send(message, flags=zmq.DONTWAIT)
        return True

    def recv(self):
        messages = []
        while self.input.poll(0):
            messages.append((self.input.recv(flags=zmq.DONTWAIT), time.monotonic()))
        return messages

    def wait_for_input(self, wake_fd, timeout):
        poller = zmq.Poller()
        poller.register(self.input, zmq.POLLIN)
        poller.register(wake_fd, zmq.POLLIN)
        return bool(poller.poll(timeout * 1000))

    def close(self):
        for output in self.outputs.values():
            output.close(linger=0)
        self.input.close(linger=0)
        self.context.term()


class KeyAdapter:
    def encode(self, key):
        return BlockKey(key)

    def encode_to_router(self, key):
        return int.from_bytes(key[:8], "big")


class NoFrameworkPinning:
    """Complete framework lookups as explicit misses; never supply data."""

    def __init__(self):
        self.requests = []
        self.completed = []

    def request(self, keys):
        request = len(self.requests)
        self.requests.append(tuple(keys))
        self.completed.append((request, None))
        return request

    def poll(self):
        completed, self.completed = self.completed, []
        return completed


class Primary:
    def __init__(
        self,
        path,
        *,
        create,
        name,
        remote,
        capacity_blocks=2,
        g2_slots=1,
        block=BLOCK,
        control_port=None,
        guard_config=None,
        agent_settings=None,
    ):
        self.block = block
        self.frame = ctypes.create_string_buffer(4 * block)
        self.address = ctypes.addressof(self.frame)
        self.local = ctypes.create_string_buffer(g2_slots * block)
        self.events = []
        self.pinning = NoFrameworkPinning()
        self.control = None
        if remote:
            self.control = (
                Control(control_port)
                if guard_config is None
                else ZmqPeerControlChannel("127.0.0.1", control_port, "127.0.0.1")
            )
        self.name = name
        self.runner = KVCR(
            KVCRConfig(
                name,
                [("", block)],
                operation_timeout_ms=8000,
                abandon_timeout_ms=24000,
                startup_timeout_seconds=20,
                nixl_listen_port=free_port(),
            ),
            KVCRBindings(
                self.pinning.request,
                self.pinning.poll,
                lambda handle: True,
                framework_control=self.control,
                key_adapter=KeyAdapter(),
                inventory_sink=self.events.append,
                policy=G3FIFOPolicy() if path is not None else None,
            ),
            KVCRBackendConfigs(
                framework_regions=[
                    RegionDescriptor(addr=self.address, size=block, count=4)
                ],
                local_dram=(
                    LocalDramOptions(
                        [("", ctypes.addressof(self.local), g2_slots * block)]
                    )
                    if guard_config is None
                    else None
                ),
                remote_fw_dram=RemoteFWDramOptions(),
                ssd_pooling_g3=SsdPoolingG3Options(
                    namespace=NAMESPACE,
                    agent_config={
                        "name": name,
                        "direct_io": False,
                        "disk_snapshot_interval_ms": 3_600_000,
                        "staging_slot_bytes": 2 * block,
                        "eviction_policy": {"type": "LRU", "low_watermark": 1.0},
                        **(agent_settings or {}),
                        "disks": [
                            {
                                "path": str(path),
                                "create": create,
                                "capacity_bytes": (capacity_blocks + METADATA_BLOCKS)
                                * block,
                                "unit_bytes": block,
                            }
                        ],
                    },
                )
                if path is not None
                else None,
            ),
            guard_config,
        )

    def ref(self, slot):
        return MemoryRef(end_point_name=self.name, element_index=slot)

    def write(self, slot, payload):
        ctypes.memmove(self.address + slot * self.block, payload, self.block)

    def read(self, slot):
        return ctypes.string_at(self.address + slot * self.block, self.block)

    def saw(self, key, *, removed=False):
        return any(
            key in event.keys
            and event.tier is CacheTier.G3
            and event.removed == removed
            for event in self.events
        )


@contextmanager
def primary(path, *, create=True, name="migration", remote=False):
    instance = Primary(path, create=create, name=name, remote=remote)
    try:
        yield instance
    finally:
        instance.runner.close()


def wait(check, *peers):
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        for peer in peers:
            peer.runner.poll_completed()
        result = check()
        if result:
            return result
        time.sleep(0.001)
    raise AssertionError("KVCR operation timed out")


def complete(owner, handle, *peers):
    def poll():
        for peer in peers:
            peer.runner.poll_completed()
        return dict(owner.runner.poll_completed()).get(handle)

    return wait(poll)


def deposit(owner, key, payload, *peers):
    owner.write(0, payload)
    result = complete(owner, owner.runner.deposit({key: [owner.ref(0)]}), *peers)
    assert result[key].success, result


@pytest.fixture
def native_calls(monkeypatch):
    from nixl.ssd_pooling import Agent

    calls = {"config": [], "register": [], "store": [], "delete": []}
    initialize = Agent.__init__
    register = Agent.register_memory
    store = Agent.batch_store
    delete = Agent.batch_delete

    def observed_init(agent, config):
        calls["config"].append(config)
        initialize(agent, config)

    def observed_register(agent, regions):
        calls["register"].append(agent)
        return register(agent, regions)

    def observed_store(agent, objects):
        calls["store"].extend(objects)
        return store(agent, objects)

    def observed_delete(agent, objects):
        calls["delete"].extend(objects)
        return delete(agent, objects)

    monkeypatch.setattr(Agent, "__init__", observed_init)
    monkeypatch.setattr(Agent, "register_memory", observed_register)
    monkeypatch.setattr(Agent, "batch_store", observed_store)
    monkeypatch.setattr(Agent, "batch_delete", observed_delete)
    return calls


def test_native_reopen_and_eviction(tmp_path, native_calls):
    disk = tmp_path / "local.v2"
    keys = tuple(BlockKey(f"key-{index}".encode()) for index in range(4))
    with primary(disk) as owner:
        for index, key in enumerate(keys):
            deposit(owner, key, bytes([index]) * BLOCK)
            if index:
                previous = keys[index - 1]
                wait(lambda: owner.saw(previous), owner)
            if index == 1:
                assert owner.runner.query(keys[:1]) == [G3]
        wait(lambda: owner.saw(keys[0], removed=True), owner)
        assert owner.runner.query(keys[:3]) == [MISS, G3, G3]
        assert owner.runner.query(keys[3:]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        owner.write(1, SENTINEL)
        result = complete(owner, owner.runner.deliver({keys[0]: [owner.ref(1)]}))
        assert not result[keys[0]].success and owner.read(1) == SENTINEL
    stat = disk.stat()

    with primary(disk, create=False) as owner:
        assert owner.runner.query(keys[:3]) == [MISS, G3, G3]
        assert not owner.runner._core._block_record_map
        result = complete(owner, owner.runner.deliver({keys[2]: [owner.ref(1)]}))
        assert result[keys[2]].success and owner.read(1) == b"\x02" * BLOCK
        assert not owner.runner._core._block_record_map
        assert not any(event.tier is CacheTier.G3 for event in owner.events)
    assert (disk.stat().st_ino, disk.stat().st_size) == (stat.st_ino, stat.st_size)
    assert len(set(native_calls["register"])) == len(native_calls["register"]) == 2
    assert len(native_calls["store"]) == 3
    assert all("location_hints" not in obj for obj in native_calls["store"])
    assert not native_calls["delete"]
    assert all(
        config["placement_policy"] == {"type": "ALWAYS_LOCAL"}
        and config["replay_existing_keys"] is False
        for config in native_calls["config"]
    )


def test_native_peer_read(tmp_path):
    key = BlockKey((37).to_bytes(8, "big"))
    absent = BlockKey((38).to_bytes(8, "big"))
    payload = bytes(range(256)) * (BLOCK // 256)
    with (
        primary(tmp_path / "source.v2", name="migration-source", remote=True) as source,
        primary(tmp_path / "reader.v2", name="migration-reader", remote=True) as reader,
    ):
        deposit(source, key, payload, reader)
        deposit(source, BlockKey(b"later"), b"b" * BLOCK, reader)
        wait(lambda: source.saw(key), source, reader)
        assert source.runner.query([key]) == [G3]
        assert reader.runner.query([key]) == [MISS]
        adapter = reader.runner._core._g3
        load_owners = []
        get_results = adapter.agent.get_results

        def observe_results(handle):
            result = get_results(handle)
            load_owners.extend(item["owner"] for _, item in result["objects"])
            return result

        adapter.agent.get_results = observe_results
        reader.runner.submit_hint(
            KvHintsEnvelope(
                "0.1",
                "migration-peer",
                [
                    _HintAction(
                        "read",
                        "kv.fetch",
                        "1.0",
                        {
                            "source_control_endpoint": source.control.endpoint,
                            "block_hashes": [37, 38],
                        },
                    )
                ],
            ),
            request_id="peer-read",
        )
        reader.write(1, SENTINEL)
        reader.write(2, SENTINEL)
        handle = reader.runner.deliver(
            {key: [reader.ref(1)], absent: [reader.ref(2)]}, request_id="peer-read"
        )
        result = complete(reader, handle, source)
        assert result[key].success and reader.read(1) == payload
        assert not result[absent].success and reader.read(2) == SENTINEL
        assert source.runner._core._g3.owner in load_owners
        assert not reader.saw(key)


def test_typed_peer_fetch_timeout_holds_g2_slot_until_native_retirement(tmp_path):
    from kvcr.backends.local_dram_pools import _LocalDramState

    key = BlockKey((37).to_bytes(8, "big"))
    with (
        primary(tmp_path / "source.v2", name="stall-source", remote=True) as source,
        primary(tmp_path / "reader.v2", name="stall-reader", remote=True) as reader,
    ):
        deposit(source, key, b"a" * BLOCK, reader)
        deposit(source, BlockKey(b"later"), b"b" * BLOCK, reader)
        wait(lambda: source.saw(key), source, reader)
        core = reader.runner._core
        adapter = core._g3
        agent = adapter.agent
        batch_load, poll, cancel = agent.batch_load, agent.poll, agent.cancel
        parked = set()
        holding = [True]
        offset = [0.0]
        core._clock = lambda: time.monotonic() + offset[0]

        def park_load(objects):
            handle = batch_load(objects)
            parked.add(handle)
            return handle

        def park_poll(handle):
            if holding[0] and handle in parked:
                return "IN_PROG"
            return poll(handle)

        def park_cancel(handle):
            if not holding[0] or handle not in parked:
                return cancel(handle)

        agent.batch_load, agent.poll, agent.cancel = park_load, park_poll, park_cancel
        try:
            reader.runner.submit_hint(
                KvHintsEnvelope(
                    "0.1",
                    "stalled",
                    [
                        _HintAction(
                            "read",
                            "kv.fetch",
                            "1.0",
                            {
                                "source_control_endpoint": source.control.endpoint,
                                "block_hashes": [37],
                                "source_tier": "ssd",
                            },
                        )
                    ],
                ),
                request_id="stalled",
            )
            handle = reader.runner.fetch((key,), request_id="stalled")
            wait(lambda: parked, source, reader)
            native = next(op for op in adapter._active.values() if key in op.keys)
            assert native.handle in parked
            offset[0] = 9.0
            result = complete(reader, handle, source)
            assert not result[key].success
            residency = core._block_record_map[key].local_dram
            assert residency.state is _LocalDramState.DISCARDING
            assert native.op_id in adapter._active and native.handle in parked
            # Another fill cannot acquire the one slot while native access persists.
            existing_handles = set(parked)
            retry = reader.runner.fetch((key,), request_id="stalled")
            assert retry not in dict(reader.runner.poll_completed())
            assert core._block_record_map[key].local_dram is residency
            assert set(parked) == existing_handles
            holding[0] = False
            completions = []
            deadline = time.monotonic() + 12
            while (
                native.op_id in adapter._active or retry not in dict(completions)
            ) and time.monotonic() < deadline:
                source.runner.poll_completed()
                completions.extend(reader.runner.poll_completed())
                time.sleep(0.001)
            assert native.op_id not in adapter._active
            completions.extend(reader.runner.poll_completed())
            assert handle not in dict(completions)
            fetched = dict(completions)[retry][key]
            assert fetched.success and fetched.release_handle is not None
            reader.write(1, SENTINEL)
            delivered = complete(
                reader, reader.runner.deliver({key: [reader.ref(1)]}), source
            )
            assert delivered[key].success and reader.read(1) == b"a" * BLOCK
            assert reader.runner.release([fetched.release_handle]) == [
                (fetched.release_handle, True)
            ]
        finally:
            holding[0] = False
            agent.batch_load, agent.poll, agent.cancel = batch_load, poll, cancel
