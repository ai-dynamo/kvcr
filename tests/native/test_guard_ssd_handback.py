# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify independent G2 and G3 handback over a real inherited endpoint."""

import ctypes
import json
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
from pathlib import Path

import msgspec
import pytest
from test_disk_recovery_baseline import KEYS, hint, receive
from test_guard_ssd_grant import device
from test_guard_ssd_promotion import DIGEST, claimant, guarded_primary, serve
from test_ssd_pooling_migration import (
    BLOCK,
    NAMESPACE,
    SENTINEL,
    Control,
    Primary,
    free_port,
    wait,
)

from kvcr.g3_adapters.ssd_pooling.backend import _encode_key
from kvcr.guard_ssd import SSDAssignment
from kvcr.service.protocol import KVCRPoolHold
from kvcr.service.server import _KVCRService

pytestmark = pytest.mark.skipif(
    os.environ.get("KVCR_RUN_SSD_POOLING_NATIVE") != "1",
    reason="requires the live-index NIXL SSD Pooling build",
)


@pytest.fixture
def native_read_gate():
    path = os.environ.get("KVCR_TEST_GUARD_HANDBACK")
    if not path:
        yield None
        return
    gate = Path(path)
    gate.mkdir(exist_ok=True)
    markers = [
        gate / name for name in ("armed", "entered", "stopped", "release", "timed_out")
    ]
    assert not any(marker.exists() for marker in markers), (
        "native gate has stale markers"
    )
    try:
        yield gate
    finally:
        for marker in markers:
            marker.unlink(missing_ok=True)


def mark(directory, stage):
    stamp = time.monotonic_ns()
    pending = directory / f".{stage}"
    pending.write_text(str(stamp))
    pending.replace(directory / stage)
    return stamp


def replacement(pipe, disk, socket_path, port, directory, assignment, stop_at=None):
    from nixl.ssd_pooling import Agent

    directory = Path(directory)
    claim = KVCRPoolHold.claim_ssd
    initialize = Agent.__init__
    register = Agent.register_memory

    def observed_claim(hold, *args, **kwargs):
        mark(directory, "claim_pending")
        result = claim(hold, *args, **kwargs)
        mark(directory, "grant_confirmed")
        if stop_at == "grant_confirmed":
            threading.Event().wait(40)
        return result

    def observed_open(agent, *args, **kwargs):
        mark(directory, "open_started")
        initialize(agent, *args, **kwargs)
        mark(directory, "open_completed")
        if stop_at == "open_completed":
            threading.Event().wait(40)

    def observed_register(agent, regions):
        result = register(agent, regions)
        mark(directory, "registered")
        return result

    KVCRPoolHold.claim_ssd = observed_claim
    Agent.__init__ = observed_open
    Agent.register_memory = observed_register

    def audit_open(event, args):
        if event == "open" and args[0] == disk:
            first = directory / "first_ssd_open"
            if not first.exists():
                mark(directory, "first_ssd_open")

    sys.addaudithook(audit_open)
    owner = guarded_primary(disk, socket_path, port, "handback", assignment=assignment)
    try:
        pipe.send(owner.control.endpoint)
        published = False
        while True:
            owner.runner.poll_completed()
            if not published and owner.runner._core._g3 is not None:
                mark(directory, "published")
                published = True
            if pipe.poll(0.001):
                command = pipe.recv()
                if command == "close":
                    break
                assert command == "verify-local-g2"
                serve(owner, None, ["D"], {"D"})
                pipe.send("local G2 verified")
    finally:
        owner.runner.close()


def probe_capability(endpoint, reader, token):
    probe = Control()
    probe.initialize()
    try:
        probe.send(
            endpoint,
            msgspec.msgpack.encode(
                {
                    "type": "kvcr_g3",
                    "sender_control_endpoint": probe.endpoint,
                    "source_control_endpoint": endpoint,
                    "sender_incarnation": "1" * 32,
                    "g3_request": {
                        "token": token,
                        "capability": reader.runner._core._g3._peers.capability,
                    },
                }
            ),
        )

        def receive_reply():
            messages = probe.recv()
            if not messages:
                return None
            payload, _ = messages[0]
            return msgspec.msgpack.decode(payload)

        reply = wait(receive_reply)
        assert reply["sender_control_endpoint"] == endpoint
        assert reply["g3_reply"]["token"] == token
        return reply["g3_reply"]["capability"]
    finally:
        probe.close()


def native_load(agent, address, owner, key):
    ctypes.memmove(address, SENTINEL, BLOCK)
    return agent.batch_load(
        [
            {
                "namespace": NAMESPACE,
                "key": _encode_key(KEYS[key]),
                "buffer": (address, BLOCK, 0),
                "location_hints": [owner],
            }
        ]
    )


def retire_failed_load(agent, handle, address):
    wait(lambda: agent.poll(handle) != "IN_PROG")
    try:
        assert agent.get_results(handle)["status"] != "SUCCESS"
        assert ctypes.string_at(address, BLOCK) == SENTINEL
    finally:
        agent.release(handle)


@pytest.mark.parametrize("barrier_kind", ["close", "accepted_read"])
def test_native_guard_handback(tmp_path, monkeypatch, barrier_kind, native_read_gate):
    from nixl.ssd_pooling import Agent

    if barrier_kind == "accepted_read":
        if native_read_gate is None:
            pytest.skip("requires the feature-enabled native read barrier")
        gate = native_read_gate
    else:
        gate = tmp_path
    disk = tmp_path / "handback.v2"
    formatted = Primary(
        disk, create=True, name="handback-format", remote=False, capacity_blocks=8
    )
    formatted.runner.close()
    assignment = SSDAssignment(
        b"pool_0", NAMESPACE.encode(), bytes.fromhex(DIGEST), (device(disk),)
    )
    g3 = Primary(
        tmp_path / "reader.v2", create=True, name="handback-g3-reader", remote=True
    )
    g2 = Primary(None, create=False, name="handback-g2-reader", remote=True)
    pools = tmp_path / "pools"
    pools.mkdir()
    service = _KVCRService(
        tmp_path / "guard.sock", pools, 1, (BLOCK,), DIGEST, journal_bytes=2 * BLOCK
    )
    guard = service._registry._guards[0]
    server = threading.Thread(target=service.serve_forever)
    server.start()
    context = mp.get_context("spawn")
    port = free_port()
    args = (str(disk), str(service.socket_path), port)
    orig_pipe, orig_child = context.Pipe()
    next_pipe, next_child = context.Pipe()
    original = context.Process(target=claimant, args=(orig_child, *args, "clean"))
    successor = context.Process(
        target=replacement, args=(next_child, *args, tmp_path, assignment)
    )
    raw_reader = None
    drain = threading.Event()
    read_release = threading.Event()
    close_return = threading.Event()
    times = {}
    try:
        original.start()
        orig_child.close()
        endpoint = receive(orig_pipe, original)["endpoint"]
        g3.runner.submit_hint(
            hint(endpoint, "retained-g3", ["A", "B"]), request_id="retained-g3"
        )
        serve(g3, "retained-g3", ["A"], {"A"})
        original.kill()
        original.join(10)
        assert original.exitcode == -signal.SIGKILL
        backend = wait(lambda: guard._core and guard._core._g3, g3)
        serve(g3, "retained-g3", ["A", "B"], {"A", "B"})
        native = backend.agent
        native_close = native.close

        def observe_close(*args, **kwargs):
            times["close_started"] = time.monotonic_ns()
            drain.set()
            if barrier_kind == "close":
                assert read_release.wait(25), "close barrier timed out"
            result = native_close(*args, **kwargs)
            times["close_completed"] = time.monotonic_ns()
            close_return.set()
            return result

        monkeypatch.setattr(native, "close", observe_close)
        manager = guard._ssd_manager
        release = manager.release

        def observe_release(group, owner, token):
            if owner is guard:
                times["fence_release"] = time.monotonic_ns()
            return release(group, owner, token)

        monkeypatch.setattr(manager, "release", observe_release)

        if barrier_kind == "accepted_read":
            raw_name = "handback-cached-reader"
            raw_reader = Agent(
                {
                    "name": raw_name,
                    "load_timeout_ms": 3500,
                    "direct_io": False,
                    "direct_receive": False,
                }
            )
            raw_memory = ctypes.create_string_buffer(2 * BLOCK)
            addr = ctypes.addressof(raw_memory)
            raw_reader.register_memory([(addr, 2 * BLOCK, 0, None)])
            raw_reader.add_peer(backend.owner, {"transfer": native.info()["transfer"]})
            native.add_peer(raw_name, {"transfer": raw_reader.info()["transfer"]})
            wait(lambda: raw_reader.get_peers()[backend.owner]["state"] == "connected")
            free_slots = native.stats()["staging_free_slots"]
            (gate / "armed").touch()
            held = native_load(raw_reader, addr, backend.owner, "A")
            wait(lambda: (gate / "entered").is_file())
            assert native.stats()["staging_free_slots"] < free_slots

        times["replacement_start"] = time.monotonic_ns()
        successor.start()
        next_child.close()
        assert receive(next_pipe, successor) == endpoint
        assert drain.wait(10)
        wait(lambda: (tmp_path / "claim_pending").is_file())
        if barrier_kind == "accepted_read":
            wait(lambda: (gate / "stopped").is_file())
        g2.runner.submit_hint(
            hint(endpoint, "replacement-g2", ["D"]), request_id="replacement-g2"
        )
        times["g2_completion"] = serve(g2, "replacement-g2", ["D"], {"D"})["finish_ns"]
        assert probe_capability(endpoint, g3, "2" * 32) is None
        with manager._lock:
            assert manager._groups[0][1] is guard
        assert not close_return.is_set()
        assert not (tmp_path / "first_ssd_open").exists()
        assert not (tmp_path / "open_started").exists()
        assert not (tmp_path / "grant_confirmed").exists()
        if barrier_kind == "accepted_read":
            assert ctypes.string_at(addr, BLOCK) == SENTINEL
            stale = native_load(raw_reader, addr + BLOCK, backend.owner, "B")
            retire_failed_load(raw_reader, stale, addr + BLOCK)
            assert (gate / "entered").read_text().splitlines() == ["accepted"]

        times["barrier_release"] = time.monotonic_ns()
        read_release.set()
        (gate / "release").touch()
        assert close_return.wait(10)
        if barrier_kind == "accepted_read":
            retire_failed_load(raw_reader, held, addr)
            assert not (gate / "timed_out").exists()
            (gate / "armed").unlink()
        wait(lambda: (tmp_path / "published").is_file())
        for stage in (
            "grant_confirmed",
            "first_ssd_open",
            "open_started",
            "open_completed",
            "registered",
            "published",
        ):
            times[stage] = int((tmp_path / stage).read_text())
        assert (
            times["replacement_start"]
            <= times["g2_completion"]
            < times["barrier_release"]
            <= times["close_completed"]
            <= times["fence_release"]
            <= times["grant_confirmed"]
            <= times["first_ssd_open"]
            <= times["open_started"]
            <= times["open_completed"]
            <= times["registered"]
            <= times["published"]
        )
        assert probe_capability(endpoint, g3, "3" * 32)["owner"] != backend.owner
        times["retained_hint_completion"] = serve(
            g3, "retained-g3", ["A", "B"], {"A", "B"}
        )["finish_ns"]
        print(
            json.dumps(
                {"barrier": barrier_kind, "endpoint": endpoint, "times": times},
                sort_keys=True,
            )
        )
        next_pipe.send("close")
        successor.join(10)
        assert successor.exitcode == 0
    finally:
        read_release.set()
        (gate / "release").touch()
        for process in (original, successor):
            if process.pid is not None and process.is_alive():
                process.kill()
                process.join(10)
        for connection in (orig_pipe, orig_child, next_pipe, next_child):
            connection.close()
        if raw_reader is not None:
            raw_reader.close()
        g2.runner.close()
        g3.runner.close()
        service.shutdown()
        server.join(10)
        service.close()
        assert not server.is_alive()


def cached_requester(pipe, owner, endpoint, name):
    """Submit a native request using existing metadata and wait to be killed."""
    from nixl.ssd_pooling import Agent

    memory = ctypes.create_string_buffer(BLOCK)
    address = ctypes.addressof(memory)
    agent = Agent({"name": name, "direct_receive": False})
    try:
        agent.register_memory([(address, BLOCK, 0, None)])
        agent.add_peer(owner, endpoint)
        pipe.send(agent.info()["transfer"])
        assert pipe.recv() == "load"
        wait(lambda: agent.get_peers()[owner]["state"] == "connected")
        native_load(agent, address, owner, "A")
        assert not pipe.poll(40), "native requester was not killed"
    finally:
        agent.close()


def storage_descriptors(disk):
    targets = [os.path.realpath(fd) for fd in Path("/proc/self/fd").iterdir()]
    return {
        "assigned_disk": targets.count(str(disk)),
        "live_index": targets.count("/memfd:kvcr-ssd-index (deleted)"),
    }


def test_native_guard_handback_after_replacement_exit(
    tmp_path, monkeypatch, native_read_gate
):
    """Cycle a single Guard through real PID loss after grant and native open."""
    disk = tmp_path / "cycles.v2"
    formatted = Primary(
        disk, create=True, name="cycles-format", remote=False, capacity_blocks=8
    )
    formatted.runner.close()
    assignment = SSDAssignment(
        b"pool_0", NAMESPACE.encode(), bytes.fromhex(DIGEST), (device(disk),)
    )
    reader = Primary(
        tmp_path / "cycles-reader.v2", create=True, name="cycles-reader", remote=True
    )
    pools = tmp_path / "pools"
    pools.mkdir()
    service = _KVCRService(
        tmp_path / "guard.sock", pools, 1, (BLOCK,), DIGEST, journal_bytes=2 * BLOCK
    )
    guard = service._registry._guards[0]
    server = threading.Thread(target=service.serve_forever)
    server.start()
    context = mp.get_context("spawn")
    args = (str(disk), str(service.socket_path), free_port())
    processes = []
    release_barriers = []
    gate = native_read_gate

    def spawn(target, arguments):
        parent, child = context.Pipe()
        process = context.Process(target=target, args=(child, *arguments))
        processes.append((process, parent, child))
        process.start()
        child.close()
        return parent, process

    def kill(process):
        process.kill()
        process.join(10)
        assert process.exitcode == -signal.SIGKILL

    def guard_backend():
        return wait(lambda: guard._core and guard._core._g3, reader)

    try:
        pipe, original = spawn(claimant, (*args, "clean"))
        endpoint = receive(pipe, original)["endpoint"]
        reader.runner.submit_hint(
            hint(endpoint, "retained-cycles", ["A", "B", "D"]),
            request_id="retained-cycles",
        )
        serve(reader, "retained-cycles", ["A"], {"A"})
        kill(original)
        initial = guard_backend()
        serve(reader, "retained-cycles", ["A", "B"], {"A", "B"})
        fd_counts = []
        for cycle, stop_at in enumerate(
            ("grant_confirmed", "open_completed", None, None)
        ):
            old = guard_backend()
            native = old.agent
            close = native.close
            closing, release = threading.Event(), threading.Event()
            release_barriers.append(release)

            def delayed_close(close=close, closing=closing, release=release):
                closing.set()
                if gate is None:
                    assert release.wait(25), "cyclic handback barrier timed out"
                return close()

            monkeypatch.setattr(native, "close", delayed_close)
            if gate is not None:
                for marker in ("release", "entered", "stopped", "timed_out"):
                    (gate / marker).unlink(missing_ok=True)
                name = f"handback-dead-reader-{cycle}"
                dead_pipe, dead_peer = spawn(
                    cached_requester, (old.owner, old.endpoint, name)
                )
                native.add_peer(name, {"transfer": receive(dead_pipe, dead_peer)})
                (gate / "armed").touch()
                dead_pipe.send("load")
                wait(lambda: (gate / "entered").is_file(), reader)
                kill(dead_peer)

            directory = tmp_path / f"cycle-{cycle}"
            directory.mkdir()
            pipe, successor = spawn(
                replacement, (*args, directory, assignment, stop_at)
            )
            assert receive(pipe, successor) == endpoint
            assert closing.wait(10)
            if gate is not None:
                wait(lambda: (gate / "stopped").is_file(), reader)
            manager = guard._ssd_manager
            with manager._lock:
                assert manager._groups[0][1] is guard
            assert not (directory / "grant_confirmed").exists()
            pipe.send("verify-local-g2")
            assert receive(pipe, successor) == "local G2 verified"
            release.set()
            if gate is not None:
                (gate / "release").touch()
            wait(lambda: (directory / (stop_at or "published")).is_file(), reader)
            if gate is not None:
                assert not (gate / "timed_out").exists()
            fd_counts.append(
                wait(
                    lambda: (
                        counts
                        if (counts := storage_descriptors(disk))
                        == {"assigned_disk": 0, "live_index": 1}
                        else None
                    ),
                    reader,
                )
            )
            if stop_at:
                assert not (directory / "published").exists()
                assert not (directory / "registered").exists()
                if stop_at == "grant_confirmed":
                    assert not (directory / "first_ssd_open").exists()
                kill(successor)
            else:
                probe = probe_capability(endpoint, reader, f"{cycle + 4:032x}")
                assert probe["owner"] not in {old.owner, initial.owner}
                serve(reader, "retained-cycles", ["A", "B"], {"A", "B"})
                if cycle == 3:
                    pipe.send("close")
                    successor.join(10)
                    assert successor.exitcode == 0
                    break
                kill(successor)
            assert guard_backend() is not old
        print(
            json.dumps(
                {
                    "parent_ssd_fds_after_handback": fd_counts,
                    "cycles": len(fd_counts),
                    "dead_requester_barrier": gate is not None,
                }
            )
        )
    finally:
        if gate is not None:
            (gate / "release").touch()
        for barrier in release_barriers:
            barrier.set()
        for process, parent, child in processes:
            if process.pid is not None and process.is_alive():
                process.kill()
                process.join(10)
            if process.pid is not None:
                process.close()
            parent.close()
            child.close()
        reader.runner.close()
        service.shutdown()
        server.join(10)
        service.close()
        assert not server.is_alive()
