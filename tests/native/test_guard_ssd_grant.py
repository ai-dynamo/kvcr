# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Verify that a Guard-delivered memfd is usable by the public native Agent."""

import ctypes
import hashlib
import json
import os
import struct
import threading
import time
from pathlib import Path

import pytest
from test_ssd_pooling_migration import BLOCK, free_port

from kvcr.guard_ssd import SSDAssignment, SSDDevice
from kvcr.service.protocol import KVCRClient
from kvcr.service.server import _KVCRService

pytestmark = pytest.mark.skipif(
    os.environ.get("KVCR_RUN_SSD_POOLING_NATIVE") != "1",
    reason="requires the live-index NIXL SSD Pooling build",
)

NAMESPACE = b"kvcr.service.guard.grant"
COMPATIBILITY = hashlib.sha256(b"native-guard-grant-fixture").digest()
KEY = b"guarded-index-key"
LIVE_MAGIC = b"G3LIVE01"


def device(path: Path) -> SSDDevice:
    with path.open("rb") as stream:
        header = stream.read(BLOCK)
        stat = os.fstat(stream.fileno())
    assert header[:8] == b"NIXLG3F2"
    capacity, unit, minimum = struct.unpack_from("<QQQ", header, 40)
    (max_key,) = struct.unpack_from("<I", header, 72)
    units, snapshot, offset = struct.unpack_from("<QQQ", header, 88)
    return SSDDevice(
        struct.pack("<8sB7xQQ", b"G3DVID01", 1, stat.st_dev, stat.st_ino),
        header[16:32],
        capacity,
        unit,
        minimum,
        max_key,
        units,
        offset,
        snapshot,
    )


def completed(agent, handle) -> None:
    deadline = time.monotonic() + 10
    while agent.poll(handle) == "IN_PROG":
        assert time.monotonic() < deadline, "native batch did not finish"
        time.sleep(0.001)
    try:
        assert agent.get_results(handle)["status"] == "SUCCESS"
    finally:
        agent.release(handle)


def test_guard_grant_opens_and_reattaches_live_index(tmp_path: Path) -> None:
    from nixl.ssd_pooling import Agent, live_index_region_bytes

    disk = tmp_path / "native-guard.v2"
    config = {
        "name": "native-guard-grant",
        "direct_io": False,
        "staging_slot_bytes": 2 * BLOCK,
        "disk_snapshot_interval_ms": 3_600_000,
        "disks": [
            {
                "path": str(disk),
                "create": True,
                "capacity_bytes": 1 << 20,
                "unit_bytes": BLOCK,
            }
        ],
    }
    Agent(config).close()
    config["disks"][0]["create"] = False
    config["require_existing_v2"] = True
    geometry = device(disk)
    assignment = SSDAssignment(b"pool_0", NAMESPACE, COMPATIBILITY, (geometry,))
    expected_region_bytes = live_index_region_bytes([geometry.data_units])

    pool_dir = tmp_path / "pools"
    pool_dir.mkdir()
    service = _KVCRService(
        tmp_path / "guard.sock",
        pool_dir,
        1,
        (BLOCK,),
        COMPATIBILITY.hex(),
        journal_bytes=2 * BLOCK,
    )
    server = threading.Thread(target=service.serve_forever)
    server.start()
    client = KVCRClient(service.socket_path)
    bind = ("127.0.0.1", free_port())
    samples = []
    inode = None
    last_commit = None
    payload = bytes(range(256)) * (BLOCK // 256)
    try:
        for generation in range(1, 5):
            started = time.monotonic_ns()
            hold = client.claim(
                0, [("", BLOCK)], COMPATIBILITY.hex(), bind, shared_ssd=True
            )
            g2_granted = time.monotonic_ns()
            try:
                token, fd, descriptor = hold.claim_ssd(assignment)
                g3_granted = time.monotonic_ns()
                agent = None
                try:
                    assert fd == descriptor["fd"]
                    assert not os.get_inheritable(fd)
                    stat = os.fstat(fd)
                    assert stat.st_size == descriptor["length"] == expected_region_bytes
                    assert stat.st_ino == inode or inode is None
                    inode = stat.st_ino

                    before_open = int.from_bytes(os.pread(fd, 8, 16), "little")
                    agent = Agent(config, index_region=descriptor)
                    opened = time.monotonic_ns()
                    after_open = int.from_bytes(os.pread(fd, 8, 16), "little")
                    assert os.pread(fd, 8, 0) == LIVE_MAGIC
                    if last_commit is None:
                        assert before_open == 0 and after_open > 0
                    else:
                        assert before_open == after_open == last_commit
                    buffer = ctypes.create_string_buffer(BLOCK)
                    address = ctypes.addressof(buffer)
                    agent.register_memory([(address, BLOCK, 0)])
                    registered = time.monotonic_ns()
                    item = {
                        "namespace": NAMESPACE.decode(),
                        "key": KEY,
                        "buffer": (address, BLOCK, 0),
                    }
                    if generation == 1:
                        buffer.raw = payload
                        completed(agent, agent.batch_store([item]))
                        agent.checkpoint()
                    assert agent.local_contains(NAMESPACE.decode(), KEY) is True
                    assert agent.local_contains(NAMESPACE.decode(), b"missing") is False
                    buffer.raw = b"\xa5" * BLOCK
                    completed(agent, agent.batch_load([item]))
                    assert buffer.raw == payload
                finally:
                    if agent is not None:
                        agent.close()
                    last_commit = int.from_bytes(os.pread(fd, 8, 16), "little")
                    os.close(fd)
                    hold.release_ssd(token)
                assert last_commit > 0 and last_commit & 1 == 0
            finally:
                hold.release()
            samples.append(
                {
                    "generation": generation,
                    "data_units": geometry.data_units,
                    "region_bytes": expected_region_bytes,
                    "region_inode": inode,
                    "commit_before_open": before_open,
                    "commit_after_open": after_open,
                    "commit_after_close": last_commit,
                    "g2_claim_ns": g2_granted - started,
                    "g3_claim_ns": g3_granted - g2_granted,
                    "agent_open_ns": opened - g3_granted,
                    "registration_ns": registered - opened,
                }
            )
    finally:
        service.shutdown()
        server.join(timeout=10)
        service.close()
    assert not server.is_alive()
    if output := os.environ.get("KVCR_GUARD_SSD_GRANT_SAMPLES"):
        Path(output).write_text(json.dumps(samples, indent=2) + "\n")
