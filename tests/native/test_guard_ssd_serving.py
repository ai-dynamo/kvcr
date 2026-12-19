# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Matched 1 MiB peer-serving workload after shared Guard promotion.

Set KVCR_BASELINE_OUTPUT to preserve separate clean and dirty JSON records.
The dirty case deliberately marks the live region uncommitted after claimant
exit; both cases checkpoint the same seeded disk inventory before the kill.
"""

import json
import multiprocessing as mp
import os
import resource
import signal
import threading
import time
from pathlib import Path

import pytest
from test_disk_recovery_baseline import authority, receive
from test_guard_ssd_grant import device
from test_guard_ssd_promotion import COMMIT_OFFSET, DIGEST, observe_guard_agent
from test_ssd_pooling_migration import (
    G3,
    MISS,
    NAMESPACE,
    Primary,
    deposit,
    free_port,
    wait,
)

from kvcr.config import KVCRGuardConfig
from kvcr.guard_ssd import SSDAssignment
from kvcr.service.server import _KVCRService
from kvcr.types import BlockKey

pytestmark = pytest.mark.skipif(
    os.environ.get("KVCR_RUN_SSD_POOLING_NATIVE") != "1",
    reason="requires the live-index NIXL SSD Pooling build",
)
SIZE = 1 << 20


def seed_guard(pipe, path, socket_path, port, scenario):
    disk = Path(path)
    assignment = SSDAssignment(
        b"pool_0", NAMESPACE.encode(), bytes.fromhex(DIGEST), (device(disk),)
    )
    owner = Primary(
        disk,
        create=False,
        name="large-guard-source",
        remote=True,
        capacity_blocks=16,
        block=SIZE,
        control_port=port,
        guard_config=KVCRGuardConfig(
            socket_path,
            0,
            DIGEST,
            ssd_mode="disk" if scenario == "disk" else "shared",
            ssd_assignment=assignment,
        ),
        agent_settings={"log_level": "info", "log_target": "stderr"},
    )
    try:
        wait(lambda: owner.runner._core._g3 is not None, owner)
        header = authority(disk)
        units = int.from_bytes(header[88:96], "little")
        assert 8 <= units <= 64
        keys = [BlockKey(i.to_bytes(8, "big")) for i in range(201, 201 + units + 2)]
        for i, key in enumerate(keys):
            deposit(owner, key, bytes([i + 1]) * SIZE)
        for key in keys[-9:-1]:
            wait(lambda: owner.saw(key), owner)
        wait(lambda: any(owner.saw(key, removed=True) for key in keys[:-9]), owner)
        sampled = keys[-9:-1]
        assert owner.runner.query(sampled) == [G3] * 8
        g3 = owner.runner._core._g3
        resident = sum(g3.local_contains(key) is True for key in keys)
        g3.agent.checkpoint()
        pipe.send(
            {
                "pid": os.getpid(),
                "endpoint": owner.control.endpoint,
                "owner": g3.owner,
                "keys": [key.hex() for key in sampled],
                "seed_deposits": len(keys),
                "data_units": units,
                "resident_objects": resident,
                "removed_keys": [
                    key.hex() for key in keys if owner.saw(key, removed=True)
                ],
                "rss_max_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        )
        while True:
            owner.runner.poll_completed()
            time.sleep(0.001)
    finally:
        owner.runner.close()


@pytest.mark.parametrize("scenario", ["disk", "clean", "dirty"])
def test_guard_large_concurrent_serving(tmp_path, monkeypatch, scenario):
    from nixl.ssd_pooling import Agent

    size = SIZE
    disk = tmp_path / "large-source.v2"
    formatted = Primary(
        disk,
        create=True,
        name="large-format",
        remote=False,
        capacity_blocks=16,
        block=SIZE,
    )
    formatted.runner.close()
    pools = tmp_path / "pools"
    pools.mkdir()
    service = _KVCRService(
        tmp_path / "guard.sock", pools, 1, (SIZE,), DIGEST, journal_bytes=2 * SIZE
    )
    server = threading.Thread(target=service.serve_forever)
    server_started = False
    guard = service._registry._guards[0]
    calls = {"stores": 0, "deletes": 0}
    original_store, original_delete = Agent.batch_store, Agent.batch_delete
    observe_guard_agent(monkeypatch, calls)
    stages = []
    original_stage = guard._log_promotion_stage

    def stage(name):
        stages.append({"stage": name, "monotonic_ns": time.monotonic_ns()})
        original_stage(name)

    monkeypatch.setattr(guard, "_log_promotion_stage", stage)
    original_take = guard.take_ssd
    region = {}

    def take(*args, **kwargs):
        token, fd, descriptor = original_take(*args, **kwargs)
        try:
            region["reserved_bytes"] = descriptor["length"]
            if scenario != "disk":
                region["mapped_bytes"] = descriptor["length"]
                word = int.from_bytes(os.pread(fd, 8, COMMIT_OFFSET), "little")
                assert word > 0 and word & 1 == 0
                region["commit_before"] = word
                if scenario == "dirty":
                    assert (
                        os.pwrite(fd, (word | 1).to_bytes(8, "little"), COMMIT_OFFSET)
                        == 8
                    )
            return token, fd, descriptor
        except BaseException:
            os.close(fd)
            guard.release_ssd(args[0], token)
            raise

    monkeypatch.setattr(guard, "take_ssd", take)
    context = mp.get_context("spawn")
    control, child = context.Pipe()
    source_process = context.Process(
        target=seed_guard,
        args=(child, str(disk), str(service.socket_path), free_port(), scenario),
    )
    reader = None
    try:
        server.start()
        server_started = True
        source_process.start()
        child.close()
        ready = receive(control, source_process)
        assert ready["pid"] == source_process.pid
        cutoff = authority(disk)
        killed_ns = time.monotonic_ns()
        source_process.kill()
        source_process.join(30)
        assert source_process.exitcode == -signal.SIGKILL
        wait(lambda: guard._core is not None and guard._core._g3 is not None)
        ready["claimant_owner"] = ready["owner"]
        ready["owner"] = guard._core._g3.owner
        assert ready["owner"] != ready["claimant_owner"]
        ready["sigkill_ns"] = killed_ns
        ready["g2_readiness_ns"] = next(
            item["monotonic_ns"] - killed_ns
            for item in stages
            if item["stage"] == "serving"
        )
        ready["promotion_ns"] = time.monotonic_ns() - killed_ns
        assert authority(disk) == cutoff
        if scenario != "disk":
            assert region["commit_before"] > 0
            if scenario == "clean":
                assert calls["commit_after_open"] == region["commit_before"]
            else:
                # Rebuild publishes generation 1, encoded as the clean word 2.
                assert calls["commit_after_open"] == 2
        assert calls["stores"] == calls["deletes"] == 0
        assert calls["replay_existing_keys"] is False
        assert calls["shared_region"] == (scenario != "disk")
        native = dict(calls)
        guard_agent = guard._core._g3.agent
        post_read_calls = {"stores": 0, "deletes": 0}

        def observed_store(agent, *args, **kwargs):
            if agent is guard_agent:
                post_read_calls["stores"] += 1
            return original_store(agent, *args, **kwargs)

        def observed_delete(agent, *args, **kwargs):
            if agent is guard_agent:
                post_read_calls["deletes"] += 1
            return original_delete(agent, *args, **kwargs)

        monkeypatch.setattr(Agent, "batch_store", observed_store)
        monkeypatch.setattr(Agent, "batch_delete", observed_delete)
        keys = [BlockKey(bytes.fromhex(key)) for key in ready["keys"]]
        reader = Primary(
            tmp_path / "large-reader.v2",
            create=True,
            name="large-reader",
            remote=True,
            capacity_blocks=16,
            block=size,
        )
        assert reader.runner.query(keys) == [MISS] * len(keys)
        owners = []
        agent = reader.runner._core._g3.agent
        original = agent.get_results

        def observed(handle):
            result = original(handle)
            owners.extend(
                (key.decode(), item.get("status"), item.get("owner"))
                for (_, key), item in result["objects"]
                if item.get("owner")
            )
            return result

        agent.get_results = observed
        samples = []
        sentinel = bytes([0xA5]) * size
        for batch in range(27):
            selected = keys[(batch % 2) * 4 : (batch % 2 + 1) * 4]
            owners.clear()
            handles = {}
            for slot in range(4):
                reader.write(slot, sentinel)
            batch_start = time.monotonic_ns()
            for slot, key in enumerate(selected):
                request = f"large-{batch}-{slot}"
                reader.runner.submit_hint(
                    {
                        "protocol_version": "0.1",
                        "message_id": request,
                        "actions": [
                            {
                                "action_id": "read",
                                "action_type": "kv.fetch",
                                "action_version": "1.0",
                                "payload": {
                                    "source_control_endpoint": ready["endpoint"],
                                    "block_hashes": [int.from_bytes(key, "big")],
                                },
                            }
                        ],
                    },
                    request_id=request,
                )
                started = time.monotonic_ns()
                handle = reader.runner.deliver(
                    {key: [reader.ref(slot)]}, request_id=request
                )
                handles[handle] = (slot, key, started)
            batch_samples = []
            completed_slots = []
            deadline = time.monotonic() + 30
            while handles and time.monotonic() < deadline:
                completed = list(reader.runner.poll_completed())
                ended = time.monotonic_ns()
                for handle, results in completed:
                    slot, key, started = handles.pop(handle)
                    assert results[key].success
                    completed_slots.append((slot, key))
                    batch_samples.append(
                        {"key": key.hex(), "latency_ns": ended - started}
                    )
                if handles:
                    time.sleep(0.001)
            assert not handles, handles
            batch_end = ended
            if batch == 0:
                ready["first_batch_finish_ns"] = batch_end - killed_ns
            for slot, key in completed_slots:
                assert (
                    reader.read(slot)
                    == bytes([int.from_bytes(key, "big") - 200]) * size
                )
                reader.runner.discard_hint(f"large-{batch}-{slot}")
            assert {(key, status, owner) for key, status, owner in owners} == {
                (key.hex(), "SUCCESS", ready["owner"]) for key in selected
            }, owners
            assert reader.runner.query(selected) == [MISS] * 4
            samples.append(
                {
                    "batch": batch,
                    "warmup": batch < 2,
                    "batch_ns": batch_end - batch_start,
                    "bytes": 4 * size,
                    "operations": batch_samples,
                }
            )
        assert post_read_calls == {"stores": 0, "deletes": 0}
        result = {
            "scenario": scenario,
            "source": ready,
            "stages": stages,
            "native": native,
            "post_read_calls": post_read_calls,
            "region": region,
            "reader_pid": os.getpid(),
            "service_reader_rss_max_kib": resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss,
            "manifest": {
                "object_bytes": SIZE,
                "concurrency": 4,
                "warmup_batches": 2,
                "measured_batches": 25,
                "ssd_resident_objects": 8,
                "configured_capacity_blocks_plus_metadata": 16,
                "actual_data_units": ready["data_units"],
                "resident_objects": ready["resident_objects"],
                "seed_deposits": ready["seed_deposits"],
                "seed_removals": ready["removed_keys"],
                "g2_slots": 1,
                "eviction_pressure": (
                    "observed native LRU removal during seed; no writes or eviction"
                    " during reads"
                ),
                "timing": (
                    "batch: hints through observed completion; operation: deliver"
                    " through observed completion; verification excluded"
                ),
                "shared_attachment": scenario != "disk",
            },
            "samples": samples,
        }
        if output := os.environ.get("KVCR_BASELINE_OUTPUT"):
            Path(output + ".shared-" + scenario + ".large.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
        print(json.dumps(result, sort_keys=True))
    finally:
        if source_process.pid is not None and source_process.is_alive():
            source_process.kill()
            source_process.join(30)
        child.close()
        control.close()
        try:
            if reader is not None:
                reader.runner.close()
        finally:
            if server_started:
                service.shutdown()
                server.join(30)
            service.close()
            if server_started:
                assert not server.is_alive()
