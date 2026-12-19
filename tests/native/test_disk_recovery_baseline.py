# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disk-only KVCR recovery and bounded peer-serving baseline.

Run on the designated host with KVCR_RUN_SSD_POOLING_NATIVE=1. Set
KVCR_BASELINE_OUTPUT to retain the JSON records outside the disposable fixture.
"""

import hashlib
import json
import multiprocessing as mp
import os
import resource
import signal
import time
from pathlib import Path

import pytest
from test_ssd_pooling_migration import (
    BLOCK,
    G3,
    MISS,
    SENTINEL,
    Primary,
    complete,
    deposit,
    wait,
)

from kvcr.types import BlockKey, CacheTier, QueryStatus

pytestmark = pytest.mark.skipif(
    os.environ.get("KVCR_RUN_SSD_POOLING_NATIVE") != "1",
    reason="requires matching SSD Pooling build",
)
KEYS = {
    name: BlockKey(value.to_bytes(8, "big"))
    for name, value in {
        "A": 101,
        "B": 102,
        "D": 103,
        "overlap": 104,
        "absent": 105,
    }.items()
}
PAYLOADS = {
    name: bytes([value]) * BLOCK
    for name, value in {"A": 0x11, "B": 0x22, "D": 0x33, "overlap": 0x44}.items()
}


def authority(path):
    with path.open("rb") as image:
        return image.read(3 * BLOCK)


def source(pipe, path, mode, control_port):
    """Own the KVCR and serve control requests while the other process reads."""
    path = Path(path)
    started = time.monotonic_ns()
    owner = Primary(
        path,
        create=mode == "seed",
        name="baseline-source",
        remote=True,
        capacity_blocks=8,
        g2_slots=2,
        control_port=control_port,
    )
    startup_ns = time.monotonic_ns() - started
    try:
        if mode == "seed":
            deposit(owner, KEYS["A"], PAYLOADS["A"])
            deposit(owner, KEYS["B"], PAYLOADS["B"])
            deposit(owner, KEYS["overlap"], PAYLOADS["overlap"])
            wait(lambda: owner.saw(KEYS["A"]), owner)
            assert owner.runner.query([KEYS["A"]]) == [G3]
            assert owner.runner._core._g3.local_contains(KEYS["B"]) is False
            owner.runner._core._g3.agent.checkpoint()
            pipe.send(
                {
                    "event": "checkpoint",
                    "pid": os.getpid(),
                    "endpoint": owner.control.endpoint,
                    "owner": owner.runner._core._g3.owner,
                }
            )
            assert pipe.recv() == "continue"
            filler = BlockKey((106).to_bytes(8, "big"))
            deposit(owner, filler, bytes([85]) * BLOCK)
            wait(lambda: owner.saw(KEYS["B"]), owner)
            deposit(owner, KEYS["D"], PAYLOADS["D"])
            wait(lambda: owner.saw(KEYS["overlap"]), owner)
            fetched = complete(owner, owner.runner.fetch([KEYS["overlap"]]))[
                KEYS["overlap"]
            ]
            assert fetched.success and fetched.release_handle is not None
            assert owner.runner.release([fetched.release_handle]) == [
                (fetched.release_handle, True)
            ]
            statuses = owner.runner.query(list(KEYS.values()))
            assert statuses == [
                G3,
                G3,
                (QueryStatus.HIT, CacheTier.LOCAL_G2),
                (QueryStatus.HIT, CacheTier.LOCAL_G2),
                MISS,
            ], statuses
            assert owner.runner._core._g3.local_contains(KEYS["overlap"]) is True
            assert owner.runner._core._g3.local_contains(KEYS["D"]) is False
            for slot, name in enumerate(("D", "overlap")):
                owner.write(slot, SENTINEL)
                result = complete(
                    owner, owner.runner.deliver({KEYS[name]: [owner.ref(slot)]})
                )
                assert result[KEYS[name]].success and owner.read(slot) == PAYLOADS[name]
            pipe.send({"event": "seeded", "statuses": [str(x) for x in statuses]})
        else:
            pipe.send(
                {
                    "event": "ready",
                    "pid": os.getpid(),
                    "endpoint": owner.control.endpoint,
                    "startup_ns": startup_ns,
                    "owner": owner.runner._core._g3.owner,
                    "events": len(owner.events),
                    "records": len(owner.runner._core._block_record_map),
                    "rss_max_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "statuses": [
                        str(x) for x in owner.runner.query(list(KEYS.values()))
                    ],
                }
            )
        while True:
            owner.runner.poll_completed()
            if pipe.poll(0.001):
                command = pipe.recv()
                if command == "close":
                    break
                if command == "events":
                    pipe.send(
                        {
                            "events": len(owner.events),
                            "records": len(owner.runner._core._block_record_map),
                            "rss_max_kib": resource.getrusage(
                                resource.RUSAGE_SELF
                            ).ru_maxrss,
                            "framework_pin_requests": [
                                [key.hex() for key in keys]
                                for keys in owner.pinning.requests
                            ],
                        }
                    )
    finally:
        owner.runner.close()


def receive(pipe, process, timeout=60):
    if not pipe.poll(timeout):
        raise AssertionError(
            f"source {process.pid} did not respond; exit={process.exitcode}"
        )
    return pipe.recv()


def spawn(path, mode, control_port=None):
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(
        target=source, args=(child, str(path), mode, control_port)
    )
    process.start()
    child.close()
    return process, parent


def stop(process, pipe, *, crash=False):
    if process.is_alive():
        if crash:
            process.kill()
        else:
            pipe.send("close")
        process.join(30)
    if process.is_alive():
        process.kill()
        process.join()
        raise AssertionError("source failed to stop")
    assert process.exitcode == (-signal.SIGKILL if crash else 0), process.exitcode
    pipe.close()


def hint(endpoint, request, names):
    return {
        "protocol_version": "0.1",
        "message_id": request,
        "actions": [
            {
                "action_id": "read",
                "action_type": "kv.fetch",
                "action_version": "1.0",
                "payload": {
                    "source_control_endpoint": endpoint,
                    "block_hashes": [int.from_bytes(KEYS[n], "big") for n in names],
                },
            }
        ],
    }


def test_disk_reopen_and_peer_baseline(tmp_path):
    records = {
        "manifest": {
            "block_bytes": BLOCK,
            "keys": {n: k.hex() for n, k in KEYS.items()},
            "payload_sha256": {
                n: hashlib.sha256(p).hexdigest() for n, p in PAYLOADS.items()
            },
            "capacity_blocks": 8,
            "g2_slots": 2,
            "concurrency": 1,
            "warmup": 2,
            "trials": 12,
            "snapshot_interval_ms": 3600000,
            "shared_attachment": False,
        },
        "cases": {},
    }
    for scenario in ("clean", "crash"):
        disk = tmp_path / f"{scenario}.v2"
        seed, control = spawn(disk, "seed")
        try:
            seed_ready = receive(control, seed)
            assert seed_ready["event"] == "checkpoint"
            cutoff = authority(disk)
            assert cutoff[:8] == b"NIXLG3F2" and b"G3AUTH02" in (
                cutoff[BLOCK : BLOCK + 8],
                cutoff[2 * BLOCK : 2 * BLOCK + 8],
            )
            control.send("continue")
            seeded = receive(control, seed)
            assert seeded["event"] == "seeded"
            assert authority(disk) == cutoff
            stat = disk.stat()
            stop(seed, control, crash=scenario == "crash")
            if scenario == "crash":
                assert authority(disk) == cutoff
        finally:
            if seed.is_alive():
                seed.kill()
                seed.join()
        restart_started_ns = time.monotonic_ns()
        reopened, control = spawn(
            disk, "reopen", int(seed_ready["endpoint"].rsplit(":", 1)[1])
        )
        reader = None
        try:
            ready = receive(control, reopened)
            assert (
                ready["pid"] != os.getpid()
                and ready["events"] == 0
                and ready["records"] == 0
            )
            assert ready["statuses"] == [
                str(x)
                for x in (
                    [G3, G3, MISS, G3, MISS]
                    if scenario == "clean"
                    else [G3, MISS, MISS, MISS, MISS]
                )
            ]
            if scenario == "crash":
                assert authority(disk) == cutoff
            reader = Primary(
                tmp_path / f"reader-{scenario}.v2",
                create=True,
                name=f"baseline-reader-{scenario}",
                remote=True,
                capacity_blocks=8,
            )
            deposit(reader, KEYS["overlap"], bytes([0x77]) * BLOCK)
            assert reader.runner.query([KEYS["A"], KEYS["B"]]) == [MISS, MISS]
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
            names = ["A", "B", "D", "absent"]
            for index in range(14):
                request = f"{scenario}-{index}"
                owners.clear()
                for slot in range(4):
                    reader.write(slot, SENTINEL)
                started = time.monotonic_ns()
                reader.runner.submit_hint(
                    hint(ready["endpoint"], request, names), request_id=request
                )
                submitted = time.monotonic_ns()
                handle = reader.runner.deliver(
                    {KEYS[n]: [reader.ref(i)] for i, n in enumerate(names)},
                    request_id=request,
                )
                result = complete(reader, handle)
                completed_ns = time.monotonic_ns()
                elapsed = completed_ns - started
                if index == 0:
                    first_batch_complete_ns = completed_ns
                for i, name in enumerate(names):
                    hit = name == "A" or (name == "B" and scenario == "clean")
                    assert result[KEYS[name]].success == hit, (scenario, name, result)
                    assert reader.read(i) == (PAYLOADS[name] if hit else SENTINEL)
                assert {(key, status, owner) for key, status, owner in owners} == {
                    (KEYS[n].hex(), "SUCCESS", ready["owner"])
                    for n in (["A", "B"] if scenario == "clean" else ["A"])
                }, owners
                assert reader.runner.query([KEYS["A"], KEYS["B"]]) == [MISS, MISS]
                samples.append(
                    {
                        "iteration": index,
                        "warmup": index < 2,
                        "hint_ns": submitted - started,
                        "total_ns": elapsed,
                        "successful_bytes": BLOCK * (2 if scenario == "clean" else 1),
                    }
                )
            # An overlapping reader-local key is served locally despite the hint.
            reader.write(1, SENTINEL)
            reader.runner.submit_hint(
                hint(ready["endpoint"], "overlap", ["overlap"]), request_id="overlap"
            )
            overlap = complete(
                reader,
                reader.runner.deliver(
                    {KEYS["overlap"]: [reader.ref(1)]}, request_id="overlap"
                ),
            )
            assert (
                overlap[KEYS["overlap"]].success
                and reader.read(1) == bytes([0x77]) * BLOCK
            )
            control.send("events")
            after = receive(control, reopened)
            assert after["events"] == 0 and after["records"] == 0
            assert (disk.stat().st_ino, disk.stat().st_size) == (
                stat.st_ino,
                stat.st_size,
            )
            records["cases"][scenario] = {
                "seed": seeded,
                "seed_ready": seed_ready,
                "source": ready,
                "after": after,
                "authority_sha256_at_checkpoint": hashlib.sha256(cutoff).hexdigest(),
                "owner_observed": ready["owner"],
                "restart_started_ns": restart_started_ns,
                "first_batch_complete_ns": first_batch_complete_ns,
                "restart_timing_boundary": (
                    "spawn replacement through first batch completion, "
                    "including reader initialization"
                ),
                "reader_pid": os.getpid(),
                "reader_rss_max_kib": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
                "samples": samples,
            }
        finally:
            if reader is not None:
                reader.runner.close()
            stop(reopened, control)
    output = os.environ.get("KVCR_BASELINE_OUTPUT")
    if output:
        Path(output).write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    print(json.dumps(records, sort_keys=True))


def large_source(pipe, path):
    size = 1 << 20
    owner = Primary(
        Path(path),
        create=True,
        name="large-source",
        remote=True,
        capacity_blocks=16,
        block=size,
    )
    try:
        with Path(path).open("rb") as image:
            header = image.read(4096)
        units = int.from_bytes(header[88:96], "little")
        assert 8 <= units <= 64, units
        keys = [BlockKey(i.to_bytes(8, "big")) for i in range(201, 201 + units + 2)]
        for i, key in enumerate(keys):
            deposit(owner, key, bytes([i + 1]) * size)
        for key in keys[-9:-1]:
            wait(lambda: owner.saw(key), owner)
        wait(lambda: any(owner.saw(key, removed=True) for key in keys[:-9]), owner)
        removed = [key.hex() for key in keys if owner.saw(key, removed=True)]
        sampled = keys[-9:-1]
        resident = sum(
            owner.runner._core._g3.local_contains(key) is True for key in keys
        )
        assert owner.runner.query(sampled) == [G3] * 8
    finally:
        owner.runner.close()
    started = time.monotonic_ns()
    owner = Primary(
        Path(path),
        create=False,
        name="large-source",
        remote=True,
        capacity_blocks=16,
        block=size,
    )
    try:
        assert owner.runner.query(sampled) == [G3] * 8
        pipe.send(
            {
                "pid": os.getpid(),
                "endpoint": owner.control.endpoint,
                "owner": owner.runner._core._g3.owner,
                "startup_ns": time.monotonic_ns() - started,
                "startup_events": len(owner.events),
                "rss_max_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "keys": [key.hex() for key in sampled],
                "seed_deposits": len(keys),
                "removed_keys": removed,
                "data_units": units,
                "resident_objects": resident,
            }
        )
        while True:
            owner.runner.poll_completed()
            if pipe.poll(0.001):
                command = pipe.recv()
                if command == "close":
                    break
                if command == "metrics":
                    pipe.send(
                        {
                            "rss_max_kib": resource.getrusage(
                                resource.RUSAGE_SELF
                            ).ru_maxrss,
                            "framework_pin_requests": [
                                [key.hex() for key in keys]
                                for keys in owner.pinning.requests
                            ],
                        }
                    )
    finally:
        owner.runner.close()


def test_large_concurrent_disk_serving(tmp_path):
    size = 1 << 20
    context = mp.get_context("spawn")
    control, child = context.Pipe()
    source_process = context.Process(
        target=large_source, args=(child, str(tmp_path / "large-source.v2"))
    )
    source_process.start()
    child.close()
    reader = None
    try:
        ready = receive(control, source_process)
        assert ready["startup_events"] == 0 and ready["pid"] != os.getpid()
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
        control.send("metrics")
        source_after = receive(control, source_process)
        header = authority(tmp_path / "large-source.v2")
        data_units = int.from_bytes(header[88:96], "little")
        region_bytes = int.from_bytes(header[96:104], "little")
        data_offset = int.from_bytes(header[104:112], "little")
        result = {
            "reader_pid": os.getpid(),
            "reader_rss_max_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "source_after": source_after,
            "manifest": {
                "object_bytes": size,
                "concurrency": 4,
                "warmup_batches": 2,
                "measured_batches": 25,
                "ssd_resident_objects": 8,
                "configured_capacity_blocks_plus_metadata": 16,
                "actual_data_units": data_units,
                "snapshot_region_bytes": region_bytes,
                "data_offset": data_offset,
                "sampled_fraction_of_data_units": 8 / data_units,
                "resident_objects": ready["resident_objects"],
                "resident_fraction_of_data_units": ready["resident_objects"]
                / data_units,
                "seed_removals": ready["removed_keys"],
                "g2_slots": 1,
                "seed_deposits": ready["seed_deposits"],
                "eviction_pressure": (
                    "observed native LRU removal during seed; "
                    "no writes or eviction during reads"
                ),
                "timing": (
                    "batch: hints through observed completion; operation: deliver "
                    "through observed completion; verification excluded"
                ),
                "shared_attachment": False,
            },
            "source": ready,
            "samples": samples,
        }
        output = os.environ.get("KVCR_BASELINE_OUTPUT")
        if output:
            Path(output + ".large.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )
        print(json.dumps(result, sort_keys=True))
    finally:
        if reader is not None:
            reader.runner.close()
        stop(source_process, control)
