# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise and time SSD recovery after a production claimant dies.

Run with KVCR_RUN_SSD_POOLING_NATIVE=1 and the Plan 04 wheel. Set
KVCR_GUARD_PROMOTION_SAMPLES to append one JSON row per recovery scenario.
"""

import hashlib
import json
import multiprocessing as mp
import os
import signal
import threading
import time
from pathlib import Path

import pytest
from test_disk_recovery_baseline import KEYS, PAYLOADS, authority, hint, receive
from test_ssd_pooling_migration import (
    BLOCK,
    G3,
    MISS,
    SENTINEL,
    Primary,
    complete,
    deposit,
    free_port,
    wait,
)

from kvcr.config import KVCRGuardConfig
from kvcr.service.protocol import KVCRPoolHold
from kvcr.service.server import _KVCRService
from kvcr.types import BlockKey, CacheTier, QueryStatus

pytestmark = pytest.mark.skipif(
    os.environ.get("KVCR_RUN_SSD_POOLING_NATIVE") != "1",
    reason="requires the live-index NIXL SSD Pooling build",
)

DIGEST = hashlib.sha256(b"native SSD promotion").hexdigest()
COMMIT_OFFSET = 16


def guarded_primary(
    disk, socket_path, port, scenario, *, assignment=None, compatibility_digest=DIGEST
):
    path = Path(disk)
    return Primary(
        path,
        create=False,
        name=f"promotion-primary-{scenario}",
        remote=True,
        capacity_blocks=8,
        control_port=port,
        guard_config=KVCRGuardConfig(
            socket_path,
            0,
            compatibility_digest,
            ssd_mode="disk" if scenario == "disk" else None,
            ssd_assignment=assignment,
        ),
        agent_settings={"log_level": "debug", "log_target": "stderr"},
    )


def claimant(pipe, disk, socket_path, port, scenario, *, compatibility_digest=DIGEST):
    if scenario == "first-grant":

        def hold_grant(*args, **kwargs):
            # Keep the parent from acknowledging any SSD grant before SIGKILL.
            time.sleep(60)
            raise RuntimeError("first grant barrier expired")

        KVCRPoolHold.claim_ssd = hold_grant
    owner = guarded_primary(
        disk, socket_path, port, scenario, compatibility_digest=compatibility_digest
    )
    try:
        native_owner = None
        if scenario == "first-grant":
            deposit(owner, KEYS["D"], PAYLOADS["D"])
        else:
            native_owner = seed_claimant(owner, scenario)
        pipe.send(
            {
                "pid": os.getpid(),
                "endpoint": owner.control.endpoint,
                "owner": native_owner,
            }
        )
        while True:
            owner.runner.poll_completed()
            if pipe.poll(0.001):
                assert pipe.recv() == "close"
                return
    finally:
        owner.runner.close()


def seed_claimant(owner, scenario):
    wait(lambda: owner.runner._core._g3 is not None, owner)
    g3 = owner.runner._core._g3
    if scenario == "pressure":
        old = KEYS["overlap"]
        deposit(owner, old, PAYLOADS["overlap"])
        for index in range(12):
            key = BlockKey((200 + index).to_bytes(8, "big"))
            deposit(owner, key, bytes([index]) * BLOCK)
        wait(lambda: owner.saw(old) and owner.saw(old, removed=True), owner)
        assert g3.local_contains(old) is False
    deposit(owner, KEYS["A"], PAYLOADS["A"])
    deposit(owner, KEYS["B"], PAYLOADS["B"])
    wait(lambda: owner.saw(KEYS["A"]), owner)
    assert g3.local_contains(KEYS["B"]) is False
    g3.agent.checkpoint()
    deposit(owner, KEYS["D"], PAYLOADS["D"])
    wait(lambda: owner.saw(KEYS["B"]), owner)
    assert owner.runner.query([KEYS[n] for n in ("A", "B", "D")]) == [
        G3,
        G3,
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    assert g3.local_contains(KEYS["D"]) is False
    return g3.owner


def serve(reader, request, names, hits):
    for slot in range(len(names)):
        reader.write(slot, SENTINEL)
    start = time.monotonic_ns()
    result = complete(
        reader,
        reader.runner.deliver(
            {KEYS[name]: [reader.ref(slot)] for slot, name in enumerate(names)},
            request_id=request,
        ),
    )
    finish = time.monotonic_ns()
    for slot, name in enumerate(names):
        assert result[KEYS[name]].success == (name in hits), (name, result)
        assert reader.read(slot) == (PAYLOADS[name] if name in hits else SENTINEL)
    return {"start_ns": start, "finish_ns": finish}


def observe_guard_agent(monkeypatch, calls):
    from nixl.ssd_pooling import Agent

    initialize = Agent.__init__
    register = Agent.register_memory
    store = Agent.batch_store
    delete = Agent.batch_delete

    def observed_init(agent, config, *args, **kwargs):
        calls["open_start_ns"] = time.monotonic_ns()
        calls["agent_name"] = config["name"]
        region = kwargs.get("index_region")
        calls["shared_region"] = region is not None
        calls["replay_existing_keys"] = config["replay_existing_keys"]
        try:
            initialize(agent, config, *args, **kwargs)
            if region is not None:
                calls["commit_after_open"] = int.from_bytes(
                    os.pread(region["fd"], 8, COMMIT_OFFSET), "little"
                )
        finally:
            calls["open_finish_ns"] = time.monotonic_ns()

    def observed_register(agent, regions):
        calls["registered_regions"] = list(regions)
        result = register(agent, regions)
        calls["registered_ns"] = time.monotonic_ns()
        return result

    def observed_store(agent, *args, **kwargs):
        calls["stores"] += 1
        return store(agent, *args, **kwargs)

    def observed_delete(agent, *args, **kwargs):
        calls["deletes"] += 1
        return delete(agent, *args, **kwargs)

    monkeypatch.setattr(Agent, "__init__", observed_init)
    monkeypatch.setattr(Agent, "register_memory", observed_register)
    monkeypatch.setattr(Agent, "batch_store", observed_store)
    monkeypatch.setattr(Agent, "batch_delete", observed_delete)


@pytest.mark.parametrize("scenario", ["clean", "disk"])
def test_derived_assignment_survives_takeover_and_handback(tmp_path, scenario):
    disk = tmp_path / "reopen.v2"
    seed = Primary(
        disk, create=True, name="assignment-format", remote=False, capacity_blocks=8
    )
    seed.runner.close()
    pools = tmp_path / "pools"
    pools.mkdir()
    digest = "example-model-layout"
    service = _KVCRService(
        tmp_path / "guard.sock", pools, 1, (BLOCK,), digest, journal_bytes=2 * BLOCK
    )
    server = threading.Thread(target=service.serve_forever)
    server.start()
    guard = service._registry._guards[0]
    context = mp.get_context("spawn")
    pipe, child = context.Pipe()
    port = free_port()
    args = (str(disk), str(service.socket_path), port, scenario)
    process = context.Process(
        target=claimant, args=(child, *args), kwargs={"compatibility_digest": digest}
    )
    try:
        process.start()
        child.close()
        receive(pipe, process)
        process.kill()
        process.join(10)
        assert process.exitcode == -signal.SIGKILL

        promoted = wait(lambda: guard._core and guard._core._g3)
        names = ["A", "B"]
        hits = {"A", "B"} if scenario == "clean" else {"A"}
        for name in names:
            assert promoted.local_contains(KEYS[name]) is (name in hits)

        successor = guarded_primary(*args, compatibility_digest=digest)
        try:
            wait(lambda: successor.runner._core._g3, successor)
            serve(successor, None, names, hits)
        finally:
            successor.runner.close()
    finally:
        if process.pid is not None and process.is_alive():
            process.kill()
            process.join(10)
        child.close()
        pipe.close()
        service.shutdown()
        server.join(10)
        service.close()
        assert not server.is_alive()


@pytest.mark.parametrize(
    "scenario", ["disk", "clean", "dirty", "invalid", "pressure", "first-grant"]
)
def test_native_guard_promotion(tmp_path, monkeypatch, scenario):
    disk = tmp_path / f"{scenario}.v2"
    seed = Primary(
        disk, create=True, name="promotion-format", remote=False, capacity_blocks=8
    )
    try:
        if scenario == "first-grant":
            deposit(seed, KEYS["A"], PAYLOADS["A"])
            deposit(seed, KEYS["D"], PAYLOADS["D"])
            wait(lambda: seed.saw(KEYS["A"]), seed)
    finally:
        seed.runner.close()
    reader = Primary(
        tmp_path / "reader.v2", create=True, name="promotion-reader", remote=True
    )
    g2_reader = Primary(None, create=False, name="promotion-g2-reader", remote=True)
    pools = tmp_path / "pools"
    pools.mkdir()
    service = _KVCRService(
        tmp_path / "guard.sock", pools, 1, (BLOCK,), DIGEST, journal_bytes=2 * BLOCK
    )
    server = threading.Thread(target=service.serve_forever)
    server.start()
    guard = service._registry._guards[0]
    calls = {"stores": 0, "deletes": 0}
    observe_guard_agent(monkeypatch, calls)
    stages = []
    log_stage = guard._log_promotion_stage

    def record_stage(stage):
        stages.append({"stage": stage, "monotonic_ns": time.monotonic_ns()})
        log_stage(stage)

    monkeypatch.setattr(guard, "_log_promotion_stage", record_stage)
    take_ssd = guard.take_ssd

    def take_region(*args, **kwargs):
        token, fd, descriptor = take_ssd(*args, **kwargs)
        calls["grant_ns"] = time.monotonic_ns()
        if scenario in {"disk", "first-grant"}:
            return token, fd, descriptor
        word = int.from_bytes(os.pread(fd, 8, COMMIT_OFFSET), "little")
        calls["commit_before_open"] = word
        assert word > 0 and word & 1 == 0
        if scenario == "dirty":
            assert os.pwrite(fd, (word | 1).to_bytes(8, "little"), COMMIT_OFFSET) == 8
        return token, fd, descriptor

    monkeypatch.setattr(guard, "take_ssd", take_region)
    context = mp.get_context("spawn")
    pipe, child = context.Pipe()
    process = context.Process(
        target=claimant,
        args=(child, str(disk), str(service.socket_path), free_port(), scenario),
    )
    try:
        process.start()
        child.close()
        ready = receive(pipe, process)
        assert ready["pid"] == process.pid
        pidfd = guard._pool_lease.current.fileno()
        assert (
            f"Pid:\t{process.pid}"
            in Path(f"/proc/self/fdinfo/{pidfd}").read_text().splitlines()
        )
        assert "open_start_ns" not in calls, "standby opened an SSD Agent"
        endpoint = ready["endpoint"]
        assert guard._pool_lease.bind_address == (
            "127.0.0.1",
            int(endpoint.rsplit(":", 1)[1]),
        )
        assert reader.runner.query([KEYS["A"], KEYS["B"]]) == [MISS, MISS]
        owners = set()
        agent = reader.runner._core._g3.agent
        get_results = agent.get_results

        def observe_native_result(handle):
            result = get_results(handle)
            owners.update(
                item["owner"]
                for _, item in result["objects"]
                if item.get("owner") and item.get("status") == "SUCCESS"
            )
            return result

        monkeypatch.setattr(agent, "get_results", observe_native_result)
        names = ["A", "B", "absent"]
        if scenario == "pressure":
            names.append("overlap")
        reader.runner.submit_hint(
            hint(endpoint, "retained-g3", names), request_id="retained-g3"
        )
        if ready["owner"] is not None:
            serve(reader, "retained-g3", ["A"], {"A"})
            assert owners == {ready["owner"]}
            owners.clear()
        cutoff = authority(disk)
        if scenario == "invalid":
            with disk.open("r+b", buffering=0) as stream:
                for offset in (BLOCK, 2 * BLOCK):
                    stream.seek(offset)
                    stream.write(b"BADMAGIC")
                os.fsync(stream.fileno())
        expected_authority = authority(disk)
        sigkill_ns = time.monotonic_ns()
        process.kill()
        process.join(10)
        exited_ns = time.monotonic_ns()
        assert process.exitcode == -signal.SIGKILL

        wait(lambda: any(entry["stage"] == "serving" for entry in stages), reader)
        g2_reader.runner.submit_hint(
            hint(endpoint, "promotion-g2", ["D"]), request_id="promotion-g2"
        )
        g2 = serve(g2_reader, "promotion-g2", ["D"], {"D"})
        wait(lambda: "open_finish_ns" in calls, reader)
        expected = set()
        if scenario != "invalid":
            wait(lambda: guard._core._g3 is not None, reader)
            calls["capability_observed_ns"] = time.monotonic_ns()
            assert calls["registered_ns"] <= calls["capability_observed_ns"]
            expected = {"A", "B"} if scenario in {"clean", "pressure"} else {"A"}
        g3 = serve(reader, "retained-g3", names, expected)
        assert authority(disk) == expected_authority
        assert calls["stores"] == calls["deletes"] == 0
        assert set(guard._core._block_record_map) == {KEYS["D"]}
        if scenario != "invalid":
            assert calls["registered_regions"] == []
            assert owners == {calls["agent_name"]}
            assert ready["owner"] not in owners
            backend = guard._core._g3
            assert backend._staging is None
            assert calls["replay_existing_keys"] is False
            stats = backend.agent.stats()
            assert stats["registered_regions"] == 0
            assert stats["staging_free_slots"] > 0
            calls["native_staging_free_slots"] = stats["staging_free_slots"]
            assert backend.owner in agent.get_peers()
            assert reader.runner._core._g3.owner in backend.agent.get_peers()
        else:
            assert "registered_regions" not in calls
            assert not owners
        stage_times = {entry["stage"]: entry["monotonic_ns"] for entry in stages}
        assert stage_times["death_observed"] <= stage_times["serving"] <= g2["start_ns"]
        sample = {
            "scenario": scenario,
            "group": 0,
            "endpoint": endpoint,
            "claimant_pid": process.pid,
            "guard_pid": os.getpid(),
            "sigkill_ns": sigkill_ns,
            "exit_observed_ns": exited_ns,
            "g2": g2,
            "g3": g3,
            "g3_hits": sorted(expected),
            "checkpoint_sha256": hashlib.sha256(cutoff).hexdigest(),
            "stages": stages,
            "native": calls,
        }
        print(json.dumps(sample, sort_keys=True))
        if output := os.environ.get("KVCR_GUARD_PROMOTION_SAMPLES"):
            with Path(output).open("a") as stream:
                stream.write(json.dumps(sample, sort_keys=True) + "\n")
    finally:
        if process.pid is not None and process.is_alive():
            process.kill()
            process.join(10)
        child.close()
        pipe.close()
        g2_reader.runner.close()
        reader.runner.close()
        service.shutdown()
        server.join(10)
        service.close()
        assert not server.is_alive()


def delayed_claimant(pipe, disk, socket_path, port, opening, proceed, failed):
    from nixl.ssd_pooling import Agent

    def fail_open(agent, config, **kwargs):
        opening.set()
        assert proceed.wait(35), "fixture did not release SSD startup"
        failed.set()
        raise RuntimeError("injected G3 startup failure")

    Agent.__init__ = fail_open
    owner = guarded_primary(disk, socket_path, port, "delayed")
    try:
        deposit(owner, KEYS["D"], PAYLOADS["D"])
        pipe.send(owner.control.endpoint)
        while True:
            owner.runner.poll_completed()
            if pipe.poll(0.001):
                assert pipe.recv() == "close"
                return
    finally:
        owner.runner.close()


def test_guarded_primary_serves_g2_through_g3_startup_failure(tmp_path):
    disk = tmp_path / "delayed.v2"
    seed = Primary(
        disk, create=True, name="promotion-format", remote=False, capacity_blocks=8
    )
    seed.runner.close()
    reader = Primary(
        tmp_path / "reader.v2", create=True, name="promotion-reader", remote=True
    )
    pools = tmp_path / "pools"
    pools.mkdir()
    service = _KVCRService(
        tmp_path / "guard.sock", pools, 1, (BLOCK,), DIGEST, journal_bytes=2 * BLOCK
    )
    server = threading.Thread(target=service.serve_forever)
    server.start()
    context = mp.get_context("spawn")
    pipe, child = context.Pipe()
    opening, proceed, failed = context.Event(), context.Event(), context.Event()
    process = context.Process(
        target=delayed_claimant,
        args=(
            child,
            str(disk),
            str(service.socket_path),
            free_port(),
            opening,
            proceed,
            failed,
        ),
    )
    try:
        process.start()
        child.close()
        endpoint = receive(pipe, process, timeout=20)
        assert opening.wait(10), "primary did not attempt its SSD open"
        for request in ("during-g3-open", "after-g3-failure"):
            if request == "after-g3-failure":
                proceed.set()
                assert failed.wait(10), "primary did not reach its SSD failure"
            reader.runner.submit_hint(
                hint(endpoint, request, ["D"]), request_id=request
            )
            serve(reader, request, ["D"], {"D"})
        pipe.send("close")
        process.join(10)
        assert process.exitcode == 0
    finally:
        proceed.set()
        if process.pid is not None and process.is_alive():
            process.kill()
            process.join(10)
        child.close()
        pipe.close()
        reader.runner.close()
        service.shutdown()
        server.join(10)
        service.close()
        assert not server.is_alive()
