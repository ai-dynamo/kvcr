# SPDX-License-Identifier: Apache-2.0
"""Measure retention and cold misses with real NIXL DRAM + POSIX and wall time.

Run once per source tree and arm (main, off, on), e.g.
PYTHONPATH=src:tests/unit KV243_BYTES=65536 python tests/benchmarks/idle_ttl.py on

Use a filesystem supporting the KVCR POSIX backend for TMPDIR. KV243_TTL_MS
sets the time scale for ALL arms. The owner sleeps through the quiet period.
The synthetic workload deliberately has idle space to reclaim and later reuses
some expired keys. Count reusable slots in preallocated pools, not OS memory
or filesystem space. Spill bytes are successful G3 admissions times block size
(one slot per key), not physical device traffic. Timings include owner waits
and byte verification. Misses re-deposit a ready payload and read it back,
excluding any model recomputation or external source latency.
"""

import argparse
import ctypes
import json
import mmap
import os
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from _kvcr_test_utils import _mem_descriptor, _PrefixAdapter

import kvcr
from kvcr import KVCR, KVCRBindings
from kvcr.config import G3Options, KVCRBackendConfigs, KVCRConfig, LocalDramOptions
from kvcr.types import BlockKey, CacheTier, QueryStatus, RegionDescriptor

SIZE = int(os.getenv("KV243_BYTES", "65536"))
TTL_MS = int(os.getenv("KV243_TTL_MS", "2000"))
G2_SLOTS, G3_SLOTS = 64, 128
COLD, HOT, BURST = range(1, 65), range(65, 81), range(81, 113)
REUSE = [*COLD[:4], *COLD[-4:]]
HIT = (QueryStatus.HIT, CacheTier.LOCAL_G2)
DISK = (QueryStatus.FETCHABLE, CacheTier.G3)
MISS = (QueryStatus.MISS, None)


def key(i):
    return BlockKey(i.to_bytes(8, "big"))


def address(mem):
    return ctypes.addressof(ctypes.c_char.from_buffer(mem))


def run(arm, kv, fw, wake, events):
    def complete(handle, k):
        until = time.monotonic() + 35
        while True:
            left = until - time.monotonic()
            if left <= 0 or not wake.wait(left):
                raise TimeoutError(f"no completion for {handle}")
            wake.clear()
            if done := kv.poll_completed():
                assert len(done) == 1 and done[0][0] == handle, done
                assert done[0][1][k].success, done
                return

    def store(i):
        k = key(i)
        fw[:SIZE] = bytes([i]) * SIZE
        complete(kv.deposit({k: [_mem_descriptor(0)]}), k)

    def read(i):
        k = key(i)
        fw[SIZE:] = bytes(SIZE)
        complete(kv.deliver({k: [_mem_descriptor(1)]}), k)
        assert fw[SIZE:] == bytes([i]) * SIZE, f"wrong bytes for {i}"

    def lookup(ids):
        states = kv.query([key(i) for i in ids])
        hits, disk, miss = (states.count(s) for s in (HIT, DISK, MISS))
        assert hits + disk + miss == len(ids), states
        return {"g2_hits": hits, "g3_fetchable": disk, "misses": miss}

    def snapshot():
        # Read quiescent allocator state. No hook on transfers or the idle worker.
        g2 = kv._core._local_dram._pools.telemetry_state()
        g3 = kv._core._g3.telemetry_state()
        assert g3["g3_pending_stores"] == 0
        return {
            "g2_used": g2["local_g2_allocated_slots"],
            "g2_free": g2["local_g2_free_slots"],
            "g3_used": g3["g3_allocated_slots"],
            "g3_free": g3["g3_free_slots"],
        }

    def spill_bytes():
        return SIZE * sum(
            len(e.keys) for _, e in events if e.tier == CacheTier.G3 and not e.removed
        )

    enabled = arm == "on"
    ttl = TTL_MS / 1000
    start = time.monotonic()
    for i in (*COLD, *HOT):
        store(i)
    seeded = time.monotonic()
    before = snapshot()
    initial_bytes = spill_bytes()
    assert before["g2_used"] == G2_SLOTS and before["g3_used"] == 16, before
    assert initial_bytes == 16 * SIZE
    assert lookup(HOT)["g2_hits"] == len(HOT)
    # Give all hot keys a second access before even the oldest key can expire.
    time.sleep(0.625 * ttl)
    for i in HOT:
        read(i)
    renewed = time.monotonic()
    assert renewed - start < ttl, "slow seeding, increase KV243_TTL_MS for all arms"
    offset = len(events)
    time.sleep(0.625 * ttl)
    quiet_end = time.monotonic()
    idle_events = events[offset:]
    removed = [k for _, e in idle_events if e.removed for k in e.keys]
    assert sorted(removed) == ([key(i) for i in COLD] if enabled else []), removed
    after = snapshot()
    assert after["g2_used"] == (len(HOT) if enabled else G2_SLOTS), after
    assert after["g3_used"] == (0 if enabled else 16), after
    assert spill_bytes() == initial_bytes
    cold = lookup(COLD)
    hot = lookup(HOT)
    assert cold["misses"] == (len(COLD) if enabled else 0), cold
    assert hot["g2_hits"] == len(HOT), hot

    burst_start = time.perf_counter()
    for i in BURST:
        store(i)
    burst_ms = (time.perf_counter() - burst_start) * 1000
    pressure = snapshot()
    burst_bytes = spill_bytes() - initial_bytes
    assert burst_bytes == (pressure["g3_used"] - after["g3_used"]) * SIZE
    assert burst_bytes == (0 if enabled else len(BURST) * SIZE)
    assert lookup(BURST)["g2_hits"] == len(BURST)
    assert lookup(HOT)["g2_hits"] == len(HOT)
    for i in HOT:
        read(i)

    # Reuse a fixed subset from both original tiers. Never count a query as
    # a cache read. Every reused key must actually reach the framework buffer.
    reuse = lookup(REUSE)
    replay_start = time.perf_counter()
    reloaded = 0
    for i in REUSE:
        if kv.query([key(i)]) == [MISS]:
            store(i)
            reloaded += 1
        read(i)
    replay_ms = (time.perf_counter() - replay_start) * 1000
    assert reloaded == reuse["misses"] == (len(REUSE) if enabled else 0)
    assert spill_bytes() == initial_bytes + burst_bytes
    assert time.monotonic() - seeded < 1.625 * ttl, "increase KV243_TTL_MS"
    return {
        "arm": arm,
        "source": str(Path(kvcr.__file__).resolve()),
        "mode": "host",
        "block_bytes": SIZE,
        "ttl_ms": TTL_MS if enabled else None,
        "sweep_ms": 10 if enabled else None,
        "seed_ms": (seeded - start) * 1000,
        "quiet_ms": (quiet_end - renewed) * 1000,
        "last_removal_after_renew_ms": (
            (idle_events[-1][0] - renewed) * 1000 if removed else None
        ),
        "seed": before,
        "after_idle": after,
        "after_burst": pressure,
        "idle_removed_keys": len(removed),
        "idle_freed_g2_bytes": SIZE * (before["g2_used"] - after["g2_used"]),
        "idle_freed_g3_bytes": SIZE * (before["g3_used"] - after["g3_used"]),
        "hot_after_idle": hot,
        "cold_after_idle": cold,
        "seed_spill_bytes": initial_bytes,
        "burst_blocks": len(BURST),
        "burst_spill_bytes": burst_bytes,
        "burst_ms": burst_ms,
        "verified_hot_reads_after_burst": len(HOT),
        "cold_reuse_after_burst": reuse,
        "cold_reload_bytes": reloaded * SIZE,
        "cold_replay_ms": replay_ms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("main", "off", "on"))
    arm = parser.parse_args().arm
    assert __debug__ and os.getenv("KV243_MODE", "host") == "host"
    assert mmap.PAGESIZE <= SIZE <= 16 * 1024**2 and SIZE % mmap.PAGESIZE == 0
    assert TTL_MS >= 500
    assert hasattr(KVCRConfig, "idle_ttl_ms") == (arm != "main"), kvcr.__file__
    ttl = {"idle_ttl_ms": TTL_MS, "ttl_sweep_interval_ms": 10} if arm == "on" else {}
    wake = threading.Event()
    events = []
    with ExitStack() as stack:
        disk = stack.enter_context(tempfile.TemporaryDirectory(dir=os.getenv("TMPDIR")))
        fw = stack.enter_context(mmap.mmap(-1, SIZE * 2))
        mem = stack.enter_context(mmap.mmap(-1, SIZE * G2_SLOTS))
        kv = KVCR(
            KVCRConfig(
                "target",
                [("", SIZE)],
                nixl_listen_port=0,
                operation_timeout_ms=30000,
                abandon_timeout_ms=60000,
                **ttl,
            ),
            KVCRBindings(
                key_adapter=_PrefixAdapter(),
                schedule_poll=wake.set,
                inventory_sink=lambda event: events.append((time.monotonic(), event)),
            ),
            KVCRBackendConfigs(
                framework_regions=[
                    RegionDescriptor(addr=address(fw), size=SIZE, count=2)
                ],
                local_dram=LocalDramOptions([("", address(mem), len(mem))]),
                g3=G3Options(
                    paths=(Path(disk) / "cache.dat",),
                    capacity_bytes_per_file=SIZE * G3_SLOTS,
                    backend="POSIX",
                ),
            ),
        )
        stack.callback(kv.close)
        result = run(arm, kv, fw, wake, events)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
