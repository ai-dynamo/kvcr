# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""LRU recency across a Guard promotion and handback.

Each case fills a pool with prompts stored one second apart, serves some of
them later, then stores a new prompt into the full pool and records which
blocks were evicted. The "kept" arm does everything on one core. The
"handback" arm runs the real recovery path in between: the primary's journal,
the Guard's promotion take (no recency; the journal carries none), a Guard core
that serves the prompts, the handback snapshot, and the replacement's replay of
it.
"""

import ctypes
from pathlib import Path

import pytest
from _kvcr_test_utils import (
    _OPEN_KVCRS,
    FakeNixlAgent,
    FakePrimaryPinning,
    _buffer_region,
    _mem_descriptor,
    _poll_until,
    _PrefixAdapter,
    _use_nixl_agent,
)

from kvcr import KVCR, KVCRBindings
from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
from kvcr.runtime import progress as progress_module
from kvcr.service.guard import _RecoveryState
from kvcr.service.memory import _KVCRPoolOwner
from kvcr.service.recovery_journal import (
    _attach_journal,
    install_recovery_records,
    read_handback,
)
from kvcr.types import BlockKey, QueryStatus

_BLOCK = 16
_JOURNAL = 1 << 20
_DIGEST = "01" * 32

# name: (blocks per prompt in store order, served prompts, new blocks stored last)
_SHAPES = {
    "served-last": ([4, 4, 4], (2,), 4),
    "served-first": ([4, 4, 4], (0,), 4),
    # TC-04 in CI: 292 slots, 22-block prompts, two prompts served by the Guard
    # (tc04 and tc04_second), 248 older blocks, then 22 new blocks.
    "ci-shaped": ([22] * 11 + [6, 22, 22], (12, 13), 22),
}


def _key(prompt: int, block: int) -> BlockKey:
    return BlockKey(b"p%02db%03d" % (prompt, block))


def _kvcr_over(address: int, slots: int, framework, now: list[float]) -> KVCR:
    """A KVCR whose local DRAM tier is the shared pool, on a shared fake clock."""
    agent = FakeNixlAgent()
    agent.state = "DONE"
    pinning = FakePrimaryPinning()
    with _use_nixl_agent(agent):
        kvcr = KVCR(
            KVCRConfig(
                nixl_agent_name="target",
                pool_layouts=[("", _BLOCK)],
                nixl_listen_port=1,
            ),
            KVCRBindings(
                pinning.request_pin,
                pinning.poll_pin_results,
                pinning.release_pin,
                key_adapter=_PrefixAdapter(),
            ),
            KVCRBackendConfigs(
                framework_regions=[_buffer_region(framework, _BLOCK)],
                local_dram=LocalDramOptions([("", address, slots * _BLOCK)]),
            ),
        )
    kvcr._core._clock = lambda: now[0]
    _OPEN_KVCRS.append(kvcr)
    return kvcr


def _store(kvcr: KVCR, keys: list[BlockKey]) -> None:
    """Deposit one prompt, then align it as vLLM's KVCR tier does on finish."""
    operation = kvcr.deposit(
        {key: [_mem_descriptor(index)] for index, key in enumerate(keys)}
    )
    completed = dict(_poll_until(kvcr, bool))
    assert all(result.success for result in completed[operation].values())
    kvcr.align_sequence(keys, use_current_time=True)


def _serve(kvcr: KVCR, keys: list[BlockKey]) -> None:
    """Serve blocks to a peer through the source-read path a Guard uses."""
    pools = kvcr._core._local_dram._pools
    destination = (progress_module._TransferRef("peer", 0),)
    claims = pools.acquire_readers(tuple(keys), (destination,) * len(keys), ())
    assert claims and len(claims) == len(keys)
    sources = tuple(residency for _, residency, _ in claims)
    pools.release_readers(tuple(keys), sources, success=True)
    kvcr.poll_completed()  # Drains source completions: access, then rescore.


def _last_access(kvcr: KVCR, keys: list[BlockKey]) -> set[float | None]:
    return {kvcr._core._block_record_map[key].last_access for key in keys}


def _run(tmp_path: Path, shape: str, handback: bool) -> tuple[list, list, dict]:
    lengths, served, fresh_blocks = _SHAPES[shape]
    slots = sum(lengths)
    prompts = [[_key(p, b) for b in range(n)] for p, n in enumerate(lengths)]
    fresh = [_key(99, b) for b in range(fresh_blocks)]
    served_keys = [key for p in served for key in prompts[p]]
    framework = ctypes.create_string_buffer(_BLOCK * max(lengths + [fresh_blocks]))
    now = [0.0]
    trace: dict[str, set[float | None]] = {}

    owner = _KVCRPoolOwner.allocate(
        pool_id="pool_0",
        pool_size_bytes=_JOURNAL + slots * _BLOCK,
        journal_bytes=_JOURNAL,
        pool_dir=tmp_path,
    )
    state = _RecoveryState(owner.spec, _DIGEST, (slots * _BLOCK,))
    opened: list[KVCR] = []
    try:
        state.prepare()
        state.configure([("", _BLOCK)])
        state.start_primary()
        address = state.attachment.address + state.pools[0].offset_bytes

        primary = _kvcr_over(address, slots, framework, now)
        opened.append(primary)
        _attach_journal(primary._core._local_dram._pools, state._journal)
        for second, keys in enumerate(prompts, start=1):
            now[0] = float(second)
            _store(primary, keys)
            assert state.poll() is False  # The Guard mirrors the journal.
        trace["primary, before serve"] = _last_access(primary, served_keys)

        serving = primary
        if handback:
            # The primary dies. The Guard takes the pool over, as Guard._serve does.
            now[0] = len(prompts) + 5.0
            records = state.prepare_to_serve(state.take_for_promotion())
            guard = _kvcr_over(address, slots, framework, now)
            opened.append(guard)
            install_recovery_records(guard._core, records)
            state.release_snapshot_region()
            trace["guard, after promotion"] = _last_access(guard, served_keys)
            serving = guard

        now[0] = len(prompts) + 10.0
        for p in served:
            _serve(serving, prompts[p])
        trace["serving core, after serve"] = _last_access(serving, served_keys)
        assert trace["serving core, after serve"] == {now[0]}

        current = primary
        if handback:
            # A replacement claims the pool. The Guard hands back, as Guard._adopt does.
            now[0] = len(prompts) + 15.0
            guard.close()
            _OPEN_KVCRS.remove(guard)
            opened.remove(guard)
            state.hand_back(guard._core._block_record_map)
            state.start_primary()
            replacement = _kvcr_over(address, slots, framework, now)
            opened.append(replacement)
            recovered = read_handback(state.attachment, _DIGEST, state.pools)
            _attach_journal(replacement._core._local_dram._pools, state._journal)
            install_recovery_records(replacement._core, recovered.take_records())
            trace["replacement, after handback"] = _last_access(
                replacement, served_keys
            )
            current = replacement

        telemetry = current._core._local_dram._pools.telemetry_state()
        assert telemetry["local_g2_free_slots"] == 0
        assert telemetry["local_g2_evictable_slots"] == slots  # Nothing is pinned.

        now[0] = len(prompts) + 20.0
        _store(current, fresh)
        stored = [key for keys in prompts for key in keys]
        statuses = current.query(stored)
        evicted = [
            key
            for key, status in zip(stored, statuses)
            if status == (QueryStatus.MISS, None)
        ]
        assert len(evicted) == fresh_blocks
        return evicted, served_keys, trace
    finally:
        for kvcr in opened:
            if kvcr in _OPEN_KVCRS:
                _OPEN_KVCRS.remove(kvcr)
            kvcr.close()
        state.close()
        owner.close()


@pytest.mark.parametrize("handback", [False, True], ids=["kept", "handback"])
@pytest.mark.parametrize("shape", list(_SHAPES))
def test_lru_evicts_older_blocks_before_a_recently_served_prompt(
    tmp_path: Path, shape: str, handback: bool
) -> None:
    evicted, served_keys, trace = _run(tmp_path, shape, handback)
    lost = [bytes(key).decode() for key in evicted if key in served_keys]
    assert lost == [], f"served blocks evicted before older ones: {lost}"


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_handback_carries_last_access_and_promotion_does_not(
    tmp_path: Path, shape: str
) -> None:
    """A promoted Guard ranks by position; a replacement, by what the Guard served."""
    (tmp_path / "kept").mkdir()
    (tmp_path / "handback").mkdir()
    kept, _, kept_trace = _run(tmp_path / "kept", shape, handback=False)
    evicted, served_keys, trace = _run(tmp_path / "handback", shape, handback=True)

    stored = trace["primary, before serve"]
    assert None not in stored
    # Journal frames would only carry stale store times, so none survive.
    assert trace["guard, after promotion"] == {None}
    served_at = len(_SHAPES[shape][0]) + 10.0
    assert trace["replacement, after handback"] == {served_at}
    assert kept_trace["serving core, after serve"] == {served_at}
    # Blocks nobody served carry no recency past the Guard, so they go by
    # position rather than store time; the served ones outlive all of them.
    assert len(evicted) == len(kept)
    assert not set(evicted) & set(served_keys)
