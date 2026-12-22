# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""LRU recency across a Guard promotion and handback.

Three prompts are stored one second apart into a full pool, the last one is
served later by the Guard, and a new prompt is stored to force eviction. The
recovery path in between is the real one: the primary's journal, the Guard's
promotion take (no recency; the journal carries none), a Guard core that serves
the prompt, the handback snapshot, and the replacement's replay of it.
"""

import ctypes
from pathlib import Path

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
_PROMPTS = 3
_SERVED_AT = 20.0


def _key(prompt: int, block: int) -> BlockKey:
    return BlockKey(b"p%02db%03d" % (prompt, block))


def _kvcr_over(address: int, framework, now: list[float]) -> KVCR:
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
                local_dram=LocalDramOptions([("", address, 4 * _PROMPTS * _BLOCK)]),
            ),
        )
    kvcr._core._clock = lambda: now[0]
    _OPEN_KVCRS.append(kvcr)
    return kvcr


def _close(kvcr: KVCR) -> None:
    if kvcr in _OPEN_KVCRS:
        _OPEN_KVCRS.remove(kvcr)
    kvcr.close()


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
    pools.release_readers(
        tuple(keys), tuple(residency for _, residency, _ in claims), success=True
    )
    kvcr.poll_completed()  # Drains source completions: access, then rescore.


def _last_access(records, keys: list[BlockKey]) -> set[float | None]:
    return {records[key].last_access for key in keys}


def _evicted(kvcr: KVCR, stored: list[BlockKey]) -> list[BlockKey]:
    statuses = kvcr.query(stored)
    return [
        key
        for key, status in zip(stored, statuses)
        if status == (QueryStatus.MISS, None)
    ]


class _Pool:
    """A pool with a Guard recovery state, filled by a primary that then dies."""

    def __init__(self, path: Path) -> None:
        self.prompts = [[_key(p, b) for b in range(4)] for p in range(_PROMPTS)]
        self.served = self.prompts[-1]
        self.fresh = [_key(99, b) for b in range(4)]
        self.framework = ctypes.create_string_buffer(_BLOCK * 4)
        self.now = [0.0]
        self.owner = _KVCRPoolOwner.allocate(
            pool_id="pool_0",
            pool_size_bytes=_JOURNAL + 4 * _PROMPTS * _BLOCK,
            journal_bytes=_JOURNAL,
            pool_dir=path,
        )
        self.state = _RecoveryState(self.owner.spec, _DIGEST, (4 * _PROMPTS * _BLOCK,))
        self.state.prepare()
        self.state.configure([("", _BLOCK)])
        self.state.start_primary()
        self.address = self.state.attachment.address + self.state.pools[0].offset_bytes
        primary = self.open()
        for second, keys in enumerate(self.prompts, start=1):
            self.now[0] = float(second)
            _store(primary, keys)
            assert self.state.poll() is False  # The Guard mirrors the journal.
        _close(primary)

    def open(self) -> KVCR:
        kvcr = _kvcr_over(self.address, self.framework, self.now)
        _attach_journal(kvcr._core._local_dram._pools, self.state._journal)
        return kvcr

    def promote(self) -> tuple[KVCR, dict]:
        """The Guard takes the pool over, as Guard._serve does."""
        records = self.state.prepare_to_serve(self.state.take_for_promotion())
        guard = _kvcr_over(self.address, self.framework, self.now)
        install_recovery_records(guard._core, records)
        self.state.release_snapshot_region()
        return guard, records

    def close(self) -> None:
        self.state.close()
        self.owner.close()


def test_handback_keeps_served_recency_and_promotion_does_not(
    tmp_path: Path,
) -> None:
    """A promoted Guard ranks by position; a replacement, by what the Guard served."""
    pool = _Pool(tmp_path)
    try:
        guard, promoted = pool.promote()
        # Journal frames carry no times, so a promoted Guard ranks by position.
        assert _last_access(promoted, pool.served) == {None}

        pool.now[0] = _SERVED_AT
        _serve(guard, pool.served)
        assert _last_access(guard._core._block_record_map, pool.served) == {_SERVED_AT}

        # A replacement claims the pool. The Guard hands back, as Guard._adopt does.
        _close(guard)
        pool.state.hand_back(guard._core._block_record_map)
        pool.state.start_primary()
        replacement = pool.open()
        recovered = read_handback(
            pool.state.attachment, _DIGEST, pool.state.pools
        ).take_records()
        install_recovery_records(replacement._core, recovered)
        assert _last_access(recovered, pool.served) == {_SERVED_AT}

        pool.now[0] = 30.0
        _store(replacement, pool.fresh)
        evicted = _evicted(replacement, [key for keys in pool.prompts for key in keys])
        assert len(evicted) == len(pool.fresh)
        # The prompt the Guard served outlives the older ones, as on one core.
        assert not set(evicted) & set(pool.served)
        _close(replacement)
    finally:
        pool.close()


def test_restarted_guard_drops_handed_back_times_before_promotion(
    tmp_path: Path,
) -> None:
    """A restarted Guard reading its own handback back ranks by position later."""
    pool = _Pool(tmp_path)
    try:
        guard, _ = pool.promote()
        pool.now[0] = _SERVED_AT
        _serve(guard, pool.served)
        _close(guard)
        pool.state.hand_back(guard._core._block_record_map)

        # The Guard service restarts before a replacement claims the pool, and
        # reads the handback snapshot into its own mirror.
        pool.state.close()
        pool.state = _RecoveryState(pool.owner.spec, _DIGEST, (4 * _PROMPTS * _BLOCK,))
        pool.state.prepare()
        pool.state.configure([("", _BLOCK)])
        assert _last_access(pool.state.mirror._records, pool.served) == {None}

        # A replacement claims the pool and keeps the handed-back times.
        recovered = read_handback(
            pool.state.attachment, _DIGEST, pool.state.pools
        ).take_records()
        assert _last_access(recovered, pool.served) == {_SERVED_AT}

        # The replacement dies before serving; the Guard promotes its mirror.
        promoted = pool.state.take_for_promotion()
        assert _last_access(promoted, pool.served) == {None}
    finally:
        pool.close()
