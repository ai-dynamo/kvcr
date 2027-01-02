# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Local DRAM requests, copy operations, and completion handling."""

import logging
from collections import OrderedDict, deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import islice
from typing import TYPE_CHECKING, Literal, cast

from ..config import LocalDramOptions
from ..hints.parser import _LOGGED_HINT_ISSUES
from ..runtime.progress import (
    _DROPPED_RESULT,
    _FAILED_RESULT,
    _SUCCESS_RESULT,
    _TIMEOUT_RESULT,
    _CompactCopy,
    _DeliveryRow,
    _KVCRProgress,
    _Op,
    _OpId,
    _ProgressOp,
    _TransferRef,
)
from ..types import (
    BlockKey,
    CacheTier,
    MemoryRef,
    OpEntryResult,
    OpHandle,
    PlacementAction,
    Reason,
    TransferError,
)
from .local_dram_pools import (
    _layout_indices,
    _LocalDramPools,
    _LocalDramResidency,
    _LocalDramState,
)

if TYPE_CHECKING:
    from ..runtime.core import _BlockRecord, _KVCRCore

logger = logging.getLogger(__name__)

_Clock = Callable[[], float]


@dataclass
class _NamedSource:
    """A fetch bound to one peer. ``move_keys`` is None for copies and a set
    for moves, even after it empties. Complete local hits collect in cached_keys
    until an invalidation message asks the source to drop them.
    """

    source: str
    layout: tuple[str, ...]
    move_keys: set[BlockKey] | None
    cached_keys: list[BlockKey] = field(default_factory=list)
    block_hashes: Mapping[BlockKey, int] | None = None
    handed_off: set[BlockKey] | None = None

    def invalidate_cached(self, core: "_KVCRCore") -> None:
        """Send one invalidation for the complete local hits found so far."""
        from .remote_ops import _Invalidate

        if not self.cached_keys:
            return
        # Hand off only copies this node still serves: not withdrawn, not retiring.
        index = core._local_dram._pools._source_state.index
        keys = tuple(key for key in self.cached_keys if index.get(key))
        if not keys:
            return
        self.cached_keys.clear()
        try:
            core._progress.submit(
                _Invalidate(
                    keys=keys,
                    key_layout=self.layout,
                    source_control_endpoint=self.source,
                )
            )
        except Exception:
            logger.warning(
                "KVCR cached-key invalidation could not reach %s",
                self.source,
                exc_info=True,
            )
            return
        if self.handed_off is not None:
            self.handed_off.update(keys)


@dataclass(slots=True)
class _CompactDepositSources(Mapping[BlockKey, list[_TransferRef]]):
    """Lazy row view for MemoryRefBatch deposits without eager _TransferRef creation."""

    endpoint: str
    labels: tuple[str, ...]
    rows: dict[BlockKey, int]

    def __getitem__(self, key: BlockKey) -> list[_TransferRef]:
        index = self.rows[key]
        return [_TransferRef(self.endpoint, index, label) for label in self.labels]

    def __iter__(self) -> Iterator[BlockKey]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)


@dataclass
class _PendingResidencyOp(_Op):
    deadline: float
    claim_on_ready: bool
    evict_on_finish: bool = False
    request_id: str | None = None
    results: dict[BlockKey, OpEntryResult] = field(default_factory=dict)
    remote_fill_keys: set[BlockKey] = field(default_factory=set)
    capacity_waiters: set[BlockKey] = field(default_factory=set)
    sources: Mapping[BlockKey, list[_TransferRef]] | None = None
    hints: object | None = None
    active_keys: set[BlockKey] = field(default_factory=set)
    requested_layout: tuple[str, ...] | None = None
    key_layout: tuple[str, ...] | None = None
    matched_layout: tuple[str, ...] | None = field(default=None, init=False)
    fill_sources: Mapping[BlockKey, CacheTier] = field(default_factory=dict)
    claimed_keys: set[BlockKey] = field(default_factory=set)
    named_source: "_NamedSource | None" = None

    @cached_property
    def full_layout(self) -> tuple[str, ...]:
        """The unmarked fetch layout is shared by all keys and retries."""
        return tuple(label.removeprefix("!") for label in self.key_layout)

    def can_start(self, key: BlockKey) -> bool:
        return (
            key not in self.results
            and key not in self.capacity_waiters
            and key not in self.active_keys
        )


@dataclass
class _PendingDeliverOp(_Op):
    deadline: float
    destinations: Mapping[BlockKey, list[_TransferRef] | _DeliveryRow]
    results: dict[BlockKey, OpEntryResult] = field(default_factory=dict)
    active_keys: set[BlockKey] = field(default_factory=set)
    claimed_keys: set[BlockKey] = field(default_factory=set)


@dataclass
class _LocalCopyOp(_ProgressOp):
    deliver_op_id: _OpId | None
    ordered_keys: tuple[BlockKey, ...]
    local_indices: tuple[tuple[int, ...], ...]
    src_descriptors: tuple[_TransferRef, ...]
    dst_descriptors: tuple[_TransferRef, ...]
    deadline: float
    abandon_deadline: float
    clock: _Clock = field(repr=False, compare=False)
    started_at: float | None = field(repr=False, compare=False)
    transfer_id: int | None = None
    success: bool = False
    failure_latched: bool = False
    uncertain: bool = False
    deposit_op: _PendingResidencyOp | None = None
    compact: _CompactCopy | None = None

    def progress(
        self, progress: _KVCRProgress, event: object | None
    ) -> tuple[bool, bool]:
        if event is not None:
            raise RuntimeError(f"unexpected local-copy event: {event!r}")
        observed_work = False
        if self.transfer_id is None:
            if self.clock() >= self.deadline:
                logger.debug(
                    "KVCR_EVENT local_copy_expired_before_submit op=%s", self.op_id
                )
                return True, True
            try:
                transfer = progress.submit_local_copy(
                    self.src_descriptors,
                    self.dst_descriptors,
                    clock=self.clock,
                    deadline=self.deadline,
                    compact=self.compact,
                )
                if transfer is None:
                    return True, True
                self.transfer_id, submitted = transfer
                self.failure_latched = not submitted
                observed_work = True
            except Exception:
                logger.warning("KVCR local transfer submission failed", exc_info=True)
                return True, True

            if not submitted:
                with suppress(Exception):
                    logger.debug(
                        "KVCR_EVENT local_copy_submit_failed op=%s", self.op_id
                    )

        transfer_id = self.transfer_id
        if transfer_id is None:
            raise RuntimeError(f"KVCR local copy {self.op_id!r} lost transfer")
        if not self.failure_latched and self.clock() >= self.deadline:
            with suppress(Exception):
                logger.debug("KVCR_EVENT local_copy_deadline_expired op=%s", self.op_id)
            self.failure_latched = True
            observed_work = True
        if self.failure_latched and observed_work and self.deliver_op_id is None:
            # Let expired fetch waiters fail while the deposit retains its buffers.
            progress._completed_backlog.append(replace(self))
        # shortcut: cached generic errors retain memory until exit; reclaim only
        # after backend-specific error handling proves native access has stopped.
        result = progress.poll_transfer(
            transfer_id,
            require_completion=True,
        )
        if result is None:
            if (
                self.failure_latched
                and not self.uncertain
                and self.clock() >= self.abandon_deadline
            ):
                self.uncertain = True
                self._report_memory(progress, "uncertain")
                # Report failure without returning the native handle or pool memory.
                progress._completed_backlog.append(replace(self))
            return False, observed_work
        self.transfer_id = None
        self.success = result[0] and not self.failure_latched
        if self.uncertain:
            self._report_memory(progress, "quiesced")
        return True, True

    def close(self, progress: _KVCRProgress) -> bool:
        self.failure_latched = True
        self.success = False
        return self.transfer_id is None

    def _report_memory(
        self, progress: _KVCRProgress, state: Literal["uncertain", "quiesced"]
    ) -> None:
        if self.compact is not None:
            src_descriptors, dst_descriptors = self.compact.expand_refs()
        else:
            src_descriptors = self.src_descriptors
            dst_descriptors = self.dst_descriptors
        sources = iter(src_descriptors)
        source_blocks = (
            {
                key: [
                    MemoryRef(
                        end_point_name=ref.end_point_name,
                        label=ref.label,
                        element_index=ref.element_index,
                    )
                    for ref in islice(sources, len(indices))
                ]
                for key, indices in zip(self.ordered_keys, self.local_indices)
            }
            if self.deliver_op_id is None
            else None
        )
        progress._completed_backlog.append(
            TransferError(
                "KVCR local copy memory",
                self.op_id[1],
                state=state,
                source_blocks=source_blocks,
                source_owners=dict.fromkeys(source_blocks, "framework")
                if source_blocks is not None
                else None,
                destination_regions=[
                    MemoryRef(
                        end_point_name=ref.end_point_name,
                        label=ref.label,
                        element_index=ref.element_index,
                    )
                    for ref in dst_descriptors
                ],
                destination_owner="kvcr" if self.deliver_op_id is None else "framework",
            )
        )


class _LocalDram:
    """Coordinate requests while pool claims protect their memory."""

    def __init__(
        self,
        kvcr: "_KVCRCore",
        region: LocalDramOptions,
    ) -> None:
        self._kvcr = kvcr
        self._pools = _LocalDramPools(
            kvcr, region, resume_capacity_waiters=self._resume_capacity_waiters
        )
        self._pending_residency_ops: dict[_OpId, _PendingResidencyOp] = {}
        self._pending_deliver_ops: dict[_OpId, _PendingDeliverOp] = {}
        # One FIFO entry per operation and key, removable on completion or withdrawal.
        self._capacity_waiters: OrderedDict[
            tuple[_OpId, BlockKey], _PendingResidencyOp
        ] = OrderedDict()
        self._resuming_capacity_waiters = False
        self._abandon_grace = (
            kvcr.config.abandon_timeout_ms - kvcr.config.operation_timeout_ms
        ) / 1000

    def deposit(
        self,
        op_handle: OpHandle,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        *,
        no_evict: bool,
        hints: object | None,
        key_layout: tuple[str, ...] | None,
        local_layout: tuple[str, ...] | None,
    ) -> None:
        keys = frozenset(blocks)
        if not keys:
            self._kvcr._complete(op_handle, {})
            return

        deadline = self._kvcr._operation_deadline()
        op = _PendingResidencyOp(
            op_id=("deposit", op_handle),
            keys=keys,
            deadline=deadline,
            claim_on_ready=no_evict,
            sources=blocks,
            hints=hints,
            key_layout=key_layout,
            requested_layout=local_layout,
        )
        self._pending_residency_ops[op.op_id] = op
        self._admit(op)
        self._start_deposits(op, blocks)

    def _admit(self, op: _PendingResidencyOp) -> None:
        """Decide admission once: keys pending removal fail now and never hold a
        dependency, so work on other keys cannot delay their removal. Accepted
        keys may finish even if removal becomes pending later.
        """
        rejected = self._kvcr._invalidation_handler.rejected_entries(op.keys)
        if rejected:
            op.results.update(rejected)
        self._kvcr._add_block_dependencies(
            op,
            new_operation=True,
            keys=op.keys - op.results.keys() if rejected else None,
        )

    def _start_deposits(
        self, op: _PendingResidencyOp, keys: Iterable[BlockKey]
    ) -> None:
        if op.sources is None:
            raise RuntimeError("deposit has no source descriptors")
        compact_sources = (
            op.sources if isinstance(op.sources, _CompactDepositSources) else None
        )
        compact_keys: list[BlockKey] = []
        compact_fw_indices: list[int] = []
        compact_slot_rows: list[Sequence[tuple[str, int]]] = []
        copy_keys: list[BlockKey] = []
        copy_indices: list[tuple[int, ...]] = []
        src_descriptors: list[_TransferRef] = []
        dst_descriptors: list[_TransferRef] = []
        evicted: list[BlockKey] = []
        no_retain = self._kvcr._no_retain
        adapter = self._kvcr._key_adapter
        lookup_failed = False
        previous = None
        indices = None
        for key in keys:
            if not op.can_start(key):
                continue
            if self._kvcr._clock() >= op.deadline:
                op.results[key] = _FAILED_RESULT
                continue
            if compact_sources is not None:
                sources: list[_TransferRef] | None = None
                layout: Collection[str] = compact_sources.labels
            else:
                sources = op.sources[key]
                layout = [descriptor.label for descriptor in sources]
            record = self._kvcr._block_record(key)
            residency = record.local_dram
            full_deposit = False
            if residency is not None and not residency.accepts_deposit(op.key_layout):
                op.results[key] = _FAILED_RESULT
                continue
            marked = False
            if (
                no_retain
                and adapter is not None
                and not op.claim_on_ready
                and not (
                    residency is not None
                    and (residency.retention_claims or residency.pending_labels)
                )
            ):
                try:
                    marked = adapter.encode_to_router(key) in no_retain
                except Exception:
                    if not lookup_failed:
                        lookup_failed = True
                        logger.warning(
                            "KVCR no_retain lookup failed: %r", key, exc_info=True
                        )
            if marked:
                if residency is not None:
                    if (
                        _layout_indices(
                            residency.layout,
                            layout,
                            indices_by_label=residency.indices_by_label,
                        )
                        is None
                    ):
                        op.results[key] = _FAILED_RESULT
                        continue
                op.results[key] = _DROPPED_RESULT
                continue
            if residency is None:
                supplied = tuple(layout)
                local_layout = self._pools.slot_layout(op.requested_layout or supplied)
                decision = self._kvcr._policy.decide_ingest(
                    self._kvcr._block_meta(key, record, local_layout.size_bytes),
                    CacheTier.FW_G2,
                    required_local=op.claim_on_ready,
                    framework_hints=op.hints,
                )
                if decision[0] is PlacementAction.DROP:
                    op.results[key] = _DROPPED_RESULT
                    continue
                locations, evicted_keys, eviction_pending = self._pools._allocate_slots(
                    local_layout, key, op
                )
                evicted.extend(evicted_keys)
                if not op.can_start(key):
                    continue
                residency = record.local_dram
                if residency is not None:
                    if not residency.accepts_deposit(op.key_layout):
                        op.results[key] = _FAILED_RESULT
                        continue
                elif locations is None:
                    if eviction_pending:
                        self._enqueue_capacity_waiter(op, key)
                    else:
                        op.results[key] = _FAILED_RESULT
                    continue
                else:
                    full_deposit = supplied == local_layout.labels
                    residency = _LocalDramResidency.reserve(
                        locations,
                        local_layout,
                        op.key_layout,
                        full_deposit=full_deposit,
                    )
                    self._pools._mark_source_pending(key)
                    record.local_dram = residency
            if full_deposit:
                if compact_sources is None:
                    selected_slots = residency.slots
                    selected_indices = tuple(range(len(selected_slots)))
                    src_descriptors.extend(sources)
            else:
                match = residency.layout, layout
                if match != previous:
                    previous = match
                    indices = _layout_indices(
                        residency.layout,
                        layout,
                        indices_by_label=residency.indices_by_label,
                    )
                if indices is None:
                    op.results[key] = _FAILED_RESULT
                    continue
                pending = residency.pending_labels or ()
                selected_indices = (
                    tuple(
                        index
                        for index in indices
                        if residency.slots[index][0] in pending
                    )
                    if pending
                    else ()
                )
                if not selected_indices:
                    if pending:
                        residency.retain_partial = True
                    op.results[key] = (
                        self._pools._new_public_claim(key, residency)
                        if op.claim_on_ready
                        else _SUCCESS_RESULT
                    )
                    continue
                # Pending pieces imply writer counts (see _LocalDramResidency.settle).
                writers = cast(list[int], residency.writers)
                if all(writers[index] for index in selected_indices):
                    continue  # Attach duplicates; new pieces can still proceed.
                if sources is None:
                    sources = op.sources[key]
                selected_slots = []
                # Mixed deposits may copy an active slot too; bytes must be identical.
                for ref, index in zip(sources, indices):
                    if residency.slots[index][0] in pending:
                        selected_slots.append(residency.slots[index])
                        src_descriptors.append(ref)
                        writers[index] += 1
            residency.claim_count += 1
            residency.pending_deposits += 1
            op.active_keys.add(key)
            if full_deposit and compact_sources is not None:
                compact_keys.append(key)
                compact_fw_indices.append(compact_sources.rows[key])
                compact_slot_rows.append(residency.slots)
            else:
                copy_keys.append(key)
                copy_indices.append(selected_indices)
                dst_descriptors.extend(self._pools._descriptors(selected_slots))

        self._pools._update_capacity_pressure()
        self._kvcr._publish_dram_removals(evicted)
        self._finish_residency_if_ready(op)
        if compact_keys:
            assert compact_sources is not None
            full_indices = tuple(range(len(compact_sources.labels)))
            self._enqueue_local_copy(
                op,
                compact_keys,
                local_indices=(full_indices,) * len(compact_keys),
                compact=_CompactCopy(
                    compact_sources.endpoint,
                    compact_sources.labels,
                    tuple(compact_fw_indices),
                    tuple(compact_slot_rows),
                    deliver=False,
                ),
            )
        if copy_keys:
            self._enqueue_local_copy(
                op,
                copy_keys,
                local_indices=tuple(copy_indices),
                src_descriptors=tuple(src_descriptors),
                dst_descriptors=tuple(dst_descriptors),
            )

    def _enqueue_local_copy(
        self,
        op: _PendingResidencyOp | _PendingDeliverOp,
        keys: list[BlockKey],
        *,
        local_indices: tuple[tuple[int, ...], ...] = (),
        src_descriptors: tuple[_TransferRef, ...] = (),
        dst_descriptors: tuple[_TransferRef, ...] = (),
        compact: _CompactCopy | None = None,
    ) -> None:
        is_deposit = isinstance(op, _PendingResidencyOp)
        self._kvcr._progress.submit(
            _LocalCopyOp(
                op_id=("local_copy", self._kvcr._next_fill_handle),
                keys=frozenset(keys),
                deliver_op_id=None if is_deposit else op.op_id,
                ordered_keys=tuple(keys),
                local_indices=local_indices,
                src_descriptors=src_descriptors,
                dst_descriptors=dst_descriptors,
                deadline=op.deadline,
                abandon_deadline=op.deadline + self._abandon_grace,
                clock=self._kvcr._clock,
                started_at=self._kvcr._timer(),
                deposit_op=op if is_deposit else None,
                compact=compact,
            )
        )
        self._kvcr._next_fill_handle -= 1

    def fetch(
        self,
        op_handle: OpHandle,
        keys: Collection[BlockKey],
        sources: Mapping[BlockKey, CacheTier],
        request_id: str | None,
        deadline: float,
        *,
        hints: object | None,
        layout: tuple[str, ...],
        evict_on_finish: bool,
        key_layout: tuple[str, ...],
        named_source: "_NamedSource | None" = None,
        results: dict[BlockKey, OpEntryResult] | None = None,
    ) -> dict[BlockKey, list[_TransferRef]]:
        ordered_keys = tuple(dict.fromkeys(keys))
        if not ordered_keys:
            self._kvcr._complete(op_handle, {})
            return {}
        op = _PendingResidencyOp(
            op_id=("fetch", op_handle),
            keys=frozenset(ordered_keys),
            deadline=deadline,
            claim_on_ready=True,
            evict_on_finish=evict_on_finish,
            request_id=request_id,
            requested_layout=layout,
            key_layout=key_layout,
            fill_sources=sources,
            hints=hints,
            named_source=named_source,
            results=results if results is not None else {},
        )
        self._pending_residency_ops[op.op_id] = op
        self._admit(op)
        destinations = {}
        now = self._kvcr._clock()
        for key in ordered_keys:
            refs = self._prepare_fetch(op, key, now)
            if refs:
                destinations[key] = refs
        self._finish_residency_if_ready(op)
        return destinations

    def _fail_fetch(
        self,
        op: _PendingResidencyOp,
        key: BlockKey,
        record: "_BlockRecord",
        result: OpEntryResult = _FAILED_RESULT,
    ) -> None:
        # A failed key must not pin a slot until its batch finishes. Detach
        # before waking waiters. Native writers retain their own claims.
        op.results[key] = result
        op.remote_fill_keys.discard(key)
        record.discard_in_flight_op(op.op_id)
        self._kvcr._prune_block_record(key)
        if key in op.claimed_keys:
            op.claimed_keys.remove(key)
            self._pools._release_claim(key, record, record.local_dram)

    def _prepare_fetch(
        self, op: _PendingResidencyOp, key: BlockKey, now: float, *, retry: bool = False
    ) -> list[_TransferRef] | None:
        """Return destinations for batching or submit a single retry directly."""
        if not op.can_start(key):
            return None
        layout = op.requested_layout
        record = self._kvcr._block_record(key)
        named = op.named_source
        source_hash = named.block_hashes[key] if named and named.block_hashes else None
        if (
            source_hash is not None
            and self._get_router_hash(key, record, source_hash) != source_hash
        ):
            self._fail_fetch(op, key, record)
            return None
        residency = record.local_dram
        source = op.fill_sources.get(key)
        rejected = None
        if source is CacheTier.REMOTE_G2 and named is None:
            remote = self._kvcr._remote_fw_dram
            rejected = remote.rejected_layout(key, op.request_id)
        waiting = False
        if residency is None:
            # Avoid spilling a victim for a fill that can no longer start.
            if (
                source is None
                or (source is CacheTier.G3 and record.readable_g3 is None)
                or self._kvcr._clock() >= op.deadline
            ):
                self._fail_fetch(op, key, record)
                return None
            if rejected and rejected == (op.full_layout, layout):
                self._fail_fetch(op, key, record, remote.remembered_fetch_miss(key))
                return None
            waiting = self._reserve_fill(key, op, source)
            residency = record.local_dram
            if not op.can_start(key):
                return None
        if residency is None or residency.state is _LocalDramState.DISCARDING:
            # Reservation callbacks can withdraw the source before we even queue.
            if source is CacheTier.G3 and record.readable_g3 is None:
                if waiting:
                    self._pools.capacity_satisfied(op.op_id, key)
                self._fail_fetch(op, key, record)
            elif waiting or (residency is not None and source is not None):
                self._enqueue_capacity_waiter(op, key)
            else:
                self._fail_fetch(op, key, record)
            if waiting:
                # A pressure callback can poll the spill to completion. Register
                # the waiter (or settle a withdrawn source) before calling out.
                self._pools._update_capacity_pressure()
            return None
        if (
            op.key_layout != residency.key_layout
            and op.matched_layout != residency.key_layout
        ):
            if op.full_layout != residency.full_layout:
                self._fail_fetch(op, key, record)
                return None
            op.matched_layout = residency.key_layout
        indices = _layout_indices(
            residency.layout, layout, indices_by_label=residency.indices_by_label
        )
        if indices is None:
            self._fail_fetch(op, key, record)
        elif not residency.pending_labels or residency.pending_labels.isdisjoint(
            layout
        ):
            ready = [residency.slots[index] for index in indices]
            record.note_access(now)
            op.results[key] = self._pools._new_public_claim(key, residency, slots=ready)
            if record.block_hash is None and source_hash is not None:
                # Normal deposits and peer fills already record the hash.
                # Backfill it defensively on a cache hit.
                record.block_hash = source_hash
                self._pools._residency_observer(key, record)
                self._kvcr._update_block_hash_index(key, record)
            if (
                named is not None
                and named.move_keys is not None
                and key in named.move_keys
            ):
                named.move_keys.remove(key)
                named.cached_keys.append(key)
        else:
            if key not in op.claimed_keys:
                self._pools._acquire_claim(key, residency)
                op.claimed_keys.add(key)
            if source is None or residency.remote_indices is not None:
                return None
            evicting = source is CacheTier.REMOTE_G2 and op.evict_on_finish
            if residency.pending_deposits and evicting:
                # Source removal requires every piece outside this write to be ready.
                return None
            # One remote fill owns these destinations until its native terminal.
            missing = [
                index
                for index in indices
                if residency.slots[index][0] in residency.pending_labels
                and not residency.writers[index]
            ]
            if not missing:
                return None
            # Joining an existing writer is safe even after source withdrawal.
            if self._kvcr._clock() >= op.deadline or (
                source is CacheTier.G3 and record.readable_g3 is None
            ):
                self._fail_fetch(op, key, record)
                return None
            if rejected and rejected == (
                op.full_layout,
                tuple(residency.slots[i][0] for i in missing),
            ):
                self._fail_fetch(op, key, record, remote.remembered_fetch_miss(key))
                return None
            refs = self._pools._descriptors([residency.slots[i] for i in missing])
            if retry:
                # The waiter already holds a claim. Handle rejection before adding
                # a writer so it cannot recursively wake the other waiters.
                failure = self._kvcr._start_local_fill(
                    source,
                    {key: refs},
                    op.request_id,
                    op.deadline,
                    evict_on_finish=op.evict_on_finish,
                    named_source=named,
                )
                if failure is not None:
                    self._fail_fetch(op, key, record, failure)
                    return None
            residency.remote_indices = tuple(missing)
            for index in missing:
                residency.writers[index] += 1
            residency.claim_count += 1
            op.remote_fill_keys.add(key)
            if not retry:
                return refs
        return None

    def complete_fill(
        self,
        keys: Collection[BlockKey],
        *,
        success: bool,
        failures: Mapping[BlockKey, OpEntryResult] | None = None,
    ) -> list[BlockKey]:
        ordered_keys = tuple(keys)
        indices = []
        for key in ordered_keys:
            record = self._kvcr._block_record_map.get(key)
            residency = record.local_dram if record is not None else None
            if residency is None or residency.remote_indices is None:
                raise RuntimeError(f"local DRAM fill state lost for {key!r}")
            indices.append(residency.remote_indices)
        return self._apply_fill_result(
            ordered_keys,
            tuple(indices),
            success,
            CacheTier.REMOTE_G2,
            failures=failures,
        )

    def deliver(
        self,
        op_handle: OpHandle,
        blocks: Mapping[BlockKey, list[_TransferRef] | _DeliveryRow],
        *,
        deadline: float,
    ) -> None:
        op = _PendingDeliverOp(
            op_id=("local_deliver", op_handle),
            keys=frozenset(blocks),
            deadline=deadline,
            destinations=blocks,
        )
        self._pending_deliver_ops[op.op_id] = op
        self._kvcr._add_block_dependencies(op, new_operation=True)
        self._start_deliveries(op, blocks)

    def discard_fill(
        self,
        keys: Collection[BlockKey],
        failures: Mapping[BlockKey, OpEntryResult] | None = None,
    ) -> None:
        """Abandon remote fills; ``failures`` is what their waiters are told."""
        failures = failures or {}
        state = self._pools._source_state
        residency_ops: dict[_OpId, _PendingResidencyOp] = {}
        deliver_ops: dict[_OpId, _PendingDeliverOp] = {}
        for key in dict.fromkeys(keys):
            record = self._kvcr._block_record_map.get(key)
            residency = record.local_dram if record is not None else None
            if (
                record is None
                or residency is None
                or (
                    residency.remote_indices is None
                    and residency.state
                    not in (_LocalDramState.FILLING, _LocalDramState.DISCARDING)
                )
            ):
                raise RuntimeError(f"local DRAM fill state lost for {key!r}")
            if residency.remote_indices is None or (
                residency.state is _LocalDramState.FILLING
                and not residency.pending_deposits
            ):
                with state.lock:
                    if self._kvcr.framework_control is not None:
                        state.index[key] = None
                    residency.state = _LocalDramState.DISCARDING
            # Discarding the reservation affects every waiter, even for other pieces.
            abandoned = None
            if residency.remote_indices is not None:
                residency.remote_cancelled = True
                if residency.state is not _LocalDramState.DISCARDING:
                    abandoned = residency.pending_pieces(residency.remote_indices)
            for op_id in record.active_op_ids:
                residency_op = self._pending_residency_ops.get(op_id)
                if (
                    residency_op is not None
                    and key in residency_op.keys
                    and (
                        key not in residency_op.results
                        or key in residency_op.active_keys
                    )
                    # Capacity waiters never owned this fill, and the slot it
                    # holds is exactly what they are queued for.
                    and key not in residency_op.capacity_waiters
                    and (
                        abandoned is None
                        or (
                            residency_op.sources is None
                            and not abandoned.isdisjoint(residency_op.requested_layout)
                        )
                    )
                ):
                    # Every waiter here was waiting on the abandoned fill.
                    failure = failures.get(key, _FAILED_RESULT)
                    if residency_op.sources is None:
                        self._fail_fetch(residency_op, key, record, failure)
                    else:
                        residency_op.results[key] = failure
                        residency_op.active_keys.discard(key)
                    residency_ops[op_id] = residency_op
                deliver_op = self._pending_deliver_ops.get(op_id)
                if (
                    deliver_op is not None
                    and key in deliver_op.keys
                    and key not in deliver_op.results
                    and residency.state is _LocalDramState.DISCARDING
                ):
                    deliver_op.results[key] = failures.get(key, _FAILED_RESULT)
                    deliver_ops[op_id] = deliver_op

        for residency_op in residency_ops.values():
            self._finish_residency_if_ready(residency_op)
        for deliver_op in deliver_ops.values():
            self._finish_deliver_if_ready(deliver_op)

    def poll_main(self, items: deque[_LocalCopyOp] | None) -> None:
        self._pools._drain_source_completions()
        # Progress-side source claims defer framework callbacks to the caller.
        self._pools._update_capacity_pressure()
        while items:
            self._finish_copy(items.popleft())
        self._expire_pending_ops(self._kvcr._clock())

    def _finish_copy(self, copy: _LocalCopyOp) -> None:
        if copy.transfer_id is not None:
            if copy.deliver_op_id is None:
                # Record failure while retaining slots and any committed pieces.
                op = copy.deposit_op
                for key in copy.ordered_keys:
                    op.results[key] = _FAILED_RESULT
                if copy.uncertain:
                    op.active_keys.difference_update(copy.ordered_keys)
                self._finish_residency_if_ready(op)
            else:
                op = self._pending_deliver_ops[copy.deliver_op_id]
                for key in copy.ordered_keys:
                    op.results[key] = _FAILED_RESULT
                self._finish_deliver_if_ready(op)
            return
        if copy.started_at is not None:
            if copy.success:
                if copy.compact is not None:
                    row_bytes = sum(
                        self._kvcr._block_sizes[label.partition(":")[0]]
                        for label in copy.compact.labels
                    )
                    byte_count = row_bytes * len(copy.compact.fw_indices)
                else:
                    byte_count = self._kvcr._descriptor_bytes(copy.src_descriptors)
            else:
                byte_count = 0
            self._kvcr._record_transfer(
                "local_deliver" if copy.deliver_op_id is not None else "local_fill",
                copy.started_at,
                copy.success,
                len(copy.ordered_keys),
                byte_count,
            )
        if copy.deliver_op_id is not None:
            self._finish_delivery_copy(copy)
            return

        self._apply_fill_result(
            copy.ordered_keys,
            copy.local_indices,
            copy.success,
            CacheTier.FW_G2,
            writer=copy.deposit_op,
            dst_descriptors=(
                copy.dst_descriptors if self._kvcr.framework_control is not None else ()
            ),
        )

    def _apply_fill_result(
        self,
        ordered_keys: tuple[BlockKey, ...],
        local_indices: tuple[tuple[int, ...], ...],
        success: bool,
        source: CacheTier,
        *,
        writer: _PendingResidencyOp | None = None,
        dst_descriptors: tuple[_TransferRef, ...] = (),
        failures: Mapping[BlockKey, OpEntryResult] | None = None,
    ) -> list[BlockKey]:
        """Settle a fill; ``failures`` carries a source's per-key failure status."""
        committed: list[BlockKey] = []
        failed: list[BlockKey] = []
        affected_residency_ops: dict[_OpId, _PendingResidencyOp] = {}
        queued_deposits: dict[_OpId, list[BlockKey]] = {}
        held_writers: dict[BlockKey, tuple["_BlockRecord", _LocalDramResidency]] = {}
        affected_deliver_ops: dict[_OpId, _PendingDeliverOp] = {}
        deliver_keys: dict[_OpId, list[BlockKey]] = {}
        now = self._kvcr._clock()
        offset = 0
        for key, indices in zip(ordered_keys, local_indices):
            start = offset
            offset += len(indices)
            record = self._kvcr._block_record_map.get(key)
            residency = record.local_dram if record is not None else None
            if record is None or residency is None:
                raise RuntimeError(f"local DRAM fill state lost for {key!r}")
            was_ready = residency.state is _LocalDramState.READY
            failure = failures.get(key, _FAILED_RESULT) if failures else _FAILED_RESULT
            key_success = (
                success
                and residency.state is not _LocalDramState.DISCARDING
                and (writer is not None or not residency.remote_cancelled)
            )
            # This copy holds a writer count, so writers cannot have been settled.
            writers = cast(list[int], residency.writers)
            fill_request_id: str | None = None  # Request that started the fill.
            for index in indices:
                writers[index] -= 1
                if writers[index] < 0:
                    raise RuntimeError("local DRAM writer ownership lost")
            if writer is not None:
                writer.active_keys.discard(key)
                residency.pending_deposits -= 1
            else:
                residency.remote_indices = None
                residency.remote_cancelled = False
            pending = residency.pending_labels
            if key_success and pending:
                pending_count = len(pending)
                if len(indices) == len(residency.slots):
                    pending.clear()
                else:
                    pending.difference_update(
                        residency.slots[index][0] for index in indices
                    )
                if len(pending) < pending_count:
                    residency.state = _LocalDramState.READY
                    if not pending:
                        record.block_hash = self._get_router_hash(key, record)
                        self._kvcr._update_block_hash_index(key, record)
                        refs = None
                        if (
                            dst_descriptors
                            and len(indices) == len(residency.slots)
                            and indices == tuple(range(len(indices)))
                        ):
                            refs = dst_descriptors[start:offset]
                        self._pools._publish_source(key, residency, refs)
                    record.last_access = now
                    # An invalidated disk copy still owns its policy entry until
                    # the last reader drains. Do not admit a second one.
                    if not was_ready and record.g3 is None:
                        self._kvcr._policy.on_ingest(
                            self._kvcr._block_meta(key, record, residency.size_bytes),
                            source,
                        )
                    if not pending:
                        self._pools._residency_observer(key, record)
                        committed.append(key)
            if key_success and pending and writer is not None:
                residency.retain_partial = True
            residency.settle()
            if writer is not None:
                if key not in writer.results:
                    writer.results[key] = (
                        self._pools._new_public_claim(key, residency)
                        if key_success and writer.claim_on_ready
                        else _SUCCESS_RESULT
                        if key_success
                        else failure
                    )
                affected_residency_ops[writer.op_id] = writer
            else:
                for op_id in record.active_op_ids:
                    op = self._pending_residency_ops.get(op_id)
                    if op is not None and key in op.remote_fill_keys:
                        op.remote_fill_keys.remove(key)
                        fill_request_id = op.request_id
                        if not key_success and key not in op.results:
                            self._fail_fetch(op, key, record, failure)
                            affected_residency_ops[op_id] = op
            if not key_success:
                self._pools._release_claim(key, record, residency)
                if record.local_dram is None:
                    failed.append(key)

            failed_pieces = None
            if (
                not key_success
                and failures
                and key in failures
                and fill_request_id is not None
                and failure.reason != Reason.LAYOUT_MISMATCH.value
            ):
                # For a mismatch each waiter must check its own missing pieces.
                failed_pieces = residency.pending_pieces(indices)

            # Releasing the final claim may retire this residency and wake a waiter.
            for op_id in record.active_op_ids:
                if writer is not None and op_id == writer.op_id:
                    continue
                residency_op = self._pending_residency_ops.get(op_id)
                if (
                    residency_op is not None
                    and key in residency_op.keys
                    and key not in residency_op.results
                    and key not in residency_op.active_keys
                ):
                    if key in residency_op.capacity_waiters:
                        if (
                            not key_success
                            or now >= residency_op.deadline
                            or record.local_dram is not residency
                        ):
                            continue
                        # Another waiter filled this key. It no longer needs a slot.
                        self._cancel_capacity_wait(residency_op, key)
                    if residency_op.sources is not None:
                        # Keep the writer's claim until all joined deposits can
                        # reuse the copy, even those that don't request retention.
                        if key_success:
                            held_writers[key] = record, residency
                        queued_deposits.setdefault(op_id, []).append(key)
                        continue
                    if (
                        failed_pieces
                        and residency_op.request_id == fill_request_id
                        and not failed_pieces.isdisjoint(residency_op.requested_layout)
                    ):
                        self._fail_fetch(residency_op, key, record, failure)
                    else:
                        self._prepare_fetch(residency_op, key, now, retry=True)
                    if key in residency_op.results:
                        affected_residency_ops[op_id] = residency_op

                deliver_op = self._pending_deliver_ops.get(op_id)
                if (
                    deliver_op is not None
                    and key in deliver_op.keys
                    and key not in deliver_op.results
                ):
                    if record.local_dram is not None:
                        deliver_keys.setdefault(op_id, []).append(key)
                    else:
                        deliver_op.results[key] = failure
                    affected_deliver_ops[op_id] = deliver_op
            if key_success and key not in held_writers:
                self._pools._release_claim(key, record, residency)

        if self._kvcr._key_history_enabled:
            self._kvcr._log_key_history("ready", committed, CacheTier.LOCAL_G2)
            self._kvcr._log_key_history("fill_failed", failed, CacheTier.LOCAL_G2)
        # The capacity callback can immediately evict a newly committed key.
        self._kvcr._publish_inventory(committed, CacheTier.LOCAL_G2, removed=False)
        self._pools._update_capacity_pressure()
        for residency_op in affected_residency_ops.values():
            self._finish_residency_if_ready(residency_op)
        for op_id, keys in queued_deposits.items():
            pending = self._pending_residency_ops.get(op_id)
            if pending is not None:
                self._start_deposits(pending, keys)
        for key, (record, residency) in held_writers.items():
            self._pools._release_claim(key, record, residency)
        for op_id, deliver_op in affected_deliver_ops.items():
            self._start_deliveries(deliver_op, deliver_keys.get(op_id, ()))
        for key in failed:
            self._kvcr._prune_block_record(key)
        self._resume_capacity_waiters()
        return committed

    def _get_router_hash(
        self, key: BlockKey, record: "_BlockRecord", peer_hash: int | None = None
    ) -> int | bytes | None:
        if record.block_hash is not None:
            return record.block_hash
        for op_id in record.in_flight_ops or ():
            op = self._pending_residency_ops.get(op_id)
            if op is None or (named := op.named_source) is None:
                continue
            if named.block_hashes and key in op.claimed_keys and key not in op.results:
                return named.block_hashes[key]
        adapter = self._kvcr._key_adapter
        if adapter is None:
            return peer_hash
        try:
            block_hash = adapter.encode_to_router(key)
            if isinstance(block_hash, bytes):
                return bytes(block_hash)
            if type(block_hash) is int and -(1 << 63) <= block_hash < 1 << 64:
                return block_hash
            raise ValueError("block hash must be bytes or a MessagePack integer")
        except Exception:
            if "block_hash:encode_failed" not in _LOGGED_HINT_ISSUES:
                _LOGGED_HINT_ISSUES.add("block_hash:encode_failed")
                logger.warning("Cannot encode block hash for %r", key, exc_info=True)
            return None

    def _reserve_fill(
        self,
        key: BlockKey,
        op: _PendingResidencyOp,
        source: CacheTier,
    ) -> bool:
        """Reserve a destination if possible. Return whether capacity is pending."""
        record = self._kvcr._block_record(key)
        # G2 and G3 share one recovery layout, even when a peer supplies the fill.
        disk = record.readable_g3 or self._kvcr._retained_g3.get(key)
        if disk is not None and (disk.key_layout or disk.layout) != op.key_layout:
            return False
        layout = self._pools.slot_layout(op.requested_layout)
        decision = self._kvcr._policy.decide_ingest(
            self._kvcr._block_meta(key, record, layout.size_bytes),
            source,
            required_local=True,
            framework_hints=op.hints,
        )
        if decision[0] is PlacementAction.DROP:
            return False
        locations, evicted, waiting = self._pools._allocate_slots(layout, key, op)
        if waiting:
            return True
        if locations is not None:
            residency = _LocalDramResidency.reserve(locations, layout, op.key_layout)
            self._pools._mark_source_pending(key)
            record.local_dram = residency
            # A poll inside either callback must release this reservation on timeout.
            self._pools._acquire_claim(key, residency)
            op.claimed_keys.add(key)
        self._pools._update_capacity_pressure()
        self._kvcr._publish_dram_removals(evicted)
        return False

    def _start_deliveries(
        self, op: _PendingDeliverOp, keys: Collection[BlockKey]
    ) -> None:
        copy_keys: list[BlockKey] = []
        compact_fw_indices: list[int] = []
        compact_slot_rows: list[Sequence[tuple[str, int]]] = []
        compact_row: _DeliveryRow | None = None
        src_descriptors: list[_TransferRef] = []
        dst_descriptors: list[_TransferRef] = []
        now = self._kvcr._clock()
        previous = None
        indices = None
        for key in keys:
            if key in op.results or key in op.active_keys:
                continue
            record = self._kvcr._block_record_map.get(key)
            residency = record.local_dram if record is not None else None
            if residency is None:
                op.results[key] = _FAILED_RESULT
            elif residency.state is _LocalDramState.DISCARDING or now >= op.deadline:
                op.results[key] = _FAILED_RESULT
            else:
                destination = op.destinations[key]
                labels = (
                    destination.labels
                    if isinstance(destination, _DeliveryRow)
                    else [descriptor.label for descriptor in destination]
                )
                # Only the layout match is shared. Readiness is per key.
                match = residency.layout, labels
                if match != previous:
                    previous = match
                    indices = residency.delivery_indices(labels)
                if indices is None:
                    op.results[key] = _FAILED_RESULT
                    continue
                if key not in op.claimed_keys:
                    self._pools._acquire_claim(key, residency)
                    op.claimed_keys.add(key)
                if residency.pending_labels and not residency.pending_labels.isdisjoint(
                    labels
                ):
                    # A producer may submit the next piece after this delivery.
                    continue
                op.active_keys.add(key)
                copy_keys.append(key)
                if isinstance(destination, _DeliveryRow):
                    if compact_row is None:
                        compact_row = destination
                    compact_fw_indices.append(destination.index)
                    if isinstance(indices, slice):
                        compact_slot_rows.append(residency.slots[indices])
                    else:
                        slots = residency.slots
                        compact_slot_rows.append([slots[index] for index in indices])
                else:
                    src_descriptors.extend(self._pools.source_refs(residency, indices))
                    dst_descriptors.extend(destination)

        self._pools._update_capacity_pressure()
        if copy_keys:
            compact = None
            if compact_row is not None:
                compact = _CompactCopy(
                    compact_row.endpoint,
                    compact_row.labels,
                    tuple(compact_fw_indices),
                    tuple(compact_slot_rows),
                    deliver=True,
                )
            self._enqueue_local_copy(
                op,
                copy_keys,
                src_descriptors=tuple(src_descriptors),
                dst_descriptors=tuple(dst_descriptors),
                compact=compact,
            )
        self._finish_deliver_if_ready(op)

    def _finish_delivery_copy(self, copy: _LocalCopyOp) -> None:
        if copy.deliver_op_id is None:
            raise RuntimeError("local delivery has no owning operation")
        op = self._pending_deliver_ops.get(copy.deliver_op_id)
        now = self._kvcr._clock() if copy.success else None
        for key in copy.ordered_keys:
            record = self._kvcr._block_record_map.get(key)
            residency = record.local_dram if record is not None else None
            if (
                record is None
                or residency is None
                or (op is not None and key not in op.claimed_keys)
                or residency.state is not _LocalDramState.READY
            ):
                raise RuntimeError(f"local DRAM delivery state lost for {key!r}")
            if now is not None:
                record.note_access(now)
            self._pools._release_claim(key, record, residency)
            if op is not None:
                op.claimed_keys.remove(key)
                op.active_keys.discard(key)
                op.results[key] = _SUCCESS_RESULT if copy.success else _FAILED_RESULT
        self._pools._update_capacity_pressure()
        if op is not None:
            self._finish_deliver_if_ready(op)

    def _finish_residency_if_ready(self, op: _PendingResidencyOp) -> None:
        if op.named_source is not None:
            # A move's complete local hits ask the source to drop its copies now.
            op.named_source.invalidate_cached(self._kvcr)
        if (
            len(op.results) != len(op.keys)
            or self._pending_residency_ops.get(op.op_id) is not op
            or op.active_keys
        ):
            return
        if op.op_id[0] == "fetch":
            remote_keys = self._kvcr._remote_delivery_keys.get(op.request_id)
            if remote_keys:
                # Subset fetches can leave declared pieces unavailable locally.
                remote_keys.difference_update(
                    key
                    for key, result in op.results.items()
                    if result.success
                    and self._kvcr._is_complete_local_residency(
                        self._kvcr._block_record_map[key].local_dram
                    )
                )
        for key in tuple(op.capacity_waiters):
            self._cancel_capacity_wait(op, key)
        self._pending_residency_ops.pop(op.op_id)
        claimed, op.claimed_keys = op.claimed_keys, set()
        if claimed:
            self._pools.release_sources(claimed)
        self._kvcr._remove_block_dependencies(op)
        self._kvcr._complete(cast(OpHandle, op.op_id[1]), op.results)

    def _finish_deliver_if_ready(self, op: _PendingDeliverOp) -> None:
        # Releasing claims can synchronously wake more waiters.
        if (
            len(op.results) != len(op.keys)
            or self._pending_deliver_ops.pop(op.op_id, None) is None
        ):
            return
        # Submitted copies retain their claims until native completion.
        self._pools.release_sources(op.claimed_keys - op.active_keys)
        op.claimed_keys.clear()
        self._kvcr._remove_block_dependencies(op)
        self._kvcr._complete(cast(OpHandle, op.op_id[1]), op.results)

    def _active_fill_labels(self, key: BlockKey) -> set[str]:
        """Only live writers can still satisfy a fetch past its deadline."""
        record = self._kvcr._block_record_map[key]
        local = record.local_dram
        if (
            local is None
            or local.state is _LocalDramState.DISCARDING
            or not local.pending_labels
        ):
            return set()
        labels = (
            local.pending_pieces(local.remote_indices)
            if local.remote_indices is not None and not local.remote_cancelled
            else set()
        )
        if local.pending_deposits:
            for op_id in record.in_flight_ops or ():
                op = self._pending_residency_ops.get(op_id)
                if op is not None and key in op.active_keys and key not in op.results:
                    src_labels: Iterable[str] = (
                        op.sources.labels
                        if isinstance(op.sources, _CompactDepositSources)
                        else (ref.label for ref in op.sources[key])
                    )
                    labels.update(
                        label for label in src_labels if label in local.pending_labels
                    )
        return labels

    def _expire_pending_ops(self, now: float) -> None:
        active_fills: dict[BlockKey, set[str]] = {}
        expired = []
        expired_waiters = False
        # Main expires work waiting to start; progress handles active transfer timeouts.
        for residency_op in list(self._pending_residency_ops.values()):
            if now < residency_op.deadline:
                continue
            expired.append(residency_op)
            if residency_op.op_id[0] == "deposit":
                for key in residency_op.keys - residency_op.results.keys():
                    if key not in residency_op.active_keys:
                        residency_op.results[key] = _FAILED_RESULT
                continue
            if residency_op.op_id[0] != "fetch":
                continue
            waiting_keys = residency_op.keys - residency_op.results.keys()
            for key in waiting_keys:
                if key in residency_op.results:  # A previous release can reenter poll.
                    continue
                if key not in residency_op.capacity_waiters:
                    if key not in active_fills:
                        active_fills[key] = self._active_fill_labels(key)
                    if not active_fills[key].isdisjoint(residency_op.requested_layout):
                        continue
                record = self._kvcr._block_record_map[key]
                self._fail_fetch(residency_op, key, record, _TIMEOUT_RESULT)

        for residency_op in expired:
            for key in tuple(residency_op.capacity_waiters):
                self._cancel_capacity_wait(residency_op, key)
                expired_waiters = True
            self._finish_residency_if_ready(residency_op)
        expired_spills = self._pools.expire_capacity_evictions(now)
        if self._capacity_waiters and (expired_spills or expired_waiters):
            self._resume_capacity_waiters()

        for deliver_op in list(self._pending_deliver_ops.values()):
            if now < deliver_op.deadline:
                continue
            waiting_keys = (
                deliver_op.keys - deliver_op.results.keys() - deliver_op.active_keys
            )
            for key in waiting_keys:
                deliver_op.results[key] = _FAILED_RESULT
            self._finish_deliver_if_ready(deliver_op)

    def _enqueue_capacity_waiter(self, op: _PendingResidencyOp, key: BlockKey) -> None:
        if key in op.capacity_waiters:
            raise RuntimeError(f"duplicate local capacity waiter for {key!r}")
        self._capacity_waiters[op.op_id, key] = op
        op.capacity_waiters.add(key)

    def _cancel_capacity_wait(self, op: _PendingResidencyOp, key: BlockKey) -> None:
        del self._capacity_waiters[op.op_id, key]
        op.capacity_waiters.remove(key)
        self._pools.capacity_satisfied(op.op_id, key)

    def resolve_invalidated_g3_waiters(
        self, waiters: Collection[tuple[_PendingResidencyOp, BlockKey]]
    ) -> None:
        """Recheck queued fetches after disk withdrawal so they can join a writer."""
        for op, key in waiters:
            if self._kvcr._close_started:
                return
            # A withdrawal callback may already have resumed this fetch.
            if key not in op.capacity_waiters:
                continue
            self._cancel_capacity_wait(op, key)
            self._prepare_fetch(op, key, self._kvcr._clock(), retry=True)
            if key in op.results:
                self._finish_residency_if_ready(op)
        if waiters or self._pools._retry_capacity:
            self._resume_capacity_waiters()

    def _resume_capacity_waiters(self) -> None:
        if self._kvcr._close_started:
            return
        # A callback can free a slot after this pass already tried its waiter.
        # Coalesce nested wakeups and retry without recursing into the queue.
        pools = self._pools
        pools._retry_capacity = True
        if self._resuming_capacity_waiters:
            return
        self._resuming_capacity_waiters = True
        try:
            while pools._retry_capacity and not self._kvcr._close_started:
                pools._retry_capacity = False
                self._retry_waiters_once()
                if not pools._retry_capacity:
                    pools._update_capacity_pressure()
        finally:
            self._resuming_capacity_waiters = False

    def _retry_waiters_once(self) -> None:
        self._pools._drain_source_completions()
        # One pass lets other waiters run while discarded fills retain slots.
        for _ in range(len(self._capacity_waiters)):
            # A callback can close the core or expire the remaining waiters.
            if self._kvcr._close_started or not self._capacity_waiters:
                break
            (_, key), op = self._capacity_waiters.popitem(last=False)
            op.capacity_waiters.remove(key)
            if key in op.results:
                self._pools.capacity_satisfied(op.op_id, key)
                continue
            now = self._kvcr._clock()
            if now >= op.deadline:
                self._pools.expire_capacity_evictions(now)
                if op.sources is None:
                    self._fail_fetch(
                        op, key, self._kvcr._block_record_map[key], _TIMEOUT_RESULT
                    )
                else:
                    op.results[key] = _FAILED_RESULT
                self._finish_residency_if_ready(op)
                continue

            residency = self._kvcr._block_record(key).local_dram
            if residency is not None and residency.state is _LocalDramState.DISCARDING:
                self._enqueue_capacity_waiter(op, key)
                continue

            if op.sources is not None:
                self._start_deposits(op, (key,))
            else:
                self._prepare_fetch(op, key, now, retry=True)
                if key in op.results:
                    self._finish_residency_if_ready(op)
            if key not in op.capacity_waiters:
                self._pools.capacity_satisfied(op.op_id, key)
            elif self._pools._capacity_evictions and not any(
                self._pools._free_slots.values()
            ):
                # Only a foreground spill blocks eviction across all pools.
                # With just retiring readers, a later pool may have a victim.
                self._capacity_waiters.move_to_end((op.op_id, key), last=False)
                break
