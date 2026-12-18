# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Local DRAM requests, copy operations, and completion handling."""

import logging
import time
from array import array
from collections import deque
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from ..config import LocalDramOptions
from ..hints.parser import _LOGGED_HINT_ISSUES
from ..runtime.progress import (
    _DROPPED_RESULT,
    _FAILED_RESULT,
    _SUCCESS_RESULT,
    _TIMEOUT_RESULT,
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

LOCAL_COPY_STAGE_SECONDS = "kvcr_local_copy_stage_seconds"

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
    requested_layout: list[str] | None = None
    key_layout: tuple[str, ...] | None = None
    fill_sources: Mapping[BlockKey, CacheTier] = field(default_factory=dict)
    claimed_keys: set[BlockKey] = field(default_factory=set)
    named_source: "_NamedSource | None" = None


@dataclass
class _PendingDeliverOp(_Op):
    deadline: float
    destinations: Mapping[BlockKey, list[_TransferRef]]
    results: dict[BlockKey, OpEntryResult] = field(default_factory=dict)
    active_keys: set[BlockKey] = field(default_factory=set)
    claimed_keys: set[BlockKey] = field(default_factory=set)


@dataclass(frozen=True)
class _CapacityWaiter:
    op: _PendingResidencyOp
    key: BlockKey


@dataclass
class _LocalCopyOp(_ProgressOp):
    deliver_op_id: _OpId | None
    ordered_keys: tuple[BlockKey, ...]
    local_indices: tuple[tuple[int, ...], ...]
    src_descriptors: tuple[_TransferRef, ...]
    dst_descriptors: tuple[_TransferRef, ...]
    deadline: float
    abandon_deadline: float
    backend: str
    clock: _Clock = field(repr=False, compare=False)
    started_at: float | None = field(repr=False, compare=False)
    submit_started_at: float | None = field(default=None, repr=False, compare=False)
    submit_finished_at: float | None = field(default=None, repr=False, compare=False)
    completion_observed_at: float | None = field(default=None, repr=False, compare=False)
    transfer_id: int | None = None
    success: bool = False
    failure_latched: bool = False
    uncertain: bool = False
    deposit_op: _PendingResidencyOp | None = None
    byte_count: int | None = None
    pre_resolved_cuda: tuple[int, bool, np.ndarray, np.ndarray, np.ndarray] | None = (
        None
    )
    ordered_records: tuple["_BlockRecord", ...] | None = None
    uniform_report: tuple[str, tuple[str, ...], np.ndarray] | None = None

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
                self._observe_completion()
                return True, True
            if self.started_at is not None:
                self.submit_started_at = time.monotonic()
            try:
                if (
                    self.pre_resolved_cuda is not None
                    and progress._local_cuda_copier is not None
                ):
                    transfer_id, submitted = progress.submit_local_cuda_resolved(
                        self.pre_resolved_cuda,
                        remote_side_agent=progress.nixl_agent_name,
                    )
                else:
                    transfer_id, submitted = progress.submit_transfer(
                        "WRITE",
                        self.src_descriptors,
                        self.dst_descriptors,
                        remote_side_agent=progress.nixl_agent_name,
                        backend=self.backend,
                    )
                self.transfer_id = transfer_id
                self.failure_latched = not submitted
                if not submitted:
                    logger.debug(
                        "KVCR_EVENT local_copy_submit_failed op=%s", self.op_id
                    )
                observed_work = True
            except Exception:
                logger.warning("KVCR local transfer submission failed", exc_info=True)
                self._observe_completion()
                return True, True
            finally:
                if self.submit_started_at is not None:
                    self.submit_finished_at = (
                        self.completion_observed_at or time.monotonic()
                    )

        transfer_id = self.transfer_id
        if transfer_id is None:
            raise RuntimeError(f"KVCR local copy {self.op_id!r} lost transfer")
        if not self.failure_latched and self.clock() >= self.deadline:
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
        self._observe_completion()
        if self.uncertain:
            self._report_memory(progress, "quiesced")
        return True, True

    def _observe_completion(self) -> None:
        if self.started_at is not None:
            self.completion_observed_at = time.monotonic()

    def close(self, progress: _KVCRProgress) -> bool:
        self.failure_latched = True
        self.success = False
        return self.transfer_id is None

    def _report_memory(
        self, progress: _KVCRProgress, state: Literal["uncertain", "quiesced"]
    ) -> None:
        if self.uniform_report is not None and not self.src_descriptors and not self.dst_descriptors:
            ep, labels, elem_indices = self.uniform_report
            if self.deliver_op_id is None:
                source_blocks = {
                    key: [
                        MemoryRef(
                            end_point_name=ep,
                            label=label,
                            element_index=int(elem_idx),
                        )
                        for label in labels
                    ]
                    for key, elem_idx in zip(self.ordered_keys, elem_indices)
                }
                destination_regions: list[MemoryRef] = []
            else:
                source_blocks = None
                destination_regions = [
                    MemoryRef(
                        end_point_name=ep,
                        label=label,
                        element_index=int(elem_idx),
                    )
                    for elem_idx in elem_indices
                    for label in labels
                ]
        else:
            sources = iter(self.src_descriptors)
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
            destination_regions = [
                MemoryRef(
                    end_point_name=ref.end_point_name,
                    label=ref.label,
                    element_index=ref.element_index,
                )
                for ref in self.dst_descriptors
            ]
        progress._completed_backlog.append(
            TransferError(
                "KVCR local copy memory",
                self.op_id[1],
                state=state,
                source_blocks=source_blocks,
                source_owners=dict.fromkeys(source_blocks, "framework")
                if source_blocks is not None
                else None,
                destination_regions=destination_regions,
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
        self._backend = region.backend
        self._pending_residency_ops: dict[_OpId, _PendingResidencyOp] = {}
        self._pending_deliver_ops: dict[_OpId, _PendingDeliverOp] = {}
        self._capacity_waiters: deque[_CapacityWaiter] = deque()
        self._resuming_capacity_waiters = False
        self._abandon_grace = (
            kvcr.config.abandon_timeout_ms - kvcr.config.operation_timeout_ms
        ) / 1000

    def deposit_uniform(
        self,
        op_handle: OpHandle,
        keys: tuple[BlockKey, ...],
        labels: tuple[str, ...],
        elem_indices: np.ndarray,
        fw_meta: tuple[int, np.ndarray, np.ndarray, np.ndarray, int],
        end_point_name: str,
        *,
        no_evict: bool,
        hints: object | None,
        key_layout: tuple[str, ...] | None,
    ) -> None:
        if not keys:
            self._kvcr._complete(op_handle, {})
            return

        deadline = self._kvcr._operation_deadline()
        sources: dict[BlockKey, list[_TransferRef]] = {}
        op = _PendingResidencyOp(
            op_id=("deposit", op_handle),
            keys=frozenset(keys),
            deadline=deadline,
            claim_on_ready=no_evict,
            sources=sources,
            hints=hints,
            key_layout=key_layout,
        )
        self._pending_residency_ops[op.op_id] = op
        self._admit(op)

        device_id, fw_addrs, fw_strides, fw_sizes, total_block_bytes = fw_meta
        local_layout = key_layout if key_layout is not None else labels
        declaration = local_layout
        full_layout_match = labels == local_layout
        pools = self._pools
        dram_bases, dram_sizes, pool_names, required, pool_counts_tuple, local_size_bytes = (
            pools.resolve_dram_pool_arrays(local_layout)
        )
        k_labels = len(labels)
        full_indices = tuple(range(k_labels))
        no_retain = self._kvcr._no_retain
        adapter = self._kvcr._key_adapter
        lookup_failed = False
        now = self._kvcr._clock()
        expired = now >= op.deadline
        discarding = _LocalDramState.DISCARDING
        filling = _LocalDramState.FILLING
        block_record = self._kvcr._block_record
        block_meta = self._kvcr._block_meta
        decide_ingest = self._kvcr._policy.decide_ingest
        allocate_fast = pools._allocate_slots_fast
        mark_source_pending = pools._mark_source_pending
        drop_action = PlacementAction.DROP
        fw_g2 = CacheTier.FW_G2
        results = op.results
        active_keys = op.active_keys
        op_keys = op.keys

        copy_keys: list[BlockKey] = []
        copy_indices: list[tuple[int, ...]] = []
        ok_pos: list[int] = []
        slot_chunks: list[bytes] = []
        evicted: list[BlockKey] = []
        slow_keys: list[BlockKey] = []

        for idx, key in enumerate(keys):
            if expired:
                results[key] = _FAILED_RESULT
                continue
            record = block_record(key)
            residency = record.local_dram
            if residency is not None:
                if (
                    residency.state is discarding
                    or residency.retire_on_release
                    or key_layout is not None
                    and residency.key_layout != key_layout
                ):
                    results[key] = _FAILED_RESULT
                    continue
                # Existing residency (complete hit or partial fill): populate lazily & defer to standard path.
                elem_idx = int(elem_indices[idx])
                sources[key] = [
                    _TransferRef(end_point_name, elem_idx, lbl) for lbl in labels
                ]
                slow_keys.append(key)
                continue

            if no_retain and adapter is not None and not no_evict:
                marked = False
                try:
                    marked = adapter.encode_to_router(key) in no_retain
                except Exception:
                    if not lookup_failed:
                        lookup_failed = True
                        logger.warning(
                            "KVCR no_retain lookup failed: %r", key, exc_info=True
                        )
                if marked:
                    results[key] = _DROPPED_RESULT
                    continue

            decision = decide_ingest(
                block_meta(key, record, local_size_bytes),
                fw_g2,
                required_local=no_evict,
                framework_hints=hints,
            )
            if decision[0] is drop_action:
                results[key] = _DROPPED_RESULT
                continue

            if not full_layout_match:
                elem_idx = int(elem_indices[idx])
                sources[key] = [
                    _TransferRef(end_point_name, elem_idx, lbl) for lbl in labels
                ]
                slow_keys.append(key)
                continue

            locations, slot_idxs, evicted_keys, eviction_pending = allocate_fast(
                local_layout, pool_names, required, op_keys, op.deadline
            )
            if evicted_keys:
                evicted.extend(evicted_keys)
            if locations is None or slot_idxs is None:
                if eviction_pending:
                    elem_idx = int(elem_indices[idx])
                    sources[key] = [
                        _TransferRef(end_point_name, elem_idx, lbl) for lbl in labels
                    ]
                    self._enqueue_capacity_waiter(op, key)
                else:
                    results[key] = _FAILED_RESULT
                continue

            slot_bytes = slot_idxs.tobytes()
            residency = _LocalDramResidency(
                locations,
                filling,
                claim_count=1,
                key_layout=declaration,
                pending_deposits=1,
                writers=[1] * k_labels,
                _layout=local_layout,
                _pool_counts=pool_counts_tuple,
                _cached_size=local_size_bytes,
                _slot_bytes=slot_bytes,
            )
            mark_source_pending(key)
            record.local_dram = residency
            active_keys.add(key)
            copy_keys.append(key)
            copy_indices.append(full_indices)
            ok_pos.append(idx)
            slot_chunks.append(slot_bytes)

        pools._update_capacity_pressure()
        if evicted:
            self._kvcr._publish_inventory(evicted, CacheTier.LOCAL_G2, removed=True)
        if copy_keys:
            n_ok = len(copy_keys)
            ok_elems = (
                elem_indices
                if n_ok == len(keys)
                else elem_indices[ok_pos]
            )
            dram_slots = np.frombuffer(b"".join(slot_chunks), dtype=np.uint64).reshape(
                n_ok, k_labels
            )
            src_addrs = (
                fw_addrs[None, :]
                + ok_elems.astype(np.uint64)[:, None] * fw_strides[None, :]
            ).ravel()
            dst_addrs = (
                dram_bases[None, :] + dram_slots * dram_sizes[None, :]
            ).ravel()
            sizes = (
                np.broadcast_to(fw_sizes[None, :], (n_ok, k_labels)).ravel().copy()
            )
            self._kvcr._progress.submit(
                _LocalCopyOp(
                    op_id=("local_copy", self._kvcr._next_fill_handle),
                    keys=frozenset(copy_keys),
                    deliver_op_id=None,
                    ordered_keys=tuple(copy_keys),
                    local_indices=tuple(copy_indices),
                    src_descriptors=(),
                    dst_descriptors=(),
                    deadline=op.deadline,
                    abandon_deadline=op.deadline + self._abandon_grace,
                    backend=self._backend,
                    clock=self._kvcr._clock,
                    started_at=self._kvcr._timer(),
                    deposit_op=op,
                    byte_count=n_ok * total_block_bytes,
                    pre_resolved_cuda=(device_id, False, dst_addrs, src_addrs, sizes),
                    uniform_report=(end_point_name, labels, ok_elems),
                )
            )
            self._kvcr._next_fill_handle -= 1
        if slow_keys:
            self._start_deposits(op, slow_keys)
        else:
            self._finish_residency_if_ready(op)

    def deposit(
        self,
        op_handle: OpHandle,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        *,
        no_evict: bool,
        hints: object | None,
        key_layout: tuple[str, ...] | None,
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
        self, op: _PendingResidencyOp, keys: Collection[BlockKey]
    ) -> None:
        if op.sources is None:
            raise RuntimeError("deposit has no source descriptors")
        copy_keys: list[BlockKey] = []
        copy_indices: list[tuple[int, ...]] = []
        src_descriptors: list[_TransferRef] = []
        dst_descriptors: list[_TransferRef] = []
        evicted: list[BlockKey] = []
        declared_local = list(op.key_layout) if op.key_layout is not None else None
        no_retain = self._kvcr._no_retain
        adapter = self._kvcr._key_adapter
        lookup_failed = False
        for key in keys:
            if key in op.results or key in op.capacity_waiters or key in op.active_keys:
                continue
            if self._kvcr._clock() >= op.deadline:
                op.results[key] = _FAILED_RESULT
                continue
            sources = op.sources[key]
            layout = [descriptor.label for descriptor in sources]
            record = self._kvcr._block_record(key)
            residency = record.local_dram
            full_deposit = False
            if residency is not None:
                if (
                    residency.state is _LocalDramState.DISCARDING
                    or residency.retire_on_release
                    or op.key_layout is not None
                    and residency.key_layout != op.key_layout
                ):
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
                declaration = op.key_layout or tuple(layout)
                local_layout = declared_local if declared_local is not None else layout
                size_bytes = sum(
                    self._pools._regions[label.partition(":")[0]][2]
                    for label in local_layout
                )
                decision = self._kvcr._policy.decide_ingest(
                    self._kvcr._block_meta(key, record, size_bytes),
                    CacheTier.FW_G2,
                    required_local=op.claim_on_ready,
                    framework_hints=op.hints,
                )
                if decision[0] is PlacementAction.DROP:
                    op.results[key] = _DROPPED_RESULT
                    continue
                locations, evicted_keys, eviction_pending = self._pools._allocate_slots(
                    local_layout, op.keys, op.deadline
                )
                evicted.extend(evicted_keys)
                if locations is None:
                    if eviction_pending:
                        self._enqueue_capacity_waiter(op, key)
                    else:
                        op.results[key] = _FAILED_RESULT
                    continue
                full_deposit = layout == local_layout
                residency = _LocalDramResidency(
                    locations,
                    _LocalDramState.FILLING,
                    key_layout=declaration,
                    writers=[1 if full_deposit else 0] * len(locations),
                )
                self._pools._mark_source_pending(key)
                record.local_dram = residency
            if full_deposit:
                selected_slots = residency.slots
                selected_indices = tuple(range(len(selected_slots)))
                src_descriptors.extend(sources)
            else:
                residency.prepare_label_index()
                indices = _layout_indices(
                    residency.layout,
                    layout,
                    indices_by_label=residency.indices_by_label,
                )
                if indices is None:
                    op.results[key] = _FAILED_RESULT
                    continue
                pending = residency.pending_labels or ()
                selected_indices = tuple(
                    index for index in indices if residency.slots[index][0] in pending
                )
                if not selected_indices:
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
                self._pools._remove_evictable(key, residency)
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
            copy_keys.append(key)
            copy_indices.append(selected_indices)
            dst_descriptors.extend(self._pools._descriptors(selected_slots))

        self._pools._update_capacity_pressure()
        self._kvcr._publish_inventory(evicted, CacheTier.LOCAL_G2, removed=True)
        self._finish_residency_if_ready(op)
        if copy_keys:
            self._kvcr._progress.submit(
                _LocalCopyOp(
                    op_id=("local_copy", self._kvcr._next_fill_handle),
                    keys=frozenset(copy_keys),
                    deliver_op_id=None,
                    ordered_keys=tuple(copy_keys),
                    local_indices=tuple(copy_indices),
                    src_descriptors=tuple(src_descriptors),
                    dst_descriptors=tuple(dst_descriptors),
                    deadline=op.deadline,
                    abandon_deadline=op.deadline + self._abandon_grace,
                    backend=self._backend,
                    clock=self._kvcr._clock,
                    started_at=self._kvcr._timer(),
                    deposit_op=op,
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
        layout: list[str],
        evict_on_finish: bool,
        key_layout: tuple[str, ...] | None = None,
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
        for key in ordered_keys:
            refs = self._prepare_fetch(op, key)
            if refs:
                destinations[key] = refs
        self._finish_residency_if_ready(op)
        return destinations

    def _prepare_fetch(
        self, op: _PendingResidencyOp, key: BlockKey
    ) -> list[_TransferRef] | None:
        if key in op.results:
            return None
        layout = op.requested_layout
        record = self._kvcr._block_record(key)
        named = op.named_source
        source_hash = named.block_hashes[key] if named and named.block_hashes else None
        if (
            source_hash is not None
            and self._get_router_hash(key, record, source_hash) != source_hash
        ):
            op.results[key] = _FAILED_RESULT
            return None
        residency = record.local_dram
        source = op.fill_sources.get(key)
        if residency is not None and residency.state is _LocalDramState.DISCARDING:
            if source is not None:
                self._enqueue_capacity_waiter(op, key)
            else:
                op.results[key] = _FAILED_RESULT
            return None
        if residency is None:
            if source is None or self._kvcr._clock() >= op.deadline:
                op.results[key] = _FAILED_RESULT
                return None
            reserved, waiting = self._reserve_fill(key, op, source)
            if not reserved:
                if waiting:
                    self._enqueue_capacity_waiter(op, key)
                else:
                    op.results[key] = _FAILED_RESULT
                return None
            residency = record.local_dram
        elif op.key_layout is not None and op.key_layout != residency.key_layout:
            op.results[key] = _FAILED_RESULT
            return None
        residency.prepare_label_index()
        indices = _layout_indices(
            residency.layout, layout, indices_by_label=residency.indices_by_label
        )
        if indices is None:
            op.results[key] = _FAILED_RESULT
        elif not residency.pending_labels or residency.pending_labels.isdisjoint(
            layout
        ):
            ready = [residency.slots[index] for index in indices]
            self._kvcr._record_access((key,))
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
            if missing and self._kvcr._clock() >= op.deadline:
                # Expired while waiting: do not start a fill that cannot finish.
                op.results[key] = _FAILED_RESULT
            elif missing:
                self._pools._remove_evictable(key, residency)
                residency.remote_indices = tuple(missing)
                for index in missing:
                    residency.writers[index] += 1
                residency.claim_count += 1
                op.remote_fill_keys.add(key)
                return self._pools._descriptors(
                    [residency.slots[index] for index in missing]
                )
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

    def deliver_uniform(
        self,
        op_handle: OpHandle,
        keys: tuple[BlockKey, ...],
        records_list: list["_BlockRecord"],
        labels: tuple[str, ...],
        elem_indices: np.ndarray,
        fw_meta: tuple[int, np.ndarray, np.ndarray, np.ndarray, int],
        end_point_name: str,
        *,
        deadline: float,
        key_set: frozenset[BlockKey] | None = None,
    ) -> None:
        op_id: _OpId = ("local_deliver", op_handle)
        if key_set is None:
            key_set = frozenset(keys)
        destinations: dict[BlockKey, list[_TransferRef]] = {}
        op = _PendingDeliverOp(
            op_id=op_id,
            keys=key_set,
            deadline=deadline,
            destinations=destinations,
        )
        self._pending_deliver_ops[op_id] = op
        self._kvcr._outstanding_operations += 1

        device_id, fw_addrs, fw_strides, fw_sizes, total_block_bytes = fw_meta
        pools = self._pools
        dram_bases, dram_sizes, _, _, _, _ = pools.resolve_dram_pool_arrays(labels)
        resolve_layout_indices = pools.resolve_layout_indices
        discarding = _LocalDramState.DISCARDING
        now = self._kvcr._clock()
        expired = now >= deadline
        results = op.results
        k_labels = len(labels)

        all_copied = True
        copy_keys: list[BlockKey] = []
        copy_records: list[_BlockRecord] = []
        ok_pos: list[int] = []
        slot_chunks: list[bytes] = []
        to_claim: list[tuple[BlockKey, _LocalDramResidency]] = []

        prev_layout: tuple[str, ...] | None = None
        prev_indices: slice | tuple[int, ...] | None = None
        prev_is_slice = False
        prev_b_start = 0
        prev_b_stop = 0

        for idx, (key, record) in enumerate(zip(keys, records_list)):
            ops = record.in_flight_ops
            if ops is None:
                record.in_flight_ops = {op_id}
            else:
                ops.add(op_id)
            residency = record.local_dram
            if residency is None or residency.state is discarding or expired:
                if all_copied:
                    all_copied = False
                    copy_keys = list(keys[:idx])
                    copy_records = list(records_list[:idx])
                    ok_pos = list(range(idx))
                    op.claimed_keys.update(copy_keys)
                    op.active_keys.update(copy_keys)
                results[key] = _FAILED_RESULT
                continue
            pending = residency.pending_labels
            r_layout = residency._layout
            if (
                pending is None
                and r_layout is not None
                and (r_layout is prev_layout or r_layout == prev_layout)
            ):
                indices = prev_indices
                is_slice = prev_is_slice
                b_start = prev_b_start
                b_stop = prev_b_stop
            else:
                indices = resolve_layout_indices(residency, labels)
                is_slice = type(indices) is slice
                if is_slice:
                    b_start = indices.start * 8  # type: ignore[union-attr]
                    b_stop = indices.stop * 8  # type: ignore[union-attr]
                else:
                    b_start = 0
                    b_stop = 0
                if pending is None:
                    prev_layout = residency.layout
                    prev_indices = indices
                    prev_is_slice = is_slice
                    prev_b_start = b_start
                    prev_b_stop = b_stop
                elif indices is not None and not pending.isdisjoint(labels):
                    # Pieces exist in layout, but at least one is still filling.
                    if all_copied:
                        all_copied = False
                        copy_keys = list(keys[:idx])
                        copy_records = list(records_list[:idx])
                        ok_pos = list(range(idx))
                        op.claimed_keys.update(copy_keys)
                        op.active_keys.update(copy_keys)
                    if residency.claim_count > 0:
                        residency.claim_count += 1
                    else:
                        to_claim.append((key, residency))
                    op.claimed_keys.add(key)
                    elem_idx = int(elem_indices[idx])
                    destinations[key] = [
                        _TransferRef(end_point_name, elem_idx, lbl) for lbl in labels
                    ]
                    continue

            if indices is None:
                if all_copied:
                    all_copied = False
                    copy_keys = list(keys[:idx])
                    copy_records = list(records_list[:idx])
                    ok_pos = list(range(idx))
                    op.claimed_keys.update(copy_keys)
                    op.active_keys.update(copy_keys)
                results[key] = _FAILED_RESULT
                continue
            if residency.claim_count > 0:
                residency.claim_count += 1
            else:
                to_claim.append((key, residency))
            if not all_copied:
                op.claimed_keys.add(key)
                op.active_keys.add(key)
                copy_keys.append(key)
                copy_records.append(record)
                ok_pos.append(idx)
            if is_slice:
                sb = residency._slot_bytes
                if sb is None:
                    sb = residency.ensure_slot_bytes()
                slot_chunks.append(sb[b_start:b_stop])
            else:
                slots = residency.slots
                slot_chunks.append(
                    array("Q", (slots[i][1] for i in indices)).tobytes()  # type: ignore[union-attr]
                )

        if all_copied:
            n_ok = len(keys)
            op.claimed_keys = set(key_set)
            op.active_keys = set(key_set)
        else:
            n_ok = len(copy_keys)

        if to_claim:
            pools._acquire_claims_batch(to_claim)
            pools._update_capacity_pressure()
        if n_ok:
            ok_elems = elem_indices if all_copied else elem_indices[ok_pos]
            dram_slots = np.frombuffer(b"".join(slot_chunks), dtype=np.uint64).reshape(
                n_ok, k_labels
            )
            src_addrs = (
                dram_bases[None, :] + dram_slots * dram_sizes[None, :]
            ).ravel()
            dst_addrs = (
                fw_addrs[None, :]
                + ok_elems.astype(np.uint64)[:, None] * fw_strides[None, :]
            ).ravel()
            sizes = (
                np.broadcast_to(fw_sizes[None, :], (n_ok, k_labels)).ravel().copy()
            )
            copy_key_set = key_set if all_copied else frozenset(copy_keys)
            self._kvcr._progress.submit(
                _LocalCopyOp(
                    op_id=("local_copy", self._kvcr._next_fill_handle),
                    keys=copy_key_set,
                    deliver_op_id=op_id,
                    ordered_keys=keys if all_copied else tuple(copy_keys),
                    local_indices=(),
                    src_descriptors=(),
                    dst_descriptors=(),
                    deadline=deadline,
                    abandon_deadline=deadline + self._abandon_grace,
                    backend=self._backend,
                    clock=self._kvcr._clock,
                    started_at=self._kvcr._timer(),
                    byte_count=n_ok * total_block_bytes,
                    pre_resolved_cuda=(device_id, True, dst_addrs, src_addrs, sizes),
                    ordered_records=(
                        tuple(records_list) if all_copied else tuple(copy_records)
                    ),
                    uniform_report=(end_point_name, labels, ok_elems),
                )
            )
            self._kvcr._next_fill_handle -= 1
        self._finish_deliver_if_ready(op)

    def deliver(
        self,
        op_handle: OpHandle,
        blocks: Mapping[BlockKey, list[_TransferRef]],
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
            if residency.remote_indices is not None:
                residency.remote_cancelled = True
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
                        residency_op.sources is None
                        or residency.state is _LocalDramState.DISCARDING
                    )
                ):
                    # Every waiter here was waiting on the abandoned fill.
                    residency_op.results[key] = failures.get(key, _FAILED_RESULT)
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

    def poll_main(self, items: Collection[object]) -> list[object]:
        self._pools._drain_source_completions()
        # Progress-side source claims defer framework callbacks to the caller.
        self._pools._update_capacity_pressure()
        unhandled: list[object] = []
        for item in items:
            if isinstance(item, _LocalCopyOp):
                self._finish_copy(item)
            else:
                unhandled.append(item)
        self._expire_pending_ops(self._kvcr._clock())
        return unhandled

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
        byte_count = (
            copy.byte_count
            if copy.byte_count is not None
            else self._kvcr._descriptor_bytes(copy.src_descriptors)
        )
        scope = "local_deliver" if copy.deliver_op_id is not None else "local_fill"
        self._record_copy_stages(copy, scope)
        self._kvcr._record_transfer(
            scope,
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

    def _record_copy_stages(self, copy: _LocalCopyOp, scope: str) -> None:
        stats = self._kvcr._stats
        started = copy.started_at
        observed = copy.completion_observed_at
        if stats is None or started is None or observed is None:
            return
        result = "success" if copy.success else "failed"
        submitted = copy.submit_started_at
        queue_end = observed if submitted is None else submitted
        stats.observe_histogram(
            LOCAL_COPY_STAGE_SECONDS, queue_end - started, (scope, "queue", result)
        )
        submit_finished = copy.submit_finished_at
        if submitted is not None and submit_finished is not None:
            stats.observe_histogram(
                LOCAL_COPY_STAGE_SECONDS,
                submit_finished - submitted,
                (scope, "submit", result),
            )
            stats.observe_histogram(
                LOCAL_COPY_STAGE_SECONDS,
                observed - submit_finished,
                (scope, "wait_for_completion", result),
            )
        stats.observe_histogram(
            LOCAL_COPY_STAGE_SECONDS,
            time.monotonic() - observed,
            (scope, "completion_to_owner", result),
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
                    residency.prepare_label_index()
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
                    if not was_ready:
                        self._kvcr._on_ingest(
                            self._kvcr._block_meta(
                                key, record, self._pools._size_bytes(residency)
                            ),
                            source,
                        )
                    if not pending:
                        self._pools._residency_observer(key, record)
                        committed.append(key)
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
                            op.results[key] = failure
                            affected_residency_ops[op_id] = op
            self._pools._release_claim(key, residency)
            if record.local_dram is None:
                failed.append(key)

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
                        residency_op.capacity_waiters.remove(key)
                    if residency_op.sources is not None:
                        queued_deposits.setdefault(op_id, []).append(key)
                        continue
                    if (
                        not key_success
                        and failures
                        and key in failures
                        and residency_op.request_id is not None
                        and residency_op.request_id == fill_request_id
                    ):
                        # Same request, same hint: a retry would only see the
                        # hint this failure invalidated, so share the failure.
                        # Other requests retry with their own hint.
                        residency_op.results[key] = failure
                        affected_residency_ops[op_id] = residency_op
                        continue
                    if not self._resolve_fetch_waiter(key, residency_op):
                        continue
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

        self._pools._update_capacity_pressure()
        if self._kvcr._key_history_enabled:
            self._kvcr._log_key_history("ready", committed, CacheTier.LOCAL_G2)
            self._kvcr._log_key_history("fill_failed", failed, CacheTier.LOCAL_G2)
        self._kvcr._publish_inventory(committed, CacheTier.LOCAL_G2, removed=False)
        for residency_op in affected_residency_ops.values():
            self._finish_residency_if_ready(residency_op)
        for op_id, keys in queued_deposits.items():
            pending = self._pending_residency_ops.get(op_id)
            if pending is not None:
                self._start_deposits(pending, keys)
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

    def _resolve_fetch_waiter(
        self,
        key: BlockKey,
        residency_op: _PendingResidencyOp,
    ) -> bool:
        refs = self._prepare_fetch(residency_op, key)
        if refs:
            self._kvcr._start_local_fill(
                residency_op.fill_sources[key],
                {key: refs},
                residency_op.request_id,
                residency_op.deadline,
                evict_on_finish=residency_op.evict_on_finish,
                named_source=residency_op.named_source,
            )
        return key in residency_op.results

    def _reserve_fill(
        self,
        key: BlockKey,
        op: _PendingResidencyOp,
        source: CacheTier,
    ) -> tuple[bool, bool]:
        layout = op.requested_layout
        record = self._kvcr._block_record(key)
        size_bytes = sum(
            self._pools._regions[label.partition(":")[0]][2] for label in layout
        )
        decision = self._kvcr._policy.decide_ingest(
            self._kvcr._block_meta(key, record, size_bytes),
            source,
            required_local=True,
            framework_hints=op.hints,
        )
        if decision[0] is PlacementAction.DROP:
            return False, False
        locations, evicted, waiting = self._pools._allocate_slots(
            layout, op.keys, op.deadline
        )
        if locations is not None:
            residency = _LocalDramResidency(
                locations, _LocalDramState.FILLING, key_layout=op.key_layout
            )
            self._pools._mark_source_pending(key)
            record.local_dram = residency
        self._pools._update_capacity_pressure()
        self._kvcr._publish_inventory(evicted, CacheTier.LOCAL_G2, removed=True)
        return locations is not None, waiting

    def _start_deliveries(
        self, op: _PendingDeliverOp, keys: Collection[BlockKey]
    ) -> None:
        copy_keys: list[BlockKey] = []
        src_descriptors: list[_TransferRef] = []
        dst_descriptors: list[_TransferRef] = []
        now = self._kvcr._clock()
        expired = now >= op.deadline
        records = self._kvcr._block_record_map
        results = op.results
        active_keys = op.active_keys
        claimed_keys = op.claimed_keys
        destinations = op.destinations
        pools = self._pools
        discarding = _LocalDramState.DISCARDING
        acquire_claim = pools._acquire_claim
        resolve_layout_indices = pools.resolve_layout_indices
        extend_source_refs = pools.extend_source_refs

        prev_labels: tuple[str, ...] | None = None
        prev_len = -1
        l0 = l1 = l2 = l3 = ""
        prev_layout: tuple[str, ...] | None = None
        prev_indices: slice | tuple[int, ...] | None = None
        uniform_block_bytes: int | None = None
        total_bytes = 0
        has_prev_bytes = False
        label_sizes = self._kvcr._label_sizes
        block_sizes = self._kvcr._block_sizes
        to_claim: list[tuple[BlockKey, _LocalDramResidency]] = []
        fresh = not results and not active_keys and not claimed_keys
        items = (
            destinations.items()
            if keys is destinations
            else ((k, destinations[k]) for k in keys)
        )

        for key, dest in items:
            if not fresh and (key in results or key in active_keys):
                continue
            record = records.get(key)
            residency = record.local_dram if record is not None else None
            if residency is None or residency.state is discarding or expired:
                results[key] = _FAILED_RESULT
                continue
            # Fast check whether this block has the exact same destination labels as the previous one.
            same_labels = False
            if prev_len == len(dest):
                if prev_len == 4:
                    same_labels = (
                        dest[0].label == l0
                        and dest[1].label == l1
                        and dest[2].label == l2
                        and dest[3].label == l3
                    )
                elif prev_len == 1:
                    same_labels = dest[0].label == l0
                else:
                    same_labels = True
                    for d_ref, p_lbl in zip(dest, prev_labels):  # type: ignore[arg-type]
                        if d_ref.label != p_lbl:
                            same_labels = False
                            break
            if same_labels:
                labels_tuple = prev_labels  # type: ignore[assignment]
            else:
                labels_tuple = tuple(d_ref.label for d_ref in dest)
                prev_labels = labels_tuple
                prev_len = len(labels_tuple)
                if prev_len == 4:
                    l0, l1, l2, l3 = labels_tuple
                elif prev_len == 1:
                    l0 = labels_tuple[0]
                prev_layout = None
                prev_indices = None
                blk_b = 0
                for lbl in labels_tuple:
                    sz = label_sizes.get(lbl)
                    if sz is None:
                        sz = block_sizes[lbl.partition(":")[0]]
                        label_sizes[lbl] = sz
                    blk_b += sz
                uniform_block_bytes = blk_b
                has_prev_bytes = True

            pending = residency.pending_labels
            r_layout = residency._layout
            if pending is None and r_layout is not None and r_layout == prev_layout:
                indices = prev_indices
            else:
                indices = resolve_layout_indices(residency, labels_tuple)
                if pending is None:
                    prev_layout = residency.layout
                    prev_indices = indices
                elif indices is not None and not pending.isdisjoint(labels_tuple):
                    # Pieces exist in layout, but at least one is still filling.
                    if fresh or key not in claimed_keys:
                        to_claim.append((key, residency))
                        claimed_keys.add(key)
                    continue

            if indices is None:
                results[key] = _FAILED_RESULT
                continue
            if fresh or key not in claimed_keys:
                to_claim.append((key, residency))
                claimed_keys.add(key)
            active_keys.add(key)
            copy_keys.append(key)
            cached_refs = residency.refs
            if type(cached_refs) is tuple and type(indices) is slice:
                src_descriptors.extend(cached_refs[indices])
            elif (
                type(cached_refs) is dict
                and type(indices) is slice
                and indices.start == 0
                and indices.stop == 4
                and len(cached_refs) == 4
                and len(residency.slots) == 4
            ):
                src_descriptors.extend(
                    (cached_refs[0], cached_refs[1], cached_refs[2], cached_refs[3])
                )
            else:
                extend_source_refs(residency, indices, src_descriptors)
            dst_descriptors.extend(dest)
            if has_prev_bytes:
                total_bytes += uniform_block_bytes  # type: ignore[operator]

        if to_claim:
            pools._acquire_claims_batch(to_claim)
        pools._update_capacity_pressure()
        if copy_keys:
            copy_key_set = (
                op.keys if len(copy_keys) == len(op.keys) else frozenset(copy_keys)
            )
            self._kvcr._progress.submit(
                _LocalCopyOp(
                    op_id=("local_copy", self._kvcr._next_fill_handle),
                    keys=copy_key_set,
                    deliver_op_id=op.op_id,
                    ordered_keys=tuple(copy_keys),
                    local_indices=(),  # The claim protects immutable source slots.
                    src_descriptors=tuple(src_descriptors),
                    dst_descriptors=tuple(dst_descriptors),
                    deadline=op.deadline,
                    abandon_deadline=op.deadline + self._abandon_grace,
                    backend=self._backend,
                    clock=self._kvcr._clock,
                    started_at=self._kvcr._timer(),
                    byte_count=total_bytes if has_prev_bytes else None,
                )
            )
            self._kvcr._next_fill_handle -= 1
        self._finish_deliver_if_ready(op)

    def _finish_delivery_copy(self, copy: _LocalCopyOp) -> None:
        if copy.deliver_op_id is None:
            raise RuntimeError("local delivery has no owning operation")
        op = self._pending_deliver_ops.get(copy.deliver_op_id)
        pools = self._pools
        success = copy.success
        entry_result = _SUCCESS_RESULT if success else _FAILED_RESULT
        ordered_keys = copy.ordered_keys
        if (
            op is not None
            and copy.ordered_records is not None
            and len(ordered_keys) == len(op.keys)
            and len(op.claimed_keys) == len(ordered_keys)
            and not op.results
        ):
            # Ultra-fast single-pass completion for uniform bulk local deliveries.
            pools._release_delivery_claims_fast(
                ordered_keys,
                copy.ordered_records,
                op.op_id,
                success=success,
                now=self._kvcr._clock(),
            )
            pools._update_capacity_pressure()
            op.active_keys.clear()
            op.claimed_keys.clear()
            if self._pending_deliver_ops.pop(op.op_id, None) is not None:
                self._kvcr._outstanding_operations -= 1
                self._kvcr._complete(
                    cast(OpHandle, op.op_id[1]),
                    dict.fromkeys(ordered_keys, entry_result),
                )
            return

        records = self._kvcr._block_record_map
        release_claim_record = pools._release_claim_record
        ready_state = _LocalDramState.READY
        if op is not None:
            claimed_keys = op.claimed_keys
            active_keys = op.active_keys
            results = op.results
            for key in ordered_keys:
                record = records.get(key)
                residency = record.local_dram if record is not None else None
                if (
                    residency is None
                    or key not in claimed_keys
                    or residency.state is not ready_state
                ):
                    raise RuntimeError(f"local DRAM delivery state lost for {key!r}")
            if success:
                self._kvcr._record_access(ordered_keys)
            pools._release_delivery_claims(ordered_keys, claimed_keys, all_claimed=True)
            if len(active_keys) == len(ordered_keys):
                active_keys.clear()
            else:
                active_keys.difference_update(ordered_keys)
            if not results:
                op.results = dict.fromkeys(ordered_keys, entry_result)
            else:
                results.update(dict.fromkeys(ordered_keys, entry_result))
        else:
            for key in ordered_keys:
                record = records.get(key)
                residency = record.local_dram if record is not None else None
                if residency is None or residency.state is not ready_state:
                    raise RuntimeError(f"local DRAM delivery state lost for {key!r}")
            if success:
                self._kvcr._record_access(ordered_keys)
            for key in ordered_keys:
                record = records[key]
                residency = record.local_dram
                assert residency is not None
                release_claim_record(key, record, residency)
        pools._update_capacity_pressure()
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
                remote_keys.difference_update(
                    key for key, result in op.results.items() if result.success
                )
        op.capacity_waiters.clear()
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

    def _expire_pending_ops(self, now: float) -> None:
        pending = list(self._pending_residency_ops.values())
        deposit_keys = None
        expired = []
        # Main expires work waiting to start; progress handles active transfer timeouts.
        for residency_op in pending:
            if now < residency_op.deadline:
                continue
            expired.append(residency_op)
            if residency_op.op_id[0] == "deposit":
                for key in residency_op.keys - residency_op.results.keys():
                    if key not in residency_op.active_keys:
                        residency_op.capacity_waiters.discard(key)
                        residency_op.results[key] = _FAILED_RESULT
                continue
            if residency_op.op_id[0] != "fetch":
                continue
            if deposit_keys is None:
                deposit_keys = {
                    key
                    for op in pending
                    for key in op.active_keys
                    if key not in op.results
                }
            waiting_keys = residency_op.keys - residency_op.results.keys()
            for key in waiting_keys:
                record = self._kvcr._block_record_map.get(key)
                local = record.local_dram if record is not None else None
                # Progress decides the outcome of work already in flight.
                if (
                    key not in residency_op.capacity_waiters
                    and local is not None
                    and local.state is not _LocalDramState.DISCARDING
                    and (
                        local.remote_indices is not None
                        and not local.remote_cancelled
                        or key in deposit_keys
                    )
                ):
                    continue
                residency_op.results[key] = _TIMEOUT_RESULT

        for residency_op in expired:
            self._finish_residency_if_ready(residency_op)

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
        self._capacity_waiters.append(_CapacityWaiter(op, key))
        op.capacity_waiters.add(key)

    def _resume_capacity_waiters(self) -> None:
        if self._resuming_capacity_waiters:
            return
        self._resuming_capacity_waiters = True
        try:
            self._pools._drain_source_completions()
            # One pass lets other waiters run while discarded fills retain slots.
            for _ in range(len(self._capacity_waiters)):
                waiter = self._capacity_waiters[0]
                op = waiter.op
                if (
                    waiter.key not in op.capacity_waiters
                    or self._pending_residency_ops.get(op.op_id) is not op
                ):
                    self._capacity_waiters.popleft()
                    continue
                if waiter.key in op.results:
                    self._capacity_waiters.popleft()
                    op.capacity_waiters.remove(waiter.key)
                    continue
                if self._kvcr._clock() >= op.deadline:
                    self._capacity_waiters.popleft()
                    op.capacity_waiters.remove(waiter.key)
                    op.results[waiter.key] = _FAILED_RESULT
                    self._finish_residency_if_ready(op)
                    continue

                record = self._kvcr._block_record(waiter.key)
                residency = record.local_dram
                if (
                    residency is not None
                    and residency.state is _LocalDramState.DISCARDING
                ):
                    self._capacity_waiters.rotate(-1)
                    continue

                self._capacity_waiters.popleft()
                op.capacity_waiters.remove(waiter.key)
                if op.sources is not None:
                    self._start_deposits(op, (waiter.key,))
                elif self._resolve_fetch_waiter(waiter.key, op):
                    self._finish_residency_if_ready(op)
                if waiter.key in op.capacity_waiters and not any(
                    self._pools._free_slots.values()
                ):
                    # Every pool is full. Keep the spill waiter at the head.
                    self._capacity_waiters.rotate(1)
                    break
        finally:
            self._resuming_capacity_waiters = False
            self._pools._update_capacity_pressure()
