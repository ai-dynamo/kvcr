# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""File-backed G3 residency and NIXL transfers."""

import fcntl
import logging
import os
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..config import G3Options
from ..runtime.policy_runtime import _EvictionQueue
from ..runtime.progress import (
    _FAILED_RESULT,
    _SUCCESS_RESULT,
    _KVCRProgress,
    _MemDescriptor,
    _OpId,
    _ProgressOp,
    _TransferRef,
)
from ..types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    MemoryRef,
    OpHandle,
    PlacementAction,
    PlacementDecision,
    PlacementFailure,
    TransferError,
)
from .local_dram_pools import _layout_indices, _validate_key_layout

if TYPE_CHECKING:
    from ..runtime.core import _BlockRecord, _KVCRCore

logger = logging.getLogger(__name__)


def _normalize_g3_backend_options(config: G3Options) -> dict[str, str]:
    options = dict(config.backend_options)
    if config.backend == "POSIX" and not any(
        name in options for name in ("use_uring", "use_aio", "use_posix_aio")
    ):
        options["use_aio"] = "true"
    return options


@dataclass(slots=True)
class _G3Residency:
    layout: tuple[str, ...]
    slots: tuple[int, ...]
    claim_count: int = 0
    key_layout: tuple[str, ...] | None = None
    invalidated: bool = False


_RecoveryPreflight = Callable[[BlockKey, "_BlockRecord", _G3Residency], bool]


@dataclass(frozen=True)
class _Claim:
    key: BlockKey
    residency: _G3Residency


@dataclass
class _G3TransferOp(_ProgressOp):
    kind: Literal["store", "fill", "deliver"]
    ordered_keys: tuple[BlockKey, ...]
    memory_descriptors: tuple[_MemDescriptor, ...]
    file_descriptors: tuple[_MemDescriptor, ...]
    backend: str
    deadline: float
    clock: Any = field(repr=False, compare=False)
    started_at: float | None = field(repr=False, compare=False)
    claims: tuple[_Claim, ...] = ()
    memory_refs: tuple[_TransferRef, ...] = ()
    lifecycle_handle: OpHandle | None = None
    abandon_deadline: float | None = None
    uncertain: bool = False
    transfer_id: int | None = None
    failure_latched: bool = False
    success: bool = False

    def progress(
        self, progress: _KVCRProgress, event: object | None
    ) -> tuple[bool, bool]:
        if event is not None:
            raise RuntimeError(f"unexpected G3 event: {event!r}")
        observed_work = False
        if self.transfer_id is None:
            if self.clock() >= self.deadline:
                return True, True
            try:
                transfer_id, submitted = progress.submit_transfer(
                    "WRITE" if self.kind == "store" else "READ",
                    self.memory_descriptors,
                    self.file_descriptors,
                    remote_side_agent=progress.nixl_agent_name,
                    backend=self.backend,
                )
            except Exception:
                logger.warning("KVCR G3 transfer submission failed", exc_info=True)
                return True, True
            self.transfer_id = transfer_id
            self.failure_latched = not submitted
            observed_work = True

        transfer_id = self.transfer_id
        if transfer_id is None:
            raise RuntimeError(f"G3 operation {self.op_id!r} lost its transfer")
        if not self.failure_latched and self.clock() >= self.deadline:
            self.failure_latched = True
            observed_work = True
        if self.kind == "fill" and self.failure_latched and observed_work:
            # Main fails the waiting fetches; the slots stay until the read ends.
            progress._completed_backlog.append(replace(self))
        # TODO shortcut: cached ERR retains G3 resources until process exit,
        # handle quiesced GDS_MT errors before enabling full G3 support.
        result = progress.poll_transfer(
            transfer_id,
            require_completion=True,
        )
        if result is None:
            if (
                self.failure_latched
                and not self.uncertain
                and self.abandon_deadline is not None
                and self.clock() >= self.abandon_deadline
            ):
                self.uncertain = True
                self._report_memory(progress, "uncertain")
                progress._completed_backlog.append(replace(self))
                observed_work = True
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
        if self.lifecycle_handle is None:
            raise RuntimeError("G3 delivery lost its memory lifecycle handle")
        progress._completed_backlog.append(
            TransferError(
                "KVCR G3 delivery memory",
                self.lifecycle_handle,
                state=state,
                destination_regions=[
                    MemoryRef(
                        end_point_name=ref.end_point_name,
                        label=ref.label,
                        element_index=ref.element_index,
                    )
                    for ref in self.memory_refs
                ],
                destination_owner="framework",
            )
        )


class _G3:
    """Own bounded files and the metadata needed to use them as G3 cache."""

    def __init__(self, kvcr: "_KVCRCore", config: G3Options, slot_size: int) -> None:
        page_size = os.sysconf("SC_PAGE_SIZE")
        paths = tuple(Path(path).expanduser().resolve() for path in config.paths)
        if not paths:
            raise ValueError("G3 requires at least one file path")
        if len(paths) != len(set(paths)):
            raise ValueError("G3 file paths must be unique")
        if slot_size <= 0 or slot_size % page_size:
            raise ValueError("G3 slot size must be positive and page aligned")
        slots_per_file = config.capacity_bytes_per_file // slot_size
        if slots_per_file < 1:
            raise ValueError("G3 file capacity must contain at least one complete slot")
        if not config.backend:
            raise ValueError("G3 NIXL backend must be non-empty")
        if not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in config.backend_options.items()
        ):
            raise TypeError("G3 backend options must map strings to strings")

        self._kvcr = kvcr
        self._config = config
        self._paths = paths
        self._slot_size = slot_size
        # Round down to complete slots within the per-file budget.
        self._bytes_per_file = slots_per_file * slot_size
        self._owner_fds: list[int] = []
        self._direct_fds: list[int] = []
        self._free_slots = deque(range(slots_per_file * len(paths)))
        self._evictable = _EvictionQueue()
        self._evictable_slots = 0
        self._unscored: set[BlockKey] = set()
        self._pending_stores: dict[BlockKey, _G3Residency] = {}
        self._active: dict[_OpId, _G3TransferOp] = {}
        self._file_registration: Any | None = None
        self._nixl_agent: Any | None = None
        # A no-op until something attaches: the tiers publish residency
        # changes unconditionally, and only recovery cares to hear them.
        self._residency_observer: Callable[[BlockKey, "_BlockRecord"], None] = (
            lambda key, record: None
        )
        self._recovery_preflight: _RecoveryPreflight | None = None
        try:
            self._open_files()
        except Exception:
            self._close_files()
            raise

    def observe_residency(
        self,
        observer: Callable[[BlockKey, "_BlockRecord"], None],
        *,
        recovery_preflight: _RecoveryPreflight | None = None,
    ) -> None:
        self._residency_observer = observer
        self._recovery_preflight = recovery_preflight

    @property
    def _total_slots(self) -> int:
        return len(self._paths) * self._bytes_per_file // self._slot_size

    def adopt_recovery_slots(self, records: Mapping[BlockKey, "_BlockRecord"]) -> None:
        """Validate complete per-key layouts before adopting their disk units."""
        total_slots = self._total_slots
        occupied: set[int] = set()
        for record in records.values():
            residency = record.g3
            if residency is None:
                continue
            layout = residency.layout
            declaration = residency.key_layout or layout
            if _validate_key_layout(declaration, self._kvcr._block_sizes) != layout:
                raise ValueError("invalid G3 recovery layout")
            if self._size_bytes(residency) != sum(
                self._kvcr._block_sizes[label.partition(":")[0]] for label in layout
            ):
                raise ValueError("invalid G3 recovery slots")
            for slot in residency.slots:
                if (
                    type(slot) is not int
                    or not 0 <= slot < total_slots
                    or slot in occupied
                ):
                    raise ValueError("invalid G3 recovery slots")
                occupied.add(slot)
            if (
                record.local_dram is not None
                and declaration != record.local_dram.key_layout
            ):
                raise ValueError("G3 recovery layout does not match local DRAM")
        self._free_slots = deque(
            slot for slot in range(total_slots) if slot not in occupied
        )

    def _size_bytes(self, residency: _G3Residency) -> int:
        return len(residency.slots) * self._slot_size

    def _piece_slots(self, residency: _G3Residency) -> list[tuple[int, ...]]:
        """Group disk allocation slots by logical piece, in layout order."""
        slots = residency.slots
        pieces = []
        offset = 0
        for label in residency.layout:
            pool_name = label.partition(":")[0]
            slots_per_piece = self._kvcr._block_sizes[pool_name] // self._slot_size
            pieces.append(slots[offset : offset + slots_per_piece])
            offset += slots_per_piece
        return pieces

    def _memory_chunks(self, ref: _TransferRef) -> tuple[_MemDescriptor, ...]:
        descriptor = self._kvcr._address_descriptor(ref)
        return tuple(
            _MemDescriptor(
                descriptor.mem_type,
                descriptor.addr + offset,
                self._slot_size,
                descriptor.device_Id,
            )
            for offset in range(0, descriptor.size, self._slot_size)
        )

    def rank_recovered(self, records: Mapping[BlockKey, "_BlockRecord"]) -> None:
        """Make recovered slots evictable, once the policy can score them."""
        for key, record in records.items():
            if record.g3 is not None:
                self._make_evictable(key)

    def initialize_progress(self, progress: _KVCRProgress) -> None:
        agent = progress.nixl_agent
        self._nixl_agent = agent
        backend = self._config.backend
        if backend not in agent.get_plugin_list():
            raise RuntimeError(f"NIXL {backend} plugin is not available")
        configured = _normalize_g3_backend_options(self._config)
        if backend not in getattr(agent, "backends", {}):
            agent.create_backend(backend, configured)
        elif configured and any(
            agent.get_backend_params(backend).get(key) != value
            for key, value in configured.items()
        ):
            raise ValueError(f"incompatible options for NIXL backend {backend}")
        self._file_registration = agent.register_memory(
            [(0, self._bytes_per_file, fd, "") for fd in self._direct_fds],
            "FILE",
            backends=[backend],
        )
        if self._file_registration is None:
            raise RuntimeError("failed to register G3 files")

    def close_progress(self) -> None:
        if any(op.transfer_id is not None for op in self._active.values()):
            raise RuntimeError("cannot deregister G3 files with active transfers")
        try:
            registration = self._file_registration
            if registration is not None:
                agent = self._nixl_agent
                if agent is None:
                    raise RuntimeError("G3 NIXL agent is not initialized")
                if (
                    agent.deregister_memory(
                        registration, backends=[self._config.backend]
                    )
                    is False
                ):
                    raise RuntimeError("G3 registration did not close")
                self._file_registration = None
        finally:
            self._nixl_agent = None

    def close_main(self) -> None:
        local = self._kvcr._local_dram
        for op in tuple(self._active.values()):
            if op.kind == "store":
                (key,) = op.ordered_keys
                self._rollback(key)
                if local is not None:
                    local._pools.abandon_capacity_eviction(key)
                self._kvcr._release_local_dram_sources(op.op_id)
            else:
                self._release_claims(op.claims)
            self._kvcr._remove_block_dependencies(op)
        self._active.clear()
        self._close_files()

    def is_ready(self, key: BlockKey, layout: tuple[str, ...] | None = None) -> bool:
        record = self._kvcr._block_record_map.get(key)
        disk = record.readable_g3 if record is not None else None
        return disk is not None and (
            layout is None or (disk.key_layout or disk.layout) == layout
        )

    def telemetry_state(self) -> dict[str, int]:
        total_slots = self._total_slots
        return {
            "g3_total_slots": total_slots,
            "g3_free_slots": len(self._free_slots),
            "g3_allocated_slots": total_slots - len(self._free_slots),
            "g3_evictable_slots": self._evictable_slots,
            "g3_pending_stores": len(self._pending_stores),
        }

    def resolve_eviction(
        self,
        meta: BlockMeta,
        source: CacheTier,
        decision: PlacementDecision,
        deadline: float,
    ) -> tuple[PlacementDecision, bool]:
        if source is not CacheTier.LOCAL_G2 or decision != (
            PlacementAction.MOVE_TO,
            CacheTier.G3,
        ):
            return decision, False
        key = meta.block_key
        record = self._kvcr._block_record_map.get(key)
        if record is None or record.local_dram is None:
            return (PlacementAction.KEEP, None), False
        if record.g3 is not None:
            # A later deposit cannot fall back to an older, withdrawn disk copy.
            if record.g3.invalidated:
                return (PlacementAction.KEEP, None), False
            return (PlacementAction.DROP, None), False
        if key in self._pending_stores:
            return (PlacementAction.KEEP, None), False

        # Retirement can reenter admission after the slot is freed, while
        # this operation still owns bookkeeping for the previous copy.
        op_id = ("g3_store", self._kvcr._next_fill_handle)
        self._kvcr._next_fill_handle -= 1
        sources = self._kvcr._claim_local_dram_sources(op_id, (key,))
        if key not in sources:
            return (PlacementAction.KEEP, None), False
        pools = self._kvcr._local_dram._pools
        local = sources[key]
        try:
            refs = pools.source_refs(local, slice(None))
            disk = self._start_store(op_id, key, refs, deadline)
        except Exception:
            self._recover_store_failure(op_id, key, "store failed to start")
            return (PlacementAction.KEEP, None), False
        if disk is None:
            self._recover_store_failure(op_id, key, "G3 destination unavailable")
            return (PlacementAction.KEEP, None), False
        if disk.invalidated:
            # No write was submitted. Only an existing reader can delay retirement.
            self._retire_local_sources(op_id)
            return (PlacementAction.KEEP, None), (
                record.local_dram is local and local.retire_on_release
            )
        return (PlacementAction.KEEP, None), True

    def start_fill(
        self,
        op_handle: OpHandle,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        deadline: float,
    ) -> bool:
        return self._start_read("fill", op_handle, blocks, deadline)

    def start_deliver(
        self,
        op_handle: OpHandle,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        deadline: float,
    ) -> bool:
        return self._start_read("deliver", op_handle, blocks, deadline)

    def poll_main(self, items: deque[_G3TransferOp]) -> None:
        while items:
            item = items.popleft()
            if item.kind == "fill" and item.transfer_id is not None:
                self._kvcr._discard_local_dram_fill(item.ordered_keys)
                continue
            if item.uncertain and item.transfer_id is not None:
                if item.op_id not in self._active:
                    raise RuntimeError(f"unknown uncertain G3 operation {item.op_id!r}")
                self._record_transfer(item)
                self._kvcr._complete(
                    item.op_id[1],
                    dict.fromkeys(item.ordered_keys, _FAILED_RESULT),
                )
                continue
            if self._active.pop(item.op_id, None) is not item:
                raise RuntimeError(f"unknown completed G3 operation {item.op_id!r}")
            try:
                self._finish(item)
            finally:
                self._kvcr._remove_block_dependencies(item)

    def _start_store(
        self,
        op_id: _OpId,
        key: BlockKey,
        refs: Sequence[_TransferRef],
        deadline: float,
    ) -> _G3Residency | None:
        """Return the submitted or withdrawn destination, or None on failure."""
        record = self._kvcr._block_record_map.get(key)
        if record is None or record.g3 is not None or key in self._pending_stores:
            return None
        keys = frozenset((key,))
        required = self._kvcr._descriptor_bytes(refs) // self._slot_size
        # Capacity and eviction callbacks can withdraw this spill before submission.
        disk = _G3Residency(tuple(ref.label for ref in refs), ())
        local = record.local_dram
        if local is not None and len(local.key_layout) != len(disk.layout):
            disk.key_layout = local.key_layout
        self._pending_stores[key] = disk
        slots = []
        submitted = False
        try:
            self._kvcr._local_dram._pools._update_capacity_pressure()
            if not disk.invalidated and required > len(self._free_slots):
                self._retry_unscored()
            if required <= len(self._free_slots) + self._evictable_slots:
                while not disk.invalidated and len(slots) < required:
                    if (slot := self._allocate_slot(keys)) is None:
                        break
                    slots.append(slot)
            if disk.invalidated:
                return disk
            if len(slots) != required:
                return None
            disk.slots = tuple(slots)
            preflight = self._recovery_preflight
            if preflight is not None and not preflight(key, record, disk):
                return None
            op = _G3TransferOp(
                op_id=op_id,
                keys=keys,
                kind="store",
                ordered_keys=(key,),
                memory_descriptors=tuple(
                    descriptor
                    for ref in refs
                    for descriptor in self._memory_chunks(ref)
                ),
                file_descriptors=tuple(self._descriptor(slot) for slot in slots),
                backend=self._config.backend,
                deadline=deadline,
                clock=self._kvcr._clock,
                started_at=self._kvcr._timer(),
            )
            self._submit(op)
            submitted = True
            return disk
        finally:
            if not submitted:
                del self._pending_stores[key]
                self._free_slots.extend(slots)

    def _start_read(
        self,
        kind: Literal["fill", "deliver"],
        op_handle: OpHandle,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        deadline: float,
    ) -> bool:
        claimed, rejected = self._claim(blocks)
        accepted = []
        memory_descriptors = []
        file_descriptors = []
        for claim in claimed:
            refs = blocks[claim.key]
            indices = _layout_indices(
                claim.residency.layout, [ref.label for ref in refs]
            )
            if indices is None:
                self._release_claims((claim,))
                rejected.append(claim.key)
                continue
            accepted.append(claim)
            pieces = self._piece_slots(claim.residency)
            for ref, index in zip(refs, indices, strict=True):
                memory_descriptors.extend(self._memory_chunks(ref))
                file_descriptors.extend(
                    self._descriptor(slot) for slot in pieces[index]
                )
        claims = tuple(accepted)
        # Reject an incompatible native batch before reporting individual keys.
        if len({descriptor.mem_type for descriptor in memory_descriptors}) > 1:
            self._release_claims(claims)
            return False
        # A single-key retry has no writer until submission succeeds.
        # Let the caller handle synchronous rejection without a fill callback.
        if not claims:
            return False
        if rejected:
            failures = dict.fromkeys(rejected, _FAILED_RESULT)
            if kind == "fill":
                # A reservation callback can withdraw just part of a fetch.
                self._kvcr._complete_local_dram_fill(
                    rejected, success=False, failures=failures
                )
            else:
                self._kvcr._joined_completions.setdefault(op_handle, (set(blocks), {}))
                self._kvcr._complete(op_handle, failures)
        lifecycle_handle = None
        abandon_deadline = None
        if kind == "deliver":
            lifecycle_handle = self._kvcr._next_fill_handle
            self._kvcr._next_fill_handle -= 1
            config = self._kvcr.config
            abandon_deadline = (
                deadline
                + (config.abandon_timeout_ms - config.operation_timeout_ms) / 1000
            )
        op = _G3TransferOp(
            op_id=(f"g3_{kind}", op_handle),
            keys=frozenset(item.key for item in claims),
            kind=kind,
            ordered_keys=tuple(item.key for item in claims),
            memory_descriptors=tuple(memory_descriptors),
            file_descriptors=tuple(file_descriptors),
            backend=self._config.backend,
            deadline=deadline,
            clock=self._kvcr._clock,
            started_at=self._kvcr._timer(),
            claims=claims,
            memory_refs=(
                tuple(ref for item in claims for ref in blocks[item.key])
                if kind == "deliver"
                else ()
            ),
            lifecycle_handle=lifecycle_handle,
            abandon_deadline=abandon_deadline,
        )
        self._submit(op)
        return True

    def _submit(self, op: _G3TransferOp) -> None:
        if op.op_id in self._active:
            raise RuntimeError(f"duplicate G3 operation {op.op_id!r}")
        self._active[op.op_id] = op
        self._kvcr._add_block_dependencies(op, new_operation=True)
        try:
            self._kvcr._progress.submit(op)
        except Exception:
            self._active.pop(op.op_id)
            self._kvcr._remove_block_dependencies(op)
            if op.kind != "store":
                self._release_claims(op.claims)
            raise

    def _finish(self, op: _G3TransferOp) -> None:
        if op.kind == "store":
            self._record_transfer(op)
            (key,) = op.ordered_keys
            if op.success:
                self._commit(key)
                self._retire_local_sources(op.op_id)
            else:
                self._rollback(key)
                self._recover_store_failure(op.op_id, key, "transfer failed")
            return

        if op.kind == "fill":
            local = self._kvcr._local_dram
            if local is None:
                raise RuntimeError("G3 fill completed without local DRAM")
            success = op.success and all(
                (record := self._kvcr._block_record_map.get(key)) is not None
                and record.local_dram is not None
                and record.local_dram.state.name != "DISCARDING"
                and record.local_dram.remote_indices is not None
                for key in op.ordered_keys
            )
            self._record_transfer(op, success)
            try:
                local.complete_fill(op.ordered_keys, success=success)
            finally:
                self._release_claims(op.claims)
            return

        if not op.uncertain:
            self._record_transfer(op)
        try:
            if op.success:
                self._kvcr._record_access(op.ordered_keys)
        finally:
            self._release_claims(op.claims)
        if op.uncertain:
            return
        self._kvcr._complete(
            op.op_id[1],
            dict.fromkeys(
                op.ordered_keys, _SUCCESS_RESULT if op.success else _FAILED_RESULT
            ),
        )

    def _record_transfer(self, op: _G3TransferOp, success: bool | None = None) -> None:
        self._kvcr._record_transfer(
            f"g3_{op.kind}",
            op.started_at,
            op.success if success is None else success,
            len(op.ordered_keys),
            sum(descriptor.size for descriptor in op.memory_descriptors),
        )

    def _recover_store_failure(
        self,
        op_id: _OpId,
        key: BlockKey,
        reason: str,
    ) -> None:
        record = self._kvcr._block_record_map[key]
        self._kvcr._policy.decide_recovery(
            self._kvcr._block_meta(key, record, record.local_dram.size_bytes),
            PlacementFailure(
                attempted=(PlacementAction.MOVE_TO, CacheTier.G3),
                source=CacheTier.LOCAL_G2,
                reason=reason,
                failure_count=1,
            ),
        )
        self._retire_local_sources(op_id)

    def _retire_local_sources(self, op_id: _OpId) -> None:
        sources = self._kvcr._local_dram_sources_by_op.get(op_id)
        if not sources:
            return
        local = self._kvcr._local_dram
        if local is None:
            raise RuntimeError("G3 move completed without local DRAM")
        local._pools.retire_sources(sources)
        self._kvcr._release_local_dram_sources(op_id)

    def _allocate_slot(self, protected: frozenset[BlockKey]) -> int | None:
        if self._free_slots:
            return self._free_slots.popleft()
        self._retry_unscored()
        with closing(self._evictable.candidates(protected)) as candidates:
            for key in candidates:
                record = self._kvcr._block_record_map.get(key)
                residency = record.g3 if record is not None else None
                if record is None or residency is None or residency.claim_count:
                    raise RuntimeError(f"invalid G3 eviction candidate {key!r}")
                if any(op_id[0] == "fetch" for op_id in record.in_flight_ops or ()):
                    continue
                decision = self._kvcr._policy.decide_eviction(
                    self._kvcr._block_meta(key, record, self._size_bytes(residency)),
                    CacheTier.G3,
                )
                if decision[0] is PlacementAction.KEEP or residency.claim_count:
                    continue
                if residency.invalidated:
                    return self._free_slots.popleft() if self._free_slots else None
                return self._drop(key, record, residency, reserve_slot=True)
        return None

    def invalidation_target(
        self, key: BlockKey, record: "_BlockRecord"
    ) -> _G3Residency | None:
        """Include writes whose DRAM source has already been withdrawn."""
        return record.g3 or self._pending_stores.get(key)

    def invalidate(self, keys: Collection[BlockKey]) -> None:
        """Withdraw the whole batch before a removal callback can start a read."""
        ready = []
        for key in keys:
            record = self._kvcr._block_record_map.get(key)
            if record is None:
                continue
            disk = self.invalidation_target(key, record)
            if disk is None or disk.invalidated:
                continue
            disk.invalidated = True
            if record.g3 is not disk:
                continue  # The in-flight spill owns the slots until commit or rollback.
            self._remove_evictable(key)
            if disk.claim_count:
                # The recovery mirror must stop serving this copy before the
                # final reader releases its slots, even if the owner dies.
                self._residency_observer(key, record)
            else:
                ready.append((key, record, disk))
        for key, record, disk in ready:
            self._drop(key, record, disk)
        if ready:
            self._kvcr._local_dram._pools.g3_copies_removed(key for key, _, _ in ready)

    def _drop(
        self,
        key: BlockKey,
        record: "_BlockRecord",
        residency: _G3Residency,
        *,
        reserve_slot: bool = False,
    ) -> int | None:
        """Make reclaimed slots available before inventory callbacks can reenter."""
        if reserve_slot:
            self._remove_evictable(key)
        record.g3 = None
        self._residency_observer(key, record)
        self._free_slots.extend(residency.slots)
        reserved = self._free_slots.popleft() if reserve_slot else None
        self._kvcr._on_remove(
            self._kvcr._block_meta(key, record, self._size_bytes(residency))
        )
        # A replacement published during removal supersedes this event.
        if not self.is_ready(key):
            self._kvcr._publish_inventory((key,), CacheTier.G3, removed=True)
        self._kvcr._prune_block_record(key)
        return reserved

    def _commit(self, key: BlockKey) -> None:
        disk = self._pending_stores.pop(key)
        if disk.invalidated:
            # Native writes have settled. Never advertise the stale copy.
            self._free_slots.extend(disk.slots)
            self._kvcr._publish_inventory((key,), CacheTier.G3, removed=True)
            return
        record = self._kvcr._block_record(key)
        if record.g3 is not None:
            raise RuntimeError("G3 destination became resident before commit")
        record.g3 = disk
        self._residency_observer(key, record)
        self._make_evictable(key)
        if record.readable_g3 is disk:
            self._kvcr._publish_inventory((key,), CacheTier.G3, removed=False)

    def _rollback(self, key: BlockKey) -> None:
        self._free_slots.extend(self._pending_stores.pop(key).slots)

    def _claim(self, keys: Collection[BlockKey]) -> tuple[list[_Claim], list[BlockKey]]:
        claims: list[_Claim] = []
        rejected: list[BlockKey] = []
        for key in keys:
            record = self._kvcr._block_record_map.get(key)
            residency = record.readable_g3 if record is not None else None
            if residency is None:
                rejected.append(key)
                continue
            self._remove_evictable(key)
            residency.claim_count += 1
            claims.append(_Claim(key, residency))
        return claims, rejected

    def _release_claims(self, claims: Collection[_Claim]) -> None:
        drained = []
        for claim in claims:
            record = self._kvcr._block_record_map.get(claim.key)
            if record is None or record.g3 is not claim.residency:
                raise RuntimeError(f"G3 claim lost residency for {claim.key!r}")
            if claim.residency.claim_count <= 0:
                raise RuntimeError(f"invalid G3 claim count for {claim.key!r}")
            claim.residency.claim_count -= 1
            if claim.residency.claim_count == 0:
                if claim.residency.invalidated:
                    self._drop(claim.key, record, claim.residency)
                    drained.append(claim.key)
                else:
                    self._make_evictable(claim.key)
        if drained:
            self._kvcr._local_dram._pools.g3_copies_removed(drained)

    def _make_evictable(self, key: BlockKey) -> None:
        record = self._kvcr._block_record_map.get(key)
        residency = record.readable_g3 if record is not None else None
        if record is None or residency is None or residency.claim_count:
            return
        score = self._kvcr._policy.eviction_score(
            self._kvcr._block_meta(key, record, self._size_bytes(residency)),
            CacheTier.G3,
        )
        if residency.invalidated or residency.claim_count:
            return
        if score is None:
            if self._evictable.score(key) is None:
                self._unscored.add(key)
            return
        self._unscored.discard(key)
        if self._evictable.insert(key, score):
            self._evictable_slots += len(residency.slots)

    def _remove_evictable(self, key: BlockKey) -> None:
        self._unscored.discard(key)
        if self._evictable.remove(key):
            residency = self._kvcr._block_record_map[key].g3
            self._evictable_slots -= len(residency.slots)

    def _retry_unscored(self) -> None:
        for key in tuple(self._unscored):
            self._make_evictable(key)

    def _descriptor(self, slot: int) -> _MemDescriptor:
        file_index = slot % len(self._direct_fds)
        file_slot = slot // len(self._direct_fds)
        return _MemDescriptor(
            "FILE",
            file_slot * self._slot_size,
            self._slot_size,
            self._direct_fds[file_index],
        )

    def _open_files(self) -> None:
        direct_flag = getattr(os, "O_DIRECT", 0)
        if not direct_flag:
            raise RuntimeError("G3 file storage requires O_DIRECT")
        for path in self._paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            owner = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
            try:
                if any(os.path.sameopenfile(owner, fd) for fd in self._owner_fds):
                    raise ValueError("G3 file paths must not alias the same file")
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.fchmod(owner, 0o600)
                size = os.fstat(owner).st_size
                if size == 0:
                    os.posix_fallocate(owner, 0, self._bytes_per_file)
                elif size != self._bytes_per_file:
                    raise ValueError(f"G3 file {path} has incompatible size")
                direct = os.open(path, os.O_RDWR | os.O_CLOEXEC | direct_flag)
                if not os.path.sameopenfile(owner, direct):
                    os.close(direct)
                    raise RuntimeError(f"G3 file path changed while opening: {path}")
            except Exception:
                os.close(owner)
                raise
            self._owner_fds.append(owner)
            self._direct_fds.append(direct)

    def _close_files(self) -> None:
        errors: list[OSError] = []
        for fd in (*self._direct_fds, *self._owner_fds):
            try:
                os.close(fd)
            except OSError as error:
                errors.append(error)
        self._direct_fds.clear()
        self._owner_fds.clear()
        if errors:
            raise RuntimeError(f"failed to close {len(errors)} G3 file resources")
