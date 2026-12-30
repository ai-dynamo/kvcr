# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""KVCR lifecycle and state implementation."""

import functools
import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from itertools import count, islice
from math import ceil, gcd
from typing import TYPE_CHECKING

import msgspec
import numpy as np

from ..backends.local_disk import _G3, _G3Residency, _G3TransferOp
from ..backends.local_dram import _LocalCopyOp, _LocalDram, _NamedSource
from ..backends.local_dram_pools import (
    _label_index,
    _layout_indices,
    _LocalDramResidency,
    _LocalDramState,
    _validate_key_layout,
)
from ..config import (
    KVCRBackendConfigs,
    KVCRConfig,
    TelemetryStats,
    _normalize_backend_options,
    _validate_pool_layouts,
)
from ..hints import hint_handler
from ..hints.dispatcher import HintDispatcher
from ..policy import G3LRUPolicy, LRUPolicy
from ..types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    InventoryEvent,
    MemoryRef,
    MemoryRefBatch,
    OpEntryResult,
    OpHandle,
    OpResult,
    PinHandle,
    PlacementDecision,
    QueryStatus,
    Reason,
    RecoveryMirrorError,
    RegionDescriptor,
    ReleaseHandle,
    ReleaseResult,
)
from .invalidation import _InvalidationHandler
from .policy_runtime import _PolicyInvoker
from .progress import (
    _FAILED_RESULT,
    _LAYOUT_MISMATCH_RESULT,
    _NOT_RESIDENT_RESULT,
    _SUCCESS_RESULT,
    _DeliveryRow,
    _KVCRProgress,
    _MemDescriptor,
    _Op,
    _OpId,
    _resolve_region,
    _TransferRef,
    _wait_for_wake,
)

if TYPE_CHECKING:
    from ..api import KVCRBindings
    from ..backends.remote_sources import _FwMemResidency
    from ..hints.hint_handler import _HintFetch

logger = logging.getLogger(__name__)

DURATION_METRIC = "kvcr_duration_seconds"
TRANSFER_BYTES_METRIC = "kvcr_transfer_bytes"
TRANSFER_BLOCKS_METRIC = "kvcr_transfer_blocks"
UNSERVED_BLOCKS_METRIC = "kvcr_unserved_blocks"
STATE_METRIC = "kvcr_state"

# query() results; module constants avoid two enum lookups per key.
_MISS = (QueryStatus.MISS, None)
_LOCAL_HIT = (QueryStatus.HIT, CacheTier.LOCAL_G2)
_LOCAL_FETCHING = (QueryStatus.FETCHING, CacheTier.LOCAL_G2)
_G3_FETCHABLE = (QueryStatus.FETCHABLE, CacheTier.G3)
_REMOTE_FETCHABLE = (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)

_Timer = Callable[[], float | None]
_Clock = Callable[[], float]
_RecordDuration = Callable[[str, float | None, str], None]
_RecordTransfer = Callable[[str, float | None, bool, int, int], None]
_NIXL_MEMORY_ALIASES = {"cpu": "DRAM", "cuda": "VRAM"}


def _is_batch_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray, memoryview)
    )


def _batch_indices(
    indices: Sequence[int | np.integer] | np.ndarray, count: int
) -> list[int]:
    """Snapshot plain NumPy arrays or sequences of integer scalars."""
    is_array = type(indices) is np.ndarray
    if is_array:
        if indices.ndim != 1:
            raise ValueError("element_indices must be one-dimensional")
    elif not _is_batch_sequence(indices):
        raise ValueError(
            "element_indices must be a sequence of integers or a plain 1-D NumPy array"
        )
    if len(indices) != count:
        raise ValueError("element_indices length must match keys length")
    if is_array:
        if indices.dtype.kind not in ("i", "u"):
            raise ValueError("element_indices must contain integers")
        return indices.tolist()

    values = []
    for index in indices:
        if type(index) is int:
            values.append(index)
        elif isinstance(index, np.integer) and index.dtype.kind in ("i", "u"):
            values.append(int(index))
        else:
            raise ValueError("element_indices must contain integers")
    return values


def _validate_memory_regions(regions: list[RegionDescriptor]) -> None:
    maximum = (1 << 64) - 1
    counts: dict[str, int] = {}
    ranges = defaultdict(list)
    for region in regions:
        if not isinstance(region, RegionDescriptor):
            raise ValueError("registration requires RegionDescriptor entries")
        for name, minimum in (
            ("addr", 0),
            ("size", 1),
            ("device_Id", 0),
            ("stride", 0),
            ("count", 1),
        ):
            value = getattr(region, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"registration {name} must be in uint64 range")
        if region.stride and region.stride < region.size:
            raise ValueError("registration stride must be zero or at least size")
        extent = region.size + (region.count - 1) * (region.stride or region.size)
        if region.addr + extent > maximum:
            raise ValueError("registration extent exceeds uint64 address range")
        if not isinstance(region.mem_type, str) or not region.mem_type:
            raise ValueError("registration memory type must be a non-empty string")
        if not isinstance(region.label, str):
            raise ValueError("registration name must be a pool or pool:part string")
        _, separator, part = region.label.partition(":")
        if separator and not part:
            raise ValueError("registration name must be a pool or pool:part string")
        counts[region.mem_type] = counts.get(region.mem_type, 0) + region.count
        if counts[region.mem_type] > 2**31:
            raise ValueError("registration indices exceed int32 range")
        mem_type = _NIXL_MEMORY_ALIASES.get(region.mem_type, region.mem_type)
        device = 0 if mem_type == "DRAM" else region.device_Id
        ranges[mem_type, device].append((region, region.addr + extent))

    for spans in ranges.values():
        spans.sort(key=lambda span: span[0].addr)
        for i, (left, end) in enumerate(spans):
            for j in range(i + 1, len(spans)):
                right, _ = spans[j]
                if right.addr >= end:
                    break
                # With a common stride every right element has the same
                # offset in a left row. It must fit entirely in the gap.
                if left.stride and left.stride == right.stride:
                    offset = (right.addr - left.addr) % left.stride
                    if left.size <= offset and offset + right.size <= left.stride:
                        continue
                raise ValueError(
                    "memory registrations must not overlap: "
                    f"{left.label!r} and {right.label!r}"
                )


def _noop_timer() -> None:
    return None


def _noop_record_duration(scope: str, started_at: float | None, result: str) -> None:
    return None


def _noop_record_transfer(
    scope: str,
    started_at: float | None,
    success: bool,
    block_count: int,
    byte_count: int,
) -> None:
    return None


class _BlockRecord(msgspec.Struct, gc=False):
    # Cycle-free per-block record; skip cyclic GC to avoid long framework stalls.
    # Locally pinned framework-owned G2 memory. This is never remote
    # KVCR residency and exists only while KVCR controls the pin.
    fw_mem: "_FwMemResidency | None" = None
    local_dram: _LocalDramResidency | None = None
    g3: _G3Residency | None = None
    in_flight_ops: set[_OpId] | None = None
    access_count: int = 0
    last_access: float | None = None
    position: int = -1
    # Close G2 to new reads; retain the record until existing users drain.
    pending_invalidation: bool = False
    block_hash: int | bytes | None = None

    def add_in_flight_op(self, op_id: _OpId) -> None:
        if self.in_flight_ops is None:
            self.in_flight_ops = {op_id}
        else:
            self.in_flight_ops.add(op_id)

    def discard_in_flight_op(self, op_id: _OpId) -> None:
        ops = self.in_flight_ops
        if ops is not None:
            ops.discard(op_id)
            if not ops:
                self.in_flight_ops = None

    @property
    def active_op_ids(self) -> tuple[_OpId, ...]:
        """Snapshot of in-flight op ids, safe to iterate while mutating."""
        ops = self.in_flight_ops
        return () if ops is None else tuple(ops)


class _KVCRCore:
    """KVCR lifecycle/state coordinator for memory-path backends."""

    def __init__(
        self,
        config: KVCRConfig,
        bindings: "KVCRBindings",
        backend_configs: KVCRBackendConfigs,
    ) -> None:
        self.config = config
        self.pool_layouts = list(config.pool_layouts)
        _validate_pool_layouts(self.pool_layouts)
        self._block_sizes = dict(self.pool_layouts)
        sizes = set(self._block_sizes.values())
        self._uniform_block_size = sizes.pop() if len(sizes) == 1 else None
        if self.config.operation_timeout_ms <= 0:
            raise ValueError("operation_timeout_ms must be positive")
        grace_ms = self.config.partial_delivery_grace_ms
        if type(grace_ms) is not int or grace_ms < 0:
            raise ValueError("partial_delivery_grace_ms must be a non-negative integer")
        startup_timeout_seconds = self.config.startup_timeout_seconds
        if startup_timeout_seconds is not None and (
            type(startup_timeout_seconds) is not int or startup_timeout_seconds <= 0
        ):
            raise ValueError(
                "startup_timeout_seconds must be a positive integer or None"
            )
        if self.config.abandon_timeout_ms < 2 * self.config.operation_timeout_ms:
            raise ValueError(
                "abandon_timeout_ms must be at least twice operation_timeout_ms"
            )
        if not 0 <= self.config.capacity_low_watermark_percent <= 100:
            raise ValueError("capacity_low_watermark_percent must be between 0 and 100")
        if type(self.config.register_dram_for_gpu) is not bool:
            raise ValueError("register_dram_for_gpu must be a boolean")

        self.nixl_agent_name = self.config.nixl_agent_name
        self._key_history_enabled = os.getenv(
            "KVCR_KEY_HISTORY"
        ) == "1" and logger.isEnabledFor(logging.DEBUG)
        self._key_history_sequence = 0
        self._query_diagnostics = (
            OrderedDict()
            if os.getenv("KVCR_DIAGNOSTICS") == "1"
            and logger.isEnabledFor(logging.DEBUG)
            else None
        )
        self._query_diagnostics_lock = (
            threading.Lock() if self._query_diagnostics is not None else None
        )
        self._request_pin_callback = bindings.request_pin
        self._poll_pin_results_callback = bindings.poll_pin_results
        self._release_pin_callback = bindings.release_pin
        self._cancel_pin_request_callback = bindings.cancel_pin_request
        self.framework_control = bindings.framework_control
        self._key_adapter = bindings.key_adapter
        self._inventory_sink_callback = bindings.inventory_sink
        self._capacity_needed_callback = bindings.capacity_needed_callback
        self._stats_factory = bindings.stats_factory
        local_dram_config = backend_configs.local_dram
        g3_config = backend_configs.g3
        policy = bindings.policy
        if policy is None:
            policy = G3LRUPolicy() if g3_config is not None else LRUPolicy()
        configured_tiers = set()
        if local_dram_config is not None:
            configured_tiers.add(CacheTier.LOCAL_G2)
        if g3_config is not None:
            configured_tiers.add(CacheTier.G3)
        missing_tiers = policy.required_tiers - configured_tiers
        if missing_tiers:
            names = ", ".join(sorted(tier.value for tier in missing_tiers))
            raise ValueError(f"{type(policy).__name__} requires configured {names}")
        self._policy = _PolicyInvoker(
            policy,
            (((CacheTier.LOCAL_G2, CacheTier.G3),) if g3_config is not None else ()),
        )

        # Common KVCR state tables.
        if g3_config is not None and local_dram_config is None:
            raise ValueError("G3 requires configured local DRAM")
        # Serialize caller metadata transactions with progress-side ones.
        self._state_lock = threading.RLock()
        self._block_record_map: dict[BlockKey, _BlockRecord] = {}
        self._block_hash_map: dict[int | bytes, BlockKey | set[BlockKey]] = {}
        self._retained_g3: Mapping[BlockKey, _G3Residency] = {}
        # Preserve remote selections across fetches that leave a partial copy.
        self._remote_delivery_keys: dict[str, set[BlockKey]] = {}
        self._no_retain: set[int] = set()
        self._capacity_pressure_pools: set[str] = set()
        self._capacity_check_pending = False
        self._closed = False
        self._outstanding_operations = 0
        self._framework_pin_keys: dict[PinHandle, set[BlockKey]] = {}
        self._local_dram_sources_by_op: dict[
            _OpId, dict[BlockKey, _LocalDramResidency]
        ] = {}

        self._completion_queue: list[OpResult] = []
        # Appended under the state lock, in the order residency changed; only
        # the caller's thread pops, so the sink never runs beside framework code.
        self._inventory_events: deque[InventoryEvent] = deque()
        self._resilience_errors: deque[Exception] = deque()
        self._pending_progress_items: list[object] = []
        self._background_error: Exception | None = None
        # Finished cache work waits here until progress gets the state lock.
        self._background_items: deque[object] = deque()
        self._joined_completions: dict[
            OpHandle, tuple[set[BlockKey], dict[BlockKey, OpEntryResult]]
        ] = {}
        # Both seeded from the clock rather than a constant, so a refusal sent before a
        # restart cannot complete a different operation that reused the number.
        handle_seed = time.monotonic_ns()
        # CPython advances integer count atomically across caller/progress threads.
        self._op_handles = count(handle_seed)
        self._next_fill_handle: OpHandle = OpHandle(-handle_seed)

        # Operational clock and optional telemetry clock.
        self._clock: _Clock = time.monotonic
        stats_factory = self._stats_factory if self.config.enable_telemetry else None
        telemetry_enabled = stats_factory is not None
        self._stats = stats_factory() if stats_factory is not None else None
        self._timer: _Timer = time.monotonic if telemetry_enabled else _noop_timer
        self._record_duration: _RecordDuration = (
            self._record_duration_enabled
            if telemetry_enabled
            else _noop_record_duration
        )
        self._record_transfer: _RecordTransfer = (
            self._record_transfer_enabled
            if telemetry_enabled
            else _noop_record_transfer
        )

        # Import lazily to keep the concrete backend private to KVCR setup.
        from ..backends import remote_ops
        from ..backends.dangling_ops import _log_resilience_event
        from ..backends.remote_fw_dram import _RemoteFWDram
        from ..backends.remote_sources import _SourcePinOp

        self._invalidation_handler = _InvalidationHandler(self)
        self._on_resilience_event_callback = (
            _log_resilience_event
            if bindings.on_resilience_event is None
            else bindings.on_resilience_event
        )
        self._schedule_poll_callback = bindings.schedule_poll
        self._poll_schedule_lock = threading.Lock()
        self._poll_schedule_enabled = False
        self._poll_scheduled = False
        self._in_poll = False
        self._local_dram = (
            _LocalDram(self, local_dram_config)
            if local_dram_config is not None
            else None
        )
        # Validate both owners together before opening files or registering memory.
        framework = list(backend_configs.framework_regions)
        pools = self._local_dram._pools.memory_regions if self._local_dram else ()
        _validate_memory_regions([*framework, *pools])
        framework_regions = {region.label: region for region in framework}
        if len(framework_regions) != len(framework):
            raise ValueError("framework registration names must be unique")
        if any(
            region.size != self._block_sizes.get(region.label.partition(":")[0])
            for region in framework
        ):
            raise ValueError("registration elements must match configured pool sizes")
        self._memory_regions = (framework_regions, {r.label: r for r in pools})
        self._capacity_low_watermarks = {
            name: ceil(
                length // block_size * self.config.capacity_low_watermark_percent / 100
            )
            for name, (_, length, block_size) in (
                self._local_dram._pools._regions.items()
                if self._local_dram is not None
                else ()
            )
        }
        if not any(self._capacity_low_watermarks.values()):
            self._capacity_needed_callback = None
        self._remote_fw_dram = _RemoteFWDram(self, backend_configs.remote_fw_dram)
        self._nvtx = self._remote_fw_dram._nvtx
        self._nvtx_operations = {}
        dram_backends: dict[str, dict[str, str]] = {}
        if self.framework_control is not None:
            remote_backend = backend_configs.remote_fw_dram.backend
            dram_backends[remote_backend] = _normalize_backend_options(
                backend_configs.remote_fw_dram.backend_options
            )
        local_backend = None
        if self._local_dram is not None:
            local_backend = local_dram_config.backend
            local_options = _normalize_backend_options(
                local_dram_config.backend_options
            )
            if local_backend in dram_backends:
                if local_options and local_options != dram_backends[local_backend]:
                    raise ValueError(
                        f"conflicting backend_options for shared DRAM backend "
                        f"{local_backend!r}: local_dram.backend_options must be "
                        "empty or identical to remote_fw_dram.backend_options"
                    )
            else:
                dram_backends[local_backend] = local_options
        if not dram_backends:
            raise ValueError("at least one DRAM backend must be configured")
        self._g3 = (
            _G3(
                self,
                g3_config,
                gcd(*(size for _, size in self.pool_layouts)),
            )
            if g3_config is not None and local_dram_config is not None
            else None
        )
        # Built after the backends so hint handlers can bind to them.
        self._independent_hint_handler = hint_handler._IndependentHintHandler(self)

        # Only cache work finishes on progress. Framework buffers, uncertain
        # transfers and unrecognized completions always return to the caller.
        self._finalized_on_progress = {
            remote_ops._Invalidate: lambda op: True,
            remote_ops._KeysToFetch: lambda op: True,
            _SourcePinOp: lambda op: op.g2_only,
            remote_ops._SourceWriteOp: lambda op: op.g2_only and not op.uncertain,
            remote_ops._TargetPullOp: self._remote_fw_dram.route_pull_completion,
            _G3TransferOp: lambda op: op.kind != "deliver",
            _LocalCopyOp: lambda op: op.deliver_op_id is None and not op.uncertain,
        }
        self._hints_dispatcher = HintDispatcher(self)

        def initialize_progress(progress: _KVCRProgress) -> None:
            self._remote_fw_dram.initialize_progress(progress)
            if self._g3 is not None:
                self._g3.initialize_progress(progress)

        def close_progress() -> None:
            try:
                if self._g3 is not None:
                    self._g3.close_progress()
            finally:
                self._remote_fw_dram.close_progress()

        wait_for_input = (
            _wait_for_wake
            if self.framework_control is None
            else self.framework_control.wait_for_input
        )

        self._progress = _KVCRProgress(
            initialize_progress,
            self._remote_fw_dram.poll_progress,
            self._remote_fw_dram.flush_progress,
            close_progress,
            consume_completed=self._consume_completed,
            nixl_agent_name=self.nixl_agent_name,
            nixl_listen_port=self.config.nixl_listen_port,
            dram_backends=dram_backends,
            memory_regions=self._memory_regions,
            local_dram_backend=local_backend,
            register_dram_for_gpu=config.register_dram_for_gpu,
            startup_timeout_seconds=startup_timeout_seconds,
            wait_for_input=wait_for_input,
            needs_poll=lambda: (
                self._remote_fw_dram.needs_progress_poll()
                or self._hints_dispatcher.needs_progress_poll()
            ),
            schedule_poll=(
                self._request_poll if self._schedule_poll_callback is not None else None
            ),
        )

    def start(self) -> None:
        self._progress.start()

    def is_quiescent(self) -> bool:
        """Report whether native progress can still access backend resources."""
        return self._progress.is_quiescent()

    def adopt_recovery_records(self, records: dict[BlockKey, _BlockRecord]) -> None:
        """Seed a core that has not started with recovered residencies.

        Admission runs once per block, and ranking runs after all of them.
        """
        if not records:
            return
        local_dram = self._local_dram
        if local_dram is None:
            raise RecoveryMirrorError("recovered records need a local DRAM tier")
        g3 = self._g3
        if g3 is None and any(record.g3 is not None for record in records.values()):
            raise RecoveryMirrorError("recovered G3 residency has no configured G3")
        if self._block_record_map:
            raise RecoveryMirrorError("recovered records need a core that holds none")

        # Transfer, not copy: rebuilding costs a second population of the set.
        self._block_record_map = records

        local_dram._pools.adopt_recovery_slots(records)
        if g3 is not None:
            g3.adopt_recovery_slots(records)

        # One admission per block: _on_ingest fires only for a single-tier block,
        # so routing through it would skip everything recovered into both.
        for key, record in records.items():
            if record.local_dram is None and key in self._retained_g3:
                self._update_block_hash_index(key, record)
                continue
            if (
                record.block_hash is None
                and (block_hash := local_dram._get_router_hash(key, record)) is not None
            ):
                record.block_hash = block_hash
                tier = local_dram._pools if record.local_dram is not None else g3
                tier._residency_observer(key, record)
            if record.block_hash is not None:
                self._update_block_hash_index(key, record)
            if record.local_dram is not None or g3 is None:
                source = CacheTier.LOCAL_G2
                slot_size = record.local_dram.size_bytes
            else:
                source, slot_size = CacheTier.G3, g3._size_bytes(record.g3)
            self._policy.on_ingest(self._block_meta(key, record, slot_size), source)

        # After every admission: a block resident in both tiers must not be
        # ranked in one of them while the policy still has half of its record.
        local_dram._pools.rank_recovered(records)
        if g3 is not None:
            g3.rank_recovered(records)
        if self._key_history_enabled:
            ready = (k for k, r in records.items() if r.local_dram is not None)
            self._log_key_history("recovered_ready", ready, CacheTier.LOCAL_G2)

    # Public API.

    def submit_hint(
        self,
        hints: msgspec.Struct,
        request_id: str | None = None,
    ) -> None:
        self._hints_dispatcher.submit(hints, request_id)

    def discard_hint(self, request_id: str) -> None:
        with self._state_lock:
            self._remote_delivery_keys.pop(request_id, None)
            self._remote_fw_dram.discard_hint(request_id)

    def resolve_hashes(
        self, hashes: Collection[int]
    ) -> tuple[
        dict[tuple[tuple[str, ...], tuple[int, ...]], dict[BlockKey, int]],
        dict[int, str],
    ]:
        """Snapshot matching keys and readable DRAM layouts under the reader lock."""
        state = self._local_dram._pools._source_state
        groups: dict[tuple[tuple[str, ...], tuple[int, ...]], dict[BlockKey, int]] = {}
        failures: dict[int, str] = {}
        ready = defaultdict(dict)
        pending = iter(hashes)
        while batch := tuple(islice(pending, 4096)):
            with state.lock:
                for block_hash in batch:
                    key = self._block_hash_map.get(block_hash)
                    if key is None:
                        failures[block_hash] = "not_found"
                        continue
                    if isinstance(key, set):
                        matches, reason = key, "ambiguous_hash"
                    elif (local := state.index.get(key)) is not None:
                        ready[local.key_layout][key] = block_hash
                        continue
                    else:
                        matches, reason = (key,), "source_not_transferable"
                    if self._retained_g3 and all(
                        self._block_record_map[k].local_dram is None for k in matches
                    ):
                        reason = "not_found"
                    failures[block_hash] = reason
        for layout, keys in ready.items():
            sizes = tuple(
                self._block_sizes[label.partition(":")[0]]
                for label in layout
                if not label.startswith("!")
            )
            groups[layout, sizes] = keys
        return groups, failures

    @staticmethod
    def _is_complete_local_residency(residency: _LocalDramResidency | None) -> bool:
        return (
            residency is not None
            and residency.state is _LocalDramState.READY
            and not residency.pending_labels
            and len(residency.slots) == len(residency.key_layout)
        )

    def _has_complete_local(self, key: BlockKey) -> bool:
        record = self._block_record_map.get(key)
        return (
            record is not None
            and not record.pending_invalidation
            and self._is_complete_local_residency(record.local_dram)
        )

    # TODO(kvcr-g3): Prefer REMOTE_G2 over G3 in query/fetch/deliver once one
    # operation can fall back between both sources.
    def query(
        self,
        keys: Collection[BlockKey],
        request_id: str | None = None,
    ) -> list[tuple[QueryStatus, CacheTier | None]]:
        """Return the best available local or remote path for each key.

        Remote availability follows the hint's membership rules; ``kv.fetch``
        may also use opportunistic querying when enabled.
        A remote selection persists until a fetch leaves the full key locally
        ready or the caller discards the hint.
        Residency is advisory. Fetch and delivery revalidate it before use.
        """
        statuses = []
        remote_keys = self._remote_delivery_keys.get(request_id)
        for key in keys:
            record = self._block_record_map.get(key)
            if record is not None and record.pending_invalidation:
                statuses.append(_MISS)
                continue
            residency = record.local_dram if record is not None else None
            if remote_keys is not None and key in remote_keys:
                fetching_locally = (
                    residency is not None
                    and residency.state is _LocalDramState.FILLING
                    and any(
                        op_id[0] == "fetch"
                        and (op := self._local_dram._pending_residency_ops.get(op_id))
                        is not None
                        and op.request_id == request_id
                        and key not in op.results
                        for op_id in record.active_op_ids
                    )
                )
                if not fetching_locally:
                    if self._remote_fw_dram.query(key, request_id):
                        statuses.append(_REMOTE_FETCHABLE)
                    else:
                        statuses.append(
                            _LOCAL_HIT if self._has_complete_local(key) else _MISS
                        )
                    continue
            if residency is not None and residency.state is _LocalDramState.READY:
                statuses.append(_LOCAL_HIT)
            elif residency is not None and residency.state is _LocalDramState.FILLING:
                statuses.append(_LOCAL_FETCHING)
            elif record is not None and record.g3 is not None:
                statuses.append(_G3_FETCHABLE)
            # Remote hints are request-scoped and advisory, not block residency.
            elif request_id is not None and self._remote_fw_dram.query(key, request_id):
                if remote_keys is None:
                    remote_keys = self._remote_delivery_keys.setdefault(
                        request_id, set()
                    )
                # Only the caller adds selections; progress removes them once
                # a fetch has published READY. Select, then look again, so a
                # fetch that completed since the first look wins.
                remote_keys.add(key)
                if self._has_complete_local(key):
                    remote_keys.discard(key)
                    statuses.append(_LOCAL_HIT)
                    continue
                statuses.append(_REMOTE_FETCHABLE)
            else:
                statuses.append(_MISS)
        if self._query_diagnostics is not None:
            self._log_query_diagnostics(statuses, request_id)
        return statuses

    def align_sequence(
        self, ordered_keys: list[BlockKey], use_current_time: bool = False
    ) -> None:
        with self._state_lock:
            records: dict[BlockKey, tuple[int, _BlockRecord]] = {}
            for position, key in enumerate(ordered_keys):
                if key in records:
                    continue
                record = self._block_record_map.get(key)
                if record is None:
                    continue
                residency = record.local_dram
                if record.g3 is None and (
                    residency is None or residency.state is not _LocalDramState.READY
                ):
                    continue
                records[key] = (position, record)
            if not records:
                return

            timestamp = (
                self._clock()
                if use_current_time
                else max(
                    (
                        record.last_access
                        for _, record in records.values()
                        if record.last_access is not None
                    ),
                    default=None,
                )
            )
            blocks = []
            local_dram, g3 = self._local_dram, self._g3
            for key, (position, record) in records.items():
                record.last_access = timestamp
                if record.position != position:
                    record.position = position
                    residency = record.local_dram
                    if record.g3 is not None or (
                        residency is not None and not residency.pending_labels
                    ):
                        tier = local_dram._pools if residency is not None else g3
                        tier._residency_observer(key, record)
                size_bytes = (
                    record.local_dram.size_bytes
                    if record.local_dram is not None
                    else g3._size_bytes(record.g3)
                )
                blocks.append(self._block_meta(key, record, size_bytes))
            self._policy.on_align_sequence(blocks, use_current_time)
            for key in records:
                if local_dram is not None:
                    local_dram._pools._make_evictable(key)
                if g3 is not None:
                    g3._make_evictable(key)
            if local_dram is not None:
                local_dram._pools._update_capacity_pressure()

    def _delivery_tier(
        self,
        key: BlockKey,
        record: _BlockRecord | None,
        request_id: str | None,
        remote_keys: Collection[BlockKey],
    ) -> CacheTier | None:
        if record is None:
            return CacheTier.REMOTE_G2
        if record.pending_invalidation:
            return None
        residency = record.local_dram
        if key in remote_keys and (
            not self._is_complete_local_residency(residency)
            or self._remote_fw_dram.query(key, request_id)
        ):
            return CacheTier.REMOTE_G2
        if residency is not None and residency.state is not _LocalDramState.DISCARDING:
            # TODO: Try an eligible peer when local G2 cannot serve the requested
            # pieces, without requiring a prior probe.
            return CacheTier.LOCAL_G2
        if self._g3 is not None and record.g3 is not None:
            return CacheTier.G3
        return CacheTier.REMOTE_G2

    def deliver(
        self,
        blocks: Mapping[BlockKey, list[MemoryRef]] | MemoryRefBatch,
        request_id: str | None = None,
    ) -> OpHandle:
        op_handle = next(self._op_handles)
        deadline = self._operation_deadline()
        local_dram = self._local_dram
        normalized: Mapping[BlockKey, list[_TransferRef] | _DeliveryRow]
        if (
            isinstance(blocks, MemoryRefBatch)
            and self._progress.supports_delivery_batch
        ):
            rows, labels = self._validated_batch_rows(blocks)
            normalized = {
                key: _DeliveryRow(blocks.end_point_name, index, labels)
                for key, index in rows.items()
            }
        else:
            normalized = self._normalize_blocks(blocks)
        trace = None
        pushed = False
        if self._nvtx is not None:
            trace = self._nvtx.operation(self, op_handle, normalized, request_id)
            if trace is not None:
                self._nvtx_operations[op_handle] = trace
                pushed = trace.push("op.deliver")
        try:
            with self._state_lock:
                local_blocks: dict[BlockKey, list[_TransferRef] | _DeliveryRow] = {}
                g3_blocks: dict[BlockKey, list[_TransferRef]] = {}
                remote_blocks: dict[BlockKey, list[_TransferRef]] = {}
                # Record pending-removal failures while other keys proceed.
                rejected: dict[BlockKey, OpEntryResult] = {}
                remote_keys = self._remote_delivery_keys.get(request_id, ())
                for key, destination in normalized.items():
                    tier = self._delivery_tier(
                        key, self._block_record_map.get(key), request_id, remote_keys
                    )
                    if tier is None:
                        rejected[key] = _FAILED_RESULT
                    elif tier is CacheTier.LOCAL_G2:
                        local_blocks[key] = destination
                    else:
                        nonlocal_blocks = (
                            remote_blocks if tier is CacheTier.REMOTE_G2 else g3_blocks
                        )
                        if isinstance(destination, _DeliveryRow):
                            endpoint, index = destination.endpoint, destination.index
                            destination = [
                                _TransferRef(endpoint, index, label)
                                for label in destination.labels
                            ]
                        nonlocal_blocks[key] = destination

                if trace is not None:
                    trace.mark(
                        "op.dispatched",
                        local_blocks=len(local_blocks),
                        remote_blocks=len(remote_blocks),
                        g3_blocks=len(g3_blocks),
                    )
                if (
                    sum(map(bool, (local_blocks, g3_blocks, remote_blocks, rejected)))
                    > 1
                ):
                    self._joined_completions[op_handle] = (set(normalized), {})
                if rejected:
                    self._complete(op_handle, rejected)
                if local_dram is not None and local_blocks:
                    local_dram.deliver(op_handle, local_blocks, deadline=deadline)
                if g3_blocks and (
                    self._g3 is None
                    or not self._g3.start_deliver(op_handle, g3_blocks, deadline)
                ):
                    self._complete(
                        op_handle,
                        dict.fromkeys(g3_blocks, _FAILED_RESULT),
                    )
                if remote_blocks:
                    self._remote_fw_dram.deliver(
                        op_handle, remote_blocks, request_id, deadline=deadline
                    )
                elif not normalized:
                    self._complete(op_handle, {})
        except Exception:
            self._nvtx_operations.pop(op_handle, None)
            if trace is not None:
                trace.reject("op.rejected", Reason.UNKNOWN)
            raise
        finally:
            if trace is not None:
                trace.tracer.pop(pushed)
        return op_handle

    def deposit(
        self,
        blocks: Mapping[BlockKey, list[MemoryRef]] | MemoryRefBatch,
        no_evict: bool = False,
        hints: object | None = None,
        *,
        expected_layout: list[str] | None = None,
    ) -> OpHandle:
        declaration, local_layout = self._validate_expected_layout(expected_layout)
        op_handle = next(self._op_handles)
        local_dram = self._local_dram
        if local_dram is None:
            keys = (
                self._batch_rows(blocks)
                if isinstance(blocks, MemoryRefBatch)
                else blocks
            )
            with self._state_lock:
                self._complete(op_handle, dict.fromkeys(keys, _FAILED_RESULT))
            return op_handle

        normalized = self._normalize_blocks(blocks)
        if local_layout is not None:
            indices = _label_index(local_layout)
            rows: Iterable[list[_TransferRef]] = normalized.values()
            if isinstance(blocks, MemoryRefBatch):
                # Every batch row has the same ordered labels.
                rows = islice(rows, 1)
            if any(
                _layout_indices(
                    local_layout,
                    [ref.label for ref in refs],
                    indices_by_label=indices,
                )
                is None
                for refs in rows
            ):
                raise ValueError("deposit pieces must belong to the local key layout")
        with self._state_lock:
            local_dram._pools._drain_source_completions()
            self._drain_invalidation()
            if self._g3 is not None:
                for key, refs in normalized.items():
                    if self._g3.is_ready(key):
                        record = self._block_record_map[key]
                        if declaration is not None:
                            layout = declaration
                        elif record.local_dram is not None:
                            layout = record.local_dram.key_layout
                        else:
                            layout = tuple(ref.label for ref in refs)
                        if not self._g3.is_ready(key, layout):
                            raise ValueError(
                                "deposit layout must match existing G3 key layout"
                            )
            local_dram.deposit(
                op_handle,
                normalized,
                no_evict=no_evict,
                hints=hints,
                key_layout=declaration,
                local_layout=local_layout,
            )
        return op_handle

    def probe(
        self,
        keys: Collection[BlockKey],
        request_id: str | None = None,
        expected_layout: list[str] | None = None,
    ) -> OpHandle:
        """Check readiness on the current delivery route without reserving data."""
        deadline = self._operation_deadline()
        _, requested = self._validate_expected_layout(expected_layout)
        op_handle = next(self._op_handles)
        immediate_results: dict[BlockKey, OpEntryResult] | None = None
        with self._state_lock:
            initial_results: dict[BlockKey, OpEntryResult] = {}
            probe_keys: list[BlockKey] = []
            remote_keys = self._remote_delivery_keys.get(request_id, ())
            for key in dict.fromkeys(keys):
                record = self._block_record_map.get(key)
                tier = self._delivery_tier(key, record, request_id, remote_keys)
                if tier is None:
                    initial_results[key] = _NOT_RESIDENT_RESULT
                elif tier is CacheTier.LOCAL_G2:
                    assert record is not None and record.local_dram is not None
                    initial_results[key] = self._classify_local_probe_key(
                        record.local_dram, requested
                    )
                elif tier is CacheTier.G3:
                    assert record is not None and record.g3 is not None
                    layout = record.g3.layout
                    if requested is None and record.g3.key_layout is not None:
                        initial_results[key] = _NOT_RESIDENT_RESULT
                        continue
                    initial_results[key] = (
                        _SUCCESS_RESULT
                        if requested is None
                        or requested == layout
                        or _layout_indices(layout, requested) is not None
                        else _LAYOUT_MISMATCH_RESULT
                    )
                elif request_id is not None:
                    probe_keys.append(key)
                else:
                    initial_results[key] = _NOT_RESIDENT_RESULT
            if not probe_keys:
                immediate_results = initial_results
            else:
                immediate_results = self._remote_fw_dram.probe(
                    op_handle,
                    tuple(probe_keys),
                    requested or (),
                    initial_results,
                    request_id,
                    deadline=deadline,
                )
        if immediate_results is not None:
            self._complete(op_handle, immediate_results)
        return op_handle

    def _classify_local_probe_key(
        self,
        residency: _LocalDramResidency,
        declaration: tuple[str, ...] | None,
    ) -> OpEntryResult:
        if declaration is None or declaration == residency.key_layout:
            return (
                _SUCCESS_RESULT
                if self._is_complete_local_residency(residency)
                else _NOT_RESIDENT_RESULT
            )
        if not residency.can_wait_for_pieces(declaration):
            return _LAYOUT_MISMATCH_RESULT
        if residency.state is not _LocalDramState.READY or (
            residency.pending_labels
            and not residency.pending_labels.isdisjoint(declaration)
        ):
            return _NOT_RESIDENT_RESULT
        return _SUCCESS_RESULT

    def fetch(
        self,
        keys: Collection[BlockKey],
        request_id: str | None = None,
        expected_layout: list[str] | None = None,
        hints: object | None = None,
        *,
        source_endpoint: str | None = None,
        source_hashes: Mapping[BlockKey, int] | None = None,
        move: bool = False,
        hint_fetch: "_HintFetch | None" = None,
    ) -> OpHandle:
        if move:
            if not isinstance(source_endpoint, str) or not source_endpoint:
                raise ValueError("move source endpoint must be a non-empty string")
            if source_endpoint == getattr(self.framework_control, "endpoint", None):
                raise ValueError("move source must not be this node")
        declaration, requested = self._validate_expected_layout(
            ("",) if expected_layout is None else expected_layout
        )
        whole_key = len(requested) == len(declaration)
        local_dram = self._local_dram
        ordered_keys = tuple(dict.fromkeys(keys))
        op_handle = next(self._op_handles)
        with self._state_lock:
            if local_dram is None:
                self._complete(
                    op_handle,
                    dict.fromkeys(ordered_keys, _FAILED_RESULT),
                )
                return op_handle

            local_dram._pools._drain_source_completions()
            self._drain_invalidation()
            named_source = (
                _NamedSource(
                    source_endpoint,
                    declaration,
                    set(ordered_keys) if move else None,
                    block_hashes=source_hashes,
                    handed_off=hint_fetch.hint.handed_off if hint_fetch else None,
                    hint_keys=hint_fetch.hint.protected if hint_fetch else None,
                )
                if source_endpoint is not None
                else None
            )
            sources = {}
            for key in ordered_keys:
                record = self._block_record_map.get(key)
                residency = record.local_dram if record is not None else None
                if (
                    residency is not None
                    and residency.ready_indices(requested) is not None
                ):
                    continue
                if named_source is not None:
                    sources[key] = CacheTier.REMOTE_G2
                elif self._g3 is not None and self._g3.is_ready(key):
                    # A fetch can request fewer pieces than the DRAM reservation.
                    layout = (
                        declaration
                        if whole_key or residency is None
                        else residency.key_layout
                    )
                    if not self._g3.is_ready(key, layout):
                        raise ValueError(
                            "fetch layout must match existing G3 key layout"
                        )
                    sources[key] = CacheTier.G3
                elif request_id is not None and self._remote_fw_dram.query(
                    key, request_id
                ):
                    sources[key] = CacheTier.REMOTE_G2
            # A subset fetch must not evict pieces left behind at the source.
            evict = (
                named_source is not None or whole_key
            ) and self._remote_fw_dram.evicts_on_finish(request_id, named_source)
            deadline = self._operation_deadline()
            if hint_fetch is not None:
                self._independent_hint_handler.register_fetch(op_handle, hint_fetch)
            destinations = local_dram.fetch(
                op_handle,
                ordered_keys,
                sources,
                request_id,
                deadline,
                hints=hints,
                layout=requested,
                evict_on_finish=evict,
                key_layout=declaration,
                named_source=named_source,
                results=hint_fetch.results if hint_fetch else None,
            )
            for source in (CacheTier.G3, CacheTier.REMOTE_G2):
                blocks = {
                    key: destination
                    for key, destination in destinations.items()
                    if sources[key] is source
                }
                if not blocks:
                    continue
                failure = self._start_local_fill(
                    source,
                    blocks,
                    request_id,
                    deadline,
                    evict_on_finish=evict,
                    named_source=named_source,
                )
                if failure is not None:
                    self._complete_local_dram_fill(
                        blocks, success=False, failures=dict.fromkeys(blocks, failure)
                    )
        return op_handle

    def release(self, handles: Collection[ReleaseHandle]) -> list[ReleaseResult]:
        if self._local_dram is None:
            return [(handle, False) for handle in handles]
        with self._state_lock:
            results = self._local_dram._pools.release(handles)
            self._drain_invalidation()
            return results

    # TODO: Expose individual entry completions as they become available.
    def poll_completed(self) -> Iterable[OpResult]:
        self._progress.raise_if_failed()
        if self._schedule_poll_callback is None:
            return self._poll_once()
        with self._poll_schedule_lock:
            self._poll_scheduled = False
            self._in_poll = True
        try:
            return self._poll_once()
        finally:
            with self._poll_schedule_lock:
                self._in_poll = False
            if self._has_queued_poll_work():
                self._request_poll()

    def _poll_once(self) -> list[OpResult]:
        if self._background_error is not None:
            # Completion processing failed on progress; report it here, once.
            error, self._background_error = self._background_error, None
            raise error
        self._notify_transfer_errors(self._progress.take_completed())
        progress_items = self._pending_progress_items
        self._pending_progress_items = []
        with self._state_lock:
            if not self._closed:
                self._poll_backends(progress_items, on_caller=True)
            completed = self._completion_queue
            self._completion_queue = []
            try:
                self._deliver_inventory()
            except BaseException:
                # The sink may have queued newer results before interrupting this poll.
                self._completion_queue[:0] = completed
                raise
        if self._nvtx_operations:
            for handle, _ in completed:
                trace = self._nvtx_operations.pop(handle, None)
                if trace is not None:
                    trace.returned()
        return completed

    def enable_poll_scheduling(self) -> None:
        if self._schedule_poll_callback is None:
            return
        with self._poll_schedule_lock:
            if self._closed:
                return
            self._poll_schedule_enabled = True
        if self._has_queued_poll_work():
            self._request_poll()

    def _has_queued_poll_work(self) -> bool:
        return (
            self._progress.has_poll_work()
            or bool(self._pending_progress_items)
            or bool(self._resilience_errors)
            or bool(self._completion_queue)
            or bool(self._inventory_events)
            or self._capacity_check_pending
            or self._background_error is not None
        )

    # TODO: Wake the owner at the earliest actionable deadline for work waiting
    # on the owner thread while preserving each operation's original deadline.
    # TODO: Arrange an owner poll when a framework pin becomes ready (with a
    # bounded retry while a pin or release is pending for polling adapters).
    # TODO: Request an owner poll when source reader releases queue completions.
    def _request_poll(self) -> None:
        callback = self._schedule_poll_callback
        if callback is None:
            return
        with self._poll_schedule_lock:
            if not self._poll_schedule_enabled or self._in_poll or self._poll_scheduled:
                return
            self._poll_scheduled = True
        try:
            callback()
        except Exception:
            with self._poll_schedule_lock:
                self._poll_scheduled = False
            logger.warning("KVCR schedule_poll callback failed", exc_info=True)

    def _drain_invalidation(self) -> None:
        # Cheap when nothing is pending; otherwise a released or finished user
        # lets its source copy drop (and free capacity) without waiting for a poll.
        if self._invalidation_handler._dirty:
            self._invalidation_handler.drain()

    def _poll_backends(self, items: list[object], *, on_caller: bool) -> None:
        """Both threads process completions in the same order under the state lock."""
        if self._g3 is not None:
            items = self._g3.poll_main(items)
        if self._local_dram is not None:
            if not on_caller:
                self._local_dram._pools._new_readers = False
            items = self._local_dram.poll_main(items)
        self._remote_fw_dram.poll_main(items, on_caller=on_caller)
        self._drain_invalidation()

    def _consume_completed(self, completed: list[object]) -> tuple[list[object], bool]:
        """Finish one batch of cache work and return caller items and backlog status."""
        if self._progress._stop_requested or self._progress._close_requested:
            return completed, False
        self._hints_dispatcher.poll()
        framework = []
        for item in completed:
            finalize = self._finalized_on_progress.get(type(item))
            if finalize is not None and finalize(item):
                self._background_items.append(item)
            else:
                framework.append(item)
        hints, local = self._independent_hint_handler, self._local_dram
        if not (
            self._background_items
            or hints._completed
            or hints._deferred
            or self._invalidation_handler._dirty
            or local is not None
            and (
                local._pools._new_readers
                or not local._pools._source_state.completions.empty()
                or hints._pending_operations
                and self._clock() >= local._next_expiry
            )
        ):
            return framework, False
        # Wait briefly for a polling caller, unless results are ready to hand back.
        if not self._state_lock.acquire(timeout=0 if framework else 0.0002):
            return framework, False
        batch: list[object] = []
        try:
            pending = self._background_items
            budget = hint_handler._HOLD_KEYS
            for _ in range(min(64, len(pending))):
                item = pending.popleft()
                batch.append(item)
                try:
                    budget -= len(item.keys)
                except AttributeError:  # A _KeysToFetch carries layout groups instead.
                    budget -= sum(len(group.keys) for group in item.groups)
                if budget <= 0:
                    break
            self._poll_backends(batch, on_caller=False)
            if hints._deferred or hints._completed:
                hints.poll_locked()
                self._drain_invalidation()
            # A reader or fill can consume the last slot without a public completion.
            if (
                self._capacity_needed_callback is not None
                and self._schedule_poll_callback is not None
                and not self._capacity_check_pending
                and local is not None
                and local._pools.needs_capacity_poll()
            ):
                self._capacity_check_pending = True
                self._request_poll()
        except Exception as error:
            self._record_background_error(error)
        finally:
            try:
                if hints._slices:
                    hints._finish_slices(batch)
            finally:
                self._state_lock.release()
        return framework, bool(self._background_items or hints._completed)

    def _record_background_error(self, error: Exception) -> None:
        # The caller's next poll raises the first error from the batch or its cleanup.
        logger.warning("KVCR background completion failed", exc_info=True)
        if self._background_error is None:
            self._background_error = error
            self._request_poll()

    def _notify_transfer_errors(self, progress_items: list[object]) -> None:
        # Notify before cleanup can return a buffer to its allocator. Retain the
        # batch if user code raises, consuming each notification exactly once.
        for item in progress_items:
            if isinstance(item, Exception):
                self._resilience_errors.append(item)
            else:
                self._pending_progress_items.append(item)
        while self._resilience_errors:
            self._on_resilience_event_callback(self._resilience_errors.popleft())

    def abort(
        self,
        op_handle: OpHandle,
        keys: Collection[BlockKey] | None = None,
    ) -> bool:
        # TODO: Implement best-effort cancellation for fetch and deliver entries.
        return False

    def get_stats(self) -> TelemetryStats | None:
        self._progress.raise_if_failed()
        if self._stats is None:
            return None
        replacement = self._stats_factory() if self._stats_factory else None
        with self._state_lock:
            stats, self._stats = self._stats, replacement
            resources = {
                "block_records": len(self._block_record_map),
                "in_flight_ops": self._outstanding_operations,
                "framework_pins": len(self._framework_pin_keys),
                "pinned_keys": sum(map(len, self._framework_pin_keys.values())),
                # Progress owns the table; its length is one atomic read.
                "connected_remotes": len(self._remote_fw_dram._remote_agents_by_target),
                "completed": len(self._completion_queue),
            }
            if self._local_dram is not None:
                resources["in_flight_ops"] += self._local_dram._pools.source_operations
                resources.update(self._local_dram._pools.telemetry_state())
            if self._g3 is not None:
                resources.update(self._g3.telemetry_state())
        for resource, value in resources.items():
            stats.set_gauge(STATE_METRIC, value, (resource,))
        return stats

    def close(self) -> None:
        if self._closed:
            return
        if self._progress.on_thread():
            # Refuse before anything stops: the loop cannot join itself.
            raise RuntimeError("KVCR.close() cannot run inside a KVCR callback")
        with self._poll_schedule_lock:
            self._poll_schedule_enabled = False
        # Assumption: the framework drains submitted jobs before close.
        progress_error: BaseException | None = None
        try:
            self._progress.close()
        except BaseException as error:  # noqa: BLE001 - re-raised below
            progress_error = error

        # Shutdown can observe native completion after the last public poll.
        # Deliver those lifecycle notifications before returning any memory.
        self._notify_transfer_errors([])
        while progress_items := self._progress.take_completed():
            self._notify_transfer_errors(progress_items)

        # Cleanup mutates backend state native operations still reference, and
        # a stopped thread does not prove they are done with it. The caller
        # unmaps the pool as soon as close() returns, so anything short of a
        # quiescent loop must leave the resources alone and raise.
        if not self.is_quiescent():
            logger.error(
                "KVCR progress loop is not quiescent after close; leaving "
                "backend resources in place to avoid racing native transfers, "
                "operations, or registrations"
            )
            raise progress_error or RuntimeError(
                "KVCR progress loop is not quiescent after close"
            )

        # A timed-out worker may queue its last event just before it stops.
        self._deliver_inventory()
        self._closed = True
        for trace in self._nvtx_operations.values():
            trace.shutdown_unresolved("op.shutdown_unreturned")
        self._nvtx_operations.clear()
        try:
            self._close_main_resources()
        except BaseException as error:
            # The progress failure came first and explains this one.
            raise error from progress_error
        if progress_error is not None:
            raise progress_error

    def _close_hint_handlers(self) -> None:
        with self._state_lock:
            self._hints_dispatcher.close()
            self._background_items.clear()

    def _close_main_resources(self) -> None:
        self._remote_delivery_keys.clear()
        self._no_retain.clear()
        # Every stage runs even if an earlier one failed: skipping the rest
        # would leak files and pins for a failure that says nothing about them.
        first_error: BaseException | None = None

        def run(stage: Callable[[], None]) -> None:
            nonlocal first_error
            try:
                stage()
            except BaseException as error:
                if first_error is None:
                    first_error = error
                else:
                    logger.warning(
                        "KVCR cleanup stage failed after an earlier failure",
                        exc_info=True,
                    )

        run(self._close_hint_handlers)
        # Native work has stopped; abandon pending removals without waiting.
        run(self._invalidation_handler.close)
        if self._g3 is not None:
            run(self._g3.close_main)
        if self._local_dram is not None:
            run(self._local_dram._pools.close)
        run(self._remote_fw_dram.close_main)
        for op_id in tuple(self._local_dram_sources_by_op):
            run(functools.partial(self._release_local_dram_sources, op_id))
        if first_error is not None:
            raise first_error

    def _log_query_diagnostics(
        self,
        statuses: list[tuple[QueryStatus, CacheTier | None]],
        request_id: str | None,
    ) -> None:
        if self._query_diagnostics is not None and logger.isEnabledFor(logging.DEBUG):
            # query() takes no lock; unlocked, callers share an ordinal.
            with self._query_diagnostics_lock:
                ordinal = self._query_diagnostics.get(request_id, 0) + 1
                self._query_diagnostics[request_id] = min(ordinal, 4)
                self._query_diagnostics.move_to_end(request_id)
                if len(self._query_diagnostics) > 128:
                    self._query_diagnostics.popitem(last=False)
            if ordinal <= 4:
                remote = self._remote_fw_dram
                hint = remote._request_hints.get(request_id)
                logger.debug(
                    "KVCR_EVENT query_decision request_id=%s agent=%s keys=%d "
                    "query_ordinal=%d sample_cap=4 sample_scope=request_lru128 "
                    "local_ready=%d local_filling=%d g3_fetchable=%d "
                    "remote_fetchable=%d misses=%d opportunistic=%s "
                    "hint_present=%s hint_invalidated=%s",
                    request_id,
                    self.nixl_agent_name,
                    len(statuses),
                    ordinal,
                    statuses.count((QueryStatus.HIT, CacheTier.LOCAL_G2)),
                    statuses.count((QueryStatus.FETCHING, CacheTier.LOCAL_G2)),
                    statuses.count((QueryStatus.FETCHABLE, CacheTier.G3)),
                    statuses.count((QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)),
                    statuses.count((QueryStatus.MISS, None)),
                    remote._options.opportunistic_query,
                    hint is not None,
                    hint.state.failed if hint is not None else None,
                )

    def _update_block_hash_index(
        self, key: BlockKey, record: _BlockRecord | None
    ) -> None:
        if record is not None and record.block_hash is not None:
            with self._local_dram._pools._source_state.lock:
                self._index_residency(key, record)

    def _index_residency(self, key: BlockKey, record: _BlockRecord) -> None:
        """Keep hash resolution consistent with the source reader index."""
        block_hash = record.block_hash
        local = record.local_dram
        resident = record.g3 is not None or bool(
            local and local.state is _LocalDramState.READY and not local.pending_labels
        )
        entry = self._block_hash_map.get(block_hash)
        if resident or key in self._retained_g3:
            if entry is None:
                self._block_hash_map[block_hash] = key
            elif isinstance(entry, set):
                entry.add(key)
            elif entry != key:
                self._block_hash_map[block_hash] = {entry, key}
            return

        record.block_hash = None
        self._prune_block_record(key)
        if isinstance(entry, set):
            entry.discard(key)
            if len(entry) == 1:
                self._block_hash_map[block_hash] = next(iter(entry))
        elif entry == key:
            del self._block_hash_map[block_hash]

    def _publish_inventory(
        self,
        keys: Collection[BlockKey],
        tier: CacheTier,
        *,
        removed: bool,
    ) -> bool:
        """Queue a residency change for the sink; a caller also delivers the queue.

        Return False if there is no sink, or if it failed on an event delivered here.
        """
        if not keys:
            return True
        if self._inventory_sink_callback is None:
            if self._key_history_enabled:
                kind = "removed" if removed else "stored"
                self._log_key_history("inventory_no_callback", keys, tier, kind)
            return False
        self._inventory_events.append(InventoryEvent(tuple(keys), tier, removed))
        if self._progress.on_thread():
            # A standalone invalidation has no public completion to wake the sink.
            self._request_poll()
            return True
        return self._deliver_inventory()

    def _deliver_inventory(self) -> bool:
        """Deliver events in order on the caller and report whether all succeeded."""
        callback = self._inventory_sink_callback
        pending = self._inventory_events
        accepted = True
        # One at a time, so nothing waits outside the queue while progress
        # appends to it or the sink calls back into KVCR.
        while pending:
            event = pending.popleft()
            outcome = "inventory_accepted"
            try:
                callback(event)
            except Exception:
                logger.warning("KVCR inventory sink failed", exc_info=True)
                outcome, accepted = "inventory_failed", False
            if self._key_history_enabled:
                kind = "removed" if event.removed else "stored"
                self._log_key_history(outcome, event.keys, event.tier, kind)
        return accepted

    def _log_key_history(
        self,
        event: str,
        keys: Iterable[BlockKey],
        tier: CacheTier,
        reason: str = "-",
        *,
        request_id: str | None = None,
        op_handle: OpHandle | None = None,
    ) -> None:
        if not self._key_history_enabled or not logger.isEnabledFor(logging.DEBUG):
            return
        iterator = iter(keys)
        offset = 0
        while batch := tuple(islice(iterator, 32)):
            self._key_history_sequence += 1
            logger.debug(
                "KVCR_KEY_HISTORY event=%s agent=%s pid=%d sequence=%d "
                "batch_offset=%d tier=%s reason=%s key_sha256=%s request_id=%s op=%s",
                event,
                self.nixl_agent_name,
                os.getpid(),
                self._key_history_sequence,
                offset,
                tier.value,
                reason,
                ",".join(hashlib.sha256(bytes(key)).hexdigest() for key in batch),
                request_id,
                op_handle,
            )
            offset += len(batch)

    def _update_capacity_pressure(self, reclaimable_slots: Mapping[str, int]) -> None:
        self._capacity_check_pending = False
        callback = self._capacity_needed_callback
        if callback is None:
            return
        pressured = {
            name
            for name, watermark in self._capacity_low_watermarks.items()
            if watermark and reclaimable_slots[name] < watermark
        }
        newly_pressured = pressured - self._capacity_pressure_pools
        self._capacity_pressure_pools = pressured
        if not newly_pressured:
            return
        request = [
            (name, watermark)
            for name, watermark in self._capacity_low_watermarks.items()
            if name in newly_pressured
        ]
        try:
            callback(request)
        except Exception:
            logger.warning("KVCR capacity callback failed", exc_info=True)

    # Generic operation/block dependency bookkeeping.

    def _add_block_dependencies(
        self,
        op: _Op,
        *,
        new_operation: bool,
        keys: Collection[BlockKey] | None = None,
    ) -> None:
        if new_operation:
            self._outstanding_operations += 1
        # Exclude rejected keys so work on other keys cannot delay their removal.
        for key in op.keys if keys is None else keys:
            self._block_record(key).add_in_flight_op(op.op_id)

    def _remove_block_dependencies(self, op: _Op) -> None:
        self._outstanding_operations -= 1
        for key in op.keys:
            record = self._block_record_map.get(key)
            if record is not None:
                record.discard_in_flight_op(op.op_id)
                self._prune_block_record(key)

    # Cross-backend DRAM coordination.

    def _start_local_fill(
        self,
        source: CacheTier,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        request_id: str | None,
        deadline: float,
        *,
        evict_on_finish: bool,
        named_source: _NamedSource | None = None,
    ) -> OpEntryResult | None:
        """Return a synchronous rejection, or None if completion is pending."""
        fill_handle = self._next_fill_handle
        self._next_fill_handle -= 1
        if source is CacheTier.G3:
            if self._g3 is not None and self._g3.start_fill(
                fill_handle,
                blocks,
                deadline,
            ):
                return None
            return _FAILED_RESULT
        if source is CacheTier.REMOTE_G2:
            # Independent operations retain their named source across deferral.
            return self._remote_fw_dram.fetch(
                blocks,
                request_id,
                deadline,
                op_handle=fill_handle,
                evict_on_finish=evict_on_finish,
                named_source=named_source,
            )
        raise ValueError(f"unsupported local fill source {source.value}")

    def _claim_local_dram_sources(
        self,
        op_id: _OpId,
        keys: Collection[BlockKey],
        *,
        allow_filling: bool = False,
    ) -> Mapping[BlockKey, _LocalDramResidency]:
        sources = self._local_dram_sources_by_op.get(op_id, {})
        if self._local_dram is not None:
            claimed = self._local_dram._pools.acquire_sources(
                tuple(key for key in keys if key not in sources),
                allow_filling=allow_filling,
                op_id=op_id,
            )
            if claimed:
                sources.update(claimed)
                self._local_dram_sources_by_op[op_id] = sources
        return sources

    def _region(
        self, ref: _TransferRef, *, regions=None, agent_name: str | None = None
    ) -> RegionDescriptor:
        return _resolve_region(
            ref,
            self._memory_regions if regions is None else regions,
            self.nixl_agent_name if agent_name is None else agent_name,
        )

    def _address_descriptor(self, ref: _TransferRef) -> _MemDescriptor:
        region = self._region(ref)
        return _MemDescriptor(
            region.mem_type,
            region.addr + ref.element_index * (region.stride or region.size),
            region.size,
            region.device_Id,
        )

    def _descriptor_bytes(self, refs: Iterable[_TransferRef]) -> int:
        if self._uniform_block_size is not None and isinstance(refs, (tuple, list)):
            return self._uniform_block_size * len(refs)
        return sum(self._block_sizes[ref.label.partition(":")[0]] for ref in refs)

    @staticmethod
    def _batch_rows(batch: MemoryRefBatch) -> dict[BlockKey, int]:
        if not _is_batch_sequence(batch.keys):
            raise ValueError("keys must be a sequence of block keys")
        if not _is_batch_sequence(batch.labels):
            raise ValueError("labels must be a sequence of piece labels")

        indices = _batch_indices(batch.element_indices, len(batch.keys))
        if indices and min(indices) < 0:
            raise ValueError("memory reference element_index is outside its region")
        rows = dict(zip(batch.keys, indices, strict=True))
        if len(rows) != len(indices):
            raise ValueError("duplicate keys in MemoryRefBatch")
        return rows

    def _normalize_blocks(
        self, blocks: Mapping[BlockKey, list[MemoryRef]] | MemoryRefBatch
    ) -> dict[BlockKey, list[_TransferRef]]:
        if not isinstance(blocks, MemoryRefBatch):
            return {
                key: self._normalize_descriptors(descriptors)
                for key, descriptors in blocks.items()
            }

        rows, labels = self._validated_batch_rows(blocks)
        endpoint = blocks.end_point_name
        return {
            key: [_TransferRef(endpoint, index, label) for label in labels]
            for key, index in rows.items()
        }

    def _validated_batch_rows(
        self, blocks: MemoryRefBatch
    ) -> tuple[dict[BlockKey, int], tuple[str, ...]]:
        rows = self._batch_rows(blocks)
        if not rows:
            return rows, ()
        labels = tuple(blocks.labels)
        # All rows share the registrations, so checking the largest index once
        # validates the upper bound for every row in every selected region.
        last_index = max(rows.values())
        self._validate_descriptors(
            [_TransferRef(blocks.end_point_name, last_index, label) for label in labels]
        )
        return rows, labels

    def _normalize_descriptors(
        self, descriptors: list[MemoryRef]
    ) -> list[_TransferRef]:
        if not isinstance(descriptors, list):
            raise TypeError("block descriptors must be a list")
        if not descriptors:
            raise ValueError("each block requires at least one MemoryRef")
        normalized = []
        for ref in descriptors:
            if not isinstance(ref, MemoryRef):
                raise ValueError(
                    "block descriptors must contain only MemoryRef entries"
                )
            normalized.append(
                _TransferRef(ref.end_point_name, ref.element_index, ref.label)
            )
        self._validate_descriptors(normalized)
        return normalized

    def _validate_descriptors(
        self,
        descriptors: list[_TransferRef] | tuple[_TransferRef, ...],
        *,
        regions=None,
        agent_name: str | None = None,
    ) -> None:
        if not descriptors:
            raise ValueError("each block requires at least one _TransferRef")
        labels = set()
        for ref in descriptors:
            region = self._region(ref, regions=regions, agent_name=agent_name)
            pool, separator, part = ref.label.partition(":")
            block_size = self._block_sizes.get(pool)
            if block_size is None or (separator and part in ("", "*")):
                raise ValueError("block descriptors must use configured pools")
            if region.size != block_size:
                raise ValueError("block descriptor has the wrong byte count")
            if separator:
                if ref.label in labels:
                    raise ValueError("block part labels must be unique")
                labels.add(ref.label)

    def _validate_expected_layout(
        self, layout: Sequence[str] | None
    ) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None]:
        """Return the complete declaration and the pieces requested locally."""
        if layout is None:
            return None, None
        declaration = tuple(layout)
        return declaration, _validate_key_layout(declaration, self._block_sizes)

    def _release_local_dram_sources(
        self,
        op_id: _OpId,
        keys: Collection[BlockKey] | None = None,
    ) -> None:
        sources = self._local_dram_sources_by_op.get(op_id)
        if not sources or (keys is not None and not keys):
            return
        released = set(sources) if keys is None else set(keys) & sources.keys()
        if self._local_dram is None:
            raise RuntimeError("controller source exists without local DRAM")
        pools = self._local_dram._pools
        # Native completion settles served reads. Dropped or unsubmitted claims
        # leave no grace deadline when the owner releases them here.
        pools.finish_partial_reads(op_id, omitted=keys, success=False)
        pools.release_sources(released)
        for key in released:
            sources.pop(key)
        if not sources:
            self._local_dram_sources_by_op.pop(op_id)

    def _complete_local_dram_fill(
        self,
        keys: Collection[BlockKey],
        *,
        success: bool,
        failures: Mapping[BlockKey, OpEntryResult] | None = None,
    ) -> list[BlockKey]:
        if self._local_dram is None:
            raise RuntimeError("remote fetch completed without local DRAM")
        return self._local_dram.complete_fill(keys, success=success, failures=failures)

    def _discard_local_dram_fill(
        self,
        keys: Collection[BlockKey],
        failures: Mapping[BlockKey, OpEntryResult] | None = None,
    ) -> None:
        if self._local_dram is None:
            raise RuntimeError("remote fetch update without local DRAM")
        self._local_dram.discard_fill(keys, failures)

    def _block_record(self, key: BlockKey) -> _BlockRecord:
        record = self._block_record_map.get(key)
        if record is None:
            record = self._block_record_map[key] = _BlockRecord()
        return record

    def _decide_eviction(
        self, meta: BlockMeta, source: CacheTier, deadline: float
    ) -> tuple[PlacementDecision, bool]:
        """Return the resolved decision and whether capacity is pending."""
        decision = self._policy.decide_eviction(meta, source)
        if self._g3 is not None:
            return self._g3.resolve_eviction(meta, source, decision, deadline)
        return decision, False

    def _on_ingest(self, meta: BlockMeta, source: CacheTier) -> None:
        managed = meta.resident_tiers & {CacheTier.LOCAL_G2, CacheTier.G3}
        if len(managed) == 1:
            self._policy.on_ingest(meta, source)

    def _on_remove(self, meta: BlockMeta) -> None:
        key = meta.block_key
        self._update_block_hash_index(key, self._block_record_map.get(key))
        if not meta.resident_tiers & {CacheTier.LOCAL_G2, CacheTier.G3}:
            self._policy.on_remove(meta)

    def _block_meta(
        self,
        key: BlockKey,
        record: _BlockRecord,
        size_bytes: int,
    ) -> BlockMeta:
        resident_tiers = set()
        if record.fw_mem is not None:
            resident_tiers.add(CacheTier.FW_G2)
        if record.local_dram is not None:
            resident_tiers.add(CacheTier.LOCAL_G2)
        if record.g3 is not None:
            resident_tiers.add(CacheTier.G3)
        return BlockMeta(
            block_key=key,
            size_bytes=size_bytes,
            access_count=record.access_count,
            last_access=record.last_access,
            resident_tiers=frozenset(resident_tiers),
            position=record.position,
        )

    def _record_access(self, keys: Collection[BlockKey]) -> None:
        now = self._clock()
        for key in keys:
            record = self._block_record_map[key]
            record.access_count += 1
            record.last_access = now

    def _prune_block_record(self, key: BlockKey) -> None:
        record = self._block_record_map.get(key)
        if record is not None and record.pending_invalidation:
            self._invalidation_handler.notify(key)
        if (
            record is not None
            and record.block_hash is None  # The index still needs it on removal.
            and record.fw_mem is None
            and record.local_dram is None
            and record.g3 is None
            and not record.in_flight_ops
            and not record.pending_invalidation
            and key not in self._retained_g3
        ):
            self._block_record_map.pop(key)

    def _complete(
        self,
        op_handle: OpHandle,
        entries: Mapping[BlockKey, OpEntryResult],
    ) -> None:
        joined = self._joined_completions.get(op_handle)
        if joined is not None:
            expected, completed = joined
            completed.update(entries)
            if not expected.issubset(completed):
                return
            self._joined_completions.pop(op_handle)
            entries = completed
        trace = self._nvtx_operations.get(op_handle)
        if trace is not None:
            trace.completed(entries)
        if op_handle in self._independent_hint_handler._pending_operations:
            self._independent_hint_handler._completed.append((op_handle, entries))
            return
        self._completion_queue.append((op_handle, entries))
        if (
            self._schedule_poll_callback is not None
            and not self._in_poll
            and not self._poll_scheduled
        ):
            self._request_poll()

    # Timing and telemetry helpers.

    def _operation_deadline(self) -> float:
        return self._clock() + self.config.operation_timeout_ms / 1000

    def _record_duration_enabled(
        self, scope: str, started_at: float | None, result: str
    ) -> None:
        if self._stats is not None and started_at is not None:
            self._stats.observe_histogram(
                DURATION_METRIC,
                time.monotonic() - started_at,
                (scope, result),
            )

    def _record_transfer_enabled(
        self,
        scope: str,
        started_at: float | None,
        success: bool,
        block_count: int,
        byte_count: int,
    ) -> None:
        self._record_duration_enabled(
            scope, started_at, "success" if success else "failed"
        )
        stats = self._stats
        if success and stats is not None:
            stats.increase_counter(TRANSFER_BLOCKS_METRIC, block_count, (scope,))
            stats.increase_counter(TRANSFER_BYTES_METRIC, byte_count, (scope,))
