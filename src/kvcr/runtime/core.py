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
from itertools import islice
from math import ceil, gcd
from typing import TYPE_CHECKING

import msgspec
import numpy as np

from ..backends.local_disk import _G3, _G3Residency
from ..backends.local_dram import _LocalDram, _NamedSource
from ..backends.local_dram_pools import (
    _layout_indices,
    _LocalDramResidency,
    _LocalDramState,
)
from ..config import (
    KVCRBackendConfigs,
    KVCRConfig,
    TelemetryStats,
    _validate_pool_layouts,
)
from ..hints.dispatcher import HintDispatcher
from ..hints.hint_handler import _IndependentHintHandler
from ..policy import FIFOPolicy, G3FIFOPolicy, G3LRUPolicy, LRUPolicy
from ..types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    InventoryEvent,
    MemoryRef,
    OpEntryResult,
    OpEntryStatus,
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
    _KVCRProgress,
    _MemDescriptor,
    _Op,
    _OpId,
    _resolve_region,
    _SUCCESS_RESULT,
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

_Timer = Callable[[], float | None]
_Clock = Callable[[], float]
_RecordDuration = Callable[[str, float | None, str], None]
_RecordTransfer = Callable[[str, float | None, bool, int, int], None]


def _validate_memory_regions(regions: list[RegionDescriptor]) -> None:
    maximum = (1 << 64) - 1
    counts: dict[str, int] = {}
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
        memory_regions = list(backend_configs.framework_regions)
        _validate_memory_regions(memory_regions)
        framework_regions = {region.label: region for region in memory_regions}
        if len(framework_regions) != len(memory_regions):
            raise ValueError("framework registration names must be unique")
        if any(
            region.size != self._block_sizes.get(region.label.partition(":")[0])
            for region in memory_regions
        ):
            raise ValueError("registration elements must match configured pool sizes")
        self._framework_region_counts: dict[str, int] = {
            label: region.count for label, region in framework_regions.items()
        }
        self._label_sizes: dict[str, int] = {
            **self._block_sizes,
            **{label: region.size for label, region in framework_regions.items()},
        }
        self._uniform_fw_cache: dict[
            tuple[str, tuple[str, ...]],
            tuple[
                int,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                int,
                int,
                bool,
                tuple[int, ...],
            ],
        ] = {}
        if self.config.operation_timeout_ms <= 0:
            raise ValueError("operation_timeout_ms must be positive")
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
        policy_type = type(policy)
        if policy_type in (FIFOPolicy, G3FIFOPolicy):
            self._fast_eviction_mode = 1
        elif policy_type in (LRUPolicy, G3LRUPolicy):
            self._fast_eviction_mode = 2
        else:
            self._fast_eviction_mode = 0

        # Common KVCR state tables.
        if g3_config is not None and local_dram_config is None:
            raise ValueError("G3 requires configured local DRAM")
        # Serialize caller metadata transactions with progress-side source claims.
        self._state_lock = threading.RLock()
        self._block_record_map: dict[BlockKey, _BlockRecord] = {}
        self._block_hash_map: dict[int | bytes, BlockKey | set[BlockKey]] = {}
        self._retained_g3_keys: Collection[BlockKey] = ()
        # Preserve remote selections until a successful fetch or discard_hint().
        self._remote_delivery_keys: dict[str, set[BlockKey]] = {}
        self._no_retain: set[int] = set()
        self._capacity_pressure_pools: set[str] = set()
        self._closed = False
        self._outstanding_operations = 0
        self._framework_pin_keys: dict[PinHandle, set[BlockKey]] = {}
        self._local_dram_sources_by_op: dict[
            _OpId, dict[BlockKey, _LocalDramResidency]
        ] = {}

        self._completion_queue: list[OpResult] = []
        self._resilience_errors: deque[Exception] = deque()
        self._pending_progress_items: list[object] = []
        self._joined_completions: dict[
            OpHandle, tuple[set[BlockKey], dict[BlockKey, OpEntryResult]]
        ] = {}
        # Both seeded from the clock rather than a constant, so a refusal sent before a
        # restart cannot complete a different operation that reused the number.
        handle_seed = time.monotonic_ns()
        self._next_op_handle: OpHandle = OpHandle(handle_seed)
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
        from ..backends.dangling_ops import _log_resilience_event
        from ..backends.remote_fw_dram import _RemoteFWDram

        self._invalidation_handler = _InvalidationHandler(self)
        self._on_resilience_event_callback = (
            _log_resilience_event
            if bindings.on_resilience_event is None
            else bindings.on_resilience_event
        )
        self._local_dram = (
            _LocalDram(self, local_dram_config)
            if local_dram_config is not None
            else None
        )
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
        self._independent_hint_handler = _IndependentHintHandler(self)
        self._hints_dispatcher = HintDispatcher(self)
        kvcr_regions = (
            {region.label: region for region in self._local_dram._pools.memory_regions}
            if self._local_dram is not None
            else {}
        )
        self._memory_regions = (framework_regions, kvcr_regions)
        _validate_memory_regions([*framework_regions.values(), *kvcr_regions.values()])
        dram_backends: set[str] = set()
        if self._local_dram is not None:
            dram_backends.add(local_dram_config.backend)
        if self.framework_control is not None:
            dram_backends.add(backend_configs.remote_fw_dram.backend)
        if not dram_backends:
            raise ValueError("at least one DRAM backend must be configured")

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
            nixl_agent_name=self.nixl_agent_name,
            nixl_listen_port=self.config.nixl_listen_port,
            dram_backends=list(dram_backends),
            memory_regions=self._memory_regions,
            startup_timeout_seconds=startup_timeout_seconds,
            wait_for_input=wait_for_input,
            needs_poll=self._remote_fw_dram.needs_progress_poll,
            on_completed=bindings.on_completed,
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
            if record.local_dram is None and key in self._retained_g3_keys:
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
                slot_size = local_dram._pools._size_bytes(record.local_dram)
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
        self._remote_delivery_keys.pop(request_id, None)
        self._remote_fw_dram.discard_hint(request_id)

    def resolve_hashes(
        self, hashes: Collection[int]
    ) -> tuple[
        dict[tuple[tuple[str, ...], tuple[int, ...]], dict[BlockKey, int]],
        dict[int, str],
    ]:
        """Find readable DRAM on the owner thread. The transfer claims it later."""
        source_index = self._local_dram._pools._source_state.index
        groups: dict[tuple[tuple[str, ...], tuple[int, ...]], dict[BlockKey, int]] = {}
        failures: dict[int, str] = {}
        ready = defaultdict(dict)
        for block_hash in hashes:
            key = self._block_hash_map.get(block_hash)
            if key is None:
                failures[block_hash] = "not_found"
                continue
            if isinstance(key, set):
                matches, reason = key, "ambiguous_hash"
            elif (local := source_index.get(key)) is not None:
                ready[local.key_layout][key] = block_hash
                continue
            else:
                matches, reason = (key,), "source_not_transferable"
            if self._retained_g3_keys and all(
                self._block_record_map[k].local_dram is None for k in matches
            ):
                reason = "not_found"
            failures[block_hash] = reason
        for layout, keys in ready.items():
            sizes = tuple(
                self._block_sizes[label.partition(":")[0]] for label in layout
            )
            groups[layout, sizes] = keys
        return groups, failures

    def _has_complete_local(self, key: BlockKey) -> bool:
        record = self._block_record_map.get(key)
        residency = record.local_dram if record is not None else None
        return (
            residency is not None
            and not record.pending_invalidation
            and residency.state is _LocalDramState.READY
            and not residency.pending_labels
            and len(residency.slots) == len(residency.key_layout)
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
        Usable remote selections persist until successful fetch or discard_hint.
        """
        statuses = []
        remote_keys = self._remote_delivery_keys.get(request_id, ())
        for key in keys:
            record = self._block_record_map.get(key)
            if record is not None and record.pending_invalidation:
                statuses.append((QueryStatus.MISS, None))
                continue
            residency = record.local_dram if record is not None else None
            if key in remote_keys:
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
                        statuses.append((QueryStatus.FETCHABLE, CacheTier.REMOTE_G2))
                        continue
                    if not self._has_complete_local(key):
                        statuses.append((QueryStatus.MISS, None))
                        continue
            if residency is not None and residency.state is _LocalDramState.READY:
                statuses.append((QueryStatus.HIT, CacheTier.LOCAL_G2))
            elif residency is not None and residency.state is _LocalDramState.FILLING:
                statuses.append((QueryStatus.FETCHING, CacheTier.LOCAL_G2))
            elif record is not None and record.g3 is not None:
                statuses.append((QueryStatus.FETCHABLE, CacheTier.G3))
            # Remote hints are request-scoped and advisory, not block residency.
            elif request_id is not None and self._remote_fw_dram.query(key, request_id):
                statuses.append((QueryStatus.FETCHABLE, CacheTier.REMOTE_G2))
                if not remote_keys:
                    remote_keys = self._remote_delivery_keys.setdefault(
                        request_id, set()
                    )
                remote_keys.add(key)
            else:
                statuses.append((QueryStatus.MISS, None))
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
                    local_dram._pools._size_bytes(record.local_dram)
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

    def _resolve_uniform_framework_regions(
        self, labels: tuple[str, ...], end_point_name: str
    ) -> tuple[
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        int,
        int,
        bool,
        tuple[int, ...],
    ]:
        cache_key = (end_point_name, labels)
        cached = self._uniform_fw_cache.get(cache_key)
        if cached is not None:
            return cached
        if not labels:
            raise ValueError("each block requires at least one MemoryRef")
        if end_point_name != self.nixl_agent_name:
            raise ValueError("memory reference has the wrong owning agent")
        framework_regions = self._memory_regions[0]
        seen_parts: set[str] = set()
        addrs: list[int] = []
        strides: list[int] = []
        sizes: list[int] = []
        counts: list[int] = []
        total_bytes = 0
        cuda_ok = True
        device_id = -1
        for label in labels:
            if not isinstance(label, str):
                raise ValueError("memory reference label must be a string")
            region = framework_regions.get(label)
            if region is None:
                raise ValueError(f"unknown framework region {label!r}")
            pool, separator, part = label.partition(":")
            block_size = self._block_sizes.get(pool)
            if block_size is None or (separator and part in ("", "*")):
                raise ValueError("block descriptors must use configured pools")
            if region.size != block_size:
                raise ValueError("block descriptor has the wrong byte count")
            if separator:
                if label in seen_parts:
                    raise ValueError("block part labels must be unique")
                seen_parts.add(label)
            addrs.append(region.addr)
            strides.append(region.stride or region.size)
            sizes.append(region.size)
            counts.append(region.count)
            total_bytes += region.size
            if region.mem_type != "VRAM":
                cuda_ok = False
            elif device_id == -1:
                device_id = region.device_Id
            elif region.device_Id != device_id:
                cuda_ok = False
        result = (
            device_id,
            np.array(addrs, dtype=np.uint64),
            np.array(strides, dtype=np.uint64),
            np.array(sizes, dtype=np.uint64),
            total_bytes,
            min(counts),
            cuda_ok,
            tuple(counts),
        )
        if len(self._uniform_fw_cache) < 4096:
            self._uniform_fw_cache[cache_key] = result
        return result

    @staticmethod
    def _validate_uniform_indices(
        element_indices: Sequence[int] | np.ndarray,
        expected_len: int,
        min_count: int,
    ) -> np.ndarray:
        if isinstance(element_indices, np.ndarray):
            if element_indices.ndim != 1 or len(element_indices) != expected_len:
                raise ValueError("element_indices length must match keys length")
            if (
                not np.issubdtype(element_indices.dtype, np.integer)
                or element_indices.dtype == np.bool_
            ):
                raise ValueError("memory reference element_index must be an integer")
            arr = (
                element_indices
                if element_indices.dtype == np.int64
                and element_indices.flags.c_contiguous
                else np.ascontiguousarray(element_indices, dtype=np.int64)
            )
        else:
            if len(element_indices) != expected_len:
                raise ValueError("element_indices length must match keys length")
            raw = np.asarray(element_indices)
            if (
                raw.ndim != 1
                or not np.issubdtype(raw.dtype, np.integer)
                or raw.dtype == np.bool_
            ):
                raise ValueError("memory reference element_index must be an integer")
            arr = np.ascontiguousarray(raw, dtype=np.int64)
        if expected_len > 0:
            if int(arr.min()) < 0 or int(arr.max()) >= min_count:
                raise ValueError(
                    "memory reference element_index is outside its region"
                )
        return arr

    def deliver_uniform(
        self,
        keys: Sequence[BlockKey],
        labels: Sequence[str],
        element_indices: Sequence[int] | np.ndarray,
        request_id: str | None = None,
        *,
        end_point_name: str | None = None,
    ) -> OpHandle:
        keys_tuple = keys if type(keys) is tuple else tuple(keys)
        if not keys_tuple:
            if len(element_indices) != 0:
                raise ValueError("element_indices length must match keys length")
            return self.deliver({}, request_id)
        labels_tuple = labels if type(labels) is tuple else tuple(labels)
        ep = self.nixl_agent_name if end_point_name is None else end_point_name
        (
            device_id,
            fw_addrs,
            fw_strides,
            fw_sizes,
            total_block_bytes,
            min_count,
            cuda_ok,
            _,
        ) = self._resolve_uniform_framework_regions(labels_tuple, ep)
        elem_arr = self._validate_uniform_indices(
            element_indices, len(keys_tuple), min_count
        )
        local_dram = self._local_dram
        copier = self._progress._local_cuda_copier
        unique_keys = frozenset(keys_tuple)
        if (
            local_dram is None
            or copier is None
            or not cuda_ok
            or not (0 <= device_id < copier.device_count)
            or len(unique_keys) != len(keys_tuple)
        ):
            blocks = {
                key: [
                    MemoryRef(
                        end_point_name=ep,
                        label=lbl,
                        element_index=int(idx),
                    )
                    for lbl in labels_tuple
                ]
                for key, idx in zip(keys_tuple, elem_arr)
            }
            return self.deliver(blocks, request_id)

        op_handle = self._next_op_handle
        self._next_op_handle += 1
        deadline = self._operation_deadline()
        fw_meta = (device_id, fw_addrs, fw_strides, fw_sizes, total_block_bytes)
        trace = None
        pushed = False
        if self._nvtx is not None:
            trace = self._nvtx.operation(self, op_handle, keys_tuple, request_id)
            if trace is not None:
                self._nvtx_operations[op_handle] = trace
                pushed = trace.push("op.deliver")
        try:
            with self._state_lock:
                remote_keys = self._remote_delivery_keys.get(request_id, ())
                records = self._block_record_map
                discarding = _LocalDramState.DISCARDING
                g3 = self._g3

                local_keys_list: list[BlockKey] = []
                local_records: list[_BlockRecord] = []
                local_pos: list[int] = []
                rejected: dict[BlockKey, OpEntryResult] = {}
                g3_pos: list[int] = []
                remote_pos: list[int] = []

                if not remote_keys:
                    all_local = True
                    for idx, key in enumerate(keys_tuple):
                        record = records.get(key)
                        if record is not None:
                            if record.pending_invalidation:
                                rejected[key] = _FAILED_RESULT
                                if all_local:
                                    local_keys_list = list(keys_tuple[:idx])
                                    local_pos = list(range(idx))
                                    all_local = False
                                continue
                            local = record.local_dram
                            if local is not None and local.state is not discarding:
                                local_records.append(record)
                                if not all_local:
                                    local_keys_list.append(key)
                                    local_pos.append(idx)
                                continue
                        if all_local:
                            local_keys_list = list(keys_tuple[:idx])
                            local_pos = list(range(idx))
                            all_local = False
                        if g3 is not None and g3.is_ready(key):
                            g3_pos.append(idx)
                        else:
                            remote_pos.append(idx)
                    if all_local:
                        local_keys_list = keys_tuple  # type: ignore[assignment]
                else:
                    all_local = False
                    for idx, key in enumerate(keys_tuple):
                        record = records.get(key)
                        if record is not None and record.pending_invalidation:
                            rejected[key] = _FAILED_RESULT
                        elif key in remote_keys and (
                            not self._has_complete_local(key)
                            or self._remote_fw_dram.query(key, request_id)
                        ):
                            remote_pos.append(idx)
                        elif (
                            record is not None
                            and record.local_dram is not None
                            and record.local_dram.state is not discarding
                        ):
                            local_keys_list.append(key)
                            local_records.append(record)
                            local_pos.append(idx)
                        elif g3 is not None and g3.is_ready(key):
                            g3_pos.append(idx)
                        else:
                            remote_pos.append(idx)

                if trace is not None:
                    trace.mark(
                        "op.dispatched",
                        local_blocks=len(local_records),
                        remote_blocks=len(remote_pos),
                        g3_blocks=len(g3_pos),
                    )
                if (
                    sum(
                        map(
                            bool,
                            (local_records, g3_pos, remote_pos, rejected),
                        )
                    )
                    > 1
                ):
                    self._joined_completions[op_handle] = (set(keys_tuple), {})
                if rejected:
                    self._complete(op_handle, rejected)
                if local_records:
                    is_all_local = len(local_records) == len(keys_tuple)
                    local_dram.deliver_uniform(
                        op_handle,
                        keys_tuple if is_all_local else tuple(local_keys_list),
                        local_records,
                        labels_tuple,
                        elem_arr if is_all_local else elem_arr[local_pos],
                        fw_meta,
                        ep,
                        deadline=deadline,
                        key_set=unique_keys if is_all_local else None,
                    )
                if g3_pos:
                    g3_blocks = {
                        keys_tuple[i]: [
                            _TransferRef(ep, int(elem_arr[i]), lbl)
                            for lbl in labels_tuple
                        ]
                        for i in g3_pos
                    }
                    if g3 is None or not g3.start_deliver(
                        op_handle, g3_blocks, deadline
                    ):
                        self._complete(
                            op_handle,
                            dict.fromkeys(g3_blocks, _FAILED_RESULT),
                        )
                if remote_pos:
                    remote_blocks = {
                        keys_tuple[i]: [
                            _TransferRef(ep, int(elem_arr[i]), lbl)
                            for lbl in labels_tuple
                        ]
                        for i in remote_pos
                    }
                    self._remote_fw_dram.deliver(
                        op_handle, remote_blocks, request_id, deadline=deadline
                    )
        except Exception:
            self._nvtx_operations.pop(op_handle, None)
            if trace is not None:
                trace.reject("op.rejected", Reason.UNKNOWN)
            raise
        finally:
            if trace is not None:
                trace.tracer.pop(pushed)
        return op_handle

    def deposit_uniform(
        self,
        keys: Sequence[BlockKey],
        labels: Sequence[str],
        element_indices: Sequence[int] | np.ndarray,
        no_evict: bool = False,
        hints: object | None = None,
        *,
        expected_layout: list[str] | None = None,
        end_point_name: str | None = None,
    ) -> OpHandle:
        keys_tuple = keys if type(keys) is tuple else tuple(keys)
        if not keys_tuple:
            if len(element_indices) != 0:
                raise ValueError("element_indices length must match keys length")
            return self.deposit({}, no_evict, hints, expected_layout=expected_layout)
        declaration = self._validate_expected_layout(expected_layout)
        labels_tuple = labels if type(labels) is tuple else tuple(labels)
        ep = self.nixl_agent_name if end_point_name is None else end_point_name
        local_dram = self._local_dram
        if local_dram is None:
            op_handle = self._next_op_handle
            self._next_op_handle += 1
            with self._state_lock:
                self._complete(
                    op_handle,
                    dict.fromkeys(keys_tuple, _FAILED_RESULT),
                )
            return op_handle
        (
            device_id,
            fw_addrs,
            fw_strides,
            fw_sizes,
            total_block_bytes,
            min_count,
            cuda_ok,
            _,
        ) = self._resolve_uniform_framework_regions(labels_tuple, ep)
        elem_arr = self._validate_uniform_indices(
            element_indices, len(keys_tuple), min_count
        )
        if declaration is not None:
            indices_map = {}
            for index, label in enumerate(declaration):
                indices_map[label] = None if label in indices_map else index
            if (
                _layout_indices(
                    declaration, list(labels_tuple), indices_by_label=indices_map
                )
                is None
            ):
                raise ValueError(
                    "deposit pieces must belong to the local key layout"
                )
        copier = self._progress._local_cuda_copier
        unique_keys = frozenset(keys_tuple)
        if (
            copier is None
            or not cuda_ok
            or not (0 <= device_id < copier.device_count)
            or len(unique_keys) != len(keys_tuple)
        ):
            blocks = {
                key: [
                    MemoryRef(
                        end_point_name=ep,
                        label=lbl,
                        element_index=int(idx),
                    )
                    for lbl in labels_tuple
                ]
                for key, idx in zip(keys_tuple, elem_arr)
            }
            return self.deposit(
                blocks, no_evict, hints, expected_layout=expected_layout
            )

        op_handle = self._next_op_handle
        self._next_op_handle += 1
        fw_meta = (device_id, fw_addrs, fw_strides, fw_sizes, total_block_bytes)
        with self._state_lock:
            local_dram._pools._drain_source_completions()
            self._drain_invalidation()
            if self._g3 is not None:
                for key in keys_tuple:
                    if self._g3.is_ready(key):
                        record = self._block_record_map[key]
                        if declaration is not None:
                            layout = declaration
                        elif record.local_dram is not None:
                            layout = record.local_dram.key_layout
                        else:
                            layout = labels_tuple
                        if not self._g3.is_ready(key, layout):
                            raise ValueError(
                                "deposit layout must match existing G3 key layout"
                            )
            local_dram.deposit_uniform(
                op_handle,
                keys_tuple,
                labels_tuple,
                elem_arr,
                fw_meta,
                ep,
                no_evict=no_evict,
                hints=hints,
                key_layout=declaration,
            )
        return op_handle

    # TODO: Add optional completion callbacks to movement APIs.
    def deliver(
        self,
        blocks: Mapping[BlockKey, list[MemoryRef]],
        request_id: str | None = None,
    ) -> OpHandle:
        op_handle = self._next_op_handle
        self._next_op_handle += 1
        deadline = self._operation_deadline()
        local_dram = self._local_dram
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
                local_blocks: dict[BlockKey, list[_TransferRef]] = {}
                g3_blocks: dict[BlockKey, list[_TransferRef]] = {}
                remote_blocks: dict[BlockKey, list[_TransferRef]] = {}
                # Record pending-removal failures while other keys proceed.
                rejected: dict[BlockKey, OpEntryResult] = {}
                remote_keys = self._remote_delivery_keys.get(request_id, ())
                records = self._block_record_map
                discarding = _LocalDramState.DISCARDING
                g3 = self._g3
                if not remote_keys:
                    for key, destination in normalized.items():
                        record = records.get(key)
                        if record is not None:
                            if record.pending_invalidation:
                                rejected[key] = _FAILED_RESULT
                                continue
                            local = record.local_dram
                            if local is not None and local.state is not discarding:
                                local_blocks[key] = destination
                                continue
                        if g3 is not None and g3.is_ready(key):
                            g3_blocks[key] = destination
                        else:
                            remote_blocks[key] = destination
                else:
                    for key, destination in normalized.items():
                        record = records.get(key)
                        if record is not None and record.pending_invalidation:
                            rejected[key] = _FAILED_RESULT
                        elif key in remote_keys and (
                            not self._has_complete_local(key)
                            or self._remote_fw_dram.query(key, request_id)
                        ):
                            remote_blocks[key] = destination
                        elif (
                            record is not None
                            and record.local_dram is not None
                            and record.local_dram.state is not discarding
                        ):
                            local_blocks[key] = destination
                        elif g3 is not None and g3.is_ready(key):
                            g3_blocks[key] = destination
                        else:
                            remote_blocks[key] = destination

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
                    self._joined_completions[op_handle] = (set(blocks), {})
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
                elif not blocks:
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
        blocks: Mapping[BlockKey, list[MemoryRef]],
        no_evict: bool = False,
        hints: object | None = None,
        *,
        expected_layout: list[str] | None = None,
    ) -> OpHandle:
        declaration = self._validate_expected_layout(expected_layout)
        op_handle = self._next_op_handle
        self._next_op_handle += 1
        if self._local_dram is not None:
            blocks = self._normalize_blocks(blocks)
            if declaration is not None:
                indices = {}
                for index, label in enumerate(declaration):
                    indices[label] = None if label in indices else index
                if any(
                    _layout_indices(
                        declaration,
                        [ref.label for ref in refs],
                        indices_by_label=indices,
                    )
                    is None
                    for refs in blocks.values()
                ):
                    raise ValueError(
                        "deposit pieces must belong to the local key layout"
                    )
        with self._state_lock:
            if self._local_dram is None:
                self._complete(
                    op_handle,
                    dict.fromkeys(blocks, _FAILED_RESULT),
                )
            else:
                self._local_dram._pools._drain_source_completions()
                self._drain_invalidation()
                if self._g3 is not None:
                    for key, refs in blocks.items():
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
                self._local_dram.deposit(
                    op_handle,
                    blocks,
                    no_evict=no_evict,
                    hints=hints,
                    key_layout=declaration,
                )
        return op_handle

    def probe_remote(
        self,
        keys: Collection[BlockKey],
        request_id: str,
        expected_layout: list[str] | None = None,
    ) -> OpHandle:
        """Verify remote peer layout completeness without copying data."""
        declaration = self._validate_expected_layout(
            [""] if expected_layout is None else expected_layout
        )
        requested = list(declaration)
        op_handle = self._next_op_handle
        self._next_op_handle += 1
        ordered_keys = tuple(dict.fromkeys(keys))
        with self._state_lock:
            if self._local_dram is not None:
                self._local_dram._pools._drain_source_completions()
            self._drain_invalidation()
            initial_results: dict[BlockKey, OpEntryResult] = {}
            probe_keys: list[BlockKey] = []
            for key in ordered_keys:
                record = self._block_record_map.get(key)
                if record is not None and record.pending_invalidation:
                    initial_results[key] = _FAILED_RESULT
                    continue
                residency = record.local_dram if record is not None else None
                if (
                    residency is not None
                    and residency.ready_indices(requested) is not None
                ):
                    initial_results[key] = _SUCCESS_RESULT
                elif self._remote_fw_dram.query(key, request_id):
                    probe_keys.append(key)
                else:
                    initial_results[key] = OpEntryResult(
                        OpEntryStatus.UNAVAILABLE, reason=Reason.NOT_RESIDENT.value
                    )
            if not probe_keys:
                self._complete(op_handle, initial_results)
                return op_handle
            self._remote_fw_dram.probe_remote(
                op_handle,
                ordered_keys,
                tuple(probe_keys),
                declaration,
                initial_results,
                request_id,
                deadline=self._operation_deadline(),
            )
        return op_handle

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
        declaration = self._validate_expected_layout(
            [""] if expected_layout is None else expected_layout
        )
        requested = list(declaration)
        op_handle = self._next_op_handle
        self._next_op_handle += 1
        local_dram = self._local_dram
        ordered_keys = tuple(dict.fromkeys(keys))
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
                    if not self._g3.is_ready(key, declaration):
                        raise ValueError(
                            "fetch layout must match existing G3 key layout"
                        )
                    sources[key] = CacheTier.G3
                elif request_id is not None and self._remote_fw_dram.query(
                    key, request_id
                ):
                    sources[key] = CacheTier.REMOTE_G2
            evict = self._remote_fw_dram.evicts_on_finish(request_id, named_source)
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
                self._start_local_fill(
                    source,
                    {
                        key: destination
                        for key, destination in destinations.items()
                        if sources[key] is source
                    },
                    request_id,
                    deadline,
                    evict_on_finish=evict,
                    named_source=named_source,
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
        self._notify_transfer_errors(self._progress.take_completed())
        progress_items = self._pending_progress_items
        self._pending_progress_items = []
        with self._state_lock:
            if not self._closed:
                if self._g3 is not None:
                    progress_items = self._g3.poll_main(progress_items)
                if self._local_dram is not None:
                    progress_items = self._local_dram.poll_main(progress_items)
                self._remote_fw_dram.poll_main(progress_items)
                self._drain_invalidation()
        self._independent_hint_handler.poll()
        completed = self._completion_queue
        self._completion_queue = []
        if self._independent_hint_handler._pending_operations:
            completed = self._independent_hint_handler.finish(completed)
        if self._nvtx_operations:
            for handle, _ in completed:
                trace = self._nvtx_operations.pop(handle, None)
                if trace is not None:
                    trace.returned()
        return completed

    def _drain_invalidation(self) -> None:
        # Cheap when nothing is pending; otherwise a released or finished user
        # lets its source copy drop (and free capacity) without waiting for a poll.
        if self._invalidation_handler._dirty:
            self._invalidation_handler.drain()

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
        stats = self._stats
        if stats is None:
            return None
        with self._state_lock:
            resources = {
                "block_records": len(self._block_record_map),
                "in_flight_ops": self._outstanding_operations,
                "framework_pins": len(self._framework_pin_keys),
                "pinned_keys": sum(map(len, self._framework_pin_keys.values())),
                "connected_remotes": self._remote_fw_dram._connected_remote_count,
                "completed": len(self._completion_queue),
            }
            if self._local_dram is not None:
                resources["in_flight_ops"] += self._local_dram._pools.source_operations
                resources.update(self._local_dram._pools.telemetry_state())
            if self._g3 is not None:
                resources.update(self._g3.telemetry_state())
        for resource, value in resources.items():
            stats.set_gauge(STATE_METRIC, value, (resource,))
        self._stats = self._stats_factory() if self._stats_factory else None
        return stats

    def close(self) -> None:
        if self._closed:
            return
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
                    hint.failed if hint is not None else None,
                )

    def _update_block_hash_index(
        self, key: BlockKey, record: _BlockRecord | None
    ) -> None:
        """Update the owner's hash index after a residency change."""
        if record is None or record.block_hash is None:
            return
        block_hash = record.block_hash
        local = record.local_dram
        resident = record.g3 is not None or bool(
            local and local.state is _LocalDramState.READY and not local.pending_labels
        )
        entry = self._block_hash_map.get(block_hash)
        if resident or key in self._retained_g3_keys:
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
        if not keys:
            return True
        callback = self._inventory_sink_callback
        kind = "removed" if removed else "stored"
        if callback is None:
            if self._key_history_enabled:
                self._log_key_history("inventory_no_callback", keys, tier, kind)
            return False
        event = InventoryEvent(tuple(keys), tier, removed)
        try:
            callback(event)
        except Exception:
            if self._key_history_enabled:
                self._log_key_history("inventory_failed", event.keys, tier, kind)
            logger.warning("KVCR inventory sink failed", exc_info=True)
            return False
        if self._key_history_enabled:
            self._log_key_history("inventory_accepted", event.keys, tier, kind)
        return True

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
        records = self._block_record_map
        op_id = op.op_id
        for key in op.keys if keys is None else keys:
            record = records.get(key)
            if record is None:
                record = records[key] = _BlockRecord()
            ops = record.in_flight_ops
            if ops is None:
                record.in_flight_ops = {op_id}
            else:
                ops.add(op_id)

    def _remove_block_dependencies(self, op: _Op) -> None:
        self._outstanding_operations -= 1
        records = self._block_record_map
        op_id = op.op_id
        prune = self._prune_block_record
        for key in op.keys:
            record = records.get(key)
            if record is not None:
                ops = record.in_flight_ops
                if ops is not None:
                    ops.discard(op_id)
                    if not ops:
                        record.in_flight_ops = None
                if record.pending_invalidation or (
                    record.local_dram is None
                    and record.g3 is None
                    and record.fw_mem is None
                    and record.block_hash is None
                    and record.in_flight_ops is None
                ):
                    prune(key)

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
    ) -> None:
        if not blocks:
            return
        fill_handle = self._next_fill_handle
        self._next_fill_handle -= 1
        failure: OpEntryResult | None = _FAILED_RESULT
        if source is CacheTier.G3:
            if self._g3 is not None and self._g3.start_fill(
                fill_handle,
                blocks,
                deadline,
            ):
                failure = None
        elif source is CacheTier.REMOTE_G2:
            # Independent operations retain their named source across deferral.
            failure = self._remote_fw_dram.fetch(
                blocks,
                request_id,
                deadline,
                op_handle=fill_handle,
                evict_on_finish=evict_on_finish,
                named_source=named_source,
            )
        else:
            raise ValueError(f"unsupported local fill source {source.value}")
        if failure is not None:
            self._complete_local_dram_fill(
                blocks, success=False, failures=dict.fromkeys(blocks, failure)
            )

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
        label_sizes = self._label_sizes
        total = 0
        for ref in refs:
            size = label_sizes.get(ref.label)
            if size is None:
                size = self._block_sizes[ref.label.partition(":")[0]]
                label_sizes[ref.label] = size
            total += size
        return total

    def _normalize_blocks(
        self, blocks: Mapping[BlockKey, list[MemoryRef]]
    ) -> dict[BlockKey, list[_TransferRef]]:
        agent_name = self.nixl_agent_name
        fw_counts = self._framework_region_counts
        mem_ref_type = MemoryRef
        transfer_ref_cls = _TransferRef
        prev_labels: tuple[str, ...] | None = None
        prev_counts: tuple[int, ...] = ()
        prev_len = -1
        result: dict[BlockKey, list[_TransferRef]] = {}
        l0 = l1 = l2 = l3 = ""
        c0 = c1 = c2 = c3 = 0
        for key, descriptors in blocks.items():
            if type(descriptors) is list and len(descriptors) == prev_len:
                if prev_len == 4:
                    r0, r1, r2, r3 = descriptors
                    if (
                        type(r0) is mem_ref_type
                        and type(r1) is mem_ref_type
                        and type(r2) is mem_ref_type
                        and type(r3) is mem_ref_type
                        and r0.label == l0
                        and r1.label == l1
                        and r2.label == l2
                        and r3.label == l3
                        and r0.end_point_name == agent_name
                        and r1.end_point_name == agent_name
                        and r2.end_point_name == agent_name
                        and r3.end_point_name == agent_name
                    ):
                        i0 = r0.element_index
                        i1 = r1.element_index
                        i2 = r2.element_index
                        i3 = r3.element_index
                        if (
                            type(i0) is int
                            and type(i1) is int
                            and type(i2) is int
                            and type(i3) is int
                            and 0 <= i0 < c0
                            and 0 <= i1 < c1
                            and 0 <= i2 < c2
                            and 0 <= i3 < c3
                        ):
                            result[key] = [
                                transfer_ref_cls(agent_name, i0, l0),
                                transfer_ref_cls(agent_name, i1, l1),
                                transfer_ref_cls(agent_name, i2, l2),
                                transfer_ref_cls(agent_name, i3, l3),
                            ]
                            continue
                elif prev_len == 1:
                    r0 = descriptors[0]
                    if (
                        type(r0) is mem_ref_type
                        and r0.label == l0
                        and r0.end_point_name == agent_name
                    ):
                        i0 = r0.element_index
                        if type(i0) is int and 0 <= i0 < c0:
                            result[key] = [transfer_ref_cls(agent_name, i0, l0)]
                            continue
                elif prev_len > 0:
                    norm: list[_TransferRef] | None = []
                    for ref, expected_label, expected_count in zip(
                        descriptors, prev_labels, prev_counts  # type: ignore[arg-type]
                    ):
                        if type(ref) is not mem_ref_type:
                            norm = None
                            break
                        idx = ref.element_index
                        if (
                            ref.label != expected_label
                            or ref.end_point_name != agent_name
                            or type(idx) is not int
                            or idx < 0
                            or idx >= expected_count
                        ):
                            norm = None
                            break
                        norm.append(transfer_ref_cls(agent_name, idx, expected_label))
                    if norm is not None:
                        result[key] = norm
                        continue
            norm = self._normalize_descriptors(descriptors)
            result[key] = norm
            if type(descriptors) is list and norm:
                labels = tuple(ref.label for ref in norm)
                counts = tuple(fw_counts.get(lbl, -1) for lbl in labels)
                if -1 not in counts:
                    prev_labels = labels
                    prev_counts = counts
                    prev_len = len(norm)
                    if prev_len == 4:
                        l0, l1, l2, l3 = labels
                        c0, c1, c2, c3 = counts
                    elif prev_len == 1:
                        l0 = labels[0]
                        c0 = counts[0]
        return result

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
        self, layout: list[str] | None
    ) -> tuple[str, ...] | None:
        if layout is None:
            return None
        if any(not isinstance(label, str) for label in layout):
            raise ValueError("expected layout labels must be strings")
        invalid_message = "expected layout must include configured local pools"
        if not layout:
            raise ValueError(invalid_message)
        labels = set()
        for label in layout:
            pool, separator, part = label.partition(":")
            if pool not in self._block_sizes or (separator and part in ("", "*")):
                raise ValueError(invalid_message)
            if separator:
                if label in labels:
                    raise ValueError("block part labels must be unique")
                labels.add(label)

        return tuple(layout)

    def _release_local_dram_sources(
        self,
        op_id: _OpId,
        keys: Collection[BlockKey] | None = None,
    ) -> None:
        sources = self._local_dram_sources_by_op.get(op_id)
        if not sources:
            return
        released = set(sources) if keys is None else set(keys) & sources.keys()
        if self._local_dram is None:
            raise RuntimeError("controller source exists without local DRAM")
        self._local_dram._pools.release_sources(released)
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

    def _is_local_resident(self, key: BlockKey) -> bool:
        """Report local DRAM residency a new operation can still be served from.

        A discarded fill still owns its slot, but its contents are gone, so the
        block has to be sourced again from a lower tier.
        """
        record = self._block_record_map.get(key)
        return (
            record is not None
            and not record.pending_invalidation
            and record.local_dram is not None
            and record.local_dram.state is not _LocalDramState.DISCARDING
        )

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
            and key not in self._retained_g3_keys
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
        self._completion_queue.append((op_handle, entries))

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
