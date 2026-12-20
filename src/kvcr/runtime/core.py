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
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import islice
from math import ceil, gcd
from typing import TYPE_CHECKING

import msgspec

from kvcr.g3_adapters.file.backend import _G3, _G3Residency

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
from ..g3_adapters.backend import (
    _create_g3_backend,
    _OwnershipHint,
    _PeerMetadataRequest,
)
from ..hints.dispatcher import HintDispatcher
from ..hints.hint_handler import _IndependentHintHandler
from ..policy import G3LRUPolicy, LRUPolicy
from ..types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    InventoryEvent,
    MemoryRef,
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
    from ..g3_adapters.ssd_pooling.backend import _NativeResidency, _SsdPoolingG3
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
    g3: "_G3Residency | _NativeResidency | None" = None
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


@dataclass(frozen=True)
class _RemoteReadContext:
    blocks: dict[BlockKey, list[_TransferRef]]
    deadline: float
    hint: _OwnershipHint | None
    local_fill: bool


@dataclass(frozen=True)
class _StoppedRemoteRead:
    op_id: _OpId


class _KVCRCore:
    """KVCR lifecycle/state coordinator for memory-path backends."""

    def __init__(
        self,
        config: KVCRConfig,
        bindings: "KVCRBindings",
        backend_configs: KVCRBackendConfigs,
        *,
        defer_ssd_pooling: bool = False,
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
        from ..control_dispatch import _ControlDispatcher

        self._control_dispatcher = (
            _ControlDispatcher(bindings.framework_control)
            if bindings.framework_control is not None
            else None
        )
        self.framework_control = bindings.framework_control
        self._key_adapter = bindings.key_adapter
        self._g3_control = (
            self._control_dispatcher.g3 if self._control_dispatcher else None
        )
        self._ownership_hints: dict[str, _OwnershipHint] = {}
        self._remote_reads: dict[_OpId, _RemoteReadContext] = {}
        self._read_progress_events: list[object] = []
        self._stopped_read_ids: set[_OpId] = set()
        self._hint_key_adapter = bindings.key_adapter
        self._hint_opportunistic = backend_configs.remote_fw_dram.opportunistic_query
        self._inventory_sink_callback = bindings.inventory_sink
        self._capacity_needed_callback = bindings.capacity_needed_callback
        self._stats_factory = bindings.stats_factory
        local_dram_config = backend_configs.local_dram
        g3_config = backend_configs._selected_g3
        if backend_configs.ssd_pooling_g3 is not None and len(self.pool_layouts) != 1:
            raise ValueError("NIXL SSD Pooling G3 requires one pool")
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
            None
            if defer_ssd_pooling
            else _create_g3_backend(
                self, g3_config, gcd(*(size for _, size in self.pool_layouts))
            )
        )
        # Built after the backends so hint handlers can bind to them.
        self._independent_hint_handler = _IndependentHintHandler(self)
        self._hints_dispatcher = HintDispatcher(self)
        if self._control_dispatcher is not None:
            self._remote_fw_dram._control = self._control_dispatcher.dram
        self._deferred_ssd_pooling = None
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
            self._poll_progress,
            self._flush_progress,
            close_progress,
            nixl_agent_name=self.nixl_agent_name,
            nixl_listen_port=self.config.nixl_listen_port,
            dram_backends=list(dram_backends),
            memory_regions=self._memory_regions,
            startup_timeout_seconds=startup_timeout_seconds,
            wait_for_input=wait_for_input,
            needs_poll=self._remote_fw_dram.needs_progress_poll,
            schedule_poll=(
                self._request_poll if self._schedule_poll_callback is not None else None
            ),
        )

    def start(self) -> None:
        self._progress.start()

    def is_quiescent(self) -> bool:
        """Report whether native progress can still access backend resources."""
        from ..g3_adapters.ssd_pooling.backend import _SsdPoolingG3

        deferred = self._deferred_ssd_pooling
        return (
            self._progress.is_quiescent()
            and (not isinstance(self._g3, _SsdPoolingG3) or self._g3.is_quiescent())
            and (
                deferred is None
                or (
                    not deferred.thread.is_alive()
                    and deferred.token is None
                    and (deferred.backend is None or deferred.backend.is_quiescent())
                )
            )
        )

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
        from ..g3_adapters.ssd_pooling.backend import _SsdPoolingG3

        native_g3 = isinstance(g3, _SsdPoolingG3)
        recovered_keys = set(records) if native_g3 else None
        if isinstance(g3, _SsdPoolingG3):
            g3.adopt_recovery_records(records)
        admitted_before_recovery: set[BlockKey] = set()
        if self._block_record_map:
            if not isinstance(g3, _SsdPoolingG3):
                raise RecoveryMirrorError(
                    "recovered records need a core that holds none"
                )
            # Preserve any already-admitted records while adding recovered G2.
            admitted_before_recovery = {
                key
                for key, record in self._block_record_map.items()
                if record.g3 is not None or record.local_dram is not None
            }
            for key, record in records.items():
                self._block_record_map[key] = record
            records = self._block_record_map
        else:
            # Transfer, not copy: avoid a second population at normal handover.
            self._block_record_map = records

        local_dram._pools.adopt_recovery_slots(records)
        if g3 is not None and not native_g3:
            g3.adopt_recovery_records(records)
        if native_g3:
            for key in tuple(records):
                # A stale file slot is not proof of native SSD readability.
                self._prune_block_record(key)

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
                if tier is g3:
                    g3.notify_residency(key, record)
                else:
                    tier._residency_observer(key, record)
            if record.block_hash is not None:
                self._update_block_hash_index(key, record)
            if key in admitted_before_recovery or (
                recovered_keys is not None and key not in recovered_keys
            ):
                continue
            if record.local_dram is not None or g3 is None:
                source = CacheTier.LOCAL_G2
                slot_size = local_dram._pools._size_bytes(record.local_dram)
            else:
                source, slot_size = (
                    CacheTier.G3,
                    (
                        g3._size_bytes(record.g3)
                        if isinstance(g3, _G3)
                        else g3.block_size_bytes
                    ),
                )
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

    def _record_g3_hint(self, source, hashes, request_id, source_tier=None):
        from ..g3_adapters.ssd_pooling.backend import _SsdPoolingG3

        native = isinstance(self._g3, _SsdPoolingG3)
        self_source = native and source == getattr(
            self.framework_control, "endpoint", None
        )
        if request_id is not None:
            previous = self._ownership_hints.get(request_id)
            hint = _OwnershipHint(source, hashes, source_tier=source_tier)
            if previous is not None and previous.source != source:
                hint = replace(previous, failed=True)
            if hint != previous:
                self._ownership_hints[request_id] = hint
        if native and source is not None and not self_source:
            self._progress.submit(_PeerMetadataRequest(source, refresh=True))
        return None if self_source else source

    def discard_hint(self, request_id: str) -> None:
        self._remote_delivery_keys.pop(request_id, None)
        self._ownership_hints.pop(request_id, None)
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
        ssd_hint = self._preferred_ssd_hint(request_id) if remote_keys else None
        for key in keys:
            record = self._block_record_map.get(key)
            if record is not None and record.pending_invalidation:
                statuses.append((QueryStatus.MISS, None))
                continue
            residency = record.local_dram if record is not None else None
            if key in remote_keys and not (
                self._ssd_advertises(ssd_hint, key) and self._has_complete_local(key)
            ):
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
                    if self._query_remote(key, request_id):
                        statuses.append((QueryStatus.FETCHABLE, CacheTier.REMOTE_G2))
                        continue
                    if not self._has_complete_local(key):
                        residency = None
            if residency is not None and residency.state is _LocalDramState.READY:
                statuses.append((QueryStatus.HIT, CacheTier.LOCAL_G2))
            elif residency is not None and residency.state is _LocalDramState.FILLING:
                statuses.append((QueryStatus.FETCHING, CacheTier.LOCAL_G2))
            elif (
                self._g3 is not None
                and (membership := self._g3.local_contains(key)) is True
            ):
                statuses.append((QueryStatus.FETCHABLE, CacheTier.G3))
            # Remote hints are request-scoped and advisory, not block residency.
            elif request_id is not None and self._query_remote(key, request_id):
                statuses.append((QueryStatus.FETCHABLE, CacheTier.REMOTE_G2))
                if not remote_keys:
                    remote_keys = self._remote_delivery_keys.setdefault(
                        request_id, set()
                    )
                remote_keys.add(key)
            elif self._g3 is not None and membership is None:
                statuses.append((QueryStatus.FETCHING, CacheTier.G3))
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
                        if residency is not None:
                            local_dram._pools._residency_observer(key, record)
                        else:
                            g3.notify_residency(key, record)
                size_bytes = (
                    local_dram._pools._size_bytes(record.local_dram)
                    if record.local_dram is not None
                    else (
                        g3._size_bytes(record.g3)
                        if isinstance(g3, _G3)
                        else g3.block_size_bytes
                    )
                )
                blocks.append(self._block_meta(key, record, size_bytes))
            self._policy.on_align_sequence(blocks, use_current_time)
            for key in records:
                if local_dram is not None:
                    local_dram._pools._make_evictable(key)
                if g3 is not None:
                    g3.refresh_recency(key)
            if local_dram is not None:
                local_dram._pools._update_capacity_pressure()

    def deliver(
        self,
        blocks: Mapping[BlockKey, list[MemoryRef]],
        request_id: str | None = None,
    ) -> OpHandle:
        op_handle = self._next_op_handle
        self._next_op_handle += 1
        deadline = self._operation_deadline()
        local_dram = self._local_dram
        normalized = {
            key: self._normalize_descriptors(descriptors)
            for key, descriptors in blocks.items()
        }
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
                ssd_hint = self._preferred_ssd_hint(request_id) if remote_keys else None
                for key, destination in normalized.items():
                    record = self._block_record_map.get(key)
                    if record is not None and record.pending_invalidation:
                        rejected[key] = _FAILED_RESULT
                    elif key in remote_keys and (
                        not self._has_complete_local(key)
                        or (
                            not self._ssd_advertises(ssd_hint, key)
                            and self._query_remote(key, request_id)
                        )
                    ):
                        remote_blocks[key] = destination
                    elif self._is_local_resident(key):
                        local_blocks[key] = destination
                    elif self._g3 is not None:
                        membership = self._g3.local_contains(key)
                        if membership is True or (
                            membership is None
                            and not self._query_remote(key, request_id)
                        ):
                            g3_blocks[key] = destination
                        else:
                            remote_blocks[key] = destination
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
                    bool(g3_blocks)
                    + sum(map(bool, (local_blocks, g3_blocks, remote_blocks, rejected)))
                    > 1
                ):
                    self._joined_completions[op_handle] = (set(blocks), {})
                if rejected:
                    self._complete(op_handle, rejected)
                if local_dram is not None and local_blocks:
                    local_dram.deliver(op_handle, local_blocks, deadline=deadline)
                if g3_blocks:
                    admitted = self._g3.start_deliver(
                        op_handle,
                        g3_blocks,
                        deadline,
                        hint=self._read_hint(request_id),
                    )
                    rejected_g3 = g3_blocks.keys() - admitted
                    if rejected_g3:
                        self._complete(
                            op_handle, dict.fromkeys(rejected_g3, _FAILED_RESULT)
                        )
                if remote_blocks:
                    self._start_remote_read(
                        op_handle, remote_blocks, request_id, deadline, local_fill=False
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
            blocks = {
                key: self._normalize_descriptors(descriptors)
                for key, descriptors in blocks.items()
            }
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
                membership = (
                    self._g3.local_contains(key) if self._g3 is not None else False
                )
                if named_source is not None:
                    sources[key] = CacheTier.REMOTE_G2
                elif membership is True:
                    if isinstance(self._g3, _G3) and not self._g3.is_ready(
                        key, declaration
                    ):
                        raise ValueError(
                            "fetch layout must match existing G3 key layout"
                        )
                    sources[key] = CacheTier.G3
                elif request_id is not None and self._query_remote(key, request_id):
                    sources[key] = CacheTier.REMOTE_G2
                elif membership is None:
                    sources[key] = CacheTier.G3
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
        self._notify_transfer_errors(self._progress.take_completed())
        progress_items = self._pending_progress_items
        self._pending_progress_items = []
        with self._state_lock:
            if not self._closed:
                if self._g3 is not None:
                    progress_items = self._g3.poll_main(progress_items)
                if self._local_dram is not None:
                    progress_items = self._local_dram.poll_main(progress_items)
                self._remote_fw_dram.poll_main(
                    self._finish_remote_reads(progress_items)
                )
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
        with self._poll_schedule_lock:
            self._poll_schedule_enabled = False
        # Keep the SSD grant until startup has stopped and the Agent closes.
        if self._deferred_ssd_pooling is not None:
            self._deferred_ssd_pooling.stop()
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
        from ..g3_adapters.ssd_pooling.backend import _SsdPoolingG3

        deferred = self._deferred_ssd_pooling
        native_quiescent = (
            self._progress.is_quiescent()
            and (not isinstance(self._g3, _SsdPoolingG3) or self._g3.is_quiescent())
            and (
                deferred is None
                or (
                    not deferred.thread.is_alive()
                    and (deferred.backend is None or deferred.backend.is_quiescent())
                )
            )
        )
        if not native_quiescent:
            logger.error(
                "KVCR progress loop is not quiescent after close; leaving "
                "backend resources in place to avoid racing native transfers, "
                "operations, or registrations"
            )
            raise progress_error or RuntimeError(
                "KVCR progress loop is not quiescent after close"
            )

        for trace in self._nvtx_operations.values():
            trace.shutdown_unresolved("op.shutdown_unreturned")
        self._nvtx_operations.clear()
        try:
            self._close_main_resources()
        except BaseException as error:
            # The progress failure came first and explains this one.
            raise error from progress_error
        if self._deferred_ssd_pooling is not None:
            self._deferred_ssd_pooling.finish()
            self._deferred_ssd_pooling = None
        self._closed = True
        if progress_error is not None:
            raise progress_error

    def _close_hint_handlers(self) -> None:
        with self._state_lock:
            self._hints_dispatcher.close()

    def _close_main_resources(self) -> None:
        self._remote_delivery_keys.clear()
        self._no_retain.clear()
        self._remote_reads.clear()
        self._ownership_hints.clear()
        self._stopped_read_ids.clear()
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
                    "local_ready=%d local_filling=%d g3_fetchable=%d g3_retry=%d "
                    "remote_fetchable=%d misses=%d opportunistic=%s "
                    "hint_present=%s hint_invalidated=%s",
                    request_id,
                    self.nixl_agent_name,
                    len(statuses),
                    ordinal,
                    statuses.count((QueryStatus.HIT, CacheTier.LOCAL_G2)),
                    statuses.count((QueryStatus.FETCHING, CacheTier.LOCAL_G2)),
                    statuses.count((QueryStatus.FETCHABLE, CacheTier.G3)),
                    statuses.count((QueryStatus.FETCHING, CacheTier.G3)),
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
    ) -> None:
        if not blocks:
            return
        fill_handle = self._next_fill_handle
        self._next_fill_handle -= 1
        if source is CacheTier.G3:
            admitted = (
                self._g3.start_fill(
                    fill_handle,
                    blocks,
                    deadline,
                    hint=self._read_hint(request_id),
                )
                if self._g3 is not None
                else frozenset()
            )
        elif source is CacheTier.REMOTE_G2:
            self._start_remote_read(
                fill_handle,
                blocks,
                request_id,
                deadline,
                local_fill=True,
                evict_on_finish=evict_on_finish,
                named_source=named_source,
            )
            admitted = frozenset(blocks)
        else:
            raise ValueError(f"unsupported local fill source {source.value}")
        rejected = blocks.keys() - admitted
        if rejected:
            self._complete_local_dram_fill(rejected, success=False)

    def _read_hint(self, request_id: str | None) -> _OwnershipHint | None:
        return self._ownership_hints.get(request_id) if request_id is not None else None

    def _query_remote(self, key: BlockKey, request_id: str | None) -> bool:
        from ..g3_adapters.ssd_pooling.backend import _SsdPoolingG3

        if not isinstance(self._g3, _SsdPoolingG3):
            return self._remote_fw_dram.query(key, request_id)
        hint = self._read_hint(request_id)
        if hint is not None and hint.source == getattr(
            self.framework_control, "endpoint", None
        ):
            return False
        if self._remote_fw_dram.query(key, request_id):
            return True
        if hint is None or hint.failed or hint.source is None:
            return False
        return bool(
            self._hint_key_adapter is not None
            and (
                self._hint_opportunistic
                or self._hint_key_adapter.encode_to_router(key) in hint.block_hashes
            )
        )

    def _preferred_ssd_hint(self, request_id: str | None) -> _OwnershipHint | None:
        from ..g3_adapters.ssd_pooling.backend import _SsdPoolingG3

        hint = self._read_hint(request_id)
        if (
            hint is not None
            and hint.source_tier == "ssd"
            and not hint.failed
            and hint.source is not None
            and isinstance(self._g3, _SsdPoolingG3)
            and self._g3.supports_peer_reads
            and hint.source != getattr(self.framework_control, "endpoint", None)
        ):
            return hint
        return None

    def _ssd_advertises(self, hint: _OwnershipHint | None, key: BlockKey) -> bool:
        adapter = self._hint_key_adapter
        return (
            hint is not None
            and adapter is not None
            and adapter.encode_to_router(key) in hint.block_hashes
        )

    def _start_preferred_ssd_read(
        self,
        backend: "_SsdPoolingG3",
        handle: OpHandle,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        request_id: str | None,
        deadline: float,
        *,
        hint: _OwnershipHint,
        local_fill: bool,
    ) -> None:
        def retry(keys: Collection[BlockKey], cause: str) -> Collection[BlockKey]:
            started_at = self._timer()
            outcome = "unavailable"
            if self._clock() < deadline and self._read_hint(request_id) is hint:
                retry_blocks = {}
                for key in keys:
                    record = self._block_record_map.get(key)
                    if record is not None and record.pending_invalidation:
                        continue
                    if local_fill and (
                        record is None
                        or record.local_dram is None
                        or record.local_dram.state is not _LocalDramState.FILLING
                    ):
                        continue
                    retry_blocks[key] = blocks[key]
                if retry_blocks:
                    # The legacy subset may still own ("target", handle).
                    retry_handle = self._next_fill_handle
                    self._next_fill_handle -= 1
                    reason = self._remote_fw_dram._start_target_pull(
                        retry_blocks,
                        request_id,
                        deadline,
                        retry_handle,
                        local_fill=local_fill,
                        evict_on_finish=False,
                        completion_handle=handle,
                    )
                    if reason is None:
                        self._record_duration("hint_ssd_fallback", started_at, cause)
                        return retry_blocks.keys()
                    outcome = "rejected"
            self._record_duration("hint_ssd_fallback", started_at, outcome)
            return ()

        started_at = self._timer()
        admitted = backend._start_read(
            "fill" if local_fill else "deliver",
            handle,
            blocks,
            deadline,
            hint=hint,
            retry_misses=lambda keys: retry(keys, "miss"),
        )
        self._record_duration(
            "hint_read_path", started_at, "ssd" if admitted else "ssd_rejected"
        )
        rejected = blocks.keys() - admitted
        if rejected:
            failed = rejected.difference(retry(rejected, "admission"))
            if failed:
                if local_fill:
                    self._complete_local_dram_fill(failed, success=False)
                else:
                    self._complete(handle, dict.fromkeys(failed, _FAILED_RESULT))

    def _start_remote_read(
        self,
        handle: OpHandle,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        request_id: str | None,
        deadline: float,
        *,
        local_fill: bool,
        evict_on_finish: bool | None = None,
        named_source: _NamedSource | None = None,
    ) -> None:
        if evict_on_finish is None:
            evict_on_finish = self._remote_fw_dram.evicts_on_finish(
                request_id, named_source
            )
        if self._g3 is None or named_source is not None:
            if local_fill:
                failure = self._remote_fw_dram.fetch(
                    blocks,
                    request_id,
                    deadline,
                    op_handle=handle,
                    evict_on_finish=evict_on_finish,
                    named_source=named_source,
                )
                if failure is not None:
                    self._complete_local_dram_fill(
                        blocks, success=False, failures=dict.fromkeys(blocks, failure)
                    )
            else:
                self._remote_fw_dram.deliver(
                    handle, blocks, request_id, deadline=deadline
                )
            return
        from ..g3_adapters.ssd_pooling.backend import _SsdPoolingG3

        hint = self._read_hint(request_id)
        if (
            isinstance(self._g3, _SsdPoolingG3)
            and not evict_on_finish
            and (ssd_hint := self._preferred_ssd_hint(request_id)) is not None
        ):
            preferred = {
                key: refs
                for key, refs in blocks.items()
                if self._ssd_advertises(ssd_hint, key)
            }
            if preferred:
                if not local_fill:
                    self._joined_completions.setdefault(handle, (set(blocks), {}))
                self._start_preferred_ssd_read(
                    self._g3,
                    handle,
                    preferred,
                    request_id,
                    deadline,
                    hint=ssd_hint,
                    local_fill=local_fill,
                )
                blocks = {
                    key: refs for key, refs in blocks.items() if key not in preferred
                }
                if not blocks:
                    return
        context = _RemoteReadContext(dict(blocks), deadline, hint, local_fill)
        self._remote_reads[("target", handle)] = context
        own_source = (
            isinstance(self._g3, _SsdPoolingG3)
            and context.hint is not None
            and context.hint.source == getattr(self.framework_control, "endpoint", None)
        )
        if isinstance(self._g3, _SsdPoolingG3) and hint is not None and not own_source:
            path = "dram" if hint.source_tier == "dram" else "legacy"
            self._record_duration("hint_read_path", self._timer(), path)
        if (
            not own_source
            and self._remote_fw_dram._start_target_pull(
                blocks,
                request_id,
                deadline,
                handle,
                local_fill=local_fill,
                evict_on_finish=evict_on_finish,
            )
            is None
        ):
            return
        self._remote_reads.pop(("target", handle), None)
        admitted = self._start_g3_read(
            handle, blocks, blocks, deadline, hint=context.hint, local_fill=local_fill
        )
        rejected = blocks.keys() - admitted
        if local_fill:
            if rejected:
                self._complete_local_dram_fill(rejected, success=False)
        else:
            self._complete(handle, dict.fromkeys(rejected, _FAILED_RESULT))

    def _finish_remote_reads(self, items: list[object]) -> list[object]:
        from ..backends.remote_ops import _TargetPullOp, _TargetPullState

        remaining = []
        for item in items:
            if isinstance(item, _StoppedRemoteRead):
                self._remote_reads.pop(item.op_id, None)
                continue
            if not isinstance(item, _TargetPullOp):
                remaining.append(item)
                continue
            context = self._remote_reads.pop(item.op_id, None)
            if (
                context is None
                or item.state is not _TargetPullState.FINISHED
                or item.uncertain
            ):
                remaining.append(item)
                continue
            successful = item.completed_keys if item.success else set()
            admitted = self._start_g3_read(
                item.op_id[1],
                {
                    key: refs
                    for key, refs in context.blocks.items()
                    if key not in successful
                },
                item.keys,
                context.deadline,
                hint=context.hint,
                local_fill=context.local_fill,
            )
            if not admitted:
                remaining.append(item)
                continue
            # Core owns this terminal result now. Original DRAM processing is
            # unchanged for every operation without an admitted G3 continuation.
            self._remove_block_dependencies(item)
            if self._key_history_enabled:
                self._log_key_history(
                    "remote_fetch_completed"
                    if item.local_fill
                    else "remote_deliver_completed",
                    successful,
                    CacheTier.REMOTE_G2,
                    request_id=item.request_id,
                    op_handle=item.op_id[1],
                )
            if item.local_fill:
                if successful:
                    self._complete_local_dram_fill(successful, success=True)
                failed = item.keys - successful - admitted
                if failed:
                    self._complete_local_dram_fill(failed, success=False)
            else:
                from .progress import _SUCCESS_RESULT

                self._complete(
                    item.op_id[1],
                    {
                        key: _SUCCESS_RESULT if key in successful else _FAILED_RESULT
                        for key in item.keys - admitted
                    },
                )
        return remaining

    def _poll_progress(
        self, progress: _KVCRProgress, submissions: list[object]
    ) -> tuple[dict[object, object], bool]:
        from ..backends.remote_ops import _TargetPullOp, _TargetPullState
        from ..g3_adapters.ssd_pooling.backend import _SsdPoolingG3

        work = self._control_dispatcher.poll() if self._control_dispatcher else False
        from ..guard_ssd_pooling import _DetachSsdPooling, _InstallSsdPooling

        dram_items = []
        for item in submissions:
            if isinstance(item, (_InstallSsdPooling, _DetachSsdPooling)):
                item.install(progress)
                continue
            if isinstance(item, _PeerMetadataRequest):
                if isinstance(self._g3, _SsdPoolingG3):
                    self._g3.request_peer(item.endpoint, refresh=item.refresh)
            else:
                dram_items.append(item)
        if self._g3_control is not None:
            messages = self._g3_control.recv()
            if isinstance(self._g3, _SsdPoolingG3):
                work |= self._g3.poll_peer_control(messages)
            else:
                # A current KVCR without native G3 explicitly declines capability.
                for raw in messages:
                    try:
                        payload = msgspec.msgpack.decode(raw)
                    except (TypeError, msgspec.DecodeError):
                        continue
                    if not isinstance(payload, dict):
                        continue
                    request = payload.get("g3_request")
                    endpoint = payload.get("sender_control_endpoint")
                    local_endpoint = payload.get("source_control_endpoint")
                    if local_endpoint is not None and (
                        not isinstance(local_endpoint, str)
                        or not 1 <= len(local_endpoint) <= 2048
                    ):
                        continue
                    if isinstance(request, dict) and isinstance(endpoint, str):
                        self._g3_control.send(
                            endpoint,
                            msgspec.msgpack.encode(
                                {
                                    "type": "kvcr_g3",
                                    "sender_control_endpoint": local_endpoint
                                    or getattr(
                                        self.framework_control, "endpoint", None
                                    ),
                                    "source_control_endpoint": endpoint,
                                    "sender_incarnation": "0" * 32,
                                    "g3_reply": {
                                        "token": request.get("token"),
                                        "capability": None,
                                    },
                                }
                            ),
                        )
        events, observed = self._remote_fw_dram.poll_progress(progress, dram_items)
        self._stopped_read_ids.intersection_update(progress._in_flight_ops)
        for op_id, op in progress._in_flight_ops.items():
            if (
                op_id not in self._stopped_read_ids
                and isinstance(op, _TargetPullOp)
                and (
                    progress._stop_requested
                    or op.state
                    in (_TargetPullState.WAITING_TERMINAL, _TargetPullState.QUARANTINED)
                    or isinstance(events.get(op_id), Mapping)
                    and (
                        events[op_id].get("terminal", True) is not True
                        or events[op_id].get("success") is True
                        and events[op_id].get("cancelled", False)
                    )
                )
            ):
                self._stopped_read_ids.add(op_id)
                self._read_progress_events.append(_StoppedRemoteRead(op_id))
        return events, work or observed

    def _flush_progress(self) -> list[object]:
        events = self._read_progress_events
        self._read_progress_events = []
        return [*events, *self._remote_fw_dram.flush_progress()]

    def _start_g3_read(
        self,
        op_handle: OpHandle,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        expected: Collection[BlockKey],
        deadline: float,
        *,
        hint: _OwnershipHint | None,
        local_fill: bool,
    ) -> frozenset[BlockKey]:
        """Hand quiescent DRAM misses to G3 without reusing successful destinations."""
        if not blocks or self._g3 is None or self._clock() >= deadline:
            return frozenset()
        created_join = not local_fill and op_handle not in self._joined_completions
        if created_join:
            self._joined_completions[op_handle] = (set(expected), {})
        destinations = blocks
        admitted = (
            self._g3.start_fill(op_handle, destinations, deadline, hint=hint)
            if local_fill
            else self._g3.start_deliver(op_handle, destinations, deadline, hint=hint)
        )
        if created_join and not admitted:
            self._joined_completions.pop(op_handle)
        return admitted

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
        return sum(self._block_sizes[ref.label.partition(":")[0]] for ref in refs)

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
        if success:
            self._record_transfer_counters(scope, block_count, byte_count)

    def _record_transfer_counters(
        self, scope: str, block_count: int, byte_count: int
    ) -> None:
        stats = self._stats
        if stats is not None:
            stats.increase_counter(TRANSFER_BLOCKS_METRIC, block_count, (scope,))
            stats.increase_counter(TRANSFER_BYTES_METRIC, byte_count, (scope,))
