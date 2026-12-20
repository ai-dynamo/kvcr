# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Public northbound API for the KV Cache Runner."""

import contextlib
import logging
from collections.abc import Callable, Collection, Iterable, Mapping
from typing import TYPE_CHECKING

import msgspec

from .config import (
    FrameworkControl,
    InventorySink,
    KeyAdapter,
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    TelemetryStats,
)
from .g3_adapters.backend import _check_g3_backend
from .runtime.core import (  # noqa: F401 - public re-exports
    DURATION_METRIC,
    STATE_METRIC,
    TRANSFER_BLOCKS_METRIC,
    TRANSFER_BYTES_METRIC,
    UNSERVED_BLOCKS_METRIC,
    _KVCRCore,
)
from .service import recovery_journal as _recovery
from .service.protocol import KVCRPoolHold
from .types import (
    BlockKey,
    CacheTier,
    KVCRStartupError,
    MemoryRef,
    OpHandle,
    OpResult,
    PinHandle,
    PinRequestId,
    PinResult,
    QueryStatus,
    ReleaseHandle,
    ReleaseResult,
)

if TYPE_CHECKING:
    from .policy import KVCachePolicy


logger = logging.getLogger(__name__)


# Startup failure is terminal for the process. Retain native resources until exit
# because they may still own backends or access a service-owned mapping.
_NONQUIESCENT_STARTUP_RESOURCES: list[tuple[_KVCRCore, KVCRPoolHold | None]] = []


class KVCRBindings(msgspec.Struct, frozen=True):
    """Framework services and integration callbacks used by KVCR."""

    # Framework-owned source pinning, if used; cancellation is optional.
    request_pin: Callable[[Collection[BlockKey]], PinRequestId] | None = None
    poll_pin_results: Callable[[], Iterable[tuple[PinRequestId, PinResult]]] | None = (
        None
    )
    release_pin: Callable[[PinHandle], bool] | None = None
    cancel_pin_request: Callable[[PinRequestId], None] | None = None

    # Control, key translation (required on primaries), and inventory reporting.
    framework_control: FrameworkControl | None = None
    key_adapter: KeyAdapter | None = None
    inventory_sink: InventorySink | None = None

    # Capacity pressure, telemetry, and placement policy.
    capacity_needed_callback: Callable[[list[tuple[str, int]]], None] | None = None
    stats_factory: Callable[[], TelemetryStats] | None = None
    policy: "KVCachePolicy | None" = None

    # Resilience and transfer lifecycle events (logged by default), and poll scheduling.
    on_resilience_event: Callable[[Exception], None] | None = None
    schedule_poll: Callable[[], None] | None = None


class KVCR:
    """Framework-facing KV Cache Runner. Call its methods from a single thread."""

    # TODO: Accept hot-start metadata and a side-process heartbeat/handoff binding.
    def __init__(
        self,
        config: KVCRConfig,
        bindings: KVCRBindings,
        backend_configs: KVCRBackendConfigs,
        guard_config: KVCRGuardConfig | None = None,
    ) -> None:
        if not callable(getattr(bindings.key_adapter, "encode_to_router", None)):
            raise ValueError(
                "KVCR primary requires a callable key_adapter.encode_to_router()"
            )
        g3 = backend_configs._selected_g3
        if guard_config is None or guard_config.ssd_assignment is None:
            _check_g3_backend(g3)
        if g3 is not None and g3.placement is not None:
            from .g3_adapters.placement import resolve_g3_placement

            backend_configs = resolve_g3_placement(
                backend_configs, bindings.framework_control, config.pool_layouts
            )
        options = backend_configs.ssd_pooling_g3
        if guard_config is not None and options is not None:
            from .guard_ssd import (
                SSDAssignment,
                read_ssd_device,
                ssd_compatibility_digest,
            )

            disks = options.agent_config.get("disks", ())
            if not isinstance(disks, (tuple, list)) or not 1 <= len(disks) <= 128:
                raise ValueError("Guard SSD requires 1-128 provisioned disks")
            if any(
                not isinstance(disk, Mapping)
                or not isinstance(disk.get("path"), str)
                or not disk["path"]
                for disk in disks
            ):
                raise ValueError("Guard SSD requires explicit disk paths")
            if any(disk.get("create", False) for disk in disks):
                raise ValueError("Guard SSD requires existing v2 media")
            group = f"pool_{guard_config.guard_index}".encode()
            namespace = options.namespace.encode()
            digest = ssd_compatibility_digest(guard_config.compatibility_digest)
            assignment = guard_config.ssd_assignment
            if assignment is None:
                assignment = SSDAssignment(
                    group,
                    namespace,
                    digest,
                    tuple(read_ssd_device(disk["path"]) for disk in disks),
                )
            elif assignment.group != group:
                raise ValueError("SSD assignment group does not match Guard")
            elif assignment.namespace != namespace:
                raise ValueError("SSD assignment namespace does not match SSD Pooling")
            elif assignment.compatibility_digest != digest:
                raise ValueError(
                    "SSD assignment compatibility digest does not match Guard"
                )
            guard_config = msgspec.structs.replace(
                guard_config,
                ssd_mode=guard_config.ssd_mode or "shared",
                ssd_assignment=assignment,
            )
        claimed: _recovery.ClaimedPool | None = None
        pool_hold: KVCRPoolHold | None = None
        core: _KVCRCore | None = None
        try:
            if guard_config is None:
                core = _KVCRCore(config, bindings, backend_configs)
            else:
                claimed = _recovery.claim_guarded_pool(
                    config, guard_config, bindings, backend_configs
                )
                pool_hold = claimed.hold
                core = _recovery.claimed_core(
                    config, bindings, backend_configs, claimed
                )
                _recovery.adopt_claimed_pool(core, claimed)
            core.start()
            _recovery.commit_claimed_pool(claimed)
            if guard_config is not None and guard_config.ssd_mode is not None:
                from .guard_ssd_pooling import _DeferredSsdPooling

                deferred = _DeferredSsdPooling(
                    core,
                    backend_configs.ssd_pooling_g3,
                    guard_config.ssd_assignment,
                    guard_config.ssd_mode,
                    lambda: pool_hold.claim_ssd(
                        guard_config.ssd_assignment, cancel_event=deferred.stop_event
                    ),
                    pool_hold.release_ssd,
                )
                core._deferred_ssd_pooling = deferred
                deferred.start()
        except BaseException as exc:
            close_failed = False
            if core is not None:
                try:
                    core.close()
                except BaseException:
                    close_failed = True
            if core is not None and (close_failed or not core.is_quiescent()):
                # A close that raised may have kept the adopted listener even
                # though NIXL went quiescent; a Guard resumed beside it would
                # split the endpoint. Retained until this process dies, when
                # the pidfd frees the pool.
                _NONQUIESCENT_STARTUP_RESOURCES.append((core, pool_hold))
                if isinstance(exc, Exception):
                    raise KVCRStartupError(str(exc)) from exc
            elif pool_hold is not None:
                with contextlib.suppress(BaseException):
                    pool_hold.release(activated=False)
            raise
        self._core = core
        self._pool_hold = pool_hold
        core.enable_poll_scheduling()

    @property
    def config(self) -> KVCRConfig:
        return self._core.config

    def submit_hint(
        self,
        hints: msgspec.Struct,
        request_id: str | None = None,
    ) -> None:
        """Submit a msgspec envelope conforming to the hint protocol."""
        self._core.submit_hint(hints, request_id)

    def discard_hint(self, request_id: str) -> None:
        """Discard request-scoped router hints."""
        self._core.discard_hint(request_id)

    def query(
        self,
        keys: Collection[BlockKey],
        request_id: str | None = None,
    ) -> list[tuple[QueryStatus, CacheTier | None]]:
        """Return the best currently known status and tier for each key."""
        return self._core.query(keys, request_id)

    def align_sequence(
        self, ordered_keys: list[BlockKey], use_current_time: bool = False
    ) -> None:
        """Record sequence positions and align recency for ready managed keys."""
        self._core.align_sequence(ordered_keys, use_current_time)

    def deliver(
        self,
        blocks: Mapping[BlockKey, list[MemoryRef]],
        request_id: str | None = None,
    ) -> OpHandle:
        """Asynchronously deliver whole blocks or named parts to caller destinations."""
        return self._core.deliver(blocks, request_id)

    def deposit(
        self,
        blocks: Mapping[BlockKey, list[MemoryRef]],
        no_evict: bool = False,
        hints: object | None = None,
        *,
        expected_layout: list[str] | None = None,
    ) -> OpHandle:
        """Asynchronously copy blocks into KVCR-managed storage."""
        return self._core.deposit(
            blocks, no_evict, hints, expected_layout=expected_layout
        )

    def fetch(
        self,
        keys: Collection[BlockKey],
        request_id: str | None = None,
        expected_layout: list[str] | None = None,
        hints: object | None = None,
    ) -> OpHandle:
        """Asynchronously fetch blocks into KVCR-managed storage."""
        return self._core.fetch(keys, request_id, expected_layout, hints)

    def release(
        self,
        handles: Collection[ReleaseHandle],
    ) -> list[ReleaseResult]:
        """Release block residency claims."""
        return self._core.release(handles)

    def poll_completed(self) -> Iterable[OpResult]:
        """Drain completed operation results."""
        return self._core.poll_completed()

    def abort(
        self,
        op_handle: OpHandle,
        keys: Collection[BlockKey] | None = None,
    ) -> bool:
        """Best-effort abort an operation or selected entries."""
        return self._core.abort(op_handle, keys)

    def get_stats(self) -> TelemetryStats | None:
        """Return telemetry state when telemetry is enabled."""
        return self._core.get_stats()

    def close(self) -> None:
        """Stop progress and release controller-held resources.

        A core that failed to close but reached quiescence still gives the pool
        back: nothing is moving through it.
        """
        try:
            self._core.close()
        except BaseException:
            if not self._core.is_quiescent():
                raise
            try:
                self._release_pool_hold()
            except BaseException:
                # The core failure is the cause; this is its consequence.
                logger.exception("Failed to release the KVCR pool after close")
            raise
        self._release_pool_hold()

    def _release_pool_hold(self) -> None:
        pool_hold = self._pool_hold
        if pool_hold is not None:
            pool_hold.release()
            self._pool_hold = None
