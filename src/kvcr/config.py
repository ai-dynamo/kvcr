# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Construction and integration configuration for KVCR."""

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol

import msgspec

from .identity import _prefix
from .types import (
    BlockKey,
    InventoryEvent,
    LocalDramRegions,
    PoolBlockLayouts,
    RegionDescriptor,
)

InventorySink = Callable[[InventoryEvent], None]


def _validate_pool_layouts(pool_layouts: PoolBlockLayouts) -> None:
    if not pool_layouts:
        raise ValueError("pool_layouts must contain at least one pool")
    names = []
    for pool_name, block_size_bytes in pool_layouts:
        if not isinstance(pool_name, str):
            raise ValueError("pool_layouts pool name must be a string")
        if ":" in pool_name:
            raise ValueError("pool_layouts pool names cannot contain a colon")
        if pool_name.startswith("!"):
            raise ValueError("pool_layouts pool names cannot start with '!'")
        if type(block_size_bytes) is not int or block_size_bytes <= 0:
            raise ValueError("pool_layouts block size must be a positive integer")
        names.append(pool_name)
    if len(names) != len(set(names)):
        raise ValueError("pool_layouts pool names must be unique")
    if len(names) > 1 and "" in names:
        raise ValueError("pool_layouts cannot use an empty name with multiple pools")


def _normalize_backend_options(options: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(options, Mapping):
        raise ValueError("backend_options must be a mapping of string keys to strings")
    normalized: dict[str, str] = {}
    for key, value in options.items():
        if not isinstance(key, str) or not key:
            raise ValueError("backend_options keys must be non-empty strings")
        if not isinstance(value, str):
            raise ValueError(f"backend_options value for {key!r} must be a string")
        normalized[key] = value
    return normalized


class LocalDramOptions(msgspec.Struct, frozen=True):
    pools: LocalDramRegions
    backend: str = "UCX"
    backend_options: Mapping[str, str] = msgspec.field(default_factory=dict)


# Early pinning optimization was considered, but its complexity outweighed the benefit.
class RemoteFWDramOptions(msgspec.Struct, frozen=True):
    eager_ctrl_connect: bool = True
    opportunistic_query: bool = False
    metadata_retry_interval_ms: int = 100
    backend: str = "UCX"
    backend_options: Mapping[str, str] = msgspec.field(default_factory=dict)


class G3Options(msgspec.Struct, frozen=True, kw_only=True):
    """Bounded file-backed cache storage owned by this KVCR process.

    Per-file capacity is rounded down to complete slots and must fit at least one.
    """

    paths: tuple[Path, ...]
    capacity_bytes_per_file: int
    backend: str = "GDS_MT"
    backend_options: Mapping[str, str] = msgspec.field(default_factory=dict)


class G4ObjectOptions(msgspec.Struct, frozen=True, kw_only=True):
    """S3-compatible G4 storage through a NIXL object backend."""

    bucket: str
    endpoint: str
    access_key: str
    secret_key: str
    prefix: str
    region: str = ""
    session_token: str = ""
    accelerated: bool = False
    backend: str = "OBJ"
    backend_options: Mapping[str, str] = msgspec.field(default_factory=dict)

    def __post_init__(self) -> None:
        _prefix(self.prefix)
        for name in ("bucket", "endpoint", "access_key", "secret_key", "backend"):
            value = getattr(self, name)
            if type(value) is not str or not value:
                raise ValueError(f"G4 object {name} must be non-empty")
        if "/" in self.bucket or any(char.isspace() for char in self.bucket):
            raise ValueError("G4 object bucket must be a single path segment")
        if type(self.region) is not str or type(self.session_token) is not str:
            raise TypeError("G4 object region and session_token must be strings")
        if type(self.accelerated) is not bool:
            raise TypeError("accelerated must be a bool")
        _validate_g4_backend_options(self.backend_options)

    def __repr__(self) -> str:
        return (
            f"G4ObjectOptions(bucket={self.bucket!r}, endpoint={self.endpoint!r}, "
            f"prefix={self.prefix!r})"
        )


class G4DocaMemosOptions(msgspec.Struct, frozen=True, kw_only=True):
    """NVMe KV storage through the NIXL DOCA_MEMOS backend."""

    device_name: str
    prefix: str
    num_tasks: int | None = None
    nguid: str = ""
    backend: str = "DOCA_MEMOS"
    backend_options: Mapping[str, str] = msgspec.field(default_factory=dict)

    def __post_init__(self) -> None:
        _prefix(self.prefix)
        if type(self.device_name) is not str or not self.device_name:
            raise ValueError("G4 memos device_name must be non-empty")
        if type(self.backend) is not str or not self.backend:
            raise ValueError("G4 memos backend must be non-empty")
        if self.num_tasks is not None and (
            type(self.num_tasks) is not int or self.num_tasks < 1
        ):
            raise ValueError("G4 memos num_tasks must be a positive integer")
        if type(self.nguid) is not str:
            raise ValueError("G4 memos nguid must be a string")
        _validate_g4_backend_options(self.backend_options)


def _validate_g4_backend_options(options: Mapping[str, str]) -> None:
    if not isinstance(options, Mapping) or any(
        type(key) is not str or type(value) is not str for key, value in options.items()
    ):
        raise TypeError("G4 backend options must map strings to strings")


class G4FileOptions(msgspec.Struct, frozen=True, kw_only=True):
    """Shared file storage through a NIXL file backend."""

    root: Path
    backend: str = "POSIX"
    backend_options: Mapping[str, str] = msgspec.field(default_factory=dict)
    # O_DIRECT for POSIX file opens. Other file backends reject it.
    use_direct_io: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path):
            raise TypeError("G4 file root must be a path")
        if type(self.backend) is not str or not self.backend:
            raise ValueError("G4 file backend must be non-empty")
        _validate_g4_backend_options(self.backend_options)
        if type(self.use_direct_io) is not bool:
            raise ValueError("use_direct_io must be a boolean")
        if self.use_direct_io and self.backend != "POSIX":
            raise ValueError("use_direct_io requires the POSIX file backend")
        if self.use_direct_io and not getattr(os, "O_DIRECT", 0):
            raise ValueError("use_direct_io requires O_DIRECT support")


class G4Options(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Shared G4 storage through NIXL.

    Configure ``file`` or supply one or both of ``obj`` and ``memos``.
    """

    file: G4FileOptions | None = None
    obj: G4ObjectOptions | None = None
    memos: G4DocaMemosOptions | None = None
    prefix: str = "kvcr"
    max_write_batch: int = 64
    max_inflight_writes: int = 16
    write_workers: int = 1
    # Keep several spills moving when a full G2 pool needs capacity. Bounded by
    # max_inflight_writes and by a quarter of the pool, so most of a small pool
    # stays resident.
    spill_ahead_blocks: int = 16
    # Presence checks run on their own worker thread. One call checks this
    # many keys.
    max_query_keys: int = 64
    # Blocks read by one NIXL transfer. A larger load is split into transfers.
    max_read_batch: int = 64
    max_inflight_reads: int = 4
    # Independent read lanes (own worker thread each). A load job runs to
    # completion on one lane. Each lane keeps up to max_inflight_reads
    # transfers in flight.
    read_workers: int = 1
    max_cached_keys: int = 4096
    # Keys this process wrote or read. Query and reads trust them without a
    # presence check, so blocks must stay immutable and retained by their owner.
    max_persisted_keys: int = 65536
    max_pending_queries: int = 64
    # A presence-check batch is closed at this many keys. The single check
    # worker answers batches in order, so a prompt's first keys do not wait for
    # tens of thousands of later ones.
    query_batch_keys: int = 512
    # Look a key up under every block size on its own thread. Without it the
    # sizes run one after another on the check worker.
    parallel_size_queries: bool = True
    max_pending_query_keys: int = 65536
    max_pending_fills: int = 16
    max_pending_read_bytes: int = 64 * 1024**3
    # Read into framework CPU memory directly instead of staging through G2.
    direct_delivery: bool = True
    poll_interval_seconds: float = 0.001
    # Consecutive failed checks that open the breaker; 0 disables it. A check
    # that hangs past the operation timeout opens it at once.
    breaker_failures: int = 3
    # First wait before a probe check; each failed probe doubles it up to the max.
    breaker_min_backoff_seconds: float = 1.0
    breaker_max_backoff_seconds: float = 30.0
    # With telemetry enabled, log a key whose presence check has waited this
    # long, queued or running, at most once per this interval.
    slow_query_log_seconds: float = 5.0

    def __post_init__(self) -> None:
        _prefix(self.prefix)
        for name in (
            "max_write_batch",
            "max_inflight_writes",
            "write_workers",
            "spill_ahead_blocks",
            "max_query_keys",
            "max_read_batch",
            "max_inflight_reads",
            "read_workers",
            "max_cached_keys",
            "max_persisted_keys",
            "max_pending_queries",
            "query_batch_keys",
            "max_pending_query_keys",
            "max_pending_fills",
            "max_pending_read_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"G4 {name} must be a positive integer")
        if type(self.direct_delivery) is not bool:
            raise ValueError("G4 direct_delivery must be a boolean")
        interval = self.poll_interval_seconds
        if (
            isinstance(interval, bool)
            or not isinstance(interval, (int, float))
            or not 0 < interval < float("inf")
        ):
            raise ValueError("G4 poll_interval_seconds must be positive and finite")
        failures = self.breaker_failures
        if type(failures) is not int or failures < 0:
            raise ValueError("G4 breaker_failures must be a non-negative integer")
        for name in (
            "breaker_min_backoff_seconds",
            "breaker_max_backoff_seconds",
            "slow_query_log_seconds",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 < value < float("inf")
            ):
                raise ValueError(f"G4 {name} must be positive and finite")
        if self.breaker_min_backoff_seconds > self.breaker_max_backoff_seconds:
            raise ValueError(
                "G4 breaker_min_backoff_seconds must not exceed "
                "breaker_max_backoff_seconds"
            )
        if self.write_workers > self.max_inflight_writes:
            raise ValueError("G4 write_workers must not exceed max_inflight_writes")
        if self.obj is not None and not isinstance(self.obj, G4ObjectOptions):
            raise TypeError("G4 obj must be G4ObjectOptions")
        if self.memos is not None and not isinstance(self.memos, G4DocaMemosOptions):
            raise TypeError("G4 memos must be G4DocaMemosOptions")
        if self.file is not None and (self.obj is not None or self.memos is not None):
            storage = "object" if self.obj is not None else "memos"
            raise ValueError(f"G4 {storage} storage cannot use file options")
        if self.file is not None and not isinstance(self.file, G4FileOptions):
            raise TypeError("G4 file must be G4FileOptions")
        if self.file is None and self.obj is None and self.memos is None:
            raise ValueError("G4 requires file, obj, or memos storage")


class KVCRBackendConfigs(msgspec.Struct, frozen=True):
    framework_regions: list[RegionDescriptor] = msgspec.field(default_factory=list)
    local_dram: LocalDramOptions | None = None
    g3: G3Options | None = None
    remote_fw_dram: RemoteFWDramOptions = msgspec.field(
        default_factory=RemoteFWDramOptions
    )
    g4: G4Options | None = None


class TelemetryStats(Protocol):
    """Telemetry seam between KVCR and a framework-specific wrapper."""

    def increase_counter(
        self,
        name: str,
        value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None: ...

    def set_gauge(
        self,
        name: str,
        value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None: ...

    def observe_histogram(
        self,
        name: str,
        value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None: ...

    # Wrappers call these on returned interval snapshots. They aggregate
    # snapshots and reset their accumulator; KVCR only records and replaces
    # its current snapshot.
    def reduce(self) -> dict[str, int | float]: ...

    def is_empty(self) -> bool: ...


class FrameworkControl(Protocol):
    endpoint: str | None

    def send(self, endpoint: str, message: bytes) -> bool: ...

    def recv(self) -> list[tuple[bytes, float]]:
        """Return messages with their local time.monotonic() receipt timestamps."""
        ...

    def wait_for_input(self, wake_fd: int, timeout: float) -> bool:
        """Wait up to ``timeout`` for input or ``wake_fd``; True if either is ready."""
        ...


class KeyAdapter(Protocol):
    """Convert between KVCR storage keys and external key representations.

    ``BlockKey`` is the key KVCR uses for storage. A framework key is the key
    the framework uses to identify its stored blocks. Here, a router key means
    the external block hash published to the router (e.g. in Dynamo router, this
    is currently an unsigned 64-bit integer). Router's internal keys can be
    separate from this published hash.
    """

    def encode_to_framework(self, key: BlockKey) -> object: ...

    def decode_from_framework(self, framework_key: object) -> BlockKey: ...

    def encode_to_router(self, key: BlockKey) -> int | bytes: ...

    def decode_from_router(self, router_key: int | bytes) -> BlockKey: ...


class KVCRConfig(msgspec.Struct, frozen=True):
    nixl_agent_name: str
    pool_layouts: PoolBlockLayouts
    enable_telemetry: bool = False
    operation_timeout_ms: int = 1000
    abandon_timeout_ms: int = 5000
    capacity_low_watermark_percent: float = 0
    nixl_listen_port: int | None = None
    startup_timeout_seconds: int | None = None
    partial_delivery_grace_ms: int = 0
    register_dram_for_gpu: bool = True


class KVCRGuardConfig(msgspec.Struct, frozen=True):
    kvcr_service_socket_path: str
    guard_index: int
    compatibility_digest: str
