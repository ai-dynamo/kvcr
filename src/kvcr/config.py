# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Construction and integration configuration for KVCR."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol

import msgspec

from .types import (
    BlockKey,
    InventoryEvent,
    LocalDramRegions,
    PoolBlockLayouts,
    RegionDescriptor,
)

InventorySink = Callable[[InventoryEvent], None]


def _validate_ttl_ms(name: str, value: int, minimum: int = 1) -> None:
    # Reject values that would invalidate a lease when MessagePack encodes
    # the claim or the first committed residency.
    if type(value) is not int or not minimum <= value < 1 << 64:
        raise ValueError(f"{name} must be an integer in [{minimum}, 2**64)")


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


class KVCRBackendConfigs(msgspec.Struct, frozen=True):
    framework_regions: list[RegionDescriptor] = msgspec.field(default_factory=list)
    local_dram: LocalDramOptions | None = None
    g3: G3Options | None = None
    remote_fw_dram: RemoteFWDramOptions = msgspec.field(
        default_factory=RemoteFWDramOptions
    )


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
    # Guarded primaries must agree on the idle policy and monotonic clock.
    idle_ttl_ms: int | None = None
    ttl_sweep_interval_ms: int = 5000


class KVCRGuardConfig(msgspec.Struct, frozen=True):
    kvcr_service_socket_path: str
    guard_index: int
    compatibility_digest: str
