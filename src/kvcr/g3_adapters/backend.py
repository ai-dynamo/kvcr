# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private selection and owning/progress-thread contract for G3 backends."""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from ..config import G3Options, SsdPoolingG3Options
from ..types import BlockKey, BlockMeta, CacheTier, OpHandle, PlacementDecision

if TYPE_CHECKING:
    from kvcr.runtime.core import _BlockRecord, _KVCRCore
    from kvcr.runtime.progress import _KVCRProgress, _TransferRef


@dataclass(frozen=True)
class _OwnershipHint:
    source: str | None
    block_hashes: frozenset[int] = frozenset()
    failed: bool = False
    source_tier: str | None = None


@dataclass(frozen=True)
class _PeerMetadataRequest:
    endpoint: str
    refresh: bool = True


class _G3Backend(Protocol):
    """Keep core policy independent of physical G3 allocation.

    Only initialize_progress/close_progress run on the progress thread; all
    other methods run on KVCR's owning thread under its existing state rules.
    """

    @property
    def block_size_bytes(self) -> int: ...

    def initialize_progress(self, progress: "_KVCRProgress") -> None: ...

    def close_progress(self) -> None: ...

    def close_main(self) -> None: ...

    def observe_residency(
        self, observer: Callable[[BlockKey, "_BlockRecord"], None]
    ) -> None: ...

    def notify_residency(self, key: BlockKey, record: "_BlockRecord") -> None: ...

    def refresh_recency(self, key: BlockKey) -> None: ...

    def local_contains(self, key: BlockKey) -> bool | None: ...

    def resolve_eviction(
        self,
        meta: BlockMeta,
        source: CacheTier,
        decision: PlacementDecision,
        deadline: float,
    ) -> tuple[PlacementDecision, bool]: ...

    def start_fill(
        self,
        op_handle: OpHandle,
        blocks: Mapping[BlockKey, list["_TransferRef"]],
        deadline: float,
        *,
        hint: "_OwnershipHint | None" = None,
    ) -> frozenset[BlockKey]: ...

    def start_deliver(
        self,
        op_handle: OpHandle,
        blocks: Mapping[BlockKey, list["_TransferRef"]],
        deadline: float,
        *,
        hint: "_OwnershipHint | None" = None,
    ) -> frozenset[BlockKey]: ...

    def poll_main(self, items: Collection[object]) -> list[object]: ...

    def telemetry_state(self) -> dict[str, int]: ...

    def adopt_recovery_records(
        self, records: Mapping[BlockKey, "_BlockRecord"]
    ) -> None: ...

    def rank_recovered(self, records: Mapping[BlockKey, "_BlockRecord"]) -> None: ...


def _check_g3_backend(config: G3Options | SsdPoolingG3Options | None) -> None:
    """Reject unavailable selections before a Guard claim or native startup."""
    if config is None or isinstance(config, G3Options):
        return
    if isinstance(config, SsdPoolingG3Options):
        from .ssd_pooling.backend import _check_available

        _check_available()
    else:
        raise TypeError(f"unsupported G3 configuration: {type(config).__name__}")


def _create_g3_backend(
    kvcr: "_KVCRCore",
    config: G3Options | SsdPoolingG3Options | None,
    block_size_bytes: int,
) -> _G3Backend | None:
    if config is None:
        return None
    if isinstance(config, G3Options):
        from .file.backend import _G3

        return _G3(kvcr, config, block_size_bytes)
    if isinstance(config, SsdPoolingG3Options):
        from .ssd_pooling.backend import _create_backend

        return _create_backend(kvcr, config, block_size_bytes)
    raise TypeError(f"unsupported G3 configuration: {type(config).__name__}")
