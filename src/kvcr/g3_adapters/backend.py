# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private G3 backend selection and shared hint state."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..config import G3Options, SsdPoolingG3Options

if TYPE_CHECKING:
    from ..runtime.core import _KVCRCore
    from .file.backend import _G3
    from .ssd_pooling.backend import _SsdPoolingG3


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
) -> "_G3 | _SsdPoolingG3 | None":
    if config is None:
        return None
    if isinstance(config, G3Options):
        from .file.backend import _G3

        return _G3(kvcr, config, block_size_bytes)
    if isinstance(config, SsdPoolingG3Options):
        from .ssd_pooling.backend import _create_backend

        return _create_backend(kvcr, config, block_size_bytes)
    raise TypeError(f"unsupported G3 configuration: {type(config).__name__}")
