# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Framework-neutral KV Cache Runner."""

from .api import (
    DURATION_METRIC,
    KVCR,
    STATE_METRIC,
    TRANSFER_BLOCKS_METRIC,
    TRANSFER_BYTES_METRIC,
    UNSERVED_BLOCKS_METRIC,
    KVCRBindings,
)
from .config import KVCRBackendConfigs, SsdPoolingG3Options
from .hints import ROUTER_HINT_CAPABILITIES, ROUTER_HINT_KEY
from .runtime.control_channels import (
    KVCRGuardProtocolError,
    KVCRMsgFramingError,
    KVCRServiceError,
    KVCRSocketError,
    ZmqPeerControlChannel,
)
from .service.protocol import (
    KVCRClient,
    KVCRPoolHold,
)


def router_hint_remote_fetch_capabilities(
    backend_configs: KVCRBackendConfigs,
) -> dict[str, list[str]]:
    """Return configured remote-fetch wire capabilities for router hints.

    An unavailable configured backend raises the same error as backend setup.
    The protocol identifier is retained across the SSD Pooling rename.
    """
    if backend_configs.ssd_pooling_g3 is None:
        return {}

    from importlib import import_module

    from .g3_adapters.ssd_pooling.backend import _check_available

    _check_available()
    agent = import_module("nixl.ssd_pooling").Agent
    if all(callable(getattr(agent, method, None)) for method in (
        "add_peer", "remove_peer", "batch_load", "info"
    )):
        return {"disk": ["kvcr.nixlmosaic.g3.v1"]}
    return {}

__all__ = [
    "DURATION_METRIC",
    "KVCR",
    "STATE_METRIC",
    "TRANSFER_BLOCKS_METRIC",
    "TRANSFER_BYTES_METRIC",
    "UNSERVED_BLOCKS_METRIC",
    "KVCRBindings",
    "SsdPoolingG3Options",
    "KVCRClient",
    "KVCRMsgFramingError",
    "KVCRGuardProtocolError",
    "KVCRPoolHold",
    "KVCRServiceError",
    "ROUTER_HINT_CAPABILITIES",
    "ROUTER_HINT_KEY",
    "KVCRSocketError",
    "ZmqPeerControlChannel",
    "router_hint_remote_fetch_capabilities",
]
