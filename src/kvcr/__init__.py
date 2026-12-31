# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Framework-neutral KV Cache Runner."""

from .api import (
    DURATION_METRIC,
    G4_EVENTS_METRIC,
    KVCR,
    STATE_METRIC,
    TRANSFER_BLOCKS_METRIC,
    TRANSFER_BYTES_METRIC,
    UNSERVED_BLOCKS_METRIC,
    KVCRBindings,
)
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

__all__ = [
    "DURATION_METRIC",
    "G4_EVENTS_METRIC",
    "KVCR",
    "STATE_METRIC",
    "TRANSFER_BLOCKS_METRIC",
    "TRANSFER_BYTES_METRIC",
    "UNSERVED_BLOCKS_METRIC",
    "KVCRBindings",
    "KVCRClient",
    "KVCRMsgFramingError",
    "KVCRGuardProtocolError",
    "KVCRPoolHold",
    "KVCRServiceError",
    "ROUTER_HINT_CAPABILITIES",
    "ROUTER_HINT_KEY",
    "KVCRSocketError",
    "ZmqPeerControlChannel",
]
