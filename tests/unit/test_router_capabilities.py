# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest

from kvcr import router_hint_remote_fetch_capabilities
from kvcr.config import KVCRBackendConfigs, SsdPoolingG3Options
from kvcr.g3_adapters.ssd_pooling import backend


def test_unconfigured_backend_has_no_remote_fetch_capability():
    assert router_hint_remote_fetch_capabilities(KVCRBackendConfigs()) == {}


def test_configured_backend_requires_compatible_agent(monkeypatch):
    config = KVCRBackendConfigs(
        ssd_pooling_g3=SsdPoolingG3Options(agent_config={}, namespace="test.hex-v1")
    )
    monkeypatch.setattr(backend, "_check_available", lambda: None)
    import importlib

    original = importlib.import_module
    agent = SimpleNamespace(**{name: lambda: None for name in (
        "add_peer", "remove_peer", "batch_load", "info"
    )})
    monkeypatch.setattr(importlib, "import_module", lambda name: (
        SimpleNamespace(Agent=agent) if name == "nixl.ssd_pooling" else original(name)
    ))
    assert router_hint_remote_fetch_capabilities(config) == {
        "disk": ["kvcr.nixlmosaic.g3.v1"]
    }
    agent.batch_load = None
    assert router_hint_remote_fetch_capabilities(config) == {}

    def unavailable():
        raise RuntimeError("unavailable")

    monkeypatch.setattr(backend, "_check_available", unavailable)
    with pytest.raises(RuntimeError, match="unavailable"):
        router_hint_remote_fetch_capabilities(config)
