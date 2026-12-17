# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import msgspec
import pytest

from kvcr import KVCRBindings
from kvcr.config import (
    KVCRBackendConfigs,
    KVCRConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
)
from kvcr.runtime.core import _KVCRCore
from kvcr.runtime.progress import _KVCRProgress
from kvcr.service.guard import _Guard
from kvcr.service.protocol import _Claim, _TierConfig


class _DummyControl:
    endpoint = "tcp://127.0.0.1:0"

    def send(self, endpoint: str, message: bytes) -> bool:
        return True

    def recv(self) -> list[tuple[bytes, float]]:
        return []

    def wait_for_input(self, wake_fd: int, timeout: float) -> bool:
        return False


def test_dram_options_default_and_validation() -> None:
    local = LocalDramOptions(pools=[("pool0", 0x1000, 4096)])
    remote = RemoteFWDramOptions()
    assert local.backend_options == {}
    assert remote.backend_options == {}

    local_with_opts = LocalDramOptions(
        pools=[("pool0", 0x1000, 4096)],
        backend="UCX",
        backend_options={"num_workers": "2"},
    )
    assert local_with_opts.backend_options == {"num_workers": "2"}

    with pytest.raises(ValueError, match="non-empty strings"):
        LocalDramOptions(pools=[("pool0", 0x1000, 4096)], backend_options={"": "1"})

    with pytest.raises(ValueError, match="must be a string"):
        RemoteFWDramOptions(backend_options={"num_workers": 2})  # type: ignore[dict-item]


def _make_core(
    *,
    local_dram: LocalDramOptions | None,
    remote_fw_dram: RemoteFWDramOptions,
    with_control: bool = True,
) -> _KVCRCore:
    return _KVCRCore(
        KVCRConfig(
            nixl_agent_name="test-agent",
            pool_layouts=(("pool0", 4096),),
            nixl_listen_port=0,
        ),
        KVCRBindings(framework_control=_DummyControl() if with_control else None),
        KVCRBackendConfigs(
            local_dram=local_dram,
            remote_fw_dram=remote_fw_dram,
        ),
    )


def test_shared_dram_backend_options_rules() -> None:
    pools = [("pool0", 0x1000, 4096)]

    # Empty local options inherit the shared remote backend's options.
    core = _make_core(
        local_dram=LocalDramOptions(pools=pools, backend="UCX"),
        remote_fw_dram=RemoteFWDramOptions(
            backend="UCX", backend_options={"num_workers": "2"}
        ),
    )
    assert core._progress._dram_backend_options == {"UCX": {"num_workers": "2"}}

    # Identical local and remote options are accepted.
    core_same = _make_core(
        local_dram=LocalDramOptions(
            pools=pools, backend="UCX", backend_options={"num_workers": "2"}
        ),
        remote_fw_dram=RemoteFWDramOptions(
            backend="UCX", backend_options={"num_workers": "2"}
        ),
    )
    assert core_same._progress._dram_backend_options == {"UCX": {"num_workers": "2"}}

    # Non-empty local options with empty remote options on a shared backend fail.
    with pytest.raises(ValueError, match="conflicting backend_options"):
        _make_core(
            local_dram=LocalDramOptions(
                pools=pools, backend="UCX", backend_options={"num_workers": "2"}
            ),
            remote_fw_dram=RemoteFWDramOptions(backend="UCX"),
        )

    # Differing local and remote options on a shared backend fail.
    with pytest.raises(ValueError, match="conflicting backend_options"):
        _make_core(
            local_dram=LocalDramOptions(
                pools=pools, backend="UCX", backend_options={"num_workers": "2"}
            ),
            remote_fw_dram=RemoteFWDramOptions(
                backend="UCX", backend_options={"num_workers": "4"}
            ),
        )


def test_distinct_and_local_only_dram_backend_options() -> None:
    pools = [("pool0", 0x1000, 4096)]

    core_distinct = _make_core(
        local_dram=LocalDramOptions(
            pools=pools, backend="POSIX", backend_options={"use_aio": "true"}
        ),
        remote_fw_dram=RemoteFWDramOptions(
            backend="UCX", backend_options={"num_workers": "2"}
        ),
    )
    assert core_distinct._progress._dram_backend_options == {
        "UCX": {"num_workers": "2"},
        "POSIX": {"use_aio": "true"},
    }

    core_local_only = _make_core(
        local_dram=LocalDramOptions(
            pools=pools, backend="UCX", backend_options={"num_workers": "2"}
        ),
        remote_fw_dram=RemoteFWDramOptions(backend="UCX"),
        with_control=False,
    )
    assert core_local_only._progress._dram_backend_options == {
        "UCX": {"num_workers": "2"}
    }


def test_progress_initialize_nixl_with_and_without_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_configs: list[dict[str, object]] = []
    agents: list[MagicMock] = []

    def fake_config(**kwargs: object) -> dict[str, object]:
        created_configs.append(dict(kwargs))
        return dict(kwargs)

    def fake_agent(name: str, cfg: dict[str, object]) -> MagicMock:
        agent = MagicMock(name=f"agent:{name}")
        agents.append(agent)
        return agent

    monkeypatch.setattr("kvcr.runtime.progress.nixl_agent_config", fake_config)
    monkeypatch.setattr("kvcr.runtime.progress.nixl_agent", fake_agent)

    # Default path: no options passes backends directly to nixl_agent_config.
    p_default = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        lambda: [],
        lambda: None,
        dram_backends=["UCX"],
        nixl_agent_name="a1",
        nixl_listen_port=0,
    )
    p_default._initialize_nixl()
    assert created_configs[-1]["backends"] == ["UCX"]
    agents[-1].create_backend.assert_not_called()

    # Configured path: backend with options is created via create_backend.
    p_opts = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        lambda: [],
        lambda: None,
        dram_backends=["UCX", "LIBFABRIC"],
        dram_backend_options={"LIBFABRIC": {"num_threads": "4"}},
        nixl_agent_name="a2",
        nixl_listen_port=0,
    )
    p_opts._initialize_nixl()
    assert created_configs[-1]["backends"] == ["UCX"]
    agents[-1].create_backend.assert_called_once_with("LIBFABRIC", {"num_threads": "4"})

    # Failure during create_backend leaves _nixl_agent unset.
    def failing_agent(name: str, cfg: dict[str, object]) -> MagicMock:
        agent = MagicMock(name=f"agent:{name}")
        agent.create_backend.side_effect = RuntimeError("boom")
        return agent

    monkeypatch.setattr("kvcr.runtime.progress.nixl_agent", failing_agent)
    p_fail = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        lambda: [],
        lambda: None,
        dram_backends=["UCX"],
        dram_backend_options={"UCX": {"num_workers": "2"}},
        nixl_agent_name="a3",
        nixl_listen_port=0,
    )
    with pytest.raises(RuntimeError, match="boom"):
        p_fail._initialize_nixl()
    assert p_fail._nixl_agent is None


def test_tier_config_backward_compat_and_guard_incompatibility() -> None:
    # Default options round-trip as an empty dict while keeping remote_fw_dram_backend.
    default_cfg = _TierConfig(
        pool_layouts=(("pool0", 4096),),
        g3=None,
        remote_fw_dram_backend="UCX",
    )
    encoded = msgspec.msgpack.decode(msgspec.msgpack.encode(default_cfg))
    assert encoded["remote_fw_dram_backend"] == "UCX"
    assert encoded["remote_fw_dram_backend_options"] == {}

    # Legacy claim payload without remote_fw_dram_backend_options decodes cleanly.
    legacy_claim = msgspec.convert(
        {
            "guard_index": 0,
            "compatibility_digest": "digest",
            "tier_config": {
                "pool_layouts": [["pool0", 4096]],
                "g3": None,
                "remote_fw_dram_backend": "UCX",
            },
            "control_host": "127.0.0.1",
            "control_port": 24100,
            "version": 1,
        },
        type=_Claim,
    )
    assert legacy_claim.tier_config.remote_fw_dram_backend_options == {}

    # Changing DRAM backend_options does not refuse a warm Guard pool,
    # while changing the backend name still does.
    guard = SimpleNamespace(
        _configured=_TierConfig(
            pool_layouts=(("pool0", 4096),),
            g3=None,
            remote_fw_dram_backend="UCX",
            remote_fw_dram_backend_options={"num_workers": "1"},
        )
    )
    _Guard._refuse_incompatible(
        guard,  # type: ignore[arg-type]
        _TierConfig(
            pool_layouts=(("pool0", 4096),),
            g3=None,
            remote_fw_dram_backend="UCX",
            remote_fw_dram_backend_options={"num_workers": "4"},
        ),
    )
    with pytest.raises(Exception, match="another tier configuration"):
        _Guard._refuse_incompatible(
            guard,  # type: ignore[arg-type]
            _TierConfig(
                pool_layouts=(("pool0", 4096),),
                g3=None,
                remote_fw_dram_backend="LIBFABRIC",
                remote_fw_dram_backend_options={},
            ),
        )
