# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import ctypes
import os
import threading
import weakref
from pathlib import Path
from unittest.mock import Mock

import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _new_kvcr,
)
from nixl import nixl_agent, nixlBackendError

from kvcr.backends import unmanaged_storage
from kvcr.backends.unmanaged_storage import _G4
from kvcr.config import G4Options, LocalDramOptions
from kvcr.runtime import core as kvcr_core
from kvcr.runtime import progress as kvcr_progress
from kvcr.types import KVCRStartupError


class _Agent:
    def __init__(self, name, config, *, plugins):
        self.name = name
        self.config = config
        self._plugins = plugins
        self.backends = {}
        self.created = None
        self.handle = None
        self.handles = []
        self.registrations = []
        self.deregistered = []
        self.deregister_result = None
        self.existing = set()
        self.queries = []

    def get_plugin_list(self):
        return self._plugins

    def create_backend(self, name, params):
        self.created = (name, params)
        self.backends[name] = params

    def query_memory(self, reg_list, backend, mem_type=None):
        self.queries.append((tuple(reg_list), backend, mem_type))
        return [{"size": "1"} if r[3] in self.existing else None for r in reg_list]

    def register_memory(self, reg_list, mem_type=None, backends=()):
        handle = object()
        self.handle = handle
        self.handles.append(handle)
        self.registrations.append((tuple(reg_list), mem_type, list(backends)))
        self.registered = self.registrations[-1]
        return handle

    def deregister_memory(self, handle, backends=()):
        self.deregistered.append((handle, list(backends)))
        return self.deregister_result


def _install_agent(monkeypatch, *, plugins, deregister_result=None, existing=()):
    holder = {}

    def create(name, config):
        agent = _Agent(name, config, plugins=plugins)
        agent.deregister_result = deregister_result
        agent.existing.update(str(path) for path in existing)
        holder["agent"] = agent
        return agent

    monkeypatch.setattr(unmanaged_storage, "nixl_agent", create)
    monkeypatch.setattr(unmanaged_storage, "nixl_agent_config", lambda **kwargs: kwargs)
    return holder


def _posix_agent() -> _Agent:
    return _Agent("progress", {}, plugins=["POSIX"])


def _probe_path(root: Path, agent_name: str) -> Path:
    return root / f"{agent_name}_{threading.get_ident()}_test"


@pytest.mark.parametrize(
    ("backend_options", "params"),
    [
        ({}, {"use_aio": "true"}),
        ({"use_uring": "true"}, {"use_uring": "true"}),
    ],
)
def test_g4_opens_the_file_backend(
    tmp_path, monkeypatch, backend_options, params
) -> None:
    holder = _install_agent(monkeypatch, plugins=["POSIX"])
    client = _G4(G4Options(root=tmp_path, backend_options=backend_options), "worker-g4")
    assert "agent" not in holder
    client.initialize_progress(Mock(nixl_agent=_posix_agent()))
    agent = holder["agent"]
    assert agent.name == "worker-g4"
    assert agent.config == {"backends": []}
    probe = _probe_path(tmp_path, "worker-g4")
    assert agent.created == ("POSIX", params)
    assert agent.registrations == [
        (((0, 0, 0, f"rw,create:{probe}"),), "FILE", ["POSIX"]),
    ]
    assert agent.deregistered == [(agent.handles[0], ["POSIX"])]
    assert not probe.exists()
    assert client._agent is agent
    client.close_progress()
    assert agent.deregistered == [(agent.handles[0], ["POSIX"])]
    assert client._agent is None
    client.close_progress()
    assert agent.deregistered == [(agent.handles[0], ["POSIX"])]


def test_g4_open_creates_the_probe_through_nixl_and_removes_it(
    tmp_path: Path, monkeypatch
) -> None:
    holder = _install_agent(monkeypatch, plugins=["POSIX"])
    removed = []
    original = Path.unlink

    def unlink(self, missing_ok=False):
        removed.append(self)
        return original(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    client = _G4(G4Options(root=tmp_path), "worker-g4")
    client.initialize_progress(Mock(nixl_agent=_posix_agent()))
    probe = _probe_path(tmp_path, "worker-g4")
    agent = holder["agent"]
    assert agent.registrations == [
        (((0, 0, 0, f"rw,create:{probe}"),), "FILE", ["POSIX"]),
    ]
    assert removed == [probe]
    assert not probe.exists()


def test_g4_open_never_removes_a_preexisting_probe_path(
    tmp_path: Path, monkeypatch
) -> None:
    probe = _probe_path(tmp_path, "worker-g4")
    probe.write_bytes(b"user data")
    holder = _install_agent(monkeypatch, plugins=["POSIX"], existing=[probe])
    client = _G4(G4Options(root=tmp_path), "worker-g4")
    with pytest.raises(RuntimeError, match="already exists"):
        client.initialize_progress(Mock(nixl_agent=_posix_agent()))
    assert probe.read_bytes() == b"user data"
    assert holder["agent"].queries == [
        (((0, 0, 0, str(probe)),), "POSIX", "FILE"),
    ]
    assert holder["agent"].registrations == []
    assert client._agent is None


def test_g4_open_reports_a_registration_that_did_not_close(
    tmp_path: Path, monkeypatch
) -> None:
    holder = _install_agent(monkeypatch, plugins=["POSIX"], deregister_result=False)
    client = _G4(G4Options(root=tmp_path), "worker-g4")
    with pytest.raises(RuntimeError, match="G4 probe registration did not close"):
        client.initialize_progress(Mock(nixl_agent=_posix_agent()))
    agent = holder["agent"]
    assert agent.deregistered == [(agent.handle, ["POSIX"])]
    assert client._agent is None
    assert not _probe_path(tmp_path, "worker-g4").exists()


@pytest.mark.parametrize("use_direct_io", [False, True])
def test_g4_nixl_client_releases_an_open_root(
    tmp_path: Path, use_direct_io: bool
) -> None:
    client = _G4(
        G4Options(root=tmp_path, use_direct_io=use_direct_io), "worker-g4-root"
    )
    client.initialize_progress(Mock(nixl_agent=_posix_agent()))
    assert client._agent is not None
    assert not _probe_path(tmp_path, "worker-g4-root").exists()
    client.close_progress()
    assert client._agent is None


def test_g4_nixl_client_fails_for_an_unreachable_root(tmp_path: Path) -> None:
    client = _G4(G4Options(root=tmp_path / "missing"), "worker-g4-missing")
    with pytest.raises(nixlBackendError):
        client.initialize_progress(Mock(nixl_agent=None))


def test_g4_use_direct_io_opens_the_probe_with_o_direct(
    tmp_path: Path, monkeypatch
) -> None:
    holder = _install_agent(monkeypatch, plugins=["POSIX"])
    client = _G4(G4Options(root=tmp_path, use_direct_io=True), "worker-g4")
    client.initialize_progress(Mock(nixl_agent=_posix_agent()))
    probe = _probe_path(tmp_path, "worker-g4")
    assert holder["agent"].registrations == [
        (((0, 0, 0, f"rw,create,direct:{probe}"),), "FILE", ["POSIX"]),
    ]
    assert not probe.exists()


def test_use_direct_io_is_posix_only(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="POSIX file backend"):
        G4Options(root=tmp_path, backend="GDS", use_direct_io=True)
    with pytest.raises(ValueError, match="boolean"):
        G4Options(root=tmp_path, use_direct_io=1)  # type: ignore[arg-type]


def test_g4_requires_the_nixl_plugin(tmp_path: Path, monkeypatch) -> None:
    _install_agent(monkeypatch, plugins=[])
    with pytest.raises(RuntimeError, match="POSIX plugin is not available"):
        _G4(G4Options(root=tmp_path), "worker-g4").initialize_progress(
            Mock(nixl_agent=_posix_agent())
        )


def test_kvcr_opens_g4_with_framework_dram_only(tmp_path: Path) -> None:
    kvcr = _new_kvcr(
        FakeNixlAgent(),
        FakePrimaryPinning(),
        FakeBytesControl(),
        g4=G4Options(root=tmp_path),
    )
    assert kvcr._core._local_dram is None
    assert kvcr._core._g4._agent is not None
    assert list(tmp_path.glob("target-g4_*_test")) == []
    kvcr.close()
    assert kvcr._core._g4._agent is None


@pytest.mark.parametrize(
    ("backend", "error", "message"),
    [
        ("POSIX", KVCRStartupError, "NIXL_ERR_BACKEND"),
        (
            "NONEXISTENT_G4_PLUGIN",
            RuntimeError,
            "NIXL NONEXISTENT_G4_PLUGIN plugin is not available",
        ),
    ],
)
def test_kvcr_validates_g4_with_framework_dram_only(
    tmp_path: Path, backend: str, error: type[Exception], message: str | None
) -> None:
    with pytest.raises(error, match=message):
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            g4=G4Options(root=tmp_path / "missing", backend=backend),
        )


def test_kvcr_opens_and_closes_the_g4_client(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class _Recording:
        def __init__(self, options, agent_name):
            self._root = options.root
            self._agent_name = agent_name
            calls.append("construct")

        def initialize_progress(self, progress):
            calls.append(("open", self._root, self._agent_name))

        def close_progress(self):
            calls.append("close")

    original_start = kvcr_progress._KVCRProgress.start

    def start(self):
        calls.append("start")
        return original_start(self)

    monkeypatch.setattr(kvcr_core, "_G4", _Recording)
    monkeypatch.setattr(kvcr_progress._KVCRProgress, "start", start)
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kwargs: kwargs)
    local = ctypes.create_string_buffer(16)
    kvcr = _new_kvcr(
        FakeNixlAgent(),
        FakePrimaryPinning(),
        FakeBytesControl(),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        g4=G4Options(root=tmp_path),
    )
    assert calls == ["construct", "start", ("open", tmp_path, "target-g4")]
    kvcr.close()
    assert calls[-1] == "close"


def test_g4_nixl_client_keeps_a_preexisting_probe_file(tmp_path: Path) -> None:
    probe = _probe_path(tmp_path, "worker-g4-keep")
    probe.write_bytes(b"user data")
    client = _G4(G4Options(root=tmp_path), "worker-g4-keep")
    with pytest.raises(RuntimeError, match="already exists"):
        client.initialize_progress(Mock(nixl_agent=None))
    assert probe.read_bytes() == b"user data"


def _exception_chain(error: BaseException) -> list[BaseException]:
    pending = [error]
    seen: set[int] = set()
    chain: list[BaseException] = []
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        for chained in (current.__cause__, current.__context__):
            if chained is not None:
                pending.append(chained)
    return chain


@pytest.mark.parametrize("access", ["missing", "denied"])
def test_kvcr_startup_failure_releases_the_g4_agent(
    tmp_path: Path, monkeypatch, access: str
) -> None:
    if access == "denied" and os.geteuid() == 0:
        pytest.skip("directory mode does not deny access to root")
    agents: list[weakref.ref] = []

    def create(name, config):
        agent = nixl_agent(name, config)
        agents.append(weakref.ref(agent))
        return agent

    monkeypatch.setattr(unmanaged_storage, "nixl_agent", create)
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kwargs: kwargs)
    local = ctypes.create_string_buffer(16)
    failures = []
    denied: list[Path] = []
    try:
        for attempt in range(3):
            root = tmp_path / f"{access}-{attempt}"
            if access == "denied":
                root.mkdir()
                root.chmod(0)
                denied.append(root)
            with pytest.raises(Exception) as failure:
                _new_kvcr(
                    FakeNixlAgent(),
                    FakePrimaryPinning(),
                    FakeBytesControl(),
                    local_dram=LocalDramOptions(
                        [("", ctypes.addressof(local), len(local))]
                    ),
                    g4=G4Options(root=root),
                )
            # The raised error, and every error chained from it, outlive the attempt.
            failures.append(failure)
        assert len(agents) == 3
        assert [agent() for agent in agents] == [None] * 3
        if access == "denied":
            for failure in failures:
                chain = _exception_chain(failure.value)
                assert any(isinstance(error, PermissionError) for error in chain)
                assert any(isinstance(error, nixlBackendError) for error in chain)
    finally:
        for root in denied:
            root.chmod(0o700)
