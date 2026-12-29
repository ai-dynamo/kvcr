# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import ctypes
import errno
import hashlib
import linecache
import logging
import os
import re
import socket
import sys
import threading
import time
import uuid
import weakref
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    FakeTelemetryStats,
    _buffer_region,
    _mem_descriptor,
    _poll_until,
    _PrefixAdapter,
    _wait_until,
)
from _kvcr_test_utils import (
    _new_kvcr as _new_fake_kvcr,
)
from nixl import nixl_agent, nixl_agent_config, nixl_thread_sync_t, nixlBackendError

from kvcr import KVCR, KVCRBindings
from kvcr.backends import unmanaged_storage
from kvcr.backends.unmanaged_storage import (
    _G4,
    _G4Reader,
    _piece_key,
    _storage_name,
    _Write,
)
from kvcr.config import (
    G4DocaMemosOptions,
    G4FileOptions,
    G4ObjectOptions,
    G4Options,
    KVCRBackendConfigs,
    KVCRConfig,
    LocalDramOptions,
)
from kvcr.identity import KV_VERSION, SharedBlockId
from kvcr.policy import G4FIFOPolicy, G4LRUPolicy
from kvcr.runtime import core as kvcr_core
from kvcr.runtime import progress as kvcr_progress
from kvcr.runtime.progress import _MemDescriptor
from kvcr.types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    InventoryEvent,
    KVCRStartupError,
    MemoryRef,
    OpEntryStatus,
    PlacementAction,
    QueryStatus,
    Reason,
    RegionDescriptor,
)

_make_storage_agent = nixl_agent


class _G4TestAgent:
    """Keep G4 I/O native while the progress loop uses the fake peer transport."""

    def __init__(self, peer):
        self._peer = peer
        self._storage = None
        self.name = ""

    def __getattr__(self, name):
        if hasattr(self._peer, name) and name not in {
            "get_xfer_descs",
            "initialize_xfer",
        }:
            if name == "make_prepped_xfer":
                self._peer.name = self.name
            return getattr(self._peer, name)
        if self._storage is None:
            self._storage = _make_storage_agent(
                self.name,
                nixl_agent_config(
                    backends=[], sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_RW
                ),
            )
        return getattr(self._storage, name)

    def register_memory(self, descs, mem_type, *, backends):
        if backends == ["UCX"]:
            return self._peer.register_memory(descs, mem_type)
        return self._storage.register_memory(descs, mem_type, backends=backends)

    def deregister_memory(self, registration, *, backends):
        if backends == ["UCX"]:
            return self._peer.deregister_memory(registration)
        return self._storage.deregister_memory(registration, backends=backends)

    def transfer(self, handle):
        return self._transfer_agent(handle).transfer(handle)

    def check_xfer_state(self, handle):
        return self._transfer_agent(handle).check_xfer_state(handle)

    def release_xfer_handle(self, handle):
        return self._transfer_agent(handle).release_xfer_handle(handle)

    def _transfer_agent(self, handle):
        return self._peer if isinstance(handle, int) else self._storage


def _new_kvcr(peer, *args, **kwargs):
    agent = _G4TestAgent(peer) if kwargs.get("g4") is not None else peer
    return _new_fake_kvcr(agent, *args, **kwargs)


def _storage_progress(name):
    return SimpleNamespace(
        nixl_agent=_make_storage_agent(name, nixl_agent_config(backends=[]))
    )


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
        holder.setdefault("agent", agent)
        return agent

    monkeypatch.setattr(sys.modules[__name__], "_make_storage_agent", create)
    return holder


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
    client = _G4(
        G4Options(file=G4FileOptions(root=tmp_path, backend_options=backend_options)),
        "worker-g4",
    )
    assert "agent" not in holder
    client.initialize_progress(_storage_progress("worker-g4"))
    agent = holder["agent"]
    assert agent.name == "worker-g4"
    assert agent.config.backends == []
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
    client = _G4(G4Options(file=G4FileOptions(root=tmp_path)), "worker-g4")
    client.initialize_progress(_storage_progress("worker-g4"))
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
    client = _G4(G4Options(file=G4FileOptions(root=tmp_path)), "worker-g4")
    with pytest.raises(RuntimeError, match="already exists"):
        client.initialize_progress(_storage_progress("worker-g4"))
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
    client = _G4(G4Options(file=G4FileOptions(root=tmp_path)), "worker-g4")
    with pytest.raises(RuntimeError, match="G4 probe registration did not close"):
        client.initialize_progress(_storage_progress("worker-g4"))
    agent = holder["agent"]
    assert agent.deregistered == [(agent.handle, ["POSIX"])]
    assert client._agent is None
    assert not _probe_path(tmp_path, "worker-g4").exists()


@pytest.mark.parametrize("use_direct_io", [False, True])
def test_g4_nixl_client_releases_an_open_root(
    tmp_path: Path, use_direct_io: bool
) -> None:
    client = _G4(
        G4Options(file=G4FileOptions(root=tmp_path, use_direct_io=use_direct_io)),
        "worker-g4-root",
    )
    client.initialize_progress(_storage_progress("worker-g4"))
    assert client._agent is not None
    assert not _probe_path(tmp_path, "worker-g4-root").exists()
    client.close_progress()
    assert client._agent is None


def test_g4_nixl_client_fails_for_an_unreachable_root(tmp_path: Path) -> None:
    client = _G4(
        G4Options(file=G4FileOptions(root=tmp_path / "missing")), "worker-g4-missing"
    )
    with pytest.raises(nixlBackendError):
        client.initialize_progress(_storage_progress("worker-g4"))


def test_g4_use_direct_io_opens_the_probe_with_o_direct(
    tmp_path: Path, monkeypatch
) -> None:
    holder = _install_agent(monkeypatch, plugins=["POSIX"])
    client = _G4(
        G4Options(file=G4FileOptions(root=tmp_path, use_direct_io=True)), "worker-g4"
    )
    client.initialize_progress(_storage_progress("worker-g4"))
    probe = _probe_path(tmp_path, "worker-g4")
    assert holder["agent"].registrations == [
        (((0, 0, 0, f"rw,create,direct:{probe}"),), "FILE", ["POSIX"]),
    ]
    assert not probe.exists()


def test_use_direct_io_is_posix_only(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="POSIX file backend"):
        G4Options(file=G4FileOptions(root=tmp_path, backend="GDS", use_direct_io=True))
    with pytest.raises(ValueError, match="boolean"):
        G4Options(file=G4FileOptions(root=tmp_path, use_direct_io=1))  # type: ignore[arg-type]


def test_g4_requires_the_nixl_plugin(tmp_path: Path, monkeypatch) -> None:
    _install_agent(monkeypatch, plugins=[])
    with pytest.raises(RuntimeError, match="POSIX plugin is not available"):
        _G4(
            G4Options(file=G4FileOptions(root=tmp_path)), "worker-g4"
        ).initialize_progress(_storage_progress("worker-g4"))


def _s3_options(
    endpoint="http://localhost:9000", *, bucket="kvcr-blocks", **kwargs
) -> G4ObjectOptions:
    return G4ObjectOptions(
        bucket=bucket,
        endpoint=endpoint,
        access_key="test-access",
        secret_key="test-secret",
        prefix="kvcr",
        region="us-east-1",
        **kwargs,
    )


@pytest.mark.parametrize("result", [[None], [{"size": "1"}], []])
def test_g4_object_startup_queries_without_writing(monkeypatch, result) -> None:
    holder = _install_agent(monkeypatch, plugins=["OBJ"])
    query = Mock(return_value=result)
    monkeypatch.setattr(_Agent, "query_memory", query)
    obj = _s3_options(
        accelerated=True, session_token="test-token", backend_options={"type": "dell"}
    )
    options = G4Options(obj=obj)
    assert all(
        credential not in repr(options)
        for credential in (obj.access_key, obj.secret_key, obj.session_token)
    )
    client = _G4(options, "worker-g4")
    if not result:
        with pytest.raises(RuntimeError, match="invalid G4 OBJ probe response"):
            client.initialize_progress(_storage_progress("worker-g4"))
        assert client._agent is None
    else:
        client.initialize_progress(_storage_progress("worker-g4"))
        assert client._agent is holder["agent"]
    agent = holder["agent"]
    assert agent.created == (
        "OBJ",
        {
            "bucket": obj.bucket,
            "endpoint_override": obj.endpoint,
            "access_key": obj.access_key,
            "secret_key": obj.secret_key,
            "session_token": obj.session_token,
            "region": obj.region,
            "accelerated": "true",
            "type": "dell",
        },
    )
    descs, backend, memory_type = query.call_args.args
    assert query.call_count == 1
    assert (backend, memory_type) == ("OBJ", "OBJ")
    [(address, length, device, key)] = descs
    assert (address, length, device) == (0, 0, 0)
    assert key.startswith("kvcr/worker-g4_test_")
    assert agent.registrations == []
    client.close_progress()
    assert client._agent is None


def test_g4_object_startup_rejects_conflicting_options(tmp_path, monkeypatch) -> None:
    obj = _s3_options(backend_options={"endpoint_override": "http://other"})
    with pytest.raises(ValueError, match="cannot use file options"):
        G4Options(file=G4FileOptions(root=tmp_path), obj=obj)
    holder = _install_agent(monkeypatch, plugins=["OBJ"])
    with pytest.raises(ValueError, match="repeat configured fields"):
        _G4(G4Options(obj=obj), "worker-g4").initialize_progress(Mock())
    assert "agent" not in holder


@pytest.mark.parametrize("fail", [False, True])
def test_kvcr_memos_startup_queries_without_writing(monkeypatch, fail) -> None:
    holder = _install_agent(monkeypatch, plugins=["DOCA_MEMOS"])
    query = Mock(
        return_value=[None],
        side_effect=nixlBackendError("device query failed") if fail else None,
    )
    monkeypatch.setattr(_Agent, "query_memory", query)
    nonce = uuid.uuid4()
    monkeypatch.setattr(unmanaged_storage, "uuid", Mock(uuid4=lambda: nonce))
    memos = G4DocaMemosOptions(
        device_name="/dev/nvme0n1",
        prefix="kvcr",
        num_tasks=64,
        nguid="device-guid",
        backend_options={"convert_key_to_128bit": "false"},
    )
    args = (FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl())
    options = G4Options(memos=memos)
    if fail:
        with pytest.raises(KVCRStartupError, match="device query failed"):
            _new_kvcr(*args, g4=options)
    else:
        kvcr = _new_kvcr(*args, g4=options)
        try:
            assert kvcr._core._g4._agent is kvcr._core._progress.nixl_agent
            assert kvcr._core._g4._agent._storage is holder["agent"]
        finally:
            kvcr.close()
        assert kvcr._core._g4._agent is None

    key = hashlib.sha256(f"kvcr/target-g4_test_{nonce.hex}".encode()).hexdigest()[:32]
    query.assert_called_once_with([(0, 0, 0, key)], "DOCA_MEMOS", "OBJ")
    agent = holder["agent"]
    assert agent.created == (
        "DOCA_MEMOS",
        {
            "device_name": memos.device_name,
            "num_tasks": "64",
            "nguid": memos.nguid,
            "convert_key_to_128bit": "false",
        },
    )
    if not fail:
        assert agent.registrations == [(((128, 16384, 0, ""),), "DRAM", ["DOCA_MEMOS"])]
    else:
        assert agent.registrations == []


def test_g4_memos_rejects_conflicting_storage(tmp_path) -> None:
    memos = G4DocaMemosOptions(device_name="/dev/nvme0n1", prefix="kvcr")
    with pytest.raises(ValueError, match="cannot use file options"):
        G4Options(file=G4FileOptions(root=tmp_path), memos=memos)


@pytest.mark.parametrize("response", [[None], [{}], [{"size": "16"}]])
def test_g4_memos_probe_accepts_missing_or_existing_key(monkeypatch, response):
    holder = _install_agent(monkeypatch, plugins=["DOCA_MEMOS"])
    query = Mock(return_value=response)
    monkeypatch.setattr(_Agent, "query_memory", query)
    options = G4Options(
        memos=G4DocaMemosOptions(device_name="/dev/nvme0n1", prefix="kvcr")
    )
    client = _G4(options, "memos-probe")
    client.initialize_progress(_storage_progress("worker-g4"))
    try:
        descriptors, backend, memory_type = query.call_args_list[0].args
        assert (backend, memory_type) == ("DOCA_MEMOS", "OBJ")
        [(offset, length, device, key)] = descriptors
        assert (offset, length, device) == (0, 0, 0)
        assert len(bytes.fromhex(key)) == 16
        assert holder["agent"].registrations == []
    finally:
        client.close_progress()


@pytest.mark.parametrize("response", [[], [None, None]])
def test_g4_memos_probe_rejects_invalid_response(monkeypatch, response):
    holder = _install_agent(monkeypatch, plugins=["DOCA_MEMOS"])
    monkeypatch.setattr(_Agent, "query_memory", Mock(return_value=response))
    client = _G4(
        G4Options(memos=G4DocaMemosOptions(device_name="/dev/nvme0n1", prefix="kvcr")),
        "memos-probe",
    )
    with pytest.raises(RuntimeError, match="invalid G4 DOCA_MEMOS probe response"):
        client.initialize_progress(_storage_progress("worker-g4"))
    assert client._agent is None
    assert holder["agent"].registrations == []


@pytest.mark.parametrize("fail", [False, True])
def test_g4_probes_both_object_and_memos_storage(monkeypatch, fail) -> None:
    holder = _install_agent(monkeypatch, plugins=["OBJ", "DOCA_MEMOS"])
    query = Mock(
        side_effect=[
            [None],
            nixlBackendError("device query failed") if fail else [None],
        ]
    )
    monkeypatch.setattr(_Agent, "query_memory", query)
    nonce = uuid.uuid4()
    monkeypatch.setattr(unmanaged_storage, "uuid", Mock(uuid4=lambda: nonce))
    memos = G4DocaMemosOptions(device_name="/dev/nvme0n1", prefix="memos")
    client = _G4(G4Options(obj=_s3_options(), memos=memos), "worker-g4")
    if fail:
        with pytest.raises(nixlBackendError, match="device query failed"):
            client.initialize_progress(_storage_progress("worker-g4"))
        assert client._agent is None
    else:
        client.initialize_progress(_storage_progress("worker-g4"))
        assert client._agent is holder["agent"]
        client.close_progress()
        assert client._agent is None

    suffix = f"worker-g4_test_{nonce.hex}"
    memos_key = hashlib.sha256(f"memos/{suffix}".encode()).hexdigest()[:32]
    assert query.call_args_list == [
        call([(0, 0, 0, f"kvcr/{suffix}")], "OBJ", "OBJ"),
        call([(0, 0, 0, memos_key)], "DOCA_MEMOS", "OBJ"),
    ]
    assert holder["agent"].backends.keys() == {"OBJ", "DOCA_MEMOS"}


@pytest.mark.parametrize(
    ("backend_options", "message"),
    [
        ({"convert_key_to_128bit": "TRUE"}, "convert_key_to_128bit to be false"),
        ({"device_name": "/dev/nvme1n1"}, "repeat configured fields"),
    ],
)
def test_g4_memos_rejects_invalid_backend_options(
    monkeypatch, backend_options, message
) -> None:
    holder = _install_agent(monkeypatch, plugins=["DOCA_MEMOS"])
    memos = G4DocaMemosOptions(
        device_name="/dev/nvme0n1", prefix="kvcr", backend_options=backend_options
    )
    with pytest.raises(ValueError, match=message):
        _G4(G4Options(memos=memos), "worker-g4").initialize_progress(Mock())
    assert "agent" not in holder


@pytest.fixture
def boto_s3(denied):
    boto3 = pytest.importorskip("boto3")
    moto_server = pytest.importorskip("moto.server")
    from botocore.config import Config
    from werkzeug.serving import make_server

    probe = nixl_agent(f"obj-check-{uuid.uuid4().hex}", nixl_agent_config(backends=[]))
    # NIXL lists discovered plugins before verifying that they can be loaded.
    if not probe.get_plugin_mem_types("OBJ"):
        pytest.skip("NIXL OBJ plugin could not be loaded")
    # Moto must serve HTTP because NIXL uses the native AWS SDK.
    app = moto_server.DomainDispatcherApplication(moto_server.create_backend_app)
    queries = []
    rejected_puts = set()

    def s3_app(environ, start_response):
        if environ["REQUEST_METHOD"] == "PUT" and environ["PATH_INFO"] in rejected_puts:
            start_response("403 Forbidden", [("Content-Length", "0")])
            return [b""]
        if environ["REQUEST_METHOD"] == "HEAD":
            queries.append(environ["PATH_INFO"])
            if denied:
                start_response("403 Forbidden", [("Content-Length", "0")])
                return [b""]
        return app(environ, start_response)

    server = make_server("127.0.0.1", 0, s3_app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        obj = _s3_options(
            f"http://127.0.0.1:{server.server_port}",
            bucket=f"kvcr-blocks-{uuid.uuid4().hex}",
            backend_options={"num_threads": "1"},
        )
        with closing(
            boto3.client(
                "s3",
                endpoint_url=obj.endpoint,
                aws_access_key_id=obj.access_key,
                aws_secret_access_key=obj.secret_key,
                region_name=obj.region,
                config=Config(s3={"addressing_style": "path"}),
            )
        ) as s3:
            s3.create_bucket(Bucket=obj.bucket)
            yield obj, s3, queries, rejected_puts
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize("denied", [False, True])
def test_kvcr_object_startup_with_boto_s3(boto_s3, denied) -> None:
    obj, s3, queries, _ = boto_s3
    key = f"{obj.prefix}/existing"
    payload = b"keep this payload"
    s3.put_object(Bucket=obj.bucket, Key=key, Body=payload)
    args = (FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl())
    options = G4Options(obj=obj)
    if denied:
        with pytest.raises(KVCRStartupError, match="NIXL_ERR_BACKEND"):
            _new_kvcr(*args, g4=options)
    else:
        kvcr = _new_kvcr(*args, g4=options)
        try:
            assert kvcr._core._g4._agent is not None
        finally:
            kvcr.close()
        assert kvcr._core._g4._agent is None
    [probe] = queries
    assert probe.startswith(f"/{obj.bucket}/{obj.prefix}/target-g4_test_")
    contents = s3.list_objects_v2(Bucket=obj.bucket)["Contents"]
    assert [entry["Key"] for entry in contents] == [key]
    assert s3.get_object(Bucket=obj.bucket, Key=key)["Body"].read() == payload


def test_kvcr_opens_g4_with_framework_dram_only(tmp_path: Path) -> None:
    kvcr = _new_kvcr(
        FakeNixlAgent(),
        FakePrimaryPinning(),
        FakeBytesControl(),
        g4=G4Options(file=G4FileOptions(root=tmp_path)),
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
            g4=G4Options(
                file=G4FileOptions(root=tmp_path / "missing", backend=backend)
            ),
        )


def test_kvcr_opens_and_closes_the_g4_client(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class _Recording:
        def __init__(self, options, agent_name, kvcr):
            self._root = options.file.root
            self._agent_name = agent_name
            calls.append("construct")

        def initialize_progress(self, progress):
            calls.append(("open", self._root, self._agent_name))

        def close_progress(self):
            calls.append("close")

        def is_quiescent(self):
            return True

        def close_main(self):
            pass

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
        g4=G4Options(file=G4FileOptions(root=tmp_path)),
    )
    assert calls == ["construct", "start", ("open", tmp_path, "target-g4")]
    kvcr.close()
    assert calls[-1] == "close"


def test_g4_nixl_client_keeps_a_preexisting_probe_file(tmp_path: Path) -> None:
    probe = _probe_path(tmp_path, "worker-g4-keep")
    probe.write_bytes(b"user data")
    client = _G4(G4Options(file=G4FileOptions(root=tmp_path)), "worker-g4-keep")
    with pytest.raises(RuntimeError, match="already exists"):
        client.initialize_progress(_storage_progress("worker-g4"))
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

    monkeypatch.setattr(kvcr_progress, "nixl_agent", create)
    buffers = {label: ctypes.create_string_buffer(size) for label, size in _POOLS}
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
                _pools_runner(root, buffers)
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


def _block_id(key, size, prefix="kvcr"):
    return SharedBlockId(
        version=KV_VERSION, block_key=key, block_size_bytes=size, prefix=prefix
    )


def _write_payloads(store, entries):
    payloads = [(key, b"".join(pieces)) for key, pieces in entries]
    data = b"".join(payload for _, payload in payloads)
    buffer = ctypes.create_string_buffer(data, len(data))
    address = ctypes.addressof(buffer)
    agent = store._agent
    backend = (
        store._config.file.backend
        if store._config.file is not None
        else store._config.obj.backend
    )
    registration = agent.register_memory(
        [(address, len(data), 0, "")], "DRAM", backends=[backend]
    )
    batch = []
    try:
        for key, payload in payloads:
            batch.append(
                _Write(
                    key,
                    _MemDescriptor("DRAM", address, len(payload), 0),
                    time.monotonic() + 5,
                    None,
                )
            )
            address += len(payload)
        return store._write_batch(agent, tuple(batch))
    finally:
        agent.deregister_memory(registration, backends=[backend])


@pytest.mark.parametrize("denied", [False])
def test_g4_boto_s3_batch_failure_and_retry(boto_s3, denied) -> None:
    obj, s3, _, rejected_puts = boto_s3
    key = BlockKey(b"existing")
    fresh = BlockKey(b"fresh")
    existing_name = _block_id(key, 8, obj.prefix).object_key()
    fresh_name = _block_id(fresh, 8, obj.prefix).object_key()
    s3.put_object(Bucket=obj.bucket, Key=existing_name, Body=b"original")
    rejected_puts.add(f"/{obj.bucket}/{existing_name}")
    store = _G4(G4Options(obj=obj), "obj-write")
    store.initialize_progress(_storage_progress(store._agent_name))
    try:
        assert _write_payloads(
            store, ((key, (b"new-", b"data")), (fresh, (b"more", b"data")))
        ) == {fresh}
        assert (
            s3.get_object(Bucket=obj.bucket, Key=existing_name)["Body"].read()
            == b"original"
        )
        assert (
            s3.get_object(Bucket=obj.bucket, Key=fresh_name)["Body"].read()
            == b"moredata"
        )
        rejected_puts.clear()
        assert _write_payloads(store, ((key, (b"new-", b"data")),)) == {key}
        assert (
            s3.get_object(Bucket=obj.bucket, Key=existing_name)["Body"].read()
            == b"new-data"
        )
    finally:
        store.close_progress()


def _complete(kvcr, handle):
    return dict(_poll_until(kvcr, lambda events: handle in dict(events)))[handle]


def _probe_done(kvcr, keys, request_id=None):
    """Run a probe to completion, which saves its answers for ``query``."""
    handle = kvcr.probe(tuple(keys), request_id)
    return dict(_poll_until(kvcr, lambda events: handle in dict(events), timeout=30))[
        handle
    ]


def test_g4_direct_deposit_writes_framework_blocks(tmp_path, monkeypatch):
    registrations = []
    releases = []

    class RecordingAgent(nixl_agent):
        def register_memory(self, descs, kind, **kwargs):
            registration = super().register_memory(descs, kind, **kwargs)
            if kind == "DRAM":
                registrations.append((self.name, list(descs), registration))
            return registration

        def deregister_memory(self, registration, **kwargs):
            releases.append(registration)
            return super().deregister_memory(registration, **kwargs)

    monkeypatch.setattr(sys.modules[__name__], "_make_storage_agent", RecordingAgent)
    framework = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    inventory = []
    with closing(
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            framework_regions=[_buffer_region(framework, 16)],
            g4=G4Options(file=G4FileOptions(root=tmp_path), write_workers=2),
            inventory_sink=inventory.append,
        )
    ) as kvcr:
        keys = [BlockKey(b"first"), BlockKey(b"second")]
        handle = kvcr.deposit({key: [_mem_descriptor(i)] for i, key in enumerate(keys)})
        assert all(entry.success for entry in _complete(kvcr, handle).values())
        for key, payload in zip(keys, (b"A" * 16, b"B" * 16), strict=True):
            assert _block_id(key, 16).file_path(tmp_path).read_bytes() == payload
        assert {
            key
            for event in inventory
            if event.tier is CacheTier.G4
            for key in event.keys
        } == set(keys)
        assert [name for name, _, _ in registrations] == ["target"]
        assert all(
            descs == [(ctypes.addressof(framework), 32, 0, "")]
            for _, descs, _ in registrations
        )
        assert kvcr.query(keys) == [(QueryStatus.FETCHABLE, CacheTier.G4)] * 2
        ctypes.memset(ctypes.addressof(framework), 0, 32)
        handle = kvcr.deliver({key: [_mem_descriptor(i)] for i, key in enumerate(keys)})
        assert all(entry.success for entry in _complete(kvcr, handle).values())
        assert framework.raw == b"A" * 16 + b"B" * 16
    assert all(
        any(reg is released for released in releases) for _, _, reg in registrations
    )


def test_g4_probe_reports_presence_without_reading(tmp_path):
    framework = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    with closing(
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            framework_regions=[_buffer_region(framework, 16)],
            g4=G4Options(file=G4FileOptions(root=tmp_path), write_workers=2),
        )
    ) as kvcr:
        stored = [BlockKey(b"first"), BlockKey(b"second")]
        handle = kvcr.deposit(
            {key: [_mem_descriptor(i)] for i, key in enumerate(stored)}
        )
        assert all(entry.success for entry in _complete(kvcr, handle).values())
        missing = BlockKey(b"missing")
        results = _complete(kvcr, kvcr.probe([*stored, missing]))
        assert [results[key].success for key in stored] == [True, True]
        assert results[missing].status is OpEntryStatus.UNAVAILABLE
        assert results[missing].reason == Reason.NOT_RESIDENT.value
        # Probing neither read the data nor claimed anything.
        assert kvcr._core._g4._deliveries == []


@pytest.mark.parametrize("succeed", [False, True])
def test_g4_direct_deposit_waits_for_write_and_shares_inflight_key(tmp_path, succeed):
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    started, finish = threading.Event(), threading.Event()
    inventory = []
    with closing(
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            framework_regions=[_buffer_region(framework, 16)],
            g4=G4Options(file=G4FileOptions(root=tmp_path)),
            inventory_sink=inventory.append,
        )
    ) as kvcr:
        g4 = kvcr._core._g4
        write = g4._write_batch
        calls = []

        def delayed(agent, batch):
            calls.append(batch)
            started.set()
            assert finish.wait(5)
            return write(agent, batch) if succeed else set()

        g4._write_batch = delayed
        key = BlockKey(b"same")
        first = kvcr.deposit({key: [_mem_descriptor()]})
        assert not list(kvcr.poll_completed())
        assert started.wait(5)
        second = kvcr.deposit({key: [_mem_descriptor()]})
        try:
            assert not list(kvcr.poll_completed())
            assert not inventory
        finally:
            finish.set()
        completed = dict(
            _poll_until(kvcr, lambda items: {first, second} <= set(dict(items)))
        )
        assert completed[first][key].success is succeed
        assert completed[second][key].success is succeed
        assert len(calls) == 1
        assert _block_id(key, 16).file_path(tmp_path).exists() is succeed
        assert bool(inventory) is succeed


def test_g4_direct_deposit_rejects_multipart_layout(tmp_path):
    framework = ctypes.create_string_buffer(16)
    with closing(
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            framework_regions=[_buffer_region(framework, 16)],
            g4=G4Options(file=G4FileOptions(root=tmp_path)),
        )
    ) as kvcr:
        key = BlockKey(b"key")
        handle = kvcr.deposit({key: [_mem_descriptor()]}, expected_layout=[""])
        assert not _complete(kvcr, handle)[key].success
        assert not _block_id(key, 16).file_path(tmp_path).exists()


def test_g4_direct_deposit_uses_aligned_framework_memory_for_direct_io(tmp_path):
    size = os.sysconf("SC_PAGE_SIZE")
    framework = ctypes.create_string_buffer(2 * size)
    address = ctypes.addressof(framework)
    address += -address % size
    ctypes.memset(address, 0x5A, size)
    with closing(
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            config=KVCRConfig(nixl_agent_name="target", pool_layouts=[("", size)]),
            framework_regions=[RegionDescriptor(addr=address, size=size)],
            g4=G4Options(file=G4FileOptions(root=tmp_path, use_direct_io=True)),
        )
    ) as kvcr:
        key = BlockKey(b"direct-io")
        assert _complete(kvcr, kvcr.deposit({key: [_mem_descriptor()]}))[key].success
        assert _block_id(key, size).file_path(tmp_path).read_bytes() == b"Z" * size


@pytest.mark.parametrize("failed_target", [None, "OBJ", "DOCA_MEMOS"])
def test_g4_direct_deposit_requires_both_targets(monkeypatch, failed_target):
    agents = []

    def create(name, config):
        agent = _Agent(name, config, plugins=["OBJ", "DOCA_MEMOS"])
        agents.append(agent)
        return agent

    monkeypatch.setattr(sys.modules[__name__], "_make_storage_agent", create)
    calls = []

    def write_target(
        self, agent, batch, backend, prefix, memory_type, *, memos=False, phases=None
    ):
        calls.append(backend)
        return set() if backend == failed_target else {item.key for item in batch}

    monkeypatch.setattr(_G4, "_write_target", write_target)
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    inventory = []
    with closing(
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            framework_regions=[_buffer_region(framework, 16)],
            g4=G4Options(
                obj=_s3_options(),
                memos=G4DocaMemosOptions(device_name="/dev/nvme0n1", prefix="kvcr"),
            ),
            inventory_sink=inventory.append,
        )
    ) as kvcr:
        key = BlockKey(b"key")
        result = _complete(kvcr, kvcr.deposit({key: [_mem_descriptor()]}))
        assert result[key].success is (failed_target is None)
        assert calls == ["OBJ", "DOCA_MEMOS"]
        assert bool(inventory) is (failed_target is None)
        assert [entry[2] for entry in agents[0].registrations] == [
            ["OBJ"],
            ["DOCA_MEMOS"],
        ]
    assert len(agents[0].deregistered) == 2


def test_g4_direct_deposit_close_fails_undispatched_work(tmp_path):
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    kvcr = _new_kvcr(
        FakeNixlAgent(),
        FakePrimaryPinning(),
        FakeBytesControl(),
        framework_regions=[_buffer_region(framework, 16)],
        g4=G4Options(file=G4FileOptions(root=tmp_path)),
    )
    key = BlockKey(b"queued")
    handle = kvcr.deposit({key: [_mem_descriptor()]})
    kvcr.close()
    completed = dict(kvcr.poll_completed())
    assert not completed[handle][key].success
    assert not _block_id(key, 16).file_path(tmp_path).exists()


@pytest.mark.parametrize("workers,direct", [(1, False), (2, False), (2, True)])
def test_g4_spills_batches_through_native_posix(tmp_path, monkeypatch, workers, direct):
    posted = []

    class RecordingAgent(nixl_agent):
        def initialize_xfer(self, op, local, remote, target, **kwargs):
            posted.append(
                (self.name, threading.current_thread().name, local.descCount())
            )
            return super().initialize_xfer(op, local, remote, target, **kwargs)

    monkeypatch.setattr(sys.modules[__name__], "_make_storage_agent", RecordingAgent)
    size = os.sysconf("SC_PAGE_SIZE") if direct else 16
    framework = ctypes.create_string_buffer(
        b"".join(bytes([value]) * size for value in b"ABCDEFGHIJ"), 10 * size
    )
    local = ctypes.create_string_buffer(9 * size)
    address = ctypes.addressof(local)
    aligned_address = address + (-address % size)
    primary = FakeNixlAgent()
    primary.state = "DONE"
    inventory = []
    options = G4Options(
        file=G4FileOptions(root=tmp_path, use_direct_io=direct),
        prefix="model",
        max_inflight_writes=2,
        write_workers=workers,
    )
    with closing(
        _new_kvcr(
            primary,
            FakePrimaryPinning(),
            FakeBytesControl(),
            config=KVCRConfig(nixl_agent_name="target", pool_layouts=[("", size)]),
            framework_regions=[_buffer_region(framework, size)],
            local_dram=LocalDramOptions([("", aligned_address, 8 * size)]),
            g4=options,
            inventory_sink=inventory.append,
        )
    ) as kvcr:
        keys = tuple(BlockKey(bytes([i])) for i in range(10))
        # Fill the pool, then ask for two more slots: one scan starts both
        # spills, up to the spill-ahead window.
        for start, stop in ((0, 8), (8, 10)):
            handle = kvcr.deposit(
                {
                    key: [_mem_descriptor(index)]
                    for index, key in enumerate(keys[start:stop], start)
                }
            )
            assert all(result.success for result in _complete(kvcr, handle).values())

        for key, payload in zip(keys[:2], (b"A", b"B"), strict=True):
            assert (
                _block_id(key, size, "model").file_path(tmp_path).read_bytes()
                == payload * size
            )
        assert sorted(count for _, _, count in posted) == (
            [2] if workers == 1 else [1, 1]
        )
        assert {agent for agent, _, _ in posted} == {"target"}
        assert len({thread for _, thread, _ in posted}) == workers
        for key in keys[:2]:
            events = [
                (event.tier, event.removed) for event in inventory if key in event.keys
            ]
            assert events == [
                (CacheTier.LOCAL_G2, False),
                (CacheTier.G4, False),
                (CacheTier.LOCAL_G2, True),
            ]


_POOLS = (("full", 16), ("swa", 8))


def _pools_runner(root: Path, buffers: dict, *, events=None, pools=_POOLS, **options):
    """A real KVCR with a one-slot G2 pool and a framework region per pool.

    Returns the runner, its agent name and the G2 buffers, which must outlive it.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    name = f"g4-pools-{uuid.uuid4().hex[:8]}"
    g2 = {label: ctypes.create_string_buffer(size) for label, size in pools}
    runner = KVCR(
        KVCRConfig(
            name,
            list(pools),
            nixl_listen_port=port,
            operation_timeout_ms=30000,
            abandon_timeout_ms=60000,
            enable_telemetry=True,
        ),
        KVCRBindings(
            inventory_sink=events.append if events is not None else None,
            key_adapter=_PrefixAdapter(),
            stats_factory=FakeTelemetryStats,
        ),
        KVCRBackendConfigs(
            framework_regions=[
                RegionDescriptor(
                    addr=ctypes.addressof(buffers[label]),
                    size=size,
                    count=len(buffers[label]) // size,
                    label=label,
                )
                for label, size in pools
            ],
            local_dram=LocalDramOptions(
                [(label, ctypes.addressof(g2[label]), size) for label, size in pools]
            ),
            g4=G4Options(file=G4FileOptions(root=root), prefix="kvcr", **options),
        ),
    )
    return runner, name, g2


def _wait(runner, handle):
    result = dict(_poll_until(runner, lambda done: handle in dict(done), timeout=30))[
        handle
    ]
    assert all(item.success for item in result.values())
    return result


def test_g4_pools_of_different_sizes_share_the_progress_agent(tmp_path, monkeypatch):
    agents = []

    class RecordingAgent(nixl_agent):
        def __init__(self, name, *args, **kwargs):
            agents.append(name)
            super().__init__(name, *args, **kwargs)

    monkeypatch.setattr(kvcr_progress, "nixl_agent", RecordingAgent)
    buffers = {label: ctypes.create_string_buffer(size) for label, size in _POOLS}
    runner, name, _g2 = _pools_runner(tmp_path, buffers, parallel_size_queries=False)
    with closing(runner):
        g4 = runner._core._g4
        assert [list(lane.readers) for lane in g4._read_lanes] == [[16, 8]]
        assert list(g4._query_readers) == [16, 8]
    assert agents == [name]


def test_g4_parallel_size_checks_share_the_progress_agent(tmp_path, monkeypatch):
    agents = []

    class RecordingAgent(nixl_agent):
        def __init__(self, name, *args, **kwargs):
            agents.append(name)
            super().__init__(name, *args, **kwargs)

    monkeypatch.setattr(kvcr_progress, "nixl_agent", RecordingAgent)
    buffers = {label: ctypes.create_string_buffer(size) for label, size in _POOLS}
    runner, name, _g2 = _pools_runner(tmp_path, buffers)
    with closing(runner):
        g4 = runner._core._g4
        assert list(g4._query_readers) == [16, 8]
        assert g4._size_executor is not None
    assert agents == [name]


def test_g4_parallel_size_checks_find_a_key_under_any_size(tmp_path):
    buffers = {label: ctypes.create_string_buffer(size) for label, size in _POOLS}
    runner, _name, _g2 = _pools_runner(tmp_path, buffers)
    with closing(runner):
        g4 = runner._core._g4
        small, big, absent = BlockKey(b"small"), BlockKey(b"big"), BlockKey(b"absent")
        _put_file(tmp_path, small, b"s" * 8, prefix="kvcr")
        _put_file(tmp_path, big, b"b" * 16, prefix="kvcr")
        keys = (small, big, absent)
        expected = [
            (QueryStatus.FETCHABLE, CacheTier.G4),
            (QueryStatus.FETCHABLE, CacheTier.G4),
            (QueryStatus.MISS, None),
        ]
        _probe_done(runner, keys)
        assert runner.query(keys) == expected
        # The size that held each key is remembered.
        assert g4._size_of(small) == 8 and g4._size_of(big) == 16


def test_g4_round_trips_a_block_of_every_pool(tmp_path):
    keys = {label: BlockKey(label.encode()) for label, _ in _POOLS}
    payloads = {
        label: hashlib.shake_256(keys[label]).digest(size) for label, size in _POOLS
    }
    source_buffers = {
        label: ctypes.create_string_buffer(payloads[label] + b"\xa5" * size, 2 * size)
        for label, size in _POOLS
    }
    events: list = []
    source, source_name, _source_g2 = _pools_runner(
        tmp_path, source_buffers, events=events
    )
    try:
        for label, _size in _POOLS:
            for index, block in enumerate(
                (keys[label], BlockKey(b"filler-" + label.encode()))
            ):
                ref = MemoryRef(
                    end_point_name=source_name, label=label, element_index=index
                )
                _wait(source, source.deposit({block: [ref]}))
        # Each pool's one G2 slot spilled its first block, named by its own size.
        for label, size in _POOLS:
            assert InventoryEvent((keys[label],), CacheTier.G4, False) in events
            written = _block_id(keys[label], size).file_path(tmp_path).read_bytes()
            assert written == payloads[label]
    finally:
        source.close()

    outputs = {label: ctypes.create_string_buffer(size) for label, size in _POOLS}
    target, target_name, _target_g2 = _pools_runner(tmp_path, outputs)
    try:
        # The target has never seen these keys, so it finds each under its size.
        wanted = tuple(keys.values())
        _probe_done(target, wanted)
        assert target.query(wanted) == [(QueryStatus.FETCHABLE, CacheTier.G4)] * 2
        fetched = {
            label: _wait(target, target.fetch((keys[label],), expected_layout=[label]))
            for label, _size in _POOLS
        }
        assert target.query(wanted) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)] * 2
        _wait(
            target,
            target.deliver(
                {
                    keys[label]: [
                        MemoryRef(
                            end_point_name=target_name, label=label, element_index=0
                        )
                    ]
                    for label, _size in _POOLS
                }
            ),
        )
        for label, _size in _POOLS:
            assert outputs[label].raw == payloads[label]
            target.release((fetched[label][keys[label]].release_handle,))
    finally:
        target.close()


_SLOTS = (("kv_0", 16), ("kv_1", 16))


def test_g4_round_trips_a_block_of_two_slots(tmp_path):
    """A block that spans two pool slots spills as one object per slot and reloads."""
    key = BlockKey(b"two-slot-block")
    filler = BlockKey(b"two-slot-filler")
    payload = {
        label: hashlib.shake_256(label.encode() + key).digest(size)
        for label, size in _SLOTS
    }
    layout = [label for label, _size in _SLOTS]
    source_buffers = {
        label: ctypes.create_string_buffer(payload[label] + b"\xa5" * size, 2 * size)
        for label, size in _SLOTS
    }
    # This valid independent key used to alias the second slot.
    independent = BlockKey(key + b"\x001:kv_1")
    independent_bytes = b"I" * 16
    _put_file(tmp_path, independent, independent_bytes)
    events: list = []
    source, source_name, _g2 = _pools_runner(
        tmp_path, source_buffers, events=events, pools=_SLOTS
    )
    try:
        for block, index in ((key, 0), (filler, 1)):
            refs = [
                MemoryRef(end_point_name=source_name, label=label, element_index=index)
                for label in layout
            ]
            _wait(source, source.deposit({block: refs}, expected_layout=layout))
        assert InventoryEvent((key,), CacheTier.G4, False) in events
        # Slot 0 keeps the block's own name. Later slots are named by position and pool.
        head = _block_id(key, 16).file_path(tmp_path)
        tail = tmp_path / _storage_name("kvcr", _piece_key(key, 1, "kv_1"), 16)
        assert head.read_bytes() == payload["kv_0"]
        assert tail.read_bytes() == payload["kv_1"]
        assert head != tail
    finally:
        source.close()

    outputs = {label: ctypes.create_string_buffer(size) for label, size in _SLOTS}
    target, target_name, _target_g2 = _pools_runner(tmp_path, outputs, pools=_SLOTS)
    try:
        _probe_done(target, (key,))
        assert target.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)]
        fetched = _wait(target, target.fetch((key,), expected_layout=layout))
        assert target.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        _wait(
            target,
            target.deliver(
                {
                    key: [
                        MemoryRef(
                            end_point_name=target_name, label=label, element_index=0
                        )
                        for label in layout
                    ]
                }
            ),
        )
        for label in layout:
            assert outputs[label].raw == payload[label]
        target.release((fetched[key].release_handle,))
        _wait(
            target,
            target.deliver(
                {
                    independent: [
                        MemoryRef(
                            end_point_name=target_name, label="kv_1", element_index=0
                        )
                    ]
                }
            ),
        )
        assert outputs["kv_1"].raw == independent_bytes
    finally:
        target.close()


def test_g4_delivers_a_block_of_two_slots_through_g2_staging(tmp_path):
    """Without direct delivery a G4 block of two slots stages as one fetch."""
    key = BlockKey(b"two-slot-staged")
    filler = BlockKey(b"two-slot-staged-filler")
    layout = [label for label, _size in _SLOTS]
    payload = {
        label: hashlib.shake_256(label.encode() + key).digest(size)
        for label, size in _SLOTS
    }
    source_buffers = {
        label: ctypes.create_string_buffer(payload[label] + b"\xa5" * size, 2 * size)
        for label, size in _SLOTS
    }
    source, source_name, _g2 = _pools_runner(tmp_path, source_buffers, pools=_SLOTS)
    try:
        for block, index in ((key, 0), (filler, 1)):
            refs = [
                MemoryRef(end_point_name=source_name, label=label, element_index=index)
                for label in layout
            ]
            _wait(source, source.deposit({block: refs}, expected_layout=layout))
    finally:
        source.close()

    outputs = {label: ctypes.create_string_buffer(size) for label, size in _SLOTS}
    target, target_name, _target_g2 = _pools_runner(
        tmp_path, outputs, pools=_SLOTS, direct_delivery=False
    )
    try:
        _probe_done(target, (key,))
        assert target.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)]
        # No prior fetch: the delivery itself stages the whole block through G2.
        _wait(
            target,
            target.deliver(
                {
                    key: [
                        MemoryRef(
                            end_point_name=target_name, label=label, element_index=0
                        )
                        for label in layout
                    ]
                }
            ),
        )
        for label in layout:
            assert outputs[label].raw == payload[label]
    finally:
        target.close()


def test_g4_block_without_its_tail_slot_is_not_loaded(tmp_path):
    """Slot 0 is written last, so a block whose later slot is gone reads as failed."""
    key = BlockKey(b"torn-block")
    layout = [label for label, _size in _SLOTS]
    buffers = {
        label: ctypes.create_string_buffer(
            hashlib.shake_256(label.encode()).digest(16) + b"\x00" * 16, 32
        )
        for label, _size in _SLOTS
    }
    source, source_name, _g2 = _pools_runner(tmp_path, buffers, pools=_SLOTS)
    try:
        for block, index in ((key, 0), (BlockKey(b"torn-filler"), 1)):
            refs = [
                MemoryRef(end_point_name=source_name, label=label, element_index=index)
                for label in layout
            ]
            _wait(source, source.deposit({block: refs}, expected_layout=layout))
    finally:
        source.close()
    (tmp_path / _storage_name("kvcr", _piece_key(key, 1, "kv_1"), 16)).unlink()

    outputs = {label: ctypes.create_string_buffer(16) for label in layout}
    target, _name, _target_g2 = _pools_runner(tmp_path, outputs, pools=_SLOTS)
    try:
        _probe_done(target, (key,))
        assert target.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)]
        handle = target.fetch((key,), expected_layout=layout)
        result = dict(_poll_until(target, lambda done: handle in dict(done)))[handle]
        assert not result[key].success
        assert target.query((key,)) == [(QueryStatus.MISS, None)]
    finally:
        target.close()


def test_g4_delivery_stages_each_pool_through_its_own_fetch(tmp_path):
    keys = {label: BlockKey(label.encode()) for label, _ in _POOLS}
    payloads = {label: bytes([65 + i]) * size for i, (label, size) in enumerate(_POOLS)}
    for label, _size in _POOLS:
        _put_file(tmp_path, keys[label], payloads[label])
    outputs = {label: ctypes.create_string_buffer(size) for label, size in _POOLS}
    runner, name, g2 = _pools_runner(tmp_path, outputs, direct_delivery=False)
    with closing(runner):
        # One call names blocks of both pools. G4 stages them through G2 with a
        # fetch per pool, and the call completes once both have been copied.
        _wait(
            runner,
            runner.deliver(
                {
                    keys[label]: [
                        MemoryRef(end_point_name=name, label=label, element_index=0)
                    ]
                    for label, _size in _POOLS
                }
            ),
        )
        for label, _size in _POOLS:
            assert g2[label].raw == payloads[label]
            assert outputs[label].raw == payloads[label]
        # The byte counter adds each block's own size, not one pool's size.
        served = sum(
            record[2]
            for record in runner._core._stats.records
            if record[:2] == ("counter", kvcr_core.TRANSFER_BYTES_METRIC)
            and record[3] == ("g4_deliver",)
        )
        assert served == sum(size for _label, size in _POOLS)


def test_g4_spills_blocks_of_pools_with_different_sizes(tmp_path):
    pools = (("a", 16), ("b", 8))
    primary = FakeNixlAgent()
    primary.state = "DONE"
    framework = {
        label: ctypes.create_string_buffer(
            bytes([65 + i]) * size + b"\xa5" * size, 2 * size
        )
        for i, (label, size) in enumerate(pools)
    }
    g2 = {label: ctypes.create_string_buffer(size) for label, size in pools}
    with closing(
        _new_kvcr(
            primary,
            FakePrimaryPinning(),
            FakeBytesControl(),
            config=KVCRConfig(nixl_agent_name="target", pool_layouts=list(pools)),
            framework_regions=[
                _buffer_region(framework[label], size, label) for label, size in pools
            ],
            local_dram=LocalDramOptions(
                [(label, ctypes.addressof(g2[label]), size) for label, size in pools]
            ),
            g4=G4Options(file=G4FileOptions(root=tmp_path)),
        )
    ) as kvcr:
        for i, (label, size) in enumerate(pools):
            key = BlockKey(label.encode())
            # The pool's only G2 slot holds the filler, so the key spills.
            for index, block in enumerate((key, BlockKey(b"filler-" + label.encode()))):
                handle = kvcr.deposit({block: [_mem_descriptor(index, label)]})
                assert _complete(kvcr, handle)[block].success
            # Each block is named by its own pool's size.
            path = _block_id(key, size).file_path(tmp_path)
            _poll_until(kvcr, lambda _, path=path: path.exists(), timeout=10)
            assert path.read_bytes() == bytes([65 + i]) * size


def test_g4_single_pool_writes_from_registered_g2(tmp_path, monkeypatch):
    registrations = []
    releases = []
    sources = []

    class RecordingAgent(nixl_agent):
        def register_memory(self, descs, kind, **kwargs):
            registered = super().register_memory(descs, kind, **kwargs)
            if kind == "DRAM":
                registrations.append((self.name, list(descs), registered))
            return registered

        def deregister_memory(self, registration, **kwargs):
            releases.append(registration)
            return super().deregister_memory(registration, **kwargs)

        def get_xfer_descs(self, descs, kind=None):
            if kind == "DRAM":
                sources.extend(descs)
            return super().get_xfer_descs(descs, kind)

    monkeypatch.setattr(sys.modules[__name__], "_make_storage_agent", RecordingAgent)
    primary = FakeNixlAgent()
    primary.state = "DONE"
    framework = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16 + b"C" * 16, 48)
    local = ctypes.create_string_buffer(16)
    address = ctypes.addressof(local)
    with closing(
        _new_kvcr(
            primary,
            FakePrimaryPinning(),
            FakeBytesControl(),
            framework_regions=[_buffer_region(framework, 16)],
            local_dram=LocalDramOptions([("", address, 16)]),
            g4=G4Options(file=G4FileOptions(root=tmp_path), write_workers=2),
        )
    ) as kvcr:
        keys = tuple(BlockKey(value) for value in (b"a", b"b", b"c"))
        for index, key in enumerate(keys):
            handle = kvcr.deposit({key: [_mem_descriptor(index)]})
            assert _complete(kvcr, handle)[key].success
        assert sources == [(address, 16, 0)] * 2
        assert len(registrations) == 2
        assert {(name, tuple(descs)) for name, descs, _ in registrations} == {
            ("target", ((address, 16, 0, ""),)),
            ("target", ((ctypes.addressof(framework), 48, 0, ""),)),
        }
        for key, payload in zip(keys[:2], (b"A", b"B"), strict=True):
            assert _block_id(key, 16).file_path(tmp_path).read_bytes() == payload * 16

    assert all(
        any(handle is release for release in releases) for _, _, handle in registrations
    )


class _WriteAgent(_Agent):
    def __init__(self, name, *, on_write, finish, plugin):
        super().__init__(name, {}, plugins=[plugin])
        self.on_write = on_write
        self.finish = finish

    def get_xfer_descs(self, descs, kind):
        return descs

    def initialize_xfer(self, op, local, remote, target, *, backends):
        assert (op, target) == ("WRITE", self.name)
        kind = "FILE" if backends == ["POSIX"] else "OBJ"
        locations = {
            device: path
            for reg, mem_type, _ in self.registrations
            if mem_type == kind
            for _, _, device, path in reg
        }
        return [
            (locations[id], ctypes.string_at(addr, size))
            for (addr, size, _), (_, _, id) in zip(local, remote, strict=True)
        ]

    def transfer(self, handle):
        self.on_write(handle)
        return "PROC"

    def check_xfer_state(self, handle):
        return self.finish(handle)

    def release_xfer_handle(self, handle):
        return True


@pytest.mark.parametrize("storage", ["file", "object"])
def test_g4_partial_failure_and_concurrent_retry(storage, tmp_path, monkeypatch):
    is_file = storage == "file"
    objects = {}
    entered = threading.Event()
    resume = threading.Event()
    key = BlockKey(b"same-key")
    fresh = BlockKey(b"fresh-key")
    options = (
        G4Options(file=G4FileOptions(root=tmp_path))
        if is_file
        else G4Options(obj=_s3_options())
    )
    plugin = "POSIX" if is_file else "OBJ"

    def put(name, payload):
        if is_file:
            Path(name.partition(":")[2]).write_bytes(payload)
        else:
            objects[name] = payload

    def read(key):
        block = _block_id(key, 8)
        if is_file:
            path = block.file_path(tmp_path)
            return path.read_bytes() if path.exists() else None
        return objects.get(block.object_key())

    def put_partial(handle):
        if is_file:
            name, data = handle[0]
            put(name, data[:4])
        entered.set()
        assert resume.wait(5)

    def success(handle):
        for name, data in handle:
            put(name, data)
        return "DONE"

    def create(name, config):
        failing = name == "failing"
        return _WriteAgent(
            name,
            on_write=put_partial if failing else lambda handle: None,
            finish=(lambda handle: "ERR") if failing else success,
            plugin=plugin,
        )

    monkeypatch.setattr(sys.modules[__name__], "_make_storage_agent", create)

    def client(name):
        store = _G4(options, name)
        store.initialize_progress(_storage_progress(store._agent_name))
        return store

    writer = client("writer")
    failing = client("failing")
    try:
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(
                _write_payloads,
                failing,
                ((key, (b"bad!", b"data")), (fresh, (b"part", b"ial!"))),
            )
            try:
                assert entered.wait(5)
                assert read(key) is None and read(fresh) is None
                assert _write_payloads(writer, ((key, (b"good", b"data")),)) == {key}
                assert read(key) == b"gooddata" and read(fresh) is None
            finally:
                resume.set()
            assert pending.result(5) == set()
        assert read(key) == b"gooddata" and read(fresh) is None
        assert _write_payloads(
            writer, ((key, (b"good", b"data")), (fresh, (b"more", b"data")))
        ) == {key, fresh}
        assert read(key) == b"gooddata" and read(fresh) == b"moredata"
        assert _write_payloads(writer, ((key, (b"next", b"data")),)) == {key}
        assert read(key) == (b"gooddata" if is_file else b"nextdata")
        assert not list(tmp_path.rglob(".*"))
    finally:
        failing.close_progress()
        writer.close_progress()


@pytest.mark.parametrize("success", [False, True])
def test_g4_holds_g2_slot_while_native_write_cannot_release(
    tmp_path, monkeypatch, success
):
    refused = threading.Event()
    stopped = threading.Event()

    class DelayedAgent(_WriteAgent):
        def check_xfer_state(self, handle):
            if not stopped.is_set():
                raise OSError("status check failed before native write stopped")
            if success:
                [(name, payload)] = handle
                Path(name.partition(":")[2]).write_bytes(payload)
            return "DONE" if success else "ERR"

        def release_xfer_handle(self, handle):
            if stopped.is_set():
                return True
            refused.set()
            return False

    monkeypatch.setattr(
        sys.modules[__name__],
        "_make_storage_agent",
        lambda name, config: DelayedAgent(
            name, on_write=lambda handle: None, finish=None, plugin="POSIX"
        ),
    )
    primary = FakeNixlAgent()
    primary.state = "DONE"
    fw = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    local = ctypes.create_string_buffer(16)
    first, replacement = BlockKey(b"old"), BlockKey(b"new")
    inventory = []
    with closing(
        _new_kvcr(
            primary,
            FakePrimaryPinning(),
            FakeBytesControl(),
            framework_regions=[_buffer_region(fw, 16)],
            local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
            g4=G4Options(file=G4FileOptions(root=tmp_path)),
            inventory_sink=inventory.append,
        )
    ) as kvcr:
        assert _complete(kvcr, kvcr.deposit({first: [_mem_descriptor(0)]}))[
            first
        ].success
        handle = kvcr.deposit({replacement: [_mem_descriptor(1)]})
        try:
            assert handle not in dict(kvcr.poll_completed())
            assert refused.wait(2)
            assert handle not in dict(kvcr.poll_completed())
            assert local.raw == b"A" * 16
            assert kvcr.query((first,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
            path = _block_id(first, 16).file_path(tmp_path)
            assert not path.exists()
        finally:
            stopped.set()
        assert _complete(kvcr, handle)[replacement].success
        assert local.raw == b"B" * 16
        assert path.exists() is success
        assert any(event.tier is CacheTier.G4 for event in inventory) is success


# Reads and presence checks.

_SIZE = 16


def _put_file(root: Path, key: BlockKey, payload: bytes, prefix="kvcr") -> Path:
    path = _block_id(key, len(payload), prefix).file_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _reader_runner(
    root: Path,
    destination,
    *,
    local=None,
    telemetry=False,
    schedule_poll=None,
    operation_timeout_ms=1000,
    **options,
):
    pool = None
    if local is not None:
        pool = LocalDramOptions([("", ctypes.addressof(local), len(local))])
    primary = FakeNixlAgent()
    primary.state = "DONE"
    return _new_kvcr(
        primary,
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", _SIZE)],
            enable_telemetry=telemetry,
            operation_timeout_ms=operation_timeout_ms,
        ),
        framework_regions=[_buffer_region(destination, _SIZE)],
        local_dram=pool,
        schedule_poll=schedule_poll,
        g4=G4Options(file=G4FileOptions(root=root), **options),
    )


def test_query_answers_from_what_a_probe_saved(tmp_path) -> None:
    present, absent = BlockKey(b"present"), BlockKey(b"absent")
    _put_file(tmp_path, present, b"p" * _SIZE)
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination)) as kvcr:
        # Query never calls storage, so an unprobed key is a miss.
        assert kvcr.query((present, absent)) == [(QueryStatus.MISS, None)] * 2
        assert not kvcr._core._g4._query_started
        results = _probe_done(kvcr, (present, absent))
        assert results[present].success and not results[absent].success
        assert kvcr.query((present, absent)) == [
            (QueryStatus.FETCHABLE, CacheTier.G4),
            (QueryStatus.MISS, None),
        ]


@pytest.mark.parametrize("finish_before_deadline", [False, True])
def test_g4_probe_uses_the_check_completion_time(
    tmp_path, monkeypatch, finish_before_deadline
):
    key = BlockKey(b"deadline")
    _put_file(tmp_path, key, b"P" * _SIZE)
    with closing(_reader_runner(tmp_path, ctypes.create_string_buffer(_SIZE))) as kvcr:
        core = kvcr._core
        now = 100.0
        monkeypatch.setattr(core, "_clock", lambda: now)
        gate = _hold_query_checks(monkeypatch, core._g4)
        try:
            handle = kvcr.probe((key,))
            if not finish_before_deadline:
                now += 2
            gate.set()
            for future in core._g4._queries:
                future.result(timeout=2)
            now += 2
            result = _complete(kvcr, handle)[key]
        finally:
            gate.set()
        if finish_before_deadline:
            assert result.success
        else:
            assert result.status is OpEntryStatus.TIMEOUT
            assert result.reason == Reason.DEADLINE.value
        assert kvcr.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)]


def test_g4_shared_check_preserves_each_probes_deadline(tmp_path, monkeypatch):
    key = BlockKey(b"shared")
    _put_file(tmp_path, key, b"P" * _SIZE)
    with closing(_reader_runner(tmp_path, ctypes.create_string_buffer(_SIZE))) as kvcr:
        core = kvcr._core
        now = 100.0
        monkeypatch.setattr(core, "_clock", lambda: now)
        gate = _hold_query_checks(monkeypatch, core._g4)
        try:
            early = kvcr.probe((key,))
            now += 0.5
            later = kvcr.probe((key,))
            assert len(core._g4._queries) == 1
            now += 0.75
            assert _complete(kvcr, early)[key].status is OpEntryStatus.TIMEOUT
            gate.set()
            assert _complete(kvcr, later)[key].success
        finally:
            gate.set()


def test_g4_probe_deadline_wakes_owner_while_check_is_pending(tmp_path, monkeypatch):
    poll_requested = threading.Event()
    with closing(
        _reader_runner(
            tmp_path,
            ctypes.create_string_buffer(_SIZE),
            schedule_poll=poll_requested.set,
            operation_timeout_ms=100,
        )
    ) as kvcr:
        gate = _hold_query_checks(monkeypatch, kvcr._core._g4)
        try:
            key = BlockKey(b"stalled")
            handle = kvcr.probe((key,))
            assert poll_requested.wait(2)
            result = dict(kvcr.poll_completed())[handle][key]
            assert result.status is OpEntryStatus.TIMEOUT
            assert result.reason == Reason.DEADLINE.value
        finally:
            gate.set()


def test_g4_notifications_drive_deposit_probe_and_delivery(tmp_path):
    poll_requested = threading.Event()
    buffer = ctypes.create_string_buffer(b"P" * _SIZE, _SIZE)
    with closing(
        _reader_runner(tmp_path, buffer, schedule_poll=poll_requested.set)
    ) as kvcr:
        key = BlockKey(b"notified")
        blocks = {key: [_mem_descriptor(0)]}

        def wait_for_completion(handle):
            deadline = time.monotonic() + 3
            while True:
                assert poll_requested.wait(max(0, deadline - time.monotonic()))
                poll_requested.clear()
                results = dict(kvcr.poll_completed())
                if handle in results:
                    assert results[handle][key].success
                    return

        wait_for_completion(kvcr.deposit(blocks))
        wait_for_completion(kvcr.probe((key,)))
        buffer.raw = b"\x00" * _SIZE
        wait_for_completion(kvcr.deliver(blocks))
        assert buffer.raw == b"P" * _SIZE


def test_query_batches_are_capped_so_early_keys_do_not_wait(tmp_path) -> None:
    keys = [BlockKey(f"k{index}".encode()) for index in range(5)]
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination, query_batch_keys=2)) as kvcr:
        g4 = kvcr._core._g4
        gate, run = threading.Event(), g4._run_query
        g4._run_query = lambda batch: (gate.wait(10), run(batch))[1]
        try:
            kvcr.probe(tuple(keys))
            assert sorted(len(batch) for batch in g4._queries.values()) == [1, 2, 2]
        finally:
            gate.set()
        _poll_until(kvcr, lambda _: not g4._query_started)
        assert kvcr.query(tuple(keys)) == [(QueryStatus.MISS, None)] * 5


def test_query_batches_beyond_the_pending_limit_are_dropped(tmp_path) -> None:
    keys = [BlockKey(f"k{index}".encode()) for index in range(6)]
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(
        _reader_runner(tmp_path, destination, query_batch_keys=2, max_pending_queries=2)
    ) as kvcr:
        g4 = kvcr._core._g4
        gate, run = threading.Event(), g4._run_query
        g4._run_query = lambda batch: (gate.wait(10), run(batch))[1]
        try:
            kvcr.probe(tuple(keys))
            assert [len(batch) for batch in g4._queries.values()] == [2, 2]
            assert g4._events["query_capacity"] == 2
            refused = BlockKey(b"over-capacity")
            handle = kvcr.probe((refused,))
            [(completed, results)] = kvcr.poll_completed()
            assert completed == handle
            assert results[refused].status is OpEntryStatus.UNAVAILABLE
        finally:
            gate.set()


def test_query_reports_a_short_file_as_a_miss(tmp_path) -> None:
    key = BlockKey(b"short")
    _put_file(tmp_path, key, b"s" * 4)
    # The path names the full block size, so a shorter file is incomplete.
    path = _block_id(key, _SIZE).file_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"s" * 4)
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination)) as kvcr:
        _probe_done(kvcr, (key,))
        assert kvcr.query((key,)) == [(QueryStatus.MISS, None)]
        assert kvcr._core._g4._available[key][0] is False


def _record_g4_events(monkeypatch, g4) -> Counter[str]:
    """Count every G4 event as it is raised, before poll_main flushes it."""
    events: Counter[str] = Counter()
    original = g4._event

    def recording(reason: str, count: int = 1) -> None:
        events[reason] += count
        original(reason, count)

    monkeypatch.setattr(g4, "_event", recording)
    return events


def _hold_query_checks(monkeypatch, g4) -> threading.Event:
    """Hold every presence check until the returned event is set."""
    gate = threading.Event()
    run = g4._run_query

    def held(batch: list[BlockKey]):
        assert gate.wait(10)
        return run(batch)

    monkeypatch.setattr(g4, "_run_query", held)
    return gate


def test_query_counts_an_expired_answer_when_it_is_checked_again(
    tmp_path, monkeypatch
) -> None:
    key = BlockKey(b"aging")
    _put_file(tmp_path, key, b"a" * _SIZE)
    # Every answer is past its TTL as soon as it is stored.
    monkeypatch.setattr(unmanaged_storage, "_QUERY_TTL_SECONDS", 0.0)
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination, telemetry=True)) as kvcr:
        g4 = kvcr._core._g4
        events = _record_g4_events(monkeypatch, g4)
        for expired in (0, 1):
            stored = g4._available.get(key)
            kvcr.probe((key,))
            _poll_until(kvcr, lambda _: g4._available.get(key) is not stored)
            assert events["query_answer_expired"] == expired


def test_query_counts_answers_evicted_from_the_cache(tmp_path, monkeypatch) -> None:
    keys = tuple(BlockKey(f"k{index}".encode()) for index in range(3))
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(
        _reader_runner(tmp_path, destination, telemetry=True, max_cached_keys=2)
    ) as kvcr:
        g4 = kvcr._core._g4
        events = _record_g4_events(monkeypatch, g4)
        kvcr.probe(keys)
        _poll_until(kvcr, lambda _: not g4._query_started)
        assert events["query_key_evicted"] == 1
        assert list(g4._available) == list(keys[1:])


def _slow_check_lines(caplog) -> list[tuple[str, float]]:
    """The slow-check warnings as (fields without the age, age in seconds)."""
    lines = []
    for record in caplog.records:
        match = re.fullmatch(
            r"G4 presence check pending: (key_sha256=\w+) "
            r"age_seconds=([\d.]+) (request_id=\S+ slow_keys=\d+)",
            record.getMessage(),
        )
        if match:
            lines.append((f"{match[1]} {match[3]}", float(match[2])))
    return lines


def test_query_logs_a_slow_check_once_per_interval(
    tmp_path, monkeypatch, caplog
) -> None:
    key = BlockKey(b"slow")
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination, telemetry=True)) as kvcr:
        g4 = kvcr._core._g4
        gate = _hold_query_checks(monkeypatch, g4)
        try:
            kvcr.probe((key,), request_id="req-1")
            # Backdate the check instead of waiting out the 5 s threshold.
            g4._query_started[key] -= 6
            with caplog.at_level(logging.WARNING, logger=unmanaged_storage.__name__):
                kvcr.probe((key,), request_id="req-2")
                kvcr.probe((key,), request_id="req-3")
                g4._slow_query_logged_at -= 6
                kvcr.probe((key,), request_id="req-4")
        finally:
            gate.set()
    lines = _slow_check_lines(caplog)
    digest = hashlib.sha256(key).hexdigest()
    assert [fields for fields, _ in lines] == [
        f"key_sha256={digest} request_id={request} slow_keys=1"
        for request in ("req-2", "req-4")
    ]
    assert all(6 <= age < 16 for _, age in lines)


def test_query_logs_a_slow_check_while_the_breaker_is_open(
    tmp_path, monkeypatch, caplog
) -> None:
    key = BlockKey(b"hung")
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination, telemetry=True)) as kvcr:
        g4 = kvcr._core._g4
        gate = _hold_query_checks(monkeypatch, g4)
        try:
            kvcr.probe((key,))
            g4._query_started[key] -= 6
            # A hung storage call holds the breaker open.
            monkeypatch.setattr(g4._breaker, "state", lambda now: "open")
            with caplog.at_level(logging.WARNING, logger=unmanaged_storage.__name__):
                kvcr.probe((key,), request_id="req-1")
        finally:
            gate.set()
    digest = hashlib.sha256(key).hexdigest()
    assert [fields for fields, _ in _slow_check_lines(caplog)] == [
        f"key_sha256={digest} request_id=req-1 slow_keys=1"
    ]


def test_query_telemetry_off_counts_and_logs_nothing(
    tmp_path, monkeypatch, caplog
) -> None:
    keys = tuple(BlockKey(f"k{index}".encode()) for index in range(3))
    monkeypatch.setattr(unmanaged_storage, "_QUERY_TTL_SECONDS", 0.0)
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination, max_cached_keys=2)) as kvcr:
        g4 = kvcr._core._g4
        events = _record_g4_events(monkeypatch, g4)
        with caplog.at_level(logging.WARNING, logger=unmanaged_storage.__name__):
            for _ in range(2):
                kvcr.probe(keys)
                _poll_until(kvcr, lambda _: not g4._query_started)
            gate = _hold_query_checks(monkeypatch, g4)
            try:
                kvcr.probe(keys[:1])
                g4._query_started[keys[0]] -= 6
                kvcr.probe(keys[:1], request_id="req-1")
            finally:
                gate.set()
    assert events["check_missing"] == 6
    assert events["query_answer_expired"] == events["query_key_evicted"] == 0
    assert _slow_check_lines(caplog) == []


def test_g4_ignores_keys_it_cannot_name(tmp_path) -> None:
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination)) as kvcr:
        g4 = kvcr._core._g4
        assert g4.accepts(BlockKey(b"ok"))
        assert not g4.accepts(BlockKey(b""))
        assert not g4.accepts(BlockKey(b"k" * 257))
        assert kvcr.query((BlockKey(b""),)) == [(QueryStatus.MISS, None)]


def test_file_delivery_reads_straight_into_framework_memory(tmp_path) -> None:
    key = BlockKey(b"framework-delivery")
    _put_file(tmp_path, key, b"direct-payload!!")
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination)) as kvcr:
        assert kvcr._core._local_dram is None
        handle = kvcr.deliver({key: [_mem_descriptor(0)]})
        assert _complete(kvcr, handle)[key].success
        assert destination.raw == b"direct-payload!!"
        assert key in kvcr._core._g4._persisted
        # A missing block fails only that entry.
        gone = BlockKey(b"gone")
        handle = kvcr.deliver({gone: [_mem_descriptor(0)]})
        assert not _complete(kvcr, handle)[gone].success
    assert kvcr._core._g4.is_quiescent()


def test_failed_read_answers_miss_until_the_ttl_ends(tmp_path, monkeypatch) -> None:
    key = BlockKey(b"vanishing")
    path = _put_file(tmp_path, key, b"v" * _SIZE)
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination)) as kvcr:
        _probe_done(kvcr, (key,))
        assert kvcr.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)]
        path.unlink()
        handle = kvcr.deliver({key: [_mem_descriptor(0)]})
        assert not _complete(kvcr, handle)[key].success
        # Inside the TTL the framework recomputes instead of retrying storage.
        assert kvcr.query((key,)) == [(QueryStatus.MISS, None)]
        assert key not in kvcr._core._g4._persisted


def test_own_writes_skip_the_presence_check(tmp_path) -> None:
    key = BlockKey(b"mine")
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination)) as kvcr:
        g4 = kvcr._core._g4
        # Query reads the cache only, so it starts no check.
        assert kvcr.query((key,)) == [(QueryStatus.MISS, None)]
        assert not g4._query_started
        g4._remember_written(key, _SIZE)
        g4._available.clear()
        assert kvcr.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)]
        assert not g4._query_started


def test_spilled_block_is_fetched_by_a_new_process(tmp_path) -> None:
    key, filler = BlockKey(b"spill"), BlockKey(b"filler")
    payload = hashlib.shake_256(key).digest(_SIZE)
    framework = ctypes.create_string_buffer(payload + b"\xa5" * _SIZE, 2 * _SIZE)
    source_pool = ctypes.create_string_buffer(_SIZE)
    target_pool = ctypes.create_string_buffer(_SIZE)
    output = ctypes.create_string_buffer(_SIZE)
    events = []

    def complete(runner, handle):
        result = dict(
            _poll_until(runner, lambda done: handle in dict(done), timeout=30)
        )[handle]
        assert all(item.success for item in result.values())
        return result

    def new_runner(pool, region, count):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        name = f"g4-roundtrip-{uuid.uuid4().hex[:8]}"
        runner = KVCR(
            KVCRConfig(
                name,
                [("", _SIZE)],
                nixl_listen_port=port,
                operation_timeout_ms=30000,
                abandon_timeout_ms=60000,
            ),
            KVCRBindings(inventory_sink=events.append, key_adapter=_PrefixAdapter()),
            KVCRBackendConfigs(
                framework_regions=[
                    RegionDescriptor(
                        addr=ctypes.addressof(region), size=_SIZE, count=count
                    )
                ],
                local_dram=LocalDramOptions([("", ctypes.addressof(pool), _SIZE)]),
                g4=G4Options(file=G4FileOptions(root=tmp_path), prefix="kvcr"),
            ),
        )
        return runner, name

    source, source_name = new_runner(source_pool, framework, 2)
    try:
        for index, block in enumerate((key, filler)):
            complete(
                source,
                source.deposit(
                    {
                        block: [
                            MemoryRef(end_point_name=source_name, element_index=index)
                        ]
                    }
                ),
            )
        # The only G2 slot spilled the first block.
        assert InventoryEvent((key,), CacheTier.G4, False) in events
    finally:
        source.close()

    target, target_name = new_runner(target_pool, output, 1)
    try:
        _probe_done(target, (key,))
        assert target.query((key,)) == [(QueryStatus.FETCHABLE, CacheTier.G4)]
        fetched = complete(target, target.fetch((key,)))
        assert target.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        complete(
            target,
            target.deliver(
                {key: [MemoryRef(end_point_name=target_name, element_index=0)]}
            ),
        )
        assert output.raw == payload
        target.release((fetched[key].release_handle,))
    finally:
        target.close()


def test_managed_delivery_stages_through_g2_when_direct_is_off(tmp_path) -> None:
    key = BlockKey(b"staged")
    _put_file(tmp_path, key, b"staged-payload!!")
    destination = ctypes.create_string_buffer(_SIZE)
    pool = ctypes.create_string_buffer(_SIZE)
    with closing(
        _reader_runner(tmp_path, destination, local=pool, direct_delivery=False)
    ) as kvcr:
        handle = kvcr.deliver({key: [_mem_descriptor(0)]})
        assert _complete(kvcr, handle)[key].success
        # The G4 read filled the G2 slot. The copy to the framework buffer is a
        # primary-agent transfer, which this test fakes.
        assert pool.raw == b"staged-payload!!"


def test_staged_delivery_preserves_per_key_result_and_deadline(tmp_path, monkeypatch):
    present, missing = BlockKey(b"present"), BlockKey(b"missing")
    _put_file(tmp_path, present, b"S" * _SIZE)
    destination = ctypes.create_string_buffer(2 * _SIZE)
    pool = ctypes.create_string_buffer(2 * _SIZE)
    with closing(
        _reader_runner(tmp_path, destination, local=pool, direct_delivery=False)
    ) as kvcr:
        core = kvcr._core
        deadline = Mock(wraps=core._operation_deadline)
        monkeypatch.setattr(core, "_operation_deadline", deadline)
        result = _complete(
            kvcr,
            kvcr.deliver(
                {
                    present: [_mem_descriptor(0)],
                    missing: [_mem_descriptor(1)],
                }
            ),
        )
        deadline.assert_called_once_with()
        assert result[present].success
        assert result[missing].status is OpEntryStatus.UNAVAILABLE
        assert result[missing].reason == Reason.NOT_RESIDENT.value


def test_read_capacity_refuses_before_any_io(tmp_path) -> None:
    key = BlockKey(b"too-big")
    _put_file(tmp_path, key, b"t" * _SIZE)
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(
        _reader_runner(tmp_path, destination, max_pending_read_bytes=_SIZE - 1)
    ) as kvcr:
        handle = kvcr.deliver({key: [_mem_descriptor(0)]})
        assert not _complete(kvcr, handle)[key].success
        assert destination.raw == b"\0" * _SIZE


def test_read_and_write_workers_share_one_agent(tmp_path, monkeypatch) -> None:
    names = []

    class NamedAgent(nixl_agent):
        def __init__(self, name, *args, **kwargs):
            names.append(name)
            super().__init__(name, *args, **kwargs)

    monkeypatch.setattr(sys.modules[__name__], "_make_storage_agent", NamedAgent)
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(
        _reader_runner(tmp_path, destination, read_workers=2, write_workers=2)
    ) as kvcr:
        g4 = kvcr._core._g4
        agent = kvcr._core._progress.nixl_agent
        assert g4._agent is agent
        assert len(g4._lanes) == len(g4._read_lanes) == 2
        assert all(
            reader._agent is agent
            for lane in g4._read_lanes
            for reader in lane.readers.values()
        )
        assert all(reader._agent is agent for reader in g4._query_readers.values())
    assert names == ["target"]


def test_close_releases_every_read_registration(tmp_path, monkeypatch) -> None:
    live = []

    class TrackingAgent(nixl_agent):
        def register_memory(self, descs, kind, **kwargs):
            registered = super().register_memory(descs, kind, **kwargs)
            live.append(registered)
            return registered

        def deregister_memory(self, registration, **kwargs):
            result = super().deregister_memory(registration, **kwargs)
            live[:] = [item for item in live if item is not registration]
            return result

    monkeypatch.setattr(sys.modules[__name__], "_make_storage_agent", TrackingAgent)
    key = BlockKey(b"tracked")
    _put_file(tmp_path, key, b"t" * _SIZE)
    destination = ctypes.create_string_buffer(_SIZE)
    kvcr = _reader_runner(tmp_path, destination)
    handle = kvcr.deliver({key: [_mem_descriptor(0)]})
    assert _complete(kvcr, handle)[key].success
    kvcr.close()
    assert live == []
    assert kvcr._core._g4.is_quiescent()


@pytest.mark.parametrize("piece_index", [0, 1])
def test_locators_name_blocks_as_the_writer_does(tmp_path, piece_index) -> None:
    key = BlockKey(b"block-hash")
    pool_name = "kv_1"
    storage_key = _piece_key(key, piece_index, pool_name)
    object_key = _block_id(key, 16).object_key()
    if piece_index:
        pool_digest = hashlib.sha256(pool_name.encode()).hexdigest()
        object_key += f".piece-{piece_index}-{pool_digest}"

    assert _storage_name("kvcr", storage_key, 16) == object_key
    file_locator = unmanaged_storage._FileLocator(tmp_path, 16, "kvcr")
    assert file_locator.location(storage_key) == str(tmp_path / object_key)
    assert (
        unmanaged_storage._ObjectLocator("kvcr", 16).location(storage_key) == object_key
    )
    memos_locator = unmanaged_storage._MemosLocator("kvcr", 16)
    assert (
        memos_locator.location(storage_key)
        == (hashlib.sha256(object_key.encode()).hexdigest()[:32])
    )


def test_query_splits_storage_errors_away_from_missing_objects() -> None:
    # Named as the writer names them, fan-out included.
    present = {_block_id(BlockKey(bytes([i])), 16).object_key() for i in range(3)}

    class ObjectAgent:
        name = "fake"

        def __init__(self):
            self.calls = []

        def query_memory(self, descs, backend, mem_type):
            self.calls.append(len(descs))
            if len(descs) > 1:
                raise nixlBackendError("batch failed")
            return [{"size": "16"} if descs[0][3] in present else None]

    agent = ObjectAgent()
    reader = unmanaged_storage._G4Reader(
        agent,
        "OBJ",
        unmanaged_storage._ObjectLocator("kvcr", 16),
        max_query_keys=4,
        max_read_batch=4,
        max_inflight_reads=1,
        operation_timeout_seconds=5,
        use_direct_io=False,
        poll_interval_seconds=0.001,
    )
    keys = [BlockKey(bytes([i])) for i in range(4)]
    found = reader.query(keys)
    assert [item.status for item in found] == [
        unmanaged_storage.G4Availability.AVAILABLE
    ] * 3 + [unmanaged_storage.G4Availability.MISSING]
    assert agent.calls == [4, 2, 1, 1, 2, 1, 1]


@pytest.mark.parametrize(
    ("info", "status", "reason"),
    [
        (None, "MISSING", "not_found"),
        ({"error": str(errno.EACCES)}, "CHECK_FAILED", "inaccessible"),
        ({"error": str(errno.ENOTDIR)}, "CHECK_FAILED", "inaccessible"),
        ({"error": str(errno.EIO)}, "CHECK_FAILED", "storage_error"),
        ({"error": "unknown"}, "CHECK_FAILED", "storage_error"),
    ],
)
def test_query_reads_the_backend_error_without_stat(
    tmp_path, info, status, reason
) -> None:
    class FileAgent:
        name = "fake"

        def query_memory(self, descs, backend, mem_type):
            return [info] * len(descs)

    reader = unmanaged_storage._G4Reader(
        FileAgent(),
        "POSIX",
        unmanaged_storage._FileLocator(tmp_path, 16, "kvcr"),
        max_query_keys=4,
        max_read_batch=4,
        max_inflight_reads=1,
        operation_timeout_seconds=5,
        use_direct_io=False,
        poll_interval_seconds=0.001,
    )
    (result,) = reader.query([BlockKey(b"a")])
    assert result.status is unmanaged_storage.G4Availability[status]
    assert result.reason == reason


def test_breaker_opens_probes_and_recovers() -> None:
    breaker = unmanaged_storage._CheckBreaker(3, 1.0, 4.0)
    assert breaker.state(0.0) == "closed"
    assert breaker.record(False, 0.0) is None
    assert breaker.record(True, 0.0) is None  # A success resets the count.
    assert [breaker.record(False, 1.0) for _ in range(3)] == [
        None,
        None,
        "breaker_opened",
    ]
    assert breaker.state(1.5) == "open"
    # An older check finishing badly while open changes nothing.
    assert breaker.record(False, 1.5) is None
    assert breaker.state(2.0) == "probe"
    breaker.begin_probe()
    assert breaker.state(100.0) == "open"  # One probe at a time.
    assert breaker.record(False, 2.0, probe=True) == "breaker_reopened"
    assert breaker.state(3.9) == "open"  # The wait doubled to 2 s.
    assert breaker.state(4.0) == "probe"
    breaker.begin_probe()
    assert breaker.record(True, 4.0, probe=True) == "breaker_closed"
    assert breaker.state(4.0) == "closed"


def test_breaker_with_zero_failures_never_opens() -> None:
    breaker = unmanaged_storage._CheckBreaker(0, 1.0, 4.0)
    assert [breaker.record(False, 0.0) for _ in range(10)] == [None] * 10
    assert breaker.state(0.0) == "closed"


def test_failing_storage_opens_the_breaker_and_skips_g4(tmp_path) -> None:
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(
        _reader_runner(
            tmp_path,
            destination,
            breaker_failures=1,
            breaker_min_backoff_seconds=60,
            breaker_max_backoff_seconds=60,
        )
    ) as kvcr:
        g4 = kvcr._core._g4
        # A root that stops being a directory makes every check fail.
        tmp_path.rmdir()
        key = BlockKey(b"unreachable")
        kvcr.probe((key,))
        _poll_until(kvcr, lambda _: g4._breaker.state(time.monotonic()) == "open")
        assert kvcr.query((key,)) == [(QueryStatus.MISS, None)]
        handle = kvcr.deliver({key: [_mem_descriptor(0)]})
        assert not _complete(kvcr, handle)[key].success


@pytest.mark.parametrize(
    "name,value",
    [
        ("max_query_keys", 0),
        ("max_read_batch", 0),
        ("max_inflight_reads", 0),
        ("read_workers", 0),
        ("max_cached_keys", 0),
        ("max_persisted_keys", 0),
        ("max_pending_queries", 0),
        ("query_batch_keys", 0),
        ("max_pending_query_keys", 0),
        ("max_pending_fills", 0),
        ("max_pending_read_bytes", 0),
        ("direct_delivery", 1),
        ("poll_interval_seconds", 0),
        ("poll_interval_seconds", float("inf")),
        ("breaker_failures", -1),
        ("breaker_min_backoff_seconds", 0),
        ("slow_query_log_seconds", 0),
        ("slow_query_log_seconds", -1),
        ("slow_query_log_seconds", True),
        ("slow_query_log_seconds", float("nan")),
        ("slow_query_log_seconds", float("inf")),
    ],
)
def test_g4_read_options_reject_invalid_values(tmp_path, name, value) -> None:
    with pytest.raises(ValueError, match=name):
        G4Options(file=G4FileOptions(root=tmp_path), **{name: value})


def test_g4_slow_query_log_accepts_a_short_interval(tmp_path) -> None:
    assert G4Options(file=G4FileOptions(root=tmp_path), slow_query_log_seconds=0.001)


def test_g4_breaker_backoff_must_not_invert(tmp_path) -> None:
    with pytest.raises(ValueError, match="must not exceed"):
        G4Options(
            file=G4FileOptions(root=tmp_path),
            breaker_min_backoff_seconds=5,
            breaker_max_backoff_seconds=1,
        )


@pytest.mark.parametrize("policy", [G4FIFOPolicy, G4LRUPolicy])
def test_g4_policy_keeps_g4_and_moves_local_dram(policy) -> None:
    decide = policy().decide_eviction
    meta = BlockMeta(
        block_key=BlockKey(b"a"),
        size_bytes=16,
        access_count=1,
        last_access=0.0,
        resident_tiers=frozenset({CacheTier.G4}),
    )
    # G4 has no capacity limit, so a block that reached it is never reclaimed.
    # Without this the base policy would DROP it and unpublish the block.
    assert decide(meta, CacheTier.G4) == (PlacementAction.KEEP, None)
    assert decide(meta, CacheTier.LOCAL_G2) == (
        PlacementAction.MOVE_TO,
        CacheTier.G4,
    )
    assert decide(meta, CacheTier.REMOTE_G2) == (PlacementAction.DROP, None)
    assert CacheTier.G4 in policy.required_tiers


@pytest.mark.parametrize(
    "was_mount,now_mount,accepted",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_g4_root_check_accepts_a_remount_but_not_a_dropped_mount(
    tmp_path, monkeypatch, was_mount, now_mount, accepted
) -> None:
    mounted = [was_mount]
    monkeypatch.setattr(
        unmanaged_storage, "_is_mount_point", lambda path, info: mounted[0]
    )
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    slot = ctypes.create_string_buffer(16)
    with closing(_reader_runner(tmp_path, framework, local=slot)) as kvcr:
        g4 = kvcr._core._g4
        assert g4._file_root_was_mount is was_mount
        identity = g4._file_identity
        g4._check_root(tmp_path)

        # A dropped mount leaves the mountpoint directory behind on another
        # device; so does a remount. Only the mount point tells them apart.
        g4._file_identity = (identity[0] + 1, identity[1])
        mounted[0] = now_mount
        if accepted:
            g4._check_root(tmp_path)
            # Later writes compare against the remounted root.
            assert g4._file_identity == identity
        else:
            with pytest.raises(OSError, match="G4 file root changed"):
                g4._check_root(tmp_path)


def test_g4_keeps_the_local_copy_when_no_spill_can_start(tmp_path) -> None:
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    slot = ctypes.create_string_buffer(16)
    with closing(_reader_runner(tmp_path, framework, local=slot)) as kvcr:
        key = BlockKey(b"a")
        assert _complete(kvcr, kvcr.deposit({key: [_mem_descriptor(0)]}))[key].success
        core = kvcr._core
        meta = core._block_meta(key, core._block_record_map[key], 16)
        core._g4._stopping.set()
        # Shutdown cannot start a spill, and dropping would lose a resident
        # block for nothing.
        assert core._g4.resolve_eviction(meta) == (PlacementAction.KEEP, None)
        assert kvcr.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]


def test_deposit_of_a_block_g4_holds_completes_without_a_copy(
    tmp_path, monkeypatch
) -> None:
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    slot = ctypes.create_string_buffer(16)
    with closing(_reader_runner(tmp_path, framework, local=slot)) as kvcr:
        key = BlockKey(b"a")
        core = kvcr._core
        events = _record_g4_events(monkeypatch, core._g4)
        core._g4._remember_persisted(key, 16)
        # A recomputed block that storage already holds is stored: the caller
        # gets its source back at once, and G2 neither copies nor spills it.
        assert _complete(kvcr, kvcr.deposit({key: [_mem_descriptor(0)]}))[key].success
        assert events["deposit_skipped_persisted"] == 1
        record = core._block_record_map.get(key)
        assert record is None or record.local_dram is None
        assert slot.raw == bytes(16)
        # A no_evict deposit needs a local claim, so it still copies.
        result = _complete(
            kvcr, kvcr.deposit({key: [_mem_descriptor(0)]}, no_evict=True)
        )[key]
        assert result.success
        assert core._block_record_map[key].local_dram is not None
        assert slot.raw == b"A" * 16
        assert events["deposit_skipped_persisted"] == 1


def test_make_block_dir_costs_one_call_when_the_tree_exists(tmp_path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    directory = root / "model" / "1" / "16" / "2b" / "aaaa"
    calls = []
    real = Path.mkdir

    def counting(self, *args, **kwargs):
        calls.append(self)
        return real(self, *args, **kwargs)

    # A missing tree is walked down from the probed root.
    assert unmanaged_storage._make_block_dir(root, directory)
    assert directory.is_dir()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "mkdir", counting)
        # The common case is one mkdir that finds the leaf already there.
        assert not unmanaged_storage._make_block_dir(root, directory)
        assert calls == [directory]


def test_block_dir_cache_skips_mkdir_after_the_first_write(tmp_path) -> None:
    """The per-write mkdir is a round trip on network storage; pay it once."""
    root = tmp_path / "root"
    root.mkdir()
    directory = root / "model" / "1" / "16" / "2b" / "aaaa"
    cache = unmanaged_storage._BlockDirCache()
    calls = []
    real = Path.mkdir

    def counting(self, *args, **kwargs):
        calls.append(self)
        return real(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "mkdir", counting)
        # The first write creates the tree and says so, so the caller rechecks
        # the root.
        assert cache.ensure(root, directory)
        created = len(calls)
        assert created
        # Every later write to the same directory makes no call at all.
        for _ in range(3):
            assert not cache.ensure(root, directory)
        assert len(calls) == created
    assert directory.is_dir()

    # A root that was remounted no longer holds them, so the cache is dropped.
    cache.forget()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "mkdir", counting)
        assert not cache.ensure(root, directory)
        assert calls[-1] == directory


def test_block_dir_cache_starts_again_past_its_limit(tmp_path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    cache = unmanaged_storage._BlockDirCache(limit=2)
    first = root / "a"
    assert cache.ensure(root, first)
    assert cache.ensure(root, root / "b")
    # The third entry clears the set, so the first directory is unknown again
    # and costs one more mkdir - which finds it, and creates nothing.
    assert cache.ensure(root, root / "c")
    assert not cache.ensure(root, first)


def test_make_block_dir_never_creates_a_missing_root(tmp_path) -> None:
    root = tmp_path / "gone"
    directory = root / "model" / "1"
    with pytest.raises(FileNotFoundError):
        unmanaged_storage._make_block_dir(root, directory)
    assert not root.exists()


@pytest.mark.parametrize("spill_ahead,started", [(1, 1), (2, 2), (8, 2)])
def test_full_pool_starts_a_bounded_window_of_spills(
    tmp_path, monkeypatch, spill_ahead, started
) -> None:
    held = threading.Event()
    original = unmanaged_storage._G4._write_batch

    def blocking(self, agent, batch):
        assert held.wait(5)
        return original(self, agent, batch)

    monkeypatch.setattr(unmanaged_storage._G4, "_write_batch", blocking)
    framework = ctypes.create_string_buffer(
        b"".join(bytes([value]) * 16 for value in b"ABCDEFGHI"), 9 * 16
    )
    local = ctypes.create_string_buffer(8 * 16)
    primary = FakeNixlAgent()
    primary.state = "DONE"
    with closing(
        _new_kvcr(
            primary,
            FakePrimaryPinning(),
            FakeBytesControl(),
            framework_regions=[_buffer_region(framework, 16)],
            local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
            g4=G4Options(
                file=G4FileOptions(root=tmp_path),
                max_inflight_writes=8,
                spill_ahead_blocks=spill_ahead,
            ),
        )
    ) as kvcr:
        keys = tuple(BlockKey(bytes([i])) for i in range(9))
        filled = kvcr.deposit(
            {key: [_mem_descriptor(i)] for i, key in enumerate(keys[:8])}
        )
        assert all(result.success for result in _complete(kvcr, filled).values())
        g4 = kvcr._core._g4
        pools = kvcr._core._local_dram._pools
        assert not g4._pending

        # One free slot is needed, but the window spills ahead of the waiter,
        # capped by spill_ahead_blocks and by a quarter of the eight-slot pool.
        handle = kvcr.deposit({keys[8]: [_mem_descriptor(8)]})
        assert len(g4._pending) == started
        assert len(pools._capacity_evictions) == started

        held.set()
        assert _complete(kvcr, handle)[keys[8]].success
        # The waiter must not stay blocked on slots the landed spills freed.
        assert not pools._capacity_evictions


def test_g4_does_not_rewrite_a_block_storage_already_holds(tmp_path) -> None:
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    slot = ctypes.create_string_buffer(16)
    with closing(_reader_runner(tmp_path, framework, local=slot)) as kvcr:
        key = BlockKey(b"a")
        assert _complete(kvcr, kvcr.deposit({key: [_mem_descriptor(0)]}))[key].success
        core = kvcr._core
        g4 = core._g4
        meta = core._block_meta(key, core._block_record_map[key], 16)

        # A block read back from G4 into G2 is evicted again later. The spill
        # already happened, so the second eviction must not repeat it.
        g4._remember_persisted(key, 16)
        assert g4.resolve_eviction(meta) == (PlacementAction.DROP, None)
        assert not g4._queued
        assert key not in g4._pending


def _g4_event_count(kvcr, reason: str) -> int:
    """Sum one flushed G4 event counter.

    poll_main flushes G4's counters before the backends that raise them run, so
    an event raised this cycle only reaches the sink on the next one.
    """
    for _ in range(20):
        total = sum(
            record[2]
            for record in kvcr._core._stats.records
            if record[:2] == ("counter", "kvcr_g4_events") and record[3] == (reason,)
        )
        if total:
            return total
        list(kvcr.poll_completed())
    return 0


def _durations(kvcr, scope: str) -> list[tuple[float, str]]:
    """Duration observations already recorded for one scope."""
    return [
        (record[2], record[3][1])
        for record in kvcr._core._stats.records
        if record[:2] == ("histogram", "kvcr_duration_seconds")
        and record[3][0] == scope
    ]


def _g4_durations(kvcr, scope: str) -> list[tuple[float, str]]:
    """Flushed G4 duration observations for one scope, newest poll included."""
    for _ in range(20):
        found = _durations(kvcr, scope)
        if found:
            return found
        list(kvcr.poll_completed())
    return []


def test_g4_counts_a_write_that_expired_before_reaching_storage(tmp_path) -> None:
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    slot = ctypes.create_string_buffer(16)
    with closing(_reader_runner(tmp_path, framework, local=slot)) as kvcr:
        g4 = kvcr._core._g4
        source = _MemDescriptor("DRAM", ctypes.addressof(slot), 16, 0)
        stale = _Write(BlockKey(b"late"), source, time.monotonic() - 1, None)
        assert g4._write_batch(g4._agent, (stale,)) == set()
        assert g4._events["write_queue_expired"] == 1
        assert not _block_id(BlockKey(b"late"), 16).file_path(tmp_path).exists()


def test_g4_counts_a_spill_it_refused_to_stage(tmp_path, monkeypatch) -> None:
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    slot = ctypes.create_string_buffer(16)
    with closing(_reader_runner(tmp_path, framework, local=slot)) as kvcr:
        g4 = kvcr._core._g4
        monkeypatch.setattr(
            unmanaged_storage,
            "_make_block_dir",
            Mock(side_effect=OSError("no room for a directory")),
        )
        source = _MemDescriptor("DRAM", ctypes.addressof(slot), 16, 0)
        item = _Write(BlockKey(b"a"), source, time.monotonic() + 60, None)
        # Refused here, so no transfer is posted and nothing is published.
        assert g4._write_batch(g4._agent, (item,)) == set()
        assert g4._events["write_rejected"] == 1
        assert g4._events["write_queue_expired"] == 0


@pytest.mark.parametrize("succeeds", [True, False])
def test_g4_counts_a_failed_spill_and_reports_write_depth(tmp_path, succeeds) -> None:
    released = threading.Event()

    def finish(handle):
        if not released.is_set():
            return "PROC"
        if not succeeds:
            return "ERR"
        for name, payload in handle:
            Path(name.partition(":")[2]).write_bytes(payload)
        return "DONE"

    def create(name, config):
        return _WriteAgent(
            name, on_write=lambda handle: None, finish=finish, plugin="POSIX"
        )

    framework = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    local = ctypes.create_string_buffer(16)
    primary = FakeNixlAgent()
    primary.state = "DONE"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys.modules[__name__], "_make_storage_agent", create)
        with closing(
            _new_kvcr(
                primary,
                FakePrimaryPinning(),
                FakeBytesControl(),
                config=KVCRConfig(
                    nixl_agent_name="target",
                    pool_layouts=[("", 16)],
                    enable_telemetry=True,
                ),
                framework_regions=[_buffer_region(framework, 16)],
                local_dram=LocalDramOptions(
                    [("", ctypes.addressof(local), len(local))]
                ),
                g4=G4Options(file=G4FileOptions(root=tmp_path)),
            )
        ) as kvcr:
            first, second = BlockKey(b"old"), BlockKey(b"new")
            assert _complete(kvcr, kvcr.deposit({first: [_mem_descriptor(0)]}))[
                first
            ].success
            g4 = kvcr._core._g4
            handle = kvcr.deposit({second: [_mem_descriptor(1)]})

            # The spill is posted and waiting on the backend.
            _poll_until(kvcr, lambda _: bool(g4._pending))
            state = g4.telemetry_state()
            assert state["g4_pending_stores"] == 1
            assert state["g4_queued_writes"] + state["g4_inflight_writes"] == 1

            released.set()
            assert _complete(kvcr, handle)[second].success
            # A spill that ends without publishing is counted, and either way
            # the write depth drains back to zero. poll_main flushes the event
            # into the stats sink, so read the count from there.
            assert _g4_event_count(kvcr, "write_failed") == (0 if succeeds else 1)
            assert _block_id(first, 16).file_path(tmp_path).exists() is succeeds
            state = g4.telemetry_state()
            assert state["g4_pending_stores"] == 0
            assert state["g4_queued_writes"] == 0
            assert state["g4_inflight_writes"] == 0


def test_g4_counts_a_deposit_that_expired_waiting_for_a_g2_slot(tmp_path) -> None:
    held = threading.Event()
    original = unmanaged_storage._G4._write_batch

    def blocking(self, agent, batch):
        assert held.wait(5)
        return original(self, agent, batch)

    framework = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    local = ctypes.create_string_buffer(16)
    primary = FakeNixlAgent()
    primary.state = "DONE"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(unmanaged_storage._G4, "_write_batch", blocking)
        with closing(
            _new_kvcr(
                primary,
                FakePrimaryPinning(),
                FakeBytesControl(),
                config=KVCRConfig(
                    nixl_agent_name="target",
                    pool_layouts=[("", 16)],
                    enable_telemetry=True,
                    operation_timeout_ms=50,
                ),
                framework_regions=[_buffer_region(framework, 16)],
                local_dram=LocalDramOptions(
                    [("", ctypes.addressof(local), len(local))]
                ),
                g4=G4Options(file=G4FileOptions(root=tmp_path)),
            )
        ) as kvcr:
            first, second = BlockKey(b"old"), BlockKey(b"new")
            assert _complete(kvcr, kvcr.deposit({first: [_mem_descriptor(0)]}))[
                first
            ].success

            # The only slot is pinned by a spill that cannot land, so the
            # deposit queued behind it runs out its deadline and is dropped.
            handle = kvcr.deposit({second: [_mem_descriptor(1)]})
            try:
                assert not _complete(kvcr, handle)[second].success
                assert kvcr._core._g4._events["deposit_capacity_expired"] == 1
                # The next poll flushes it to the telemetry sink.
                list(kvcr.poll_completed())
                assert _g4_event_count(kvcr, "deposit_capacity_expired") == 1
            finally:
                held.set()


@pytest.mark.parametrize("succeeds", [True, False])
def test_g4_times_the_wait_for_a_lane_apart_from_the_write(tmp_path, succeeds) -> None:
    released = threading.Event()

    def finish(handle):
        if not released.is_set():
            return "PROC"
        if not succeeds:
            return "ERR"
        for name, payload in handle:
            Path(name.partition(":")[2]).write_bytes(payload)
        return "DONE"

    def create(name, config):
        return _WriteAgent(
            name, on_write=lambda handle: None, finish=finish, plugin="POSIX"
        )

    framework = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    local = ctypes.create_string_buffer(16)
    primary = FakeNixlAgent()
    primary.state = "DONE"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys.modules[__name__], "_make_storage_agent", create)
        with closing(
            _new_kvcr(
                primary,
                FakePrimaryPinning(),
                FakeBytesControl(),
                config=KVCRConfig(
                    nixl_agent_name="target",
                    pool_layouts=[("", 16)],
                    enable_telemetry=True,
                ),
                framework_regions=[_buffer_region(framework, 16)],
                local_dram=LocalDramOptions(
                    [("", ctypes.addressof(local), len(local))]
                ),
                g4=G4Options(file=G4FileOptions(root=tmp_path)),
            )
        ) as kvcr:
            first, second = BlockKey(b"old"), BlockKey(b"new")
            assert _complete(kvcr, kvcr.deposit({first: [_mem_descriptor(0)]}))[
                first
            ].success
            handle = kvcr.deposit({second: [_mem_descriptor(1)]})
            released.set()
            assert _complete(kvcr, handle)[second].success

            # The wait for a free lane is recorded when the spill is dispatched,
            # so it lands whether or not the write itself succeeds.
            [(queued, queued_result)] = _g4_durations(kvcr, "g4_spill_queue")
            assert queued >= 0
            assert queued_result == "started"

            # The write is timed on its own and carries its outcome.
            [(elapsed, result)] = _g4_durations(kvcr, "g4_write")
            assert elapsed >= 0
            assert result == ("success" if succeeds else "failed")


_WRITE_PHASE_SCOPES = (
    "g4_write_open",
    "g4_write_post",
    "g4_write_wait",
    "g4_write_release",
    "g4_write_publish",
)


def _telemetry_kvcr(primary, framework, local, tmp_path):
    """Return a telemetry-enabled runner with one G2 slot that spills to G4."""
    return _new_kvcr(
        primary,
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", 16)],
            enable_telemetry=True,
        ),
        framework_regions=[_buffer_region(framework, 16)],
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        g4=G4Options(file=G4FileOptions(root=tmp_path)),
    )


@pytest.mark.parametrize("succeeds", [True, False])
def test_g4_splits_a_spill_write_into_timed_phases(tmp_path, succeeds) -> None:
    def finish(handle):
        if not succeeds:
            return "ERR"
        for name, payload in handle:
            Path(name.partition(":")[2]).write_bytes(payload)
        return "DONE"

    def create(name, config):
        return _WriteAgent(
            name, on_write=lambda handle: None, finish=finish, plugin="POSIX"
        )

    framework = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    local = ctypes.create_string_buffer(16)
    primary = FakeNixlAgent()
    primary.state = "DONE"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys.modules[__name__], "_make_storage_agent", create)
        with closing(_telemetry_kvcr(primary, framework, local, tmp_path)) as kvcr:
            first, second = BlockKey(b"old"), BlockKey(b"new")
            assert _complete(kvcr, kvcr.deposit({first: [_mem_descriptor(0)]}))[
                first
            ].success
            assert _complete(kvcr, kvcr.deposit({second: [_mem_descriptor(1)]}))[
                second
            ].success
            outcome = "success" if succeeds else "failed"
            [(write, _)] = _g4_durations(kvcr, "g4_write")
            # Each phase is timed once per batch, carries the batch outcome,
            # and the phases fit inside the batch write.
            phases = 0.0
            for scope in _WRITE_PHASE_SCOPES:
                [(elapsed, result)] = _g4_durations(kvcr, scope)
                assert elapsed >= 0
                assert result == outcome
                phases += elapsed
            assert phases <= write
            # One hand-off per spilled block.
            assert [r for _, r in _g4_durations(kvcr, "g4_spill_handoff")] == [outcome]
            assert not kvcr._core._g4._store_resolved_at


def test_g4_failed_registration_times_no_write_phases(tmp_path) -> None:
    refuse = threading.Event()

    class RefusingAgent(_WriteAgent):
        def register_memory(self, descs, kind=None, **kwargs):
            if kind == "FILE" and refuse.is_set():
                return None
            return super().register_memory(descs, kind, **kwargs)

    def create(name, config):
        return RefusingAgent(
            name, on_write=lambda handle: None, finish=lambda h: "DONE", plugin="POSIX"
        )

    framework = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    local = ctypes.create_string_buffer(16)
    primary = FakeNixlAgent()
    primary.state = "DONE"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys.modules[__name__], "_make_storage_agent", create)
        with closing(_telemetry_kvcr(primary, framework, local, tmp_path)) as kvcr:
            refuse.set()
            first, second = BlockKey(b"old"), BlockKey(b"new")
            assert _complete(kvcr, kvcr.deposit({first: [_mem_descriptor(0)]}))[
                first
            ].success
            assert _complete(kvcr, kvcr.deposit({second: [_mem_descriptor(1)]}))[
                second
            ].success
            # The batch is timed as failed, but no phase ran, so none is timed.
            assert [r for _, r in _g4_durations(kvcr, "g4_write")] == ["failed"]
            for scope in _WRITE_PHASE_SCOPES:
                assert _g4_durations(kvcr, scope) == []
            assert not list(tmp_path.rglob(".*"))


def test_write_phases_skip_phases_that_did_not_run() -> None:
    # Finishing a transfer raised: no wait or release phase, the others stay.
    marks = {"started": 1.0, "placed": 2.0, "submitted": 3.0, "released": 5.0}
    assert unmanaged_storage._write_phases(marks) == [
        ("g4_write_open", 1.0, 2.0),
        ("g4_write_post", 2.0, 3.0),
    ]
    assert unmanaged_storage._write_phases({}) == []


def test_g4_times_each_write_phase_once_across_both_targets(monkeypatch) -> None:
    def create(name, config):
        return _Agent(name, config, plugins=["OBJ", "DOCA_MEMOS"])

    def write_target(
        self, agent, batch, backend, prefix, memory_type, *, memos=False, phases=None
    ):
        phases["g4_write_wait"] += 1.0
        return set() if memos else {item.key for item in batch}

    monkeypatch.setattr(sys.modules[__name__], "_make_storage_agent", create)
    monkeypatch.setattr(_G4, "_write_target", write_target)
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    with closing(
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            config=KVCRConfig(
                nixl_agent_name="target",
                pool_layouts=[("", 16)],
                enable_telemetry=True,
            ),
            framework_regions=[_buffer_region(framework, 16)],
            g4=G4Options(
                obj=_s3_options(),
                memos=G4DocaMemosOptions(device_name="/dev/nvme0n1", prefix="kvcr"),
            ),
        )
    ) as kvcr:
        key = BlockKey(b"key")
        assert not _complete(kvcr, kvcr.deposit({key: [_mem_descriptor()]}))[
            key
        ].success
        # One sample summed over OBJ and MEMOS, with the batch outcome.
        assert _g4_durations(kvcr, "g4_write_wait") == [(2.0, "failed")]


@pytest.mark.parametrize("head_fails", [False, True])
def test_g4_times_each_write_phase_once_for_a_block_of_two_slots(
    tmp_path, monkeypatch, head_fails
) -> None:
    calls = []
    original = _G4._write_target

    def write_target(self, agent, batch, *args, **kwargs):
        calls.append(len(batch))
        if head_fails and len(calls) == 2:
            return set()
        return original(self, agent, batch, *args, **kwargs)

    monkeypatch.setattr(_G4, "_write_target", write_target)
    key = BlockKey(b"two-slot-block")
    filler = BlockKey(b"two-slot-filler")
    layout = [label for label, _size in _SLOTS]
    buffers = {
        label: ctypes.create_string_buffer(b"\x5a" * 2 * size, 2 * size)
        for label, size in _SLOTS
    }
    runner, name, _g2 = _pools_runner(tmp_path, buffers, pools=_SLOTS)
    with closing(runner):
        for block, index in ((key, 0), (filler, 1)):
            refs = [
                MemoryRef(end_point_name=name, label=label, element_index=index)
                for label in layout
            ]
            handle = runner.deposit({block: refs}, expected_layout=layout)
            _poll_until(runner, lambda done: handle in dict(done), timeout=30)
        assert calls == [1, 1]
        # The tail slot and slot 0 are written in turn, but timed as one batch.
        outcome = "failed" if head_fails else "success"
        for scope in _WRITE_PHASE_SCOPES:
            assert [r for _, r in _g4_durations(runner, scope)] == [outcome], scope


def test_g4_write_phases_count_an_expired_spill_like_g4_write(
    tmp_path, monkeypatch
) -> None:
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    slot = ctypes.create_string_buffer(16)
    with closing(_reader_runner(tmp_path, framework, local=slot)) as kvcr:
        g4 = kvcr._core._g4
        source = _MemDescriptor("DRAM", ctypes.addressof(slot), 16, 0)
        stale = _Write(BlockKey(b"late"), source, time.monotonic() - 1, 1.0)
        fresh = _Write(BlockKey(b"fresh"), source, time.monotonic() + 60, 1.0)

        def write_pieces(agent, live, phases):
            phases["g4_write_wait"] += 1.0
            return {item.key for item in live}

        monkeypatch.setattr(g4, "_write_pieces", write_pieces)
        assert g4._write_batch(g4._agent, (stale, fresh)) == {fresh.key}
        # One of the two spills landed, so the phase is partial, as g4_write is.
        assert [
            (scope, result) for scope, _, result in g4._timings if scope != "g4_check"
        ] == [("g4_write_wait", "partial")]


@pytest.mark.parametrize("started", [1.0, None])
def test_g4_stamps_the_spill_handoff_only_with_telemetry(started) -> None:
    g4 = object.__new__(_G4)
    g4._telemetry_lock = threading.Lock()
    g4._store_resolved_at = {}
    g4._write_batch = lambda agent, batch: set()
    item = SimpleNamespace(key=BlockKey(b"key"), started=started)
    assert g4._write_batch_stamped(object(), (item,)) == set()
    assert set(g4._store_resolved_at) == (set() if started is None else {item.key})


_DEPOSIT_SCOPES = (
    "local_fill",
    "local_fill_wait",
    "local_fill_copy",
    "local_fill_handoff",
)


def _deposit_durations(kvcr) -> dict[str, list[tuple[float, str]]]:
    """Duration observations for each deposit scope, by scope."""
    return {scope: _durations(kvcr, scope) for scope in _DEPOSIT_SCOPES}


def test_deposit_copy_is_timed_in_and_after_the_copy(tmp_path) -> None:
    framework = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    local = ctypes.create_string_buffer(16)
    primary = FakeNixlAgent()
    primary.state = "PROC"
    hold = 0.05
    with closing(_telemetry_kvcr(primary, framework, local, tmp_path)) as kvcr:
        key = BlockKey(b"key")
        handle = kvcr.deposit({key: [_mem_descriptor(0)]})
        completed = kvcr._core._progress._completed
        try:
            _wait_until(lambda: bool(primary.transfers))
            time.sleep(hold)
        finally:
            primary.state = "DONE"
        _wait_until(lambda: completed.qsize() > 0)
        # Done but not yet collected: the main loop has not polled.
        time.sleep(hold)
        assert _complete(kvcr, handle)[key].success

        durations = _deposit_durations(kvcr)
        # One sample per scope, all with the copy's outcome.
        for scope in _DEPOSIT_SCOPES:
            assert [r for _, r in durations[scope]] == ["success"], scope
        [(fill, _)] = durations["local_fill"]
        [(wait, _)] = durations["local_fill_wait"]
        [(copy, _)] = durations["local_fill_copy"]
        [(handoff, _)] = durations["local_fill_handoff"]
        assert copy >= hold
        assert handoff >= hold
        assert 0 <= wait < copy
        # Copy and hand-off split local_fill, short of the clock read after them.
        assert copy + handoff <= fill + 1e-9


def test_deposit_that_waited_for_a_g2_slot_times_the_wait(tmp_path) -> None:
    held = threading.Event()
    original = unmanaged_storage._G4._write_batch

    def blocking(self, agent, batch):
        assert held.wait(5)
        return original(self, agent, batch)

    framework = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    local = ctypes.create_string_buffer(16)
    primary = FakeNixlAgent()
    primary.state = "DONE"
    hold = 0.1
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(unmanaged_storage._G4, "_write_batch", blocking)
        with closing(_telemetry_kvcr(primary, framework, local, tmp_path)) as kvcr:
            first, second = BlockKey(b"old"), BlockKey(b"new")
            assert _complete(kvcr, kvcr.deposit({first: [_mem_descriptor(0)]}))[
                first
            ].success
            # The only slot stays taken until its spill to G4 lands.
            handle = kvcr.deposit({second: [_mem_descriptor(1)]})
            try:
                assert kvcr._core._local_dram._capacity_waiters
                time.sleep(hold)
            finally:
                held.set()
            assert _complete(kvcr, handle)[second].success

            durations = _deposit_durations(kvcr)
            # One sample of each per copied deposit, in the same order.
            for scope in _DEPOSIT_SCOPES:
                assert [r for _, r in durations[scope]] == ["success"] * 2, scope
            [(no_wait, _), (waited, _)] = durations["local_fill_wait"]
            assert no_wait < hold <= waited
            # Copy and hand-off still split local_fill for both copies.
            for (fill, _), (copy, _), (handoff, _) in zip(
                durations["local_fill"],
                durations["local_fill_copy"],
                durations["local_fill_handoff"],
            ):
                assert copy + handoff <= fill + 1e-9


def test_deposit_phase_timers_are_off_without_telemetry(tmp_path) -> None:
    framework = ctypes.create_string_buffer(b"A" * 16, 16)
    local = ctypes.create_string_buffer(16)
    primary = FakeNixlAgent()
    primary.state = "DONE"
    with closing(
        _new_kvcr(
            primary,
            FakePrimaryPinning(),
            FakeBytesControl(),
            config=KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 16)]),
            framework_regions=[_buffer_region(framework, 16)],
            local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        )
    ) as kvcr:
        key = BlockKey(b"key")
        copies = []
        original = kvcr._core._local_dram._finish_copy

        def finish(copy):
            copies.append(copy)
            return original(copy)

        kvcr._core._local_dram._finish_copy = finish
        assert _complete(kvcr, kvcr.deposit({key: [_mem_descriptor(0)]}))[key].success
        [copy] = copies
        assert copy.requested_at is copy.started_at is copy.transfer_done_at is None


_READ_PHASE_SCOPES = (
    "g4_read_check",
    "g4_read_open",
    "g4_read_post",
    "g4_read_wait",
    "g4_read_release",
)


def _read_phases(kvcr) -> dict[str, list[tuple[float, str]]]:
    """Duration observations of each read phase that recorded one, by scope."""
    found = {scope: _durations(kvcr, scope) for scope in _READ_PHASE_SCOPES}
    return {scope: samples for scope, samples in found.items() if samples}


def _deliver_one(kvcr, key):
    """Deliver ``key`` into framework slot 0 and return whether it loaded."""
    return _complete(kvcr, kvcr.deliver({key: [_mem_descriptor(0)]}))[key].success


@pytest.mark.parametrize("direct", [True, False])
def test_g4_splits_a_read_into_timed_phases_and_a_handoff(tmp_path, direct) -> None:
    key = BlockKey(b"phased")
    _put_file(tmp_path, key, b"p" * _SIZE)
    destination = ctypes.create_string_buffer(_SIZE)
    # Without direct delivery the read fills a G2 slot first.
    pool = None if direct else ctypes.create_string_buffer(_SIZE)
    hold = 0.05
    with closing(
        _reader_runner(
            tmp_path, destination, local=pool, direct_delivery=direct, telemetry=True
        )
    ) as kvcr:
        g4 = kvcr._core._g4
        handle = kvcr.deliver({key: [_mem_descriptor(0)]})
        [fill] = g4._fills + [fill for fill, _op in g4._deliveries]
        _wait_until(fill.future.done)
        # Done on the lane but not yet handled: the main loop has not polled.
        time.sleep(hold)
        assert _complete(kvcr, handle)[key].success
        [(read, read_result)] = _g4_durations(kvcr, "g4_read")
        assert read_result == "success"
        phases = _read_phases(kvcr)
        # One sample per phase per load job, with the job's result.
        assert set(phases) == set(_READ_PHASE_SCOPES)
        for scope, samples in phases.items():
            [(elapsed, result)] = samples
            assert elapsed >= 0, scope
            assert result == "success", scope
        # The phases are the lane's own time, so they fit inside g4_read.
        assert sum(elapsed for [(elapsed, _)] in phases.values()) <= read
        [(handoff, handoff_result)] = _durations(kvcr, "g4_read_handoff")
        assert handoff >= hold
        assert handoff_result == "success"


@pytest.mark.parametrize(
    ("scope", "method"),
    [
        ("g4_read_check", "query_memory"),
        ("g4_read_open", "initialize_xfer"),
        ("g4_read_post", "transfer"),
        ("g4_read_wait", "check_xfer_state"),
        ("g4_read_release", "release_xfer_handle"),
    ],
)
def test_g4_charges_a_slow_read_step_to_its_own_phase(
    tmp_path, monkeypatch, scope, method
) -> None:
    hold = 0.2
    armed, stalled = threading.Event(), threading.Event()
    original = getattr(nixl_agent, method)

    def slow(self, *args, **kwargs):
        # Only the read lane's first call of this step during the read is slow.
        if (
            armed.is_set()
            and threading.current_thread().name.startswith("kvcr-g4-read0")
            and not stalled.is_set()
        ):
            stalled.set()
            time.sleep(hold)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(nixl_agent, method, slow)
    key = BlockKey(b"slow-step")
    _put_file(tmp_path, key, b"s" * _SIZE)
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination, telemetry=True)) as kvcr:
        armed.set()
        assert _deliver_one(kvcr, key)
        assert [r for _, r in _g4_durations(kvcr, "g4_read")] == ["success"]
        assert stalled.is_set()
        phases = {s: elapsed for s, [(elapsed, _)] in _read_phases(kvcr).items()}
        assert set(phases) == set(_READ_PHASE_SCOPES)
        assert phases.pop(scope) >= hold
        assert all(elapsed < hold for elapsed in phases.values()), phases


def test_g4_times_only_the_check_of_a_read_whose_block_is_missing(
    tmp_path,
) -> None:
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination, telemetry=True)) as kvcr:
        assert not _deliver_one(kvcr, BlockKey(b"absent"))
        assert [r for _, r in _g4_durations(kvcr, "g4_read")] == ["failed"]
        # No transfer was posted, so only the check ran.
        assert {s: [r for _, r in v] for s, v in _read_phases(kvcr).items()} == {
            "g4_read_check": ["failed"]
        }
        assert [r for _, r in _durations(kvcr, "g4_read_handoff")] == ["failed"]


def test_g4_times_a_read_whose_transfer_ends_in_error(tmp_path, monkeypatch) -> None:
    hold = 0.1

    class FailingAgent(nixl_agent):
        def query_memory(self, *args, **kwargs):
            time.sleep(hold)
            return super().query_memory(*args, **kwargs)

        def check_xfer_state(self, handle):
            return "ERR"

    monkeypatch.setattr(sys.modules[__name__], "_make_storage_agent", FailingAgent)
    key = BlockKey(b"broken")
    _put_file(tmp_path, key, b"b" * _SIZE)
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination, telemetry=True)) as kvcr:
        assert not _deliver_one(kvcr, key)
        assert [r for _, r in _g4_durations(kvcr, "g4_read")] == ["failed"]
        phases = _read_phases(kvcr)
        assert {s: [r for _, r in v] for s, v in phases.items()} == {
            scope: ["failed"] for scope in _READ_PHASE_SCOPES
        }
        # The re-check after the failed transfer adds to the same check sample.
        [(check, _)] = phases["g4_read_check"]
        assert check >= 2 * hold


def test_g4_times_open_and_release_of_a_read_that_could_not_be_posted(
    tmp_path, monkeypatch
) -> None:
    class RefusingAgent(nixl_agent):
        def initialize_xfer(self, *args, **kwargs):
            raise RuntimeError("no transfer")

    monkeypatch.setattr(sys.modules[__name__], "_make_storage_agent", RefusingAgent)
    key = BlockKey(b"unposted")
    _put_file(tmp_path, key, b"u" * _SIZE)
    destination = ctypes.create_string_buffer(_SIZE)
    with closing(_reader_runner(tmp_path, destination, telemetry=True)) as kvcr:
        assert not _deliver_one(kvcr, key)
        assert [r for _, r in _g4_durations(kvcr, "g4_read")] == ["failed"]
        # Nothing was posted, so there is no post or wait phase.
        assert {s: [r for _, r in v] for s, v in _read_phases(kvcr).items()} == {
            "g4_read_check": ["failed"],
            "g4_read_open": ["failed"],
            "g4_read_release": ["failed"],
        }


class _RecordingDeque(deque):
    """A deque that keeps every item ever added, for asserting on queued work."""

    def __init__(self) -> None:
        super().__init__()
        self.added: list[tuple[str, float, str]] = []

    def append(self, item) -> None:
        self.added.append(item)
        super().append(item)

    def extend(self, items) -> None:
        items = list(items)
        self.added.extend(items)
        super().extend(items)


@pytest.mark.parametrize("direct", [True, False])
def test_g4_read_phases_are_off_without_telemetry(
    tmp_path, monkeypatch, direct
) -> None:
    marks, phases, clock_readers = [], [], Counter()
    mark, load_into = unmanaged_storage._mark, _G4Reader._load_into

    def spy_mark(target, name):
        marks.append(target)
        mark(target, name)

    def spy_load_into(self, *args):
        phases.append(self._phases)
        return load_into(self, *args)

    def monotonic():
        lane = threading.current_thread() is not threading.main_thread()
        caller = sys._getframe(1)
        line = linecache.getline(caller.f_code.co_filename, caller.f_lineno).strip()
        clock_readers[lane, caller.f_code.co_name, line] += 1
        return time.monotonic()

    monkeypatch.setattr(unmanaged_storage, "_mark", spy_mark)
    monkeypatch.setattr(_G4Reader, "_load_into", spy_load_into)
    clock = SimpleNamespace(**{name: getattr(time, name) for name in dir(time)})
    clock.monotonic = monotonic
    monkeypatch.setattr(unmanaged_storage, "time", clock)
    key = BlockKey(b"quiet")
    _put_file(tmp_path, key, b"q" * _SIZE)
    destination = ctypes.create_string_buffer(_SIZE)
    pool = None if direct else ctypes.create_string_buffer(_SIZE)
    with closing(
        _reader_runner(tmp_path, destination, local=pool, direct_delivery=direct)
    ) as kvcr:
        core, g4 = kvcr._core, kvcr._core._g4
        intervals = []
        record_interval = core._record_interval

        def spy_interval(scope, *args):
            intervals.append(scope)
            record_interval(scope, *args)

        monkeypatch.setattr(core, "_record_interval", spy_interval)
        g4._timings = _RecordingDeque()
        clock_readers.clear()
        handle = kvcr.deliver({key: [_mem_descriptor(0)]})
        [fill] = g4._fills + [fill for fill, _op in g4._deliveries]
        assert _complete(kvcr, handle)[key].success
    assert core._stats is None
    # No job object, so no Counter, no hand-off stamp and no hand-off record.
    assert fill.job is None
    assert not any(scope.startswith("g4_read") for scope in intervals)
    assert phases == [None]
    assert marks
    assert all(target is None for target in marks)
    # The lane queued only what it queues without phases.
    assert {scope for scope, _, _ in g4._timings.added} == {
        "g4_read",
        "g4_read_queue",
    }
    # The lane reads the clock only at call sites it has without phases. Which
    # of them run depends on timing (polling, deadlines, failed transfers), so
    # only _timed's start and end are required.
    deadline_check = "if time.monotonic() >= deadline:"
    required = {
        ("_timed", "started = time.monotonic()"),
        ("_timed", "self._timings.append((scope, time.monotonic() - started, result))"),
    }
    allowed = required | {
        ("query", "if deadline is not None and time.monotonic() >= deadline:"),
        ("_operation_deadline", "own = time.monotonic() + self._timeout"),
        ("_mark_read_progress", "self._read_progress = time.monotonic()"),
        ("_read_groups", "elif time.monotonic() >= deadline:"),
        ("_finish_read_batch", "remaining = deadline - time.monotonic()"),
        ("_query_chunk", "started = time.monotonic()"),
        ("_note_query_call", "now = time.monotonic()"),
    }
    allowed |= {
        (name, deadline_check)
        for name in (
            "_read_group_again",
            "_failed_read",
            "_post_read_batch",
            "_query_chunk",
            "_split_query",
        )
    }
    lane_sites = {(name, line) for lane, name, line in clock_readers if lane}
    assert required <= lane_sites <= allowed, lane_sites - allowed
    # The main loop's hand-off helpers never read it.
    assert not {
        name
        for lane, name, _ in clock_readers
        if not lane and name in ("_handled_at", "_record_deliver")
    }
