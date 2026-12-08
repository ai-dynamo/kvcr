# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import ctypes
import hashlib
import os
import threading
import time
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _buffer_region,
    _mem_descriptor,
    _new_kvcr,
    _poll_until,
)
from nixl import nixl_agent, nixl_agent_config, nixlBackendError

from kvcr.backends import unmanaged_storage
from kvcr.backends.unmanaged_storage import _G4, _piece_key, _Write
from kvcr.config import (
    G4DocaMemosOptions,
    G4ObjectOptions,
    G4Options,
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
    KVCRStartupError,
    PlacementAction,
    QueryStatus,
    RegionDescriptor,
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
            client.initialize_progress(Mock())
        assert client._agent is None
    else:
        client.initialize_progress(Mock())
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
        G4Options(root=tmp_path, obj=obj)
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
            assert kvcr._core._g4._agent is holder["agent"]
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
        G4Options(root=tmp_path, memos=memos)


@pytest.mark.parametrize("response", [[None], [{}], [{"size": "16"}]])
def test_g4_memos_probe_accepts_missing_or_existing_key(monkeypatch, response):
    holder = _install_agent(monkeypatch, plugins=["DOCA_MEMOS"])
    query = Mock(return_value=response)
    monkeypatch.setattr(_Agent, "query_memory", query)
    options = G4Options(
        memos=G4DocaMemosOptions(device_name="/dev/nvme0n1", prefix="kvcr")
    )
    client = _G4(options, "memos-probe")
    client.initialize_progress(Mock())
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
        client.initialize_progress(Mock())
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
            client.initialize_progress(Mock())
        assert client._agent is None
    else:
        client.initialize_progress(Mock())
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
        def __init__(self, options, agent_name, kvcr):
            self._root = options.root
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
        store._config.backend
        if store._config.obj is None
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
    store.initialize_progress(Mock())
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

    monkeypatch.setattr(unmanaged_storage, "nixl_agent", RecordingAgent)
    framework = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    inventory = []
    with closing(
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            framework_regions=[_buffer_region(framework, 16)],
            g4=G4Options(root=tmp_path, write_workers=2),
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
        assert len(registrations) == 2
        assert all(
            descs == [(ctypes.addressof(framework), 32, 0, "")]
            for _, descs, _ in registrations
        )
    assert all(
        any(reg is released for released in releases) for _, _, reg in registrations
    )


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
            g4=G4Options(root=tmp_path),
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
            g4=G4Options(root=tmp_path),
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
            g4=G4Options(root=tmp_path, use_direct_io=True),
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

    monkeypatch.setattr(unmanaged_storage, "nixl_agent", create)
    calls = []

    def write_target(self, agent, batch, backend, prefix, memory_type, *, memos=False):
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
        g4=G4Options(root=tmp_path),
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
            posted.append((self.name, local.descCount()))
            return super().initialize_xfer(op, local, remote, target, **kwargs)

    monkeypatch.setattr(unmanaged_storage, "nixl_agent", RecordingAgent)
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
        root=tmp_path,
        prefix="model",
        max_inflight_writes=2,
        write_workers=workers,
        use_direct_io=direct,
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
        assert sorted(count for _, count in posted) == ([2] if workers == 1 else [1, 1])
        assert len({agent for agent, _ in posted}) == workers
        for key in keys[:2]:
            events = [
                (event.tier, event.removed) for event in inventory if key in event.keys
            ]
            assert events == [
                (CacheTier.LOCAL_G2, False),
                (CacheTier.G4, False),
                (CacheTier.LOCAL_G2, True),
            ]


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
            g4=G4Options(root=tmp_path),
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


def test_g4_spills_a_block_of_two_slots_as_one_object_per_slot(tmp_path):
    pools = (("a_0", 16), ("a_1", 16))
    layout = [label for label, _size in pools]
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
            g4=G4Options(root=tmp_path),
        )
    ) as kvcr:
        key = BlockKey(b"two-slots")
        # The pools' only G2 slots hold the filler, so the key spills.
        for index, block in enumerate((key, BlockKey(b"filler"))):
            handle = kvcr.deposit(
                {block: [_mem_descriptor(index, label) for label in layout]},
                expected_layout=layout,
            )
            assert _complete(kvcr, handle)[block].success
        # Slot 0 keeps the block's own name. Slot 1 is named by position and pool.
        head = _block_id(key, 16).file_path(tmp_path)
        tail = _block_id(_piece_key(key, 1, "a_1"), 16).file_path(tmp_path)
        _poll_until(kvcr, lambda _: head.exists() and tail.exists(), timeout=10)
        assert head.read_bytes() == b"A" * 16
        assert tail.read_bytes() == b"B" * 16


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

    monkeypatch.setattr(unmanaged_storage, "nixl_agent", RecordingAgent)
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
            g4=G4Options(root=tmp_path, write_workers=2),
        )
    ) as kvcr:
        keys = tuple(BlockKey(value) for value in (b"a", b"b", b"c"))
        for index, key in enumerate(keys):
            handle = kvcr.deposit({key: [_mem_descriptor(index)]})
            assert _complete(kvcr, handle)[key].success
        assert sources == [(address, 16, 0)] * 2
        assert [(name, descs) for name, descs, _ in registrations] == [
            ("target-g4", [(address, 16, 0, "")]),
            ("target-g4-write1", [(address, 16, 0, "")]),
        ]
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
        locations = next(
            reg for reg, mem_type, _ in reversed(self.registrations) if mem_type == kind
        )
        return [
            (locations[id][3], ctypes.string_at(addr, size))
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
    options = G4Options(root=tmp_path) if is_file else G4Options(obj=_s3_options())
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

    monkeypatch.setattr(unmanaged_storage, "nixl_agent", create)

    def client(name):
        store = _G4(options, name)
        store.initialize_progress(Mock())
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
        unmanaged_storage,
        "nixl_agent",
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
            g4=G4Options(root=tmp_path),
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


def _one_block_kvcr(tmp_path: Path, slot, framework):
    primary = FakeNixlAgent()
    primary.state = "DONE"
    return _new_kvcr(
        primary,
        FakePrimaryPinning(),
        FakeBytesControl(),
        framework_regions=[_buffer_region(framework, 16)],
        local_dram=LocalDramOptions([("", ctypes.addressof(slot), len(slot))]),
        g4=G4Options(root=tmp_path),
    )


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
    with closing(_one_block_kvcr(tmp_path, slot, framework)) as kvcr:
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
    with closing(_one_block_kvcr(tmp_path, slot, framework)) as kvcr:
        key = BlockKey(b"a")
        assert _complete(kvcr, kvcr.deposit({key: [_mem_descriptor(0)]}))[key].success
        core = kvcr._core
        meta = core._block_meta(key, core._block_record_map[key], 16)
        core._g4._stopping.set()
        # Shutdown cannot start a spill, and dropping would lose a resident
        # block for nothing.
        assert core._g4.resolve_eviction(meta) == (PlacementAction.KEEP, None)
        assert kvcr.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]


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
                root=tmp_path,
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
