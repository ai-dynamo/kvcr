# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import ctypes
import hashlib
import os
import threading
import uuid
import weakref
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _new_kvcr,
)
from nixl import nixl_agent, nixl_agent_config, nixlBackendError

from kvcr.backends import unmanaged_storage
from kvcr.backends.unmanaged_storage import _G4
from kvcr.config import G4DocaMemosOptions, G4ObjectOptions, G4Options, LocalDramOptions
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

    def s3_app(environ, start_response):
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
            yield obj, s3, queries
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize("denied", [False, True])
def test_kvcr_object_startup_with_boto_s3(boto_s3, denied) -> None:
    obj, s3, queries = boto_s3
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
