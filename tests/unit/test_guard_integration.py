# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Real-process Guard promotion through the journal and peer G2 path."""

import ctypes
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import pytest
import zmq
from _kvcr_test_utils import (
    FakeNixlAgent,
    FakePrimaryPinning,
    _has_outstanding_operations,
    _mem_descriptor,
    _new_kvcr,
    _poll_until,
    _recovered_record,
    _router_hint,
    _use_nixl_agent,
    _wait_until,
    free_port,
)

from kvcr import KVCR, KVCRBindings, KVCRClient
from kvcr.backends.local_dram_pools import _LocalDramResidency, _LocalDramState
from kvcr.config import (
    G3Options,
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    RemoteFWDramOptions,
)
from kvcr.runtime import progress as kvcr_progress
from kvcr.runtime.control_channels import KVCRServiceError, ZmqPeerControlChannel
from kvcr.runtime.progress import _TransferRef
from kvcr.service import recovery_journal
from kvcr.service.guard import _Guard
from kvcr.service.recovery_journal import (
    RecoveryJournal,
    _recovery_frames,
    read_handback,
)
from kvcr.service.server import _inventory_publisher, _KVCRService
from kvcr.types import BlockKey, CacheTier, QueryStatus, RegionDescriptor

_TIMEOUT_SECONDS = 5
# A real NIXL agent and its UCX backend dominate a child's startup.
_REAL_NIXL_TIMEOUT_SECONDS = 60
_DIGEST = "01" * 32
_KEY_ADAPTER = SimpleNamespace(encode_to_router=lambda key: key[-1])


class _FileBackedNixlAgent(FakeNixlAgent):
    def __init__(self) -> None:
        super().__init__(b"guard-md")
        self.block_remote_writes = False
        self.blocked_remote_writes = 0
        self.backends: dict[str, dict[str, str]] = {}

    def create(self, name: str, _config: object) -> "_FileBackedNixlAgent":
        self.name = name
        return self

    def add_remote_agent(self, metadata: bytes) -> bytes:
        self.remote_agents.append(metadata)
        return b"target"

    def get_plugin_list(self) -> list[str]:
        return ["MOCK"]

    def create_backend(self, backend: str, options: dict[str, str]) -> None:
        self.backends[backend] = dict(options)

    def get_backend_params(self, backend: str) -> dict[str, str]:
        return self.backends[backend]

    def register_memory(self, descs, mem_type="DRAM", backends=None):
        return super().register_memory(descs, mem_type)

    def deregister_memory(self, handle, backends=None):
        return super().deregister_memory(handle)

    def transfer(self, handle):
        operation, local_descs, local_indices, remote_descs, remote_agent, _ = (
            self.xfers[handle - 1]
        )
        if self.xfer_backends[handle - 1] != ["MOCK"]:
            if self.block_remote_writes:
                self.transfers.append(handle)
                self.blocked_remote_writes += 1
                return "PROC"
            # Unblocked peers in these tests live in the same process.
            if operation == "WRITE" and remote_agent != self.name:
                for index in local_indices:
                    address, size, _ = local_descs[index]
                    ctypes.memmove(remote_descs[index][0], address, size)
            return super().transfer(handle)
        self.transfers.append(handle)
        for index in local_indices:
            address, memory_bytes, _ = local_descs[index]
            offset, file_bytes, direct_fd = remote_descs[index]
            byte_count = min(memory_bytes, file_bytes)
            fd = os.open(f"/proc/self/fd/{direct_fd}", os.O_RDWR | os.O_CLOEXEC)
            try:
                if operation == "WRITE":
                    os.pwrite(fd, ctypes.string_at(address, byte_count), offset)
                else:
                    data = os.pread(fd, byte_count, offset)
                    ctypes.memmove(address, data, len(data))
            finally:
                os.close(fd)
        return "DONE"


def _make_kvcr(
    socket_path: str,
    g3_path: str | None,
    control_port: int | str,
    agent_name: str,
    *,
    agent: FakeNixlAgent | None = None,
    framework: "ctypes.Array | None" = None,
    pool_layouts: list[tuple[str, int]] | None = None,
    inventory_sink=None,
    **config_options,
) -> KVCR:
    """A claiming KVCR: a fake agent gets a MOCK G3, a real one POSIX plus
    NIXL-registered framework memory every descriptor it hands KVCR points into."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    layout = pool_layouts or [("", page_size)]
    object_size = sum(size for _, size in layout)
    framework_regions = (
        _real_nixl_regions(
            ctypes.addressof(framework), layout, count=len(framework) // object_size
        )
        if framework is not None
        else []
    )
    pinning = FakePrimaryPinning()
    with _use_nixl_agent(agent) if agent is not None else nullcontext():
        return KVCR(
            KVCRConfig(
                nixl_agent_name=agent_name,
                pool_layouts=list(
                    {name.partition(":")[0]: size for name, size in layout}.items()
                ),
                nixl_listen_port=0,
                **config_options,
            ),
            KVCRBindings(
                pinning.request_pin,
                pinning.poll_pin_results,
                pinning.release_pin,
                key_adapter=_KEY_ADAPTER,
                inventory_sink=inventory_sink,
                framework_control=ZmqPeerControlChannel(
                    "127.0.0.1", int(control_port), "127.0.0.1"
                ),
            ),
            KVCRBackendConfigs(
                framework_regions=framework_regions,
                g3=G3Options(
                    paths=(Path(g3_path),),
                    capacity_bytes_per_file=(
                        page_size if agent is not None else page_size * 2
                    ),
                    backend="MOCK" if agent is not None else "POSIX",
                )
                if g3_path is not None
                else None,
                remote_fw_dram=RemoteFWDramOptions(eager_ctrl_connect=False),
            ),
            KVCRGuardConfig(
                kvcr_service_socket_path=socket_path,
                guard_index=0,
                compatibility_digest=_DIGEST,
            ),
        )


def _deposit_two_blocks(
    kvcr: KVCR,
    source: int,
    block_bytes: int,
    spilled_key: BlockKey = BlockKey(b"resident-a"),
) -> None:
    """Fill the pool, leaving resident-b in G2 and the first block on G3."""
    for key, payload in (
        (spilled_key, b"A" * block_bytes),
        (BlockKey(b"resident-b"), b"B" * block_bytes),
    ):
        ctypes.memmove(source, payload, block_bytes)
        operation = kvcr.deposit(
            {key: [_mem_descriptor(end_point_name=kvcr.config.nixl_agent_name)]}
        )
        assert dict(_poll_until(kvcr, bool))[operation][key].success, key
    assert kvcr.query((spilled_key,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]


def _primary_child(
    socket_path: str, g3_path: str, control_port: str, mode: str
) -> None:
    """Claim the pool, deposit unless idle, then hold it -- stalled mid-write
    when asked -- until killed."""
    slot_bytes = os.sysconf("SC_PAGE_SIZE")
    agent = _FileBackedNixlAgent()
    agent.state = "DONE"
    source = ctypes.create_string_buffer(slot_bytes)
    kvcr = _make_kvcr(
        socket_path, g3_path, control_port, mode, agent=agent, framework=source
    )
    if mode != "idle":
        spilled_key = BlockKey(b"spilled-b" if mode == "collision" else b"resident-a")
        _deposit_two_blocks(kvcr, ctypes.addressof(source), slot_bytes, spilled_key)
    if mode == "stall":
        agent.block_remote_writes = True
        agent.state = "PROC"
        print("stable", flush=True)
        while not agent.blocked_remote_writes:
            kvcr.poll_completed()
            time.sleep(0.001)
        print("in-flight", flush=True)
    else:
        print("ready", flush=True)
    time.sleep(60)


def _group_primary_child(socket_path: str, control_port: str) -> None:
    """Claim one pool group, fill every pool, and publish one grouped slot."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    hold = KVCRClient(socket_path).claim(
        0,
        [("pool0", page_size + page_size // 2), ("pool1", page_size)],
        _DIGEST,
        ("127.0.0.1", int(control_port)),
    )
    for index, (_, address, size) in enumerate(hold.local_dram.pools):
        ctypes.memset(address, ord("A") + index, size)
    record = _recovered_record(g2=[("pool0", 0), ("pool1", 0)])
    journal = RecoveryJournal(hold._attachment)
    journal.publish(*next(iter(_recovery_frames({BlockKey(b"grouped"): record}))))
    print("ready", flush=True)
    time.sleep(60)


def _stale_peer_child(control_port: str, probe_port: str) -> None:
    """A dead primary's peer: it sends into the pool's endpoint and must get
    a terminal refusal back, not silence until its operation deadline."""
    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    pull.setsockopt(zmq.RCVTIMEO, int(_TIMEOUT_SECONDS * 1000))
    pull.bind(f"tcp://127.0.0.1:{probe_port}")
    push = context.socket(zmq.PUSH)
    push.connect(f"tcp://127.0.0.1:{control_port}")
    push.send(
        msgspec.msgpack.encode(
            {
                "type": "start_write",
                "op_handle": 7,
                "remaining_timeout_ms": 1000,
                "keys": [],
                "dst_descriptors": [],
                "sender_control_endpoint": f"tcp://127.0.0.1:{probe_port}",
                "source_control_endpoint": f"tcp://127.0.0.1:{control_port}",
            }
        )
    )
    while True:
        decoded = msgspec.msgpack.decode(pull.recv())
        if decoded.get("type") == "write_refused" and decoded["op_handle"] == 7:
            print("refused", flush=True)
            return


@pytest.fixture
def _zmq_context(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # Terminate this test's context after its service and clients close, so
    # ZMQ background threads do not survive into the next native-NIXL test.
    context = zmq.Context()
    monkeypatch.setattr(zmq.Context, "instance", classmethod(lambda cls: context))
    yield
    context.term()


@pytest.fixture
def guard_inventory(tmp_path):
    path = str(tmp_path / "events")
    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver,
        _inventory_publisher(path) as publish,
    ):
        receiver.bind(path)
        receiver.setblocking(False)
        yield receiver, publish


@pytest.fixture
def live_service(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    _zmq_context: None,
) -> Iterator[tuple[_KVCRService, Callable[..., subprocess.Popen[str]]]]:
    """A service on its own thread; children it spawns die with it."""
    pool_dir = tmp_path / "pools"
    pool_dir.mkdir()
    page_size = os.sysconf("SC_PAGE_SIZE")
    pool_sizes = (
        (2 * page_size, page_size)
        if getattr(request, "param", 1) == 2
        else (page_size,)
    )
    service = _KVCRService(
        tmp_path / "service.sock",
        pool_dir,
        guard_count=1,
        pool_sizes_bytes=pool_sizes,
        journal_bytes=2 * page_size,
        compatibility_digest=_DIGEST,
        inventory_sink=request.getfixturevalue("guard_inventory")[1]
        if getattr(request, "param", None) == "inventory"
        else None,
    )
    server_thread = threading.Thread(target=service.serve_forever)
    server_thread.start()
    children: list[subprocess.Popen[str]] = []

    def spawn(child_function: str, *args: object) -> subprocess.Popen[str]:
        bootstrap = (
            "import sys; "
            "sys.path.insert(0, sys.argv[1]); "
            f"from test_guard_integration import {child_function}; "
            f"{child_function}(*sys.argv[2:])"
        )
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                bootstrap,
                str(Path(__file__).parent),
                *(str(arg) for arg in args),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        children.append(child)
        return child

    yield service, spawn
    for child in children:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=_TIMEOUT_SECONDS)
        for stream in (child.stdin, child.stdout, child.stderr):
            if stream is not None:
                stream.close()
    service.shutdown()
    server_thread.join(timeout=_TIMEOUT_SECONDS)
    service.close()
    assert not server_thread.is_alive()


@pytest.mark.parametrize(
    ("live_service", "multi_pool"), [(1, False), (2, True)], indirect=["live_service"]
)
def test_promoted_guard_serves_real_nixl_transfers(
    tmp_path: Path,
    live_service: tuple[_KVCRService, Callable[..., subprocess.Popen[str]]],
    multi_pool: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With nothing faked, a promoted Guard serves a real UCX read then stands down."""
    # Native startup on CI can exceed the production thread timeout.
    monkeypatch.setattr(
        kvcr_progress, "_STARTUP_TIMEOUT_SECONDS", _REAL_NIXL_TIMEOUT_SECONDS
    )
    # Not a decorator: children import this module, and NIXL logs to their stdout.
    if not _real_nixl_available():
        pytest.skip("no runnable NIXL agent on this machine")
    page_size = os.sysconf("SC_PAGE_SIZE")
    layout = _real_nixl_layout(multi_pool)
    second_payload = b"".join(
        bytes([ord("B") + index]) * size for index, (_, size) in enumerate(layout)
    )
    g3_path = tmp_path / "g3.data"
    control_port = free_port()
    service, spawn = live_service

    primary = spawn(
        "_real_nixl_primary_child",
        service.socket_path,
        g3_path,
        control_port,
        multi_pool,
    )
    _await_marker(primary, "ready", _REAL_NIXL_TIMEOUT_SECONDS)
    guard = service._registry._guards[0]

    primary.kill()
    primary.wait(timeout=_TIMEOUT_SECONDS)
    # Promotion activates the prepared agent over the same pool.
    _wait_until(lambda: guard._serving, timeout=_REAL_NIXL_TIMEOUT_SECONDS)
    assert guard._core.query((BlockKey(b"resident-a"), BlockKey(b"resident-b"))) == [
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]

    # A real UCX read through the Guard's separately registered mapping.
    source_endpoint = f"tcp://127.0.0.1:{control_port}"
    target_memory = ctypes.create_string_buffer(len(second_payload))
    target_pinning = FakePrimaryPinning()
    target = KVCR(
        KVCRConfig(
            nixl_agent_name="real-target",
            pool_layouts=list(
                {name.partition(":")[0]: size for name, size in layout}.items()
            ),
            nixl_listen_port=0,
            operation_timeout_ms=_REAL_NIXL_TIMEOUT_SECONDS * 1000,
            abandon_timeout_ms=_REAL_NIXL_TIMEOUT_SECONDS * 2000,
        ),
        KVCRBindings(
            target_pinning.request_pin,
            target_pinning.poll_pin_results,
            target_pinning.release_pin,
            key_adapter=_KEY_ADAPTER,
            framework_control=ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1"
            ),
        ),
        KVCRBackendConfigs(
            framework_regions=_real_nixl_regions(
                ctypes.addressof(target_memory), layout
            ),
            remote_fw_dram=RemoteFWDramOptions(eager_ctrl_connect=False),
        ),
    )
    try:
        served_key = BlockKey(b"resident-b")
        target.submit_hint(_router_hint(source_endpoint, (ord("b"),)), "from-guard")
        operation = target.deliver(
            {served_key: _real_nixl_refs("real-target", layout)},
            request_id="from-guard",
        )
        deadline = time.monotonic() + _REAL_NIXL_TIMEOUT_SECONDS
        results: dict = {}
        while time.monotonic() < deadline and not results:
            results = dict(target.poll_completed())
            time.sleep(0.01)
        assert results, "the Guard never answered the target"
        assert results[operation][served_key].success
        assert target_memory.raw == second_payload
        # _serving stands for "answering peers": a served read must not end it.
        assert guard._serving is True
    finally:
        target.close()

    # Only then does a replacement take the pool back and stand the Guard down.
    # Inline, not a child: adoption only claims and reads, and this process
    # already runs real agents beside the Guard's own.
    # G3 reads use O_DIRECT: align the destination as well as its length/offset.
    framework_size = len(second_payload) * 2
    allocation = ctypes.create_string_buffer(framework_size + page_size - 1)
    offset = -ctypes.addressof(allocation) % page_size
    framework = (ctypes.c_char * framework_size).from_buffer(allocation, offset)
    replacement = _make_kvcr(
        str(service.socket_path),
        None if multi_pool else str(g3_path),
        control_port,
        "real-replacement",
        framework=framework,
        pool_layouts=layout,
    )
    try:
        destination = ctypes.addressof(framework) + len(second_payload)
        recovered = [(BlockKey(b"resident-b"), second_payload)]
        if not multi_pool:
            recovered.insert(0, (BlockKey(b"resident-a"), b"A" * page_size))
        for key, payload in recovered:
            ctypes.memset(destination, 0, len(payload))
            operation = replacement.deliver(
                {key: _real_nixl_refs("real-replacement", layout, element_index=1)}
            )
            result = dict(
                _poll_until(replacement, bool, timeout=_REAL_NIXL_TIMEOUT_SECONDS)
            )[operation][key]
            assert result.success, key
            assert ctypes.string_at(destination, len(payload)) == payload, key
        assert guard._serving is False
    finally:
        replacement.close()


@pytest.mark.parametrize("live_service", [2], indirect=True)
def test_two_pool_group_survives_guard_failover_and_reclaim(
    monkeypatch: pytest.MonkeyPatch,
    live_service: tuple[_KVCRService, Callable[..., subprocess.Popen[str]]],
) -> None:
    """One crash moves both pools to the Guard and one claim takes both back."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    payloads = [b"A" * (page_size + page_size // 2), b"B" * page_size]
    control_port = free_port()
    guard_agent = _FileBackedNixlAgent()
    guard_agent.state = "DONE"
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kwargs: kwargs)
    monkeypatch.setattr(kvcr_progress, "nixl_agent", guard_agent.create)
    service, spawn = live_service

    primary = spawn("_group_primary_child", service.socket_path, control_port)
    _await_marker(primary, "ready")
    guard = service._registry._guards[0]
    pools = guard._recovery.pools

    primary.kill()
    primary.wait(timeout=_TIMEOUT_SECONDS)
    _wait_until(lambda: guard._serving, timeout=_TIMEOUT_SECONDS)

    key = BlockKey(b"grouped")
    record = guard._core._block_record_map[key]
    assert record.local_dram == _LocalDramResidency(
        [("pool0", 0), ("pool1", 0)], _LocalDramState.READY
    )
    assert guard._core._local_dram._pools.memory_regions == (
        RegionDescriptor(
            addr=guard._recovery.attachment.address + pools[0].offset_bytes,
            size=page_size + page_size // 2,
            label="pool0",
        ),
        RegionDescriptor(
            addr=guard._recovery.attachment.address + pools[1].offset_bytes,
            size=page_size,
            label="pool1",
        ),
    )
    assert [
        ctypes.string_at(descriptor.addr, descriptor.size)
        for descriptor in guard._core._local_dram._pools.memory_regions
    ] == payloads

    replacement = KVCRClient(service.socket_path).claim(
        0,
        [("pool0", page_size + page_size // 2), ("pool1", page_size)],
        _DIGEST,
        ("127.0.0.1", control_port),
    )
    try:
        recovered = read_handback(
            replacement._attachment,
            _DIGEST,
            replacement._pools,
        ).take_records()
        assert recovered[key].local_dram == _LocalDramResidency(
            [("pool0", 0), ("pool1", 0)], _LocalDramState.READY
        )
        assert [
            ctypes.string_at(address, len(payload))
            for (_, address, _), payload in zip(
                replacement.local_dram.pools, payloads, strict=True
            )
        ] == payloads
    finally:
        replacement.release()


@pytest.mark.parametrize(
    ("recovery", "late_promotion"),
    [("kept", False), ("kept", True), ("given-up", True)],
)
def test_request_timeout_during_promotion_then_retry_uses_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recovery: str,
    late_promotion: bool,
    live_service: tuple[_KVCRService, Callable[..., subprocess.Popen[str]]],
) -> None:
    """A retry after promotion is served warm or refused cold, never left hanging."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    second_payload = b"B" * page_size
    g3_path = tmp_path / "g3.data"
    primary_port = free_port()
    source_endpoint = f"tcp://127.0.0.1:{primary_port}"
    guard_agent = _FileBackedNixlAgent()
    promotion_started = threading.Event()
    continue_promotion = threading.Event()
    promote = _Guard._promote

    promoted_with: list[int] = []

    def pause_promotion(guard: _Guard) -> None:
        promotion_started.set()
        assert continue_promotion.wait(timeout=_TIMEOUT_SECONDS)
        if recovery == "given-up":
            # What a ring the primary outran leaves behind.
            guard._recovery.mirror = None
        promote(guard)
        assert guard._core is not None
        promoted_with.append(len(guard._core._block_record_map))

    monkeypatch.setattr(_Guard, "_promote", pause_promotion)
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kwargs: kwargs)
    monkeypatch.setattr(kvcr_progress, "nixl_agent", guard_agent.create)

    service, spawn = live_service
    target = None
    try:
        # The stalled write must die with its process: only a SIGKILL mid-flight
        # leaves the journal the way a crashed primary would.
        child = spawn(
            "_primary_child", service.socket_path, g3_path, primary_port, "stall"
        )
        _await_marker(child, "stable")

        target_control = ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1")
        target_agent = FakeNixlAgent(b"target-md")
        target_memory = ctypes.create_string_buffer(3 * page_size)
        target = _new_kvcr(
            target_agent,
            FakePrimaryPinning(),
            target_control,
            KVCRConfig(
                nixl_agent_name="target",
                pool_layouts=[("", page_size)],
                operation_timeout_ms=5000,
                abandon_timeout_ms=10_000,
            ),
            key_adapter=_KEY_ADAPTER,
            remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
            framework_regions=[
                RegionDescriptor(
                    addr=ctypes.addressof(target_memory), count=3, size=page_size
                )
            ],
        )
        now = [0.0]
        target._core._clock = lambda: now[0]
        # The G2 block: a Guard serves what the pool holds and opens no G3.
        key = BlockKey(b"resident-b")
        hint = _router_hint(source_endpoint, (ord("b"),))
        target.submit_hint(hint, request_id="stalled")
        stalled_operation = target.deliver(
            {key: [_mem_descriptor()]},
            request_id="stalled",
        )
        _await_marker(child, "in-flight")
        _wait_until(
            lambda: (
                source_endpoint in target._core._remote_fw_dram._metadata_acked_sources
            ),
            timeout=2,
        )

        child.kill()
        child.wait(timeout=_TIMEOUT_SECONDS)
        assert promotion_started.wait(timeout=_TIMEOUT_SECONDS)
        guard = service._registry._guards[0]

        if late_promotion:
            # Simulate both probes getting lost while the listener changes hands.
            send = target_control.send
            monkeypatch.setattr(target_control, "send", lambda *_: True)
        now[0] = 6.0
        _wait_until(
            lambda: (
                source_endpoint
                not in target._core._remote_fw_dram._metadata_acked_sources
            ),
            timeout=2,
        )
        assert list(target.poll_completed()) == []
        assert _has_outstanding_operations(target)

        if late_promotion:
            now[0] = 10.0
            completed = _poll_until(target, bool, timeout=2)
            assert completed[0][0] == stalled_operation
            assert not completed[0][1][key].success
        continue_promotion.set()
        _wait_until(lambda: guard._serving, timeout=2)
        assert guard._core is not None
        if late_promotion:
            monkeypatch.setattr(target_control, "send", send)
            now[0] = 11.0
        _wait_until(
            lambda: (
                target._core._remote_fw_dram._dangling_ops.sources.get(source_endpoint)
                == guard._core._remote_fw_dram._dangling_ops.incarnation
            ),
            timeout=2,
        )
        if not late_promotion:
            completed = _poll_until(target, bool, timeout=2)
            assert completed[0][0] == stalled_operation
            assert not completed[0][1][key].success

        # A real core either way, answering on the endpoint it inherited.
        destination = (ctypes.c_char * page_size).from_buffer(target_memory, page_size)
        target.submit_hint(hint, request_id="retry")
        operation = target.deliver(
            {key: [_mem_descriptor(element_index=1)]},
            request_id="retry",
        )

        if recovery == "given-up":
            # Serving nothing, so the request cannot be filled. It still has to
            # end: the Guard reports the failure rather than going quiet, which
            # is what the peer used to wait forever on.
            assert promoted_with == [0]
            _wait_until(lambda: guard_agent.sent_notifs, timeout=5)
            _, notification = guard_agent.sent_notifs[-1]
            target_agent.notifs[guard._core.nixl_agent_name] = [notification]
            completed = _poll_until(target, bool, timeout=5)
            assert completed[0][0] == operation
            assert not completed[0][1][key].success
            return

        assert guard._core.resolve_hashes((ord("a"), ord("b"))) == (
            {(("",), (page_size,)): {key: ord("b")}},
            {ord("a"): "not_found"},
        )
        _wait_until(lambda: bytes(destination) == second_payload, timeout=2)
        guard_agent.state = "DONE"
        _wait_until(lambda: guard_agent.released_xfers == [1], timeout=2)
        target_agent.notifs[guard._core.nixl_agent_name] = [guard_agent.xfers[0][5]]
        completed = _poll_until(target, bool, timeout=2)
        assert completed[0][0] == operation
        assert completed[0][1][key].success
    finally:
        continue_promotion.set()
        if target is not None:
            target.close()


def test_replacement_primary_takes_the_cache_back_from_a_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_service: tuple[_KVCRService, Callable[..., subprocess.Popen[str]]],
) -> None:
    """Block hashes and their collisions survive Guard takeover and handback."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    g3_path = tmp_path / "g3.data"
    control_port = free_port()
    guard_agent = _FileBackedNixlAgent()
    guard_agent.state = "DONE"
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kwargs: kwargs)
    monkeypatch.setattr(kvcr_progress, "nixl_agent", guard_agent.create)
    service, spawn = live_service

    # Generation zero: a primary that stored nothing dies. An empty Guard
    # must still serve -- one that declined would leave the dead primary's
    # peers sending into an endpoint nobody reads, stalling them until their
    # operation deadline instead of failing them now.
    idle = spawn("_primary_child", service.socket_path, g3_path, control_port, "idle")
    _await_marker(idle, "ready")
    first_guard = service._registry._guards[0]
    idle_incarnation = first_guard._pool_lease.current.incarnation
    idle.kill()
    idle.wait(timeout=_TIMEOUT_SECONDS)
    _wait_until(lambda: first_guard._serving, timeout=_TIMEOUT_SECONDS)
    assert first_guard._core._block_record_map == {}

    # A failed replacement must leave the Guard answering peers.
    cleanup = "kvcr.service.recovery_journal.clear_recovery_snapshot"
    with (
        patch(cleanup, side_effect=OSError("snapshot cleanup failed")),
        pytest.raises(OSError, match="snapshot cleanup failed"),
    ):
        claim = (str(service.socket_path), str(g3_path), control_port)
        _make_kvcr(*claim, "retry", agent=_FileBackedNixlAgent())

    # A stale peer's request gets a terminal refusal, not silence. It runs
    # in its own process, as a real peer does.
    peer = spawn("_stale_peer_child", control_port, free_port())
    _await_marker(peer, "refused")
    peer.wait(timeout=_TIMEOUT_SECONDS)

    primary = spawn(
        "_primary_child", service.socket_path, g3_path, control_port, "collision"
    )
    _await_marker(primary, "ready")
    primary_incarnation = first_guard._pool_lease.current.incarnation

    primary.kill()
    primary.wait(timeout=_TIMEOUT_SECONDS)
    _wait_until(lambda: first_guard._serving, timeout=_TIMEOUT_SECONDS)
    # The adapter hashes the last byte: spilled-b (G3) collides with resident-b (G2).
    collision = ({}, {ord("b"): "ambiguous_hash"})
    assert first_guard._core.resolve_hashes((ord("b"),)) == collision

    # Inline, not a child: adoption only claims and reads, and the service's
    # pidfd on our own live pid never fires.
    replacement_agent = _FileBackedNixlAgent()
    replacement_agent.state = "DONE"
    destination = ctypes.create_string_buffer(page_size)
    replacement = _make_kvcr(
        str(service.socket_path),
        str(g3_path),
        control_port,
        "replacement",
        agent=replacement_agent,
        framework=destination,
    )
    try:
        assert replacement._core.resolve_hashes((ord("b"),)) == collision
        retired = replacement._core._remote_fw_dram._dangling_ops.dead_incarnations
        assert {idle_incarnation, primary_incarnation} <= retired
        # Both killed primaries, the failed replacement and three Guard handbacks.
        assert len(retired) == 6
        for key, payload in (
            (BlockKey(b"spilled-b"), b"A" * page_size),
            (BlockKey(b"resident-b"), b"B" * page_size),
        ):
            operation = replacement.deliver(
                {key: [_mem_descriptor(end_point_name="replacement")]}
            )
            result = dict(_poll_until(replacement, bool))[operation][key]
            assert result.success, key
            assert destination.raw == payload, key
    finally:
        replacement.close()


def _marker_lines(child: subprocess.Popen[str]) -> "queue.Queue[str]":
    """One drain thread per child, however many markers are awaited.

    A thread, not select(): TextIOWrapper may already hold the next line
    buffered. One per child, not per wait: a second drain thread would race
    the first for the stream and eat the marker it was started to find.
    """
    lines = getattr(child, "_marker_lines", None)
    if lines is None:
        assert child.stdout is not None
        lines = child._marker_lines = queue.Queue()
        reader = threading.Thread(target=_drain_lines, args=(child.stdout, lines))
        reader.daemon = True
        reader.start()
    return lines


def _await_marker(
    child: subprocess.Popen[str], marker: str, timeout: float = _TIMEOUT_SECONDS
) -> None:
    """Wait for a line the child meant to send, ignoring what NIXL logs."""
    lines = _marker_lines(child)
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            child.kill()
            child.wait(timeout=_TIMEOUT_SECONDS)
            assert child.stderr is not None
            pytest.fail(f"child did not report {marker!r}: {child.stderr.read()}")
        try:
            line = lines.get(timeout=remaining)
        except queue.Empty:
            continue
        if not line:
            assert child.stderr is not None
            pytest.fail(f"child exited before {marker!r}: {child.stderr.read()}")
        if line.strip() == marker:
            return


def _drain_lines(stream, lines: "queue.Queue[str]") -> None:
    """Move whole lines off the pipe, ending with the empty string at EOF."""
    for line in stream:
        lines.put(line)
    lines.put("")


def _real_nixl_available() -> bool:
    """Whether this machine can actually run a NIXL agent, not just import one."""
    try:
        import nixl._api as api
    except ImportError:
        return False
    try:
        api.nixl_agent(
            "kvcr-availability-probe", api.nixl_agent_config(backends=["UCX"])
        )
    except (ImportError, RuntimeError, OSError):
        # Only the shapes an absent backend takes; anything else is a real failure.
        return False
    return True


def _real_nixl_layout(multi_pool: bool) -> list[tuple[str, int]]:
    page = os.sysconf("SC_PAGE_SIZE")
    return (
        [("full", page + page // 2), ("swa:a", page // 2), ("swa:b", page // 2)]
        if multi_pool
        else [("", page)]
    )


def _real_nixl_regions(address: int, layout: list[tuple[str, int]], count: int = 1):
    regions = []
    stride = sum(size for _, size in layout)
    for name, size in layout:
        regions.append(
            RegionDescriptor(
                addr=address, size=size, label=name, stride=stride, count=count
            )
        )
        address += size
    return regions


def _real_nixl_refs(
    agent_name: str, layout: list[tuple[str, int]], element_index: int = 0
):
    return [
        _mem_descriptor(element_index, label=name, end_point_name=agent_name)
        for name, _ in layout
    ]


def _real_nixl_primary_child(
    socket_path: str, g3_path: str, control_port: str, multi_pool: str
) -> None:
    """Fill the pool through a real agent, then hold the claim until killed."""
    kvcr_progress._STARTUP_TIMEOUT_SECONDS = _REAL_NIXL_TIMEOUT_SECONDS
    page_size = os.sysconf("SC_PAGE_SIZE")
    layout = _real_nixl_layout(multi_pool == "True")
    framework = ctypes.create_string_buffer(sum(size for _, size in layout) * 2)
    kvcr = _make_kvcr(
        socket_path,
        None if multi_pool == "True" else g3_path,
        control_port,
        "real-primary",
        framework=framework,
        pool_layouts=layout,
    )
    if multi_pool == "True":
        payload = b"".join(
            bytes([ord("B") + index]) * size for index, (_, size) in enumerate(layout)
        )
        ctypes.memmove(ctypes.addressof(framework), payload, len(payload))
        key = BlockKey(b"resident-b")
        operation = kvcr.deposit({key: _real_nixl_refs("real-primary", layout)})
        assert dict(_poll_until(kvcr, bool))[operation][key].success
    else:
        _deposit_two_blocks(kvcr, ctypes.addressof(framework), page_size)
    print("ready", flush=True)
    time.sleep(60)


def _idle_clock(monkeypatch, now):
    # Only the core and snapshot reader use simulated time. The service,
    # progress thread and subprocess timeouts keep their real clocks.
    clock = SimpleNamespace(now=now, monotonic_ns=time.monotonic_ns)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr("kvcr.runtime.core.time", clock)
    monkeypatch.setattr("kvcr.service.recovery_journal.time", clock)
    return clock


def _ttl_primary_child(socket_path, g3_path, port, origin, mode="seed"):
    origin = float(origin)
    clock = _idle_clock(pytest.MonkeyPatch(), origin + (23 if mode == "resume" else 0))
    agent = _FileBackedNixlAgent()
    agent.state = "DONE"
    source = ctypes.create_string_buffer(os.sysconf("SC_PAGE_SIZE"))
    kvcr = _make_kvcr(
        socket_path,
        g3_path,
        port,
        "idle-ttl",
        agent=agent,
        framework=source,
        idle_ttl_ms=None if mode == "override" else 120000,
        ttl_sweep_interval_ms=125,
    )
    a, b = BlockKey(b"a"), BlockKey(b"b")
    if mode == "resume":
        # No new residency frame. The next Guard needs the adopted baseline
        # plus the replacement primary's compact access frame.
        assert kvcr._core._idle_ttl.deadline(a) == origin + 68
        assert kvcr._core._idle_ttl.deadline(b) == origin + 138
        operation = kvcr.fetch([b])
        result = dict(_poll_until(kvcr, bool))[operation][b]
        assert result.success
        kvcr.release([result.release_handle])
        print("ready", flush=True)
        time.sleep(60)
        return
    refs = [_mem_descriptor(end_point_name="idle-ttl")]
    for key, ttl, elapsed in ((a, 60000, 0), (a, None, 8), (b, None, 9), (b, None, 10)):
        clock.now = origin + elapsed
        handle = kvcr.deposit({key: refs}, ttl_ms=ttl)
        assert dict(_poll_until(kvcr, bool))[handle][key].success
    assert kvcr.query([a]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    # A completed peer read must survive even if the owner dies before polling.
    pools = kvcr._core._local_dram._pools
    claims = pools.acquire_readers((b,), ((_TransferRef("peer", 0),),), ())
    assert claims
    clock.now += 0.0625
    pools.release_readers((b,), (claims[0][1],), success=True)
    print("ready", flush=True)
    time.sleep(60)


@pytest.mark.parametrize("live_service", ["inventory"], indirect=True)
@pytest.mark.parametrize(
    "expiry",
    [
        "live",
        "promote",
        "install",
        "guard",
        "all",
        "handback",
        "twice",
        "reuse",
        "override",
    ],
)
def test_idle_ttl_survives_promotion_and_handback(
    tmp_path, monkeypatch, live_service, expiry, guard_inventory
):
    service, spawn = live_service
    agent = _FileBackedNixlAgent()
    agent.state = "DONE"
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kw: kw)
    monkeypatch.setattr(kvcr_progress, "nixl_agent", agent.create)
    port = free_port()
    path = tmp_path / "ttl.data"
    origin = 100.0
    clock = _idle_clock(monkeypatch, origin + (68 if expiry == "promote" else 12))
    # Only A has a per-deposit TTL in this mode. B must stay untimed even
    # after a peer read on the promoted Guard.
    override_only = expiry == "override"
    child = spawn(
        "_ttl_primary_child",
        service.socket_path,
        path,
        port,
        origin,
        "override" if override_only else "seed",
    )
    _await_marker(child, "ready")
    guard = service._registry._guards[0]
    receiver, _ = guard_inventory
    assert not guard._serving
    with pytest.raises(BlockingIOError):
        receiver.recv(4096)
    if expiry == "install":
        prepare = guard._recovery.prepare_to_serve

        def expire_after_drain(records):
            clock.now = origin + 68
            return prepare(records)

        monkeypatch.setattr(guard._recovery, "prepare_to_serve", expire_after_drain)
    child.kill()
    child.wait(timeout=_TIMEOUT_SECONDS)
    _wait_until(lambda: guard._serving, timeout=_TIMEOUT_SECONDS)
    core = guard._core
    a, b = BlockKey(b"a"), BlockKey(b"b")
    assert core._idle_worker is None
    expired_at_start = expiry in ("promote", "install")
    assert core._idle_ttl.deadline(a) == (None if expired_at_start else origin + 68)
    assert core._idle_ttl.deadline(b) == (None if override_only else origin + 130.0625)
    assert (a in guard._recovery._g3_records) == (not expired_at_start)
    # A peer read completed on the promoted Guard renews the original period.
    pools = core._local_dram._pools
    clock.now += 6
    expected_b = None if override_only else clock.now + 120
    claims = pools.acquire_readers((b,), ((_TransferRef("peer", 0),),), ())
    assert claims
    pools.release_readers((b,), (claims[0][1],), success=True)
    _wait_until(lambda: core._idle_ttl.deadline(b) == expected_b)
    if expiry == "twice":
        child = spawn(
            "_ttl_primary_child", service.socket_path, path, port, origin, "resume"
        )
        _await_marker(child, "ready")
        assert not guard._serving
        clock.now = origin + 28
        child.kill()
        child.wait(timeout=_TIMEOUT_SECONDS)
        _wait_until(lambda: guard._serving, timeout=_TIMEOUT_SECONDS)
        expected_b = origin + 143
        assert guard._core._idle_ttl.deadline(a) == origin + 68
        assert guard._core._idle_ttl.deadline(b) == expected_b
    if expiry in ("guard", "all"):
        # The Guard has no disk backend. Its retained mapping must still expire.
        clock.now = origin + 68
        _wait_until(lambda: a not in core._block_record_map)
        assert a not in guard._recovery._g3_records
        assert ord("a") not in core._block_hash_map
        assert core.query([b]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    if expiry == "all":
        clock.now = expected_b
        _wait_until(lambda: b not in core._block_record_map)
    if expiry == "handback":
        write = guard._recovery._write_handback

        def expire_on_close(records):
            clock.now = origin + 68
            write(records)

        monkeypatch.setattr(guard._recovery, "_write_handback", expire_on_close)
    source = None
    if expiry == "reuse":
        source = ctypes.create_string_buffer(os.sysconf("SC_PAGE_SIZE"))

        def expire_on_read(*args, **kwargs):
            clock.now = origin + 68
            return read_handback(*args, **kwargs)

        monkeypatch.setattr(recovery_journal, "read_handback", expire_on_read)
    replacement = _make_kvcr(
        str(service.socket_path),
        str(path),
        port,
        "next",
        agent=agent,
        framework=source,
        idle_ttl_ms=None if override_only else 120000,
        ttl_sweep_interval_ms=125,
    )
    try:
        index = replacement._core._idle_ttl
        expire_on_guard = expiry not in ("live", "twice", "override")
        assert index.deadline(b) == (None if expiry == "all" else expected_b)
        assert index.deadline(a) == (None if expire_on_guard else origin + 68)
        assert replacement.query([a, b]) == [
            (QueryStatus.MISS, None)
            if expire_on_guard
            else (QueryStatus.FETCHABLE, CacheTier.G3),
            (QueryStatus.MISS, None)
            if expiry == "all"
            else (QueryStatus.HIT, CacheTier.LOCAL_G2),
        ]
        assert replacement._core._g3.telemetry_state()["g3_free_slots"] == int(
            expire_on_guard
        )
        if expiry == "reuse":
            # No worker sink. A new G2 publication must not overwrite the old
            # G3 mapping before the Guard reports its expiry.
            handle = replacement.deposit({a: [_mem_descriptor(end_point_name="next")]})
            assert dict(_poll_until(replacement, bool))[handle][a].success
            assert replacement.query([a]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
            receiver.settimeout(2)
        expected = [(a, "G3")] if expire_on_guard else []
        if expiry == "all":
            expected.append((b, "DRAM"))
        for key, tier in expected:
            assert msgspec.msgpack.decode(receiver.recv(4096)) == {
                "guard_index": 0,
                "generation": guard._spec.generation,
                "event": {"keys": [key], "tier": tier, "removed": True},
            }
        receiver.setblocking(False)
        with pytest.raises(BlockingIOError):
            receiver.recv(4096)
    finally:
        replacement.close()


@pytest.mark.parametrize(
    ("live_service", "expiry"),
    [
        ("inventory", "inactive"),
        ("inventory", "claimed"),
        ("inventory", "abort"),
        (1, "worker"),
    ],
    indirect=["live_service"],
)
def test_release_reclaim_per_deposit_ttl_and_legacy_peer(
    monkeypatch, live_service, guard_inventory, expiry
):
    service, _ = live_service
    agent = _FileBackedNixlAgent()
    agent.state = "DONE"
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kw: kw)
    monkeypatch.setattr(kvcr_progress, "nixl_agent", agent.create)
    port = free_port()
    source = ctypes.create_string_buffer(os.sysconf("SC_PAGE_SIZE"))
    key = BlockKey(b"idle")
    origin = 100.0
    clock = _idle_clock(monkeypatch, origin)
    events = []

    def claim():
        return _make_kvcr(
            str(service.socket_path),
            None,
            port,
            "owner",
            agent=agent,
            framework=source,
            inventory_sink=events.append,
        )

    first = claim()
    try:
        refs = [_mem_descriptor(end_point_name="owner")]
        # Upgrade an already mirrored key without a second physical write.
        for ttl in (None, 60000):
            handle = first.deposit({key: refs}, ttl_ms=ttl)
            assert dict(_poll_until(first, bool))[handle][key].success
    finally:
        first.close()
    with pytest.raises(KVCRServiceError, match="idle TTL"):
        KVCRClient(service.socket_path).claim(
            0, [("", len(source))], _DIGEST, ("127.0.0.1", port)
        )
    second = claim()
    try:
        assert second._core._idle_ttl.deadline(key) == origin + 60
        assert second.query([key]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        clock.now = origin + 8
        fetched = second.fetch([key])
        result = dict(_poll_until(second, bool))[fetched][key]
        assert result.success
        second.release([result.release_handle])
    finally:
        second.close()
    events.clear()
    receiver, _ = guard_inventory
    if expiry in ("inactive", "worker"):
        clock.now = origin + 68
    else:
        # The Guard already chose its baseline. Expire before the replacement
        # reads it or after decoding, before the core installs those slots.
        stage = "read_handback" if expiry == "claimed" else "install_recovery_records"
        original = getattr(recovery_journal, stage)

        def expire(*args, **kwargs):
            clock.now = origin + 68
            return original(*args, **kwargs)

        monkeypatch.setattr(recovery_journal, stage, expire)
    if expiry == "abort":

        def fail_after_install(*args):
            raise RuntimeError("listener failed")

        with monkeypatch.context() as patch:
            patch.setattr(
                recovery_journal.KVCRPoolHold, "hand_listener_to", fail_after_install
            )
            with pytest.raises(RuntimeError, match="listener failed"):
                claim()
    third = claim()
    try:
        assert third.query([key]) == [(QueryStatus.MISS, None)]
        assert (
            third._core._local_dram._pools.telemetry_state()["local_g2_free_slots"] == 1
        )
        if expiry != "worker":
            receiver.settimeout(2)
            event = msgspec.msgpack.decode(receiver.recv(4096))["event"]
            assert event == {"keys": [key], "tier": "DRAM", "removed": True}
            receiver.setblocking(False)
            assert not events
        else:
            assert [(e.keys, e.tier, e.removed) for e in events] == [
                ((key,), CacheTier.LOCAL_G2, True)
            ]
        if expiry == "claimed":
            handle = third.deposit({key: refs})
            assert dict(_poll_until(third, bool))[handle][key].success
            assert third._core._idle_ttl.deadline(key) is None
    finally:
        third.close()
    with pytest.raises(BlockingIOError):
        receiver.recv(4096)
