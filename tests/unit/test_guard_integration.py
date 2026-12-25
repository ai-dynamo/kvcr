# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Real-process Guard promotion through the journal and peer G2 path."""

import ctypes
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace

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
    _record_hint_results,
    _recovered_record,
    _router_hint,
    _use_nixl_agent,
    _wait_until,
    free_port,
)
from test_hints_fetch import _envelope, _independent

from kvcr import KVCR, KVCRBindings, KVCRClient
from kvcr.backends.local_dram_pools import _LocalDramResidency, _LocalDramState
from kvcr.config import (
    G3Options,
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
)
from kvcr.hints.results import HintStatus
from kvcr.runtime import progress as kvcr_progress
from kvcr.runtime.control_channels import ZmqPeerControlChannel
from kvcr.service.guard import _Guard
from kvcr.service.recovery_journal import (
    RecoveryJournal,
    _recovery_frames,
    read_handback,
)
from kvcr.service.server import _KVCRService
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
            ),
            KVCRBindings(
                pinning.request_pin,
                pinning.poll_pin_results,
                pinning.release_pin,
                key_adapter=_KEY_ADAPTER,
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


def _offering_primary_child(
    socket_path: str, control_port: str, target_endpoint: str
) -> None:
    """Claim the pool, offer one block to a peer, then poll until killed."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    agent = _FileBackedNixlAgent()
    agent.state = "DONE"
    source = ctypes.create_string_buffer(b"B" * page_size, page_size)
    kvcr = _make_kvcr(
        socket_path, None, control_port, "offering", agent=agent, framework=source
    )
    key = BlockKey(b"resident-b")
    operation = kvcr.deposit({key: [_mem_descriptor(end_point_name="offering")]})
    assert dict(_poll_until(kvcr, bool))[operation][key].success
    hint = _independent("offer", target_endpoint, [ord("b")], "kv.prefetch")
    kvcr.submit_hint(_envelope(hint))
    print("ready", flush=True)
    while True:
        kvcr.poll_completed()
        time.sleep(0.001)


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
            remote_fw_dram=RemoteFWDramOptions(
                eager_ctrl_connect=False, compatibility_digest=_DIGEST
            ),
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


def test_capacity_guard_takes_and_returns_a_block_over_real_nixl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _zmq_context: None
) -> None:
    """With nothing faked, a block moves into a capacity-only Guard and back."""
    monkeypatch.setattr(
        kvcr_progress, "_STARTUP_TIMEOUT_SECONDS", _REAL_NIXL_TIMEOUT_SECONDS
    )
    if not _real_nixl_available():
        pytest.skip("no runnable NIXL agent on this machine")
    page_size = os.sysconf("SC_PAGE_SIZE")
    layout = _real_nixl_layout(False)
    payload = bytes(range(256)) * (page_size // 256)
    # The block is deposited from the first page and returns to the second.
    framework = ctypes.create_string_buffer(payload, 2 * page_size)
    pool = ctypes.create_string_buffer(page_size)
    pinning = FakePrimaryPinning()
    guard_control = ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1")
    with (
        closing(
            _KVCRService(
                tmp_path / "service.sock",
                tmp_path,
                guard_count=1,
                pool_sizes_bytes=(page_size,),
                journal_bytes=2 * page_size,
                compatibility_digest=_DIGEST,
                capacity_control=guard_control,
            )
        ) as service,
        closing(
            KVCR(
                KVCRConfig(
                    nixl_agent_name="real-worker",
                    pool_layouts=layout,
                    nixl_listen_port=0,
                    operation_timeout_ms=_REAL_NIXL_TIMEOUT_SECONDS * 1000,
                    abandon_timeout_ms=_REAL_NIXL_TIMEOUT_SECONDS * 2000,
                ),
                KVCRBindings(
                    pinning.request_pin,
                    pinning.poll_pin_results,
                    pinning.release_pin,
                    key_adapter=_KEY_ADAPTER,
                    framework_control=ZmqPeerControlChannel(
                        "127.0.0.1", free_port(), "127.0.0.1"
                    ),
                ),
                KVCRBackendConfigs(
                    framework_regions=_real_nixl_regions(
                        ctypes.addressof(framework), layout, count=2
                    ),
                    local_dram=LocalDramOptions(
                        [("", ctypes.addressof(pool), page_size)]
                    ),
                    remote_fw_dram=RemoteFWDramOptions(
                        eager_ctrl_connect=False, compatibility_digest=_DIGEST
                    ),
                ),
            )
        ) as worker,
    ):
        key = BlockKey(b"resident-b")

        def finish(operation) -> None:
            completed = _poll_until(worker, bool, timeout=_REAL_NIXL_TIMEOUT_SECONDS)
            assert dict(completed)[operation][key].success

        finish(worker.deposit({key: _real_nixl_refs("real-worker", layout)}))
        # A move, so that the worker keeps no copy it could read back instead.
        offer = _independent("offer", guard_control.endpoint, [ord("b")], "kv.move")
        worker.submit_hint(_envelope(offer))
        guard = service._registry._guards[0]

        def moved() -> bool:
            # The worker reports a miss as soon as the move starts, so ask the Guard.
            worker.poll_completed()
            return (
                guard._serving
                and guard._core.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
                and not _has_outstanding_operations(worker)
            )

        _wait_until(moved, timeout=_REAL_NIXL_TIMEOUT_SECONDS)
        assert worker.query((key,)) == [(QueryStatus.MISS, None)]

        worker.submit_hint(_router_hint(guard_control.endpoint, (ord("b"),)), "back")
        refs = _real_nixl_refs("real-worker", layout, element_index=1)
        finish(worker.deliver({key: refs}, request_id="back"))
        assert framework.raw[page_size:] == payload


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
            remote_options=RemoteFWDramOptions(
                eager_ctrl_connect=False, compatibility_digest=_DIGEST
            ),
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


@pytest.mark.parametrize(
    ("digest", "reason"), [(_DIGEST, None), ("other", "layout_mismatch")]
)
def test_promoted_guard_serves_only_pulls_with_the_service_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_service: tuple[_KVCRService, Callable[..., subprocess.Popen[str]]],
    digest: str,
    reason: str | None,
) -> None:
    """A Guard checks a pull against the digest its dead primary claimed with."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    control_port = free_port()
    guard_agent = _FileBackedNixlAgent()
    guard_agent.state = "DONE"
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kwargs: kwargs)
    monkeypatch.setattr(kvcr_progress, "nixl_agent", guard_agent.create)
    service, spawn = live_service

    primary = spawn(
        "_primary_child",
        service.socket_path,
        tmp_path / "g3.data",
        control_port,
        "primary",
    )
    _await_marker(primary, "ready")
    guard = service._registry._guards[0]
    primary.kill()
    primary.wait(timeout=_TIMEOUT_SECONDS)
    _wait_until(lambda: guard._serving, timeout=_TIMEOUT_SECONDS)

    target_agent = FakeNixlAgent(b"target-md")
    target_memory = ctypes.create_string_buffer(page_size)
    target = _new_kvcr(
        target_agent,
        FakePrimaryPinning(),
        ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1"),
        KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", page_size)],
            operation_timeout_ms=5000,
            abandon_timeout_ms=10_000,
        ),
        key_adapter=_KEY_ADAPTER,
        remote_options=RemoteFWDramOptions(
            eager_ctrl_connect=False, compatibility_digest=digest
        ),
        framework_regions=[
            RegionDescriptor(addr=ctypes.addressof(target_memory), size=page_size)
        ],
    )
    try:
        key = BlockKey(b"resident-b")
        hint = _router_hint(f"tcp://127.0.0.1:{control_port}", (ord("b"),))
        target.submit_hint(hint, request_id="pull")
        operation = target.deliver({key: [_mem_descriptor()]}, request_id="pull")
        completed: list = []

        def settled() -> bool:
            if guard_agent.released_xfers:
                # The fakes share no transport: hand over the write's notification.
                name = guard._core.nixl_agent_name
                target_agent.notifs[name] = [guard_agent.xfers[0][5]]
            completed.extend(target.poll_completed())
            return bool(completed)

        _wait_until(settled, timeout=_TIMEOUT_SECONDS)
        result = dict(completed)[operation][key]
        assert (result.success, result.reason) == (reason is None, reason)
        if reason is None:
            assert target_memory.raw == b"B" * page_size
        else:
            assert not guard_agent.xfers
    finally:
        target.close()


def test_offered_pull_retries_against_the_promoted_guard(
    monkeypatch: pytest.MonkeyPatch,
    live_service: tuple[_KVCRService, Callable[..., subprocess.Popen[str]]],
) -> None:
    """The offering worker dies before the pull; its Guard serves the retry."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    control_port = free_port()
    source_endpoint = f"tcp://127.0.0.1:{control_port}"
    guard_agent = _FileBackedNixlAgent()
    guard_agent.state = "DONE"
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kwargs: kwargs)
    monkeypatch.setattr(kvcr_progress, "nixl_agent", guard_agent.create)
    service, spawn = live_service

    control = ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1")
    offered = threading.Event()
    pulls_quoting: list[str] = []
    recv, send = control.recv, control.send

    def watch_recv() -> list[tuple[bytes, float]]:
        messages = recv()
        for message, _ in messages:
            if msgspec.msgpack.decode(message)["type"] == "keys_to_fetch":
                offered.set()
        return messages

    def watch_send(endpoint: str, message: bytes) -> bool:
        payload = msgspec.msgpack.decode(message)
        if payload["type"] == "start_write":
            pulls_quoting.append(payload.get("source_incarnation"))
        return send(endpoint, message)

    monkeypatch.setattr(control, "recv", watch_recv)
    monkeypatch.setattr(control, "send", watch_send)
    target_agent = FakeNixlAgent(b"target-md")
    target_memory = ctypes.create_string_buffer(page_size)
    target = _new_kvcr(
        target_agent,
        FakePrimaryPinning(),
        control,
        KVCRConfig(nixl_agent_name="target", pool_layouts=[("", page_size)]),
        key_adapter=_KEY_ADAPTER,
        remote_options=RemoteFWDramOptions(compatibility_digest=_DIGEST),
        local_dram=LocalDramOptions([("", ctypes.addressof(target_memory), page_size)]),
    )
    # A frozen clock keeps the primary's last answer fresh, so the pull goes
    # out quoting it and only the refusal can name the Guard.
    target._core._clock = lambda: 0.0
    reports = _record_hint_results(monkeypatch, target)
    try:
        primary = spawn(
            "_offering_primary_child",
            service.socket_path,
            control_port,
            control.endpoint,
        )
        _await_marker(primary, "ready")
        # A request hint connects to the primary, so the target learns its process.
        target.submit_hint(_router_hint(source_endpoint, (ord("b"),)), "connect")
        sources = target._core._remote_fw_dram._dangling_ops.sources
        _wait_until(
            lambda: source_endpoint in sources and offered.is_set(),
            timeout=_TIMEOUT_SECONDS,
        )
        primary_incarnation = sources[source_endpoint]
        guard = service._registry._guards[0]
        primary.kill()
        primary.wait(timeout=_TIMEOUT_SECONDS)
        _wait_until(lambda: guard._serving, timeout=_TIMEOUT_SECONDS)

        # The offer is acted on only here, by the owner thread.
        outcomes: list = []

        def settled() -> bool:
            if guard_agent.released_xfers:
                # The fakes share no transport: hand over the write's notification.
                name = guard._core.nixl_agent_name
                target_agent.notifs[name] = [guard_agent.xfers[0][5]]
            target.poll_completed()
            outcomes[:] = [
                report
                for report in reports
                if report.action_id == "offer"
                and report.status is not HintStatus.ACCEPTED
            ]
            return bool(outcomes)

        _wait_until(settled, timeout=_TIMEOUT_SECONDS)
        assert outcomes[0].status is HintStatus.COMPLETED, outcomes[0]
        assert target_memory.raw == b"B" * page_size
        assert pulls_quoting == [
            primary_incarnation,
            guard._core._remote_fw_dram._dangling_ops.incarnation,
        ]
    finally:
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
        assert replacement._core._remote_fw_dram._dangling_ops.dead_incarnations == {
            idle_incarnation,
            primary_incarnation,
        }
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
