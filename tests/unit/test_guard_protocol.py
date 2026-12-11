# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import errno
import mmap
import os
import select
import socket
from typing import Any
from unittest.mock import MagicMock, Mock

import msgspec
import pytest
from _kvcr_test_utils import _wait_until

from kvcr.config import (
    G3Options,
    G4DocaMemosOptions,
    G4ObjectOptions,
    G4Options,
    LocalDramOptions,
)
from kvcr.runtime.control_channels import (
    KVCRGuardProtocolError,
    KVCRServiceError,
    KVCRSocketError,
)
from kvcr.service import protocol as protocol_module
from kvcr.service.memory import _JOURNAL_HEADER_BYTES, KVCRPoolSpec
from kvcr.service.protocol import (
    KVCRClient,
    KVCRPoolHold,
    PidfdLiveness,
    _Claim,
    _Error,
    _G3Config,
    _G4Config,
    _Granted,
    _Heartbeat,
    _PoolDescriptor,
    _Release,
    _Released,
    _TierConfig,
)

_GUARD_INDEX = 3
_POOL_LAYOUTS = [("pool0", 1024), ("pool1", 3072)]
# G4 spills one contiguous block per key, so its claims carry a single pool.
_G4_POOL_LAYOUTS = [("", 4096)]
_POOL_SIZES = (mmap.PAGESIZE, 2 * mmap.PAGESIZE)
_GENERATION = "a" * 32
_DEVICE = 2049
_INODE = 42
_DIGEST = "opaque digest: leave unchanged"
_JOURNAL_BYTES = 2 * _JOURNAL_HEADER_BYTES
_POOL_OFFSETS = (_JOURNAL_BYTES, _JOURNAL_BYTES + _POOL_SIZES[0])
_MAPPING_BYTES = _JOURNAL_BYTES + sum(_POOL_SIZES)
_TIER_CONFIG = _TierConfig(_POOL_LAYOUTS, None)
_WIRE_POOLS = tuple(
    _PoolDescriptor(name, size_bytes, block_size_bytes, offset_bytes)
    for (name, block_size_bytes), size_bytes, offset_bytes in zip(
        _POOL_LAYOUTS, _POOL_SIZES, _POOL_OFFSETS, strict=True
    )
)


def test_close_swaps_the_pidfd_under_its_lock() -> None:
    """Shutdown can race a failed claim's cleanup here; an unsynchronized swap
    lets both threads close, and the second can hit a reused descriptor."""

    liveness = PidfdLiveness(os.dup(0))
    lock = MagicMock()
    liveness._close_lock = lock

    liveness.close()
    liveness.close()

    # Both closes took the lock; only the first found a descriptor to close.
    assert lock.__enter__.call_count == 2
    assert liveness._pidfd == -1


def test_a_peer_pidfd_serves_polling_until_closed_then_refuses_use() -> None:
    """A peer pidfd polls until closed, then is refused; old kernels get why."""
    accepted, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        liveness = PidfdLiveness.from_peer_socket(accepted, os.pidfd_open(os.getpid()))
        poller = select.poll()
        poller.register(liveness.fileno(), select.POLLIN)
        assert poller.poll(0) == []  # the holder (this process) is still alive

        liveness.close()
        liveness.close()
        with pytest.raises(ValueError, match="pidfd is closed"):
            liveness.fileno()
    finally:
        accepted.close()
        peer.close()

    # A pidfd the kernel will not close is given up anyway: the holder is
    # gone whether or not the kernel agrees.
    stubborn = PidfdLiveness(999_999)  # never a live descriptor in this process
    stubborn.close()
    with pytest.raises(ValueError, match="pidfd is closed"):
        stubborn.fileno()
    stubborn.close()

    # A legacy kernel still requires the worker to supply its own pidfd.
    unsupported = Mock()
    unsupported.getsockopt.side_effect = OSError(errno.ENOPROTOOPT, "not supported")
    with pytest.raises(KVCRServiceError, match="worker pidfd is required"):
        PidfdLiveness.from_peer_socket(unsupported)


class _RecordingConnection:
    def __init__(
        self,
        responses: list[object | BaseException],
        events: list[str] | None = None,
    ) -> None:
        self.responses = responses
        self.events = events if events is not None else []
        self.sent: list[object] = []
        self.sent_fds: list[int] = []
        # Real descriptors (pool, then listener), because the claim closes them.
        self.received_fds = [os.open(os.devnull, os.O_RDONLY) for _ in range(2)]
        self.handed_fds: list[int] = []
        self.closed = False

    def send(self, message: object) -> None:
        self.events.append("send")
        self.sent.append(message)

    def send_with_fd(self, message: object, *file_descriptors: int) -> None:
        self.send(message)
        self.sent_fds.extend(file_descriptors)

    def receive_with_fd(
        self, decoder: object, expected_counts: Any
    ) -> tuple[object, list[int]]:
        message = self.receive(decoder)
        # Handing them over transfers ownership, exactly as the real channel does.
        self.handed_fds, self.received_fds = self.received_fds, []
        return message, self.handed_fds

    def _close_received(self) -> None:
        for file_descriptor in self.received_fds:
            os.close(file_descriptor)
        self.received_fds = []

    def receive(self, _decoder: object) -> object:
        self.events.append("receive")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    def close(self) -> None:
        self.events.append("connection.close")
        self.closed = True
        # Whatever the claim never took off our hands, exactly like a real one.
        self._close_received()


class _Attachment:
    def __init__(
        self,
        events: list[str] | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self._events = events
        self._close_error = close_error
        self.fd: int | None = None  # The pool descriptor it owns once attached.

    @property
    def address(self) -> int:
        return 1234

    def close(self) -> None:
        if self._events is not None:
            self._events.append("attachment.close")
        if self._close_error is not None:
            raise self._close_error
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def _attach_fd_owning(
    attachment: _Attachment | None = None, error: BaseException | None = None
) -> Mock:
    """An attach_fd that takes ownership of the descriptor, as the real one does."""

    def attach_fd(file_descriptor: int, _spec: object, **_: object) -> _Attachment:
        if error is not None:
            os.close(file_descriptor)
            raise error
        assert attachment is not None
        attachment.fd = file_descriptor
        return attachment

    return Mock(side_effect=attach_fd)


def _assert_closed(*file_descriptors: int) -> None:
    for file_descriptor in file_descriptors:
        with pytest.raises(OSError):
            os.fstat(file_descriptor)


def _grant(
    *,
    guard_index: int = _GUARD_INDEX,
    mapping_bytes: int = _MAPPING_BYTES,
    tier_config: _TierConfig = _TIER_CONFIG,
    pools: tuple[_PoolDescriptor, ...] = _WIRE_POOLS,
) -> _Granted:
    return _Granted(
        guard_index,
        KVCRPoolSpec(
            pool_id=f"pool_{_GUARD_INDEX}",
            path=f"/tmp/kvcr-pool_{_GUARD_INDEX}-{_GENERATION}",
            generation=_GENERATION,
            device=_DEVICE,
            inode=_INODE,
            mapping_bytes=mapping_bytes,
            journal_bytes=_JOURNAL_BYTES,
        ),
        tier_config,
        pools,
        1,
    )


def _grant_with_pool(index: int = 0, **changes) -> _Granted:
    pools = list(_WIRE_POOLS)
    pools[index] = msgspec.structs.replace(pools[index], **changes)
    return _grant(pools=tuple(pools))


def _local_dram(
    address: int = 1234,
    backend: str = "UCX",
    backend_options: dict[str, str] | None = None,
) -> LocalDramOptions:
    return LocalDramOptions(
        [
            (pool.name, address + pool.offset_bytes, pool.size_bytes)
            for pool in _WIRE_POOLS
        ],
        backend,
        {} if backend_options is None else backend_options,
    )


def _connect_with(
    monkeypatch: pytest.MonkeyPatch,
    connection: _RecordingConnection,
) -> None:
    monkeypatch.setattr(
        protocol_module.FramedConnection,
        "connect",
        lambda _endpoint: connection,
    )


def test_pool_descriptor_constraints_are_part_of_the_wire_contract() -> None:
    with pytest.raises(ValueError, match="positive"):
        _PoolDescriptor("pool", 0, 1)
    with pytest.raises(ValueError, match="complete KV block"):
        _PoolDescriptor("pool", 1023, 1024)


def test_g3_config_validates_paths_and_tier_capacity() -> None:
    good = {
        "paths": ("/g3/a",),
        "capacity_bytes_per_file": 1,
        "backend": "FILE",
        "backend_options": {},
    }
    with pytest.raises(ValueError, match="absolute"):
        _G3Config(**{**good, "paths": ("g3/a",)})
    with pytest.raises(ValueError, match="unique"):
        _G3Config(**{**good, "paths": ("/g3/a", "/g3//a")})

    with pytest.raises(ValueError, match="page-aligned"):
        _TierConfig(
            _POOL_LAYOUTS,
            _G3Config(**{**good, "capacity_bytes_per_file": mmap.PAGESIZE}),
        )
    with pytest.raises(ValueError, match="at least one complete slot"):
        _TierConfig(
            [("pool", mmap.PAGESIZE)],
            _G3Config(**{**good, "capacity_bytes_per_file": mmap.PAGESIZE - 1}),
        )
    with pytest.raises(ValueError, match="page-aligned"):
        _TierConfig(
            [("pool", mmap.PAGESIZE // 2)],
            _G3Config(**{**good, "capacity_bytes_per_file": mmap.PAGESIZE}),
        )

    tier = _TierConfig(
        [("full", 2 * mmap.PAGESIZE), ("swa", mmap.PAGESIZE)],
        _G3Config(**{**good, "capacity_bytes_per_file": 2 * mmap.PAGESIZE - 1}),
    )
    assert (
        msgspec.msgpack.decode(msgspec.msgpack.encode(tier), type=_TierConfig) == tier
    )


@pytest.mark.parametrize("options", [{}, {"use_aio": "true"}])
def test_g3_claim_normalizes_equivalent_backend_defaults(
    monkeypatch, tmp_path, options
):
    g3 = G3Options(
        paths=(tmp_path / "g3.data",),
        capacity_bytes_per_file=mmap.PAGESIZE,
        backend="POSIX",
        backend_options=options,
    )
    layouts = [(pool.name, mmap.PAGESIZE) for pool in _WIRE_POOLS]
    tier = _TierConfig(
        layouts,
        _G3Config((str(g3.paths[0]),), mmap.PAGESIZE, "POSIX", {"use_aio": "true"}),
    )
    pools = tuple(
        msgspec.structs.replace(pool, block_size_bytes=mmap.PAGESIZE)
        for pool in _WIRE_POOLS
    )
    connection = _RecordingConnection(
        [_grant(tier_config=tier, pools=pools), _Released(1)]
    )
    _connect_with(monkeypatch, connection)
    monkeypatch.setattr(
        protocol_module.KVCRPoolAttachment,
        "attach_fd",
        _attach_fd_owning(_Attachment()),
    )
    hold = KVCRClient("/unused").claim(
        _GUARD_INDEX, layouts, _DIGEST, ("127.0.0.1", 5555), g3=g3
    )
    try:
        assert connection.sent[0].tier_config == tier
        assert dict(g3.backend_options) == options
    finally:
        hold.release()
    _assert_closed(*connection.handed_fds)


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="default-dram"),
        pytest.param(
            {
                "remote_fw_dram_backend": "LIBFABRIC",
                "remote_fw_dram_backend_options": {"num_threads": "8"},
            },
            id="custom-dram-options",
        ),
    ],
)
def test_claim_and_release_round_trip_typed_messages_and_geometry(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, Any],
) -> None:
    """A claim/release round-trips typed wire messages, geometry, and ownership."""
    events: list[str] = []
    tier = _TierConfig(_POOL_LAYOUTS, None, **overrides)
    expected_tier_wire = {"pool_layouts": _POOL_LAYOUTS, "g3": None, **overrides}
    grant = msgspec.structs.replace(
        _grant(tier_config=tier), dead_incarnations=("dead-primary",)
    )
    decoded = protocol_module._CLAIM_RESPONSE_DECODER.decode(
        msgspec.msgpack.encode(grant)
    )
    connection = _RecordingConnection([decoded, _Released(1)], events)
    attachment = _Attachment(events)
    attach = _attach_fd_owning(attachment)
    _connect_with(monkeypatch, connection)
    monkeypatch.setattr(protocol_module.KVCRPoolAttachment, "attach_fd", attach)

    hold = KVCRClient("/unused").claim(
        _GUARD_INDEX,
        _POOL_LAYOUTS,
        _DIGEST,
        ("127.0.0.1", 5555),
        **overrides,
    )

    assert hold._incarnation
    assert hold._dead_incarnations == ("dead-primary",)
    assert msgspec.to_builtins(connection.sent[0]) == {
        "type": "claim",
        "guard_index": _GUARD_INDEX,
        "compatibility_digest": _DIGEST,
        "tier_config": expected_tier_wire,
        "control_host": "127.0.0.1",
        "control_port": 5555,
        "version": 1,
        "incarnation": hold._incarnation,
    }
    grant_wire = msgspec.to_builtins(grant)
    assert grant_wire["dead_incarnations"] == ("dead-primary",)
    assert grant_wire["type"] == "granted"
    assert grant_wire["version"] == 1
    assert grant_wire["guard_index"] == _GUARD_INDEX
    assert grant_wire["tier_config"] == expected_tier_wire
    assert grant_wire["pools"] == msgspec.to_builtins(_WIRE_POOLS)
    pool_fd = connection.handed_fds[0]
    attach.assert_called_once_with(pool_fd, grant.spec)
    assert hold.local_dram == _local_dram(
        backend=tier.remote_fw_dram_backend,
        backend_options=tier.remote_fw_dram_backend_options,
    )
    # The endpoint a Guard will answer on, handed over with the grant.
    assert hold._control_listener_fd == connection.handed_fds[-1]

    hold.release()

    # Released rather than disowned, so the hold closes what it was given.
    _assert_closed(*connection.handed_fds)
    assert len(connection.sent_fds) == 1  # The claim carried the worker pidfd.
    assert msgspec.to_builtins(connection.sent[-1]) == {
        "type": "release",
        "version": 1,
        "activated": True,
    }
    assert msgspec.to_builtins(_Released(1)) == {"type": "released", "version": 1}
    assert msgspec.to_builtins(_Error("failure", 1)) == {
        "type": "error",
        "message": "failure",
        "version": 1,
    }
    assert events == [
        "send",
        "receive",
        "attachment.close",
        "send",
        "receive",
        "connection.close",
    ]


def test_tier_config_omits_default_dram_options_for_mixed_version_compat() -> None:
    class _LegacyTierConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
        pool_layouts: list[tuple[str, int]]
        g3: _G3Config | None
        remote_fw_dram_backend: str = "UCX"

    legacy = _LegacyTierConfig(_POOL_LAYOUTS, None)
    decoded_new = msgspec.msgpack.decode(
        msgspec.msgpack.encode(legacy), type=_TierConfig
    )
    assert decoded_new == _TierConfig(_POOL_LAYOUTS, None)
    assert (
        msgspec.msgpack.decode(
            msgspec.msgpack.encode(decoded_new), type=_LegacyTierConfig
        )
        == legacy
    )


@pytest.mark.parametrize(
    ("reply", "mapping_error"),
    [
        pytest.param(_grant(guard_index=_GUARD_INDEX + 1), None, id="wrong-guard"),
        pytest.param(
            _grant(
                tier_config=_TierConfig(
                    [("pool0", _POOL_LAYOUTS[0][1] * 2), _POOL_LAYOUTS[1]], None
                )
            ),
            None,
            id="wrong-tier-layout",
        ),
        pytest.param(_grant(pools=_WIRE_POOLS[:1]), None, id="wrong-pool-count"),
        pytest.param(
            _grant_with_pool(block_size_bytes=_POOL_LAYOUTS[0][1] * 2),
            None,
            id="wrong-pool-block-size",
        ),
        pytest.param(
            _grant_with_pool(1, offset_bytes=_POOL_OFFSETS[1] + mmap.PAGESIZE),
            None,
            id="noncontiguous-offset",
        ),
        pytest.param(_grant_with_pool(size_bytes=_POOL_SIZES[0] + 1), None, id="size"),
        pytest.param(
            _grant(mapping_bytes=_MAPPING_BYTES + mmap.PAGESIZE), None, id="mapping"
        ),
        pytest.param(
            KVCRGuardProtocolError("invalid granted message"),
            None,
            id="undecodable-grant",
        ),
        pytest.param(_grant(), PermissionError("mapping failed"), id="mapping-failed"),
    ],
)
def test_a_failed_claim_is_released_without_masking_the_original(
    monkeypatch: pytest.MonkeyPatch,
    reply: _Granted | BaseException,
    mapping_error: BaseException | None,
) -> None:
    """A failed claim hands the pool back and raises the original, unmasked error."""
    # A rollback that itself fails must not mask the mapping error either.
    rollback_reply: object = (
        ConnectionResetError("rollback failed") if mapping_error else _Released(1)
    )
    connection = _RecordingConnection([reply, rollback_reply])
    attach = _attach_fd_owning(error=mapping_error)
    _connect_with(monkeypatch, connection)
    monkeypatch.setattr(protocol_module.KVCRPoolAttachment, "attach_fd", attach)

    original = mapping_error or (reply if isinstance(reply, BaseException) else None)
    with pytest.raises(
        type(original) if original is not None else KVCRGuardProtocolError
    ) as raised:
        KVCRClient("/unused").claim(
            _GUARD_INDEX, _POOL_LAYOUTS, _DIGEST, ("127.0.0.1", 5555)
        )

    if original is not None:
        assert raised.value is original
    # A mismatched or undecodable grant is refused before the pool is mapped.
    assert attach.call_count == (1 if mapping_error else 0)
    claim, release = connection.sent
    assert isinstance(claim, _Claim)
    # Unactivated: this claim never served, so the Guard may resume.
    assert release == _Release(1, activated=False)
    assert connection.closed is True
    # Whichever way it failed, no descriptor the claim was handed is left open.
    _assert_closed(*connection.handed_fds)


def test_release_failures_leave_a_retry_and_report_a_lost_acknowledgement() -> None:
    """An unmap failure leaves the lease retryable; a lost release ack is reported."""
    events: list[str] = []
    unmap_error = BufferError("mapping is exported")
    attachment = _Attachment(events, close_error=unmap_error)
    connection = _RecordingConnection(
        [ConnectionResetError("release acknowledgement was lost")], events
    )
    hold = KVCRPoolHold(
        local_dram=_local_dram(attachment.address),
        _pools=_WIRE_POOLS,
        _attachment=attachment,
        _connection=connection,
    )

    with pytest.raises(BufferError, match="mapping is exported") as raised:
        hold.release()

    # The lease is untouched: nothing sent, connection open for a later release.
    assert raised.value is unmap_error
    assert connection.sent == []
    assert connection.closed is False
    assert events == ["attachment.close"]

    attachment._close_error = None

    with pytest.raises(KVCRSocketError, match="acknowledgement was lost"):
        hold.release()

    # The retry proceeded, and the lost ack still surrendered the connection.
    assert connection.sent == [_Release(1)]
    assert connection.closed is True
    assert events == [
        "attachment.close",
        "attachment.close",
        "send",
        "receive",
        "connection.close",
    ]


def test_failed_unmap_keeps_heartbeat_armed() -> None:
    attachment = _Attachment(close_error=BufferError("mapping is exported"))
    connection = _RecordingConnection([_Released(1)])
    hold = KVCRPoolHold(
        local_dram=_local_dram(attachment.address),
        _pools=_WIRE_POOLS,
        _attachment=attachment,
        _connection=connection,
        _heartbeat_enabled=True,
    )
    try:
        with pytest.raises(BufferError, match="mapping is exported"):
            hold.release()
        assert not hold._heartbeat_stop.is_set()
        _wait_until(
            lambda: any(isinstance(message, _Heartbeat) for message in connection.sent),
            timeout=1,
        )
    finally:
        attachment._close_error = None
        hold.release()


def test_pool_hold_starts_heartbeat_only_when_granted(monkeypatch) -> None:
    thread = Mock()
    monkeypatch.setattr(protocol_module.threading, "Thread", Mock(return_value=thread))
    kwargs = dict(
        local_dram=_local_dram(),
        _pools=_WIRE_POOLS,
        _attachment=_Attachment(),
        _connection=_RecordingConnection([]),
    )

    KVCRPoolHold(**kwargs)
    thread.start.assert_not_called()
    KVCRPoolHold(**kwargs, _heartbeat_enabled=True)
    thread.start.assert_called_once_with()


def test_g4_config_round_trips_to_a_replacement_guard(tmp_path) -> None:
    options = G4Options(
        root=tmp_path,
        backend="POSIX",
        backend_options={"use_uring": "true"},
        use_direct_io=False,
    )
    wire = _G4Config.from_options(options)
    tier = _TierConfig(_G4_POOL_LAYOUTS, None, g4=wire)
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(tier), type=_TierConfig)

    assert decoded.g4 == wire
    restored = decoded.g4.options()
    # A replacement Guard opens the same storage this worker configured.
    assert restored.root == tmp_path.expanduser().resolve()
    for field in options.__struct_fields__:
        if field != "root":
            assert getattr(restored, field) == getattr(options, field), field

    # The claimant may start long after the claim, so a relative root, which
    # resolves against whatever directory it happens to run in, is refused.
    with pytest.raises(ValueError, match="absolute"):
        _G4Config(root="relative/root")
    with pytest.raises(ValueError, match="G4 file backend"):
        _G4Config(root=str(tmp_path), backend="")


def test_tier_config_without_g4_stays_backward_compatible() -> None:
    tier = _TierConfig(_POOL_LAYOUTS, None)
    assert tier.g4 is None
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(tier), type=_TierConfig)
    assert decoded == tier


def test_g4_object_config_round_trips_with_its_credentials(tmp_path) -> None:
    options = G4Options(
        obj=G4ObjectOptions(
            bucket="blocks",
            endpoint="http://127.0.0.1:9000",
            access_key="key",
            secret_key="secret",
            prefix="tenant-a",
            region="us-east-1",
            accelerated=True,
            backend_options={"num_threads": "4"},
        )
    )
    wire = _G4Config.from_options(options)
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(_TierConfig(_G4_POOL_LAYOUTS, None, g4=wire)),
        type=_TierConfig,
    )

    assert decoded.g4 == wire
    restored = decoded.g4.options()
    # A replacement Guard needs the credentials to reach the same bucket.
    assert restored.obj == options.obj
    assert restored.root is None


def test_g4_memos_config_round_trips_to_a_replacement_guard() -> None:
    options = G4Options(
        memos=G4DocaMemosOptions(
            device_name="/dev/nvme0n1",
            prefix="tenant-a",
            num_tasks=8,
            nguid="abcd",
        )
    )
    wire = _G4Config.from_options(options)
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(_TierConfig(_G4_POOL_LAYOUTS, None, g4=wire)),
        type=_TierConfig,
    )

    assert decoded.g4 == wire
    assert decoded.g4.options().memos == options.memos


def test_g4_config_carries_both_object_and_memos_targets() -> None:
    options = G4Options(
        obj=G4ObjectOptions(
            bucket="blocks",
            endpoint="http://127.0.0.1:9000",
            access_key="key",
            secret_key="secret",
            prefix="tenant-a",
        ),
        memos=G4DocaMemosOptions(device_name="/dev/nvme0n1", prefix="tenant-a"),
    )
    restored = _G4Config.from_options(options).options()
    # A deposit mirrored to both targets must stay mirrored after a handover.
    assert restored.obj == options.obj
    assert restored.memos == options.memos


def test_g4_write_options_round_trip_and_need_one_pool(tmp_path) -> None:
    options = G4Options(
        root=tmp_path,
        prefix="tenant-a",
        max_write_batch=8,
        max_inflight_writes=4,
        write_workers=2,
        spill_ahead_blocks=3,
    )
    wire = _G4Config.from_options(options)
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(_TierConfig(_G4_POOL_LAYOUTS, None, g4=wire)),
        type=_TierConfig,
    )

    assert decoded.g4 == wire
    restored = decoded.g4.options()
    for field in ("prefix", "max_write_batch", "max_inflight_writes"):
        assert getattr(restored, field) == getattr(options, field), field
    assert restored.write_workers == 2
    assert restored.spill_ahead_blocks == 3

    # A spill writes one contiguous block per key, so a claim that splits the
    # block across pools could not be served after a handover either.
    with pytest.raises(ValueError, match="one pool"):
        _TierConfig(_POOL_LAYOUTS, None, g4=wire)
    with pytest.raises(ValueError, match="write_workers"):
        _G4Config(root=str(tmp_path), write_workers=9, max_inflight_writes=4)


def test_g4_read_and_breaker_options_round_trip(tmp_path) -> None:
    options = G4Options(
        root=tmp_path,
        prefix="tenant-a",
        max_query_keys=7,
        max_read_batch=2,
        max_inflight_reads=1,
        read_workers=3,
        max_cached_keys=8,
        max_persisted_keys=9,
        max_pending_queries=2,
        max_pending_query_keys=10,
        max_pending_fills=3,
        max_pending_read_bytes=4096,
        direct_delivery=False,
        trust_own_writes=True,
        poll_interval_seconds=0.25,
        breaker_failures=0,
        breaker_min_backoff_seconds=0.5,
        breaker_max_backoff_seconds=4.0,
    )
    wire = _G4Config.from_options(options)
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(_TierConfig(_G4_POOL_LAYOUTS, None, g4=wire)),
        type=_TierConfig,
    )
    assert decoded.g4 == wire
    restored = decoded.g4.options()
    assert restored.root == tmp_path.expanduser().resolve()
    # Every other option must survive: a field added to G4Options but not to
    # _G4Config would silently fall back to its default after a handover.
    for field in options.__struct_fields__:
        if field != "root":
            assert getattr(restored, field) == getattr(options, field), field

    with pytest.raises(ValueError, match="max_pending_fills"):
        _G4Config(root=str(tmp_path), max_pending_fills=0)
    with pytest.raises(ValueError, match="breaker"):
        _G4Config(
            root=str(tmp_path),
            breaker_min_backoff_seconds=9.0,
            breaker_max_backoff_seconds=1.0,
        )
