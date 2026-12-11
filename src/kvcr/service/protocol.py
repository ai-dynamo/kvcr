# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The wire between a KVCR worker and KVCR-Service, and the client half."""

import contextlib
import errno
import logging
import mmap
import os
import socket
import struct
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import Annotated, Literal

import msgspec

from ..backends.local_disk import _normalize_g3_backend_options
from ..config import (
    G3Options,
    G4DocaMemosOptions,
    G4ObjectOptions,
    G4Options,
    LocalDramOptions,
    _normalize_backend_options,
    _validate_pool_layouts,
)
from ..runtime.control_channels import (
    FramedConnection,
    KVCRGuardProtocolError,
    KVCRServiceError,
    KVCRSocketError,
)
from ..types import PoolBlockLayouts
from .memory import KVCRPoolAttachment, KVCRPoolSpec, _compute_pool_geometry

logger = logging.getLogger(__name__)

ProtocolVersion = Literal[1]
_PROTOCOL_VERSION: ProtocolVersion = 1

# SO_PEERPIDFD requires Linux 6.5 or later.
_SO_PEERPIDFD_FALLBACK = 77
_SO_PEERPIDFD = getattr(socket, "SO_PEERPIDFD", _SO_PEERPIDFD_FALLBACK)
_HEARTBEAT_SECONDS = 0.05
# A missed deadline SIGKILLs the primary, so keep the floor clear of GC pauses.
_MIN_HEARTBEAT_TIMEOUT_SECONDS = 20 * _HEARTBEAT_SECONDS


class _G3Config(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    # Constrained here because the claimant that opens G3 under these terms is a
    # replacement started long after this claim was accepted.
    paths: Annotated[tuple[str, ...], msgspec.Meta(min_length=1)]
    capacity_bytes_per_file: Annotated[int, msgspec.Meta(gt=0)]
    backend: Annotated[str, msgspec.Meta(min_length=1)]
    backend_options: dict[str, str]

    def __post_init__(self) -> None:
        if not all(os.path.isabs(path) for path in self.paths):
            raise ValueError("G3 paths must be absolute")
        resolved = {os.path.realpath(path) for path in self.paths}
        if len(resolved) != len(self.paths):
            raise ValueError("G3 file paths must be unique")


class _G4Config(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Serializable G4 configuration shared with a replacement Guard.

    G4 is shared storage, so a Guard that takes a pool over keeps serving the
    blocks its worker wrote. The claimant that opens G4 under these terms may
    start long after this claim was accepted, so the root is resolved here.
    """

    root: str | None = None
    backend: Annotated[str, msgspec.Meta(min_length=1)] = "POSIX"
    backend_options: dict[str, str] = msgspec.field(default_factory=dict)
    use_direct_io: bool = False
    # Object credentials reach a replacement Guard over the service socket.
    obj: G4ObjectOptions | None = None
    memos: G4DocaMemosOptions | None = None
    prefix: str = "kvcr"
    max_write_batch: int = 64
    max_inflight_writes: int = 16
    write_workers: int = 1
    spill_ahead_blocks: int = 16
    max_query_keys: int = 64
    max_read_batch: int = 64
    max_inflight_reads: int = 4
    read_workers: int = 1
    max_cached_keys: int = 4096
    max_persisted_keys: int = 65536
    max_pending_queries: int = 16
    max_pending_query_keys: int = 65536
    max_pending_fills: int = 16
    max_pending_read_bytes: int = 64 * 1024**3
    direct_delivery: bool = True
    trust_own_writes: bool = False
    poll_interval_seconds: float = 0.001
    breaker_failures: int = 3
    breaker_min_backoff_seconds: float = 1.0
    breaker_max_backoff_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.root is not None and not os.path.isabs(self.root):
            raise ValueError("G4 file root must be absolute")
        # Reuse the public validation rather than repeating it on the wire.
        self.options()

    @classmethod
    def from_options(cls, options: G4Options) -> "_G4Config":
        return cls(
            root=(
                str(options.root.expanduser().resolve())
                if options.root is not None
                else None
            ),
            backend=options.backend,
            backend_options=dict(options.backend_options),
            use_direct_io=options.use_direct_io,
            obj=options.obj,
            memos=options.memos,
            prefix=options.prefix,
            max_write_batch=options.max_write_batch,
            max_inflight_writes=options.max_inflight_writes,
            write_workers=options.write_workers,
            spill_ahead_blocks=options.spill_ahead_blocks,
            max_query_keys=options.max_query_keys,
            max_read_batch=options.max_read_batch,
            max_inflight_reads=options.max_inflight_reads,
            read_workers=options.read_workers,
            max_cached_keys=options.max_cached_keys,
            max_persisted_keys=options.max_persisted_keys,
            max_pending_queries=options.max_pending_queries,
            max_pending_query_keys=options.max_pending_query_keys,
            max_pending_fills=options.max_pending_fills,
            max_pending_read_bytes=options.max_pending_read_bytes,
            direct_delivery=options.direct_delivery,
            trust_own_writes=options.trust_own_writes,
            poll_interval_seconds=options.poll_interval_seconds,
            breaker_failures=options.breaker_failures,
            breaker_min_backoff_seconds=options.breaker_min_backoff_seconds,
            breaker_max_backoff_seconds=options.breaker_max_backoff_seconds,
        )

    def options(self) -> G4Options:
        return G4Options(
            root=Path(self.root) if self.root is not None else None,
            backend=self.backend,
            backend_options=self.backend_options,
            use_direct_io=self.use_direct_io,
            obj=self.obj,
            memos=self.memos,
            prefix=self.prefix,
            max_write_batch=self.max_write_batch,
            max_inflight_writes=self.max_inflight_writes,
            write_workers=self.write_workers,
            spill_ahead_blocks=self.spill_ahead_blocks,
            max_query_keys=self.max_query_keys,
            max_read_batch=self.max_read_batch,
            max_inflight_reads=self.max_inflight_reads,
            read_workers=self.read_workers,
            max_cached_keys=self.max_cached_keys,
            max_persisted_keys=self.max_persisted_keys,
            max_pending_queries=self.max_pending_queries,
            max_pending_query_keys=self.max_pending_query_keys,
            max_pending_fills=self.max_pending_fills,
            max_pending_read_bytes=self.max_pending_read_bytes,
            direct_delivery=self.direct_delivery,
            trust_own_writes=self.trust_own_writes,
            poll_interval_seconds=self.poll_interval_seconds,
            breaker_failures=self.breaker_failures,
            breaker_min_backoff_seconds=self.breaker_min_backoff_seconds,
            breaker_max_backoff_seconds=self.breaker_max_backoff_seconds,
        )


class _PoolDescriptor(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """One ordered pool region within a Guard-owned allocation."""

    name: str
    size_bytes: Annotated[int, msgspec.Meta(gt=0)]
    block_size_bytes: Annotated[int, msgspec.Meta(gt=0)]
    offset_bytes: Annotated[int, msgspec.Meta(ge=0)] = 0

    def __post_init__(self) -> None:
        _compute_pool_geometry(self.size_bytes, self.block_size_bytes)


class _TierConfig(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True
):
    pool_layouts: PoolBlockLayouts
    g3: _G3Config | None
    remote_fw_dram_backend: Annotated[str, msgspec.Meta(min_length=1)] = "UCX"
    remote_fw_dram_backend_options: dict[
        Annotated[str, msgspec.Meta(min_length=1)], str
    ] = msgspec.field(default_factory=dict)
    g4: _G4Config | None = None

    def __post_init__(self) -> None:
        _validate_pool_layouts(self.pool_layouts)
        if self.g4 is not None and len(self.pool_layouts) != 1:
            raise ValueError("G4 requires one pool matching its contiguous block size")
        if self.g3 is not None:
            block_size_bytes = gcd(*(size for _, size in self.pool_layouts))
            if block_size_bytes % mmap.PAGESIZE:
                raise ValueError("G3 requires page-aligned slots")
            if self.g3.capacity_bytes_per_file < block_size_bytes:
                raise ValueError(
                    "G3 file capacity must contain at least one complete slot"
                )


class _Claim(msgspec.Struct, frozen=True, tag="claim"):
    guard_index: Annotated[int, msgspec.Meta(ge=0)]
    compatibility_digest: str
    tier_config: _TierConfig
    control_host: str
    control_port: Annotated[int, msgspec.Meta(ge=1, le=65535)]
    version: ProtocolVersion
    incarnation: Annotated[str, msgspec.Meta(min_length=1)] | None = None

    def __post_init__(self) -> None:
        # A literal address, because the service binds this holding the lock
        # every other pool needs, and resolving a name there would stall all
        # of them for as long as the resolver takes.
        try:
            socket.inet_pton(socket.AF_INET, self.control_host)
        except OSError as error:
            raise ValueError(
                f"not a literal IPv4 address: {self.control_host}"
            ) from error


class _Release(msgspec.Struct, frozen=True, tag="release"):
    version: ProtocolVersion
    # False when the claimant never served this lease: the grant arrived but
    # mapping, adoption, or startup failed. Local access has already stopped
    # by the time any release is sent, so the service may act on it.
    activated: bool = True


class _Heartbeat(msgspec.Struct, frozen=True, tag="heartbeat"):
    version: ProtocolVersion


class _Granted(msgspec.Struct, frozen=True, tag="granted"):
    guard_index: int
    spec: KVCRPoolSpec
    tier_config: _TierConfig
    pools: tuple[_PoolDescriptor, ...]
    version: ProtocolVersion
    dead_incarnations: tuple[str, ...] = ()
    heartbeat_enabled: bool = False


class _Released(msgspec.Struct, frozen=True, tag="released"):
    version: ProtocolVersion


class _Error(msgspec.Struct, frozen=True, tag="error"):
    message: str
    version: ProtocolVersion


def _claim_fd_counts(_claim: _Claim) -> tuple[int, ...]:
    return (0, 1)  # the worker's pidfd, when it has one


def _response_fd_counts(response: "_Granted | _Error") -> tuple[int, ...]:
    """An error carries none; a grant the pool, then the control listener."""
    return (0,) if isinstance(response, _Error) else (2,)


_CLAIM_DECODER = msgspec.msgpack.Decoder(_Claim)
_HOLD_DECODER = msgspec.msgpack.Decoder(_Heartbeat | _Release)
_CLAIM_RESPONSE_DECODER = msgspec.msgpack.Decoder(_Granted | _Error)
_RELEASE_RESPONSE_DECODER = msgspec.msgpack.Decoder(_Released | _Error)


def _verify_peer_pidfd(connection: socket.socket, worker_pidfd: int) -> None:
    """Refuse a descriptor that is not a pidfd for this socket's peer.

    With /proc mounted for the service's PID namespace, SO_PEERCRED and fdinfo
    report comparable PIDs. A non-pidfd has no Pid: line and a peer outside
    the namespace reads as 0; both fail closed.
    """
    try:
        peer_pid = struct.unpack(
            "3i",
            connection.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
            ),
        )[0]
        with open(f"/proc/self/fdinfo/{worker_pidfd}") as info:
            worker_pid = next(
                (int(line.split()[1]) for line in info if line.startswith("Pid:")),
                None,
            )
    except (OSError, ValueError) as error:
        raise KVCRServiceError("cannot verify worker pidfd") from error
    if peer_pid <= 0 or worker_pid != peer_pid:
        raise KVCRServiceError("worker pidfd does not match socket peer")


class PidfdLiveness:
    """Own the pidfd returned for an accepted Unix-socket peer."""

    def __init__(self, pidfd: int) -> None:
        self._pidfd = pidfd
        self.incarnation: str | None = None
        self._close_lock = threading.Lock()

    @classmethod
    def from_peer_socket(
        cls, connection: socket.socket, worker_pidfd: int | None = None
    ) -> "PidfdLiveness":
        """Prefer the kernel's peer pidfd; fall back to a verified transferred one."""
        with contextlib.ExitStack() as transferred:
            if worker_pidfd is not None:
                transferred.callback(os.close, worker_pidfd)
            try:
                pidfd = connection.getsockopt(socket.SOL_SOCKET, _SO_PEERPIDFD)
            except OSError as error:
                if error.errno != errno.ENOPROTOOPT:
                    raise
                if worker_pidfd is None:
                    message = "worker pidfd is required without SO_PEERPIDFD"
                    logger.warning(message)
                    raise KVCRServiceError(message) from error
                _verify_peer_pidfd(connection, worker_pidfd)
                liveness = cls(worker_pidfd)
                transferred.pop_all()
                return liveness
            return cls(pidfd)

    def fileno(self) -> int:
        if self._pidfd < 0:
            raise ValueError("pidfd is closed")
        return self._pidfd

    def close(self) -> None:
        """Give the descriptor up either way; a close failure is only logged."""
        # Under a lock: shutdown can race a failed claim's cleanup here, and
        # an unsynchronized swap lets both threads close -- the second close
        # can reach a descriptor number the process has since reused.
        with self._close_lock:
            pidfd, self._pidfd = self._pidfd, -1
        if pidfd >= 0:
            try:
                os.close(pidfd)
            except OSError:
                # EBADF means this number is already someone else's, so the
                # close may have reached an unrelated descriptor.
                logger.warning("Failed to close a KVCR pidfd", exc_info=True)


@dataclass
class KVCRPoolHold:
    """One mapped pool group and the connection holding its lease."""

    local_dram: LocalDramOptions
    _pools: tuple[_PoolDescriptor, ...]
    _attachment: KVCRPoolAttachment
    _connection: FramedConnection
    _control_listener_fd: int | None = None
    _incarnation: str | None = None
    _dead_incarnations: tuple[str, ...] = ()
    _heartbeat_enabled: bool = False
    _release_attempted: bool = field(default=False, init=False, repr=False)
    _heartbeat_stop: threading.Event = field(
        default_factory=threading.Event, init=False
    )
    _send_lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def __post_init__(self) -> None:
        if self._heartbeat_enabled:
            threading.Thread(target=self._heartbeat, daemon=True).start()

    def _heartbeat(self) -> None:
        while not self._heartbeat_stop.wait(_HEARTBEAT_SECONDS):
            with self._send_lock:
                if self._heartbeat_stop.is_set():
                    return
                try:
                    self._connection.send(_Heartbeat(_PROTOCOL_VERSION))
                except OSError:
                    return

    def hand_listener_to(self, adopt: Callable[[int], None]) -> None:
        """Adopt-then-disown: a failed adoption leaves this hold owning the fd,
        which is what closes it on release."""
        if self._control_listener_fd is None:
            return
        adopt(self._control_listener_fd)
        self._control_listener_fd = None

    def release(self, *, activated: bool = True) -> None:
        """Stop local access before releasing the connection-scoped lease.

        ``activated=False`` tells the service this lease never served: the
        Guard it stood down may resume instead of leaving the pool group idle.
        """
        if self._release_attempted:
            return
        self._attachment.close()
        self._heartbeat_stop.set()
        if self._control_listener_fd is not None:
            with contextlib.suppress(OSError):
                os.close(self._control_listener_fd)
            self._control_listener_fd = None
        self._release_attempted = True

        try:
            with self._send_lock:
                _send_release(self._connection, activated=activated)
            self._connection.close()
        except BaseException as error:
            _close_quietly(self._connection)
            if isinstance(error, (OSError, EOFError)):
                raise KVCRSocketError(
                    f"KVCR-Service release failed: {error}"
                ) from error
            raise


class KVCRClient:
    """Synchronous client for a standalone KVCR service."""

    def __init__(self, socket_path: str | os.PathLike[str]) -> None:
        self._socket_path = os.fspath(socket_path)

    def claim(
        self,
        guard_index: int,
        pool_layouts: PoolBlockLayouts,
        compatibility_digest: str,
        control_bind: tuple[str, int],
        g3: G3Options | None = None,
        remote_fw_dram_backend: str = "UCX",
        remote_fw_dram_backend_options: Mapping[str, str] | None = None,
        g4: G4Options | None = None,
    ) -> KVCRPoolHold:
        """Claim and map one Guard-owned pool group."""
        g3_config = g3 and {
            "paths": [str(path.expanduser().resolve()) for path in g3.paths],
            "capacity_bytes_per_file": g3.capacity_bytes_per_file,
            "backend": g3.backend,
            "backend_options": _normalize_g3_backend_options(g3),
        }
        dram_backend_options = (
            {}
            if remote_fw_dram_backend_options is None
            else _normalize_backend_options(remote_fw_dram_backend_options)
        )
        # msgspec.convert validates where __init__ would not: bad pool layout,
        # port or G3 path fails here, not at the service.
        request = msgspec.convert(
            {
                "guard_index": guard_index,
                "compatibility_digest": compatibility_digest,
                "tier_config": {
                    "pool_layouts": pool_layouts,
                    "g3": g3_config,
                    "remote_fw_dram_backend": remote_fw_dram_backend,
                    "remote_fw_dram_backend_options": dram_backend_options,
                    "g4": _G4Config.from_options(g4) if g4 else None,
                },
                "control_host": control_bind[0],
                "control_port": control_bind[1],
                "version": _PROTOCOL_VERSION,
                "incarnation": uuid.uuid4().hex,
            },
            type=_Claim,
        )
        connection = FramedConnection.connect(self._socket_path)
        attachment: KVCRPoolAttachment | None = None
        listener_fd: int | None = None
        pool_fd: int | None = None
        grant_received = False
        try:
            try:
                worker_pidfd = os.pidfd_open(os.getpid())
            except (AttributeError, OSError):
                connection.send(request)
            else:
                try:
                    connection.send_with_fd(request, worker_pidfd)
                finally:
                    os.close(worker_pidfd)
            response, received_fds = connection.receive_with_fd(
                _CLAIM_RESPONSE_DECODER, _response_fd_counts
            )
            if isinstance(response, _Error):
                raise KVCRServiceError(response.message)
            pool_fd, listener_fd = received_fds
            grant_received = True
            spec, granted_pools = _grant_layout(
                response, guard_index, request.tier_config
            )
            fd, pool_fd = pool_fd, None
            attachment = KVCRPoolAttachment.attach_fd(fd, spec)
            return KVCRPoolHold(
                local_dram=LocalDramOptions(
                    [
                        (
                            pool.name,
                            attachment.address + pool.offset_bytes,
                            pool.size_bytes,
                        )
                        for pool in granted_pools
                    ],
                    request.tier_config.remote_fw_dram_backend,
                    request.tier_config.remote_fw_dram_backend_options,
                ),
                _pools=granted_pools,
                _attachment=attachment,
                _connection=connection,
                _control_listener_fd=listener_fd,
                _incarnation=request.incarnation,
                _dead_incarnations=response.dead_incarnations,
                _heartbeat_enabled=response.heartbeat_enabled,
            )
        except BaseException as error:
            # Release the lease only after local access has stopped, or the
            # next claimant could map bytes this process can still reach.
            for leftover in (listener_fd, pool_fd):
                if leftover is not None:
                    with contextlib.suppress(OSError):
                        os.close(leftover)
            local_access_stopped = True
            if attachment is not None:
                try:
                    attachment.close()
                except BaseException:
                    # Even an interrupt mid-close must gate the release.
                    local_access_stopped = False
            if local_access_stopped:
                # Sent even without a grant seen: the service may hold a lease
                # this claimant never learned it won; only this message or death
                # -- never bare EOF -- rolls it back. Must not mask the claim error.
                with contextlib.suppress(BaseException):
                    _send_release(connection, activated=False)
            _close_quietly(connection)
            if not grant_received and isinstance(error, (OSError, EOFError)):
                raise KVCRSocketError(f"KVCR-Service claim failed: {error}") from error
            raise


def _grant_layout(
    response: _Granted,
    requested_guard_index: int,
    requested_tier_config: _TierConfig,
) -> tuple[KVCRPoolSpec, tuple[_PoolDescriptor, ...]]:
    """Take the grant apart, refusing one that answers a different request."""
    if response.guard_index != requested_guard_index:
        raise KVCRGuardProtocolError(
            "claim Guard mismatch: "
            f"requested {requested_guard_index}, got {response.guard_index}"
        )
    if response.tier_config != requested_tier_config:
        raise KVCRGuardProtocolError("claim tier configuration mismatch")
    pools = response.pools
    if len(pools) != len(requested_tier_config.pool_layouts):
        raise KVCRGuardProtocolError("claim pool count mismatch")
    expected_offset = response.spec.journal_bytes
    for index, (pool, layout) in enumerate(
        zip(pools, requested_tier_config.pool_layouts)
    ):
        if (
            (pool.name, pool.block_size_bytes) != layout
            or pool.offset_bytes != expected_offset
            or pool.size_bytes % mmap.PAGESIZE
        ):
            raise KVCRGuardProtocolError(f"claim pool {index} layout mismatch")
        expected_offset += pool.size_bytes
    if expected_offset != response.spec.mapping_bytes:
        raise KVCRGuardProtocolError("claim pool sizes do not fill the allocation")
    return response.spec, pools


def _send_release(connection: FramedConnection, *, activated: bool = True) -> None:
    connection.send(_Release(_PROTOCOL_VERSION, activated))
    response = connection.receive(_RELEASE_RESPONSE_DECODER)
    if isinstance(response, _Error):
        raise KVCRServiceError(response.message)


def _close_quietly(connection: FramedConnection) -> None:
    # Only called while an original error is unwinding; a close failure
    # (even an interrupt) must not mask it.
    with contextlib.suppress(BaseException):
        connection.close()
