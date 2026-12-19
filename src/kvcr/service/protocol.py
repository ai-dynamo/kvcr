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
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from math import gcd
from typing import Annotated, Literal

import msgspec

from ..config import (
    G3Options,
    LocalDramOptions,
    SsdPoolingG3Options,
    _validate_pool_layouts,
)
from ..g3_adapters.file.backend import _normalize_g3_backend_options
from ..guard_ssd import SSDAssignment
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


class _PoolDescriptor(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """One ordered pool region within a Guard-owned allocation."""

    name: str
    size_bytes: Annotated[int, msgspec.Meta(gt=0)]
    block_size_bytes: Annotated[int, msgspec.Meta(gt=0)]
    offset_bytes: Annotated[int, msgspec.Meta(ge=0)] = 0

    def __post_init__(self) -> None:
        _compute_pool_geometry(self.size_bytes, self.block_size_bytes)


class _SSDConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    ssd_pooling_g3: SsdPoolingG3Options
    ssd_mode: Literal["disk", "shared"]
    ssd_assignment: SSDAssignment


class _TierConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    pool_layouts: PoolBlockLayouts
    g3: _G3Config | None
    remote_fw_dram_backend: Annotated[str, msgspec.Meta(min_length=1)] = "UCX"
    ssd: _SSDConfig | msgspec.UnsetType = msgspec.UNSET

    @property
    def ssd_pooling_g3(self) -> SsdPoolingG3Options | None:
        return None if self.ssd is msgspec.UNSET else self.ssd.ssd_pooling_g3

    @property
    def ssd_mode(self) -> Literal["disk", "shared"] | None:
        return None if self.ssd is msgspec.UNSET else self.ssd.ssd_mode

    @property
    def ssd_assignment(self) -> SSDAssignment | None:
        return None if self.ssd is msgspec.UNSET else self.ssd.ssd_assignment

    def __post_init__(self) -> None:
        _validate_pool_layouts(self.pool_layouts)
        if self.ssd_pooling_g3 is not None and (
            self.g3 is not None or len(self.pool_layouts) != 1
        ):
            raise ValueError("Guard SSD Pooling requires one pool and no file G3")
        if self.g3 is not None:
            block_size_bytes = gcd(*(size for _, size in self.pool_layouts))
            if block_size_bytes % mmap.PAGESIZE:
                raise ValueError("G3 requires page-aligned slots")
            if self.g3.capacity_bytes_per_file < block_size_bytes:
                raise ValueError(
                    "G3 file capacity must contain at least one complete slot"
                )


class _Claim(msgspec.Struct, frozen=True, tag="claim", omit_defaults=True):
    guard_index: Annotated[int, msgspec.Meta(ge=0)]
    compatibility_digest: str
    tier_config: _TierConfig
    control_host: str
    control_port: Annotated[int, msgspec.Meta(ge=1, le=65535)]
    version: ProtocolVersion
    incarnation: Annotated[str, msgspec.Meta(min_length=1)] | None = None
    shared_ssd: bool = False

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


class _SSDClaim(
    msgspec.Struct, frozen=True, tag="ssd_claim", forbid_unknown_fields=True
):
    version: Literal[2]
    assignment: SSDAssignment
    nonce: Annotated[str, msgspec.Meta(min_length=1, max_length=128)]


class _SSDPending(msgspec.Struct, frozen=True, tag="ssd_pending"):
    version: Literal[2]
    nonce: str


class _SSDCancel(
    msgspec.Struct, frozen=True, tag="ssd_cancel", forbid_unknown_fields=True
):
    version: Literal[2]
    nonce: str


class _SSDCancelled(msgspec.Struct, frozen=True, tag="ssd_cancelled"):
    version: Literal[2]
    nonce: str


class _SSDGranted(msgspec.Struct, frozen=True, tag="ssd_granted"):
    version: Literal[2]
    token: str
    nonce: str
    assignment: SSDAssignment
    digest: bytes
    length: int


class _SSDAck(msgspec.Struct, frozen=True, tag="ssd_ack"):
    version: Literal[2]
    token: str
    nonce: str


class _SSDAcked(msgspec.Struct, frozen=True, tag="ssd_acked"):
    version: Literal[2]
    token: str
    nonce: str


class _SSDRelease(msgspec.Struct, frozen=True, tag="ssd_release"):
    version: Literal[2]
    token: str


class _SSDReleased(msgspec.Struct, frozen=True, tag="ssd_released"):
    version: Literal[2]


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
_LEGACY_HOLD_DECODER = msgspec.msgpack.Decoder(_Heartbeat | _Release)
_HOLD_DECODER = msgspec.msgpack.Decoder(
    _Heartbeat | _Release | _SSDClaim | _SSDRelease | _SSDAck | _SSDCancel
)
_CLAIM_RESPONSE_DECODER = msgspec.msgpack.Decoder(_Granted | _Error)


def _ssd_response_fd_counts(response: object) -> tuple[int, ...]:
    return (1,) if isinstance(response, _SSDGranted) else (0,)


_SSD_RESPONSE_DECODER = msgspec.msgpack.Decoder(
    _SSDGranted | _SSDPending | _SSDCancelled | _SSDReleased | _SSDAcked | _Error
)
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
        self.shared_ssd = False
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
    _transaction_lock: threading.RLock = field(
        default_factory=threading.RLock, init=False
    )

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

    def claim_ssd(
        self, assignment: SSDAssignment, *, cancel_event: threading.Event | None = None
    ) -> tuple[str, int, dict[str, object]]:
        """Acquire the independent SSD fence and its shared index descriptor."""
        with self._transaction_lock:
            return self._claim_ssd(assignment, cancel_event=cancel_event)

    def _claim_ssd(
        self, assignment: SSDAssignment, *, cancel_event: threading.Event | None = None
    ) -> tuple[str, int, dict[str, object]]:
        deadline = time.monotonic() + 60.0 if cancel_event is None else None
        nonce = uuid.uuid4().hex
        while True:
            with self._send_lock:
                self._connection.send(_SSDClaim(2, assignment, nonce))
            response, descriptors = self._connection.receive_with_fd(
                _SSD_RESPONSE_DECODER, _ssd_response_fd_counts
            )
            fd = descriptors[0] if descriptors else None
            if not isinstance(response, _SSDPending):
                break
            if fd is not None:
                os.close(fd)
                raise KVCRGuardProtocolError(
                    "SSD pending response included a descriptor"
                )
            if response.nonce != nonce:
                raise KVCRGuardProtocolError("SSD pending nonce mismatch")
            cancelled = cancel_event is not None and cancel_event.is_set()
            if cancelled or (deadline is not None and time.monotonic() >= deadline):
                with self._send_lock:
                    self._connection.send(_SSDCancel(2, nonce))
                self._connection.receive(_SSD_RESPONSE_DECODER)
                if cancelled:
                    raise KVCRServiceError("SSD claim cancelled")
                raise KVCRServiceError("SSD region preparation timed out")
            if cancel_event is None:
                time.sleep(0.01)
            else:
                cancel_event.wait(0.01)
        try:
            if isinstance(response, _Error):
                raise KVCRServiceError(response.message)
            if (
                not isinstance(response, _SSDGranted)
                or fd is None
                or response.nonce != nonce
                or not response.token
                or response.assignment != assignment
                or response.digest != assignment.digest()
                or response.length != os.fstat(fd).st_size
            ):
                raise KVCRGuardProtocolError("invalid SSD grant")
            import fcntl

            from nixl.ssd_pooling import live_index_region_bytes

            seals = fcntl.fcntl(fd, getattr(fcntl, "F_GET_SEALS", 1034))
            required = getattr(fcntl, "F_SEAL_SHRINK", 2) | getattr(
                fcntl, "F_SEAL_GROW", 4
            )
            if (
                seals & required != required
                or response.length
                != live_index_region_bytes(
                    [device.data_units for device in assignment.devices]
                )
            ):
                raise KVCRGuardProtocolError("invalid SSD region seals or size")
            with self._send_lock:
                self._connection.send(_SSDAck(2, response.token, nonce))
            ack = self._connection.receive(_SSD_RESPONSE_DECODER)
            if not isinstance(ack, _SSDAcked) or (ack.token, ack.nonce) != (
                response.token,
                nonce,
            ):
                raise KVCRGuardProtocolError("invalid SSD grant acknowledgement")
            descriptor = {
                "fd": fd,
                "offset": 0,
                "length": response.length,
                "group": assignment.group,
                "namespace": assignment.namespace,
                "compatibility_digest": assignment.compatibility_digest,
                "devices": [
                    msgspec.to_builtins(d, builtin_types=(bytes,))
                    for d in assignment.devices
                ],
            }
            return response.token, fd, descriptor
        except BaseException:
            if fd is not None:
                os.close(fd)
            if isinstance(response, _SSDGranted) and response.nonce == nonce:
                with contextlib.suppress(BaseException):
                    self.release_ssd(response.token)
            raise

    def release_ssd(self, token: str) -> None:
        """Release after the native Agent and all SSD access have stopped."""
        with self._transaction_lock:
            self._release_ssd(token)

    def _release_ssd(self, token: str) -> None:
        with self._send_lock:
            self._connection.send(_SSDRelease(2, token))
        response = self._connection.receive(_SSD_RESPONSE_DECODER)
        if isinstance(response, _Error):
            raise KVCRServiceError(response.message)
        if not isinstance(response, _SSDReleased):
            raise KVCRGuardProtocolError("invalid SSD release response")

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
        with self._transaction_lock:
            self._release(activated=activated)

    def _release(self, *, activated: bool) -> None:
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
        *,
        shared_ssd: bool = False,
        ssd_pooling_g3: SsdPoolingG3Options | None = None,
        ssd_mode: Literal["disk", "shared"] | None = None,
        ssd_assignment: SSDAssignment | None = None,
    ) -> KVCRPoolHold:
        """Claim and map one Guard-owned pool group."""
        if not (
            (ssd_pooling_g3 is None and ssd_mode is None and ssd_assignment is None)
            or (
                ssd_pooling_g3 is not None
                and ssd_mode is not None
                and ssd_assignment is not None
                and shared_ssd
            )
        ):
            raise ValueError(
                "Guard SSD Pooling requires configuration, mode, assignment and fence"
            )
        g3_config = g3 and {
            "paths": [str(path.expanduser().resolve()) for path in g3.paths],
            "capacity_bytes_per_file": g3.capacity_bytes_per_file,
            "backend": g3.backend,
            "backend_options": _normalize_g3_backend_options(g3),
        }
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
                    **(
                        {
                            "ssd": {
                                "ssd_pooling_g3": ssd_pooling_g3,
                                "ssd_mode": ssd_mode,
                                "ssd_assignment": ssd_assignment,
                            }
                        }
                        if ssd_pooling_g3 is not None
                        else {}
                    ),
                },
                "control_host": control_bind[0],
                "control_port": control_bind[1],
                "version": _PROTOCOL_VERSION,
                "incarnation": uuid.uuid4().hex,
                "shared_ssd": shared_ssd,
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
