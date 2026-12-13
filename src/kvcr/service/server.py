# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""KVCR-Service owns Guarded shared-memory pool groups beyond a worker's life."""

import argparse
import contextlib
import functools
import logging
import mmap
import os
import re
import signal
import socket
import socketserver
import stat
import sys
import threading
import time
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from types import FrameType
from typing import Any
from urllib.parse import urlsplit

from ..runtime.control_channels import (
    FramedConnection,
    KVCRGuardProtocolError,
    KVCRMsgFramingError,
    KVCRServiceError,
)
from ..runtime.progress import _STARTUP_TIMEOUT_SECONDS
from . import memmap
from .guard import _Guard, _Lease, _Phase
from .health import _serve_health
from ..guard_ssd import SSDLeaseBusyError, SSDLeaseError, SSDLeaseManager
from .memory import (
    _OPEN_FLAGS,
    _POOL_PREFIX,
    KVCRPoolSpec,
    _KVCRPoolOwner,
    _pool_dir_guard,
    _reclaim_pool_if_orphaned,
    _unlink_if_identity,
)
from .protocol import (
    _LEGACY_HOLD_DECODER,
    _SSDAck, _SSDAcked, _SSDCancel, _SSDCancelled, _SSDClaim,
    _SSDGranted, _SSDPending, _SSDRelease, _SSDReleased,
    _CLAIM_DECODER,
    _HOLD_DECODER,
    _MIN_HEARTBEAT_TIMEOUT_SECONDS,
    _PROTOCOL_VERSION,
    PidfdLiveness,
    _Claim,
    _claim_fd_counts,
    _Error,
    _Granted,
    _Heartbeat,
    _PoolDescriptor,
    _Released,
    _TierConfig,
)

logger = logging.getLogger(__name__)

_PRIVATE_SOCKET_UMASK = 0o177
_CLIENT_IDLE_TIMEOUT_SECONDS = 30.0
_REGISTRY_TRANSITION_TIMEOUT_SECONDS = 30.0
_STALE_SOCKET_PROBE_SECONDS = 1.0
_DEFAULT_JOURNAL_BYTES = 100 * (1 << 20)
_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
# Matches names produced by memory._pool_filename: "kvcr-<pool_id>-<32 hex>".
_ORPHANED_POOL_NAME = re.compile(rf"{re.escape(_POOL_PREFIX)}-.+-[0-9a-f]{{32}}")
_GB = 1 << 30


class _PoolRegistry:
    """A directory of pool groups, each owned by one Guard thread.

    No locks: each Guard's mailbox orders its claims, releases and deaths;
    Guards share nothing but the refusal flag.
    """

    def __init__(
        self,
        pool_dir: str | os.PathLike[str],
        guard_count: int,
        pool_sizes_bytes: tuple[int, ...],
        journal_bytes: int,
        compatibility_digest: str,
        heartbeat_timeout_seconds: float | None = None,
        startup_timeout_seconds: int | None = None,
    ) -> None:
        self._pool_dir = Path(pool_dir).resolve()
        if not self._pool_dir.is_dir():
            raise ValueError(f"KVCR pool directory does not exist: {self._pool_dir}")
        self._guard_count = guard_count
        self._guards: dict[int, _Guard] = {}
        self.ssd_leases = SSDLeaseManager()
        self._refusing = threading.Event()
        # Stand-in until the owning server takes over; only it can stop the service.
        self.on_uncontained_failure = functools.partial(
            logger.critical, "Uncontained KVCR pool failure: %s"
        )
        self._purge_orphaned_pools()
        mapping_bytes = journal_bytes + sum(pool_sizes_bytes)
        for rank in range(guard_count):
            try:
                owner = _KVCRPoolOwner.allocate(
                    pool_id=f"pool_{rank}",
                    pool_size_bytes=mapping_bytes,
                    journal_bytes=journal_bytes,
                    pool_dir=self._pool_dir,
                )
                # Built with the group, not a claim: a Guard that cannot attach its
                # allocation is better discovered at startup than when a worker dies.
                try:
                    guard = _Guard(
                        owner.spec,
                        functools.partial(self._guard_failed, rank),
                        compatibility_digest=compatibility_digest,
                        guard_index=rank,
                        pool_sizes_bytes=pool_sizes_bytes,
                        owner=owner,
                        refusing=self._refusing.is_set,
                        heartbeat_timeout_seconds=heartbeat_timeout_seconds,
                        startup_timeout_seconds=startup_timeout_seconds,
                        ssd_manager=self.ssd_leases,
                    )
                except BaseException:
                    # Nothing has recorded this pool group yet, so the sweep
                    # below cannot reach it and its file would outlive the process.
                    owner.close()
                    raise
                # Recorded before it starts, so a failed preparation is rolled back by
                # the sweep below.
                self._guards[rank] = guard
                guard.start()
            except BaseException:
                self._release_pools()
                raise

    def _release_pools(self) -> None:
        """Give back every pool group built so far after a failed startup."""
        for guard_index, guard in list(self._guards.items()):
            # Even an interrupt must not stop the sweep: the startup failure is
            # already propagating, and every group left behind is committed RAM.
            try:
                guard.close()
            except BaseException:
                # The Guard's thread may still hold this group's mapping, and
                # unlinking under it would fault the process. Leave the file
                # for the next start's purge, and keep the pool visible.
                logger.warning(
                    "Failed to close KVCR Guard for %s; leaving its pool in place",
                    guard._spec.path,
                    exc_info=True,
                )
                continue
            del self._guards[guard_index]

    def _purge_orphaned_pools(self) -> None:
        """Remove pool files no live daemon owns.

        Crash leftovers fill the fixed-size directory and fail the next eager
        allocation. Use is decided by the shared flock, never the filename.
        """
        self._purge_orphaned_pools_in(self._pool_dir)
        for directory in memmap.pool_dirs():
            try:
                self._purge_orphaned_pools_in(directory)
            except OSError as error:  # optional cleanup must not stop the service
                logger.warning("Purge skipped for %s: %s", directory, error)

    def _purge_orphaned_pools_in(self, directory: Path) -> None:
        with _pool_dir_guard(directory, exclusive=True):
            for path in sorted(directory.glob(f"{_POOL_PREFIX}-*")):
                recognized = _ORPHANED_POOL_NAME.fullmatch(path.name) is not None
                if not recognized or path.is_symlink():
                    continue
                try:
                    size = path.stat().st_size
                    reclaimed = _reclaim_pool_if_orphaned(path)
                except OSError:
                    logger.warning(
                        "Failed to inspect candidate KVCR pool: %s", path, exc_info=True
                    )
                    continue
                if reclaimed:
                    logger.warning(
                        "Reclaimed orphaned KVCR pool from a dead instance: "
                        "%s (%d bytes)",
                        path,
                        size,
                    )
                else:
                    logger.info("Leaving KVCR pool still in use: %s", path)

    def _guard(self, guard_index: int) -> _Guard:
        if not (0 <= guard_index < self._guard_count):
            raise KVCRServiceError(
                f"guard_index {guard_index} is out of range [0, {self._guard_count})"
            )
        guard = self._guards.get(guard_index)
        if guard is None:
            raise KVCRServiceError(f"no claimable KVCR Guard {guard_index}")
        return guard

    def claim(
        self,
        guard_index: int,
        tier_config: _TierConfig,
        liveness: PidfdLiveness,
        control_bind: tuple[str, int],
    ) -> "tuple[KVCRPoolSpec, tuple[_PoolDescriptor, ...], int, _Lease]":
        """Give a pool group to a primary and return its Guard endpoint.

        The refusal check is a fast path only; the grant commits on the pool's
        actor under the same lock refuse_claims reads, so no grant follows it.
        """
        if self._refusing.is_set():
            raise KVCRServiceError("KVCR pool registry is closed")
        return self._guard(guard_index).claim(liveness, tier_config, control_bind)

    def release(self, guard_index: int, lease: "_Lease") -> None:
        self._guard(guard_index).release(lease)

    def heartbeat(self, guard_index: int, lease: "_Lease") -> None:
        self._guard(guard_index).heartbeat(lease)

    def abort_grant(self, guard_index: int, lease: "_Lease") -> None:
        """Take back a grant its claimant declared it never served."""
        self._guard(guard_index).abort_grant(lease)

    def refuse_claims(self) -> None:
        """Stop granting pool groups without waiting for the close path to run.

        Each Guard's phase lock is the barrier: after this returns, no grant can
        commit. Pre-barrier grants may still deliver; those leases are fenced.
        """
        self._refusing.set()
        # Snapshot: close() deletes groups from the dict on other threads.
        for guard in list(self._guards.values()):
            with guard._phase_lock:
                pass

    def close(self) -> None:
        """Give every pool group back, keeping the first reason one would not go.

        A group that will not close keeps only its own file and endpoint and
        stays listed, so a later close can try it again; failing that, the
        flock dies with the process and the next start reclaims.
        """
        self._refusing.set()
        failure: BaseException | None = None
        # Tell all Guards before waiting on any: a wedged one must not block the rest.
        for guard in self._guards.values():
            try:
                guard.begin_close()
            except BaseException as error:  # noqa: BLE001 - raised below
                failure = failure or error
        deadline = time.monotonic() + _REGISTRY_TRANSITION_TIMEOUT_SECONDS
        wedged: list[int] = []
        kept: set[int] = set()
        for guard_index in sorted(self._guards):
            try:
                if self._guards[guard_index].finish_close(deadline):
                    wedged.append(guard_index)
                    kept.add(guard_index)
            except BaseException as error:  # noqa: BLE001 - raised below
                failure = failure or error
                kept.add(guard_index)
        # Wedged groups stay visible; drained ones stay listed until the whole
        # drain finished, so a release racing shutdown is absorbed.
        # Reclaim only after all joins: unlink must not consume their deadline.
        for guard_index in sorted(self._guards):
            if self._guards[guard_index]._thread.is_alive():
                continue
            try:
                self._guards[guard_index].reclaim_pool()
            except BaseException as error:  # noqa: BLE001 - raised below
                failure = failure or error
                kept.add(guard_index)
        for guard_index in [index for index in self._guards if index not in kept]:
            del self._guards[guard_index]
        if not self._guards:
            try:
                self.ssd_leases.close()
            except SSDLeaseError as error:
                failure = failure or error
        if failure is not None:
            raise failure
        if wedged:
            raise TimeoutError(
                f"timed out waiting for KVCR Guard transitions: guards {wedged} leaked"
            )

    def _guard_failed(
        self, guard_index: int, _guard: "_Guard", error: BaseException
    ) -> None:
        """A Guard has stopped being one, which the service cannot survive.

        TODO: no per-Guard containment. Its group can no longer be recovered and may
        still hold an endpoint the service cannot reach. One Guard takes the others'
        workers with it; add isolation back if that stops being acceptable.
        """
        logger.critical("KVCR Guard %d failed", guard_index)
        self.on_uncontained_failure(error)


def _open_pool_fd(spec: KVCRPoolSpec) -> int:
    """A fresh open-file-description of the pool: flock belongs to it, so the
    claimant's lock stays independent of the Guard's, as with a path open."""
    pool_fd = os.open(spec.path, _OPEN_FLAGS)
    try:
        pool_stat = os.fstat(pool_fd)
        if (pool_stat.st_dev, pool_stat.st_ino) != (spec.device, spec.inode):
            raise KVCRServiceError("KVCR pool file does not match its grant")
    except BaseException:
        os.close(pool_fd)
        raise
    return pool_fd


class _RequestHandler(socketserver.BaseRequestHandler):
    server: "_ThreadingUnixServer"
    request: socket.socket

    def setup(self) -> None:
        self.channel = FramedConnection(self.request)

    def handle(self) -> None:
        try:
            request, worker_fds = self.channel.receive_with_fd(
                _CLAIM_DECODER, _claim_fd_counts
            )
            worker_pidfd = worker_fds[0] if worker_fds else None
        except (EOFError, OSError):
            return
        except (KVCRGuardProtocolError, KVCRMsgFramingError) as error:
            self._send_error(error)
            return

        liveness: PidfdLiveness | None = None
        grant: "tuple[int, int, _Lease] | None" = None
        try:
            liveness = PidfdLiveness.from_peer_socket(self.request, worker_pidfd)
            response, grant = self.server.dispatch(request, liveness)
        except KVCRServiceError as error:
            response = _Error(str(error), _PROTOCOL_VERSION)
        except Exception:  # noqa: BLE001 - report internal claim failures
            logger.exception("Unexpected failure while handling KVCR claim")
            response = _Error("internal KVCR service error", _PROTOCOL_VERSION)

        if grant is None:
            if liveness is not None:
                liveness.close()
            with contextlib.suppress(OSError):
                self.channel.send(response)
            return

        guard_index, listener_fd, lease = grant
        try:
            pool_fd = _open_pool_fd(response.spec)
        except Exception:  # noqa: BLE001 - nothing sent yet: take the grant back
            logger.exception("KVCR could not open the pool for a claimant")
            os.close(listener_fd)
            self._release_or_fail(guard_index, lease, activated=False)
            self._send_error(KVCRServiceError("KVCR could not open the pool"))
            return
        try:
            # No timeout: a held connection must wait as long as the lease lives.
            # Inside the try: shutdown may have landed; listener_fd closes either way.
            self.request.settimeout(None)
            self.channel.send_with_fd(response, pool_fd, listener_fd)
        # The lease is already granted and the send may have partially
        # crossed: releasing could double-grant a pool a claimant just mapped.
        # Hold it instead, under the same fencing as any lease: the claimant's
        # death frees it, and a claimant that never saw the grant says so with
        # an unactivated release. EOF alone frees nothing -- a claimant that
        # DID map the pool can drop its connection while still alive.
        except BaseException:
            logger.exception("KVCR grant delivery failed; holding the lease")
        finally:
            for file_descriptor in (pool_fd, listener_fd):
                with contextlib.suppress(OSError):
                    os.close(file_descriptor)
        self._await_release(guard_index, lease)

    def _await_release(self, guard_index: int, lease: "_Lease") -> None:
        """Keep the lease alive with heartbeats until its release.

        The Guard actor watches the pidfd, not this thread. EOF only ends the
        connection; the lease outlives it, and a death still promotes.
        """
        pending_ack = None
        preparation = None
        try:
            while True:
                try:
                    if getattr(lease, "shared_ssd", False):
                        message, unexpected_fd = self.channel.receive_with_fd(
                            _HOLD_DECODER
                        )
                        if unexpected_fd is not None:
                            os.close(unexpected_fd)
                            raise KVCRGuardProtocolError(
                                "unexpected descriptor on held message"
                            )
                    else:
                        message = self.channel.receive(_LEGACY_HOLD_DECODER)
                except (EOFError, OSError):
                    return
                except (KVCRGuardProtocolError, KVCRMsgFramingError) as error:
                    self._send_error(error)
                    continue
                if isinstance(message, _SSDClaim):
                    if preparation is None:
                        done = threading.Event()
                        results = []
                        cancelled = threading.Event()
                        preparation_lock = threading.Lock()

                        def prepare(
                            assignment=message.assignment,
                            done=done,
                            results=results,
                            cancelled=cancelled,
                            preparation_lock=preparation_lock,
                        ):
                            try:
                                candidate = self.server.registry.ssd_leases.prepare(
                                    guard_index, assignment
                                )
                                with preparation_lock:
                                    if cancelled.is_set():
                                        if candidate is not None:
                                            candidate.close()
                                    else:
                                        results.append(candidate)
                            except Exception as error:
                                results.append(error)
                            finally:
                                done.set()

                        preparation = (
                            message.assignment,
                            done,
                            results,
                            cancelled,
                            preparation_lock,
                            message.nonce,
                        )
                        threading.Thread(target=prepare, daemon=True).start()
                    (
                        assignment,
                        done,
                        results,
                        cancelled,
                        preparation_lock,
                        prep_nonce,
                    ) = preparation
                    if message.assignment != assignment or message.nonce != prep_nonce:
                        self._send_error(
                            KVCRServiceError(
                                "SSD assignment changed during preparation"
                            )
                        )
                        continue
                    if not done.is_set():
                        self.channel.send(_SSDPending(2, message.nonce))
                        continue
                    if isinstance(results[0], Exception):
                        self._send_error(KVCRServiceError(str(results[0])))
                        preparation = None
                        continue
                    fd = None
                    try:
                        guard = self.server.registry._guards[guard_index]
                        token, fd, descriptor, consumed = guard.grant_ssd(
                            self.server.registry.ssd_leases,
                            message.assignment,
                            lease,
                            results[0],
                        )
                        if not consumed and results[0] is not None:
                            results[0].close()
                        preparation = None
                    except SSDLeaseBusyError:
                        # Keep the prepared candidate and nonce. Every retry goes
                        # through grant_ssd, which revalidates the live claimant.
                        self.channel.send(_SSDPending(2, message.nonce))
                        continue
                    except (
                        SSDLeaseError,
                        KVCRServiceError,
                        ValueError,
                        ImportError,
                        OSError,
                    ) as error:
                        if results[0] is not None:
                            results[0].close()
                        preparation = None
                        self._send_error(error)
                        continue
                    pending_ack = (token, message.nonce)
                    try:
                        self.channel.send_with_fd(
                            _SSDGranted(
                                2,
                                token,
                                message.nonce,
                                message.assignment,
                                message.assignment.digest(),
                                descriptor["length"],
                            ),
                            fd,
                        )
                    except OSError:
                        return
                    finally:
                        os.close(fd)
                    continue
                if isinstance(message, _SSDCancel):
                    if preparation is None or preparation[5] != message.nonce:
                        self._send_error(KVCRServiceError("stale SSD preparation"))
                        continue
                    _, _, results, cancelled, preparation_lock, _ = preparation
                    with preparation_lock:
                        cancelled.set()
                        if (
                            results
                            and results[0] is not None
                            and not isinstance(results[0], Exception)
                        ):
                            results[0].close()
                    preparation = None
                    self.channel.send(_SSDCancelled(2, message.nonce))
                    continue
                if isinstance(message, _SSDAck):
                    try:
                        if pending_ack != (message.token, message.nonce):
                            raise KVCRServiceError("stale SSD acknowledgement")
                        guard = self.server.registry._guards[guard_index]
                        guard.acknowledge_ssd(
                            self.server.registry.ssd_leases, lease, message.token
                        )
                        pending_ack = None
                        self.channel.send(_SSDAcked(2, message.token, message.nonce))
                    except (KVCRServiceError, KeyError) as error:
                        self._send_error(error)
                    continue
                if isinstance(message, _SSDRelease):
                    try:
                        if pending_ack is not None and pending_ack[0] == message.token:
                            self.server.registry._guards[guard_index].cancel_ssd(
                                self.server.registry.ssd_leases, lease, message.token
                            )
                            pending_ack = None
                        else:
                            self.server.registry.ssd_leases.release(
                                guard_index, lease, message.token
                            )
                        self.channel.send(_SSDReleased(2))
                    except (SSDLeaseError, KeyError) as error:
                        self._send_error(error)
                    continue
                if isinstance(message, _Heartbeat):
                    self.server.registry.heartbeat(guard_index, lease)
                    continue
                if self._release_or_fail(guard_index, lease, message.activated):
                    with contextlib.suppress(OSError):
                        self.channel.send(_Released(_PROTOCOL_VERSION))
                return
        finally:
            if preparation is not None:
                _, done, results, cancelled, preparation_lock, _ = preparation
                with preparation_lock:
                    cancelled.set()
                    if (
                        results
                        and results[0] is not None
                        and not isinstance(results[0], Exception)
                    ):
                        results[0].close()
            if pending_ack is not None:
                with contextlib.suppress(SSDLeaseError, KeyError):
                    guard = self.server.registry._guards.get(guard_index)
                    if guard is not None:
                        guard.cancel_ssd(
                            self.server.registry.ssd_leases, lease, pending_ack[0]
                        )
                    else:
                        self.server.registry.ssd_leases.cancel(
                            guard_index, lease, pending_ack[0]
                        )

    def _release_or_fail(
        self, guard_index: int, lease: "_Lease", activated: bool = True
    ) -> bool:
        try:
            if activated:
                self.server.registry.release(guard_index, lease)
            else:
                # The claimant declared it never served this lease; the Guard
                # it stood down may resume serving.
                self.server.registry.abort_grant(guard_index, lease)
        except KVCRServiceError as error:
            # Registry closing: claimant learns the release did not commit; not fatal.
            self._send_error(error)
            return False
        except BaseException as error:  # noqa: BLE001 - post-grant failure
            self.server.fail(error)
            return False
        return True

    def finish(self) -> None:
        self.server.remove_connection(self.request)

    def _send_error(self, error: Exception) -> None:
        with contextlib.suppress(OSError):
            self.channel.send(_Error(str(error), _PROTOCOL_VERSION))


class _ThreadingUnixServer(
    socketserver.ThreadingMixIn,
    socketserver.UnixStreamServer,
):
    daemon_threads = True
    block_on_close = False
    allow_reuse_address = False

    def __init__(
        self,
        socket_path: str | os.PathLike[str],
        registry: _PoolRegistry,
        compatibility_digest: str,
    ) -> None:
        self.registry = registry
        registry.on_uncontained_failure = self.fail
        self.compatibility_digest = compatibility_digest
        self._fatal_error: BaseException | None = None
        self._last_progress: float | None = None
        self._fatal_lock = threading.Lock()
        self._connections: set[socket.socket] = set()
        self._connections_lock = threading.Lock()
        previous_umask = os.umask(_PRIVATE_SOCKET_UMASK)
        try:
            super().__init__(os.fspath(socket_path), _RequestHandler)
        finally:
            os.umask(previous_umask)

    def get_request(self) -> tuple[socket.socket, Any]:
        connection, address = super().get_request()
        connection.settimeout(_CLIENT_IDLE_TIMEOUT_SECONDS)
        self.add_connection(connection)
        return connection, address

    def service_actions(self) -> None:
        self._last_progress = time.monotonic()

    def dispatch(
        self,
        request: _Claim,
        liveness: PidfdLiveness,
    ) -> "tuple[_Granted, tuple[int, int, _Lease]]":
        if request.compatibility_digest != self.compatibility_digest:
            raise KVCRServiceError(
                "KVCR compatibility digest does not match the service"
            )
        if request.tier_config.mosaic_g3 is not None:
            assignment = request.tier_config.ssd_assignment
            options = request.tier_config.mosaic_g3
            try:
                digest = bytes.fromhex(request.compatibility_digest)
            except ValueError as error:
                raise KVCRServiceError("invalid SSD compatibility digest") from error
            if (
                assignment.group != f"pool_{request.guard_index}".encode()
                or assignment.namespace != options.namespace.encode()
                or assignment.compatibility_digest != digest
            ):
                raise KVCRServiceError("SSD assignment does not match Guard claim")
            if any(
                disk.get("create", False)
                for disk in options.agent_config.get("disks", ())
            ):
                raise KVCRServiceError("Guard SSD must reopen existing v2 media")
        if request.tier_config.mosaic_g3 is not None and not request.shared_ssd:
            raise KVCRServiceError("Guard Mosaic requires an SSD fence")
        if request.shared_ssd and request.tier_config.g3 is not None:
            raise KVCRServiceError("shared SSD cannot be combined with file G3")
        liveness.incarnation = request.incarnation
        liveness.shared_ssd = request.shared_ssd
        # Retain the Guard across a concurrent close; claim validates the request.
        guard = self.registry._guards.get(request.guard_index)
        spec, pools, listener_fd, lease = self.registry.claim(
            request.guard_index,
            request.tier_config,
            liveness,
            (request.control_host, request.control_port),
        )
        if guard is None:
            raise KVCRServiceError("KVCR claim succeeded without a Guard")
        return (
            _Granted(
                request.guard_index,
                spec,
                request.tier_config,
                pools,
                _PROTOCOL_VERSION,
                dead_incarnations=guard.dead_incarnations,
                heartbeat_enabled=guard.heartbeat_enabled,
            ),
            (request.guard_index, listener_fd, lease),
        )

    def fail(self, error: BaseException) -> None:
        """Stop the service, keeping only the first failure.

        Locked: Guard and request threads race here; the first explains the rest.
        """
        with self._fatal_lock:
            if self._fatal_error is None:
                self._fatal_error = error
        # Before shutdown, not as part of it: a handler already inside claim() would
        # otherwise be granted a pool by a service on its way out.
        self.registry.refuse_claims()
        self.shutdown()

    def add_connection(self, connection: socket.socket) -> None:
        with self._connections_lock:
            self._connections.add(connection)

    def remove_connection(self, connection: socket.socket) -> None:
        with self._connections_lock:
            self._connections.discard(connection)

    def close_connections(self) -> None:
        with self._connections_lock:
            connections = list(self._connections)
        for connection in connections:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                connection.close()


class _KVCRService:
    """Lifecycle wrapper used by the CLI and focused tests."""

    def __init__(
        self,
        socket_path: str | os.PathLike[str],
        pool_dir: str | os.PathLike[str],
        guard_count: int,
        pool_sizes_bytes: tuple[int, ...],
        compatibility_digest: str,
        journal_bytes: int = _DEFAULT_JOURNAL_BYTES,
        heartbeat_timeout_seconds: float | None = None,
        startup_timeout_seconds: int | None = None,
    ) -> None:
        try:
            probe_pidfd = os.pidfd_open(os.getpid())
        except (AttributeError, OSError) as error:
            raise KVCRServiceError(
                "KVCR-Service requires pidfd_open (Linux 5.3+)"
            ) from error
        os.close(probe_pidfd)
        self.socket_path = Path(socket_path).resolve()
        if not self.socket_path.parent.is_dir():
            raise ValueError(
                f"KVCR socket directory does not exist: {self.socket_path.parent}"
            )
        # One daemon owns a socket path: the deployment runs a single service
        # per pod and clears the path before starting it.
        _unlink_stale_socket(self.socket_path)
        self._registry = _PoolRegistry(
            pool_dir,
            guard_count,
            pool_sizes_bytes,
            journal_bytes,
            compatibility_digest,
            heartbeat_timeout_seconds,
            startup_timeout_seconds,
        )
        try:
            self._server = _ThreadingUnixServer(
                self.socket_path, self._registry, compatibility_digest
            )
            socket_stat = self.socket_path.stat(follow_symlinks=False)
            self._socket_identity = (socket_stat.st_dev, socket_stat.st_ino)
        except BaseException:
            self._release_partial_construction()
            raise
        self._closed = False

    def _release_partial_construction(self) -> None:
        """Release whatever __init__ managed to create before it failed."""
        server = getattr(self, "_server", None)
        if server is not None:
            with contextlib.suppress(OSError):
                server.server_close()
        with contextlib.suppress(BufferError, OSError):
            self._registry.close()

    def _health_status(self, timeout: float, *, ready: bool = True) -> tuple[int, str]:
        """Observe progress without claiming pools or entering Guard actor locks."""
        if self._closed or self._registry._refusing.is_set():
            return 503, "service stopping"
        if self._server._fatal_error is not None:
            return 503, "service failed"
        now = time.monotonic()
        progress = self._server._last_progress
        if progress is not None and now - progress > timeout:
            return 503, "service stalled"
        guards = list(self._registry._guards.values())
        if len(guards) != self._registry._guard_count:
            return 503, "guards unavailable"
        for guard in guards:
            if guard._failure is not None or not guard._thread.is_alive():
                return 503, "guard failed"
            if ready and guard._reserved is _Phase.PROMOTING:
                return 503, "guard promoting"
            if ready and now - guard._last_progress > timeout:
                return 503, "guard stalled"
        if progress is None:
            return (503 if ready else 200), "service starting"
        return 200, "ok"

    def serve_forever(self) -> None:
        try:
            self._server.serve_forever()
        finally:
            self._server._last_progress = None
        if self._server._fatal_error is not None:
            raise self._server._fatal_error

    def shutdown(self) -> None:
        # Before the accept loop stops, for the same reason.
        self._registry.refuse_claims()
        self._server.shutdown()

    def close(self) -> None:
        if self._closed:
            return
        first_error: BaseException | None = None
        try:
            self._server.close_connections()
        except OSError as error:
            first_error = error
        try:
            self._server.server_close()
        except OSError as error:
            if first_error is None:
                first_error = error
        try:
            self._registry.close()
        except BaseException as error:
            if first_error is None:
                first_error = error
        try:
            _unlink_if_identity(self.socket_path, self._socket_identity)
        except OSError as error:
            if first_error is None:
                first_error = error
        if first_error is not None:
            raise first_error
        self._closed = True


def _unlink_stale_socket(path: Path) -> None:
    """Remove a socket file left behind by a crashed daemon.

    A live daemon accepts the connection, so only a refused connect is stale.
    The unlink is identity-guarded: another daemon may have replaced the path
    between the probe and here, and that socket is live.
    """
    try:
        stat_result = path.lstat()
    except OSError:
        return
    if not stat.S_ISSOCK(stat_result.st_mode):
        return
    identity = (stat_result.st_dev, stat_result.st_ino)
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(_STALE_SOCKET_PROBE_SECONDS)
        probe.connect(str(path))
    except (ConnectionRefusedError, FileNotFoundError):
        logger.warning("Removing stale KVCR service socket: %s", path)
        _unlink_if_identity(path, identity)
        return
    except OSError as error:
        raise OSError(f"KVCR service socket is not usable: {path}: {error}") from error
    finally:
        probe.close()
    raise OSError(f"another KVCR service is listening on {path}")


class _ShutdownRequested(Exception):
    pass


def _handle_shutdown_signal(signum: int, frame: FrameType | None) -> None:
    del signum, frame
    raise _ShutdownRequested


def _parse_pool_sizes_gb(value: str) -> tuple[int, ...]:
    try:
        sizes_gb = tuple(Decimal(item) for item in value.split(","))
        if not all(size.is_finite() and size > 0 for size in sizes_gb):
            raise InvalidOperation
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError(
            "--pool-sizes-gb must contain positive, finite numbers"
        ) from error
    if any(size > sys.maxsize for size in sizes_gb):
        raise argparse.ArgumentTypeError(
            "--pool-sizes-gb describes an allocation that is too large"
        )
    page = mmap.PAGESIZE
    with localcontext() as context:
        context.prec = max(len(size.as_tuple().digits) for size in sizes_gb) + 10
        sizes_bytes = tuple(int(size * _GB) // page * page for size in sizes_gb)
    if not all(size >= page for size in sizes_bytes):
        raise argparse.ArgumentTypeError(
            "--pool-sizes-gb values must be at least one memory page"
        )
    if _DEFAULT_JOURNAL_BYTES + sum(sizes_bytes) > sys.maxsize:
        raise argparse.ArgumentTypeError(
            "--pool-sizes-gb describes an allocation that is too large"
        )
    return sizes_bytes


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate the service's command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket-path", required=True)
    parser.add_argument("--pool-dir", required=True)
    parser.add_argument("--guard-count", type=int, required=True)
    parser.add_argument(
        "--pool-sizes-gb",
        type=_parse_pool_sizes_gb,
        dest="pool_sizes_bytes",
        required=True,
    )
    parser.add_argument("--compatibility-digest", required=True)
    parser.add_argument("--health-host", default="127.0.0.1")
    parser.add_argument(
        "--health-port", type=int, help="enable /live and /ready HTTP probes"
    )
    parser.add_argument("--health-timeout-seconds", type=float, default=30)
    parser.add_argument(
        "--health-dependency-url",
        help="optional HTTP readiness dependency; /ready requires it to return 200",
    )
    parser.add_argument(
        "--heartbeat-timeout-ms",
        type=float,
        help="opt in to early Guard promotion (minimum 1000 ms; default: pidfd-only)",
    )
    parser.add_argument(
        "--startup-timeout-seconds",
        type=int,
        default=int(_STARTUP_TIMEOUT_SECONDS),
        help="Guard core preparation and startup budget (default: %(default)s s)",
    )
    parser.add_argument(
        "--disable-hugepages",
        action="store_true",
        help="never place pools on hugetlbfs",
    )
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=_LOG_LEVELS,
        default=os.environ.get("KVCR_LOG_LEVEL", "INFO"),
    )
    args = parser.parse_args(argv)
    if args.guard_count < 1:
        parser.error("--guard-count must be at least 1")
    if args.health_port is not None and not 1 <= args.health_port <= 65535:
        parser.error("--health-port must be between 1 and 65535")
    if not 1 < args.health_timeout_seconds < float("inf"):
        parser.error("--health-timeout-seconds must be finite and greater than 1")
    if args.health_dependency_url is not None:
        try:
            dependency = urlsplit(args.health_dependency_url)
            valid_dependency = (
                dependency.scheme in ("http", "https")
                and bool(dependency.hostname)
                and (dependency.port is None or dependency.port > 0)
            )
        except ValueError:
            valid_dependency = False
        if args.health_port is None or not valid_dependency:
            parser.error(
                "--health-dependency-url requires --health-port and a valid HTTP(S) URL"
            )
    if args.heartbeat_timeout_ms is not None and not (
        _MIN_HEARTBEAT_TIMEOUT_SECONDS * 1000
        <= args.heartbeat_timeout_ms
        < float("inf")
    ):
        parser.error("--heartbeat-timeout-ms must be at least 1000 and finite")
    if args.startup_timeout_seconds is not None and args.startup_timeout_seconds <= 0:
        parser.error("--startup-timeout-seconds must be positive")
    return args


def main() -> None:
    """Run the standalone KVCR service daemon."""
    args = _parse_args()
    logging.basicConfig(level=args.log_level)
    memmap.hugetlb_enabled = not args.disable_hugepages

    shutdown_signals = {signal.SIGINT, signal.SIGTERM}
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, shutdown_signals)
    old_sigint = signal.signal(signal.SIGINT, _handle_shutdown_signal)
    old_sigterm = signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    server: _KVCRService | None = None
    stopping = False

    def health_status(ready: bool) -> tuple[int, str]:
        if stopping:
            return 503, "service stopping"
        if server is None:
            return (503 if ready else 200), "service starting"
        return server._health_status(args.health_timeout_seconds, ready=ready)

    try:
        # Bind before allocating pools. Health threads inherit the blocked signals;
        # the main thread handles shutdown once construction can be cleaned up.
        with _serve_health(
            (args.health_host, args.health_port)
            if args.health_port is not None
            else None,
            health_status,
            args.health_dependency_url,
        ):
            try:
                server = _KVCRService(
                    args.socket_path,
                    args.pool_dir,
                    guard_count=args.guard_count,
                    pool_sizes_bytes=args.pool_sizes_bytes,
                    compatibility_digest=args.compatibility_digest,
                    heartbeat_timeout_seconds=(
                        args.heartbeat_timeout_ms / 1000
                        if args.heartbeat_timeout_ms is not None
                        else None
                    ),
                    startup_timeout_seconds=args.startup_timeout_seconds,
                )
                signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
                logger.info(
                    "KVCR service ready: socket=%s guards=%d pool_sizes_bytes=%s "
                    "journal_bytes=%d",
                    args.socket_path,
                    args.guard_count,
                    args.pool_sizes_bytes,
                    _DEFAULT_JOURNAL_BYTES,
                )
                server.serve_forever()
            except _ShutdownRequested:
                pass
            finally:
                stopping = True
                signal.pthread_sigmask(signal.SIG_BLOCK, shutdown_signals)
                if server is not None:
                    server.close()
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


if __name__ == "__main__":
    main()
