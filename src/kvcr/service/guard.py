# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Private journal-backed Guard for one service-owned pool group."""

import concurrent.futures
import enum
import errno
import json
import logging
import os
import queue
import select
import signal
import socket
import stat
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import Any, NamedTuple

import msgspec

from ..api import KVCRBindings
from ..backends.local_disk import _G3Residency
from ..backends.remote_ops import _CONTROL_DECODER, _KeysToFetch
from ..config import (
    KVCRBackendConfigs,
    KVCRConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
)
from ..runtime.control_channels import KVCRServiceError, ZmqPeerControlChannel
from ..runtime.core import _BlockRecord, _KVCRCore
from ..types import BlockKey, InventoryEvent, PoolBlockLayouts
from .memory import (
    KVCRPoolAttachment,
    KVCRPoolSpec,
    _KVCRPoolOwner,
)
from .protocol import (
    _MIN_HEARTBEAT_TIMEOUT_SECONDS,
    PidfdLiveness,
    _PoolDescriptor,
    _TierConfig,
)
from .recovery_journal import (
    RecoveryJournal,
    RecoveryJournalError,
    RecoveryMirrorError,
    _recovery_frames,
    _RecoveryMirror,
    canonical_pool_terms,
    read_handback,
    write_recovery_snapshot,
)

logger = logging.getLogger(__name__)

# TODO: Wake the mirror on publication rather than polling. A standby still
# drains at roughly a fifth of the rate a primary can publish.
_POLL_SECONDS, _POLL_BATCH = 0.001, 64
# ENOMEM: no memory left to back the handback region.
_RECOVERY_CAPACITY_ERRORS = (errno.ENOSPC, errno.EDQUOT, errno.ENOMEM)

# Lease identity is the pidfd object itself: a release acts only on THIS
# object, so nothing stale (reused pid, retried release) can touch a newer lease.
_Lease = PidfdLiveness


_SINK_QUEUE_MAX = 4096
_SINK_LOG_INTERVAL_SECONDS = 10.0
# Checked (endpoint, incarnation) peers a capacity-only Guard remembers.
_GATE_PEERS_MAX = 1024
# At most one gate drop warning per reason in this many seconds.
_GATE_LOG_INTERVAL_SECONDS = 10.0


class _HintAck(NamedTuple):
    """Block hashes a kv.prefetch/kv.move landed on this Guard."""

    action_type: str
    action_id: str | None
    message_id: str | None
    block_hashes: tuple[int, ...]


class _JsonlInventorySink:
    """Append each inventory event as one JSON line (keys and bytes hashes as hex).

    The Guard inventory transport (registrar feed): a capacity-only Guard
    reports stored and removed blocks and hint_completed acks to the Dynamo
    dram_guard registrar through this file. It is not a complete inventory:
    events and acks that do not fit the queue are counted and dropped; blocks
    adopted from a recovery journal are not reported (adoption writes no
    stored event); and nothing is emitted on hand-back or close. Events are
    also lost on a sink open or write failure (`failed`). An open failure is
    logged once; write failures are logged again on a 10 s rate limit shared
    with the drop reports. The registrar treats each ack's block_hashes as
    stored inventory (it does not read `kind`). Enqueue takes `_pending_lock`
    briefly and never waits on the queue (a full queue drops); a daemon
    thread owns the file, so a FIFO without a reader or a stalled filesystem
    cannot stall the Guard.

    One writer per sink path: Guards that share a path each open it themselves,
    so the service refuses a FIFO (lines can interleave once they exceed
    PIPE_BUF); a regular file takes one appended line per write.
    The writer drains the queue at close; ``lost_at_close`` counts only
    events still unwritten (queued or in flight) when the one-second join
    ends; an in-flight event may still be written afterwards.
    """

    def __init__(self, path: str, guard_index: int) -> None:
        self._path = path
        self._guard_index = guard_index
        self._queue: queue.Queue[InventoryEvent | _HintAck] = queue.Queue(
            _SINK_QUEUE_MAX
        )
        self._stop = threading.Event()
        self._last_log = float("-inf")
        self.dropped = 0
        self._reported_dropped = 0
        self.lost_at_close = 0
        # Accepted events not yet handled by the writer (queued or in flight).
        self._pending = 0
        self._pending_lock = threading.Lock()
        self.failed = 0
        self._thread = threading.Thread(
            target=self._run, name=f"kvcr-inventory-sink-{guard_index}", daemon=True
        )
        self._thread.start()

    def ack(self, receipt: Any, block_hashes: tuple[int, ...]) -> None:
        """Queue one hint-completed ack line, non-blocking like inventory events."""
        self(
            _HintAck(
                receipt.action_type, receipt.action_id, receipt.message_id, block_hashes
            )
        )

    def __call__(self, event: InventoryEvent | _HintAck) -> None:
        # Owner thread, under the core lock: no logging, no blocking.
        # put and count under one lock so the writer's decrement cannot
        # precede the increment; the writer holds it only to decrement.
        with self._pending_lock:
            try:
                self._queue.put_nowait(event)
            except queue.Full:
                self.dropped += 1
            else:
                self._pending += 1

    def close(self) -> None:
        """Stop the writer after it drains what is queued; never waits on a
        wedged writer for more than a second (it is a daemon thread).
        """
        self._stop.set()
        self._thread.join(timeout=1.0)
        with self._pending_lock:
            lost = self._pending
        if lost:
            self.lost_at_close = lost
            logger.warning(
                "KVCR Guard inventory sink closed with %d events unwritten",
                self.lost_at_close,
            )

    def _log(self, message: str, *args: object) -> bool:
        # Writer thread only: _last_log needs no lock.
        now = time.monotonic()
        if now - self._last_log < _SINK_LOG_INTERVAL_SECONDS:
            return False
        self._last_log = now
        logger.warning(message, *args)
        return True

    def _report_drops(self) -> None:
        dropped = self.dropped
        if dropped > self._reported_dropped and self._log(
            "KVCR Guard inventory sink queue full; dropped %d events", dropped
        ):
            self._reported_dropped = dropped

    def _run(self) -> None:
        file = None
        try:
            try:
                # O_NONBLOCK so a FIFO created after startup cannot block the open;
                # it is refused below (the flag is harmless on a regular file).
                fd = os.open(
                    self._path,
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NONBLOCK,
                    0o666,
                )
                try:
                    if stat.S_ISFIFO(os.fstat(fd).st_mode):
                        raise OSError(errno.EINVAL, "a FIFO sink is not supported")
                except BaseException:
                    os.close(fd)
                    raise
                file = os.fdopen(fd, "a", encoding="utf-8")
            except OSError as error:
                self._log(
                    "KVCR Guard inventory sink cannot open %s: %s", self._path, error
                )
            while True:
                try:
                    event = self._queue.get(timeout=0.1)
                except queue.Empty:
                    self._report_drops()
                    if self._stop.is_set():
                        return
                    continue
                try:
                    self._report_drops()
                    if file is None:
                        self.failed += 1
                        continue
                    try:
                        file.write(self._line(event) + "\n")
                        file.flush()
                    except Exception as error:  # noqa: BLE001 - keep draining
                        self.failed += 1
                        self._log("KVCR Guard inventory sink write failed: %s", error)
                finally:
                    with self._pending_lock:
                        self._pending -= 1
        finally:
            if file is not None:
                file.close()

    def _line(self, event: InventoryEvent | _HintAck) -> str:
        if isinstance(event, _HintAck):
            return json.dumps(
                {
                    "guard_index": self._guard_index,
                    "kind": "hint_completed",
                    "action_type": event.action_type,
                    "action_id": event.action_id,
                    "message_id": event.message_id,
                    "block_hashes": list(event.block_hashes),
                }
            )
        hashes = event.block_hashes
        return json.dumps(
            {
                "guard_index": self._guard_index,
                "keys": [key.hex() for key in event.keys],
                "tier": event.tier.value,
                "removed": event.removed,
                "block_hashes": None
                if hashes is None
                else [h.hex() if isinstance(h, bytes) else h for h in hashes],
            }
        )


class _PoolLease:
    """One Guard's holder identity and persistent control listener."""

    def __init__(self, guard_index: int) -> None:
        self._guard_index = guard_index
        self.current: _Lease | None = None
        self.listener: socket.socket | None = None
        # As the claimant asked: getsockname() is numeric and rejects aliases.
        self.bind_address: tuple[str, int] | None = None

    def clear_if_current(self, lease: _Lease) -> None:
        if self.current is lease:
            self.current = None

    def poll_pidfd(self, lease: _Lease) -> int | None:
        """Return raw pidfd events for interpretation after lifecycle validation."""
        poller = select.poll()
        poller.register(lease.fileno(), select.POLLIN)
        events = poller.poll(0)
        return events[0][1] if events else None

    def bind(self, address: tuple[str, int]) -> tuple[socket.socket, bool]:
        """Bind once and return the listener plus whether this call created it."""
        if self.listener is not None:
            if self.bind_address != address:
                raise KVCRServiceError(
                    f"KVCR Guard {self._guard_index} answers on "
                    f"{self.bind_address[0]}:{self.bind_address[1]} and cannot be "
                    "moved to "
                    f"{address[0]}:{address[1]}"
                )
            return self.listener, False
        try:
            listener = socket.create_server(address)
        except OSError as error:
            raise KVCRServiceError(
                f"KVCR Guard {self._guard_index} control listener "
                f"{address[0]}:{address[1]} is unavailable: {error}"
            ) from error
        self.listener = listener
        self.bind_address = address
        return listener, True

    def unbind(self) -> BaseException | None:
        """Forget a first-claim listener and report any failure to close it."""
        listener, self.listener = self.listener, None
        self.bind_address = None
        if listener is None:
            return None
        try:
            listener.close()
        except BaseException as error:  # noqa: BLE001 - the Guard decides severity
            return error
        return None

    def close(self) -> None:
        """Close holder then listener, retaining failures for a later retry."""
        failure: BaseException | None = None
        lease = self.current
        if lease is not None:
            try:
                lease.close()
            except BaseException as error:  # noqa: BLE001 - first failure wins
                failure = error
            else:
                self.clear_if_current(lease)
        # Unlike unbind(), a failure keeps the listener so close can retry it.
        if self.listener is not None:
            try:
                self.listener.close()
            except BaseException as error:  # noqa: BLE001 - holder failure still wins
                failure = failure or error
            else:
                self.listener = None
                self.bind_address = None
        if failure is not None:
            raise failure


def _without_g3(
    records: dict[BlockKey, _BlockRecord],
    g3_records: dict[BlockKey, _G3Residency],
) -> dict[BlockKey, _BlockRecord]:
    """Detach G3 residency in place, keeping the keys for hash resolution.

    In place because the table can hold a tier's worth of blocks and a second
    copy of it is exactly what take_records avoids.
    """
    for key, record in records.items():
        if record.g3 is not None:
            g3_records[key] = record.g3
            record.g3 = None
    return records


def _with_g3(
    records: dict[BlockKey, _BlockRecord],
    g3_records: Mapping[BlockKey, _G3Residency],
) -> dict[BlockKey, _BlockRecord]:
    """Put the kept half back, in place, for the primary that will open G3.

    A block the Guard evicted keeps its G3 residency and loses its G2 one, which
    is what a returning primary has to be told.
    """
    for key, g3 in g3_records.items():
        records[key].g3 = g3
    return records


class _FirstWriterGate:
    """Control channel of a capacity-only Guard, checking kv.prefetch/kv.move
    requests (_KeysToFetch) only.

    The first request with a sender endpoint and incarnation whose pool
    layouts (and compatibility digest, if any) the Guard can hold fixes both.
    Later requests are checked once per (endpoint, incarnation) peer; a peer
    that has not been checked and sends no layout is dropped without being
    remembered, so it can still pass once it does. Before the first writer
    every other message is dropped; after it they pass untouched. Each drop
    is counted in ``dropped`` by reason and logged at most once per reason
    every 10 s. One reader at a time: the Guard actor until the first writer,
    then the core's progress thread.
    """

    def __init__(self, channel: ZmqPeerControlChannel) -> None:
        self._channel = channel
        self._initialized = False
        self._held: list[tuple[bytes, float]] = []
        self._peers: OrderedDict[tuple[str | None, str | None], bool] = OrderedDict()
        self.pool_layouts: list[tuple[str, int]] | None = None
        self.compatibility_digest: str | None = None
        # Dropped messages by reason; one reader at a time, so no lock.
        self.dropped: dict[str, int] = {}
        self._last_log: dict[str, float] = {}

    @property
    def endpoint(self) -> str | None:
        return self._channel.endpoint

    def control_bind_address(self) -> tuple[str, int]:
        return self._channel.control_bind_address()

    def initialize(self) -> None:
        # Bound at Guard start; the core's own initialize must not rebind.
        if not self._initialized:
            self._channel.initialize()
            self._initialized = True

    def send(self, endpoint: str, message: bytes) -> bool:
        return self._channel.send(endpoint, message)

    def wait_for_input(self, wake_fd: int, timeout: float) -> bool:
        return bool(self._held) or self._channel.wait_for_input(wake_fd, timeout)

    def recv(self) -> list[tuple[bytes, float]]:
        held, self._held = self._held, []
        return held + [m for m in self._channel.recv() if self._admit(m[0])]

    def close(self) -> None:
        self._channel.close()

    def take_first_writer(self, fits: Callable[[list[tuple[str, int]]], bool]) -> bool:
        """Read before any core exists; True once a first writer is held."""
        for message, received_at in self._channel.recv():
            if self.pool_layouts is not None:
                if self._admit(message):
                    self._held.append((message, received_at))
                continue
            request = self._request(message)
            if request is None:
                self._drop("before_first_writer", None)
                continue
            peer = (request.sender_control_endpoint, request.sender_incarnation)
            if not request.pool_layouts:
                self._drop("no_layout", peer)
                continue
            # Like the core's hint handler, drop requests without a sender
            # endpoint or incarnation before they can pin the layout or digest.
            if not request.sender_control_endpoint or not request.sender_incarnation:
                self._drop("invalid_sender", peer)
                continue
            layouts = [(str(name), int(size)) for name, size in request.pool_layouts]
            if not fits(layouts):
                self._drop("unusable_layout", peer, f"layouts={layouts}")
                continue
            self.pool_layouts = layouts
            self.compatibility_digest = request.compatibility_digest
            self._remember(request, True)
            self._log_digest_skipped(request)
            self._held.append((message, received_at))
        return self.pool_layouts is not None

    def _log_digest_skipped(self, request: _KeysToFetch) -> None:
        # Called once per peer: the outcome is remembered.
        if request.compatibility_digest is None or self.compatibility_digest is None:
            logger.info(
                "KVCR capacity Guard checked peer %s by layout only (no digest)",
                (request.sender_control_endpoint, request.sender_incarnation),
            )

    @staticmethod
    def _request(message: bytes) -> _KeysToFetch | None:
        if b"keys_to_fetch" not in message:
            return None
        try:
            payload = _CONTROL_DECODER.decode(message)
        except (TypeError, msgspec.DecodeError):
            return None
        return payload if isinstance(payload, _KeysToFetch) else None

    def _admit(self, message: bytes) -> bool:
        request = self._request(message)
        if request is None:
            return True  # not a _KeysToFetch (or malformed: the core decides)
        peer = (request.sender_control_endpoint, request.sender_incarnation)
        known = self._peers.get(peer)
        if known is not None:
            if not known:
                self._drop("refused_peer", peer)
            return known
        if request.pool_layouts is None:
            self._drop("no_layout", peer)
            return False
        layouts = [(name, size) for name, size in request.pool_layouts]
        # vLLM passes no digest outside claim mode: a digest is compared only
        # when both sides have one; the layout always is.
        if layouts != self.pool_layouts:
            self._drop(
                "incompatible_layout",
                peer,
                f"layouts={layouts} expected={self.pool_layouts}",
            )
            compatible = False
        elif (
            request.compatibility_digest is not None
            and self.compatibility_digest is not None
            and request.compatibility_digest != self.compatibility_digest
        ):
            self._drop(
                "incompatible_digest",
                peer,
                f"digest={request.compatibility_digest!r} "
                f"expected={self.compatibility_digest!r}",
            )
            compatible = False
        else:
            self._log_digest_skipped(request)
            compatible = True
        self._remember(request, compatible)
        return compatible

    def _drop(
        self, reason: str, peer: tuple[str | None, str | None] | None, detail: str = ""
    ) -> None:
        """Count a dropped message and warn at most once per reason per interval."""
        count = self.dropped.get(reason, 0) + 1
        self.dropped[reason] = count
        now = time.monotonic()
        last = self._last_log.get(reason, float("-inf"))
        if now - last < _GATE_LOG_INTERVAL_SECONDS:
            return
        self._last_log[reason] = now
        logger.warning(
            "KVCR capacity Guard dropped a message: reason=%s peer=%s %s"
            "(%d dropped for this reason so far)",
            reason,
            peer,
            f"{detail} " if detail else "",
            count,
        )

    def _remember(self, request: _KeysToFetch, compatible: bool) -> None:
        peer = (request.sender_control_endpoint, request.sender_incarnation)
        self._peers[peer] = compatible
        if len(self._peers) > _GATE_PEERS_MAX:
            self._peers.popitem(last=False)


class _RecoveryState:
    """One pool group's attachment, descriptors, and mutable recovery."""

    def __init__(
        self,
        spec: KVCRPoolSpec,
        compatibility_digest: str,
        pool_sizes_bytes: tuple[int, ...],
    ) -> None:
        self._spec = spec
        self._compatibility_digest = compatibility_digest
        self._pool_sizes_bytes = pool_sizes_bytes
        self.pools: tuple[_PoolDescriptor, ...] = ()
        self.attachment: KVCRPoolAttachment | None = None
        self._journal: RecoveryJournal | None = None
        self.mirror: _RecoveryMirror | None = None
        # Recovered half a Guard cannot serve; kept for the next primary, which can.
        self._g3_records: dict[BlockKey, _G3Residency] = {}

    def prepare(self) -> None:
        """Attach everything that depends only on the pool."""
        self.attachment = KVCRPoolAttachment.attach(self._spec, collapse=True)
        self._journal = RecoveryJournal(self.attachment)

    def configure(self, pool_layouts: PoolBlockLayouts) -> None:
        """Take up an ordered layout and its prior recovery atomically."""
        if len(pool_layouts) != len(self._pool_sizes_bytes):
            raise ValueError("pool layout must match the number of pools in the Guard")
        offset = self._spec.journal_bytes
        descriptors = []
        for size_bytes, (name, block_size_bytes) in zip(
            self._pool_sizes_bytes, pool_layouts
        ):
            descriptors.append(
                _PoolDescriptor(name, size_bytes, block_size_bytes, offset)
            )
            offset += size_bytes
        pools = tuple(descriptors)
        mirror = self.mirror
        if mirror is None:
            mirror = read_handback(self.attachment, self._compatibility_digest, pools)
        self.pools = pools
        self.mirror = mirror

    def start_primary(self) -> None:
        """Arm recovery for the accepted primary and reset its journal."""
        if self.mirror is None:
            self.mirror = _RecoveryMirror(tuple(pool.name for pool in self.pools))
        self._journal.reset()

    def poll(self) -> bool:
        """Mirror one bounded journal batch; True if more may remain."""
        mirror = self.mirror
        if mirror is None:
            return False
        try:
            for _ in range(_POLL_BATCH):
                frame = self._journal.read_next()
                if frame is None:
                    return False
                mirror.apply(*frame)
            return True
        except (RecoveryJournalError, RecoveryMirrorError) as error:
            self._drop_recovery(error)
        return False

    def invalidate_journal(self) -> None:
        if self._journal is not None:
            with suppress(Exception):
                self._journal.invalidate()

    def take_for_promotion(self) -> dict[BlockKey, _BlockRecord]:
        """Drain and transfer recovered records, leaving a fresh mirror."""
        records: dict[BlockKey, _BlockRecord] = {}
        mirror = self.mirror
        if mirror is None:
            logger.warning("KVCR pool has no recovered state to promote")
        else:
            try:
                # The primary is gone, so there is no more journal traffic coming.
                for frame in self._journal.drain():
                    mirror.apply(*frame)
                records = mirror.take_records()
            except (RecoveryJournalError, RecoveryMirrorError) as error:
                self._drop_recovery(error)
        # A handover still needs somewhere to put the core's eventual records.
        self.mirror = _RecoveryMirror(tuple(pool.name for pool in self.pools))
        return records

    def prepare_to_serve(
        self, records: dict[BlockKey, _BlockRecord]
    ) -> dict[BlockKey, _BlockRecord]:
        """Keep the unserved G3 half and transfer the G2 half in place."""
        self._g3_records = {}
        return _without_g3(records, self._g3_records)

    def release_snapshot_region(self) -> None:
        self.attachment.release_snapshot_region()

    # TODO: Verify the G3 files a handover describes. Nothing holds them while
    # this Guard serves -- the exclusive lock lives with the tier, and a Guard
    # opens no G3 -- so a second KVCR on the same paths goes unnoticed and the
    # replacement serves whatever is in the slots. Refusing two pools that name
    # the same paths is the cheap first step; it does not cover a second
    # service, or a KVCR using G3 with no pool at all.
    def hand_back(self, records: dict[BlockKey, _BlockRecord]) -> None:
        """Write and mirror a closed core's mutable record table in place."""
        mirror = self.mirror
        records = _with_g3(records, self._g3_records)
        try:
            self._write_handback(records)
        except OSError as error:
            if error.errno not in _RECOVERY_CAPACITY_ERRORS:
                raise
            # A truncated snapshot and a retained mirror must never diverge.
            self._drop_recovery(error)
        else:
            mirror.adopt(records)
        self._g3_records = {}

    def release(self) -> None:
        """Write the current primary's journal tail, then drop its mirror."""
        mirror = self.mirror
        try:
            while (frame := self._journal.read_next()) is not None:
                mirror.apply(*frame)
            self._write_handback(mirror.take_records())
        except (RecoveryJournalError, RecoveryMirrorError) as error:
            self._drop_recovery(error)
        except OSError as error:
            if error.errno not in _RECOVERY_CAPACITY_ERRORS:
                raise
            self._drop_recovery(error)
        self.mirror = None

    def _drop_recovery(
        self, error: RecoveryJournalError | RecoveryMirrorError | OSError
    ) -> None:
        logger.warning(
            "KVCR pool recovery disabled; claimable but cold if this primary dies: %s",
            error,
        )
        self.mirror = None

    def _write_handback(self, records: Mapping[BlockKey, _BlockRecord]) -> None:
        write_recovery_snapshot(
            self.attachment,
            canonical_pool_terms(self._compatibility_digest, self.pools, self._spec),
            _recovery_frames(records),
        )

    def close(self) -> None:
        """Close the attachment, retaining it if close must be retried."""
        if self.attachment is not None:
            self.attachment.close()
            self.attachment = None
            self._journal = None
            self.mirror = None
            self._g3_records = {}
            self.pools = ()


class _Command:
    """One request on the Guard's mailbox, and the future its answer arrives on."""

    def __init__(self, operation: str, args: tuple[Any, ...] = ()) -> None:
        self.operation, self.args = operation, args
        self.future: concurrent.futures.Future[Any] = concurrent.futures.Future()


class _Phase(enum.Enum):
    """First six: stable resting states. Last three: transient reservations taken
    before a command is queued, so a conflicting command is refused immediately.
    """

    UNCONFIGURED = enum.auto()
    IDLE = enum.auto()
    STANDBY = enum.auto()
    PRIMARY = enum.auto()
    FAILED = enum.auto()
    CLOSED = enum.auto()
    CLAIMING = enum.auto()
    RELEASING = enum.auto()
    PROMOTING = enum.auto()


class _Guard:
    """One pool group's lifecycle actor: owns its allocation, control endpoint,
    holder pidfd, and recovery state, alive as long as the service owns the group.
    Outlives every primary: a claim is reported to it, not what creates it.
    """

    def __init__(
        self,
        spec: KVCRPoolSpec,
        failure_callback: Callable[..., None] | None = None,
        *,
        compatibility_digest: str | None,
        guard_index: int = 0,
        pool_sizes_bytes: tuple[int, ...],
        owner: _KVCRPoolOwner | None = None,
        refusing: Callable[[], bool] = lambda: False,
        heartbeat_timeout_seconds: float | None = None,
        startup_timeout_seconds: int | None = None,
        inventory_sink_path: str | None = None,
        control: tuple[str, int, str | None] | None = None,
    ) -> None:
        if heartbeat_timeout_seconds is not None and not (
            _MIN_HEARTBEAT_TIMEOUT_SECONDS <= heartbeat_timeout_seconds < float("inf")
        ):
            raise ValueError("KVCR Guard heartbeat timeout must be at least 1 s")
        self._spec = spec
        self._guard_index = guard_index
        # Owned here, not by the registry: one thread owns one pool group, so a
        # claim needs no lock -- the mailbox is the reservation.
        self._owner = owner
        self._refusing = refusing
        self._pool_lease = _PoolLease(guard_index)
        self._dead_incarnations: set[str] = set()
        # Owned by the current primary.
        self._control: ZmqPeerControlChannel | None = None
        self._configured: _TierConfig | None = None
        self._recovery = _RecoveryState(
            spec, compatibility_digest or "", pool_sizes_bytes
        )
        # Capacity-only: serves its own control address, no claimant, no lease.
        self._gate: _FirstWriterGate | None = None
        if control is not None:
            host, port, advertise_host = control
            channel = ZmqPeerControlChannel(host, port, advertise_host or host)
            if advertise_host is None:
                # As with a claim: peers answer the routes its requests carry.
                channel.endpoint = None
            self._gate = _FirstWriterGate(channel)
        self._core = None
        # Released cores still registering; _poll closes each once registered.
        self._orphans: list[_KVCRCore] = []
        self._commands: queue.Queue[_Command] = queue.Queue()
        self._ops = {
            "claim": self._claim,
            "release": self._stand_down,
            "abort": self._abort,
            "close": self._close,
        }
        self._thread = threading.Thread(
            target=self._run, name=f"kvcr-guard-{spec.pool_id}", daemon=True
        )
        self._started = self._closed = self._serving = self._resumable = False
        # Guards phase, reservation, lease, and failure; never held across
        # blocking work. Callers reserve transitions; only the actor runs them.
        self._phase_lock = threading.Lock()
        self._phase = _Phase.UNCONFIGURED
        self._reserved: _Phase | None = None
        self._closing = False
        self._failure: BaseException | None = None
        self._failure_callback = failure_callback or (lambda guard, error: None)
        self._last_heartbeat: float | None = None
        self._heartbeat_timeout = heartbeat_timeout_seconds
        self._startup_timeout = startup_timeout_seconds
        self._inventory_sink: _JsonlInventorySink | None = None
        if inventory_sink_path is not None:
            self._inventory_sink = _JsonlInventorySink(inventory_sink_path, guard_index)
        # Identity of the lease whose fencing failure has been logged: the actor
        # retries every millisecond, and one warning per lease is enough.
        self._fence_failed: object | None = None
        self._last_progress = time.monotonic()

    @property
    def heartbeat_enabled(self) -> bool:
        return self._heartbeat_timeout is not None

    def _fail(self, error: BaseException) -> None:
        with self._phase_lock:
            self._failure = error
            self._phase = _Phase.FAILED
        self._escalate(error)

    @property
    def dead_incarnations(self) -> tuple[str, ...]:
        """Snapshot confirmed deaths for a replacement primary's claim."""
        with self._phase_lock:
            return tuple(sorted(self._dead_incarnations))

    def start(self) -> None:
        """Attach the pool and begin the lifecycle thread, before any claim."""
        if self._started:
            raise RuntimeError("Guard preparation was already attempted")
        self._started = True
        # Attaching is not thread-affine; done here so a failure surfaces
        # directly, with nothing to tear down.
        self._recovery.prepare()
        if self._gate is not None:
            # Bound now so a taken port fails startup, not the first writer.
            self._gate.initialize()
            self._control = self._gate
        self._thread.start()

    def claim(
        self,
        liveness: PidfdLiveness,
        tier_config: _TierConfig,
        bind: tuple[str, int],
        advertise_host: str | None = None,
    ) -> "tuple[KVCRPoolSpec, tuple[_PoolDescriptor, ...], int, _Lease]":
        """Give this pool group to a primary, with its Guard's endpoint.
        Reserved on the requesting thread: a mid-transition pool answers busy
        immediately instead of queueing the claimant.
        """
        self._reserve_claim()
        return self._submit(
            _Command("claim", (liveness, tier_config, bind, advertise_host))
        )

    def release(self, lease: "_Lease") -> None:
        """End a lease. The pool keeps its Guard, and the Guard its records."""
        self._end_lease(lease, "release")

    def heartbeat(self, lease: "_Lease") -> None:
        """Record a beat from the current primary, arming the timeout."""
        with self._phase_lock:
            if (
                self._heartbeat_timeout is None
                or self._pool_lease.current is not lease
                or self._serving
                or self._reserved is _Phase.PROMOTING
            ):
                return
            self._last_heartbeat = time.monotonic()

    def abort_grant(self, lease: "_Lease") -> None:
        """Roll back a lease its claimant declared it never served.
        Sent only after the claimant stopped local access, so a stood-down
        serving Guard may resume; otherwise an ordinary release.
        """
        self._end_lease(lease, "abort")

    def _end_lease(self, lease: "_Lease", operation: str) -> None:
        """Queue a release or abort; a stale lease is a no-op. Absorbed during
        shutdown too: the close path owns every resource this touches.
        """
        with self._phase_lock:
            if self._closing or self._pool_lease.current is not lease:
                return
            if self._reserved is not None:
                if self._reserved is not _Phase.PROMOTING:
                    raise KVCRServiceError(f"KVCR Guard {self._guard_index} is busy")
                # Queue it: actor dispatch revalidates the lease, and promotion
                # may already have closed this pidfd, which polling would raise on.
            else:
                self._reserved = _Phase.RELEASING
        self._submit(_Command(operation, (lease,)))

    def close(self) -> None:
        try:
            self.begin_close()
            if self.finish_close(time.monotonic() + 30.0):
                raise TimeoutError("KVCR Guard lifecycle thread did not stop")
        except BaseException:
            if not self._thread.is_alive():
                # First failure wins: reclamation usually fails because the
                # close did, so its error would mask the cause.
                with suppress(Exception):
                    self.reclaim_pool()
            raise
        if not self._thread.is_alive():
            self.reclaim_pool()

    def begin_close(self) -> None:
        """Stop taking work and queue the teardown without waiting: a wedged
        pool must not keep its neighbours from being told to close.
        """
        with self._phase_lock:
            already = self._closing
            self._closing = True
        if not self._started or not self._thread.is_alive():
            # Inline, and retried on a later call if it raised the first time.
            if not self._closed:
                self._close_resources()
                self._closed = True
            return
        if not already:
            self._commands.put(_Command("close"))

    def finish_close(self, deadline: float) -> bool:
        """Wait out a begun close; True if the actor is wedged past the
        deadline. A close that finished but failed raises its reason here.
        """
        if not self._started or self._thread.ident is None:
            # The thread never ran; begin_close already closed inline.
            return False
        # Always join: _closed is set before the actor's final drain, so the
        # flag alone could report done while the thread still holds the mailbox.
        self._thread.join(max(0.0, deadline - time.monotonic()))
        if self._thread.is_alive():
            return True
        if not self._closed and self._failure is not None:
            raise self._failure
        return False

    def _reserve_claim(self) -> None:
        """Take the transition slot for a claim, or refuse right now."""
        with self._phase_lock:
            if self._closing:
                raise KVCRServiceError("KVCR pool registry is closed")
            if self._gate is not None:
                raise KVCRServiceError(
                    f"KVCR Guard {self._guard_index} serves capacity only; "
                    "claims are refused"
                )
            if self._failure is not None:
                raise self._failure
            if self._reserved is not None:
                raise KVCRServiceError(f"KVCR Guard {self._guard_index} is busy")
            if self._phase is _Phase.PRIMARY:
                lease = self._pool_lease.current
                if self._pool_lease.poll_pidfd(lease) is None:
                    raise KVCRServiceError(
                        f"KVCR Guard {self._guard_index} is held by another worker"
                    )
                # Dead but not yet promoted: the actor is the sole authority.
                raise KVCRServiceError(f"KVCR Guard {self._guard_index} is busy")
            if self._phase in (_Phase.FAILED, _Phase.CLOSED):
                raise KVCRServiceError("KVCR pool registry is closed")
            self._reserved = _Phase.CLAIMING

    def _submit(self, command: _Command) -> Any:
        """Run one command on the actor thread and wait for its outcome.
        The unbounded wait is guarded: the reservation refuses later callers,
        and an actor exiting mid-wait answers with a typed error.
        """
        self._commands.put(command)
        while True:
            try:
                # futures.TimeoutError != the builtin before 3.11; 3.10 is the floor.
                return command.future.result(timeout=0.1)
            except concurrent.futures.TimeoutError as error:
                if command.future.done():
                    if command.future.exception() is error:
                        # The handler raised this TimeoutError; it is the answer.
                        raise
                    # Answered in the gap after the timeout; re-read, or a
                    # committed lease would be reported as a timeout.
                    continue
                if not self._thread.is_alive():
                    if command.future.done():
                        # Completed in the gap between the wait and this check.
                        continue
                    # The exit drain answers everything queued; this covers a racer.
                    raise KVCRServiceError("KVCR pool registry is closed") from None

    def _run(self) -> None:
        try:
            self._serve_commands()
        except BaseException as error:  # noqa: BLE001 - the loop itself failed
            self._record_background_failure(error)
        finally:
            # However this thread ended, nothing queued may wait forever.
            with self._phase_lock:
                self._closing = True
            with suppress(queue.Empty):
                while True:
                    self._commands.get_nowait().future.set_exception(
                        KVCRServiceError("KVCR pool registry is closed")
                    )

    def _serve_commands(self) -> None:
        draining = False
        while True:
            self._last_progress = time.monotonic()
            try:
                if draining:
                    # More was waiting last time round, so do not go back to
                    # sleep on it -- but still take a command if one arrived.
                    command = self._commands.get_nowait()
                else:
                    # Nothing publishes into a pool no primary holds, so an
                    # unclaimed Guard wakes at most once a second for health reporting.
                    busy = (
                        self._serving
                        or self._control is not None
                        or bool(self._orphans)
                    )
                    timeout = _POLL_SECONDS if busy and not self._failure else 1.0
                    command = self._commands.get(timeout=timeout)
            except queue.Empty:
                self._observe_holder()
                draining = self._poll()
                continue
            if command.operation in ("release", "abort"):
                with self._phase_lock:
                    current = self._pool_lease.current is command.args[0]
                    if current:
                        # A promotion in flight owns the reservation, so _end_lease
                        # queued this command without taking one.
                        self._reserved = _Phase.RELEASING
                if not current:
                    command.future.set_result(None)
                    continue
            failed: BaseException | None = None
            try:
                result = self._ops[command.operation](*command.args)
            except BaseException as error:  # noqa: BLE001 - returned to caller
                failed = error
                with self._phase_lock:
                    # The one rollback point: success commits a stable phase itself.
                    self._reserved = None
                command.future.set_exception(error)
            else:
                with self._phase_lock:
                    self._reserved = None
                command.future.set_result(result)
            if command.operation == "close":
                if failed is not None:
                    # A failed close is final; finish_close raises the reason.
                    with self._phase_lock:
                        self._failure = failed
                        self._phase = _Phase.FAILED
                return

    def _log_promotion_stage(self, stage: str) -> None:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "KVCR_EVENT guard_promotion_stage stage=%s guard=%d pool=%s "
                "tid=%d monotonic_ns=%d thread_cpu_ns=%d",
                stage,
                self._guard_index,
                self._spec.pool_id,
                threading.get_native_id(),
                time.monotonic_ns(),
                time.thread_time_ns(),
            )

    def _observe_holder(self) -> None:
        """Notice the current primary dying. Polled between commands on the
        actor thread, so a death and every command are totally ordered.
        """
        with self._phase_lock:
            if (
                self._phase is not _Phase.PRIMARY
                or self._reserved is not None
                or self._closing
            ):
                return
            lease = self._pool_lease.current
        flags = self._pool_lease.poll_pidfd(lease)
        with self._phase_lock:
            if (
                self._pool_lease.current is not lease
                or self._reserved is not None
                or self._closing
            ):
                # Interpret only while this lease is current and no transition began.
                return
            if flags is None and (
                self._heartbeat_timeout is None
                or self._last_heartbeat is None
                or time.monotonic() - self._last_heartbeat < self._heartbeat_timeout
            ):
                return
            self._reserved = _Phase.PROMOTING
        try:
            if flags is not None and not flags & select.POLLIN:
                # The process may still be alive: promoting could seat a
                # second server over a live mapping.
                raise OSError(f"pidfd poll returned without POLLIN: {flags:#x}")
            if flags is None:
                if not self._fence_missing_primary(lease):
                    return
                self._promote()
                with self._phase_lock:
                    self._last_heartbeat = None
                logger.warning(
                    "KVCR Guard %d promoted after heartbeat timeout",
                    self._guard_index,
                )
            else:
                if lease.incarnation is not None:
                    with self._phase_lock:
                        self._dead_incarnations.add(lease.incarnation)
                self._log_promotion_stage("death_observed")
                self._promote_for(lease)
        except BaseException as error:  # noqa: BLE001 - service-fatal
            self._fail(error)
        finally:
            with self._phase_lock:
                self._reserved = None

    def _fence_missing_primary(self, lease: "_Lease") -> bool:
        """Kill a primary that stopped heartbeating, so it cannot write again.

        Best-effort, and weaker than the fenced-takeover contract: a successful
        pidfd_send_signal() means the signal was queued, not that the primary
        stopped. SIGKILL cannot be caught, but a primary in uninterruptible
        sleep finishes its kernel operation first, and nothing here orders
        delivery before promotion. Only confirmed exit via POLLIN fences for
        certain, which is why this stays opt-in.

        Checking PF_EXITING (0x4 in field 9 of /proc/<pid>/stat) would close
        most of that gap far sooner than the pidfd reports death, but it needs
        a shared PID namespace, which separate containers do not have.

        Returns whether the pool is safe to take over.
        """
        try:
            signal.pidfd_send_signal(lease.fileno(), signal.SIGKILL)
        except ProcessLookupError:
            return True  # already gone; the poll below will confirm it
        except (OSError, ValueError) as error:
            # Unfenced: a live primary could still be writing, so stay put and
            # let confirmed death drive the takeover instead.
            if self._fence_failed is not lease:
                self._fence_failed = lease
                logger.warning(
                    "KVCR Guard %d cannot fence its primary, waiting for pidfd: %s",
                    self._guard_index,
                    error,
                )
            return False
        return True

    def _claim(
        self,
        liveness: PidfdLiveness,
        tier_config: _TierConfig,
        bind: tuple[str, int],
        advertise_host: str | None = None,
    ) -> "tuple[KVCRPoolSpec, tuple[_PoolDescriptor, ...], int, _Lease]":
        """Give the pool to a primary, and take up the endpoint it named.
        All fallible work runs before the lease exists, and commit and refusal
        share one lock: a lease is never half-granted.
        """
        listener, bound_here = self._pool_lease.bind(bind)
        granted_fd = -1
        try:
            granted_fd = os.dup(listener.fileno())
            # from_shared_listener detaches its argument; give it a duplicate.
            duplicate = socket.socket(fileno=os.dup(listener.fileno()))
            try:
                control = ZmqPeerControlChannel.from_shared_listener(
                    duplicate, advertise_host
                )
            except BaseException:
                duplicate.close()
                raise
            self._adopt(control, tier_config)
            with self._phase_lock:
                if not self._closing and not self._refusing():
                    self._pool_lease.current = liveness
                    # Arm early promotion only after the claimant's first heartbeat.
                    self._last_heartbeat = None
                    self._phase = _Phase.PRIMARY
                    logger.debug(
                        "KVCR_EVENT primary_attached guard=%d pool=%s control=%s:%d",
                        self._guard_index,
                        self._spec.pool_id,
                        bind[0],
                        bind[1],
                    )
                    return self._spec, self._recovery.pools, granted_fd, liveness
            # Refused at the commit: a closing service must not grant a pool.
            # Everything adopted goes back as a release would have put it.
            self._release()
            with self._phase_lock:
                self._phase = _Phase.IDLE
            raise KVCRServiceError("KVCR pool registry is closed")
        except BaseException as error:
            if granted_fd >= 0:
                with suppress(OSError):
                    os.close(granted_fd)
            if bound_here:
                # Keeping an address this claim chose would refuse a retry as a move.
                unbind_error = self._pool_lease.unbind()
                if unbind_error is not None:
                    self._escalate(unbind_error)
            if isinstance(error, (ValueError, RecoveryMirrorError)):
                raise KVCRServiceError(str(error)) from error
            raise

    def _stand_down(self, lease: "_Lease") -> None:
        """End this lease, keeping what it left for the next primary.
        Staleness was decided at actor dispatch; here the lease is current.
        """
        try:
            self._release()
        except BaseException as error:
            # Escalated before the pool is exposed: a partial handback may remain.
            self._fail(error)
            raise
        finally:
            lease.close()
            with self._phase_lock:
                self._pool_lease.clear_if_current(lease)
        with self._phase_lock:
            self._phase = _Phase.IDLE

    def _abort(self, lease: "_Lease") -> None:
        """Undo a grant its claimant declared unserved: resume, or release.
        Resume is safe: the claimant stopped local access for good, the mirror
        holds the handback, the journal is reset -- promotion serves it back.
        """
        if self._resumable and not self._serving and self._recovery.mirror is not None:
            try:
                self._promote_for(lease)
            except BaseException as error:
                self._fail(error)
                raise
            return
        self._stand_down(lease)

    def _promote_for(self, lease: "_Lease") -> None:
        """Take the pool over from the primary that just died."""
        try:
            if not self._serving:
                self._promote()
        finally:
            lease.close()
            with self._phase_lock:
                self._pool_lease.clear_if_current(lease)
        with self._phase_lock:
            self._phase = _Phase.STANDBY

    def _escalate(self, error: BaseException) -> None:
        logger.critical("KVCR Guard %d failed", self._guard_index)
        try:
            self._failure_callback(self, error)
        except BaseException:  # noqa: BLE001 - retain the original failure
            logger.exception("Failed to notify KVCR-Service of Guard failure")

    def _close(self) -> None:
        self._close_resources()
        self._closed = True
        with self._phase_lock:
            self._phase = _Phase.CLOSED

    def _adopt(self, control: ZmqPeerControlChannel, tier_config: _TierConfig) -> None:
        """Take up a new primary, handing over whatever the last one left.
        A serving Guard hands back first, so it stops answering before the
        replacement starts; held records are kept, not re-read from the region.
        """
        try:
            # Everything that can refuse this claim runs before anything
            # moves: refusing later leaves the pool with no reader.
            if self._failure is not None:
                raise self._failure
            self._refuse_incompatible(tier_config)
            # The prior handback is this lease's baseline. Read now, under
            # the claim's layout: refusing at promotion stops the service,
            # and a claimant dying in between takes everything with it.
            self._recovery.configure(tier_config.pool_layouts)
            # Last, once nothing left can refuse this claim: a pool whose handback
            # would not replay has not chosen anything, and a corrected claim can
            # still have it.
            self._configured = tier_config
        except BaseException:
            control.close()
            raise

        try:
            if self._serving:
                self._hand_back()
                self._resumable = True
            # A refused handback is cold for the new lease, not unmirrored.
            self._recovery.start_primary()
            # The old channel is the last reference to the prior primary's listener.
            if self._control is not None:
                self._control.close()
            self._control = control
            self._prepare_core()
        except BaseException as error:
            # The pool has changed hands and nothing here can put it back, so
            # this stopped being something a claimant could be told about.
            control.close()
            self._record_background_failure(error)
            raise

    def _release(self) -> None:
        """Give up the current primary. The mirror is written out and dropped:
        kept, it would map keys to slots a later claimant allocated over.
        """
        self._resumable = False
        if self._failure is not None:
            raise self._failure
        if self._serving:
            self._hand_back()
            # Re-adopt lets start_primary() retain or replace the mirror.
            self._recovery.mirror = None
        elif self._core is not None:
            if self._core._progress._prepare_ready.is_set():
                self._core.close()
                self._control = None
            else:
                # Closing now would wait out the registration.
                self._orphans.append(self._core)
            self._core = None
        if self._recovery.mirror is not None:
            self._recovery.release()
        if self._control is not None:
            self._control.close()
            self._control = None

    def _refuse_incompatible(self, tier_config: _TierConfig) -> None:
        """Refuse tiers other than the ones this pool group was claimed with.
        The first claim fixes configuration for the service's lifetime: the
        bytes stay, and a changed block size or G3 path order misnames every slot.
        """
        if self._configured is not None and self._configured != tier_config:
            raise RecoveryMirrorError(
                "KVCR pool was claimed with another tier configuration"
            )

    def _poll(self) -> bool:
        """Mirror what is waiting; True if more remains. The batch bounds a
        command's wait, not how much drains.
        """
        if self._failure is not None:
            return False
        try:
            for orphan in list(self._orphans):
                if orphan._progress._prepare_ready.is_set():
                    # Dropped only once closed; shutdown still sees a failed one.
                    orphan.close()
                    self._orphans.remove(orphan)
            if self._serving:
                self._core.poll_completed()
            elif self._gate is not None:
                if self._gate.take_first_writer(self._layout_fits):
                    self._serve_capacity()
            else:
                if self._core is not None:
                    # Preparation runs in the background; report its failure here.
                    self._core._progress.raise_if_failed()
                return self._recovery.poll()
        except RecoveryMirrorError as error:
            self._recovery.invalidate_journal()
            self._record_background_failure(error)
        except BaseException as error:  # noqa: BLE001 - promotion/close observes it
            self._record_background_failure(error)
        return False

    def _layout_fits(self, pool_layouts: list[tuple[str, int]]) -> bool:
        """Whether a first writer's layout can describe this Guard's pools."""
        if len(pool_layouts) != len(self._recovery._pool_sizes_bytes):
            return False
        try:
            _TierConfig(pool_layouts, None)
        except (TypeError, ValueError, msgspec.ValidationError):
            return False
        return all(
            0 < block <= size
            for (_, block), size in zip(pool_layouts, self._recovery._pool_sizes_bytes)
        )

    def _serve_capacity(self) -> None:
        """Set the pool up under the first writer's layout and serve at once.

        Reuses the claim path's configure/prepare/serve steps; nothing is
        recovered, and the held first message is the core's first read.
        """
        started = time.monotonic()
        gate = self._gate
        self._recovery._compatibility_digest = gate.compatibility_digest or ""
        self._recovery.configure(gate.pool_layouts)
        self._configured = _TierConfig(gate.pool_layouts, None)
        self._prepare_core()
        self._serve({}, started, time.monotonic(), event="guard_serving_capacity")
        with self._phase_lock:
            self._phase = _Phase.STANDBY
        logger.info(
            "KVCR_EVENT guard_capacity_configured guard=%d control=%s layouts=%s",
            self._guard_index,
            gate.endpoint,
            gate.pool_layouts,
        )

    def _record_background_failure(self, error: BaseException) -> None:
        with self._phase_lock:
            self._failure = error
            self._phase = _Phase.FAILED
        logger.exception("KVCR Guard background polling failed")
        # Shut what this answered on so the address stops accepting what nothing
        # will read. Best effort; the process exit closes what this could not.
        try:
            if self._core is not None:
                self._core.close()
            elif self._control is not None:
                self._control.close()
        except BaseException:  # noqa: BLE001 - retain the original failure
            logger.exception("Failed to fence a failed KVCR Guard endpoint")
        try:
            self._failure_callback(self, error)
        except BaseException:  # noqa: BLE001 - retain the original failure
            logger.exception("Failed to notify KVCR-Service of Guard failure")

    def _promote(self) -> None:
        """Take the pool over from the dead primary, warm if anything survived."""
        self._resumable = False
        if self._failure is not None:
            raise self._failure
        started = time.monotonic()
        records = self._recovery.take_for_promotion()
        self._log_promotion_stage("records_recovered")
        self._serve(records, started, time.monotonic())

    def _serve(
        self,
        records: dict[BlockKey, _BlockRecord],
        started: float,
        drained: float,
        event: str = "guard_promoted",
    ) -> None:
        """Answer on this pool group's endpoint, with whatever came back from it.

        Serving nothing is still serving: answering refuses peers that staying
        bound would leave hanging. G2 only, no G3: that half is kept whole for
        the replacement. A new NIXL agent name keeps peers off the dead one's.
        """
        records = self._recovery.prepare_to_serve(records)
        recovered_blocks = sum(r.local_dram is not None for r in records.values())

        core = self._core
        if core is None:
            raise RecoveryMirrorError("Guard transport was not prepared")
        agent_name = core.nixl_agent_name
        # Shared, not copied: a later confirmed death must reach a serving core.
        core._remote_fw_dram._dangling_ops.dead_incarnations = self._dead_incarnations
        core._retained_g3_keys = self._recovery._g3_records.keys()
        core.adopt_recovery_records(records)
        # A previous handover describes slots this Guard is about to move, and it is
        # already in the mirror. Leaving it would map keys to overwritten bytes.
        self._recovery.release_snapshot_region()
        self._log_promotion_stage("records_adopted")
        start_started = time.monotonic()
        core.start()
        serving = time.monotonic()
        self._serving = True
        self._log_promotion_stage("serving")
        endpoint = self._pool_lease.bind_address
        control_endpoint = (
            "unbound" if endpoint is None else f"{endpoint[0]}:{endpoint[1]}"
        )
        logger.info(
            "KVCR_EVENT %s guard=%d pool=%s recovered_blocks=%d "
            "agent=%s control=%s recovery_ms=%.3f setup_ms=%.3f "
            "start_ms=%.3f promotion_ms=%.3f",
            event,
            self._guard_index,
            self._spec.pool_id,
            recovered_blocks,
            agent_name,
            control_endpoint,
            (drained - started) * 1000,
            (start_started - drained) * 1000,
            (serving - start_started) * 1000,
            (serving - started) * 1000,
        )

    def _prepare_core(self) -> None:
        """Register the Guard's pool without accepting control traffic."""

        dram = LocalDramOptions(
            [
                (
                    pool.name,
                    self._recovery.attachment.address + pool.offset_bytes,
                    pool.size_bytes,
                )
                for pool in self._recovery.pools
            ],
            self._configured.remote_fw_dram_backend,
        )
        self._log_promotion_stage("core_init_start")
        core = _KVCRCore(
            KVCRConfig(
                nixl_agent_name=f"KVCR-Guard-{uuid.uuid4()}",
                pool_layouts=self._configured.pool_layouts,
                nixl_listen_port=0,
                startup_timeout_seconds=self._startup_timeout,
            ),
            KVCRBindings(
                framework_control=self._control, inventory_sink=self._inventory_sink
            ),
            KVCRBackendConfigs(
                local_dram=dram,
                g3=None,
                remote_fw_dram=RemoteFWDramOptions(
                    backend=self._configured.remote_fw_dram_backend
                ),
            ),
        )
        if self._inventory_sink is not None:
            core._hint_ack_sink = self._inventory_sink.ack
        self._core = core
        self._log_promotion_stage("core_init_done")
        # Registration can take long; promotion's start() waits for it.
        core._progress.prepare(wait=False)

    def _hand_back(self) -> None:
        """Stop serving, leaving this pool group's state where the next primary looks.
        The core closes first: the Guard stops answering, and region and
        records both come from the map close leaves behind.
        """
        core = self._core
        if core is None or self._recovery.mirror is None:
            raise RecoveryMirrorError("a serving Guard has no state to hand back")
        self._log_promotion_stage("handback_start")
        core.close()
        self._log_promotion_stage("core_closed")
        self._recovery.hand_back(core._block_record_map)
        self._log_promotion_stage("handback_done")
        self._core = None
        self._serving = False

    def _close_resources(self) -> None:
        # Stop every core, released ones first; a refused close keeps the
        # pool mapped below.
        failure: BaseException | None = None
        for core in (*self._orphans, self._core):
            if core is None:
                continue
            try:
                self._close_core(core)
            except BaseException as error:  # noqa: BLE001 - raised below
                failure = failure or error
            else:
                if core in self._orphans:
                    self._orphans.remove(core)
        if failure is not None:
            raise failure
        # Every close runs regardless; the first failure is the raised one.
        for give_back in (
            self._close_control,
            self._recovery.close,
            self._pool_lease.close,
            self._close_inventory_sink,
        ):
            try:
                give_back()
            except BaseException as error:  # noqa: BLE001 - raised below
                failure = failure or error
        if failure is not None:
            raise failure

    def _close_inventory_sink(self) -> None:
        if self._inventory_sink is not None:
            self._inventory_sink.close()

    @staticmethod
    def _close_core(core: _KVCRCore) -> None:
        try:
            core.close()
        except BaseException:
            if not core.is_quiescent():
                # Still registering or moving bytes: unmapping under it faults.
                raise
            logger.warning(
                "KVCR Guard core close failed after reaching quiescence",
                exc_info=True,
            )

    def _close_control(self) -> None:
        if self._control is not None:
            self._control.close()
            self._control = None

    def reclaim_pool(self) -> None:
        if self._owner is None:
            return
        if self._recovery.attachment is not None:
            # The mapping would not close; unlinking now would hide
            # still-committed RAM from the next start's purge.
            return
        self._owner.close()
        self._owner = None
