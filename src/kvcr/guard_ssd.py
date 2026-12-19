# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Foundations for the Guard's independently fenced SSD Pooling assignment.

This module does not grant a lease on its own: callers must serialize it with
Guard claimant liveness and must retain the fence until Agent close or death.
"""

import fcntl
import hashlib
import mmap
import os
import select
from typing import Annotated

import msgspec


class SSDDevice(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Native RegionAssignment device fields, in native descriptor order."""

    identity: bytes
    incarnation: bytes
    capacity_bytes: Annotated[int, msgspec.Meta(gt=0)]
    unit_bytes: Annotated[int, msgspec.Meta(gt=0)]
    min_object_bytes: Annotated[int, msgspec.Meta(gt=0)]
    max_key_bytes: Annotated[int, msgspec.Meta(gt=0)]
    data_units: Annotated[int, msgspec.Meta(gt=0)]
    data_offset: Annotated[int, msgspec.Meta(ge=0)]
    snapshot_region_bytes: Annotated[int, msgspec.Meta(gt=0)]

    def __post_init__(self) -> None:
        if (
            len(self.identity) != 32
            or not any(self.identity)
            or len(self.incarnation) != 16
            or not any(self.incarnation)
        ):
            raise ValueError("invalid SSD identity or incarnation length")
        if (
            min(
                self.capacity_bytes,
                self.unit_bytes,
                self.min_object_bytes,
                self.max_key_bytes,
                self.data_units,
                self.snapshot_region_bytes,
            )
            <= 0
            or self.data_offset < 0
            or max(
                self.capacity_bytes,
                self.unit_bytes,
                self.min_object_bytes,
                self.data_units,
                self.data_offset,
                self.snapshot_region_bytes,
            )
            >= 2**64
        ):
            raise ValueError("invalid SSD device geometry")
        if self.max_key_bytes > 256:
            raise ValueError("SSD maximum key length exceeds 256")
        if self.data_offset + self.data_units * self.unit_bytes > self.capacity_bytes:
            raise ValueError("SSD data geometry exceeds device capacity")


class SSDAssignment(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Stable region identity; paths do not identify opened SSD devices."""

    group: bytes
    namespace: bytes
    compatibility_digest: bytes
    devices: Annotated[
        tuple[SSDDevice, ...], msgspec.Meta(min_length=1, max_length=128)
    ]

    def __post_init__(self) -> None:
        if not 1 <= len(self.devices) <= 128:
            raise ValueError("SSD assignment requires 1 to 128 devices")
        if not self.group or len(self.group) > 256 or len(self.namespace) > 256:
            raise ValueError("invalid SSD group or namespace length")
        if len(self.compatibility_digest) != 32:
            raise ValueError("SSD compatibility digest must be 32 bytes")
        if len({device.identity for device in self.devices}) != len(self.devices):
            raise ValueError("duplicate SSD device identity in assignment")

    def digest(self) -> bytes:
        # Encoding a tuple, rather than a map, fixes order independently of map
        # implementation details; the domain tag permits future format changes.
        devices = tuple(
            (
                device.identity,
                device.incarnation,
                device.capacity_bytes,
                device.unit_bytes,
                device.min_object_bytes,
                device.max_key_bytes,
                device.data_units,
                device.data_offset,
                device.snapshot_region_bytes,
            )
            for device in self.devices
        )
        payload = msgspec.msgpack.encode(
            (
                b"kvcr-ssd-assignment-v1",
                self.group,
                self.namespace,
                self.compatibility_digest,
                devices,
            )
        )
        return hashlib.sha256(payload).digest()


class SSDRegion:
    """Guard-owned, sealed memfd; duplicate only while the SSD fence is held."""

    def __init__(self, assignment: SSDAssignment) -> None:
        # Import only for this opt-in path, keeping file-G3 users independent of
        # the optional native package and requiring the live-index sizing API.
        from nixl.ssd_pooling import live_index_region_bytes

        length = live_index_region_bytes([d.data_units for d in assignment.devices])
        if length <= 0 or length % mmap.PAGESIZE:
            raise ValueError("native SSD index region size is invalid")
        fd = os.memfd_create("kvcr-ssd-index", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        try:
            os.ftruncate(fd, length)
            fcntl.fcntl(
                fd,
                getattr(fcntl, "F_ADD_SEALS", 1033),
                getattr(fcntl, "F_SEAL_SHRINK", 2) | getattr(fcntl, "F_SEAL_GROW", 4),
            )
        except BaseException:
            os.close(fd)
            raise
        self.assignment = assignment
        self.length = length
        self._fd = fd

    @property
    def fd(self) -> int:
        return self._fd

    def duplicate(self) -> int:
        if self._fd < 0:
            raise ValueError("SSD index region is closed")
        return fcntl.fcntl(self._fd, fcntl.F_DUPFD_CLOEXEC, 0)

    def descriptor(self, fd: int) -> dict[str, object]:
        return {
            "fd": fd,
            "offset": 0,
            "length": self.length,
            "group": self.assignment.group,
            "namespace": self.assignment.namespace,
            "compatibility_digest": self.assignment.compatibility_digest,
            "devices": [
                msgspec.to_builtins(d, builtin_types=(bytes,))
                for d in self.assignment.devices
            ],
        }

    def close(self) -> None:
        if self._fd >= 0:
            fd, self._fd = self._fd, -1
            os.close(fd)


class SSDLeaseError(RuntimeError):
    """An SSD grant cannot be safely issued or retired."""


class SSDLeaseBusyError(SSDLeaseError):
    """The assignment is fenced or changed while a candidate was prepared."""


class SSDNoRegionError(SSDLeaseBusyError):
    """No confirmed SSD grant exists to recover."""


class SSDLeaseManager:
    """Serialize group assignments and their independently held SSD fences.

    The caller serializes operations against Guard claimant transitions. The
    manager reaps claimant leases only after the retained pidfd signals exit.
    """

    def __init__(self) -> None:
        import threading

        self._lock = threading.Lock()
        self._closed = False
        self._virgin: set[str] = set()
        self._groups: dict[
            int, tuple[SSDRegion, object | None, str | None, int | None]
        ] = {}

    def prepare(self, group: int, assignment: SSDAssignment) -> SSDRegion | None:
        """Allocate an unpublished candidate only when no region exists."""
        with self._lock:
            if self._closed:
                raise SSDLeaseError("SSD lease manager is closed")
            entry = self._groups.get(group)
            if entry is not None and entry[2] in self._virgin and entry[3] is not None:
                poller = select.poll()
                poller.register(entry[3], select.POLLIN)
                if any(flags & select.POLLIN for _, flags in poller.poll(0)):
                    os.close(entry[3])
                    self._virgin.remove(entry[2])
                    entry[0].close()
                    del self._groups[group]
                    entry = None
            if entry is not None:
                if entry[0].assignment != assignment:
                    raise SSDLeaseError("SSD assignment does not match group")
                return None
        return SSDRegion(assignment)

    def grant(
        self,
        group: int,
        assignment: SSDAssignment,
        claimant: object,
        candidate: SSDRegion | None,
    ) -> tuple[str, int, dict[str, object], bool]:
        import uuid

        with self._lock:
            if self._closed:
                raise SSDLeaseError("SSD lease manager is closed")
            entry = self._groups.get(group)
            if entry is None:
                identities = {device.identity for device in assignment.devices}
                for existing, _, _, _ in self._groups.values():
                    if identities.intersection(
                        d.identity for d in existing.assignment.devices
                    ):
                        raise SSDLeaseError(
                            "SSD assignment conflicts with another group"
                        )
                if candidate is None or candidate.assignment != assignment:
                    raise SSDLeaseError("SSD candidate assignment mismatch")
                region = candidate
            else:
                region, owner, old_token, owner_fd = entry
                if owner_fd is not None:
                    poller = select.poll()
                    poller.register(owner_fd, select.POLLIN)
                    if any(flags & select.POLLIN for _, flags in poller.poll(0)):
                        os.close(owner_fd)
                        if old_token in self._virgin:
                            self._virgin.remove(old_token)
                            del self._groups[group]
                            region.close()
                            raise SSDLeaseError(
                                "unacknowledged SSD region retired; retry"
                            )
                        owner = None
                        self._groups[group] = (region, None, None, None)
                if region.assignment != assignment:
                    raise SSDLeaseError("SSD assignment does not match group")
                if owner is not None:
                    if owner_fd is None:
                        raise SSDLeaseBusyError("SSD assignment is already leased")
                    raise SSDLeaseError("SSD assignment is already leased")
            token = uuid.uuid4().hex
            fd = region.duplicate()
            owner_fd = None
            try:
                owner_fd = os.dup(claimant.fileno())
                descriptor = region.descriptor(fd)
                self._groups[group] = (region, claimant, token, owner_fd)
                if entry is None:
                    self._virgin.add(token)
                return token, fd, descriptor, region is candidate
            except BaseException:
                os.close(fd)
                if owner_fd is not None:
                    os.close(owner_fd)
                raise

    def grant_guard(
        self, group: int, guard: object, candidate: SSDRegion | None = None
    ) -> tuple[str, int, dict[str, object]]:
        """Reserve a retained or fresh region after the former owner dies."""
        import uuid

        with self._lock:
            if self._closed:
                raise SSDLeaseError("SSD lease manager is closed")
            entry = self._groups.get(group)
            if entry is None:
                if candidate is None:
                    raise SSDNoRegionError("SSD group has no retained region")
                identities = {
                    device.identity for device in candidate.assignment.devices
                }
                if any(
                    identities.intersection(
                        d.identity for d in existing.assignment.devices
                    )
                    for existing, _, _, _ in self._groups.values()
                ):
                    raise SSDLeaseError("SSD assignment conflicts with another group")
                region, owner, old_token, owner_fd = candidate, None, None, None
            else:
                region, owner, old_token, owner_fd = entry
                if candidate is not None:
                    raise SSDLeaseBusyError(
                        "SSD region was installed; retry without candidate"
                    )
            if owner_fd is not None:
                poller = select.poll()
                poller.register(owner_fd, select.POLLIN)
                if any(flags & select.POLLIN for _, flags in poller.poll(0)):
                    os.close(owner_fd)
                    if old_token in self._virgin:
                        self._virgin.remove(old_token)
                        del self._groups[group]
                        region.close()
                        raise SSDNoRegionError("unacknowledged SSD region retired")
                    owner = None
                    self._groups[group] = (region, None, None, None)
            if owner is not None:
                raise SSDLeaseBusyError("SSD assignment is already leased")
            token = uuid.uuid4().hex
            fd = region.duplicate()
            try:
                descriptor = region.descriptor(fd)
                self._groups[group] = (region, guard, token, None)
                return token, fd, descriptor
            except BaseException:
                os.close(fd)
                raise

    def held_by(self, group: int, claimant: object) -> bool:
        with self._lock:
            entry = self._groups.get(group)
            return entry is not None and entry[1] is claimant

    def confirm(self, group: int, claimant: object, token: str) -> None:
        with self._lock:
            entry = self._groups.get(group)
            if entry is None or entry[1] is not claimant or entry[2] != token:
                raise SSDLeaseError("stale SSD lease")
            self._virgin.discard(token)

    def cancel(self, group: int, claimant: object, token: str) -> bool:
        with self._lock:
            entry = self._groups.get(group)
            if entry is None or entry[1] is not claimant or entry[2] != token:
                raise SSDLeaseError("stale SSD lease")
            region, _, _, owner_fd = entry
            if owner_fd is not None:
                os.close(owner_fd)
            if token in self._virgin:
                self._virgin.remove(token)
                del self._groups[group]
                region.close()
                return True
            self._groups[group] = (region, None, None, None)
            return False

    def matches(self, group: int, claimant: object, token: str) -> bool:
        with self._lock:
            entry = self._groups.get(group)
            return entry is not None and entry[1] is claimant and entry[2] == token

    def release(self, group: int, claimant: object, token: str) -> None:
        """Retire a fence only after its holder has stopped all SSD access."""
        with self._lock:
            region, owner, current_token, owner_fd = self._groups[group]
            if owner is not claimant or current_token != token:
                raise SSDLeaseError("stale SSD lease")
            if owner_fd is not None:
                os.close(owner_fd)
            self._virgin.discard(token)
            self._groups[group] = (region, None, None, None)

    def invalidate(self, group: int) -> None:
        """Retire a region before a fenced disk-only writer can change media."""
        with self._lock:
            entry = self._groups.get(group)
            if entry is None:
                return
            region, owner, _, _ = entry
            if owner is not None:
                raise SSDLeaseError("cannot invalidate a leased SSD region")
            region.close()
            del self._groups[group]

    def close(self) -> None:
        with self._lock:
            for group, (region, owner, token, owner_fd) in self._groups.items():
                if owner_fd is not None:
                    poller = select.poll()
                    poller.register(owner_fd, select.POLLIN)
                    if any(flags & select.POLLIN for _, flags in poller.poll(0)):
                        os.close(owner_fd)
                        self._groups[group] = (region, None, None, None)
            if any(owner is not None for _, owner, _, _ in self._groups.values()):
                raise SSDLeaseError("cannot close a leased SSD region")
            for region, _, _, _ in self._groups.values():
                region.close()
            self._groups.clear()
            self._closed = True


def ssd_compatibility_digest(guard_digest: str) -> bytes:
    """Encode the Guard layout identifier for the native SSD descriptor."""
    try:
        raw = bytes.fromhex(guard_digest)
    except ValueError:
        raw = b""
    if len(raw) == 32:
        return raw
    return hashlib.sha256(b"kvcr-ssd-layout-v1\0" + guard_digest.encode()).digest()


def read_ssd_device(path: str) -> SSDDevice:
    """Read a provisioned device's identity and v2 geometry."""
    import stat
    import struct

    fd = os.open(
        os.path.realpath(path),
        os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK,
    )
    try:
        details = os.fstat(fd)
        if stat.S_ISREG(details.st_mode):
            identity = struct.pack(
                "<8sB7xQQ", b"G3DVID01", 1, details.st_dev, details.st_ino
            )
        elif stat.S_ISBLK(details.st_mode):
            identity = struct.pack("<8sB7xQQ", b"G3DVID01", 2, details.st_rdev, 0)
        else:
            raise ValueError("unsupported SSD device type")
        header = os.pread(fd, 4096, 0)
    finally:
        os.close(fd)
    if len(header) != 4096 or header[:8] != b"NIXLG3F2":
        raise ValueError("SSD device is not v2 media")
    capacity, unit, minimum = struct.unpack_from("<QQQ", header, 40)
    (maximum_key,) = struct.unpack_from("<I", header, 72)
    units, snapshot, offset = struct.unpack_from("<QQQ", header, 88)
    return SSDDevice(
        identity,
        header[16:32],
        capacity,
        unit,
        minimum,
        maximum_key,
        units,
        offset,
        snapshot,
    )


def verify_assignment(assignment: SSDAssignment, disks: object) -> None:
    """Check ordered opened-media identities and v2 geometry under the SSD fence.

    Native Agent independently validates v2 integrity and, for shared mode,
    validates the same fields against the region descriptor during attachment.
    """
    if not isinstance(disks, (tuple, list)) or len(disks) != len(assignment.devices):
        raise ValueError("SSD assignment does not match configured disks")
    for disk, expected in zip(disks, assignment.devices, strict=True):
        actual = read_ssd_device(disk["path"])
        if actual != expected:
            raise ValueError(
                "SSD device identity or geometry does not match assignment"
            )
