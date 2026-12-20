# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import fcntl
import os
import sys
from types import ModuleType

import msgspec
import pytest

from kvcr.guard_ssd import SSDAssignment, SSDDevice, SSDRegion, read_ssd_device


def device(identity: bytes) -> SSDDevice:
    return SSDDevice(identity * 32, b"i" * 16, 65536, 4096, 4096, 32, 7, 4096, 4096)


def assignment(*devices: SSDDevice) -> SSDAssignment:
    return SSDAssignment(b"group", b"namespace", b"d" * 32, devices)


def grant(manager, group, media, claimant):
    candidate = manager.prepare(group, media)
    try:
        token, fd, descriptor, consumed = manager.grant(
            group, media, claimant, candidate
        )
        if consumed:
            candidate = None
        return token, fd, descriptor
    finally:
        if candidate is not None:
            candidate.close()


def test_assignment_order_is_part_of_digest_and_duplicate_identity_is_rejected():
    first, second = device(b"a"), device(b"b")
    assert assignment(first, second).digest() != assignment(second, first).digest()
    with pytest.raises(ValueError, match="duplicate"):
        assignment(first, first)
    with pytest.raises(msgspec.ValidationError):
        msgspec.convert(
            {
                "group": b"g",
                "namespace": b"n",
                "compatibility_digest": b"x" * 32,
                "devices": [],
            },
            type=SSDAssignment,
        )


def test_provisioned_media_reader_rejects_fifo(tmp_path, monkeypatch):
    path = tmp_path / "not-a-disk"
    os.mkfifo(path)
    open_path = os.open

    def open_nonblocking(path, flags):
        assert flags & os.O_NONBLOCK
        return open_path(path, flags)

    monkeypatch.setattr("kvcr.guard_ssd.os.open", open_nonblocking)
    with pytest.raises(ValueError, match="unsupported SSD device type"):
        read_ssd_device(str(path))


def test_sealed_regions_are_isolated_and_duplicates_survive_owner_close(monkeypatch):
    native = ModuleType("nixl.ssd_pooling")
    calls = []

    def size(units):
        calls.append(units)
        return 4096 * sum(units)

    native.live_index_region_bytes = size
    nixl = ModuleType("nixl")
    nixl.ssd_pooling = native
    monkeypatch.setitem(sys.modules, "nixl", nixl)
    monkeypatch.setitem(sys.modules, "nixl.ssd_pooling", native)
    one, two = SSDRegion(assignment(device(b"a"))), SSDRegion(assignment(device(b"b")))
    fd1, fd2 = one.duplicate(), two.duplicate()
    try:
        assert calls == [[7], [7]]
        assert os.fstat(fd1).st_ino != os.fstat(fd2).st_ino
        assert fcntl.fcntl(fd1, getattr(fcntl, "F_GET_SEALS", 1034)) & 6 == 6
        assert one.descriptor(fd1)["length"] == os.fstat(fd1).st_size
        one.close()
        assert os.fstat(fd1).st_size == 7 * 4096
    finally:
        one.close()
        two.close()
        os.close(fd1)
        os.close(fd2)


def test_fence_prevents_overlapping_owners_and_stale_release(monkeypatch):
    from kvcr.guard_ssd import SSDLeaseError, SSDLeaseManager

    native = ModuleType("nixl.ssd_pooling")
    native.live_index_region_bytes = lambda units: 4096 * sum(units)
    nixl = ModuleType("nixl")
    nixl.ssd_pooling = native
    monkeypatch.setitem(sys.modules, "nixl", nixl)
    monkeypatch.setitem(sys.modules, "nixl.ssd_pooling", native)
    manager = SSDLeaseManager()

    class Claimant:
        def __init__(self):
            self.pidfd = os.pidfd_open(os.getpid())

        def fileno(self):
            return self.pidfd

    first, replacement = Claimant(), Claimant()
    a = assignment(device(b"a"))
    token, fd, _ = grant(manager, 0, a, first)
    os.close(fd)
    with pytest.raises(SSDLeaseError, match="already leased"):
        grant(manager, 0, a, replacement)
    with pytest.raises(SSDLeaseError, match="conflicts"):
        grant(manager, 1, a, replacement)
    with pytest.raises(SSDLeaseError, match="stale"):
        manager.release(0, replacement, token)
    manager.release(0, first, token)
    next_token, fd, _ = grant(manager, 0, a, replacement)
    os.close(fd)
    with pytest.raises(SSDLeaseError, match="stale"):
        manager.release(0, first, token)
    with pytest.raises(SSDLeaseError, match="leased"):
        manager.close()
    manager.release(0, replacement, next_token)
    manager.close()
    os.close(first.pidfd)
    os.close(replacement.pidfd)


def test_guard_fence_blocks_replacement_until_close(monkeypatch):
    from kvcr.guard_ssd import SSDLeaseError, SSDLeaseManager

    native = ModuleType("nixl.ssd_pooling")
    native.live_index_region_bytes = lambda units: 4096 * sum(units)
    nixl = ModuleType("nixl")
    nixl.ssd_pooling = native
    monkeypatch.setitem(sys.modules, "nixl", nixl)
    monkeypatch.setitem(sys.modules, "nixl.ssd_pooling", native)

    class Claimant:
        def __init__(self):
            self.read_fd, self.write_fd = os.pipe()

        def fileno(self):
            return self.read_fd

    primary, replacement = Claimant(), Claimant()
    guard = object()
    manager = SSDLeaseManager()
    media = assignment(device(b"a"))
    primary_token, fd, _ = grant(manager, 0, media, primary)
    os.close(fd)
    with pytest.raises(SSDLeaseError, match="already leased"):
        manager.grant_guard(0, guard)
    print("timeline: primary owns SSD; replacement blocked; primary death observed")
    manager.confirm(0, primary, primary_token)
    os.write(primary.write_fd, b"x")
    guard_token, fd, _ = manager.grant_guard(0, guard)
    os.close(fd)
    with pytest.raises(SSDLeaseError, match="already leased"):
        grant(manager, 0, media, replacement)
    with pytest.raises(SSDLeaseError, match="stale"):
        manager.release(0, primary, primary_token)
    print("timeline: Guard owns SSD; replacement blocked until Guard close")
    manager.release(0, guard, guard_token)
    replacement_token, fd, _ = grant(manager, 0, media, replacement)
    os.close(fd)
    with pytest.raises(SSDLeaseError, match="stale"):
        manager.release(0, guard, guard_token)
    print("timeline: replacement owns SSD; stale Guard release refused")
    manager.release(0, replacement, replacement_token)
    manager.close()
    for claimant in (primary, replacement):
        os.close(claimant.read_fd)
        os.close(claimant.write_fd)


def test_guard_fresh_region_holds_fence_and_rejects_overlapping_group(monkeypatch):
    from kvcr.guard_ssd import SSDLeaseBusyError, SSDLeaseError, SSDLeaseManager

    native = ModuleType("nixl.ssd_pooling")
    native.live_index_region_bytes = lambda units: 4096 * sum(units)
    nixl = ModuleType("nixl")
    nixl.ssd_pooling = native
    monkeypatch.setitem(sys.modules, "nixl", nixl)
    monkeypatch.setitem(sys.modules, "nixl.ssd_pooling", native)
    manager = SSDLeaseManager()
    media = assignment(device(b"a"))
    guard = object()
    candidate = manager.prepare(0, media)
    token, fd, _ = manager.grant_guard(0, guard, candidate)
    os.close(fd)
    other = manager.prepare(1, media)
    try:
        with pytest.raises(SSDLeaseError, match="conflicts") as error:
            manager.grant_guard(1, object(), other)
        assert not isinstance(error.value, SSDLeaseBusyError)
    finally:
        other.close()
    with pytest.raises(SSDLeaseError, match="already leased"):
        manager.grant_guard(0, object())
    manager.release(0, guard, token)
    manager.close()
