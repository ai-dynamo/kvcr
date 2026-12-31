# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""HugeTLB-first pool placement; a plain directory stands in for a hugetlbfs mount."""

import ctypes
import errno
import mmap
import os
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest
from _kvcr_test_utils import _recovered_record

from kvcr.service import memmap, memory
from kvcr.service.memory import KVCRPoolAttachment, _KVCRPoolOwner
from kvcr.service.protocol import _PoolDescriptor
from kvcr.service.recovery_journal import (
    _recovery_frames,
    _RecoveryMirror,
    canonical_pool_terms,
    read_recovery_snapshot,
    write_recovery_snapshot,
)
from kvcr.service.server import _PoolRegistry
from kvcr.types import BlockKey

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs Linux")
_REAL_MOUNTS = memmap._hugetlbfs_mounts  # before conftest hides them
_PAGE = 2 << 20
_SIZE = _PAGE + 12345


def _allocate(base):
    return _KVCRPoolOwner.allocate(
        pool_id="huge", pool_size_bytes=_SIZE, journal_bytes=8192, pool_dir=base
    )


def _files(directory):
    return sorted(Path(directory).rglob("kvcr-*"))


def _hand_back_and_replay(pool):
    """The Guard's real snapshot writer and reader, through the pool's region."""
    pools = (_PoolDescriptor("pool0", 2048, 1024, pool._spec.journal_bytes),)
    terms = canonical_pool_terms("digest", pools, pool._spec)
    records = {BlockKey(b"a" * 32): _recovered_record(g2=[("pool0", 3)])}
    write_recovery_snapshot(pool, terms, _recovery_frames(records))
    mirror = _RecoveryMirror(("pool0",))
    for frame in read_recovery_snapshot(pool, terms):
        mirror.apply(*frame)
    assert mirror.take_records() == records


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    base, mount = tmp_path / "base", tmp_path / "hugetlbfs"
    base.mkdir()
    mount.mkdir()
    monkeypatch.setattr(memmap, "_hugetlbfs_mounts", lambda: [(mount, _PAGE)])
    monkeypatch.setattr(
        memmap,
        "hugetlb_page_size",
        lambda fd: (
            _PAGE if mount in Path(os.readlink(f"/proc/self/fd/{fd}")).parents else 0
        ),
    )
    return base, mount


def test_pool_on_hugetlbfs_is_rounded_hands_back_by_page_and_is_purged(dirs):
    base, mount = dirs
    owner, live = _allocate(base), _allocate(base)
    path = Path(owner.spec.path)
    attachment = KVCRPoolAttachment.attach(owner.spec)
    assert path.parent == mount / "kvcr" and not _files(base)
    assert owner.spec.mapping_bytes == _SIZE and path.stat().st_size == 2 * _PAGE
    _hand_back_and_replay(attachment)
    assert path.stat().st_size == 3 * _PAGE  # the region is one whole page
    attachment.release_snapshot_region()
    assert path.stat().st_size == 2 * _PAGE
    attachment.close()
    os.close(owner._file_descriptor)  # drops the flock like a crash
    registry = object.__new__(_PoolRegistry)
    registry._pool_dir = base
    try:
        registry._purge_orphaned_pools()
        assert not path.exists() and Path(live.spec.path).exists()
    finally:
        owner._file_descriptor = -1
        live.close()


@pytest.mark.parametrize("case", ["disabled", "not_a_directory", "reservation_failure"])
def test_unavailable_hugetlb_uses_pool_dir(dirs, monkeypatch, case):
    base, mount = dirs
    if case == "disabled":
        monkeypatch.setattr(memmap, "hugetlb_enabled", False)
    elif case == "not_a_directory":
        (mount / "kvcr").touch()
    else:
        original = memory._populate_pages

        def populate(fd, *args):
            if mount in Path(os.readlink(f"/proc/self/fd/{fd}")).parents:
                raise OSError(errno.ENOSPC, "no pages")  # after the file exists
            return original(fd, *args)

        monkeypatch.setattr(memory, "_populate_pages", populate)
    owner = _allocate(base)
    assert Path(owner.spec.path).parent == base.resolve() and not _files(mount)
    owner.close()


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_numa_guard_fallback_and_rollback(dirs, monkeypatch, error, caplog):
    """Guard 0 falls back to ordinary pages. Guard 1 fails during placement."""
    base, mount = dirs
    workers = []
    reserve = os.posix_fallocate

    def prefer(mode, mask, size):
        workers.append(threading.current_thread())
        assert mode == 1 and size == 1025
        if mask[0] == 1:
            raise error
        assert mask[-1] == 1 << (8 * ctypes.sizeof(ctypes.c_ulong) - 1)
        if len(workers) == 1:
            return 0
        ctypes.set_errno(errno.EPERM)
        return -1

    def populate(fd, offset, size):
        assert threading.current_thread() is workers[-1]
        if memmap.hugetlb_page_size(fd):
            raise OSError(errno.ENOSPC, "no huge pages")
        reserve(fd, offset, size)

    lib = Mock(set_mempolicy=Mock(side_effect=prefer))
    monkeypatch.setattr(ctypes, "CDLL", Mock(return_value=lib))
    monkeypatch.setattr(os, "posix_fallocate", populate)
    with pytest.raises(error):
        _PoolRegistry(base, 2, (8192,), 8192, "digest", guard_numa_nodes=(1023, 0))
    assert "inherited memory policy for this pool" in caplog.text
    assert len(workers) == (4 if error is OSError else 3)
    assert all(not t.is_alive() for t in workers)
    assert not _files(base) and not _files(mount)


def test_numa_placement_sampling_is_bounded_and_optional(monkeypatch):
    lib = Mock()
    seen = set()

    def query(out, mask, size, address, flags):
        assert flags == 3 and address not in seen
        seen.add(address)
        ctypes.cast(out, ctypes.POINTER(ctypes.c_int))[0] = len(seen) % 2
        return 0

    with mmap.mmap(-1, 1024 * 4096) as mapping:
        lib.get_mempolicy.side_effect = query
        monkeypatch.setattr(memmap, "backing_page_size", lambda fd: 4096)
        assert "32/64" in memory._sample_placement(lib, 0, mapping, 1)
        lib.get_mempolicy = Mock(return_value=-1)
        assert "unknown" in memory._sample_placement(lib, 0, mapping, 1)
        monkeypatch.setattr(memmap, "backing_page_size", lambda fd: 0)
        assert "unverified" in memory._sample_placement(lib, 0, mapping, 1)
        lib.get_mempolicy.assert_called_once()


def test_purge_skips_an_unopenable_or_symlinked_hugetlb_dir(dirs, monkeypatch):
    base, mount = dirs
    (mount / "kvcr").symlink_to(base)
    assert memmap.pool_dirs() == []
    (mount / "kvcr").unlink()
    (mount / "kvcr").mkdir()
    original = _PoolRegistry._purge_orphaned_pools_in

    def purge(self, directory):
        if directory != base:
            raise PermissionError(errno.EACCES, "no access")
        original(self, directory)

    monkeypatch.setattr(_PoolRegistry, "_purge_orphaned_pools_in", purge)
    registry = object.__new__(_PoolRegistry)
    registry._pool_dir = base
    registry._purge_orphaned_pools()  # the HugeTLB directory is skipped, not fatal


def test_real_hugetlbfs_pool(request, tmp_path, monkeypatch):
    given = request.config.getoption("--hugetlbfs-dir")
    if not given:
        pytest.skip("pass --hugetlbfs-dir to run against a real hugetlbfs mount")
    directory = Path(given).resolve()
    mounts = [m for m in _REAL_MOUNTS() if m[0] == directory.parent]
    monkeypatch.setattr(memmap, "_hugetlbfs_mounts", lambda: mounts)
    monkeypatch.setattr(memmap, "_SUBDIR", directory.name)
    owner = _allocate(tmp_path)
    assert Path(owner.spec.path).parent == directory, f"HugeTLB failed under {given}"
    attachment = KVCRPoolAttachment.attach(owner.spec)
    try:
        assert memmap.hugetlb_page_size(attachment._file_descriptor)
        attachment._require_mapping()[-4:] = b"tail"
        _hand_back_and_replay(attachment)
        attachment.release_snapshot_region()
    finally:
        attachment.close()
        owner.close()
