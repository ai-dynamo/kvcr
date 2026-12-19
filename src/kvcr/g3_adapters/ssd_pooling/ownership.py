# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cooperative ownership fence for selected KVCR primaries, without media writes.

Current standalone Agents do not take these locks. Keep this lifetime fence
separate from NIXL SSD Pooling's allocation/index and native registration ownership.
"""

import fcntl
import hashlib
import os
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path


class _StorageOwnership:
    def __init__(self) -> None:
        self._fds: list[int] = []
        self._paths: tuple[Path, ...] = ()
        self._inodes: set[tuple[int, int]] = set()
        self._media_paths: set[Path] = set()
        self._sidecars: set[Path] = set()

    @property
    def active(self) -> bool:
        return bool(self._fds)

    def acquire(self, disks: Sequence[Mapping[str, object]]) -> None:
        if self._fds:
            raise RuntimeError(
                "NIXL SSD Pooling G3 storage ownership is already initialized"
            )
        paths = tuple(sorted(Path(disk["path"]).resolve() for disk in disks))
        if len(set(paths)) != len(paths):
            raise ValueError(
                "NIXL SSD Pooling G3 assigned storage paths alias one another"
            )
        allow_create = {
            Path(disk["path"]).resolve(): disk.get("create", False) for disk in disks
        }
        self._paths = paths
        try:
            for path in paths:
                try:
                    details = path.stat()
                except FileNotFoundError:
                    details = None
                is_device = details is not None and stat.S_ISBLK(details.st_mode)
                if not is_device:
                    guarded = self._existing_sidecar(path)
                    if details is None and allow_create[path] and not guarded:
                        self._create_sidecar(path)
                self._lock_media(path, allow_missing=bool(allow_create[path]))
                if not is_device and path not in self._sidecars:
                    # If another primary created the media after our first
                    # sidecar lookup, join its creation fence before Agent init.
                    self._existing_sidecar(path)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _sidecar(path: Path) -> Path:
        # The parent volume is shared across containers. Hash only its filename,
        # so different mount prefixes/UIDs/temp directories use the same inode.
        name = hashlib.sha256(os.fsencode(path.name)).hexdigest()
        # Preserve the persisted prefix so older primaries share this fence.
        return path.parent / (".kvcr-nixlmosaic-" + name + ".lock")

    def _existing_sidecar(self, path: Path) -> bool:
        try:
            descriptor = os.open(
                self._sidecar(path), os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
            )
        except FileNotFoundError:
            return False
        self._lock_sidecar(descriptor, path)
        return True

    def _create_sidecar(self, path: Path) -> None:
        descriptor = os.open(
            self._sidecar(path),
            os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o666,
        )
        self._lock_sidecar(descriptor, path)

    def _lock_sidecar(self, descriptor: int, path: Path) -> None:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            os.close(descriptor)
            raise RuntimeError(
                f"NIXL SSD Pooling G3 ownership sidecar is not regular: {path}"
            )
        self._lock(descriptor, path)
        self._sidecars.add(path)

    def attach_created_media(self) -> None:
        # Existing media is locked before native construction. Newly created
        # media gains an inode lock too, protecting aliases on later startups.
        for path in self._paths:
            if path not in self._media_paths:
                self._lock_media(path, allow_missing=False)

    def _lock(self, descriptor: int, path: Path) -> None:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException as error:
            os.close(descriptor)
            if isinstance(error, BlockingIOError):
                raise RuntimeError(
                    f"NIXL SSD Pooling G3 storage is already owned: {path}"
                ) from error
            raise
        self._fds.append(descriptor)

    def _lock_media(self, path: Path, *, allow_missing: bool) -> None:
        try:
            descriptor = os.open(path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
        except FileNotFoundError:
            if allow_missing:
                return
            raise RuntimeError(
                f"NIXL SSD Pooling G3 assigned storage does not exist: {path}"
            ) from None
        details = os.fstat(descriptor)
        identity = details.st_dev, details.st_ino
        if identity in self._inodes:
            os.close(descriptor)
            raise ValueError(
                f"NIXL SSD Pooling G3 assigned storage aliases an inode: {path}"
            )
        self._lock(descriptor, path)
        self._inodes.add(identity)
        self._media_paths.add(path)

    def close(self) -> None:
        while self._fds:
            os.close(self._fds[-1])
            self._fds.pop()
        self._paths = ()
        self._inodes.clear()
        self._media_paths.clear()
        self._sidecars.clear()
