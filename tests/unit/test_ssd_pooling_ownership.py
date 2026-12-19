# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected-primary ownership protects media without changing its contents."""

import os
import subprocess
import sys

import pytest

from kvcr.g3_adapters.ssd_pooling.ownership import _StorageOwnership


def disk(path, create=False):
    return {"path": str(path), "create": create}


def test_existing_media_excludes_second_owner_without_writing(tmp_path):
    path = tmp_path / "disk"
    contents = b"existing cache format and contents"
    path.write_bytes(contents)
    first, second = _StorageOwnership(), _StorageOwnership()
    first.acquire([disk(path)])
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            second.acquire([disk(path)])
        assert not second.active
        assert path.read_bytes() == contents
    finally:
        first.close()
    second.acquire([disk(path)])
    second.close()
    assert path.read_bytes() == contents


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_media_aliases_cannot_bypass_existing_owner(tmp_path, kind):
    path = tmp_path / "disk"
    path.write_bytes(b"data")
    alias = tmp_path / "alias"
    if kind == "symlink":
        alias.symlink_to(path)
    else:
        os.link(path, alias)
    first, second = _StorageOwnership(), _StorageOwnership()
    first.acquire([disk(path)])
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            second.acquire([disk(alias)])
        assert not second.active
    finally:
        first.close()


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_alias_duplicates_in_one_configuration_unwind(tmp_path, kind):
    path = tmp_path / "disk"
    path.write_bytes(b"data")
    alias = tmp_path / "alias"
    if kind == "symlink":
        alias.symlink_to(path)
    else:
        os.link(path, alias)
    owner = _StorageOwnership()
    with pytest.raises(ValueError, match="alias"):
        owner.acquire([disk(path), disk(alias)])
    assert not owner.active
    owner.acquire([disk(path)])
    owner.close()


def test_missing_create_file_is_not_precreated_and_gets_inode_fence(tmp_path):
    path, alias = tmp_path / "new", tmp_path / "alias"
    owner = _StorageOwnership()
    owner.acquire([disk(path, create=True)])
    assert not path.exists()
    path.write_bytes(b"native-created contents")
    owner.attach_created_media()
    os.link(path, alias)
    competitor = _StorageOwnership()
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            competitor.acquire([disk(alias)])
    finally:
        owner.close()
    assert path.read_bytes() == b"native-created contents"


def test_later_acquisition_failure_releases_all_earlier_locks(tmp_path):
    first, absent = tmp_path / "a-existing", tmp_path / "z-absent"
    first.write_bytes(b"original")
    owner = _StorageOwnership()
    with pytest.raises(RuntimeError, match="does not exist"):
        owner.acquire([disk(absent), disk(first)])
    assert not owner.active and not absent.exists()
    owner.acquire([disk(first)])
    owner.close()


def test_failed_lock_cleanup_remains_owned_for_retry(tmp_path, monkeypatch):
    path = tmp_path / "file"
    path.write_bytes(b"original")
    owner = _StorageOwnership()
    owner.acquire([disk(path)])
    close = os.close
    descriptor = owner._fds[-1]

    def failed_close(fd):
        if fd == descriptor:
            raise OSError("injected descriptor retirement failure")
        return close(fd)

    monkeypatch.setattr(os, "close", failed_close)
    with pytest.raises(OSError, match="retirement failure"):
        owner.close()
    assert owner.active
    monkeypatch.setattr(os, "close", close)
    owner.close()
    owner.close()
    assert not owner.active


def test_new_media_creation_fence_does_not_depend_on_process_tmpdir(tmp_path):
    path = tmp_path / "media"
    owner = _StorageOwnership()
    owner.acquire([disk(path, create=True)])
    separate_tmp = tmp_path / "other-tmp"
    separate_tmp.mkdir()
    script = """
from kvcr.g3_adapters.ssd_pooling.ownership import _StorageOwnership
import sys
owner = _StorageOwnership()
try:
    owner.acquire([{"path": sys.argv[1], "create": True}])
except RuntimeError as error:
    assert "already owned" in str(error)
    sys.exit(0)
raise AssertionError("separate temp namespace bypassed the creation fence")
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", script, str(path)],
            env={**os.environ, "TMPDIR": str(separate_tmp)},
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        owner.close()
    assert not path.exists()


def test_parent_alias_joins_new_media_creation_sidecar(tmp_path):
    parent = tmp_path / "shared"
    parent.mkdir()
    alias = tmp_path / "mounted"
    alias.symlink_to(parent, target_is_directory=True)
    owner = _StorageOwnership()
    owner.acquire([disk(parent / "new", create=True)])
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            _StorageOwnership().acquire([disk(alias / "new", create=True)])
    finally:
        owner.close()


def test_existing_media_joins_creator_before_inode_attachment(tmp_path):
    path = tmp_path / "new"
    creator = _StorageOwnership()
    creator.acquire([disk(path, create=True)])
    # Native constructor has created the file but not yet returned to KVCR.
    path.write_bytes(b"native initialization still in progress")
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            _StorageOwnership().acquire([disk(path)])
        creator.attach_created_media()
    finally:
        creator.close()


def test_existing_media_does_not_require_writable_parent(tmp_path):
    parent = tmp_path / "read-only-parent"
    parent.mkdir()
    path = parent / "existing"
    path.write_bytes(b"unchanged")
    parent.chmod(0o500)
    owner = _StorageOwnership()
    try:
        owner.acquire([disk(path)])
        assert path.read_bytes() == b"unchanged"
    finally:
        owner.close()
        parent.chmod(0o700)
