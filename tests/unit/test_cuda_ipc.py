# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CUDA IPC eligibility, peer delivery and cleanup with a fake runtime."""

from unittest.mock import Mock

from _kvcr_test_utils import _fake_cuda_runtime

from kvcr.runtime import local_cuda


def test_cuda_ipc_requires_another_process_on_the_same_boot(monkeypatch):
    _fake_cuda_runtime(monkeypatch)
    monkeypatch.setenv("KVCR_CUDA_IPC", "1")
    boot = Mock(return_value="a" * 32)
    monkeypatch.setattr(local_cuda.Path, "read_text", boot)
    copier = local_cuda._CudaCopier.create(({}, {}), Mock())
    assert not copier.is_ipc_peer(local_cuda._ipc_identity())
    # A fork inherits the module's random token, a container can reuse a PID.
    monkeypatch.setattr(local_cuda.os, "getpid", lambda: 123456789)
    assert copier.is_ipc_peer(local_cuda._ipc_identity())
    boot.return_value = "b" * 32
    assert not copier.is_ipc_peer(local_cuda._ipc_identity())
    boot.side_effect = OSError()
    assert local_cuda._ipc_identity() is None
