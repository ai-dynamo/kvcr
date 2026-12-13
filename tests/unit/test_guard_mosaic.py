# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fencing and publication tests for independently started Guard Mosaic."""

import os
import queue
import threading
from types import SimpleNamespace

import pytest

from kvcr import guard_mosaic


class Backend:
    def __init__(self, *args, **kwargs):
        self.closed = False
        self.fail_close = False
        self.registered = False

    def initialize_progress(self, progress):
        pass

    def register_staging_progress(self, progress):
        self.registered = True

    def close_progress(self):
        if self.fail_close:
            raise RuntimeError("close failed")
        self.closed = True

    def close_main(self):
        assert self.closed

    def is_quiescent(self):
        return self.closed


def test_delayed_grant_publishes_only_on_progress_and_releases_after_close(monkeypatch):
    monkeypatch.setattr(guard_mosaic, "_check_available", lambda: None)
    monkeypatch.setattr(guard_mosaic, "_NixlMosaicG3", Backend)
    submissions = queue.Queue()
    core = SimpleNamespace(
        pool_layouts=[("", 4096)],
        _g3=None,
        _progress=SimpleNamespace(submit=submissions.put),
    )
    gate = threading.Event()
    fd = os.open(os.devnull, os.O_RDONLY)
    released = []

    def acquire():
        gate.wait()
        return "fence", fd, {"fd": fd}

    owner = guard_mosaic._DeferredMosaic(
        core, object(), object(), "shared", acquire, released.append
    )
    owner.start()
    assert core._g3 is None and released == []
    gate.set()
    item = submissions.get(timeout=3)
    assert core._g3 is None
    item.install(object())
    owner.thread.join(timeout=3)
    assert core._g3 is owner.backend and core._g3.registered
    owner.stop()
    assert released == []
    owner.backend.close_progress()
    owner.finish()
    assert released == ["fence"]


def test_failed_unpublished_agent_close_keeps_fence(monkeypatch):
    monkeypatch.setattr(guard_mosaic, "_check_available", lambda: None)
    monkeypatch.setattr(guard_mosaic, "_NixlMosaicG3", Backend)
    submissions = queue.Queue()
    core = SimpleNamespace(
        pool_layouts=[("", 4096)],
        _g3=None,
        _progress=SimpleNamespace(submit=submissions.put),
    )
    fd = os.open(os.devnull, os.O_RDONLY)
    released = []
    owner = guard_mosaic._DeferredMosaic(
        core,
        object(),
        object(),
        "disk",
        lambda: ("fence", fd, {"fd": fd}),
        released.append,
    )
    owner.start()
    item = submissions.get(timeout=3)
    owner.backend.fail_close = True
    with pytest.raises(RuntimeError, match="close failed"):
        owner.stop()
    item.install(object())
    assert core._g3 is None and released == []
    owner.backend.fail_close = False
    owner.stop()
    owner.finish()
    assert released == ["fence"]


def test_pidfd_dup_failure_does_not_block_g2_promotion(monkeypatch):
    from unittest.mock import Mock

    from kvcr.guard import _Guard, _Phase

    guard = _Guard.__new__(_Guard)
    guard._configured = SimpleNamespace(mosaic_g3=object())
    guard._serving = False
    guard._promote = Mock()
    guard._phase_lock = threading.Lock()
    guard._pool_lease = SimpleNamespace(clear_if_current=Mock())
    guard._start_promoted_mosaic = Mock()
    lease = SimpleNamespace(fileno=lambda: 123, close=Mock())
    monkeypatch.setattr(os, "dup", Mock(side_effect=OSError("no descriptors")))
    guard._promote_for(lease)
    guard._promote.assert_called_once()
    lease.close.assert_called_once()
    guard._start_promoted_mosaic.assert_called_once_with(None)
    assert guard._phase is _Phase.STANDBY


def test_non_pollin_pidfd_event_never_grants_ssd(monkeypatch):
    from unittest.mock import Mock

    from kvcr import guard as guard_module
    from kvcr.guard import _Guard

    class Poller:
        def register(self, fd, flags):
            pass

        def poll(self, timeout):
            return [(0, guard_module.select.POLLNVAL)]

    monkeypatch.setattr(guard_module.select, "poll", Poller)
    guard = _Guard.__new__(_Guard)
    guard._ssd_manager = SimpleNamespace(prepare=Mock())
    guard._configured = SimpleNamespace(
        mosaic_g3=object(), ssd_assignment=object(), ssd_mode="shared"
    )
    guard._core = SimpleNamespace(pool_layouts=[("", 4096)])
    fd = os.open(os.devnull, os.O_RDONLY)
    guard._start_promoted_mosaic(fd)
    guard._core._deferred_mosaic.thread.join(timeout=3)
    assert not guard._core._deferred_mosaic.thread.is_alive()
    guard._ssd_manager.prepare.assert_not_called()


def test_thread_start_failure_retains_g2_and_closes_guard_pidfd(monkeypatch):
    from unittest.mock import Mock

    from kvcr.guard import _Guard

    guard = _Guard.__new__(_Guard)
    guard._ssd_manager = object()
    guard._configured = SimpleNamespace(
        mosaic_g3=object(), ssd_assignment=object(), ssd_mode="shared"
    )
    guard._core = SimpleNamespace(pool_layouts=[("", 4096)])
    fd = os.open(os.devnull, os.O_RDONLY)
    monkeypatch.setattr(
        threading.Thread, "start", Mock(side_effect=RuntimeError("busy"))
    )
    guard._start_promoted_mosaic(fd)
    deferred = guard._core._deferred_mosaic
    assert not deferred.thread.is_alive()
    with pytest.raises(OSError):
        os.fstat(fd)
    deferred.stop()
    deferred.finish()
