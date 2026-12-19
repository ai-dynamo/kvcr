# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fencing and publication tests for independently started Guard SSD Pooling."""

import os
import queue
import threading
from types import SimpleNamespace

import pytest

from kvcr import guard_ssd_pooling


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
    monkeypatch.setattr(guard_ssd_pooling, "_check_available", lambda: None)
    monkeypatch.setattr(guard_ssd_pooling, "_SsdPoolingG3", Backend)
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

    owner = guard_ssd_pooling._DeferredSsdPooling(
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
    monkeypatch.setattr(guard_ssd_pooling, "_check_available", lambda: None)
    monkeypatch.setattr(guard_ssd_pooling, "_SsdPoolingG3", Backend)
    submissions = queue.Queue()
    core = SimpleNamespace(
        pool_layouts=[("", 4096)],
        _g3=None,
        _progress=SimpleNamespace(submit=submissions.put),
    )
    fd = os.open(os.devnull, os.O_RDONLY)
    released = []
    owner = guard_ssd_pooling._DeferredSsdPooling(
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

    from kvcr.service.guard import _Guard, _Phase

    guard = _Guard.__new__(_Guard)
    guard._configured = SimpleNamespace(ssd_pooling_g3=object())
    guard._serving = False
    guard._promote = Mock()
    guard._phase_lock = threading.Lock()
    guard._pool_lease = SimpleNamespace(clear_if_current=Mock())
    guard._start_promoted_ssd_pooling = Mock()
    lease = SimpleNamespace(fileno=lambda: 123, close=Mock())
    monkeypatch.setattr(os, "dup", Mock(side_effect=OSError("no descriptors")))
    guard._promote_for(lease)
    guard._promote.assert_called_once()
    lease.close.assert_called_once()
    guard._start_promoted_ssd_pooling.assert_called_once_with(None)
    assert guard._phase is _Phase.STANDBY


def test_non_pollin_pidfd_event_never_grants_ssd(monkeypatch):
    from unittest.mock import Mock

    from kvcr.service import guard as guard_module
    from kvcr.service.guard import _Guard

    class Poller:
        def register(self, fd, flags):
            pass

        def poll(self, timeout):
            return [(0, guard_module.select.POLLNVAL)]

    monkeypatch.setattr(guard_module.select, "poll", Poller)
    guard = _Guard.__new__(_Guard)
    guard._ssd_manager = SimpleNamespace(prepare=Mock())
    guard._configured = SimpleNamespace(
        ssd_pooling_g3=object(), ssd_assignment=object(), ssd_mode="shared"
    )
    guard._core = SimpleNamespace(pool_layouts=[("", 4096)])
    fd = os.open(os.devnull, os.O_RDONLY)
    guard._start_promoted_ssd_pooling(fd)
    guard._core._deferred_ssd_pooling.thread.join(timeout=3)
    assert not guard._core._deferred_ssd_pooling.thread.is_alive()
    guard._ssd_manager.prepare.assert_not_called()


def test_thread_start_failure_retains_g2_and_closes_guard_pidfd(monkeypatch):
    from unittest.mock import Mock

    from kvcr.service.guard import _Guard

    guard = _Guard.__new__(_Guard)
    guard._ssd_manager = object()
    guard._configured = SimpleNamespace(
        ssd_pooling_g3=object(), ssd_assignment=object(), ssd_mode="shared"
    )
    guard._core = SimpleNamespace(pool_layouts=[("", 4096)])
    fd = os.open(os.devnull, os.O_RDONLY)
    monkeypatch.setattr(
        threading.Thread, "start", Mock(side_effect=RuntimeError("busy"))
    )
    guard._start_promoted_ssd_pooling(fd)
    deferred = guard._core._deferred_ssd_pooling
    assert not deferred.thread.is_alive()
    with pytest.raises(OSError):
        os.fstat(fd)
    deferred.stop()
    deferred.finish()


def test_handback_detaches_before_blocked_native_close_and_releases_after_g2():
    gate = threading.Event()
    entered = threading.Event()
    released = threading.Event()
    core = SimpleNamespace(_g3=None, _deferred_ssd_pooling=None)

    class BlockingBackend(Backend):
        def close_progress(self):
            entered.set()
            assert gate.wait(5)
            super().close_progress()

    backend = BlockingBackend()
    core._progress = SimpleNamespace(submit=lambda event: event.install(None))
    owner = guard_ssd_pooling._DeferredSsdPooling(
        core, None, None, "shared", lambda: None, lambda token: released.set()
    )
    owner.backend = backend
    owner.installed = True
    owner.token = "fence"
    core._g3 = backend
    core._deferred_ssd_pooling = owner
    g2_closed = guard_ssd_pooling.drain_for_handback(core)
    assert entered.wait(2)
    assert core._g3 is None and core._deferred_ssd_pooling is None
    assert not released.is_set()
    g2_closed.set()
    assert not released.is_set()
    gate.set()
    assert released.wait(2)
    assert backend.closed


def test_handback_failed_native_close_retains_fence_and_backend():
    attempted = threading.Event()
    core = SimpleNamespace(_g3=None, _deferred_ssd_pooling=None)
    core._progress = SimpleNamespace(submit=lambda event: event.install(None))

    class FailedBackend(Backend):
        def close_progress(self):
            attempted.set()
            raise RuntimeError("close failed")

    owner = guard_ssd_pooling._DeferredSsdPooling(
        core, None, None, "shared", None, None
    )
    owner.backend = FailedBackend()
    owner.installed = True
    owner.token = "fence"
    core._g3 = owner.backend
    core._deferred_ssd_pooling = owner
    done = guard_ssd_pooling.drain_for_handback(core)
    done.set()
    assert attempted.wait(2)
    assert owner.token == "fence"
    assert owner in guard_ssd_pooling._drains
    assert core._g3 is None


def test_handback_cancels_delayed_start_before_publication(monkeypatch):
    monkeypatch.setattr(guard_ssd_pooling, "_check_available", lambda: None)
    monkeypatch.setattr(guard_ssd_pooling, "_SsdPoolingG3", Backend)
    gate = threading.Event()
    acquiring = threading.Event()
    released = threading.Event()
    core = SimpleNamespace(pool_layouts=[("", 4096)], _g3=None)
    core._progress = SimpleNamespace(submit=lambda event: event.install(None))
    fd = os.open(os.devnull, os.O_RDONLY)

    def acquire():
        acquiring.set()
        assert gate.wait(5)
        return "fence", fd, {"fd": fd}

    owner = guard_ssd_pooling._DeferredSsdPooling(
        core, None, None, "shared", acquire, lambda token: released.set()
    )
    core._deferred_ssd_pooling = owner
    owner.start()
    assert acquiring.wait(2)
    done = guard_ssd_pooling.drain_for_handback(core)
    done.set()
    assert not released.is_set()
    gate.set()
    assert released.wait(2)
    assert core._g3 is None and owner.backend is None


def test_late_install_from_old_generation_cannot_publish_or_release_new_owner():
    released_event = threading.Event()
    released = []
    core = SimpleNamespace(_g3=None, _deferred_ssd_pooling=None)
    core._progress = SimpleNamespace(submit=lambda event: event.install(None))

    def release(token):
        released.append(token)
        released_event.set()

    old = guard_ssd_pooling._DeferredSsdPooling(
        core, None, None, "shared", None, release
    )
    old.backend = Backend()
    old.token = "old"
    core._deferred_ssd_pooling = old
    late = guard_ssd_pooling._InstallSsdPooling(old)
    done = guard_ssd_pooling.drain_for_handback(core)
    done.set()
    new_backend = Backend()
    core._g3 = new_backend
    late.install(None)
    assert core._g3 is new_backend
    # The old worker releases only its own token; the lease manager checks it.
    assert released_event.wait(2)
    assert released == ["old"]
    assert core._g3 is new_backend


def test_repeated_handbacks_close_each_grant_descriptor():
    for _ in range(8):
        released = threading.Event()
        core = SimpleNamespace(_g3=None, _deferred_ssd_pooling=None)
        core._progress = SimpleNamespace(submit=lambda event: event.install(None))
        owner = guard_ssd_pooling._DeferredSsdPooling(
            core, None, None, "shared", None, lambda token: released.set()
        )
        owner.backend = Backend()
        owner.installed = True
        owner.token = "fence"
        owner.fd = os.open(os.devnull, os.O_RDONLY)
        fd = owner.fd
        core._g3 = owner.backend
        core._deferred_ssd_pooling = owner
        done = guard_ssd_pooling.drain_for_handback(core)
        done.set()
        assert released.wait(2)
        # release precedes descriptor close by a few instructions.
        for _ in range(200):
            if owner.fd is None:
                break
            threading.Event().wait(0.01)
        assert owner.fd is None
        with pytest.raises(OSError):
            os.fstat(fd)
