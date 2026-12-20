# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Start a fenced Guard SSD Pooling Agent without blocking G2 progress."""

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .g3_adapters.ssd_pooling.backend import _check_available, _SsdPoolingG3

logger = logging.getLogger(__name__)

# Retain failed drains, including their Agent and descriptor, until process exit.
_drains = set()
_drains_lock = threading.Lock()


@dataclass
class _InstallSsdPooling:
    owner: "_DeferredSsdPooling"
    done: threading.Event = field(default_factory=threading.Event)

    def install(self, progress) -> None:
        try:
            with self.owner.lock:
                if self.owner.stopping:
                    return
                backend = self.owner.backend
                backend.register_staging_progress(progress)
                self.owner.core._g3 = backend
                self.owner.installed = True
                logger.info(
                    "KVCR_EVENT guard_ssd_pooling_ready monotonic_ns=%d",
                    time.monotonic_ns(),
                )
        except Exception:
            logger.exception("Guard SSD Pooling registration with KVCR failed")
        finally:
            self.done.set()


@dataclass
class _DetachSsdPooling:
    owner: "_DeferredSsdPooling"
    done: threading.Event = field(default_factory=threading.Event)

    def install(self, progress) -> None:
        core = self.owner.core
        with self.owner.lock:
            if core._g3 is self.owner.backend:
                core._g3 = None
            core._deferred_ssd_pooling = None
        self.done.set()


def drain_for_handback(core):
    """Withdraw on the progress thread; retain SSD ownership through close."""
    owner = core._deferred_ssd_pooling
    if owner is None:
        return None
    with owner.lock:
        owner.stopping = True
        owner.stop_event.set()
    event = _DetachSsdPooling(owner)
    with _drains_lock:
        _drains.add(owner)
    core._progress.submit(event)
    if not event.done.wait(10):
        raise RuntimeError("Guard SSD Pooling withdrawal timed out; SSD fence retained")
    g2_closed = threading.Event()

    def drain():
        try:
            logger.info(
                "KVCR_EVENT guard_ssd_pooling_drain_start monotonic_ns=%d",
                time.monotonic_ns(),
            )
            owner.stop(timeout=None)
            if owner.backend is not None and owner.installed:
                owner.backend.close_progress()
            logger.info(
                "KVCR_EVENT guard_ssd_pooling_closed monotonic_ns=%d",
                time.monotonic_ns(),
            )
            # close_main may inspect the old G2 progress registration.
            g2_closed.wait()
            if owner.backend is not None and owner.installed:
                owner.backend.close_main()
            owner.finish()
            logger.info(
                "KVCR_EVENT guard_ssd_pooling_released monotonic_ns=%d",
                time.monotonic_ns(),
            )
        except BaseException:
            logger.exception(
                "Guard SSD Pooling drain failed; SSD fence and resources retained"
            )
            return
        with _drains_lock:
            _drains.discard(owner)

    try:
        threading.Thread(
            target=drain, name="kvcr-guard-ssd-pooling-drain", daemon=True
        ).start()
    except RuntimeError:
        logger.exception(
            "Guard SSD Pooling drain worker could not start; SSD fence retained"
        )
    return g2_closed


class _DeferredSsdPooling:
    def __init__(
        self,
        core,
        options,
        assignment,
        mode,
        acquire: Callable,
        release: Callable,
        *,
        source_only=False,
        on_start_failure: Callable | None = None,
    ):
        self.core = core
        self.options = options
        self.assignment = assignment
        self.mode = mode
        self.acquire = acquire
        self.release = release
        self.source_only = source_only
        self.on_start_failure = on_start_failure
        self.lock = threading.Lock()
        self.stopping = False
        self.stop_event = threading.Event()
        self.installed = False
        self.backend = None
        self.token = None
        self.fd = None
        self.thread = threading.Thread(
            target=self._run, name="kvcr-guard-ssd-pooling", daemon=True
        )

    def start(self):
        try:
            self.thread.start()
        except Exception:
            logger.exception(
                "Guard SSD Pooling thread failed to start; G2 remains available"
            )
            if self.thread.ident is None and self.on_start_failure is not None:
                try:
                    self.on_start_failure()
                except Exception:
                    logger.exception("Guard SSD Pooling startup cleanup failed")

    def _run(self):
        try:
            token, fd, descriptor = self.acquire()
            self.token, self.fd = token, fd
            with self.lock:
                if self.stopping:
                    return
            logger.info(
                "KVCR_EVENT guard_ssd_pooling_granted monotonic_ns=%d",
                time.monotonic_ns(),
            )
            _check_available()
            self.backend = _SsdPoolingG3(
                self.core,
                self.options,
                self.core.pool_layouts[0][1],
                source_only=self.source_only,
                index_region=descriptor if self.mode == "shared" else None,
                assignment=self.assignment,
            )
            self.backend.initialize_progress(None)
            logger.info(
                "KVCR_EVENT guard_ssd_pooling_opened monotonic_ns=%d",
                time.monotonic_ns(),
            )
            event = _InstallSsdPooling(self)
            self.core._progress.submit(event)
            while not event.done.wait(0.05):
                with self.lock:
                    if self.stopping:
                        return
        except Exception:
            logger.exception("Guard SSD Pooling startup failed; G2 remains available")

    def stop(self, timeout=10):
        with self.lock:
            self.stopping = True
            self.stop_event.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=timeout)
        if self.thread.is_alive():
            raise RuntimeError(
                "Guard SSD Pooling startup has not stopped; SSD fence retained"
            )
        if self.backend is not None and not self.installed:
            self.backend.close_progress()

    def finish(self):
        if self.backend is not None and not self.installed:
            self.backend.close_main()
        if self.token is not None:
            self.release(self.token)
            self.token = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
