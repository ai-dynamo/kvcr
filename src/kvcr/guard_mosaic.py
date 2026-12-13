# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Start a fenced Guard Mosaic Agent without blocking G2 progress."""

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .g3_adapters.nixlmosaic.backend import _check_available, _NixlMosaicG3

logger = logging.getLogger(__name__)


@dataclass
class _InstallMosaic:
    owner: "_DeferredMosaic"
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
                    "KVCR_EVENT guard_mosaic_ready monotonic_ns=%d", time.monotonic_ns()
                )
        except Exception:
            logger.exception("Guard Mosaic registration with KVCR failed")
        finally:
            self.done.set()


class _DeferredMosaic:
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
        self.installed = False
        self.backend = None
        self.token = None
        self.fd = None
        self.thread = threading.Thread(
            target=self._run, name="kvcr-guard-mosaic", daemon=True
        )

    def start(self):
        try:
            self.thread.start()
        except Exception:
            logger.exception(
                "Guard Mosaic thread failed to start; G2 remains available"
            )
            if self.thread.ident is None and self.on_start_failure is not None:
                try:
                    self.on_start_failure()
                except Exception:
                    logger.exception("Guard Mosaic startup cleanup failed")

    def _run(self):
        try:
            token, fd, descriptor = self.acquire()
            self.token, self.fd = token, fd
            with self.lock:
                if self.stopping:
                    return
            logger.info(
                "KVCR_EVENT guard_mosaic_granted monotonic_ns=%d", time.monotonic_ns()
            )
            _check_available()
            self.backend = _NixlMosaicG3(
                self.core,
                self.options,
                self.core.pool_layouts[0][1],
                source_only=self.source_only,
                index_region=descriptor if self.mode == "shared" else None,
                assignment=self.assignment,
            )
            self.backend.initialize_progress(None)
            logger.info(
                "KVCR_EVENT guard_mosaic_opened monotonic_ns=%d", time.monotonic_ns()
            )
            event = _InstallMosaic(self)
            self.core._progress.submit(event)
            while not event.done.wait(0.05):
                with self.lock:
                    if self.stopping:
                        return
        except Exception:
            logger.exception("Guard Mosaic startup failed; G2 remains available")

    def stop(self):
        with self.lock:
            self.stopping = True
        if self.thread.ident is not None:
            self.thread.join(timeout=10)
        if self.thread.is_alive():
            raise RuntimeError(
                "Guard Mosaic startup has not stopped; SSD fence retained"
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
