# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Optional CUDA 13 copies owned by the progress thread."""

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _CudaStream:
    device: int
    handle: Any
    fast_poll_until: float = 0.0


class _CudaCopier:
    """Lend a nonblocking stream exclusively to each outstanding batch.

    A successful stream query fences just that batch, even if submission
    raised after enqueueing work. Only idle streams can be reused.
    """

    def __init__(self, runtime: Any, driver: Any, devices: int) -> None:
        self._rt = runtime
        self._driver = driver
        self._idle: list[list[_CudaStream]] = [[] for _ in range(devices)]
        self._attrs = runtime.cudaMemcpyAttributes()
        self._attrs.srcAccessOrder = (
            runtime.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
        )

    @classmethod
    def create(cls) -> "_CudaCopier | None":
        try:
            from cuda.bindings import driver, runtime

            if runtime.CUDART_VERSION < 13000 or not hasattr(
                runtime, "cudaMemcpyBatchAsync"
            ):
                return None
            error, count = runtime.cudaGetDeviceCount()
            if error or not count:
                return None
            return cls(runtime, driver, count)
        except Exception:
            logger.debug("CUDA batch copies unavailable", exc_info=True)
            return None

    def acquire(self, device: int) -> _CudaStream | None:
        if not 0 <= device < len(self._idle):
            return None
        if self._idle[device]:
            return self._idle[device].pop()
        # Restore the exact context used by NIXL, including no context.
        # Restoring a device ordinal can initialize an unrelated GPU.
        try:
            error, previous = self._driver.cuCtxGetCurrent()
            if error or self._rt.cudaSetDevice(device)[0]:
                return None
            try:
                error, stream = self._rt.cudaStreamCreateWithFlags(
                    self._rt.cudaStreamNonBlocking
                )
            finally:
                if self._driver.cuCtxSetCurrent(previous)[0]:
                    logger.warning("Failed to restore CUDA context")
        except Exception:
            logger.debug("CUDA stream unavailable", exc_info=True)
            return None
        if error:
            return None
        return _CudaStream(device, stream)

    def submit(
        self, stream: _CudaStream, src: list[int], dst: list[int], sizes: list[int]
    ) -> None:
        (error,) = self._rt.cudaMemcpyBatchAsync(
            dst, src, sizes, len(sizes), [self._attrs], [0], 1, stream.handle
        )
        if error:
            raise RuntimeError(f"cudaMemcpyBatchAsync failed: {error}")

    def poll(self, stream: _CudaStream) -> bool:
        (error,) = self._rt.cudaStreamQuery(stream.handle)
        if error == self._rt.cudaError_t.cudaErrorNotReady:
            return False
        if error:
            raise RuntimeError(f"cudaStreamQuery failed: {error}")
        self._idle[stream.device].append(stream)
        return True

    def close(self) -> None:
        for streams in self._idle:
            while streams:
                (error,) = self._rt.cudaStreamDestroy(streams.pop().handle)
                if error:
                    logger.warning("cudaStreamDestroy failed: %s", error)
