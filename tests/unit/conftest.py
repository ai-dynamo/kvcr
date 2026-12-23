# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging

import pytest
from _kvcr_test_utils import _OPEN_KVCRS, _mem_descriptor

from kvcr.service import memmap
from kvcr.types import MemoryRefBatch


def pytest_addoption(parser):
    parser.addoption(
        "--hugetlbfs-dir",
        help="directory directly under a hugetlbfs mount, for the real-hugetlbfs test",
    )


@pytest.fixture(autouse=True)
def _close_open_kvcrs():
    yield
    while _OPEN_KVCRS:
        _OPEN_KVCRS.pop().close()


@pytest.fixture(autouse=True)
def _no_hugetlb(monkeypatch):
    monkeypatch.setattr(memmap, "_hugetlbfs_mounts", lambda: [])


@pytest.fixture(params=["mapping", "batch"])
def make_blocks(request):
    def make(keys, labels, indices):
        if request.param == "batch":
            return MemoryRefBatch(
                end_point_name="target",
                keys=keys,
                labels=labels,
                element_indices=indices,
            )
        return {
            key: [_mem_descriptor(int(index), label) for label in labels]
            for key, index in zip(keys, indices, strict=True)
        }

    return make


@pytest.fixture()
def kvcr_caplog(caplog):
    kvcr_logger = logging.getLogger("kvcr.runtime.core")
    kvcr_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=kvcr_logger.name):
            yield caplog
    finally:
        kvcr_logger.removeHandler(caplog.handler)
