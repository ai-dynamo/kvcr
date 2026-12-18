# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unit tests for uniform bulk local deposit_uniform / deliver_uniform fast path."""

import ctypes
import time

import numpy as np
import pytest

from kvcr.api import MemoryRef
from kvcr.config import RegionDescriptor
from kvcr.types import OpEntryStatus
from _kvcr_test_utils import FakeNixlAgent, _new_local_kvcr


class _MemmoveCopier:
    """Mock _LocalCudaBatchCopier that actually executes memmove on resolved addresses."""

    device_count = 1

    def __init__(self) -> None:
        self.submissions: list[tuple[int, bool, int, int]] = []
        self.fail_next = False

    def submit(
        self,
        device_id: int,
        *,
        is_h2d: bool,
        dsts: np.ndarray,
        srcs: np.ndarray,
        sizes: np.ndarray,
    ) -> int:
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("injected submit failure")
        assert len(dsts) == len(srcs) == len(sizes)
        total_bytes = int(sizes.sum())
        self.submissions.append((device_id, is_h2d, len(sizes), total_bytes))
        for dst, src, sz in zip(dsts.tolist(), srcs.tolist(), sizes.tolist()):
            ctypes.memmove(dst, src, sz)
        return len(self.submissions)

    def query_event(self, device_id: int, event: int) -> int:
        return 0

    def release_event(self, device_id: int, event: int) -> None:
        pass

    def error_string(self, rc: int) -> str:
        return f"err {rc}"

    def close(self) -> None:
        pass


def _wait_op(kvcr, handle, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for h, res in kvcr.poll_completed():
            if h == handle:
                return res
        time.sleep(0.0005)
    raise AssertionError(f"timed out waiting for op {handle}")


def _make_uniform_env(
    n_blocks: int = 8,
    n_layers: int = 8,
    slot_size: int = 16,
    dram_slots: int | None = None,
    *,
    with_copier: bool = True,
):
    if dram_slots is None:
        dram_slots = n_blocks * n_layers + 16
    buf_fw = (ctypes.c_char * (n_blocks * slot_size * n_layers))()
    buf_dram = (ctypes.c_char * (dram_slots * slot_size))()
    regions = [
        RegionDescriptor(
            mem_type="VRAM",
            device_Id=0,
            addr=ctypes.addressof(buf_fw) + i * (n_blocks * slot_size),
            stride=slot_size,
            count=n_blocks,
            size=slot_size,
            label=f":L{i}",
        )
        for i in range(n_layers)
    ]
    agent = FakeNixlAgent("target")
    agent.state = "DONE"
    kvcr = _new_local_kvcr(
        agent,
        buf_dram,
        slot_count=dram_slots,
        framework_regions=regions,
    )
    copier = None
    if with_copier:
        copier = _MemmoveCopier()
        kvcr._core._progress._local_cuda_copier = copier
    labels = tuple(f":L{i}" for i in range(n_layers))
    return kvcr, buf_fw, buf_dram, labels, copier


def test_uniform_deposit_and_deliver_roundtrip_copies_exact_bytes():
    n_blocks, n_layers, slot_size = 8, 8, 16
    kvcr, buf_fw, _buf_dram, labels, copier = _make_uniform_env(
        n_blocks, n_layers, slot_size, with_copier=True
    )
    assert copier is not None
    keys = tuple(f"blk-{i}".encode() for i in range(4))
    src_elems = np.array([0, 2, 4, 6], dtype=np.int64)
    dst_elems = np.array([1, 3, 5, 7], dtype=np.int64)

    # Populate distinct byte patterns into each (layer, src_elem) slot.
    raw = ctypes.cast(buf_fw, ctypes.POINTER(ctypes.c_ubyte))
    for layer in range(n_layers):
        for elem in src_elems.tolist():
            base = (layer * n_blocks + elem) * slot_size
            pattern = bytes([(layer * 17 + elem * 31 + b) & 0xFF for b in range(slot_size)])
            for b in range(slot_size):
                raw[base + b] = pattern[b]

    # Deposit all 8 layers uniformly (D2H: is_h2d=False).
    h_dep = kvcr.deposit_uniform(keys, labels, src_elems)
    res_dep = _wait_op(kvcr, h_dep)
    assert set(res_dep) == set(keys)
    assert all(r.success for r in res_dep.values())
    assert len(copier.submissions) == 1
    assert copier.submissions[0][1] is False  # D2H

    # Deliver contiguous 4-layer groups (H2D: is_h2d=True) to dst_elems.
    for grp in (labels[:4], labels[4:]):
        h_del = kvcr.deliver_uniform(keys, grp, dst_elems)
        res_del = _wait_op(kvcr, h_del)
        assert set(res_del) == set(keys)
        assert all(r.success for r in res_del.values())
    assert len(copier.submissions) == 3
    assert copier.submissions[1][1] is True  # H2D
    assert copier.submissions[2][1] is True  # H2D

    # Verify exact bytes landed in every destination (layer, dst_elem) slot.
    for layer in range(n_layers):
        for src_e, dst_e in zip(src_elems.tolist(), dst_elems.tolist()):
            src_base = (layer * n_blocks + src_e) * slot_size
            dst_base = (layer * n_blocks + dst_e) * slot_size
            expected = bytes(raw[src_base : src_base + slot_size])
            actual = bytes(raw[dst_base : dst_base + slot_size])
            assert actual == expected, f"mismatch at layer={layer} src={src_e} dst={dst_e}"

    # Also test non-contiguous layer order (tuple indices path).
    non_contig = (labels[6], labels[1], labels[4])
    # Clear dst slots first for those layers.
    for lyr_idx in (6, 1, 4):
        for dst_e in dst_elems.tolist():
            dst_base = (lyr_idx * n_blocks + dst_e) * slot_size
            for b in range(slot_size):
                raw[dst_base + b] = 0
    h_nc = kvcr.deliver_uniform(keys, non_contig, dst_elems)
    res_nc = _wait_op(kvcr, h_nc)
    assert all(r.success for r in res_nc.values())
    for lyr_idx in (6, 1, 4):
        for src_e, dst_e in zip(src_elems.tolist(), dst_elems.tolist()):
            src_base = (lyr_idx * n_blocks + src_e) * slot_size
            dst_base = (lyr_idx * n_blocks + dst_e) * slot_size
            assert bytes(raw[dst_base : dst_base + slot_size]) == bytes(
                raw[src_base : src_base + slot_size]
            )


def test_uniform_fallback_without_cuda_copier():
    kvcr, _buf_fw, _buf_dram, labels, copier = _make_uniform_env(with_copier=False)
    assert copier is None
    keys = (b"k0", b"k1", b"k2")
    elems = np.array([0, 1, 2], dtype=np.int64)

    h_dep = kvcr.deposit_uniform(keys, labels, elems)
    assert all(r.success for r in _wait_op(kvcr, h_dep).values())

    h_del = kvcr.deliver_uniform(keys, labels[:4], elems)
    assert all(r.success for r in _wait_op(kvcr, h_del).values())


def test_uniform_mixed_local_and_missing_keys_and_no_evict():
    kvcr, _buf_fw, _buf_dram, labels, _copier = _make_uniform_env(with_copier=True)
    h_dep = kvcr.deposit_uniform(
        (b"present-0", b"present-1"),
        labels,
        np.array([0, 1], dtype=np.int64),
        no_evict=True,
    )
    dep_res = _wait_op(kvcr, h_dep)
    assert all(r.success and r.release_handle is not None for r in dep_res.values())
    handles = [r.release_handle for r in dep_res.values()]

    h_del = kvcr.deliver_uniform(
        (b"present-0", b"missing-x", b"present-1"),
        labels[:4],
        np.array([2, 3, 4], dtype=np.int64),
    )
    del_res = _wait_op(kvcr, h_del)
    assert del_res[b"present-0"].success is True
    assert del_res[b"present-1"].success is True
    assert del_res[b"missing-x"].success is False
    kvcr.release(handles)


def test_uniform_eviction_and_duplicate_keys_and_empty():
    # Capacity for exactly 2 blocks (2 * 8 = 16 slots); depositing 3rd evicts 1st.
    kvcr, _buf_fw, _buf_dram, labels, _copier = _make_uniform_env(
        n_blocks=4, n_layers=8, slot_size=16, dram_slots=16, with_copier=True
    )
    h0 = kvcr.deposit_uniform((b"a", b"b"), labels, np.array([0, 1], dtype=np.int64))
    assert all(r.success for r in _wait_op(kvcr, h0).values())

    h1 = kvcr.deposit_uniform((b"c",), labels, np.array([2], dtype=np.int64))
    assert _wait_op(kvcr, h1)[b"c"].success is True

    # Empty batch completes cleanly with {}.
    h_empty = kvcr.deliver_uniform((), labels[:4], np.array([], dtype=np.int64))
    assert _wait_op(kvcr, h_empty) == {}
    h_empty_dep = kvcr.deposit_uniform((), labels, np.array([], dtype=np.int64))
    assert _wait_op(kvcr, h_empty_dep) == {}

    # Duplicate keys fall back cleanly to dict semantics.
    h_dup = kvcr.deliver_uniform(
        (b"c", b"c"), labels[:4], np.array([0, 1], dtype=np.int64)
    )
    res_dup = _wait_op(kvcr, h_dup)
    assert res_dup == {b"c": res_dup[b"c"]}
    assert res_dup[b"c"].success is True


def test_uniform_validation_errors():
    kvcr, _buf_fw, _buf_dram, labels, _copier = _make_uniform_env(
        n_blocks=4, n_layers=4, slot_size=16, with_copier=True
    )
    with pytest.raises(ValueError, match="length"):
        kvcr.deliver_uniform((b"k0", b"k1"), labels, np.array([0], dtype=np.int64))
    with pytest.raises(ValueError, match="outside its region"):
        kvcr.deliver_uniform((b"k0",), labels, np.array([4], dtype=np.int64))
    with pytest.raises(ValueError, match="outside its region"):
        kvcr.deliver_uniform((b"k0",), labels, np.array([-1], dtype=np.int64))
    with pytest.raises(ValueError, match="integer"):
        kvcr.deliver_uniform((b"k0",), labels, np.array([0.5], dtype=np.float64))
    with pytest.raises(ValueError, match="owning agent"):
        kvcr.deliver_uniform(
            (b"k0",), labels, np.array([0], dtype=np.int64), end_point_name="other"
        )
    with pytest.raises(ValueError, match="unknown framework region"):
        kvcr.deliver_uniform((b"k0",), (":NOPE",), np.array([0], dtype=np.int64))
    with pytest.raises(ValueError, match="at least one"):
        kvcr.deliver_uniform((b"k0",), (), np.array([0], dtype=np.int64))
    with pytest.raises(ValueError, match="belong to the local key layout"):
        kvcr.deposit_uniform(
            (b"k0",),
            labels,
            np.array([0], dtype=np.int64),
            expected_layout=[labels[0]],
        )


def test_uniform_deposit_existing_residency_and_partial_layout():
    kvcr, _buf_fw, _buf_dram, labels, _copier = _make_uniform_env(
        n_blocks=4, n_layers=4, slot_size=16, with_copier=True
    )
    # Deposit first half with expected_layout = all 4 labels, then deposit second half.
    h1 = kvcr.deposit_uniform(
        (b"p0",),
        labels[:2],
        np.array([0], dtype=np.int64),
        expected_layout=list(labels),
    )
    assert _wait_op(kvcr, h1)[b"p0"].success is True

    h2 = kvcr.deposit_uniform(
        (b"p0",),
        labels[2:],
        np.array([0], dtype=np.int64),
        expected_layout=list(labels),
    )
    assert _wait_op(kvcr, h2)[b"p0"].success is True

    # Re-depositing already-complete key succeeds cleanly.
    h3 = kvcr.deposit_uniform((b"p0",), labels, np.array([0], dtype=np.int64))
    assert _wait_op(kvcr, h3)[b"p0"].status is OpEntryStatus.SUCCESS

    # Deliver full 4 layers uniformly.
    h_del = kvcr.deliver_uniform((b"p0",), labels, np.array([1], dtype=np.int64))
    assert _wait_op(kvcr, h_del)[b"p0"].success is True
