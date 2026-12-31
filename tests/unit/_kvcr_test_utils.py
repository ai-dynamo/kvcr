# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared fakes and builders for KVCR integration-style unit tests."""

import ctypes
import random
import socket
import sys
import time
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import msgspec

from kvcr import KVCR, KVCRBindings
from kvcr.backends.local_disk import _G3Residency
from kvcr.backends.local_dram_pools import _LocalDramResidency, _LocalDramState
from kvcr.config import (
    G3Options,
    KVCRBackendConfigs,
    KVCRConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
)
from kvcr.hints.hint_types import KvHintsEnvelope as _HintEnvelope
from kvcr.hints.hint_types import _HintAction
from kvcr.hints.results import HintResult
from kvcr.policy import FIFOPolicy
from kvcr.runtime import progress as kvcr_progress
from kvcr.runtime.core import _BlockRecord
from kvcr.types import (
    BlockKey,
    MemoryRef,
    OpEntryResult,
    OpEntryStatus,
    PinHandle,
    PinRequestId,
    RegionDescriptor,
)

_OPEN_KVCRS: list[KVCR] = []


_HANDED_OUT: set[int] = set()


def _router_hint(
    source: str | None,
    block_hashes: Collection[int] = (123,),
    *,
    action_type: str = "kv.fetch",
) -> _HintEnvelope:
    payload: dict[str, object] = {
        "block_hashes": list(block_hashes),
    }
    if source is not None:
        payload["source_control_endpoint"] = source
    return _HintEnvelope(
        "0.1", "test-message", [_HintAction("a1", action_type, "1.0", payload)]
    )


def _ephemeral_floor() -> int:
    """The lowest port the kernel hands out for a bind to port 0."""
    try:
        text = Path("/proc/sys/net/ipv4/ip_local_port_range").read_text()
        return int(text.split()[0])
    except (OSError, ValueError, IndexError):
        return 32768


@contextmanager
def listening_socket(port: int = 0) -> Iterator[socket.socket]:
    with socket.create_server(("127.0.0.1", port)) as listener:
        yield listener


def free_port(*, count: int = 1) -> int:
    """Base of a consecutive range of ports this suite can bind."""
    ceiling = _ephemeral_floor() - 1
    floor = max(1024, ceiling // 2)
    for _ in range(50):
        port = random.randint(floor, ceiling - count + 1)
        ports = range(port, port + count)
        # Picking a port can repeat; a test that asks twice must not get one twice.
        if not _HANDED_OUT.isdisjoint(ports):
            continue
        try:
            for candidate in ports:
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", candidate))
        except OSError:
            continue
        _HANDED_OUT.update(ports)
        return port
    raise RuntimeError(f"no free port in [{floor}, {ceiling}]")


class FakeTelemetryStats:
    def __init__(self) -> None:
        self.records: list[tuple[str, str, int | float, tuple[str, ...]]] = []

    def increase_counter(
        self,
        name: str,
        value: int | float = 1,
        labelvalues: tuple[str, ...] = (),
    ) -> None:
        self.records.append(("counter", name, value, labelvalues))

    def set_gauge(
        self,
        name: str,
        value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None:
        self.records.append(("gauge", name, value, labelvalues))

    def observe_histogram(
        self,
        name: str,
        value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None:
        self.records.append(("histogram", name, value, labelvalues))

    def reduce(self) -> dict[str, int | float]:
        return {}

    def is_empty(self) -> bool:
        return not self.records


@contextmanager
def _use_nixl_agent(agent):
    def create_agent(name, *_):
        agent.name = name
        return agent

    with patch.multiple(
        kvcr_progress,
        nixl_agent=create_agent,
        nixl_agent_config=lambda **kwargs: kwargs,
    ):
        yield


def _invalidate(kvcr: KVCR, keys: Collection[BlockKey]) -> tuple[BlockKey, ...]:
    """Return the keys the owner accepted for invalidation."""
    core = kvcr._core
    with core._state_lock:
        return core._invalidation_handler.submit(keys)


def _poll_until(
    kvcr: KVCR,
    predicate,
    *,
    timeout: float = 1,
):
    completed = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        completed.extend(kvcr.poll_completed())
        if predicate(completed):
            return completed
        time.sleep(0.001)
    raise AssertionError("KVCR progress condition was not reached")


def _has_outstanding_operations(kvcr: KVCR) -> bool:
    core = kvcr._core
    local = core._local_dram
    return core._outstanding_operations > 0 or (
        local is not None
        and (
            local._pools.source_operations > 0
            or not local._pools._source_state.completions.empty()
        )
    )


def _wait_until(predicate, *, timeout: float = 1) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.001)
    raise AssertionError("KVCR progress condition was not reached")


def _block_op_ids(kvcr: KVCR) -> set[tuple[str, Any]]:
    return {
        op_id
        for record in kvcr._core._block_record_map.values()
        for op_id in record.active_op_ids
    }


class FakePrimaryPinning:
    def __init__(
        self,
        prefix_length: int | None = None,
        missing_indices: Collection[int] = (),
    ):
        self.agent_name = "target"
        self.searches: list[tuple[BlockKey, ...]] = []
        self.unpins: list[PinHandle] = []
        self._next_request_id = 0
        self.completed = []
        self.prefix_length = prefix_length
        self.missing_indices = set(missing_indices)

    def request_pin(self, keys: Collection[BlockKey]) -> PinRequestId:
        keys = tuple(keys)
        self.searches.append(keys)
        request = PinRequestId(self._next_request_id)
        self._next_request_id += 1
        prefix_length = self.prefix_length
        if prefix_length == 0:
            self.completed.append((request, None))
            return request
        self.completed.append(
            (
                request,
                (
                    "pin",
                    {
                        key: (
                            [_mem_descriptor(end_point_name=self.agent_name)]
                            if (
                                (prefix_length is None or index < prefix_length)
                                and index not in self.missing_indices
                            )
                            else None
                        )
                        for index, key in enumerate(keys)
                    },
                ),
            )
        )
        return request

    def poll_pin_results(self):
        completed = self.completed
        self.completed = []
        return completed

    def release_pin(self, pin_handle: PinHandle) -> bool:
        self.unpins.append(pin_handle)
        return pin_handle == "pin"


class PendingPrimaryPinning(FakePrimaryPinning):
    def __init__(self):
        super().__init__()
        self.pending: dict[PinRequestId, tuple[BlockKey, ...]] = {}
        self.cancelled: list[PinRequestId] = []

    def request_pin(self, keys: Collection[BlockKey]) -> PinRequestId:
        keys = tuple(keys)
        self.searches.append(keys)
        request = PinRequestId(self._next_request_id)
        self._next_request_id += 1
        self.pending[request] = keys
        return request

    def complete(
        self,
        request_id: int,
        pin_handle: PinHandle = "pin",
        missing_indices: Collection[int] = (),
    ) -> None:
        request = PinRequestId(request_id)
        keys = self.pending.pop(request)
        missing_indices = set(missing_indices)
        self.completed.append(
            (
                request,
                (
                    pin_handle,
                    {
                        key: None
                        if index in missing_indices
                        else [_mem_descriptor(end_point_name=self.agent_name)]
                        for index, key in enumerate(keys)
                    },
                ),
            )
        )

    def release_pin(self, pin_handle: PinHandle) -> bool:
        self.unpins.append(pin_handle)
        return pin_handle == "pin" or pin_handle.startswith("pin-")

    def cancel_pin_request(self, request: PinRequestId) -> None:
        self.cancelled.append(request)


def _fake_cuda_runtime(monkeypatch):
    def copy(dst, src, sizes, count, attrs, indices, num_attrs, stream):
        assert len(dst) == len(src) == len(sizes) == count
        assert num_attrs == 1 and indices == [0] and attrs[0].srcAccessOrder == 1
        for d, s, size in zip(dst, src, sizes):
            ctypes.memmove(d, s, size)
        return (0,)

    rt = SimpleNamespace(
        CUDART_VERSION=13000,
        cudaGetDeviceCount=lambda: (0, 2),
        cuDevicePrimaryCtxGetState=Mock(return_value=(0, 0, 1)),
        CUpointer_attribute=SimpleNamespace(CU_POINTER_ATTRIBUTE_CONTEXT=1),
        cuPointerGetAttribute=Mock(return_value=(0, 11)),
        cudaMemoryType=SimpleNamespace(cudaMemoryTypeDevice=2),
        cudaPointerGetAttributes=Mock(),
        cuCtxGetCurrent=lambda: (0, 11),
        cuCtxSetCurrent=Mock(return_value=(0,)),
        cuCtxPushCurrent=Mock(return_value=(0,)),
        cuCtxPopCurrent=Mock(return_value=(0, None)),
        cudaSetDevice=Mock(return_value=(0,)),
        cudaHostRegisterPortable=1,
        cudaHostRegister=Mock(return_value=(0,)),
        cudaHostUnregister=Mock(return_value=(0,)),
        cudaMemcpyAttributes=SimpleNamespace,
        cudaMemcpySrcAccessOrder=SimpleNamespace(cudaMemcpySrcAccessOrderStream=1),
        cudaStreamNonBlocking=1,
        cudaStreamCreateWithFlags=Mock(side_effect=lambda flags: (0, object())),
        cudaMemcpyBatchAsync=Mock(side_effect=copy),
        cudaError_t=SimpleNamespace(
            cudaErrorNotReady=600, cudaErrorHostMemoryAlreadyRegistered=712
        ),
        cudaStreamQuery=Mock(return_value=(0,)),
        cudaStreamDestroy=Mock(return_value=(0,)),
    )
    monkeypatch.setitem(
        sys.modules, "cuda.bindings", SimpleNamespace(runtime=rt, driver=rt)
    )
    monkeypatch.delenv("KVCR_LOCAL_CUDA_BATCH", raising=False)
    return rt


class FakeNixlAgent:
    def __init__(self, metadata: bytes = b"metadata"):
        self.name = ""
        self.metadata = metadata
        self.registrations: list[tuple[Any, str]] = []
        self.deregistered: list[Any] = []
        self.remote_agents: list[bytes] = []
        self.xfers: list[tuple[Any, ...]] = []
        self.xfer_backends: list[list[str] | None] = []
        self.transfers: list[int] = []
        self.sent_notifs: list[tuple[bytes, bytes]] = []
        self.released_xfers: list[int] = []
        self.notifs: dict[str, list[bytes]] = {}
        self.telemetry_handles: list[int] = []
        self.state = "PROC"

    def register_memory(self, descs, mem_type="DRAM"):
        self.registrations.append((list(descs), mem_type))
        return len(self.registrations)

    def deregister_memory(self, handle):
        self.deregistered.append(handle)

    def get_agent_metadata(self) -> bytes:
        return self.metadata

    def add_remote_agent(self, metadata: bytes) -> bytes:
        self.remote_agents.append(metadata)
        return f"remote-{len(self.remote_agents)}".encode()

    def remove_remote_agent(self, agent_name):
        pass

    def get_xfer_descs(self, descs, mem_type="DRAM"):
        return list(descs)

    def prep_xfer_dlist(self, agent_name, descs, *, mem_type, backends):
        return agent_name, descs.tolist()

    def make_prepped_xfer(
        self,
        op,
        local_handle,
        local_indices,
        remote_handle,
        remote_indices,
        *,
        notif_msg=b"",
        backends=None,
    ):
        def selected(handle, indices):
            result = []
            for index in indices:
                index = int(index)
                for addr, size, device, stride, count in handle[1]:
                    if 0 <= index < count:
                        result.append((addr + index * stride, size, device))
                        break
                    index -= count
                else:
                    raise RuntimeError("NIXL rejected invalid prepared index")
            return result

        return self.initialize_xfer(
            op,
            selected(local_handle, local_indices),
            selected(remote_handle, remote_indices),
            remote_handle[0],
            notif_msg=notif_msg,
            backends=backends,
        )

    def release_dlist_handle(self, handle):
        pass

    def initialize_xfer(
        self,
        op,
        local_descs,
        remote_descs,
        remote_agent,
        notif_msg=b"",
        backends=None,
    ):
        local_descs = list(local_descs)
        remote_descs = list(remote_descs)
        if len(local_descs) != len(remote_descs) or any(
            local[1] != remote[1] for local, remote in zip(local_descs, remote_descs)
        ):
            raise RuntimeError("NIXL rejected unaligned descriptors")
        self.xfers.append(
            (
                op,
                local_descs,
                list(range(len(local_descs))),
                remote_descs,
                remote_agent,
                notif_msg,
            )
        )
        self.xfer_backends.append(backends)
        return len(self.xfers)

    def transfer(self, handle):
        self.transfers.append(handle)
        op, local_descs, local_indices, remote_descs, remote_agent, _ = self.xfers[
            handle - 1
        ]
        if op == "WRITE" and remote_agent == self.name:
            for local_index in local_indices:
                src_addr, src_size, _ = local_descs[local_index]
                dst_addr, _, _ = remote_descs[local_index]
                ctypes.memmove(dst_addr, src_addr, src_size)
        return "PROC"

    def check_xfer_state(self, handle):
        return self.state

    def get_xfer_telemetry(self, handle):
        self.telemetry_handles.append(handle)
        return SimpleNamespace(
            xferDuration=2000,
            postDuration=500,
            totalBytes=32,
        )

    def release_xfer_handle(self, handle):
        self.released_xfers.append(handle)

    def send_notif(self, agent_name, notif_msg):
        self.sent_notifs.append((agent_name, notif_msg))

    def get_new_notifs(self):
        notifs = self.notifs
        self.notifs = {}
        return notifs


class FakeBytesControl:
    def __init__(self, endpoint: str = "tcp://target:1", *, answers: bool = True):
        self.endpoint = endpoint
        self.sent: list[tuple[str, bytes]] = []
        self.incoming: list[bytes] = []
        self.send_result = True
        # Peers answer a target_metadata that carries metadata, as a live source
        # does; set False for a source that has stopped answering.
        self.answers = answers
        self._clock = time.monotonic

    def send(self, endpoint: str, message: bytes) -> bool:
        self.sent.append((endpoint, message))
        if self.send_result and self.answers:
            payload = msgspec.msgpack.decode(message)
            if payload.get("type") == "target_metadata" and payload.get(
                "target_agent_metadata"
            ):
                self.incoming.append(
                    msgspec.msgpack.encode(
                        {
                            "type": "target_metadata_ack",
                            "sender_control_endpoint": endpoint,
                        }
                    )
                )
        return self.send_result

    def recv(self) -> list[tuple[bytes, float]]:
        # Producers may already hold a reference to the list. Drain only this batch.
        incoming = self.incoming.copy()
        del self.incoming[: len(incoming)]
        return [(message, self._clock()) for message in incoming]

    def wait_for_input(self, wake_fd: int, timeout: float) -> bool:
        # Appends to incoming signal nothing, so keep the thread polling.
        time.sleep(min(timeout, 0.001))
        return False


def _mem_descriptor(
    element_index: int = 0,
    label: str = "",
    *,
    end_point_name: str = "target",
) -> MemoryRef:
    return MemoryRef(
        end_point_name=end_point_name, label=label, element_index=element_index
    )


def _buffer_region(buffer, size: int, label: str = "") -> RegionDescriptor:
    return RegionDescriptor(
        addr=ctypes.addressof(buffer), size=size, label=label, count=len(buffer) // size
    )


def _decode_control_message(message: bytes) -> dict[str, Any]:
    return msgspec.msgpack.decode(message)


def _start_write_sent(control: FakeBytesControl, index: int = 0) -> dict[str, Any]:
    """Wait for a start_write, which a pull sends once its source has answered."""

    def start_writes() -> list[dict[str, Any]]:
        messages = (_decode_control_message(raw) for _, raw in control.sent)
        return [message for message in messages if message["type"] == "start_write"]

    _wait_until(lambda: len(start_writes()) > index)
    return start_writes()[index]


def _decode_notif(notif: bytes) -> dict[str, Any]:
    assert notif.startswith(b"KVCR:")
    return msgspec.msgpack.decode(notif[len(b"KVCR:") :])


def _write_done_notification(
    op_handle: int,
    *,
    success: bool = True,
    completed_indices: tuple[int, ...] = (0,),
    terminal: bool = True,
) -> bytes:
    payload = {
        "type": "write_done",
        "op_handle": op_handle,
        "success": success,
    }
    if success:
        payload["completed_indices"] = completed_indices
    if not terminal:
        payload["terminal"] = False
    return b"KVCR:" + msgspec.msgpack.encode(payload)


def _op_entries(
    entries: Mapping[BlockKey, bool | OpEntryStatus | tuple[OpEntryStatus, str]],
) -> dict[BlockKey, OpEntryResult]:
    """True and False are SUCCESS and FAILED; pass a status, or (status, reason)."""
    return {
        key: OpEntryResult(
            OpEntryStatus.SUCCESS
            if outcome is True
            else OpEntryStatus.FAILED
            if outcome is False
            else outcome[0]
            if isinstance(outcome, tuple)
            else outcome,
            reason=outcome[1] if isinstance(outcome, tuple) else None,
        )
        for key, outcome in entries.items()
    }


def _start_write_message(
    op_handle: int,
    *keys: bytes,
    target_agent: str | None = None,
    remaining_timeout_ms: float = 1000,
) -> bytes:
    payload: dict[str, Any] = {
        "type": "start_write",
        "op_handle": op_handle,
        "remaining_timeout_ms": remaining_timeout_ms,
        "target_agent_metadata": b"target-md",
        "target_regions": ({"": RegionDescriptor(addr=128, size=16, count=1024)}, {}),
        "keys": keys,
        "dst_descriptors": [
            [_mem_descriptor(index, end_point_name=target_agent or "target")]
            for index in range(len(keys))
        ],
    }
    if target_agent is not None:
        payload["target_agent"] = target_agent
    return msgspec.msgpack.encode(payload)


class _PrefixAdapter:
    def encode_to_router(self, key: BlockKey) -> int:
        return int.from_bytes(key[:8], "big")


def _new_kvcr(
    agent: FakeNixlAgent,
    pinning: FakePrimaryPinning,
    control: FakeBytesControl | None,
    config: KVCRConfig | None = None,
    name: str = "target",
    key_adapter: object | None = None,
    remote_options: RemoteFWDramOptions | None = None,
    framework_regions: list[RegionDescriptor] | None = None,
    local_dram: LocalDramOptions | None = None,
    g3: G3Options | None = None,
    inventory_sink=None,
    capacity_needed_callback=None,
    policy=None,
    on_resilience_event=None,
    stats_factory=FakeTelemetryStats,
) -> KVCR:
    config = msgspec.structs.replace(
        config
        or KVCRConfig(
            nixl_agent_name=name,
            pool_layouts=[("", 16)],
        ),
        nixl_agent_name=name,
        nixl_listen_port=1,
    )
    pinning.agent_name = name
    with _use_nixl_agent(agent):
        kvcr = KVCR(
            config,
            KVCRBindings(
                request_pin=pinning.request_pin,
                poll_pin_results=pinning.poll_pin_results,
                release_pin=pinning.release_pin,
                cancel_pin_request=getattr(pinning, "cancel_pin_request", None),
                framework_control=control,
                key_adapter=_PrefixAdapter() if key_adapter is None else key_adapter,
                inventory_sink=inventory_sink,
                capacity_needed_callback=capacity_needed_callback,
                policy=policy,
                on_resilience_event=on_resilience_event,
                stats_factory=stats_factory if config.enable_telemetry else None,
            ),
            KVCRBackendConfigs(
                framework_regions=(
                    framework_regions
                    if framework_regions is not None
                    else [
                        RegionDescriptor(addr=128, size=size, label=pool, count=1024)
                        for pool, size in config.pool_layouts
                    ]
                ),
                local_dram=local_dram,
                g3=g3,
                remote_fw_dram=remote_options or RemoteFWDramOptions(),
            ),
        )
    if control is not None:
        control._clock = lambda: kvcr._core._clock()
    _OPEN_KVCRS.append(kvcr)
    return kvcr


def _new_local_kvcr(
    agent,
    local,
    slot_count,
    inventory_sink=None,
    capacity_low_watermark_percent=0,
    capacity_needed_callback=None,
    policy=None,
    local_dram_backend="UCX",
    framework_regions: list[RegionDescriptor] | None = None,
    on_resilience_event=None,
    schedule_poll=None,
    register_dram_for_gpu=True,
) -> KVCR:
    pinning = FakePrimaryPinning()
    with _use_nixl_agent(agent):
        kvcr = KVCR(
            KVCRConfig(
                nixl_agent_name="target",
                pool_layouts=[("", len(local) // slot_count)],
                nixl_listen_port=1,
                capacity_low_watermark_percent=capacity_low_watermark_percent,
                register_dram_for_gpu=register_dram_for_gpu,
            ),
            KVCRBindings(
                pinning.request_pin,
                pinning.poll_pin_results,
                pinning.release_pin,
                key_adapter=_PrefixAdapter(),
                inventory_sink=inventory_sink,
                capacity_needed_callback=capacity_needed_callback,
                policy=policy,
                on_resilience_event=on_resilience_event,
                schedule_poll=schedule_poll,
            ),
            KVCRBackendConfigs(
                framework_regions=framework_regions or [],
                local_dram=LocalDramOptions(
                    [("", ctypes.addressof(local), len(local))],
                    local_dram_backend,
                ),
            ),
        )
    _OPEN_KVCRS.append(kvcr)
    return kvcr


class _RecordingFIFOPolicy(FIFOPolicy):
    def __init__(self):
        self.scored = []
        self.decided = []
        self.ingested = []
        self.removed = []

    def eviction_score(self, meta, source):
        self.scored.append((meta, source))
        return super().eviction_score(meta, source)

    def decide_eviction(self, meta, source):
        self.decided.append((meta, source))
        return super().decide_eviction(meta, source)

    def on_ingest(self, meta, source):
        self.ingested.append((meta, source))

    def on_remove(self, meta):
        self.removed.append(meta)


class _ConstantHashAdapter:
    def encode_to_router(self, key):
        return 123


def _recovered_record(
    *, g2: list[tuple[str, int]] | None = None, g3: int | None = None, g3_pool: str = ""
) -> _BlockRecord:
    """A block record as recovery rebuilds one: settled residencies, nothing live."""
    return _BlockRecord(
        local_dram=(
            None if g2 is None else _LocalDramResidency(g2, _LocalDramState.READY)
        ),
        g3=None if g3 is None else _G3Residency((g3_pool,), (g3,)),
    )


def _key_history(caplog) -> list[dict[str, str]]:
    """KVCR_KEY_HISTORY records as their named fields."""
    return [
        dict(field.split("=", 1) for field in record.message.split()[1:])
        for record in caplog.records
        if record.message.startswith("KVCR_KEY_HISTORY ")
    ]


def _record_hint_results(monkeypatch, kvcr: KVCR) -> list[HintResult]:
    """Capture every result the dispatcher reports (it retains none itself)."""
    dispatcher = kvcr._core._hints_dispatcher
    real_report = dispatcher.report
    results: list[HintResult] = []

    def report(result: HintResult) -> None:
        results.append(result)
        real_report(result)

    monkeypatch.setattr(dispatcher, "report", report)
    return results
