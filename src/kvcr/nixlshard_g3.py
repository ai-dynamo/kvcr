# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embedded Agent lifecycle and progress ownership for optional NIXLShard G3."""

import ctypes
import hashlib
import logging
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable, Collection, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from importlib import import_module
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

from .config import NixlShardG3Options
from .progress import _KVCRProgress, _ProgressOp, _TransferRef
from .types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    OpEntryResult,
    OpEntryStatus,
    OpHandle,
    PlacementAction,
    PlacementDecision,
)

if TYPE_CHECKING:
    from .core import _BlockRecord, _KVCRCore

logger = logging.getLogger(__name__)


class _Object(TypedDict, total=False):
    key: str
    namespace: str
    buffer: tuple[int, int, int]
    location_hints: list[str]


class _Event(TypedDict):
    kind: Literal["STORED", "REMOVED"]
    namespace: str
    key: bytes
    owner: str
    numa_node: int
    sequence: int


class _Agent(Protocol):
    """The optional native dictionary API stays confined to this boundary."""

    def register_memory(
        self,
        address: ctypes.c_void_p,
        length: int,
        device_id: int = 0,
        metadata: str = "",
        *,
        numa_node: int | None = None,
    ) -> object: ...
    def deregister_memory(
        self, address: ctypes.c_void_p, length: int, device_id: int = 0
    ) -> None: ...
    def batch_store(self, objects: list[_Object]) -> int: ...
    def batch_load(self, objects: list[_Object]) -> int: ...
    def batch_exists(self, objects: list[_Object]) -> int: ...
    def poll(self, handle: int) -> str: ...
    def get_results(self, handle: int) -> dict[str, object]: ...
    def release(self, handle: int) -> None: ...
    def cancel(self, handle: int) -> None: ...
    def endpoint(self) -> dict[str, object]: ...
    def close(self, mode: str = "CLEAN") -> None: ...


def _check_available() -> None:
    try:
        import_module("nixlshard")
    except ModuleNotFoundError as exc:
        if exc.name != "nixlshard":
            raise RuntimeError("NIXLShard G3 dependency failed to import") from exc
        raise RuntimeError(
            "NIXLShard G3 requires the optional nixlshard dependency; "
            "install a compatible completed NIXLShard package"
        ) from exc
    except ImportError as exc:
        raise RuntimeError("NIXLShard G3 dependency failed to import") from exc


def _encode_key(key: BlockKey) -> str | None:
    return key.hex() if 1 <= len(key) <= 128 else None


def _decode_key(key: bytes) -> BlockKey:
    if not re.fullmatch(rb"(?:[0-9a-f]{2}){1,128}", key):
        raise ValueError("NIXLShard G3 callback key is not canonical hex-v1")
    return BlockKey(bytes.fromhex(key.decode("ascii")))


def _validate_options(config: NixlShardG3Options, block_size: int) -> dict[str, object]:
    if not re.fullmatch(r"[A-Za-z0-9,.:_-]+", config.namespace):
        raise ValueError(
            "NIXLShard G3 namespace must be nonempty ASCII [A-Za-z0-9,.:_-]"
        )
    if len(config.namespace) > 256 or not config.namespace.endswith(".hex-v1"):
        raise ValueError("NIXLShard G3 namespace must fit 256 bytes and end in .hex-v1")
    for name, value, limit in (
        ("gpu_staging_slots", config.gpu_staging_slots, 4096),
        ("callback_queue_capacity", config.callback_queue_capacity, 65536),
        ("callback_enqueue_timeout_ms", config.callback_enqueue_timeout_ms, 1000),
    ):
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError(f"NIXLShard G3 {name} must be in 1-{limit}")
    if config.remote_source_order not in ("dram_then_g3", "g3_then_dram"):
        raise ValueError("NIXLShard G3 remote_source_order is invalid")
    native = deepcopy(dict(config.agent_config))
    reserved = {
        "key_change_callback",
        "metadata_provider",
        "replay_existing_keys",
        "migration_policy",
        "placement_policy",
    }
    if reserved.intersection(native):
        raise ValueError(
            "NIXLShard G3 owns callbacks, replay, metadata "
            "and placement/migration policies"
        )
    if type(native.get("name")) is not str or not native["name"]:
        raise ValueError("NIXLShard G3 agent_config requires a nonempty name")
    slot = native.get("staging_slot_bytes", 33554432)
    if type(slot) is not int or slot < block_size or slot % 4096:
        raise ValueError(
            "NIXLShard G3 staging_slot_bytes must fit a block and align to 4096"
        )
    inflight = native.get("max_inflight", 64)
    if type(inflight) is not int or not 1 <= inflight <= 4096:
        raise ValueError("NIXLShard G3 max_inflight must be in 1-4096")
    disks = native.get("disks")
    if not isinstance(disks, (list, tuple)) or not 1 <= len(disks) <= 128:
        raise ValueError("NIXLShard G3 requires 1-128 explicitly assigned disks")
    paths = []
    for disk in disks:
        if (
            not isinstance(disk, Mapping)
            or not isinstance(disk.get("path"), str)
            or not disk["path"]
        ):
            raise ValueError("NIXLShard G3 disk requires an explicit path")
        paths.append(disk["path"])
        if disk.get("key_bytes", 256) != 256:
            raise ValueError(
                "NIXLShard G3 disk key_bytes must be 256 for full binary keys"
            )
        minimum = disk.get("min_object_bytes", 0)
        maximum = disk.get("max_object_bytes", 0) or slot
        if (
            type(minimum) is not int
            or type(maximum) is not int
            or not minimum <= block_size <= maximum
        ):
            raise ValueError("NIXLShard G3 disk object bounds must fit a whole block")
    if len(paths) != len(set(paths)):
        raise ValueError("NIXLShard G3 disks must have distinct paths")
    return native


@dataclass(frozen=True)
class _CallbackBatch:
    lifetime: str
    events: tuple[_Event, ...]


class _CallbackHandoff:
    """Foreign callbacks only copy/enqueue; sequence checks belong to the owner."""

    def __init__(self, capacity: int, timeout: float, lifetime: str) -> None:
        self.queue: queue.Queue[_CallbackBatch] = queue.Queue(capacity)
        self.timeout = timeout
        self.lifetime = lifetime
        self.incomplete = threading.Event()

    def __call__(self, events: list[_Event]) -> None:
        if self.incomplete.is_set():
            return
        try:
            batch = _CallbackBatch(
                self.lifetime, tuple(dict(event) for event in events)
            )
            self.queue.put(batch, timeout=self.timeout)
        except (queue.Full, TypeError, ValueError):
            self.incomplete.set()


@dataclass
class _NativeBatchOp(_ProgressOp):
    """Join batches on progress; accepted buffers remain owned until terminal."""

    backend: "_NixlShardG3"
    kind: Literal["store", "load", "exists"]
    objects: tuple[_Object, ...]
    deadline: float
    offset: int = 0
    handle: int | None = None
    results: dict[BlockKey, OpEntryResult] = field(default_factory=dict)
    failed: bool = False
    canceled: bool = False

    def progress(
        self, progress: _KVCRProgress, event: object | None
    ) -> tuple[bool, bool]:
        if event is not None:
            raise RuntimeError("unexpected NIXLShard progress event")
        agent = self.backend.agent
        expired = time.monotonic() >= self.deadline
        if self.handle is not None:
            if expired and not self.canceled:
                agent.cancel(self.handle)
                self.canceled = True
            status = agent.poll(self.handle)
            if status == "IN_PROG":
                return False, False
            joined: dict[BlockKey, OpEntryResult] = {}
            try:
                result = agent.get_results(self.handle)
                objects = result.get("objects")
                if not isinstance(objects, dict):
                    raise RuntimeError("NIXLShard G3 returned invalid object results")
                for descriptor in self.objects[self.offset : self.offset + 128]:
                    identity = (
                        descriptor.get("namespace", ""),
                        descriptor["key"].encode("ascii"),
                    )
                    native_result = objects.get(identity)
                    if not isinstance(native_result, dict):
                        raise RuntimeError("NIXLShard G3 omitted an object result")
                    key = _decode_key(identity[1])
                    joined[key] = OpEntryResult(
                        OpEntryStatus.SUCCESS
                        if native_result.get("status") == "SUCCESS"
                        else OpEntryStatus.FAILED
                    )
            finally:
                # Terminal polling proves memory quiescent even if result
                # conversion fails. Keep the handle for retry if release fails.
                agent.release(self.handle)
                self.backend._handles.remove(self.handle)
                self.handle = None
            self.results.update(joined)
            self.offset += min(128, len(self.objects) - self.offset)
            self.failed |= status != "SUCCESS" or self.canceled
            if self.canceled:
                self._fail_remaining()
            return self.offset == len(self.objects) or self.canceled, True
        if expired or self.canceled:
            self.failed = True
            self._fail_remaining()
            return True, True
        if self.offset == len(self.objects):
            return True, True
        if len(self.backend._handles) >= self.backend._max_inflight:
            return False, False
        batch = list(self.objects[self.offset : self.offset + 128])
        try:
            self.handle = getattr(agent, "batch_" + self.kind)(batch)
        except RuntimeError:
            return False, False  # Bounded by the original request deadline.
        self.backend._handles.add(self.handle)
        return False, True

    def _fail_remaining(self) -> None:
        for descriptor in self.objects[self.offset :]:
            key = _decode_key(descriptor["key"].encode("ascii"))
            self.results.setdefault(key, OpEntryResult(OpEntryStatus.FAILED))

    def close(self, progress: _KVCRProgress) -> bool:
        self.canceled = True
        if self.handle is None:
            return True
        self.backend.agent.cancel(self.handle)
        return False


class _NixlShardG3:
    def __init__(
        self, kvcr: "_KVCRCore", config: NixlShardG3Options, block_size: int
    ) -> None:
        self._kvcr = kvcr
        self._config = config
        self._native_config = _validate_options(config, block_size)
        self.block_size_bytes = block_size
        self.lifetime = uuid.uuid4().hex
        self.owner = str(self._native_config["name"]) + ":" + self.lifetime
        if len(self.owner.encode()) > 512:
            raise ValueError("NIXLShard G3 owner name with lifetime exceeds 512 bytes")
        self.fingerprint = hashlib.sha256(
            f"{config.namespace}:{block_size}".encode("ascii")
        ).hexdigest()
        self._handoff = _CallbackHandoff(
            config.callback_queue_capacity,
            config.callback_enqueue_timeout_ms / 1000,
            self.lifetime,
        )
        self._agent: _Agent | None = None
        self._registrations: list[tuple[int, int]] = []
        self._handles: set[int] = set()
        self._max_inflight = int(self._native_config.get("max_inflight", 64))
        self._startup_handle: int | None = None
        self._replay_done = threading.Event()
        self._startup_reconciled = False
        self._observations: dict[BlockKey, _Event] = {}
        self._sequence = 0
        self._observer: Callable[[BlockKey, "_BlockRecord"], None] | None = None
        self.endpoint: dict[str, object] | None = None

    @property
    def agent(self) -> _Agent:
        if self._agent is None:
            raise RuntimeError("NIXLShard G3 Agent is not initialized")
        return self._agent

    def initialize_progress(self, progress: _KVCRProgress) -> None:
        config = dict(self._native_config)
        config.update(
            name=self.owner,
            metadata_provider=None,
            key_change_callback=self._handoff,
            replay_existing_keys=True,
            placement_policy={"type": "ALWAYS_LOCAL"},
            migration_policy={"type": None},
        )
        try:
            self._agent = import_module("nixlshard").Agent(config)
            self.endpoint = self.agent.endpoint()
            seen: set[tuple[int, int]] = set()
            for regions in self._kvcr._memory_regions:
                for region in regions.values():
                    if region.mem_type != "DRAM":
                        continue
                    extent = region.size + (region.count - 1) * (
                        region.stride or region.size
                    )
                    identity = (region.addr, extent)
                    if identity in seen:
                        continue
                    self.agent.register_memory(
                        ctypes.c_void_p(region.addr),
                        extent,
                        numa_node=self._native_config.get("numa_node"),
                    )
                    self._registrations.append(identity)
                    seen.add(identity)
            deadline = time.monotonic() + (
                self._kvcr.config.startup_timeout_seconds or 30
            )
            while self._startup_handle is None:
                if time.monotonic() >= deadline:
                    raise RuntimeError("NIXLShard G3 replay admission timed out")
                try:
                    self._startup_handle = self.agent.batch_exists([])
                    self._handles.add(self._startup_handle)
                except RuntimeError:
                    time.sleep(0.001)
            while self.agent.poll(self._startup_handle) == "IN_PROG":
                if time.monotonic() >= deadline:
                    raise RuntimeError("NIXLShard G3 replay marker timed out")
                time.sleep(0.001)
            result = self._release_startup_handle()
            if result.get("status") != "SUCCESS" or result.get("objects") != {}:
                raise RuntimeError("NIXLShard G3 empty replay marker failed")
            # Out-of-band marker follows replay delivery. The owner drains queued
            # batches before reconciling; a full callback queue cannot block this.
            self._replay_done.set()
        except Exception as exc:
            raise RuntimeError(
                "NIXLShard G3 Agent startup/registration failed"
            ) from exc

    def pump_startup(self) -> None:
        self.poll_main(())
        if self._handoff.incomplete.is_set():
            raise RuntimeError("NIXLShard G3 callback stream incomplete during startup")
        if self._replay_done.is_set() and self._handoff.queue.empty():
            self._startup_reconciled = True

    def is_quiescent(self) -> bool:
        return self._agent is None and not self._registrations and not self._handles

    def _release_startup_handle(self) -> dict[str, object]:
        handle = self._startup_handle
        if handle is None:
            raise RuntimeError("NIXLShard G3 startup handle is missing")
        try:
            return self.agent.get_results(handle)
        finally:
            self.agent.release(handle)
            self._handles.remove(handle)
            self._startup_handle = None

    def close_progress(self) -> None:
        if self._agent is None:
            return
        if self._startup_handle is not None:
            self.agent.cancel(self._startup_handle)
            deadline = time.monotonic() + 5
            while self.agent.poll(self._startup_handle) == "IN_PROG":
                if time.monotonic() >= deadline:
                    raise RuntimeError("NIXLShard G3 startup handle did not drain")
                time.sleep(0.001)
            self._release_startup_handle()
        if self._handles:
            raise RuntimeError(
                "NIXLShard G3 cannot retire memory with retained handles"
            )
        while self._registrations:
            addr, extent = self._registrations[-1]
            self.agent.deregister_memory(ctypes.c_void_p(addr), extent)
            self._registrations.pop()
        self.agent.close()
        self._agent = None

    def close_main(self) -> None:
        if not self.is_quiescent():
            raise RuntimeError("NIXLShard G3 memory is still owned by Agent")
        self._observations.clear()

    def observe_residency(
        self, observer: Callable[[BlockKey, "_BlockRecord"], None]
    ) -> None:
        self._observer = observer

    def notify_residency(self, key: BlockKey, record: "_BlockRecord") -> None:
        if self._observer is not None:
            self._observer(key, record)

    def refresh_recency(self, key: BlockKey) -> None:
        pass

    def is_ready(self, key: BlockKey) -> bool:
        # Phase 3 installs readable core residency and local transfer operations.
        return False

    def resolve_eviction(
        self,
        meta: BlockMeta,
        source: CacheTier,
        decision: PlacementDecision,
        deadline: float,
    ) -> tuple[PlacementDecision, bool]:
        if source is CacheTier.LOCAL_G2 and decision == (
            PlacementAction.MOVE_TO,
            CacheTier.G3,
        ):
            return (PlacementAction.KEEP, None), False
        return decision, False

    def start_fill(
        self, op_handle: OpHandle, blocks: dict[BlockKey, _TransferRef], deadline: float
    ) -> bool:
        return False

    def start_deliver(
        self, op_handle: OpHandle, blocks: dict[BlockKey, _TransferRef], deadline: float
    ) -> bool:
        return False

    def poll_main(self, items: Collection[object]) -> list[object]:
        while True:
            try:
                batch = self._handoff.queue.get_nowait()
            except queue.Empty:
                break
            if batch.lifetime != self.lifetime or self._handoff.incomplete.is_set():
                continue
            for event in batch.events:
                sequence = event.get("sequence")
                if (
                    type(sequence) is not int
                    or sequence != self._sequence + 1
                    or event.get("owner") != self.owner
                ):
                    self._handoff.incomplete.set()
                    break
                self._sequence = sequence
                if event.get("namespace") != self._config.namespace:
                    continue
                try:
                    key = _decode_key(event["key"])
                except (KeyError, ValueError, TypeError):
                    self._handoff.incomplete.set()
                    break
                if event.get("kind") == "STORED":
                    self._observations[key] = event
                elif event.get("kind") == "REMOVED":
                    self._observations.pop(key, None)
                else:
                    self._handoff.incomplete.set()
                    break
        if self._handoff.incomplete.is_set():
            if self._observations:
                logger.error(
                    "NIXLShard G3 callback stream incomplete; "
                    "invalidating local observations"
                )
            self._observations.clear()
        return list(items)

    def telemetry_state(self) -> dict[str, int]:
        return {
            "g3_callback_batches": self._handoff.queue.qsize(),
            "g3_native_handles": len(self._handles),
        }

    def adopt_recovery_records(
        self, records: Mapping[BlockKey, "_BlockRecord"]
    ) -> None:
        for record in records.values():
            record.g3 = None  # Never interpret a file slot as an Agent location.

    def rank_recovered(self, records: Mapping[BlockKey, "_BlockRecord"]) -> None:
        pass


def _create_backend(
    kvcr: "_KVCRCore", config: NixlShardG3Options, block_size_bytes: int
) -> _NixlShardG3:
    _check_available()
    return _NixlShardG3(kvcr, config, block_size_bytes)
