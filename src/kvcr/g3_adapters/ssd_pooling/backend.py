# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embedded Agent lifecycle and progress ownership for optional NIXL SSD Pooling G3."""

import hashlib
import logging
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable, Collection, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from importlib import import_module
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

from kvcr.runtime.progress import (
    _TIMEOUT_RESULT,
    _KVCRProgress,
    _MemDescriptor,
    _OpId,
    _ProgressOp,
    _TransferRef,
)

from ...config import SsdPoolingG3Options
from ...types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    MemoryRef,
    OpEntryResult,
    OpEntryStatus,
    OpHandle,
    PlacementAction,
    PlacementDecision,
    PlacementFailure,
    TransferError,
)
from .ownership import _StorageOwnership
from .peers import _Peer, _PeerDirectory
from .staging import _StagingPool

if TYPE_CHECKING:
    from kvcr.runtime.core import _BlockRecord, _KVCRCore

    from ..backend import _OwnershipHint

logger = logging.getLogger(__name__)


_HostRegion = tuple[int, int, int, int | None]
_Identity = tuple[str, bytes]


class _ObjectResult(TypedDict):
    status: str
    owner: str | None


class _BatchResult(TypedDict):
    status: str
    objects: list[tuple[_Identity, _ObjectResult]]


class _Object(TypedDict, total=False):
    key: bytes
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

    def add_peer(self, owner: str, endpoint: dict[str, object]) -> None: ...
    def remove_peer(self, owner: str) -> None: ...
    def register_memory(self, regions: list[_HostRegion]) -> None: ...
    def batch_store(self, objects: list[_Object]) -> int: ...
    def batch_load(self, objects: list[_Object]) -> int: ...
    def local_contains(self, namespace: str, key: bytes) -> bool | None: ...
    def batch_exists(self, objects: list[_Object]) -> int: ...
    def poll(self, handle: int) -> str: ...
    def get_results(self, handle: int) -> _BatchResult: ...
    def release(self, handle: int) -> None: ...
    def cancel(self, handle: int) -> None: ...
    def info(self) -> Mapping[str, object]: ...
    def close(self, mode: str = "CLEAN") -> None: ...


def _check_available() -> None:
    try:
        module = import_module("nixl.ssd_pooling")
    except ModuleNotFoundError as exc:
        if exc.name not in ("nixl", "nixl.ssd_pooling"):
            raise RuntimeError(
                "NIXL SSD Pooling G3 dependency failed to import"
            ) from exc
        raise RuntimeError(
            "NIXL SSD Pooling G3 requires the SSD Pooling dependency; "
            "install the matching nixl.ssd_pooling wheel"
        ) from exc
    except ImportError as exc:
        raise RuntimeError("NIXL SSD Pooling G3 dependency failed to import") from exc

    if not callable(getattr(getattr(module, "Agent", None), "local_contains", None)):
        raise RuntimeError(
            "NIXL SSD Pooling G3 requires nixl.ssd_pooling.Agent.local_contains; "
            "install the matching SSD Pooling wheel"
        )

    config_fields = getattr(getattr(module, "AgentConfig", None), "__annotations__", {})
    if not {"require_existing_v2", "require_new_media"} <= config_fields.keys():
        raise RuntimeError(
            "NIXL SSD Pooling requires a wheel with strict media opening modes"
        )


def _encode_key(key: BlockKey) -> bytes | None:
    return key.hex().encode("ascii") if 1 <= len(key) <= 128 else None


def _decode_key(key: bytes) -> BlockKey:
    if not re.fullmatch(rb"(?:[0-9a-f]{2}){1,128}", key):
        raise ValueError("NIXL SSD Pooling G3 callback key is not canonical hex-v1")
    return BlockKey(bytes.fromhex(key.decode("ascii")))


def _normalize_results(
    result: _BatchResult, expected: Collection[_Identity]
) -> dict[_Identity, _ObjectResult]:
    """Normalize the native ordered pair list; reject ambiguous object identity."""
    if result.get("status") not in ("SUCCESS", "NOT_FOUND", "ERROR"):
        raise RuntimeError("NIXL SSD Pooling G3 returned invalid terminal status")
    entries = result.get("objects")
    if not isinstance(entries, list):
        raise RuntimeError("NIXL SSD Pooling G3 returned invalid object results")
    normalized: dict[_Identity, _ObjectResult] = {}
    for entry in entries:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise RuntimeError(
                "NIXL SSD Pooling G3 returned invalid object result pair"
            )
        identity, value = entry
        if (
            not isinstance(identity, tuple)
            or len(identity) != 2
            or not isinstance(identity[0], str)
            or not isinstance(identity[1], bytes)
            or not isinstance(value, dict)
            or value.get("status")
            not in (
                "SUCCESS",
                "NOT_FOUND",
                "ERROR",
                "FRAGMENTATION_FULL",
                "CAPACITY_FULL",
            )
        ):
            raise RuntimeError(
                "NIXL SSD Pooling G3 returned invalid object identity/result"
            )
        if identity in normalized:
            raise RuntimeError("NIXL SSD Pooling G3 returned duplicate object identity")
        normalized[identity] = value
    if normalized.keys() != set(expected):
        raise RuntimeError(
            "NIXL SSD Pooling G3 returned missing or unexpected object identity"
        )
    return normalized


def _validate_options(
    config: SsdPoolingG3Options, block_size: int
) -> dict[str, object]:
    if not re.fullmatch(r"[A-Za-z0-9,.:_-]+", config.namespace):
        raise ValueError(
            "NIXL SSD Pooling G3 namespace must be nonempty ASCII [A-Za-z0-9,.:_-]"
        )
    if len(config.namespace) > 256 or not config.namespace.endswith(".hex-v1"):
        raise ValueError(
            "NIXL SSD Pooling G3 namespace must fit 256 bytes and end in .hex-v1"
        )
    for name, value, limit in (
        ("gpu_staging_slots", config.gpu_staging_slots, 4096),
        ("remote_peer_capacity", config.remote_peer_capacity, 1024),
        ("callback_queue_capacity", config.callback_queue_capacity, 65536),
        ("callback_enqueue_timeout_ms", config.callback_enqueue_timeout_ms, 1000),
    ):
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError(f"NIXL SSD Pooling G3 {name} must be in 1-{limit}")
    native = deepcopy(dict(config.agent_config))
    reserved = {
        "key_change_callback",
        "metadata_provider",
        "replay_existing_keys",
        "migration_policy",
        "placement_policy",
        "require_existing_v2",
        "require_new_media",
    }
    if reserved.intersection(native):
        raise ValueError(
            "NIXL SSD Pooling G3 owns callbacks, replay, metadata "
            "and placement/migration policies"
        )
    if type(native.get("name")) is not str or not native["name"]:
        raise ValueError("NIXL SSD Pooling G3 agent_config requires a nonempty name")
    slot = native.get("staging_slot_bytes", 33554432)
    if type(slot) is not int or slot < block_size or slot % 4096:
        raise ValueError(
            "NIXL SSD Pooling G3 staging_slot_bytes must fit a block and align to 4096"
        )
    inflight = native.get("max_inflight", 64)
    if type(inflight) is not int or not 1 <= inflight <= 4096:
        raise ValueError("NIXL SSD Pooling G3 max_inflight must be in 1-4096")
    disks = native.get("disks")
    if not isinstance(disks, (list, tuple)) or not 1 <= len(disks) <= 128:
        raise ValueError("NIXL SSD Pooling G3 requires 1-128 explicitly assigned disks")
    if any(
        not isinstance(disk, Mapping) or type(disk.get("create", False)) is not bool
        for disk in disks
    ):
        raise ValueError("NIXL SSD Pooling disk create must be a boolean")
    creation_modes = {disk.get("create", False) for disk in disks}
    if len(creation_modes) > 1:
        raise ValueError("NIXL SSD Pooling provisioning and reopen cannot be mixed")
    if creation_modes == {False} and (
        native.get("clean_start", False) or native.get("ephemeral_index", False)
    ):
        raise ValueError(
            "NIXL SSD Pooling reopen cannot reset or use an ephemeral index"
        )
    paths = []
    for disk in disks:
        if (
            not isinstance(disk, Mapping)
            or not isinstance(disk.get("path"), str)
            or not disk["path"]
        ):
            raise ValueError("NIXL SSD Pooling G3 disk requires an explicit path")
        paths.append(disk["path"])
        if disk.get("key_bytes", 256) != 256:
            raise ValueError(
                "NIXL SSD Pooling G3 disk key_bytes must be 256 for full binary keys"
            )
        minimum = disk.get("min_object_bytes", 0)
        maximum = disk.get("max_object_bytes", 0) or slot
        if (
            type(minimum) is not int
            or type(maximum) is not int
            or not minimum <= block_size <= maximum
        ):
            raise ValueError(
                "NIXL SSD Pooling G3 disk object bounds must fit a whole block"
            )
    if len(paths) != len(set(paths)):
        raise ValueError("NIXL SSD Pooling G3 disks must have distinct paths")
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
    """Submit one native request; accepted buffers stay owned until terminal."""

    backend: "_SsdPoolingG3"
    kind: Literal["store", "load", "exists"]
    objects: tuple[_Object, ...]
    deadline: float
    handle: int | None = None
    results: dict[BlockKey, OpEntryResult] = field(default_factory=dict)
    failed: bool = False
    canceled: bool = False
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    native_statuses: dict[BlockKey, str] = field(default_factory=dict)

    def progress(
        self, progress: _KVCRProgress, event: object | None
    ) -> tuple[bool, bool]:
        if event is not None:
            raise RuntimeError("unexpected NIXL SSD Pooling progress event")
        if self.handle is None and self.backend._closing:
            self.failed = True
            self._fail_remaining()
            return True, True
        agent = self.backend.agent
        expired = self.clock() >= self.deadline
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
                expected = [
                    (obj.get("namespace", ""), obj["key"]) for obj in self.objects
                ]
                objects = _normalize_results(result, expected)
                if result["status"] != status:
                    raise RuntimeError("NIXL SSD Pooling G3 terminal status changed")
                for identity, native_result in objects.items():
                    key = _decode_key(identity[1])
                    self.native_statuses[key] = native_result["status"]
                    joined[key] = OpEntryResult(
                        OpEntryStatus.SUCCESS
                        if native_result["status"] == "SUCCESS"
                        and not self.canceled
                        and self.clock() < self.deadline
                        else OpEntryStatus.FAILED
                    )
            finally:
                # Terminal polling proves memory quiescent even if result
                # conversion fails. Keep the handle for retry if release fails.
                agent.release(self.handle)
                self.backend._handles.remove(self.handle)
                self.handle = None
            self.results.update(joined)
            self.failed |= status != "SUCCESS" or self.canceled
            return True, True
        if expired or self.canceled or self.backend._closing:
            self.failed = True
            self._fail_remaining()
            return True, True
        if not self.backend._initialized:
            return False, False
        if not self.objects:
            return True, True
        if len(self.backend._handles) >= self.backend._max_inflight:
            return False, False
        objects = list(self.objects)
        try:
            if self.kind == "store":
                self.handle = agent.batch_store(objects)
            elif self.kind == "load":
                self.handle = agent.batch_load(objects)
            else:
                self.handle = agent.batch_exists(objects)
        except RuntimeError:
            return False, False  # Bounded by the original request deadline.
        self.backend._handles.add(self.handle)
        return False, True

    def _fail_remaining(self) -> None:
        for descriptor in self.objects:
            key = _decode_key(descriptor["key"])
            self.results.setdefault(key, OpEntryResult(OpEntryStatus.FAILED))

    def close(self, progress: _KVCRProgress) -> bool:
        self.canceled = True
        if self.handle is None:
            return True
        self.backend.agent.cancel(self.handle)
        return False


@dataclass(slots=True)
class _NativeResidency:
    """Policy and notification metadata for a native SSD copy."""

    sequence: int


@dataclass
class _NativeTransferOp(_NativeBatchOp):
    transfer_kind: Literal["store", "fill", "deliver"] = "store"
    started_at: float | None = None
    memory_refs: tuple[_TransferRef, ...] = ()
    lifecycle_handle: OpHandle | None = None
    abandon_deadline: float | None = None
    uncertain: bool = False
    completion_snapshot: bool = False
    completion_handle: OpHandle | None = None
    store_observed: bool = False
    retry_misses: Callable[[Collection[BlockKey]], Collection[BlockKey]] | None = field(
        default=None, repr=False, compare=False
    )
    source_sequences: dict[BlockKey, int] = field(default_factory=dict)
    removed_keys: set[BlockKey] = field(default_factory=set)
    remote_endpoint: str | None = None
    remote_peer: _Peer | None = None
    known_local: bool = False

    def _prepare_remote(self) -> bool:
        if self.remote_endpoint is None or self.remote_peer is not None:
            return True
        if self.canceled or self.clock() >= self.deadline or self.backend._closing:
            self.canceled = True
            return True
        if self.backend._peers.capability is None:
            self.remote_endpoint = None
            return True
        known_local = self.known_local
        resolved, peer = self.backend._peers.acquire(
            self.remote_endpoint,
            allow_current=known_local,
        )
        if not resolved:
            if known_local:
                # Preserve known-local service even if the advisory peer never
                # answers. A resolved hint still lets native try both owners.
                self.remote_endpoint = None
                return True
            return False
        if peer is None:
            # An unusable remote hint must not disable native local lookup.
            self.remote_endpoint = None
            return True
        self.remote_peer = peer
        self.objects = tuple(
            dict(obj, location_hints=[self.backend.owner, peer.owner])
            for obj in self.objects
        )
        return True

    def _release_remote(self) -> None:
        if self.remote_peer is not None:
            self.backend._peers.release(self.remote_peer)
            self.remote_peer = None

    def progress(
        self, progress: _KVCRProgress, event: object | None
    ) -> tuple[bool, bool]:
        if not self._prepare_remote():
            return False, False
        if self.transfer_kind == "store" and self.backend._handoff.incomplete.is_set():
            if self.handle is not None and not self.canceled:
                self.backend.agent.cancel(self.handle)
            self.canceled = True
        done, work = super().progress(progress, event)
        if (
            not done
            and self.handle is not None
            and self.abandon_deadline is not None
            and self.clock() >= self.abandon_deadline
            and not self.uncertain
        ):
            self.uncertain = True
            if self.transfer_kind == "deliver":
                self._report_memory(progress, "uncertain")
            progress._completed_backlog.append(
                replace(
                    self,
                    results=dict(self.results),
                    native_statuses=dict(self.native_statuses),
                    completion_snapshot=True,
                )
            )
            work = True
        if done:
            self._release_remote()
            if self.uncertain and self.transfer_kind == "deliver":
                self._report_memory(progress, "quiesced")
        return done, work

    def close(self, progress: _KVCRProgress) -> bool:
        done = super().close(progress)
        if done:
            self._release_remote()
        return done

    def _report_memory(
        self, progress: _KVCRProgress, state: Literal["uncertain", "quiesced"]
    ) -> None:
        progress._completed_backlog.append(
            TransferError(
                "KVCR NIXL SSD Pooling delivery memory",
                self.lifecycle_handle,
                state=state,
                destination_regions=[
                    MemoryRef(
                        end_point_name=ref.end_point_name,
                        element_index=ref.element_index,
                        label=ref.label,
                    )
                    for ref in self.memory_refs
                ],
                destination_owner="framework",
            )
        )


@dataclass
class _StagedBlock:
    key: BlockKey
    destination: _MemDescriptor
    slot: int | None = None
    read: _NativeBatchOp | None = None
    transfer_id: int | None = None
    copy_failed: bool = False


@dataclass
class _StagedDeliveryOp(_NativeTransferOp):
    """Join direct host reads and bounded SSD -> scratch -> GPU deliveries.

    Every accepted writer is polled to retirement. A deadline stops admission
    and later stages; it never returns scratch space still used by either Agent.
    """

    host_read: _NativeBatchOp | None = None
    gpu_blocks: dict[BlockKey, _StagedBlock] = field(default_factory=dict)

    def progress(
        self, progress: _KVCRProgress, event: object | None
    ) -> tuple[bool, bool]:
        if event is not None:
            raise RuntimeError("unexpected NIXL SSD Pooling staged delivery event")
        if not self._prepare_remote():
            return False, False
        if self.clock() >= self.deadline or self.backend._closing:
            self.canceled = True
        if self.host_read is not None and self.remote_peer is not None:
            self.host_read.objects = tuple(
                dict(obj, location_hints=[self.backend.owner, self.remote_peer.owner])
                for obj in self.host_read.objects
            )
        work = False
        if self.host_read is not None:
            if self.canceled and not self.host_read.canceled:
                self.host_read.close(progress)
            done, work = self.host_read.progress(progress, None)
            if done:
                self.results.update(self.host_read.results)
                self.native_statuses.update(self.host_read.native_statuses)
                self.host_read = None
        for key, block in tuple(self.gpu_blocks.items()):
            done, block_work = self._progress_block(progress, block)
            work |= block_work
            if done:
                del self.gpu_blocks[key]
        done = self.host_read is None and not self.gpu_blocks
        if (
            not done
            and self.abandon_deadline is not None
            and self.clock() >= self.abandon_deadline
            and not self.uncertain
        ):
            self.uncertain = True
            self._report_memory(progress, "uncertain")
            progress._completed_backlog.append(
                replace(
                    self,
                    results=dict(self.results),
                    native_statuses=dict(self.native_statuses),
                    completion_snapshot=True,
                )
            )
            work = True
        if done:
            self._release_remote()
            if self.uncertain:
                self._report_memory(progress, "quiesced")
        return done, work

    def _progress_block(
        self, progress: _KVCRProgress, block: _StagedBlock
    ) -> tuple[bool, bool]:
        if block.transfer_id is not None:
            block.copy_failed |= self.canceled
            outcome = progress.poll_transfer(block.transfer_id, require_completion=True)
            if outcome is None:
                return False, False
            block.transfer_id = None
            self._finish_block(block, outcome[0] and not block.copy_failed)
            return True, True
        if block.read is None:
            if self.canceled:
                self._finish_block(block, False)
                return True, True
            slot = self.backend._staging.acquire()
            if slot is None:
                return False, False
            block.slot = slot
            source = self.backend._staging.descriptor(slot)
            objects = [
                {
                    "namespace": self.backend._config.namespace,
                    "key": _encode_key(block.key),
                    "buffer": (source.addr, source.size, 0),
                }
            ]
            if self.remote_peer is not None:
                objects[0]["location_hints"] = [
                    self.backend.owner,
                    self.remote_peer.owner,
                ]
            block.read = _NativeBatchOp(
                op_id=self.op_id,
                keys=frozenset((block.key,)),
                backend=self.backend,
                kind="load",
                objects=tuple(objects),
                deadline=self.deadline,
                clock=self.clock,
            )
        if self.canceled and not block.read.canceled:
            block.read.close(progress)
        done, work = block.read.progress(progress, None)
        if not done:
            return False, work
        self.native_statuses.update(block.read.native_statuses)
        result = block.read.results[block.key]
        if (
            result.status is not OpEntryStatus.SUCCESS
            or self.canceled
            or self.clock() >= self.deadline
        ):
            self._finish_block(block, False)
            return True, True
        if block.slot is None:
            raise RuntimeError("NIXL SSD Pooling staged read lost its slot")
        source = self.backend._staging.descriptor(block.slot)
        try:
            block.transfer_id, submitted = progress.submit_transfer(
                "READ",
                [block.destination],
                [source],
                remote_side_agent=progress.nixl_agent_name,
            )
            block.copy_failed = not submitted
        except Exception:
            logger.warning("NIXL SSD Pooling GPU copy could not start", exc_info=True)
            self._finish_block(block, False)
            return True, True
        return False, True

    def _finish_block(self, block: _StagedBlock, success: bool) -> None:
        self.results[block.key] = OpEntryResult(
            OpEntryStatus.SUCCESS if success else OpEntryStatus.FAILED
        )
        if block.slot is not None:
            self.backend._staging.release(block.slot)
            block.slot = None

    def close(self, progress: _KVCRProgress) -> bool:
        self.canceled = True
        # Progress is still responsible for draining accepted accesses and
        # returning their slots. No new stage can start after cancellation.
        if self.host_read is not None:
            self.host_read.close(progress)
        for block in self.gpu_blocks.values():
            if block.read is not None:
                block.read.close(progress)
        done = self.host_read is None and not self.gpu_blocks
        if done:
            self._release_remote()
        return done


class _SsdPoolingG3:
    def __init__(
        self,
        kvcr: "_KVCRCore",
        config: SsdPoolingG3Options,
        block_size: int,
        *,
        source_only: bool = False,
        index_region: dict[str, object] | None = None,
        assignment: object | None = None,
    ) -> None:
        self._kvcr = kvcr
        self._config = config
        self._native_config = _validate_options(config, block_size)
        if source_only and any(
            disk.get("create", False) for disk in self._native_config["disks"]
        ):
            raise ValueError(
                "source-only NIXL SSD Pooling G3 must reopen existing media"
            )
        self.block_size_bytes = block_size
        # Allocate before either Agent can register caller memory. This is
        # deliberately absent from cache catalogs and peer metadata.
        self._source_only = source_only
        self._index_region = index_region
        self._assignment = assignment
        self._staging = (
            None if source_only else _StagingPool(block_size, config.gpu_staging_slots)
        )
        self.lifetime = uuid.uuid4().hex
        self.owner = str(self._native_config["name"]) + ":" + self.lifetime
        if len(self.owner.encode()) > 512:
            raise ValueError(
                "NIXL SSD Pooling G3 owner name with lifetime exceeds 512 bytes"
            )
        self.fingerprint = hashlib.sha256(
            f"{config.namespace}:{block_size}".encode("ascii")
        ).hexdigest()
        self._handoff = _CallbackHandoff(
            config.callback_queue_capacity,
            config.callback_enqueue_timeout_ms / 1000,
            self.lifetime,
        )
        self._peers = _PeerDirectory(
            config.remote_peer_capacity,
            self.fingerprint,
            clock=getattr(kvcr, "_clock", time.monotonic),
            timeout=getattr(kvcr.config, "operation_timeout_ms", 30000) / 1000,
        )
        self._agent: _Agent | None = None
        self._storage_ownership = _StorageOwnership()
        self._initialization_attempted = False
        self._closing = False
        self._registrations: list[_HostRegion] = []
        self._registration_pending = False
        self._handles: set[int] = set()
        self._max_inflight = int(self._native_config.get("max_inflight", 64))
        self._initialized = False
        self._stream_invalidated = False
        self._unobserved_stores: set[BlockKey] = set()
        self._active: dict[_OpId, _NativeTransferOp] = {}
        self._completed_stores: list[_NativeTransferOp] = []
        self._next_read_id = 0
        self._sequence = 0
        self._observer: Callable[[BlockKey, "_BlockRecord"], None] | None = None
        self.endpoint: dict[str, object] | None = None

    @property
    def agent(self) -> _Agent:
        if self._agent is None:
            raise RuntimeError("NIXL SSD Pooling G3 Agent is not initialized")
        return self._agent

    def initialize_progress(self, progress: _KVCRProgress) -> None:
        if self._initialization_attempted or self._closing:
            raise RuntimeError(
                "NIXL SSD Pooling G3 Agent lifetime cannot be initialized twice"
            )
        self._initialization_attempted = True
        config = dict(self._native_config)
        config.update(
            name=self.owner,
            key_change_callback=self._handoff,
            placement_policy={"type": "ALWAYS_LOCAL"},
            replay_existing_keys=False,
            require_existing_v2=not any(
                disk.get("create", False) for disk in self._native_config["disks"]
            ),
            require_new_media=all(
                disk.get("create", False) for disk in self._native_config["disks"]
            ),
        )
        try:
            self._storage_ownership.acquire(config["disks"])
            if self._assignment is not None:
                from ...guard_ssd import verify_assignment

                verify_assignment(self._assignment, config["disks"])
            agent_class = import_module("nixl.ssd_pooling").Agent
            self._agent = (
                agent_class(config, index_region=self._index_region)
                if self._index_region is not None
                else agent_class(config)
            )
            self._storage_ownership.attach_created_media()
            seen: set[tuple[int, int]] = set()
            for regions in () if self._source_only else self._kvcr._memory_regions:
                for region in regions.values():
                    if region.mem_type != "DRAM":
                        continue
                    extent = region.size + (region.count - 1) * (
                        region.stride or region.size
                    )
                    identity = (region.addr, extent)
                    if identity in seen:
                        continue
                    self._registrations.append(
                        (region.addr, extent, 0, self._native_config.get("numa_node"))
                    )
                    seen.add(identity)
            if self._staging is not None:
                self._registrations.append(
                    (
                        self._staging.address,
                        self._staging.size,
                        0,
                        self._native_config.get("numa_node"),
                    )
                )
            # Even failure may leave native registrations after uncertain rollback.
            # Retain all possible extents until Agent.close succeeds.
            self._registration_pending = True
            self.agent.register_memory(list(self._registrations))
            if progress is not None:
                self.register_staging_progress(progress)
            # Transfer metadata is exported only after registration.
            info = dict(self.agent.info())
            self.endpoint = {name: info[name] for name in ("transfer",) if name in info}
            self._peers.agent = self.agent
            self._peers.capability = (
                {
                    "version": 1,
                    "owner": self.owner,
                    "lifetime": self.lifetime,
                    "fingerprint": self.fingerprint,
                    "endpoint": self.endpoint,
                }
                if "transfer" in info
                else None
            )
            self._initialized = True
        except Exception as exc:
            raise RuntimeError(
                "NIXL SSD Pooling G3 Agent startup/registration failed"
            ) from exc

    def register_staging_progress(self, progress: _KVCRProgress) -> None:
        if self._staging is None:
            return
        registration = progress.nixl_agent.get_reg_descs(
            [(self._staging.address, self._staging.size, 0, "")], mem_type="DRAM"
        )
        progress._memory_registrations.append(registration)
        progress.nixl_agent.register_memory(registration)

    def is_quiescent(self) -> bool:
        return (
            self._agent is None
            and not self._registration_pending
            and not self._registrations
            and not self._handles
            and not self._storage_ownership.active
        )

    def close_progress(self) -> None:
        self._closing = True
        if self._agent is None:
            self._storage_ownership.close()
            return
        if self._handles:
            raise RuntimeError(
                "NIXL SSD Pooling G3 cannot retire memory with retained handles"
            )
        # Agent.close retires its caller registrations and internal staging.
        # Keep every candidate extent and the storage fence if close fails.
        self.agent.close()
        self._registration_pending = False
        self._registrations.clear()
        self._agent = None
        self._storage_ownership.close()

    def close_main(self) -> None:
        if not self.is_quiescent():
            raise RuntimeError("NIXL SSD Pooling G3 memory is still owned by Agent")
        progress = getattr(self._kvcr, "_progress", None)
        if isinstance(progress, _KVCRProgress) and not progress.is_quiescent():
            raise RuntimeError(
                "NIXL SSD Pooling staging memory is still owned by KVCR NIXL"
            )
        for op in tuple(self._active.values()):
            if op.transfer_kind == "store":
                self._kvcr._release_local_dram_sources(op.op_id)
                for key in op.keys:
                    self._kvcr._local_dram._pools.abandon_capacity_eviction(key)
            self._kvcr._remove_block_dependencies(op)
        self._active.clear()
        self._completed_stores.clear()
        self._unobserved_stores.clear()
        # Agent.close has joined callback delivery. Discard its final queued
        # observations rather than advertising residency during shutdown.
        while True:
            try:
                self._handoff.queue.get_nowait()
            except queue.Empty:
                break
        self._peers.clear()
        if self._staging is not None:
            self._staging.close()

    def observe_residency(
        self, observer: Callable[[BlockKey, "_BlockRecord"], None]
    ) -> None:
        self._observer = observer

    def notify_residency(self, key: BlockKey, record: "_BlockRecord") -> None:
        if self._observer is not None:
            self._observer(key, record)

    def refresh_recency(self, key: BlockKey) -> None:
        pass

    def local_contains(self, key: BlockKey) -> bool | None:
        encoded = _encode_key(key)
        if encoded is None:
            return False
        agent = self._agent
        if self._closing or agent is None or not self._initialized:
            return None
        try:
            return agent.local_contains(self._config.namespace, encoded)
        except RuntimeError:
            if self._closing:
                return None
            raise

    def _residency(self, key: BlockKey) -> _NativeResidency | None:
        record = self._kvcr._block_record_map.get(key)
        if record is not None and isinstance(record.g3, _NativeResidency):
            return record.g3
        return None

    def is_ready(self, key: BlockKey) -> bool:
        residency = self._residency(key)
        return (
            self._initialized
            and not self._closing
            and not self._handoff.incomplete.is_set()
            and residency is not None
            and residency.sequence > 0
        )

    def resolve_eviction(
        self,
        meta: BlockMeta,
        source: CacheTier,
        decision: PlacementDecision,
        deadline: float,
    ) -> tuple[PlacementDecision, bool]:
        if source is not CacheTier.LOCAL_G2 or decision != (
            PlacementAction.MOVE_TO,
            CacheTier.G3,
        ):
            return decision, False
        if self._source_only:
            return (PlacementAction.KEEP, None), False
        key = meta.block_key
        if (
            not self._initialized
            or self._handoff.incomplete.is_set()
            or ("g3_store", key) in self._active
        ):
            return (PlacementAction.KEEP, None), False
        membership = self.local_contains(key)
        if membership is None:
            return (PlacementAction.KEEP, None), False
        if key in self._unobserved_stores:
            return (PlacementAction.KEEP, None), False
        if membership:
            return (PlacementAction.DROP, None), False
        op_id = ("g3_store", key)
        sources = self._kvcr._claim_local_dram_sources(op_id, (key,))
        if key not in sources:
            return (PlacementAction.KEEP, None), False
        if _encode_key(key) is None:
            self._recover_store(key, "key is ineligible for NIXL SSD Pooling G3")
            self._kvcr._local_dram._pools.retire_sources((key,))
            self._kvcr._release_local_dram_sources(op_id)
            return (PlacementAction.KEEP, None), False
        try:
            ref = self._kvcr._local_dram._pools.source_refs(sources[key], [0])[0]
            self._start_transfer("store", key, {key: ref}, deadline)
        except Exception:
            logger.warning("NIXL SSD Pooling G3 store could not start", exc_info=True)
            try:
                self._recover_store(key, "NIXL SSD Pooling store could not start")
                self._kvcr._local_dram._pools.retire_sources((key,))
            finally:
                self._kvcr._release_local_dram_sources(op_id)
                self._kvcr._local_dram._pools.abandon_capacity_eviction(key)
            return (PlacementAction.KEEP, None), False
        return (PlacementAction.KEEP, None), True

    def start_fill(
        self,
        op_handle: OpHandle,
        blocks: dict[BlockKey, _TransferRef],
        deadline: float,
        *,
        hint: "_OwnershipHint | None" = None,
    ) -> frozenset[BlockKey]:
        return self._start_read("fill", op_handle, blocks, deadline, hint=hint)

    def start_deliver(
        self,
        op_handle: OpHandle,
        blocks: dict[BlockKey, _TransferRef],
        deadline: float,
        *,
        hint: "_OwnershipHint | None" = None,
    ) -> frozenset[BlockKey]:
        return self._start_read("deliver", op_handle, blocks, deadline, hint=hint)

    @property
    def supports_peer_reads(self) -> bool:
        return (
            self._peers.capability is not None
            and not self._source_only
            and not self._closing
        )

    def _hint_endpoint(self, hint: "_OwnershipHint | None") -> str | None:
        if hint is None or hint.failed or hint.source is None:
            return None
        control = getattr(self._kvcr, "framework_control", None)
        return (
            hint.source if hint.source != getattr(control, "endpoint", None) else None
        )

    def poll_peer_control(self, messages: Collection[bytes]) -> bool:
        import msgspec

        work = bool(messages)
        for message in messages:
            try:
                payload = msgspec.msgpack.decode(message)
            except (TypeError, msgspec.DecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            endpoint = payload.get("sender_control_endpoint")
            if not isinstance(endpoint, str) or not endpoint:
                continue
            local_endpoint = payload.get("source_control_endpoint")
            if local_endpoint is not None and (
                not isinstance(local_endpoint, str)
                or not 1 <= len(local_endpoint) <= 2048
            ):
                continue
            incarnation = payload.get("sender_incarnation")
            if "g3_request" in payload:
                reply = self._peers.reply(endpoint, incarnation, payload["g3_request"])
                if reply is not None:
                    self._send_peer_control(
                        endpoint, {"g3_reply": reply}, local_endpoint=local_endpoint
                    )
            else:
                result = self._peers.receive(endpoint, incarnation, payload)
                if result.response is not None:
                    self._send_peer_control(
                        endpoint, result.response, local_endpoint=local_endpoint
                    )
        for endpoint, payload in self._peers.poll():
            self._send_peer_control(endpoint, payload)
            work = True
        return work

    def request_peer(self, endpoint: str, *, refresh: bool) -> None:
        if not refresh:
            peer = self._peers.current.get(endpoint)
            if peer is not None and peer.ready:
                return
        request = self._peers.begin(endpoint)
        if request is not None:
            self._send_peer_control(endpoint, {"g3_request": request})

    def _send_peer_control(
        self,
        endpoint: str,
        payload: dict[str, object],
        *,
        local_endpoint: str | None = None,
    ) -> None:
        import msgspec

        control = self._kvcr._g3_control
        if control is None:
            return
        envelope = {
            "type": "kvcr_g3",
            "sender_control_endpoint": local_endpoint or control.endpoint,
            "source_control_endpoint": endpoint,
            "sender_incarnation": self.lifetime,
            **payload,
        }
        try:
            control.send(endpoint, msgspec.msgpack.encode(envelope))
        except Exception:
            logger.warning("NIXL SSD Pooling peer control send failed", exc_info=True)

    def _start_read(
        self,
        kind: Literal["fill", "deliver"],
        op_handle: OpHandle,
        blocks: dict[BlockKey, _TransferRef],
        deadline: float,
        *,
        hint: "_OwnershipHint | None" = None,
        retry_misses: Callable[[Collection[BlockKey]], Collection[BlockKey]]
        | None = None,
    ) -> frozenset[BlockKey]:
        if self._source_only:
            return frozenset()
        blocks = {
            key: refs[0] if isinstance(refs, (list, tuple)) else refs
            for key, refs in blocks.items()
            if not isinstance(refs, (list, tuple)) or len(refs) == 1
        }
        remote_endpoint = self._hint_endpoint(hint)
        local: dict[BlockKey, _TransferRef] = {}
        remote: dict[BlockKey, _TransferRef] = {}
        for key, ref in blocks.items():
            if _encode_key(key) is None:
                continue
            membership = self.local_contains(key)
            if membership is False and remote_endpoint is None:
                continue
            local_candidate = membership is True or (
                membership is None and remote_endpoint is None
            )
            try:
                descriptor = self._kvcr._address_descriptor(ref)
            except (ValueError, RuntimeError):
                continue
            allowed = ("DRAM",) if kind == "fill" else ("DRAM", "VRAM")
            if (
                descriptor.mem_type in allowed
                and descriptor.size == self.block_size_bytes
            ):
                (local if local_candidate else remote)[key] = ref
        if not (local or remote) or self._kvcr._clock() >= deadline or self._closing:
            return frozenset()
        # Local service must not wait for an unresolved advisory peer. Keep
        # unknown remote keys in a separate native operation, sharing only the
        # caller's public completion handle.
        admitted: set[BlockKey] = set()
        for batch in (local, remote):
            if not batch:
                continue
            try:
                self._start_transfer(
                    kind,
                    op_handle,
                    batch,
                    deadline,
                    remote_endpoint=remote_endpoint,
                    known_local=batch is local,
                    retry_misses=retry_misses,
                )
            except (ValueError, RuntimeError):
                logger.warning(
                    "NIXL SSD Pooling G3 read could not start", exc_info=True
                )
            else:
                admitted.update(batch)
        return frozenset(admitted)

    def _start_transfer(
        self,
        kind: Literal["store", "fill", "deliver"],
        identifier: BlockKey | OpHandle,
        blocks: dict[BlockKey, _TransferRef],
        deadline: float,
        *,
        remote_endpoint: str | None = None,
        known_local: bool = False,
        retry_misses: Callable[[Collection[BlockKey]], Collection[BlockKey]]
        | None = None,
    ) -> None:
        if remote_endpoint is not None:
            from ..backend import _PeerMetadataRequest

            self._kvcr._progress.submit(
                _PeerMetadataRequest(
                    remote_endpoint,
                    refresh=not known_local,
                )
            )
        objects: list[_Object] = []
        gpu_blocks: dict[BlockKey, _StagedBlock] = {}
        for key, ref in blocks.items():
            descriptor = self._kvcr._address_descriptor(ref)
            encoded = _encode_key(key)
            if (
                encoded is None
                or descriptor.mem_type
                not in (("DRAM", "VRAM") if kind == "deliver" else ("DRAM",))
                or descriptor.size != self.block_size_bytes
            ):
                raise ValueError(
                    "NIXL SSD Pooling G3 requires a whole host block "
                    "and an eligible key"
                )
            if descriptor.mem_type == "VRAM":
                gpu_blocks[key] = _StagedBlock(key, descriptor)
                continue
            objects.append(
                {
                    "namespace": self._config.namespace,
                    "key": encoded,
                    "buffer": (descriptor.addr, descriptor.size, 0),
                }
            )
        if kind == "store":
            op_id = ("g3_store", identifier)
        else:
            self._next_read_id += 1
            op_id = (f"g3_{kind}", self._next_read_id)
        operation_type = _StagedDeliveryOp if gpu_blocks else _NativeTransferOp
        op = operation_type(
            op_id=op_id,
            completion_handle=identifier if kind != "store" else None,
            keys=frozenset(blocks),
            backend=self,
            kind="store" if kind == "store" else "load",
            objects=tuple(objects),
            deadline=deadline,
            clock=self._kvcr._clock,
            transfer_kind=kind,
            started_at=self._kvcr._timer(),
            remote_endpoint=remote_endpoint,
            known_local=known_local,
            retry_misses=retry_misses,
            source_sequences={
                key: residency.sequence
                for key in blocks
                if (residency := self._residency(key)) is not None
            },
        )
        if isinstance(op, _StagedDeliveryOp):
            op.host_read = (
                _NativeBatchOp(
                    op_id=op.op_id,
                    keys=frozenset(_decode_key(obj["key"]) for obj in objects),
                    backend=self,
                    kind="load",
                    objects=tuple(objects),
                    deadline=deadline,
                    clock=self._kvcr._clock,
                )
                if objects
                else None
            )
            op.gpu_blocks = gpu_blocks
        if kind == "deliver":
            op.memory_refs = tuple(blocks.values())
            op.lifecycle_handle = self._kvcr._next_fill_handle
            self._kvcr._next_fill_handle -= 1
            config = self._kvcr.config
            op.abandon_deadline = (
                deadline
                + (config.abandon_timeout_ms - config.operation_timeout_ms) / 1000
            )
        elif kind == "fill" and retry_misses is not None:
            # The caller can fail at its deadline while the fill still owns its slot.
            op.abandon_deadline = deadline
        if op.op_id in self._active:
            raise RuntimeError("duplicate native G3 operation")
        self._active[op.op_id] = op
        self._kvcr._add_block_dependencies(op, new_operation=True)
        try:
            self._kvcr._progress.submit(op)
        except Exception:
            self._active.pop(op.op_id)
            self._kvcr._remove_block_dependencies(op)
            raise

    def _recover_store(self, key: BlockKey, reason: str) -> None:
        record = self._kvcr._block_record_map[key]
        self._kvcr._policy.decide_recovery(
            self._kvcr._block_meta(key, record, self.block_size_bytes),
            PlacementFailure(
                attempted=(PlacementAction.MOVE_TO, CacheTier.G3),
                source=CacheTier.LOCAL_G2,
                reason=reason,
                failure_count=1,
            ),
        )

    def _finish_transfer(self, op: _NativeTransferOp) -> None:
        successful = [
            key
            for key, result in op.results.items()
            if result.status is OpEntryStatus.SUCCESS
        ]
        self._kvcr._record_transfer(
            f"g3_{op.transfer_kind}",
            op.started_at,
            len(successful) == len(op.keys),
            len(successful),
            len(successful) * self.block_size_bytes,
        )
        if op.retry_misses is not None and not op.uncertain:
            if len(successful) == len(op.keys):
                outcome = "success"
            elif successful:
                outcome = "partial"
                self._kvcr._record_transfer_counters(
                    f"g3_{op.transfer_kind}",
                    len(successful),
                    len(successful) * self.block_size_bytes,
                )
            else:
                outcome = "failed"
            self._kvcr._record_duration("hint_ssd_read", op.started_at, outcome)
        if op.transfer_kind == "store":
            stream_incomplete = self._handoff.incomplete.is_set()
            if stream_incomplete or (successful and not op.store_observed):
                if not stream_incomplete:
                    logger.warning(
                        "NIXL SSD Pooling G3 store observation timed out for key %s",
                        successful[0].hex(),
                    )
                if not stream_incomplete:
                    self._unobserved_stores.update(successful)
                for key in op.keys:
                    self._kvcr._local_dram._pools.abandon_capacity_eviction(key)
                self._kvcr._release_local_dram_sources(op.op_id)
                return
            if any(
                not self.is_ready(key) or self.local_contains(key) is not True
                for key in successful
            ):
                for key in op.keys:
                    self._kvcr._local_dram._pools.abandon_capacity_eviction(key)
                self._kvcr._release_local_dram_sources(op.op_id)
                return
            try:
                for key in op.keys - set(successful):
                    self._recover_store(key, "NIXL SSD Pooling store failed")
                self._kvcr._local_dram._pools.retire_sources(op.keys)
            finally:
                self._kvcr._release_local_dram_sources(op.op_id)
            return
        for key, status in op.native_statuses.items():
            if status != "SUCCESS":
                logger.warning(
                    "NIXL SSD Pooling G3 load %s for key %s", status, key.hex()
                )
                if (
                    status == "NOT_FOUND"
                    and key not in op.removed_keys
                    and (residency := self._residency(key)) is not None
                    and residency.sequence == op.source_sequences.get(key)
                ):
                    self._remove_observation(key)
        retried = ()
        if op.retry_misses is not None and not op.canceled and not op.uncertain:
            # Terminal native results have released the handle and any staging.
            misses = [
                key
                for key, status in op.native_statuses.items()
                if status == "NOT_FOUND"
            ]
            if misses:
                retried = op.retry_misses(misses)
        if op.transfer_kind == "fill":
            for key in op.keys.difference(retried):
                self._kvcr._complete_local_dram_fill((key,), success=key in successful)
        else:
            if successful:
                self._kvcr._record_access(successful)
            if not op.uncertain:
                if op.completion_handle is None:
                    raise RuntimeError(
                        "NIXL SSD Pooling delivery lost its completion handle"
                    )
                results = (
                    {
                        key: result
                        for key, result in op.results.items()
                        if key not in retried
                    }
                    if retried
                    else op.results
                )
                if results:
                    self._kvcr._complete(op.completion_handle, results)

    def _admit_g3(self, key: BlockKey, record: "_BlockRecord") -> None:
        from ...backends.local_dram_pools import _LocalDramState

        meta = self._kvcr._block_meta(key, record, self.block_size_bytes)
        if record.local_dram is not None and record.local_dram.state in (
            _LocalDramState.FILLING,
            _LocalDramState.DISCARDING,
        ):
            import msgspec

            meta = msgspec.structs.replace(
                meta, resident_tiers=meta.resident_tiers - {CacheTier.LOCAL_G2}
            )
            self._kvcr._policy.on_ingest(meta, CacheTier.G3)
        else:
            self._kvcr._on_ingest(meta, CacheTier.G3)

    def _install_observation(self, key: BlockKey, event: _Event) -> None:
        self._unobserved_stores.discard(key)
        record = self._kvcr._block_record(key)
        previous = self._residency(key)
        record.g3 = _NativeResidency(event["sequence"])
        self.notify_residency(key, record)
        if previous is None:
            self._admit_g3(key, record)
            self._kvcr._publish_inventory((key,), CacheTier.G3, removed=False)
        if store := self._active.get(("g3_store", key)):
            store.store_observed = True

    def _remove_observation(self, key: BlockKey) -> None:
        record = self._kvcr._block_record_map.get(key)
        if record is None or not isinstance(record.g3, _NativeResidency):
            return
        advertised = record.g3.sequence > 0
        record.g3 = None
        self.notify_residency(key, record)
        from ...backends.local_dram_pools import _LocalDramState

        meta = self._kvcr._block_meta(key, record, self.block_size_bytes)
        if record.local_dram is not None and record.local_dram.state in (
            _LocalDramState.FILLING,
            _LocalDramState.DISCARDING,
        ):
            import msgspec

            meta = msgspec.structs.replace(
                meta, resident_tiers=meta.resident_tiers - {CacheTier.LOCAL_G2}
            )
            self._kvcr._policy.on_remove(meta)
        else:
            self._kvcr._on_remove(meta)
        if advertised:
            self._kvcr._publish_inventory((key,), CacheTier.G3, removed=True)
        self._kvcr._prune_block_record(key)

    def _complete_transfer(self, op: _NativeTransferOp) -> None:
        if self._active.pop(op.op_id, None) is not op:
            raise RuntimeError("unknown completed native G3 operation")
        try:
            self._finish_transfer(op)
        finally:
            self._kvcr._remove_block_dependencies(op)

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
                if type(sequence) is int and sequence <= self._sequence:
                    continue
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
                    self._install_observation(key, event)
                elif event.get("kind") == "REMOVED":
                    for op in self._active.values():
                        if op.transfer_kind != "store" and key in op.keys:
                            op.removed_keys.add(key)
                    self._remove_observation(key)
                else:
                    self._handoff.incomplete.set()
                    break
        if self._handoff.incomplete.is_set() and not self._stream_invalidated:
            self._stream_invalidated = True
            self._unobserved_stores.clear()
            observed = tuple(
                key
                for key, record in self._kvcr._block_record_map.items()
                if isinstance(record.g3, _NativeResidency)
            )
            if observed:
                logger.error(
                    "NIXL SSD Pooling G3 callback stream incomplete; "
                    "invalidating local observations"
                )
            for key in observed:
                self._remove_observation(key)
        if self._completed_stores:
            completed_stores = self._completed_stores
            self._completed_stores = []
            for op in completed_stores:
                if (
                    op.store_observed
                    or self._handoff.incomplete.is_set()
                    or op.clock() >= op.deadline
                ):
                    self._complete_transfer(op)
                else:
                    self._completed_stores.append(op)
        unhandled = []
        for item in items:
            if not isinstance(item, _NativeTransferOp) or item.backend is not self:
                unhandled.append(item)
                continue
            if item.completion_snapshot:
                if item.retry_misses is not None:
                    self._kvcr._record_duration(
                        "hint_ssd_read", item.started_at, "uncertain"
                    )
                if item.transfer_kind == "fill":
                    self._kvcr._discard_local_dram_fill(
                        item.keys, failures=dict.fromkeys(item.keys, _TIMEOUT_RESULT)
                    )
                    continue
                if item.completion_handle is None:
                    raise RuntimeError(
                        "NIXL SSD Pooling delivery lost its completion handle"
                    )
                self._kvcr._complete(
                    item.completion_handle,
                    {
                        key: item.results.get(key, OpEntryResult(OpEntryStatus.FAILED))
                        for key in item.keys
                    },
                )
                continue
            if (
                item.transfer_kind == "store"
                and not item.store_observed
                and not self._handoff.incomplete.is_set()
                and item.clock() < item.deadline
                and any(result.success for result in item.results.values())
            ):
                # The native result can precede its callback. Publish the
                # replacement residency before dropping the source so the
                # framework can carry its event metadata across the move.
                self._completed_stores.append(item)
                continue
            self._complete_transfer(item)
        return unhandled

    def telemetry_state(self) -> dict[str, int]:
        return {
            "g3_callback_batches": self._handoff.queue.qsize(),
            "g3_native_handles": len(self._handles),
            "g3_staging_leased": self._staging.leased if self._staging else 0,
            "g3_staging_bytes": self._staging.size if self._staging else 0,
            "g3_remote_peers": len(self._peers.current) + len(self._peers.retired),
        }

    def adopt_recovery_records(
        self, records: Mapping[BlockKey, "_BlockRecord"]
    ) -> None:
        for key, record in records.items():
            observation = self._residency(key)
            # Carry live callback metadata across G2 adoption. Only native
            # membership can establish SSD readability after restart.
            record.g3 = (
                observation
                if observation is not None and observation.sequence > 0
                else None
            )

    def rank_recovered(self, records: Mapping[BlockKey, "_BlockRecord"]) -> None:
        pass


def _create_backend(
    kvcr: "_KVCRCore", config: SsdPoolingG3Options, block_size_bytes: int
) -> _SsdPoolingG3:
    _check_available()
    return _SsdPoolingG3(kvcr, config, block_size_bytes)
