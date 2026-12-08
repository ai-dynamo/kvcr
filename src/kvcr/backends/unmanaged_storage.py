# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared G4 storage and asynchronous G2 eviction writes through NIXL."""

import hashlib
import logging
import os
import stat
import threading
import time
import traceback
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nixl import nixl_agent, nixl_agent_config, nixlBackendError

from ..config import G4DocaMemosOptions, G4ObjectOptions, G4Options
from ..identity import KV_VERSION, MAX_BLOCK_KEY_BYTES, SharedBlockId
from ..runtime.progress import (
    _FAILED_RESULT,
    _SUCCESS_RESULT,
    _KVCRProgress,
    _MemDescriptor,
    _TransferRef,
)
from ..types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    OpEntryResult,
    OpHandle,
    PlacementAction,
    PlacementFailure,
)

if TYPE_CHECKING:
    from ..runtime.core import _KVCRCore

logger = logging.getLogger(__name__)
_G4_MOVE = (PlacementAction.MOVE_TO, CacheTier.G4)
_POLL_INTERVAL = 0.001


def _is_mount_point(path: Path, info: os.stat_result) -> bool:
    """True if ``path``, whose stat is ``info``, is the root of a mount.

    One stat of the parent instead of ``os.path.ismount``, which resolves
    every component of the path.
    """
    try:
        parent = os.stat(os.path.join(path, ".."))
    except OSError:
        return False
    return info.st_dev != parent.st_dev or info.st_ino == parent.st_ino


def _make_block_dir(root: Path, directory: Path) -> bool:
    """Create ``directory`` below ``root``; True if anything was created.

    One mkdir for the common case, where every level already exists. ``root``
    itself is never created, so a root that vanished with its mount fails here
    instead of being recreated on the local disk.
    """
    try:
        directory.mkdir()
    except FileExistsError:
        return False
    except FileNotFoundError:
        current = root
        for part in directory.relative_to(root).parts:
            current = current / part
            current.mkdir(exist_ok=True)
    return True


class _BlockDirCache:
    """Block directories this process has already created or found.

    ``_make_block_dir`` costs one ``mkdir`` per write even when the directory
    is already there, because a call that fails with ``EEXIST`` cannot be
    served from a cache. On a local disk that is free, but on network storage
    it is a round trip: measured at ~395us against ~4us for a cached lookup on
    NFS. Remembering the directories this process has seen removes the call
    from every write after the first to a given directory.

    The default layout has 65,536 leaves per prefix, version and block size, so
    the cache holds a whole namespace. Past ``limit`` it starts again rather
    than evicting one entry at a time: a forgotten directory costs one extra
    ``mkdir``, not a wrong answer.

    Set operations are atomic under the GIL, so write lanes share one cache
    without a lock. Two lanes may create the same directory at once; the loser
    sees ``EEXIST`` and reports that it created nothing, which is correct.
    """

    def __init__(self, limit: int = 1 << 16) -> None:
        self._seen: set[str] = set()
        self._limit = limit

    def ensure(self, root: Path, directory: Path) -> bool:
        """Create ``directory`` unless it is already known. True if created."""
        name = str(directory)
        if name in self._seen:
            return False
        created = _make_block_dir(root, directory)
        seen = self._seen
        if len(seen) >= self._limit:
            seen.clear()
        seen.add(name)
        return created

    def forget(self) -> None:
        """Drop every entry, for a root that is no longer the probed one."""
        self._seen.clear()


def _piece_key(key: BlockKey, index: int, label: str) -> BlockKey:
    """Storage key of slot ``index`` of a block that spans several pool slots.

    Slot 0 keeps the block's own key, so a block of one slot is named as before and
    a presence check for the key finds slot 0. Later slots append their position and
    pool, so a fetch that lays the block out differently finds nothing instead of
    reading one slot's bytes into another.
    """
    if index == 0:
        return key
    pool = label.partition(":")[0]
    derived = BlockKey(key + b"\x00" + f"{index}:{pool}".encode())
    if len(derived) > MAX_BLOCK_KEY_BYTES:
        raise ValueError("block key is too long to name its slots")
    return derived


@dataclass(frozen=True)
class _Write:
    key: BlockKey
    source: _MemDescriptor
    deadline: float
    started: float | None
    # The block's later slots, each stored as its own object under its _piece_key().
    rest: tuple[tuple[BlockKey, _MemDescriptor], ...] = ()

    @property
    def size(self) -> int:
        """Size of slot 0: the size the block's own key is stored under."""
        return self.source.size

    @property
    def bytes(self) -> int:
        return self.source.size + sum(source.size for _name, source in self.rest)


@dataclass
class _WriteLane:
    agent: Any
    executor: ThreadPoolExecutor
    capacity: int
    g2_registrations: dict[str, Any] = field(default_factory=dict)
    framework_registrations: list[tuple[str, Any]] = field(default_factory=list)
    batch: tuple[_Write, ...] = ()
    future: Future[set[BlockKey]] | None = None


class _G4:
    def __init__(
        self, options: G4Options, agent_name: str, kvcr: "_KVCRCore | None" = None
    ) -> None:
        if type(agent_name) is not str or not agent_name:
            raise ValueError("G4 agent name must be non-empty")
        self._config = options
        # Pools may differ in block size. A block's name includes its size, so G4
        # keeps one reader per distinct size and sizes each block individually.
        self._block_sizes: tuple[int, ...] = (
            tuple(dict.fromkeys(size for _name, size in kvcr.pool_layouts))
            if kvcr is not None
            else ()
        )
        self._agent_name = agent_name
        self._kvcr = kvcr
        self._agent: Any | None = None
        self._lanes: list[_WriteLane] = []
        self._queued: deque[_Write] = deque()
        self._pending: set[BlockKey] = set()
        self._direct_deposits: dict[
            OpHandle, tuple[dict[BlockKey, OpEntryResult], set[BlockKey]]
        ] = {}
        self._direct_waiters: dict[BlockKey, list[OpHandle]] = {}
        self._stopping = threading.Event()
        self._workers_closed = True
        self._file_identity: tuple[int, int] | None = None
        self._file_root_was_mount = False
        self._block_dirs = _BlockDirCache()

    def initialize_progress(self, progress: _KVCRProgress) -> None:
        # The storage probe blocks in NIXL. Running it here puts it on the progress
        # thread, inside the caller's startup_timeout_seconds wait.
        self._open_client()
        local = self._kvcr._local_dram if self._kvcr is not None else None
        if self._kvcr is None:
            return
        options = self._config
        regions = (
            local._pools.memory_regions
            if local is not None
            else self._kvcr._memory_regions[0].values()
        )
        descriptors = [
            (
                region.addr,
                region.size + (region.count - 1) * (region.stride or region.size),
                region.device_Id,
                "",
            )
            for region in regions
            if region.mem_type == "DRAM"
        ]
        backends = (
            [options.backend]
            if options.root is not None
            else [
                target.backend
                for target in (options.obj, options.memos)
                if target is not None
            ]
        )
        capacity, extra = divmod(options.max_inflight_writes, options.write_workers)
        for index in range(options.write_workers):
            lane = _WriteLane(
                self._agent
                if index == 0
                else self._create_client(f"{self._agent_name}-write{index}"),
                ThreadPoolExecutor(1, thread_name_prefix=f"kvcr-g4-write{index}"),
                min(options.max_write_batch, capacity + (index < extra)),
            )
            self._lanes.append(lane)
            self._workers_closed = False
            # Register a single G2 pool once per lane, as in g4-dev2. The
            # residency claim keeps every direct source alive until native I/O stops.
            for backend in dict.fromkeys(backends):
                if local is not None:
                    registration = lane.agent.register_memory(
                        descriptors, "DRAM", backends=[backend]
                    )
                    if registration is None:
                        raise RuntimeError(f"G4 {backend} G2 registration failed")
                    lane.g2_registrations[backend] = registration
                else:
                    for descriptor in descriptors:
                        registration = lane.agent.register_memory(
                            [descriptor], "DRAM", backends=[backend]
                        )
                        if registration is None:
                            raise RuntimeError(
                                f"G4 {backend} framework registration failed"
                            )
                        lane.framework_registrations.append((backend, registration))

    def _open_client(self) -> None:
        if self._agent is None:
            self._agent = self._create_client(self._agent_name)

    def _create_client(self, name: str) -> Any:
        obj = self._config.obj
        memos = self._config.memos
        backends: list[
            tuple[G4ObjectOptions | G4DocaMemosOptions | None, dict[str, str]]
        ] = []
        if obj is not None:
            backends.append((obj, _object_params(obj)))
        if memos is not None:
            backends.append((memos, _memos_params(memos)))
        if not backends:
            backends.append((None, _file_params(self._config)))
        agent = None
        try:
            agent = nixl_agent(name, nixl_agent_config(backends=[]))
            plugins = agent.get_plugin_list()
            for storage, params in backends:
                backend = (
                    storage.backend if storage is not None else self._config.backend
                )
                if backend not in plugins:
                    raise RuntimeError(f"NIXL {backend} plugin is not available")
                agent.create_backend(backend, params)
                self._probe_backend(agent, backend, storage, name)
            return agent
        except BaseException as error:
            # The caller keeps this exception, and its traceback keeps every frame
            # alive, including each frame's reference to the half-open agent.
            # register_memory can fail and probe.unlink can then raise; the
            # registration error stays chained and its frames keep the agent too.
            # The agent has no explicit close, so dropping those references is what
            # frees its native backend and Linux AIO context.
            _clear_exception_frames(error)
            agent = None
            raise

    def _probe_backend(
        self,
        agent: Any,
        backend: str,
        storage: G4ObjectOptions | G4DocaMemosOptions | None,
        name: str,
    ) -> None:
        if storage is not None:
            # A missing key returns None. Access and connection errors raise.
            # Query only because NIXL cannot delete an object after a write.
            key = f"{storage.prefix}/{name}_test_{uuid.uuid4().hex}"
            if isinstance(storage, G4DocaMemosOptions):
                key = hashlib.sha256(key.encode()).digest()[:16].hex()
            result = agent.query_memory([(0, 0, 0, key)], backend, "OBJ")
            if len(result) != 1:
                raise RuntimeError(f"invalid G4 {backend} probe response")
            return

        # rw,create: is NIXL path mode for open(O_CREAT), which also opens an
        # existing file. direct adds O_DIRECT. Deregister only closes the fd, so
        # the probe file is removed. NIXL cannot create exclusively, so a NIXL
        # query first refuses a pre-existing path, which is never opened or
        # removed.
        root = self._config.root
        assert root is not None
        probe = root / f"{name}_{threading.get_ident()}_test"
        if agent.query_memory([(0, 0, 0, str(probe))], backend, "FILE")[0] is not None:
            raise RuntimeError(
                f"G4 probe file {probe} already exists; refusing to reuse or "
                "remove it. Remove it if it is a stale probe file."
            )
        mode = "rw,create,direct" if self._config.use_direct_io else "rw,create"
        try:
            created = agent.register_memory(
                [(0, 0, 0, f"{mode}:{probe}")],
                "FILE",
                backends=[backend],
            )
            if created is None:
                raise RuntimeError("failed to create G4 probe file")
            if agent.deregister_memory(created, backends=[backend]) is False:
                raise RuntimeError("G4 probe registration did not close")
        finally:
            probe.unlink(missing_ok=True)
        if self._file_identity is None:
            info = root.stat()
            self._file_identity = (info.st_dev, info.st_ino)
            # An automounted root is mounted by now, so a root that is not a
            # mount point here is a plain directory and stays one.
            self._file_root_was_mount = _is_mount_point(root, info)

    def close_progress(self) -> None:
        self._stopping.set()
        active = [lane.future for lane in self._lanes if lane.future is not None]
        if active and wait(active, timeout=1).not_done:
            raise RuntimeError("G4 write workers did not quiesce")
        for lane in self._lanes:
            lane.executor.shutdown()
            while lane.framework_registrations:
                backend, registration = lane.framework_registrations[-1]
                if (
                    lane.agent.deregister_memory(registration, backends=[backend])
                    is False
                ):
                    raise RuntimeError(
                        f"G4 {backend} framework registration did not close"
                    )
                lane.framework_registrations.pop()
            for backend, registration in tuple(lane.g2_registrations.items()):
                if (
                    lane.agent.deregister_memory(registration, backends=[backend])
                    is False
                ):
                    raise RuntimeError(f"G4 {backend} G2 registration did not close")
                del lane.g2_registrations[backend]
            lane.agent = None
        self._workers_closed = True
        self._agent = None

    def is_quiescent(self) -> bool:
        return self._workers_closed

    def close_main(self) -> None:
        assert self._kvcr is not None
        self.poll_main()
        self._lanes.clear()
        self._queued.clear()
        for key in self._pending:
            if self._kvcr._local_dram is None:
                self._finish_direct(key, False)
            else:
                self._kvcr._release_local_dram_sources(("g4_store", key))
        self._pending.clear()

    def deposit_direct(
        self,
        op_handle: OpHandle,
        blocks: dict[BlockKey, list[_TransferRef]],
        expected_layout: tuple[str, ...] | None,
    ) -> None:
        """Write framework blocks in place; callers retain them until completion."""
        core = self._kvcr
        assert core is not None and core._local_dram is None
        results: dict[BlockKey, OpEntryResult] = {}
        waiting: set[BlockKey] = set()
        for key, refs in blocks.items():
            try:
                if (
                    self._stopping.is_set()
                    or expected_layout is not None
                    or len(refs) != 1
                ):
                    raise ValueError("G4 direct writes require one whole block")
                source = core._address_descriptor(refs[0])
                if source.mem_type != "DRAM" or source.size not in self._block_sizes:
                    raise ValueError("G4 direct write requires a framework DRAM block")
                SharedBlockId(
                    version=KV_VERSION,
                    block_key=key,
                    block_size_bytes=source.size,
                    prefix=self._config.prefix,
                )
            except (ValueError, TypeError):
                results[key] = _FAILED_RESULT
                continue
            if key not in self._pending:
                self._queued.append(
                    _Write(
                        key,
                        source,
                        time.monotonic() + core.config.operation_timeout_ms / 1000,
                        core._timer(),
                    )
                )
                self._pending.add(key)
            waiting.add(key)
            self._direct_waiters.setdefault(key, []).append(op_handle)
        if waiting:
            self._direct_deposits[op_handle] = (results, waiting)
        else:
            core._complete(op_handle, results)

    def _finish_direct(self, key: BlockKey, published: bool) -> None:
        assert self._kvcr is not None
        for handle in self._direct_waiters.pop(key, ()):
            results, waiting = self._direct_deposits[handle]
            results[key] = _SUCCESS_RESULT if published else _FAILED_RESULT
            waiting.remove(key)
            if not waiting:
                del self._direct_deposits[handle]
                self._kvcr._complete(handle, results)

    def resolve_eviction(
        self, meta: BlockMeta
    ) -> tuple[PlacementAction, CacheTier | None]:
        """Claim a complete G2 entry until the worker finishes publishing it."""
        core = self._kvcr
        assert core is not None and core._local_dram is not None
        key = meta.block_key
        if (
            key in self._pending
            or len(self._pending) >= self._config.max_inflight_writes
        ):
            return _G4_MOVE
        if self._stopping.is_set():
            # No spill can start now, and dropping would lose a block that is
            # still resident. Leave it to the pool to reclaim.
            return (PlacementAction.KEEP, None)
        if not core._has_complete_local(key):
            return (PlacementAction.DROP, None)
        try:
            # Validate before claiming so a bad key cannot reserve capacity.
            SharedBlockId(
                version=KV_VERSION,
                block_key=key,
                block_size_bytes=meta.size_bytes,
                prefix=self._config.prefix,
            )
        except ValueError as error:
            return self._recover(meta, str(error))
        op_id = ("g4_store", key)
        sources = core._claim_local_dram_sources(op_id, (key,))
        if key not in sources:
            return (PlacementAction.KEEP, None)
        try:
            residency = sources[key]
            refs = core._local_dram._pools.source_refs(
                residency, range(len(residency.slots))
            )
            parts = [core._address_descriptor(ref) for ref in refs]
            if (
                not parts
                or any(
                    part.mem_type != "DRAM" or part.size not in self._block_sizes
                    for part in parts
                )
                or sum(part.size for part in parts) != meta.size_bytes
            ):
                raise ValueError("G4 store sources must match their DRAM pool slots")
            rest = tuple(
                (_piece_key(key, index, ref.label), part)
                for index, (ref, part) in enumerate(zip(refs, parts))
                if index
            )
            self._queued.append(
                _Write(
                    key,
                    parts[0],
                    time.monotonic() + core.config.operation_timeout_ms / 1000,
                    core._timer(),
                    rest,
                )
            )
            self._pending.add(key)
        except Exception:
            core._release_local_dram_sources(op_id)
            logger.warning("Could not prepare G4 spill", exc_info=True)
            return self._recover(meta, "could not prepare G4 spill")
        return _G4_MOVE

    def poll_main(self) -> None:
        for lane in self._lanes:
            future = lane.future
            if future is None or not future.done():
                continue
            try:
                published = future.result()
            except Exception:
                logger.warning("G4 batch write failed", exc_info=True)
                published = set()
            batch = lane.batch
            lane.future = None
            lane.batch = ()
            for item in batch:
                self._finish_store(item, item.key in published)
        if self._stopping.is_set():
            return
        idle = [lane for lane in self._lanes if lane.future is None]
        for index, lane in enumerate(idle):
            # Spread a short queue across the available workers, keeping each
            # transfer within its share of the configured block budget.
            count = min(lane.capacity, ceil(len(self._queued) / (len(idle) - index)))
            if count:
                lane.batch = tuple(self._queued.popleft() for _ in range(count))
                lane.future = lane.executor.submit(
                    self._write_batch, lane.agent, lane.batch
                )

    def _recover(
        self, meta: BlockMeta, reason: str
    ) -> tuple[PlacementAction, CacheTier | None]:
        assert self._kvcr is not None
        return self._kvcr._policy.decide_recovery(
            meta, PlacementFailure(_G4_MOVE, CacheTier.LOCAL_G2, reason, 1)
        )

    def _finish_store(self, item: _Write, published: bool) -> None:
        core = self._kvcr
        assert core is not None
        key = item.key
        core._record_transfer("g4_spill", item.started, published, 1, item.bytes)
        if core._local_dram is None:
            if published:
                core._publish_inventory((key,), CacheTier.G4, removed=False)
            self._pending.remove(key)
            self._finish_direct(key, published)
            return
        pools = core._local_dram._pools
        if published:
            core._publish_inventory((key,), CacheTier.G4, removed=False)
        else:
            self._recover(
                core._block_meta(key, core._block_record_map[key], item.bytes),
                "G4 write failed",
            )
        pools.retire_sources((key,))
        # The waiter queued behind this spill must stop waiting for its slot,
        # whether the write landed or the block stays resident.
        pools.abandon_capacity_eviction(key)
        self._pending.remove(key)
        core._release_local_dram_sources(("g4_store", key))

    def _write_batch(self, agent: Any, batch: tuple[_Write, ...]) -> set[BlockKey]:
        now = time.monotonic()
        live = [item for item in batch if item.deadline > now]
        if not live or self._stopping.is_set():
            return set()
        # A block that spans several pool slots stores each later slot as its own
        # object first, and slot 0, which a presence check looks for, only once
        # they all landed. A crash in between leaves a block that reads as absent.
        tails = [
            _Write(name, source, item.deadline, item.started)
            for item in live
            for name, source in item.rest
        ]
        landed = self._write_pieces(agent, tails) if tails else set()
        heads = [
            _Write(item.key, item.source, item.deadline, item.started)
            for item in live
            if all(name in landed for name, _source in item.rest)
        ]
        return self._write_pieces(agent, heads) if heads else set()

    def _write_pieces(self, agent: Any, live: list[_Write]) -> set[BlockKey]:
        """Write each item as one object and return the keys that landed."""
        opts = self._config
        if opts.root is not None:
            return self._write_target(agent, live, opts.backend, opts.prefix, "FILE")
        published = {item.key for item in live}
        for target in (opts.obj, opts.memos):
            if target is not None:
                published &= self._write_target(
                    agent,
                    live,
                    target.backend,
                    target.prefix,
                    "OBJ",
                    memos=isinstance(target, G4DocaMemosOptions),
                )
        return published

    def _write_target(
        self,
        agent: Any,
        batch: list[_Write],
        backend: str,
        prefix: str,
        memory_type: str,
        *,
        memos: bool = False,
    ) -> set[BlockKey]:
        root = self._config.root if memory_type == "FILE" else None
        direct = root is not None and self._config.use_direct_io
        mode = "rw,create,direct:" if direct else "rw,create:"
        alignment = os.sysconf("SC_PAGE_SIZE") if direct else 1
        staged: dict[BlockKey, tuple[Path, Path]] = {}
        items: list[_Write] = []
        remote: list[tuple[int, int, int, str]] = []
        published: set[BlockKey] = set()
        try:
            if root is not None:
                self._check_root(root)
            for item in batch:
                block = SharedBlockId(
                    version=KV_VERSION,
                    block_key=item.key,
                    block_size_bytes=item.size,
                    prefix=prefix,
                )
                if item.source.addr % alignment or item.size % alignment:
                    logger.warning("G4 O_DIRECT address and size must be page-aligned")
                    continue
                if root is not None:
                    path = block.file_path(root)
                    try:
                        # Only a write that created a directory can have raced a
                        # mount that dropped, so only that one re-checks the root.
                        if self._block_dirs.ensure(root, path.parent):
                            self._check_root(root)
                    except OSError:
                        logger.warning("Could not stage G4 file", exc_info=True)
                        continue
                    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
                    staged[item.key] = (temp, path)
                    name = f"{mode}{temp}"
                else:
                    name = block.object_key()
                    if memos:
                        name = hashlib.sha256(name.encode()).hexdigest()[:32]
                remote.append((0, item.size, len(remote), name))
                items.append(item)
            if items:
                local = [
                    (item.source.addr, item.size, item.source.device_Id)
                    for item in items
                ]
                registration = agent.register_memory(
                    remote, memory_type, backends=[backend]
                )
                if registration is None:
                    raise RuntimeError(f"G4 {memory_type} registration failed")
                try:
                    written = self._post_and_finish(
                        agent, backend, memory_type, items, local, remote
                    )
                finally:
                    self._deregister(agent, registration, backend)
                for item in items:
                    if item.key in written and (
                        root is None
                        or self._publish_file(root, staged[item.key], item.size)
                    ):
                        published.add(item.key)
        finally:
            for temp, _ in staged.values():
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    logger.warning(
                        "Could not remove G4 staging file %s", temp, exc_info=True
                    )
        return published

    def _check_root(self, root: Path) -> None:
        """Fail the write unless the root is the one G4 probed, or a remount.

        When a mounted root drops, its mountpoint directory stays and leads to
        the local disk, where spills would be invisible to peers and hidden
        again by the next mount. A remount gives the root a new device, so an
        identity that changed is accepted only while the root is still the root
        of a mount, and the new identity is kept for later writes.
        """
        info = root.stat()
        identity = (info.st_dev, info.st_ino)
        if identity == self._file_identity:
            return
        if self._file_root_was_mount and _is_mount_point(root, info):
            self._file_identity = identity
            # The directories this process created went with the old mount.
            self._block_dirs.forget()
            return
        raise OSError(f"G4 file root changed: {root}")

    def _publish_file(self, root: Path, staged: tuple[Path, Path], size: int) -> bool:
        temp, path = staged
        try:
            self._check_root(root)
            if temp.stat().st_size != size:
                raise OSError(f"G4 staged file has an unexpected size: {temp}")
            try:
                os.link(temp, path)
            except FileExistsError:
                existing = path.lstat()
                return stat.S_ISREG(existing.st_mode) and existing.st_size == size
        except OSError:
            logger.warning("Could not publish G4 file %s", path, exc_info=True)
            return False
        return True

    def _post_and_finish(
        self,
        agent: Any,
        backend: str,
        memory_type: str,
        batch: list[_Write],
        local: list[tuple[int, int, int]],
        remote: list[tuple[int, int, int, str]],
    ) -> set[BlockKey]:
        # OBJ may report the first failed descriptor while other callbacks are
        # still using the registered buffer. Give each object its own handle,
        # and post those handles together before polling any of them.
        file_batch = memory_type == "FILE"
        groups = (
            [list(range(len(batch)))]
            if file_batch
            else [[i] for i in range(len(batch))]
        )
        posted: list[tuple[list[int], Any, float, str | None]] = []
        written: set[BlockKey] = set()
        try:
            for indexes in groups:
                deadline = max(batch[i].deadline for i in indexes)
                if self._stopping.is_set():
                    break
                if time.monotonic() >= deadline:
                    continue
                try:
                    handle = agent.initialize_xfer(
                        "WRITE",
                        agent.get_xfer_descs([local[i] for i in indexes], "DRAM"),
                        agent.get_xfer_descs(
                            [remote[i][:3] for i in indexes], memory_type
                        ),
                        agent.name,
                        backends=[backend],
                    )
                    if handle is None:
                        raise RuntimeError("G4 could not initialize write transfer")
                except Exception:
                    logger.warning("Could not initialize G4 write", exc_info=True)
                    continue
                state = None
                try:
                    state = agent.transfer(handle)
                except Exception:
                    logger.warning("Could not post G4 write", exc_info=True)
                finally:
                    # A raised post can still have submitted native I/O.
                    posted.append((indexes, handle, deadline, state))
        finally:
            for indexes, handle, deadline, state in posted:
                if self._finish_transfer(agent, handle, deadline, state, file_batch):
                    written.update(batch[i].key for i in indexes)
        return written

    def _finish_transfer(
        self,
        agent: Any,
        handle: Any,
        deadline: float,
        state: str | None,
        can_cancel: bool,
    ) -> bool:
        faults = 0
        while True:
            try:
                if state not in ("DONE", "ERR"):
                    state = agent.check_xfer_state(handle)
                faults = 0
            except Exception as error:
                if not can_cancel and isinstance(error, nixlBackendError):
                    # A single object has one callback. Its backend error is
                    # reported only after that callback stops using the buffer.
                    state = "ERR"
                if faults == 0:
                    logger.warning("G4 transfer status failed", exc_info=True)
                faults += 1
            if state in ("DONE", "ERR") or (
                can_cancel
                and (
                    faults >= 2
                    or self._stopping.is_set()
                    or time.monotonic() >= deadline
                )
            ):
                try:
                    # A release accepted by NIXL proves it no longer needs the
                    # memory, even if posting or polling reported an error.
                    if agent.release_xfer_handle(handle) is not False:
                        return state == "DONE"
                except Exception:
                    pass
            time.sleep(_POLL_INTERVAL)

    @staticmethod
    def _deregister(agent: Any, registration: Any, backend: str) -> None:
        while True:
            try:
                if (
                    agent.deregister_memory(registration, backends=[backend])
                    is not False
                ):
                    return
            except Exception:
                pass
            time.sleep(_POLL_INTERVAL)


def _clear_exception_frames(error: BaseException) -> None:
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        for chained in (current.__cause__, current.__context__):
            if chained is not None:
                pending.append(chained)
        pending.extend(getattr(current, "exceptions", ()))


def _file_params(options: G4Options) -> dict[str, str]:
    params = dict(options.backend_options)
    if options.backend == "POSIX" and not any(
        name in params for name in ("use_uring", "use_aio", "use_posix_aio")
    ):
        params["use_aio"] = "true"
    return params


def _object_params(options: G4ObjectOptions) -> dict[str, str]:
    params = {
        "bucket": options.bucket,
        "endpoint_override": options.endpoint,
        "access_key": options.access_key,
        "secret_key": options.secret_key,
        "accelerated": "true" if options.accelerated else "false",
    }
    if options.region:
        params["region"] = options.region
    if options.session_token:
        params["session_token"] = options.session_token
    if params.keys() & options.backend_options.keys():
        raise ValueError("G4 object backend options repeat configured fields")
    return {**params, **options.backend_options}


def _memos_params(options: G4DocaMemosOptions) -> dict[str, str]:
    params = {"device_name": options.device_name}
    if options.num_tasks is not None:
        params["num_tasks"] = str(options.num_tasks)
    if options.nguid:
        params["nguid"] = options.nguid
    if params.keys() & options.backend_options.keys():
        raise ValueError("G4 memos backend options repeat configured fields")
    if options.backend_options.get("convert_key_to_128bit", "false").lower() == "true":
        raise ValueError("G4 memos requires convert_key_to_128bit to be false")
    return {**params, **options.backend_options}
