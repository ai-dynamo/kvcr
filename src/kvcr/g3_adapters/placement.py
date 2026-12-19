# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Assign private G3 paths for a single host before claiming or opening storage."""

import fcntl
import json
import logging
import os
import re
import stat
import subprocess
import tempfile
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import msgspec

from ..config import (
    FrameworkControl,
    G3Options,
    KVCRBackendConfigs,
    SsdPoolingG3Options,
)
from ..types import PoolBlockLayouts

logger = logging.getLogger(__name__)
_SYSFS = Path("/sys")


class _MountSpec(msgspec.Struct, forbid_unknown_fields=True):
    path: str
    capacity_bytes: int


class _Override(msgspec.Struct, forbid_unknown_fields=True):
    mount: str
    path: str | None = None


class _Placement(msgspec.Struct, forbid_unknown_fields=True):
    deployment_id: str
    state_dir: str
    bytes_per_replica: int
    mounts: list[_MountSpec]
    replicas: dict[str, list[str]]
    allow_remote: bool = False
    overrides: dict[str, str | _Override] = msgspec.field(default_factory=dict)


class _GPU(msgspec.Struct, frozen=True):
    uuid: str
    pci: str
    node: int | None


class _Mount(msgspec.Struct, frozen=True):
    path: str
    serial: str
    node: int | None
    capacity_bytes: int


class _Assignment(msgspec.Struct, frozen=True):
    port: int
    gpus: tuple[_GPU, ...]
    mount: _Mount
    path: str
    capacity_bytes: int


def _numa_node(device: Path) -> int | None:
    for directory in (device, *device.parents):
        try:
            node = int((directory / "numa_node").read_text())
        except (OSError, ValueError):
            continue
        if node >= 0:
            return node
    return None


def _block_node(device: Path) -> int | None:
    node = _numa_node(device)
    if node is not None:
        return node
    # Native NVMe multipath heads live under virtual sysfs ancestry.
    try:
        wwid = (device / "wwid").read_text().strip()
    except OSError:
        return None
    if not wwid:
        return None
    nodes = set()
    for path in (_SYSFS / "class/block").glob("nvme*c*n*"):
        if not re.fullmatch(r"nvme\d+c\d+n\d+", path.name):
            continue
        try:
            candidate_wwid = (path / "wwid").read_text().strip()
        except OSError:
            continue
        if candidate_wwid != wwid:
            continue
        try:
            nodes.add(_numa_node((path / "device").resolve(strict=True)))
        except OSError:
            return None
    return next(iter(nodes)) if len(nodes) == 1 else None


def _discover_gpus() -> dict[str, _GPU]:
    try:
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("cannot read GPU inventory for G3 placement") from exc
    gpus = {}
    for line in inventory.splitlines():
        match = re.fullmatch(
            r"\s*(GPU-[\da-f-]+),\s*([\da-f]+):([\da-f]{2}:[\da-f]{2}\.\d)\s*",
            line,
            re.IGNORECASE,
        )
        if match is None:
            raise ValueError(f"unexpected GPU inventory entry: {line!r}")
        uuid, domain, address = match.groups()
        bdf = f"{int(domain, 16):04x}:{address.lower()}"
        if uuid in gpus:
            raise ValueError(f"duplicate GPU inventory entry: {uuid}")
        gpus[uuid] = _GPU(uuid, bdf, _numa_node(_SYSFS / "bus/pci/devices" / bdf))
    return gpus


def _discover_mounts(entries: list[_MountSpec]) -> list[_Mount]:
    mounts = []
    root_device = Path("/").stat().st_dev
    for entry in entries:
        path = Path(entry.path)
        if not path.is_absolute() or entry.capacity_bytes <= 0:
            raise ValueError("G3 mounts require an absolute path and positive capacity")
        path = path.resolve(strict=True)
        device = path.stat().st_dev
        if not path.is_dir() or not path.is_mount() or device == root_device:
            raise ValueError(f"G3 mount must be a non-root filesystem mount: {path}")
        block_id = f"{os.major(device)}:{os.minor(device)}"
        block = (_SYSFS / "dev/block" / block_id).resolve(strict=True)
        if (block / "partition").exists():
            block = block.parent
        if not re.fullmatch(r"nvme\d+(?:c\d+)?n\d+", block.name):
            raise ValueError(f"G3 mount must be on a single NVMe device: {path}")
        serial = (block / "device/serial").read_text().strip()
        if not serial:
            raise ValueError(f"unknown physical device identity for G3 mount: {path}")
        mounts.append(
            _Mount(str(path), serial, _block_node(block), entry.capacity_bytes)
        )
    return mounts


def _distances(nodes: set[int]) -> dict[int, list[int]]:
    distances = {}
    for node in nodes:
        path = _SYSFS / "devices/system/node" / f"node{node}" / "distance"
        try:
            distances[node] = [int(value) for value in path.read_text().split()]
        except (OSError, ValueError):
            continue
    return distances


def _replica_groups(
    options: _Placement, inventory: dict[str, _GPU]
) -> dict[int, tuple[_GPU, ...]]:
    groups = {}
    used = set()
    for key, uuids in options.replicas.items():
        if not re.fullmatch(r"[1-9][0-9]{0,4}", key) or int(key) > 65535:
            raise ValueError(f"invalid replica control port: {key!r}")
        if not uuids:
            raise ValueError(f"empty GPU group for port {key}")
        group = []
        for uuid in uuids:
            if uuid not in inventory:
                raise ValueError(f"GPU {uuid} for port {key} is missing from the host")
            gpu = inventory[uuid]
            if gpu.pci in used:
                raise ValueError(f"overlapping GPU group at PCI address {gpu.pci}")
            used.add(gpu.pci)
            group.append(gpu)
        groups[int(key)] = tuple(group)
    if not groups:
        raise ValueError("G3 placement requires at least one replica")
    if options.overrides.keys() - options.replicas.keys():
        raise ValueError("G3 placement override names an unconfigured control port")
    return groups


def _assign(
    options: _Placement,
    groups: dict[int, tuple[_GPU, ...]],
    mounts: list[_Mount],
    distances: dict[int, list[int]],
) -> list[_Assignment]:
    """Optimize locality, summed GPU distance, then balance in stable order."""
    size = options.bytes_per_replica
    mounts = sorted(mounts, key=lambda mount: (mount.serial, mount.path))
    if not mounts or len({mount.serial for mount in mounts}) != len(mounts):
        raise ValueError("G3 mounts must identify distinct backing devices")
    candidates = {}
    override_paths = {}
    for port, gpus in sorted(groups.items()):
        override = options.overrides.get(str(port))
        if override is not None:
            mount_path = override if isinstance(override, str) else override.mount
            root = Path(mount_path).resolve()
            matches = [
                (index, 0, 0)
                for index, mount in enumerate(mounts)
                if Path(mount.path) == root
            ]
            if not matches:
                raise ValueError(f"G3 override mount is not approved: {mount_path}")
            candidates[port] = matches
            if isinstance(override, _Override) and override.path is not None:
                override_paths[port] = Path(override.path)
            continue
        gpu_nodes = [gpu.node for gpu in gpus]
        if None in gpu_nodes or any(mount.node is None for mount in mounts):
            raise ValueError(f"unknown G3 locality for port {port}; supply an override")
        allowed = []
        for index, mount in enumerate(mounts):
            remote = mount.node not in gpu_nodes
            if remote and not options.allow_remote:
                continue
            try:
                distance = sum(distances[node][mount.node] for node in gpu_nodes)
            except (KeyError, IndexError):
                raise ValueError(
                    f"unknown G3 NUMA distance for port {port}; supply an override"
                ) from None
            allowed.append((index, int(remote), distance))
        if not allowed:
            raise ValueError(f"no local G3 mount for port {port}")
        candidates[port] = allowed

    ports = sorted(groups, key=lambda port: (len(candidates[port]), port))

    @lru_cache(maxsize=None)
    def search(index, used):
        if index == len(ports):
            return (0, 0, sum(count * count for count in used), ())
        best = None
        for slot, remote, distance in candidates[ports[index]]:
            if (used[slot] + 1) * size > mounts[slot].capacity_bytes:
                continue
            counts = list(used)
            counts[slot] += 1
            tail = search(index + 1, tuple(counts))
            if tail is not None:
                candidate = (
                    remote + tail[0],
                    distance + tail[1],
                    tail[2],
                    (slot, *tail[3]),
                )
                if best is None or candidate < best:
                    best = candidate
        return best

    solution = search(0, (0,) * len(mounts))
    if solution is None:
        raise ValueError("insufficient G3 capacity for the complete placement")
    assignments = []
    paths = set()
    for port, slot in sorted(zip(ports, solution[3])):
        mount = mounts[slot]
        root = Path(mount.path)
        target = override_paths.get(
            port, root / f"kvcr-{options.deployment_id}" / f"port-{port}.g3"
        )
        if not target.is_absolute():
            raise ValueError("G3 backing path must be absolute")
        target = target.resolve()
        if root not in target.parents:
            raise ValueError("G3 backing path must be inside its assigned mount")
        if any(
            target == path or target in path.parents or path in target.parents
            for path in paths
        ):
            raise ValueError("overlapping G3 backing paths")
        paths.add(target)
        assignments.append(_Assignment(port, groups[port], mount, str(target), size))
    return assignments


def _validate_backing_path(assignment: _Assignment) -> None:
    target = Path(assignment.path)
    device = Path(assignment.mount.path).stat().st_dev
    parent = target.parent
    while not parent.exists():
        parent = parent.parent
    if not parent.is_dir() or parent.stat().st_dev != device:
        raise ValueError(f"G3 backing path crosses a nested mount: {target}")
    if target.exists():
        info = target.stat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_dev != device
            or info.st_nlink != 1
        ):
            raise ValueError(
                f"G3 backing path must be a private regular file: {target}"
            )


def _record_placement(
    options: _Placement, assignments: list[_Assignment], layout: dict
) -> None:
    state_dir = Path(options.state_dir).resolve()
    manifest = state_dir / f"{options.deployment_id}.json"
    lock_path = manifest.with_suffix(".lock")
    for assignment in assignments:
        target = Path(assignment.path)
        for metadata in (manifest, lock_path):
            if (
                target == metadata
                or target in metadata.parents
                or metadata in target.parents
            ):
                raise ValueError(
                    f"G3 backing path overlaps placement metadata: {target}"
                )
    state_dir.mkdir(parents=True, exist_ok=True)
    record = {"assignments": msgspec.to_builtins(assignments), "layout": layout}
    data = json.dumps(record, indent=2, sort_keys=True) + "\n"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.exists() and manifest.read_text() != data:
            raise ValueError("G3 placement changed; use a new deployment ID to replan")
        for assignment in assignments:
            _validate_backing_path(assignment)
        for assignment in assignments:
            Path(assignment.path).parent.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            with tempfile.NamedTemporaryFile(
                mode="w", dir=state_dir, prefix=f".{manifest.name}.", delete=False
            ) as temporary:
                temp_path = Path(temporary.name)
                try:
                    temporary.write(data)
                    temporary.flush()
                    os.fsync(temporary.fileno())
                    os.replace(temp_path, manifest)
                    directory_fd = os.open(state_dir, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                finally:
                    temp_path.unlink(missing_ok=True)


def resolve_g3_placement(
    backends: KVCRBackendConfigs,
    control: FrameworkControl | None,
    pool_layouts: PoolBlockLayouts,
) -> KVCRBackendConfigs:
    g3 = backends._selected_g3
    assert g3 is not None and g3.placement is not None
    options = msgspec.convert(g3.placement, _Placement)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", options.deployment_id):
        raise ValueError("invalid G3 placement deployment ID")
    if options.bytes_per_replica <= 0 or not Path(options.state_dir).is_absolute():
        raise ValueError(
            "G3 placement requires positive capacity and absolute state_dir"
        )
    bind_address = getattr(control, "control_bind_address", None)
    if not callable(bind_address):
        raise ValueError("G3 placement requires a framework control bind address")
    _, port = bind_address()
    if str(port) not in options.replicas:
        raise ValueError(f"G3 placement has no replica for control port {port}")

    size = options.bytes_per_replica
    if isinstance(g3, G3Options):
        if g3.paths or g3.capacity_bytes_per_file != size:
            raise ValueError(
                "file G3 placement requires empty paths and matching capacity"
            )
        layout = {"backend": g3.backend, "options": dict(g3.backend_options)}
    else:
        disks = g3.agent_config.get("disks")
        if (
            not isinstance(disks, (list, tuple))
            or len(disks) != 1
            or not isinstance(disks[0], Mapping)
            or disks[0].get("capacity_bytes") != size
        ):
            raise ValueError(
                "SSD Pooling G3 placement requires one disk template "
                "of matching capacity"
            )
        disk = dict(disks[0])
        layout = {
            # Preserve the persisted token so existing manifests still reopen.
            "backend": "mosaic",
            "namespace": g3.namespace,
            "disk": {
                key: value
                for key, value in disk.items()
                if key not in {"path", "create", "numa_node"}
            },
        }
    layout["pool_layouts"] = pool_layouts
    groups = _replica_groups(options, _discover_gpus())
    mounts = _discover_mounts(options.mounts)
    nodes = {gpu.node for group in groups.values() for gpu in group}
    nodes.update(mount.node for mount in mounts)
    assignments = _assign(options, groups, mounts, _distances(nodes - {None}))
    selected = next(assignment for assignment in assignments if assignment.port == port)
    _record_placement(options, assignments, layout)
    logger.info(
        "KVCR G3 placement for control port %s: %s",
        port,
        msgspec.json.encode(selected).decode(),
    )
    if isinstance(g3, G3Options):
        resolved = msgspec.structs.replace(
            g3, paths=(Path(selected.path),), placement=None
        )
        return msgspec.structs.replace(backends, g3=resolved)

    assert isinstance(g3, SsdPoolingG3Options)
    disk["path"] = selected.path
    if selected.mount.node is not None:
        disk["numa_node"] = selected.mount.node
    agent = dict(g3.agent_config, disks=[disk])
    resolved = msgspec.structs.replace(g3, agent_config=agent, placement=None)
    return msgspec.structs.replace(backends, ssd_pooling_g3=resolved)
