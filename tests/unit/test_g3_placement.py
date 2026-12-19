# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import msgspec
import pytest
from _kvcr_test_utils import _PrefixAdapter

from kvcr import KVCR, KVCRBindings
from kvcr.api import _recovery
from kvcr.config import (
    G3Options,
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    SsdPoolingG3Options,
)
from kvcr.g3_adapters import placement
from kvcr.guard_ssd import SSDDevice
from kvcr.runtime.control_channels import ZmqPeerControlChannel

SIZE = 8192
PORT = 19000
POOL_LAYOUTS = [("", 4096)]
DISTANCES = {0: [10, 21], 1: [21, 10]}


@pytest.fixture
def topology(monkeypatch, tmp_path):
    gpus = [
        placement._GPU(f"GPU-{idx}", f"0000:{idx:02x}:00.0", idx // 4)
        for idx in range(8)
    ]
    mounts = []
    for idx in range(8):
        path = tmp_path / f"ssd{idx}"
        path.mkdir()
        mounts.append(placement._Mount(str(path), str(idx), idx // 4, SIZE))
    monkeypatch.setattr(placement, "_discover_gpus", lambda: {g.uuid: g for g in gpus})
    monkeypatch.setattr(placement, "_discover_mounts", lambda entries: mounts)
    monkeypatch.setattr(placement, "_distances", lambda nodes: DISTANCES)
    return tmp_path, gpus, mounts


def config(topology, *, tp=1, order=range(8), **overrides):
    root, gpus, mounts = topology
    visible = [gpus[i].uuid for i in order]
    return {
        "deployment_id": "test",
        "state_dir": str(root / "state"),
        "bytes_per_replica": SIZE,
        "mounts": [
            {"path": mount.path, "capacity_bytes": mount.capacity_bytes}
            for mount in mounts
        ],
        "replicas": {
            str(PORT + rank): visible[i : i + tp]
            for rank, i in enumerate(range(0, len(visible), tp))
        },
        **overrides,
    }


def control(port=PORT):
    return ZmqPeerControlChannel("127.0.0.1", port, "127.0.0.1")


def file_config(raw, **changes):
    return KVCRBackendConfigs(
        g3=G3Options(
            **{
                "paths": (),
                "capacity_bytes_per_file": SIZE,
                "placement": raw,
                **changes,
            }
        )
    )


def ssd_pooling_config(raw, *, create=True, namespace="model.hex-v1"):
    return KVCRBackendConfigs(
        ssd_pooling_g3=SsdPoolingG3Options(
            namespace=namespace,
            placement=raw,
            agent_config={
                "disks": [
                    {"create": create, "capacity_bytes": SIZE, "unit_bytes": 4096}
                ]
            },
        )
    )


def resolve(backends, port=PORT):
    return placement.resolve_g3_placement(backends, control(port), POOL_LAYOUTS)


def manifest(raw):
    return Path(raw["state_dir"]) / (raw["deployment_id"] + ".json")


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("order", [range(8), [0, 4, 1, 5, 2, 6, 3, 7]])
def test_layout_with_explicit_uuid_group(topology, tp, order):
    raw = config(topology, tp=tp, order=order)
    formatted = json.loads(json.dumps(raw))
    paths = [
        resolve(file_config(formatted), int(port)).g3.paths[0]
        for port in formatted["replicas"]
    ]
    assignments = json.loads(manifest(raw).read_text())["assignments"]
    assert len(set(paths)) == 8 // tp
    for path, assignment in zip(paths, assignments):
        assert path.name == f"port-{assignment['port']}.g3"
        expected = raw["replicas"][str(assignment["port"])]
        assert [gpu["uuid"] for gpu in assignment["gpus"]] == expected
        assert assignment["mount"]["node"] in {
            gpu["node"] for gpu in assignment["gpus"]
        }


def test_joint_capacity_and_override_are_stable(topology):
    _, _, mounts = topology
    mounts[:] = mounts[:1] + mounts[4:5]
    local, other = mounts
    raw = config(
        topology,
        replicas={str(PORT): ["GPU-0", "GPU-4"], str(PORT + 1): ["GPU-1"]},
    )
    first = resolve(file_config(raw)).g3.paths[0]
    second = resolve(file_config(raw), PORT + 1).g3.paths[0]
    assert first.is_relative_to(other.path)
    assert second.is_relative_to(local.path)
    before = manifest(raw).read_bytes()
    raw["replicas"] = dict(reversed(list(raw["replicas"].items())))
    mounts.reverse()
    assert resolve(file_config(raw)).g3.paths == (first,)
    assert manifest(raw).read_bytes() == before

    explicit = str(Path(other.path) / "explicit.data")
    raw["deployment_id"] = "override"
    raw["overrides"] = {str(PORT): {"mount": other.path, "path": explicit}}
    assert resolve(file_config(raw)).g3.paths == (Path(explicit),)
    raw["overrides"][str(PORT)] = local.path
    with pytest.raises(ValueError, match="insufficient G3 capacity"):
        resolve(file_config(raw))


def test_unknown_locality_and_remote_fallback(topology):
    _, _, mounts = topology
    mounts[:] = [mounts[4]]
    mount = mounts[0]
    raw = config(topology, order=[0])
    with pytest.raises(ValueError, match="no local G3 mount"):
        resolve(file_config(raw))
    raw["allow_remote"] = True
    assert resolve(file_config(raw)).g3.paths[0].is_relative_to(mount.path)
    raw["deployment_id"] = "unknown"
    mounts[0] = msgspec.structs.replace(mount, node=None)
    with pytest.raises(ValueError, match="unknown G3 locality"):
        resolve(file_config(raw))
    raw["overrides"] = {str(PORT): mount.path}
    assert resolve(file_config(raw)).g3.paths[0].is_relative_to(mount.path)


def test_invalid_replica_map_and_missing_endpoint(topology):
    raw = config(topology)
    with pytest.raises(ValueError, match="no replica for control port"):
        resolve(file_config(raw), PORT + 8)
    with pytest.raises(ValueError, match="requires a framework control bind address"):
        placement.resolve_g3_placement(file_config(raw), None, POOL_LAYOUTS)
    raw["replicas"][str(PORT + 1)] = raw["replicas"][str(PORT)]
    with pytest.raises(ValueError, match="overlapping GPU group"):
        resolve(file_config(raw))
    raw["replicas"][str(PORT + 1)] = ["GPU-absent"]
    with pytest.raises(ValueError, match="missing from the host"):
        resolve(file_config(raw))
    assert not manifest(raw).exists()


def test_reject_overlapping_paths_and_backing_aliases(topology):
    _, _, mounts = topology
    mount = msgspec.structs.replace(mounts[0], capacity_bytes=2 * SIZE)
    mounts[0] = mount
    path = Path(mount.path) / "same.bin"
    raw = config(
        topology,
        order=[0, 1],
        overrides={
            str(PORT): {"mount": mount.path, "path": str(path)},
            str(PORT + 1): {"mount": mount.path, "path": str(path)},
        },
    )
    with pytest.raises(ValueError, match="overlapping G3 backing paths"):
        resolve(file_config(raw))
    raw["overrides"][str(PORT + 1)]["path"] = str(path / "nested")
    with pytest.raises(ValueError, match="overlapping G3 backing paths"):
        resolve(file_config(raw))
    alias = path.with_name("alias.bin")
    raw["overrides"][str(PORT + 1)]["path"] = str(alias)
    path.touch()
    alias.hardlink_to(path)
    with pytest.raises(ValueError, match="private regular file"):
        resolve(file_config(raw))


def test_manifest_concurrency_and_replan(topology):
    raw = config(topology)
    with ThreadPoolExecutor(8) as pool:
        paths = list(
            pool.map(
                lambda port: resolve(file_config(raw), port).g3.paths[0],
                range(PORT, PORT + 8),
            )
        )
    before = manifest(raw).read_bytes()
    assert len(set(paths)) == len(json.loads(before)["assignments"]) == 8
    with pytest.raises(ValueError, match="G3 placement changed"):
        resolve(file_config(raw, backend="POSIX"))
    with pytest.raises(ValueError, match="G3 placement changed"):
        resolve(file_config(config(topology, tp=2)))
    assert manifest(raw).read_bytes() == before


def test_ssd_pooling_options_reopen_and_backend_switch(topology):
    raw = config(topology)
    backends = ssd_pooling_config(raw)
    resolved = resolve(backends, PORT + 5).ssd_pooling_g3
    assert resolved.placement is None
    assert resolved.agent_config["disks"] == [
        {
            "create": True,
            "capacity_bytes": SIZE,
            "unit_bytes": 4096,
            "path": str(topology[0] / "ssd5/kvcr-test/port-19005.g3"),
            "numa_node": 1,
        }
    ]
    assert "path" not in backends.ssd_pooling_g3.agent_config["disks"][0]
    reopened = resolve(ssd_pooling_config(raw, create=False), PORT + 5).ssd_pooling_g3
    assert not reopened.agent_config["disks"][0]["create"]
    with pytest.raises(ValueError, match="G3 placement changed"):
        resolve(file_config(raw))
    with pytest.raises(ValueError, match="G3 placement changed"):
        resolve(ssd_pooling_config(raw, namespace="other.hex-v1"))


def test_resolves_before_guard_claim(topology, monkeypatch):
    raw = config(topology)
    expected = Path(topology[2][0].path) / f"kvcr-test/port-{PORT}.g3"

    class StopAfterClaim(Exception):
        pass

    def claim(config, guard, bindings, backends):
        assert backends.g3.paths == (expected,)
        assert backends.g3.placement is None
        assert expected.parent.is_dir()
        assert manifest(raw).is_file()
        raise StopAfterClaim

    monkeypatch.setattr(_recovery, "claim_guarded_pool", claim)
    with pytest.raises(StopAfterClaim):
        KVCR(
            KVCRConfig("test", POOL_LAYOUTS),
            KVCRBindings(
                Mock(),
                Mock(),
                Mock(),
                framework_control=control(),
                key_adapter=_PrefixAdapter(),
            ),
            file_config(raw),
            KVCRGuardConfig("unused", 0, "test"),
        )


def test_guard_derives_ssd_assignment_from_resolved_placement(topology, monkeypatch):
    raw = config(topology)
    expected = Path(topology[2][0].path) / f"kvcr-test/port-{PORT}.g3"
    device = SSDDevice(b"d" * 32, b"i" * 16, 65536, 4096, 4096, 256, 7, 4096, 4096)
    read = Mock(return_value=device)
    claim = Mock(side_effect=RuntimeError("claim reached"))
    monkeypatch.setattr("kvcr.api._check_g3_backend", Mock())
    monkeypatch.setattr("kvcr.guard_ssd.read_ssd_device", read)
    monkeypatch.setattr(_recovery, "claim_guarded_pool", claim)

    with pytest.raises(RuntimeError, match="claim reached"):
        KVCR(
            KVCRConfig("test", POOL_LAYOUTS),
            KVCRBindings(framework_control=control(), key_adapter=_PrefixAdapter()),
            ssd_pooling_config(raw, create=False),
            KVCRGuardConfig("unused", 0, "test"),
        )

    read.assert_called_once_with(str(expected))
    guard = claim.call_args.args[1]
    assert guard.ssd_mode == "shared"
    assert guard.ssd_assignment.devices == (device,)


def test_multipath_nodes_must_agree(monkeypatch, tmp_path):
    monkeypatch.setattr(placement, "_SYSFS", tmp_path)
    head = tmp_path / "head"
    head.mkdir()
    (head / "wwid").write_text("same-nvme")
    for idx in range(2):
        controller = tmp_path / f"class/block/nvme0c{idx}n1"
        controller.mkdir(parents=True)
        (controller / "wwid").write_text("same-nvme")
        (controller / "device").mkdir()
        (controller / "device/numa_node").write_text("1")
    assert placement._block_node(head) == 1
    (controller / "device/numa_node").write_text("0")
    assert placement._block_node(head) is None


def test_backing_path_cannot_replace_manifest(topology):
    _, _, mounts = topology
    mount = mounts[0]
    raw = config(topology, order=[0], state_dir=mount.path)
    raw["overrides"] = {str(PORT): {"mount": mount.path, "path": str(manifest(raw))}}
    with pytest.raises(ValueError, match="overlaps placement metadata"):
        resolve(file_config(raw))
    assert not manifest(raw).exists()
