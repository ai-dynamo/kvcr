# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend selection must preserve the default path and fail before native work."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
from _kvcr_test_utils import FakePrimaryPinning, _PrefixAdapter

from kvcr import KVCR, KVCRBindings, SsdPoolingG3Options
from kvcr.config import (
    G3Options,
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    RemoteFWDramOptions,
)
from kvcr.g3_adapters.backend import _create_g3_backend
from kvcr.g3_adapters.file.backend import _G3
from kvcr.runtime import progress as kvcr_progress
from kvcr.service import recovery_journal as recovery


def test_existing_options_select_the_original_backend_with_identical_defaults(
    tmp_path,
) -> None:
    options = G3Options(paths=(tmp_path / "g3.data",), capacity_bytes_per_file=4096)
    assert options.backend == "GDS_MT"
    assert options.backend_options == {}
    other = G3Options(paths=options.paths, capacity_bytes_per_file=4096)
    assert options.backend_options is not other.backend_options
    backend = _create_g3_backend(SimpleNamespace(_local_dram=None), options, 4096)
    try:
        assert isinstance(backend, _G3)
        assert backend.block_size_bytes == 4096
    finally:
        backend.close_main()


@pytest.mark.parametrize("selection", ["disabled", "file", "ssd_pooling"])
def test_factory_selects_only_one_backend(tmp_path, monkeypatch, selection) -> None:
    from kvcr.g3_adapters.file import backend as local_disk
    from kvcr.g3_adapters.ssd_pooling import backend as ssd_pooling_g3

    file_backend = Mock()
    ssd_pooling_backend = Mock()
    monkeypatch.setattr(local_disk, "_G3", file_backend)
    monkeypatch.setattr(ssd_pooling_g3, "_create_backend", ssd_pooling_backend)
    config = (
        G3Options(paths=(tmp_path / "g3.data",), capacity_bytes_per_file=4096)
        if selection == "file"
        else SsdPoolingG3Options(agent_config={"name": "owner"}, namespace="kv.hex-v1")
        if selection == "ssd_pooling"
        else None
    )
    core = object()
    backend = _create_g3_backend(core, config, 4096)
    if selection == "disabled":
        assert backend is None
        file_backend.assert_not_called()
        ssd_pooling_backend.assert_not_called()
    else:
        selected = file_backend if selection == "file" else ssd_pooling_backend
        other = ssd_pooling_backend if selection == "file" else file_backend
        selected.assert_called_once_with(core, config, 4096)
        other.assert_not_called()
        assert backend is selected.return_value


def test_ssd_pooling_options_have_bounded_defaults() -> None:
    options = SsdPoolingG3Options(agent_config={"name": "owner"}, namespace="kv.hex-v1")
    assert KVCRBackendConfigs(ssd_pooling_g3=options)._selected_g3 is options
    assert not hasattr(options, "remote_source_order")
    assert options.gpu_staging_slots == 2
    assert options.callback_queue_capacity == 256
    assert options.callback_enqueue_timeout_ms == 10


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("dependency", ["missing", "broken", "old", "unsafe_media"])
def test_unavailable_selection_fails_before_guard_claim_or_native_work(
    monkeypatch, guarded, dependency
) -> None:
    from kvcr.g3_adapters.ssd_pooling import backend as ssd_pooling_g3

    def import_dependency(name):
        assert name == "nixl.ssd_pooling"
        if dependency == "missing":
            raise ModuleNotFoundError("SSD Pooling is absent", name="nixl.ssd_pooling")
        if dependency == "broken":
            raise ModuleNotFoundError("native binding is absent", name="_native")
        if dependency == "unsafe_media":
            native_work.local_contains = native_work
        return SimpleNamespace(Agent=native_work)

    def native_work(*args, **kwargs):
        pytest.fail("unavailable selection started a Guard claim or native work")

    monkeypatch.setattr(ssd_pooling_g3, "import_module", import_dependency)
    monkeypatch.setattr(kvcr_progress, "nixl_agent", native_work)
    monkeypatch.setattr(recovery, "claim_guarded_pool", native_work)
    pinning = FakePrimaryPinning()
    error, message = (
        (RuntimeError, "requires the SSD Pooling dependency")
        if dependency == "missing"
        else (RuntimeError, "dependency failed to import")
        if dependency == "broken"
        else (RuntimeError, "Agent.local_contains")
        if dependency == "old"
        else (RuntimeError, "strict media opening modes")
    )
    with pytest.raises(error, match=message):
        KVCR(
            KVCRConfig(nixl_agent_name="worker", pool_layouts=[("", 4096)]),
            KVCRBindings(
                pinning.request_pin,
                pinning.poll_pin_results,
                pinning.release_pin,
                key_adapter=_PrefixAdapter(),
            ),
            KVCRBackendConfigs(
                ssd_pooling_g3=SsdPoolingG3Options(
                    agent_config={"name": "owner"}, namespace="kv.hex-v1"
                )
            ),
            KVCRGuardConfig("/unused.sock", 0, "layout") if guarded else None,
        )


def test_original_backend_and_import_work_when_ssd_pooling_is_unavailable() -> None:
    # A fresh interpreter catches accidental eager imports, even on developer
    # machines where the optional dependency happens to be installed.
    script = r"""
import ctypes
import importlib.abc
import os
import sys
import tempfile
from pathlib import Path

class RejectSsdPooling(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "nixl.ssd_pooling" or fullname.startswith("nixl.ssd_pooling."):
            raise AssertionError("default backend attempted an SSD Pooling import")

sys.meta_path.insert(0, RejectSsdPooling())
import kvcr
from _kvcr_test_utils import FakeBytesControl, FakeNixlAgent, FakePrimaryPinning
from _kvcr_test_utils import _buffer_region, _new_kvcr
from test_g3 import _deposit, _new_g3_kvcr
from kvcr.types import BlockKey, CacheTier, QueryStatus

runner = _new_kvcr(FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl())
assert runner._core._g3 is None
runner.close()
with tempfile.TemporaryDirectory() as directory:
    page_size = os.sysconf("SC_PAGE_SIZE")
    local = ctypes.create_string_buffer(page_size)
    primary = ctypes.create_string_buffer(page_size * 2)
    runner = _new_g3_kvcr(
        Path(directory), local, framework_regions=[_buffer_region(primary, page_size)]
    )
    try:
        first, second = BlockKey(b"first"), BlockKey(b"second")
        assert _deposit(runner, first, 0).success
        assert _deposit(runner, second, 1).success
        assert runner.query((first,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    finally:
        runner.close()
assert "nixl.ssd_pooling" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("codec", [msgspec.json, msgspec.msgpack])
@pytest.mark.parametrize("payload", [{}, {"g3": None}])
def test_existing_configuration_decoding_remains_compatible(codec, payload) -> None:
    config = codec.decode(codec.encode(payload), type=KVCRBackendConfigs)
    assert config.g3 is None and config._selected_g3 is None
    assert msgspec.convert(payload, type=KVCRBackendConfigs) == config


def test_optional_configuration_decodes_without_native_dependency() -> None:
    config = msgspec.json.decode(
        b'{"ssd_pooling_g3":{"agent_config":{"name":"owner"},"namespace":"kv.hex-v1"}}',
        type=KVCRBackendConfigs,
    )
    assert isinstance(config.ssd_pooling_g3, SsdPoolingG3Options)
    assert config._selected_g3 is config.ssd_pooling_g3
    assert config.g3 is None


def test_configuration_rejects_two_selected_backends(tmp_path) -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        KVCRBackendConfigs(
            g3=G3Options(paths=(tmp_path / "g3.data",), capacity_bytes_per_file=4096),
            ssd_pooling_g3=SsdPoolingG3Options(
                agent_config={"name": "owner"}, namespace="kv.hex-v1"
            ),
        )


@pytest.mark.parametrize("codec", [msgspec.json, msgspec.msgpack])
def test_existing_file_configuration_decoding_remains_compatible(codec) -> None:
    payload = {"g3": {"paths": ["/cache/data"], "capacity_bytes_per_file": 4096}}

    def path_hook(cls, value):
        assert cls is Path
        return Path(value)

    config = codec.decode(
        codec.encode(payload), type=KVCRBackendConfigs, dec_hook=path_hook
    )
    assert config.g3 == G3Options(
        paths=(Path("/cache/data"),), capacity_bytes_per_file=4096
    )
    assert config._selected_g3 is config.g3
    assert (
        msgspec.convert(payload, type=KVCRBackendConfigs, dec_hook=path_hook) == config
    )


def test_existing_backend_configuration_positional_arguments_are_unchanged() -> None:
    options = G3Options(paths=(Path("/cache/data"),), capacity_bytes_per_file=4096)
    remote = RemoteFWDramOptions(eager_ctrl_connect=False)
    config = KVCRBackendConfigs([], None, options, remote)
    assert config.g3 is options
    assert config.remote_fw_dram is remote
    assert config.ssd_pooling_g3 is None
