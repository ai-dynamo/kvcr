# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Core KVCR API, lifecycle, and close-contract tests."""

import ctypes
import logging
import mmap
import threading
from contextlib import nullcontext, suppress
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
from _kvcr_test_utils import (
    _OPEN_KVCRS,
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    FakeTelemetryStats,
    _mem_descriptor,
    _new_kvcr,
    _new_local_kvcr,
    _op_entries,
    _poll_until,
    _PrefixAdapter,
    _router_hint,
)

from kvcr import KVCR, KVCRBindings
from kvcr import api as kvcr_api
from kvcr.backends.local_disk import _G3Residency
from kvcr.backends.local_dram_pools import _LocalDramResidency, _LocalDramState
from kvcr.backends.remote_sources import _FwMemResidency
from kvcr.config import (
    G3Options,
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
)
from kvcr.runtime import progress as kvcr_progress
from kvcr.runtime.core import _BlockRecord
from kvcr.runtime.progress import _TransferRef
from kvcr.service import recovery_journal as kvcr_recovery
from kvcr.service.memory import KVCRPoolSpec
from kvcr.service.protocol import KVCRPoolHold
from kvcr.types import (
    BlockKey,
    CacheTier,
    InventoryEvent,
    KVCRStartupError,
    MemoryRef,
    OpEntryStatus,
    RegionDescriptor,
)


def _fake_hold(**fields: Any) -> SimpleNamespace:
    """A hold double that hands its listener over exactly like the real one."""
    fields.setdefault("_pools", ())
    hold = SimpleNamespace(_incarnation=None, _dead_incarnations=(), **fields)
    hold.hand_listener_to = partial(KVCRPoolHold.hand_listener_to, hold)
    return hold


@pytest.mark.parametrize(
    "provided",
    [
        ("request_pin", "poll_pin_results"),
        ("request_pin", "release_pin"),
        ("poll_pin_results", "release_pin"),
        ("cancel_pin_request",),
    ],
)
def test_framework_pinning_requires_callbacks(provided):
    with pytest.raises(ValueError, match="pinning requires"):
        KVCR(
            KVCRConfig("source", [("", 16)]),
            KVCRBindings(
                key_adapter=_PrefixAdapter(), **dict.fromkeys(provided, Mock())
            ),
            KVCRBackendConfigs(),
        )


@pytest.mark.parametrize(
    "option,value",
    [("startup_timeout_seconds", v) for v in (0, True, 1.5)]
    + [("partial_delivery_grace_ms", -1), ("register_dram_for_gpu", "False")],
)
def test_invalid_config_option_is_rejected(option, value):
    with pytest.raises(ValueError, match=option):
        KVCR(
            KVCRConfig("startup-test", [("", 16)], **{option: value}),
            KVCRBindings(key_adapter=_PrefixAdapter()),
            KVCRBackendConfigs(),
        )


def test_configured_startup_budget_reaches_progress(monkeypatch):
    monkeypatch.setattr(kvcr_progress, "_STARTUP_TIMEOUT_SECONDS", 0)
    runner = _new_kvcr(
        FakeNixlAgent(),
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig("startup-test", [("", 16)], startup_timeout_seconds=1),
    )
    assert runner._core._progress._startup_timeout_seconds == 1


def test_local_dram_observer_reports_only_stable_slot_changes() -> None:
    """Observers see only stable transitions: bytes READY in a slot, then gone."""
    block_size = 16
    primary = ctypes.create_string_buffer(block_size * 3)
    primary.raw = b"a" * block_size + b"b" * block_size + b"c" * block_size
    local = ctypes.create_string_buffer(block_size)
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr = _new_local_kvcr(
        agent,
        local,
        1,
        framework_regions=[
            RegionDescriptor(addr=ctypes.addressof(primary), size=block_size, count=3)
        ],
    )
    backend = kvcr._core._local_dram
    assert backend is not None
    keys = tuple(BlockKey(f"k{index}".encode()) for index in range(3))
    observed: list[tuple[BlockKey, int | None]] = []

    def observe(key: BlockKey, record: _BlockRecord) -> None:
        residency = record.local_dram
        if residency is None:
            assert 0 not in backend._pools._free_slots
        else:
            assert residency.state is _LocalDramState.READY
            assert local.raw == bytes((ord("a") + keys.index(key),)) * block_size
        observed.append((key, None if residency is None else list(residency.slots)))

    backend._pools.observe_residency(observe)
    first = kvcr.deposit({keys[0]: [_mem_descriptor(0)]})
    _poll_until(kvcr, lambda done: first in dict(done))
    assert observed == [(keys[0], [("", 0)])]

    with patch.object(
        agent, "make_prepped_xfer", side_effect=RuntimeError("transfer creation failed")
    ):
        failed = kvcr.deposit({keys[1]: [_mem_descriptor(1)]})
        failed_result = dict(_poll_until(kvcr, lambda done: failed in dict(done)))[
            failed
        ]
    assert not failed_result[keys[1]].success
    assert observed == [
        (keys[0], [("", 0)]),
        (keys[0], None),
    ]

    third = kvcr.deposit({keys[2]: [_mem_descriptor(2)]})
    _poll_until(kvcr, lambda done: third in dict(done))
    backend._pools.acquire_sources((keys[2],))
    backend._pools.retire_sources((keys[2],))
    assert len(observed) == 3
    backend._pools.release_sources((keys[2],))
    assert observed[2:] == [
        (keys[2], [("", 0)]),
        (keys[2], None),
    ]


_GUARD_CONFIG = KVCRGuardConfig(
    kvcr_service_socket_path="/tmp/kvcr.sock",
    guard_index=3,
    compatibility_digest="Opaque-Digest",
)
# No Guard has handed anything back, so nothing is at its handback path.
_UNSERVED_POOL = SimpleNamespace(
    mapped_snapshot=lambda: nullcontext(None),
    release_snapshot_region=lambda: None,
    _spec=KVCRPoolSpec(
        pool_id="pool_3",
        path="/tmp/kvcr-pool_3-" + "b" * 32,
        generation="b" * 32,
        device=0,
        inode=0,
        mapping_bytes=8192 + 32,
        journal_bytes=8192,
    ),
)


@pytest.mark.parametrize("guard_config", [None, _GUARD_CONFIG])
@pytest.mark.parametrize("adapter", [None, SimpleNamespace(encode_to_router=1)])
def test_primary_requires_callable_router_encoder(guard_config, adapter):
    with pytest.raises(ValueError, match="key_adapter.*encode_to_router"):
        KVCR(
            KVCRConfig("primary", [("", 16)]),
            KVCRBindings(key_adapter=adapter),
            KVCRBackendConfigs(),
            guard_config,
        )


@pytest.mark.parametrize(
    ("stage", "error", "match", "expected_events"),
    [
        ("control-absent", ValueError, "share its control endpoint", []),
        ("control-cannot-share", ValueError, "share its control endpoint", []),
        (
            "g3-invalid",
            ValueError,
            "page aligned",
            ["claim", "hold.release"],
        ),
        (
            "handback-unreadable",
            RuntimeError,
            "region unreadable",
            ["claim", "hold.release"],
        ),
        (
            "install-fails",
            RuntimeError,
            "install failed",
            ["claim", "core.close", "hold.release"],
        ),
    ],
    ids=[
        "control-absent",
        "control-cannot-share",
        "g3-invalid",
        "handback-unreadable",
        "install-fails",
    ],
)
def test_a_guarded_startup_that_fails_gives_back_everything_it_took(
    tmp_path, monkeypatch, stage, error, match, expected_events
) -> None:
    """Refused before the claim, or unwound after it: core closed, pool returned."""
    events: list[str] = []
    block_size = mmap.PAGESIZE // 2 if stage == "g3-invalid" else 1024
    hold = _fake_hold(
        local_dram=LocalDramOptions([("", 1234, 2 * block_size)]),
        _attachment=_UNSERVED_POOL,
        _control_listener_fd=None,
        release=lambda **_kwargs: events.append("hold.release"),
    )

    def claim(*_args, **_kwargs) -> SimpleNamespace:
        events.append("claim")
        return hold

    monkeypatch.setattr(
        kvcr_recovery, "KVCRClient", Mock(return_value=Mock(claim=claim))
    )
    # Supplying a guard_config opts into both the service pool and the Guard, so
    # a control that cannot share its endpoint is refused before anything is
    # taken.
    control: Any = Mock()
    control.control_bind_address.return_value = ("127.0.0.1", 5555)
    backend_configs = KVCRBackendConfigs()
    if stage == "control-absent":
        control = None
    elif stage == "control-cannot-share":
        control = SimpleNamespace(control_bind_address=None, adopt_listener=None)
    elif stage == "g3-invalid":
        backend_configs = KVCRBackendConfigs(
            g3=G3Options(
                paths=(tmp_path / "g3",),
                capacity_bytes_per_file=mmap.PAGESIZE,
            )
        )
    elif stage == "handback-unreadable":
        # The lease is live well before the caller is handed anything.
        monkeypatch.setattr(
            kvcr_recovery,
            "read_handback",
            Mock(side_effect=RuntimeError("region unreadable")),
        )
    elif stage == "install-fails":
        # The core exists before wiring can fail, and it maps the pool's bytes,
        # so it has to close before the pool goes back.

        class _Core:
            def __init__(self, *_args, **_kwargs) -> None:
                self._local_dram = Mock()
                self._g3 = None
                self._block_record_map: dict = {}

            def close(self) -> None:
                events.append("core.close")

            def is_quiescent(self) -> bool:
                return True

        monkeypatch.setattr(kvcr_recovery, "_KVCRCore", _Core)
        monkeypatch.setattr(kvcr_recovery, "RecoveryJournal", Mock())
        monkeypatch.setattr(kvcr_recovery, "_attach_journal", Mock())
        monkeypatch.setattr(
            kvcr_recovery,
            "install_recovery_records",
            Mock(side_effect=RuntimeError("install failed")),
        )

    with pytest.raises(error, match=match):
        KVCR(
            KVCRConfig(
                nixl_agent_name="target",
                pool_layouts=[("", block_size)],
                nixl_listen_port=1,
            ),
            KVCRBindings(key_adapter=_PrefixAdapter(), framework_control=control),
            backend_configs,
            _GUARD_CONFIG,
        )

    assert events == expected_events


@pytest.mark.parametrize(
    "guard_config",
    [None, _GUARD_CONFIG],
    ids=["local-backends", "service-pool"],
)
@pytest.mark.parametrize("interrupt", [None, KeyboardInterrupt, SystemExit])
def test_startup_timeout_retains_nonquiescent_resources(
    monkeypatch, guard_config, interrupt
) -> None:
    # A guard_config now requires a control that can hand its endpoint over.
    guarded_control = Mock()
    guarded_control.control_bind_address.return_value = ("127.0.0.1", 5555)
    entered = threading.Event()
    unblock = threading.Event()
    hold = _fake_hold(
        local_dram=LocalDramOptions([("", 1234, 8192)]),
        _attachment=_UNSERVED_POOL,
        _control_listener_fd=None,
        release=Mock(),
    )
    retained: list[tuple[object, object | None]] = []
    cores: list[Any] = []
    core_type = kvcr_api._KVCRCore

    def create_core(*args, **kwargs):
        core = core_type(*args, **kwargs)
        cores.append(core)
        ready_wait = core._progress._ready.wait

        def wait_for_ready(timeout):
            assert entered.wait(timeout=1)
            if interrupt is not None:
                raise interrupt("interrupted startup")
            return ready_wait(timeout)

        monkeypatch.setattr(core._progress._ready, "wait", wait_for_ready)
        return core

    def create_agent(*_args, **_kwargs):
        entered.set()
        unblock.wait()
        return FakeNixlAgent()

    monkeypatch.setattr(
        kvcr_recovery,
        "KVCRClient",
        Mock(return_value=Mock(claim=Mock(return_value=hold))),
    )
    # Either path may build it: a plain core in api, a claimed one in recovery.
    monkeypatch.setattr(kvcr_api, "_KVCRCore", create_core)
    monkeypatch.setattr(kvcr_recovery, "_KVCRCore", create_core)
    monkeypatch.setattr(kvcr_recovery, "RecoveryJournal", Mock())
    monkeypatch.setattr(kvcr_api, "_NONQUIESCENT_STARTUP_RESOURCES", retained)
    monkeypatch.setattr(kvcr_progress, "_STARTUP_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(kvcr_progress, "_JOIN_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(kvcr_progress, "nixl_agent", create_agent)
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kwargs: kwargs)

    try:
        with pytest.raises(
            interrupt or KVCRStartupError,
            match=(
                "interrupted startup"
                if interrupt
                else "timed out after 0s .*NIXL agent initialization"
            ),
        ) as exc_info:
            KVCR(
                KVCRConfig(
                    nixl_agent_name="target",
                    pool_layouts=[("", 1024)],
                    nixl_listen_port=1,
                ),
                KVCRBindings(
                    Mock(),
                    Mock(),
                    Mock(),
                    key_adapter=_PrefixAdapter(),
                    framework_control=None if guard_config is None else guarded_control,
                ),
                KVCRBackendConfigs(
                    local_dram=hold.local_dram if guard_config is None else None
                ),
                guard_config,
            )

        if interrupt is None:
            assert isinstance(exc_info.value.__cause__, RuntimeError)
        else:
            assert type(exc_info.value) is interrupt
        assert len(cores) == 1
        core = cores[0]
        assert not core.is_quiescent()
        hold.release.assert_not_called()
        assert retained == [(core, hold if guard_config is not None else None)]
    finally:
        unblock.set()
        if cores:
            cores[0]._progress._thread.join(timeout=1)

    assert not cores[0]._progress._thread.is_alive()
    assert cores[0].is_quiescent()


def test_service_journal_is_attached_before_primary_start(
    tmp_path, monkeypatch
) -> None:
    """Journal, records, and listener are wired in before the core may start."""
    events: list[str] = []
    attachment = _UNSERVED_POOL
    hold = _fake_hold(
        local_dram=LocalDramOptions([("", 1234, 8192)]),
        _attachment=attachment,
        _control_listener_fd=7,
        release=lambda **_kwargs: events.append("hold.release"),
    )
    claim = Mock(return_value=hold)
    local_dram = SimpleNamespace(_pools=object())
    g3 = object()
    core = Mock(_local_dram=local_dram, _g3=g3)
    core.start.side_effect = lambda: events.append("core.start")
    core.close.side_effect = lambda: events.append("core.close")
    constructor = Mock(return_value=core)
    journal = object()

    def make_journal(pool) -> object:
        assert pool is attachment
        events.append("journal")
        return journal

    def attach_journal(local, configured_journal, disk) -> None:
        assert (local, configured_journal, disk) == (local_dram._pools, journal, g3)
        events.append("attach")

    monkeypatch.setattr(
        kvcr_recovery, "KVCRClient", Mock(return_value=Mock(claim=claim))
    )
    monkeypatch.setattr(kvcr_recovery, "_KVCRCore", constructor)
    monkeypatch.setattr(kvcr_recovery, "RecoveryJournal", make_journal)
    monkeypatch.setattr(kvcr_recovery, "_attach_journal", attach_journal)
    monkeypatch.setattr(
        kvcr_recovery,
        "install_recovery_records",
        lambda _core, _records: events.append("install"),
    )
    monkeypatch.setattr(
        kvcr_recovery,
        "clear_recovery_snapshot",
        lambda _pool: events.append("clear"),
    )
    primary_control = Mock()
    primary_control.control_bind_address.return_value = ("127.0.0.1", 5555)
    primary_control.adopt_listener.side_effect = lambda fd: events.append(f"adopt:{fd}")
    g3_config = G3Options(
        paths=(tmp_path / "g3",),
        capacity_bytes_per_file=2 * mmap.PAGESIZE,
    )
    backend_configs = KVCRBackendConfigs(
        g3=g3_config,
        remote_fw_dram=RemoteFWDramOptions(
            backend="REMOTE", backend_options={"num_threads": "8"}
        ),
    )
    controller = KVCR(
        KVCRConfig(nixl_agent_name="target", pool_layouts=[("", mmap.PAGESIZE)]),
        KVCRBindings(key_adapter=_PrefixAdapter(), framework_control=primary_control),
        backend_configs,
        KVCRGuardConfig(
            kvcr_service_socket_path="/tmp/kvcr.sock",
            guard_index=3,
            compatibility_digest="Opaque-Digest",
        ),
    )

    claim.assert_called_once_with(
        3,
        [("", mmap.PAGESIZE)],
        "Opaque-Digest",
        ("127.0.0.1", 5555),
        g3_config,
        "REMOTE",
        {"num_threads": "8"},
    )
    assert constructor.call_args.args[1].framework_control is primary_control
    assert constructor.call_args.args[2].g3 is g3_config
    # The region is consumed after the core starts, and the listener is taken last
    # during adoption -- a failure before that leaves the hold owning the descriptor.
    assert events == [
        "journal",
        "attach",
        "install",
        "adopt:7",
        "core.start",
        "clear",
    ]
    # Disowned once the channel has it, so nothing closes the fd twice.
    assert hold._control_listener_fd is None
    controller.close()
    assert events[-2:] == ["core.close", "hold.release"]
    assert controller._pool_hold is None


def test_service_dram_rejects_explicit_local_dram_before_claim(monkeypatch) -> None:
    client = Mock()
    monkeypatch.setattr(kvcr_recovery, "KVCRClient", client)

    with pytest.raises(ValueError, match="local_dram"):
        KVCR(
            KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 1024)]),
            KVCRBindings(key_adapter=_PrefixAdapter()),
            KVCRBackendConfigs(local_dram=LocalDramOptions([("", 1234, 8192)])),
            _GUARD_CONFIG,
        )

    client.assert_not_called()


@pytest.mark.parametrize("abandon_timeout_ms", [1999, 2000])
def test_kvcr_validates_abandon_timeout(abandon_timeout_ms):
    config = KVCRConfig("target", [("", 16)], abandon_timeout_ms=abandon_timeout_ms)
    expected = pytest.raises(ValueError, match="abandon_timeout_ms")
    with expected if abandon_timeout_ms == 1999 else nullcontext():
        _new_kvcr(FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl(), config)


def test_kvcr_rejects_no_dram_backends() -> None:
    with pytest.raises(ValueError, match="at least one DRAM backend"):
        KVCR(
            KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 16)]),
            KVCRBindings(key_adapter=_PrefixAdapter()),
            KVCRBackendConfigs(),
        )


@pytest.mark.parametrize(
    ("local_opts", "remote_opts", "match"),
    [
        pytest.param({}, "not-a-mapping", "mapping", id="non-mapping"),
        pytest.param({}, {"": "1"}, "non-empty strings", id="empty-key"),
        pytest.param({}, {"num_threads": 2}, "must be a string", id="non-string-value"),
        pytest.param({"num_threads": "2"}, {}, "conflicting", id="local-only-conflict"),
        pytest.param(
            {"num_threads": "2"},
            {"num_threads": "4"},
            "conflicting",
            id="differing-conflict",
        ),
    ],
)
def test_dram_backend_options_validation_and_conflicts(
    tmp_path, local_opts, remote_opts, match: str
) -> None:
    g3_path = tmp_path / "g3.data"
    with pytest.raises(ValueError, match=match):
        KVCR(
            KVCRConfig(nixl_agent_name="target", pool_layouts=[("", mmap.PAGESIZE)]),
            KVCRBindings(
                key_adapter=_PrefixAdapter(), framework_control=FakeBytesControl()
            ),
            KVCRBackendConfigs(
                local_dram=LocalDramOptions(
                    [("", 0x1000, mmap.PAGESIZE)], "UCX", local_opts
                ),
                remote_fw_dram=RemoteFWDramOptions(
                    backend="UCX", backend_options=remote_opts
                ),
                g3=G3Options(paths=(g3_path,), capacity_bytes_per_file=mmap.PAGESIZE),
            ),
        )
    assert not g3_path.exists()


def test_kvcr_rejects_ambiguous_pool_names() -> None:
    bindings = KVCRBindings(key_adapter=_PrefixAdapter())
    for pool_layouts, message in (
        ([("", 8), ("swa", 8)], "empty"),
        ([("swa", 8), ("swa", 8)], "unique"),
        ([("swa:part", 8)], "colon"),
        ([("!swa", 8)], "cannot start with '!'"),
    ):
        config = KVCRConfig(nixl_agent_name="target", pool_layouts=pool_layouts)
        with pytest.raises(ValueError, match=message):
            KVCR(config, bindings, KVCRBackendConfigs())


def test_fetch_requires_layout_for_a_named_single_pool() -> None:
    local = ctypes.create_string_buffer(16)
    kvcr = _new_kvcr(
        FakeNixlAgent(),
        FakePrimaryPinning(),
        FakeBytesControl(),
        KVCRConfig(nixl_agent_name="target", pool_layouts=[("named", 16)]),
        local_dram=LocalDramOptions([("named", ctypes.addressof(local), 16)]),
    )

    key = BlockKey(b"key")
    with pytest.raises(ValueError, match="expected layout"):
        kvcr.fetch((key,))
    # probe() treats expected_layout as optional even when all pools are named.
    probe_handle = kvcr.probe((key,))
    assert list(kvcr.poll_completed()) == [
        (probe_handle, _op_entries({key: (OpEntryStatus.UNAVAILABLE, "not_resident")}))
    ]
    kvcr.fetch((key,), expected_layout=["named"])
    kvcr.fetch((key,), expected_layout=["named:part", "named:other:part:"])
    kvcr.fetch((key,), expected_layout=["named:part", "!missing:part"])
    for layout in (
        ["named:"],
        ["named:*"],
        ["named:part", "named:part"],
        ["missing:part"],
        [],
        ["!missing:part"],
        ["named:part", "!named:part"],
        ["named", "!named"],
        ["!named", "named"],
        ["named:part", "!missing:*"],
    ):
        with pytest.raises(ValueError):
            kvcr.fetch((key,), expected_layout=layout)
        with pytest.raises(ValueError):
            kvcr.deposit({}, expected_layout=layout)
        with pytest.raises(ValueError):
            kvcr.probe((key,), expected_layout=layout)


def _assert_state_lock_available(core) -> None:
    acquired = []

    def try_lock() -> None:
        acquired.append(core._state_lock.acquire(blocking=False))
        if acquired[-1]:
            core._state_lock.release()

    thread = threading.Thread(target=try_lock)
    thread.start()
    thread.join(timeout=1)
    assert acquired == [True]


@pytest.mark.parametrize("method", ["deliver", "deposit", "fetch", "poll_completed"])
def test_caller_preparation_leaves_state_lock_available(monkeypatch, method) -> None:
    local = ctypes.create_string_buffer(16)
    primary = ctypes.create_string_buffer(16)
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr = _new_local_kvcr(
        agent,
        local,
        1,
        framework_regions=[RegionDescriptor(addr=ctypes.addressof(primary), size=16)],
    )
    core = kvcr._core
    owner = core._progress if method == "poll_completed" else core
    boundary = {
        "deliver": "_normalize_descriptors",
        "deposit": "_normalize_descriptors",
        "fetch": "_validate_expected_layout",
        "poll_completed": "take_completed",
    }[method]
    original = getattr(owner, boundary)

    def prepare(*args):
        _assert_state_lock_available(core)
        return original(*args)

    monkeypatch.setattr(owner, boundary, prepare)
    if method == "poll_completed":
        errors = []

        def notify(error):
            _assert_state_lock_available(core)
            errors.append(error)

        monkeypatch.setattr(core, "_on_resilience_event_callback", notify)
        error = RuntimeError("transfer failed")
        core._progress._completed.put(error)
        assert list(kvcr.poll_completed()) == []
        assert errors == [error]
    else:
        key = BlockKey(b"key")
        blocks = {key: [_mem_descriptor(0)]}
        handle = getattr(kvcr, method)((key,) if method == "fetch" else blocks)
        result = dict(_poll_until(kvcr, lambda done: handle in dict(done)))[handle]
        assert result[key].success is (method == "deposit")


def test_get_stats_emits_public_state_metric_name(monkeypatch) -> None:
    kvcr = _new_kvcr(
        FakeNixlAgent(),
        FakePrimaryPinning(),
        FakeBytesControl(),
        KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", 16)],
            enable_telemetry=True,
        ),
    )

    core = kvcr._core
    original_gauge = core._stats.set_gauge

    def set_gauge(*args):
        _assert_state_lock_available(core)
        # Updates during gauge emission belong to the next snapshot.
        core._stats.increase_counter("background-transfer")
        original_gauge(*args)

    def factory():
        _assert_state_lock_available(core)
        return FakeTelemetryStats()

    monkeypatch.setattr(core._stats, "set_gauge", set_gauge)
    monkeypatch.setattr(core, "_stats_factory", factory)
    stats = kvcr.get_stats()

    assert isinstance(stats, FakeTelemetryStats)
    assert {record[1] for record in stats.records} == {"kvcr_state"}
    assert core._stats is not stats
    assert ("counter", "background-transfer", 1, ()) in kvcr.get_stats().records


@pytest.mark.parametrize(
    ("local", "remote", "expected_default", "expected_created"),
    [
        (("LOCAL", {}), None, {"LOCAL"}, []),
        (("LOCAL", {}), ("REMOTE", {}), {"LOCAL", "REMOTE"}, []),
        (
            ("UCCL", {"custom": "1"}),
            ("LIBFABRIC", {"split_batch_size": "16"}),
            set(),
            [
                ("LIBFABRIC", {"split_batch_size": "16", "num_threads": "4"}),
                ("UCCL", {"custom": "1"}),
            ],
        ),
        (
            ("LIBFABRIC", {}),
            ("LIBFABRIC", {"split_batch_size": "16"}),
            set(),
            [("LIBFABRIC", {"split_batch_size": "16", "num_threads": "4"})],
        ),
        (
            ("UCX", {"num_threads": "2"}),
            ("UCX", {"num_threads": "2"}),
            set(),
            [("UCX", {"num_threads": "2"})],
        ),
    ],
    ids=[
        "local-only",
        "defaults",
        "distinct-options",
        "shared-inherits-remote",
        "shared-explicit-threads",
    ],
)
def test_nixl_lifecycle_stays_on_progress_thread(
    monkeypatch,
    local: tuple[str, dict[str, str]],
    remote: tuple[str, dict[str, str]] | None,
    expected_default: set[str],
    expected_created: list[tuple[str, dict[str, str]]],
) -> None:
    from kvcr.types import RegionDescriptor

    main_thread = threading.get_ident()
    lifecycle_threads: list[int] = []
    preparations: list[tuple[str, str, int]] = []
    prep_backends: list[set[str]] = []
    agents: list[Any] = []

    class LifecycleAgent(FakeNixlAgent):
        def __init__(self, name, config):
            lifecycle_threads.append(threading.get_ident())
            super().__init__()
            self.name = name
            self.config = config
            self.created_backends: list[tuple[str, dict[str, str]]] = []
            agents.append(self)

        def create_backend(self, backend, options):
            lifecycle_threads.append(threading.get_ident())
            self.created_backends.append((backend, dict(options)))

        def register_memory(self, descs, mem_type="DRAM"):
            lifecycle_threads.append(threading.get_ident())
            return super().register_memory(descs, mem_type)

        def deregister_memory(self, handle):
            lifecycle_threads.append(threading.get_ident())
            super().deregister_memory(handle)

        def prep_xfer_dlist(self, agent_name, descs, *, mem_type, backends):
            lifecycle_threads.append(threading.get_ident())
            assert len(self.registrations) == 6
            preparations.append((agent_name, mem_type, len(descs)))
            prep_backends.append(set(backends))
            return super().prep_xfer_dlist(
                agent_name, descs, mem_type=mem_type, backends=backends
            )

        def release_dlist_handle(self, handle):
            lifecycle_threads.append(threading.get_ident())
            assert not self.deregistered
            super().release_dlist_handle(handle)

    pinning = FakePrimaryPinning()
    monkeypatch.setattr(kvcr_progress, "nixl_agent", LifecycleAgent)
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kwargs: kwargs)

    local_backend, local_opts = local
    remote_backend, remote_opts = remote or ("REMOTE", {})
    kvcr = KVCR(
        KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("full", 64), ("swa", 32)],
            nixl_listen_port=1234,
        ),
        KVCRBindings(
            pinning.request_pin,
            pinning.poll_pin_results,
            pinning.release_pin,
            key_adapter=_PrefixAdapter(),
            framework_control=FakeBytesControl() if remote is not None else None,
        ),
        KVCRBackendConfigs(
            framework_regions=[
                RegionDescriptor(addr=128, size=64, label="full", count=4),
                RegionDescriptor(
                    addr=1024,
                    size=64,
                    mem_type="VRAM",
                    device_Id=1,
                    label="full:k",
                    stride=128,
                    count=2,
                ),
                RegionDescriptor(
                    addr=1088,
                    size=64,
                    mem_type="VRAM",
                    device_Id=1,
                    label="full:v",
                    stride=128,
                    count=2,
                ),
                RegionDescriptor(
                    addr=1024,
                    size=64,
                    mem_type="VRAM",
                    device_Id=2,
                    label="full:k2",
                    stride=128,
                    count=2,
                ),
            ],
            local_dram=LocalDramOptions(
                [("full", 384, 128), ("swa", 512, 64)], local_backend, local_opts
            ),
            remote_fw_dram=RemoteFWDramOptions(
                backend=remote_backend, backend_options=remote_opts
            ),
        ),
    )
    kvcr.close()

    assert len(agents) == 1
    agent = agents[0]
    assert agent.name == "target"
    assert agent.config["listen_port"] == 1234
    assert agent.config["enable_listen_thread"] is True
    assert set(agent.config["backends"]) == expected_default
    assert agent.created_backends == expected_created
    expected_all = expected_default | {backend for backend, _ in expected_created}
    assert prep_backends == [expected_all] * 4
    assert len(set(lifecycle_threads)) == 1
    assert lifecycle_threads[0] != main_thread
    assert agent.registrations == [
        ([(128, 256, 0, "")], "DRAM"),
        ([(1024, 192, 1, "")], "VRAM"),
        ([(1088, 192, 1, "")], "VRAM"),
        ([(1024, 192, 2, "")], "VRAM"),
        ([(384, 128, 0, "")], "DRAM"),
        ([(512, 64, 0, "")], "DRAM"),
    ]
    assert agent.deregistered == [6, 5, 4, 3, 2, 1]
    assert preparations == [
        ("", "DRAM", 3),
        ("", "VRAM", 3),
        ("target", "DRAM", 3),
        ("target", "VRAM", 3),
    ]
    assert not kvcr._core._progress._prepared


@pytest.mark.parametrize(
    "fields",
    [
        {"addr": -1},
        {"addr": 1 << 64},
        {"size": 0},
        {"stride": 32},
        {"count": 0},
        {"count": True},
        {"stride": 1 << 63, "count": 3},
        {"mem_type": ""},
        {"label": 1},
        {"label": "missing"},
        {"label": "full:"},
        {"size": 32},
    ],
)
def test_registration_is_validated_before_startup(fields) -> None:
    from kvcr.types import RegionDescriptor

    region = RegionDescriptor(**({"addr": 128, "size": 64, "label": "full"} | fields))
    agent = FakeNixlAgent()
    with pytest.raises(ValueError, match="registration"):
        _new_kvcr(
            agent,
            FakePrimaryPinning(),
            FakeBytesControl(),
            KVCRConfig(nixl_agent_name="target", pool_layouts=[("full", 64)]),
            framework_regions=[region],
        )
    assert agent.registrations == []


@pytest.mark.parametrize("count", [2**30, 2**30 + 1])
def test_registration_bounds_aggregate_prepared_indices(count) -> None:
    from kvcr.types import RegionDescriptor

    agent = FakeNixlAgent()
    with pytest.raises(ValueError, match="int32") if count > 2**30 else nullcontext():
        kvcr = _new_kvcr(
            agent,
            FakePrimaryPinning(),
            FakeBytesControl(),
            KVCRConfig(nixl_agent_name="target", pool_layouts=[("full", 1)]),
            framework_regions=[
                RegionDescriptor(
                    addr=index * 2**32, size=1, label=f"full:{index}", count=count
                )
                for index in range(2)
            ],
        )
        kvcr.close()
    assert bool(agent.registrations) == (count == 2**30)


@pytest.fixture
def new_kvcr():
    """Build KVCRs and retain their real progress threads for cleanup."""
    started = []

    def make():
        kvcr = _new_kvcr(FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl())
        _OPEN_KVCRS.remove(kvcr)
        started.append(kvcr._core._progress)
        return kvcr

    yield make
    for progress in started:
        with suppress(Exception):
            progress.close()


class _StubProgress:
    def __init__(self, error: BaseException | None, quiescent: bool) -> None:
        self._error = error
        self._quiescent = quiescent

    def close(self) -> None:
        if self._error is not None:
            raise self._error

    def is_quiescent(self) -> bool:
        return self._quiescent

    def on_thread(self) -> bool:
        return False

    def take_completed(self) -> list[object]:
        return []


def test_close_cleans_backends_once_when_progress_is_quiescent(
    monkeypatch, new_kvcr
) -> None:
    """A quiescent progress loop permits backend teardown exactly once."""
    kvcr = new_kvcr()
    core = kvcr._core
    cleaned: list[str] = []
    monkeypatch.setattr(
        core._remote_fw_dram, "close_main", lambda: cleaned.append("remote")
    )
    monkeypatch.setattr(core, "_progress", _StubProgress(None, quiescent=True))

    kvcr.close()
    assert cleaned == ["remote"]

    kvcr.close()
    assert cleaned == ["remote"], "close must not tear down a second time"


@pytest.mark.parametrize(
    "error",
    [
        None,
        RuntimeError("nixl deregistration failed"),
    ],
    ids=["no_progress_error", "progress_error"],
)
def test_close_preserves_backends_when_progress_is_not_quiescent(
    monkeypatch, new_kvcr, error: BaseException | None
) -> None:
    """Close preserves backends while native state may still reference them."""
    kvcr = new_kvcr()
    core = kvcr._core
    cleaned: list[str] = []
    monkeypatch.setattr(
        core._remote_fw_dram, "close_main", lambda: cleaned.append("remote")
    )
    monkeypatch.setattr(core, "_progress", _StubProgress(error, quiescent=False))
    removal = InventoryEvent((BlockKey(b"last"),), CacheTier.LOCAL_G2, True)
    delivered = []
    monkeypatch.setattr(core, "_inventory_sink_callback", delivered.append)
    core._inventory_events.append(removal)

    expected = str(error) if error is not None else "not quiescent"
    for _ in range(2):
        with pytest.raises(RuntimeError, match=expected):
            kvcr.close()
    assert cleaned == []
    assert delivered == []

    monkeypatch.setattr(core, "_progress", _StubProgress(None, quiescent=True))
    kvcr.close()
    assert delivered == [removal]


def test_block_record_holds_no_set_while_no_operation_is_in_flight() -> None:
    """Pin the storage, not just the behaviour.

    Every observable use of these helpers behaves identically if the empty set
    is kept instead of dropped, so only an explicit check keeps the record from
    quietly growing an allocation per resident block again.
    """
    record = _BlockRecord()
    assert record.in_flight_ops is None
    assert record.active_op_ids == ()

    record.discard_in_flight_op(("target", 1))
    assert record.in_flight_ops is None

    record.add_in_flight_op(("target", 1))
    record.add_in_flight_op(("source", 2))
    assert record.in_flight_ops == {("target", 1), ("source", 2)}

    # The snapshot is what lets a caller retire ops while iterating.
    snapshot = record.active_op_ids
    record.discard_in_flight_op(("target", 1))
    assert set(snapshot) == {("target", 1), ("source", 2)}
    assert record.in_flight_ops == {("source", 2)}

    record.discard_in_flight_op(("source", 2))
    assert record.in_flight_ops is None
    assert record.active_op_ids == ()


def test_resident_records_carry_no_instance_dictionary() -> None:
    """Every record a resident block can hold, so none of them grows one back."""
    for residency in (
        _BlockRecord(),
        _LocalDramResidency([("", 0)], _LocalDramState.READY),
        _G3Residency(("",), (0,)),
        _FwMemResidency([_mem_descriptor()], object()),
    ):
        assert not hasattr(residency, "__dict__"), type(residency).__name__


@pytest.mark.parametrize(
    "release_fails", [False, True], ids=["release-works", "release-also-fails"]
)
def test_close_gives_the_pool_back_when_the_core_errors_but_quiesces(
    monkeypatch, new_kvcr, caplog, release_fails
) -> None:
    """A quiesced core's close error is raised, but the pool release still runs."""
    kvcr = new_kvcr()
    core_error = RuntimeError("core close failed")
    monkeypatch.setattr(kvcr._core, "close", Mock(side_effect=core_error))
    monkeypatch.setattr(kvcr._core, "is_quiescent", lambda: True)
    hold = Mock()
    if release_fails:
        hold.release.side_effect = RuntimeError("release failed")
    kvcr._pool_hold = hold

    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError) as raised:
            kvcr.close()

    assert raised.value is core_error
    hold.release.assert_called_once_with()
    if release_fails:
        # The release failure is a consequence of the core's; it is only logged.
        assert "Failed to release the KVCR pool after close" in caplog.text
    else:
        # Forgotten as well as released, so nothing can give the pool back twice.
        assert kvcr._pool_hold is None


def test_named_reference_validation_and_address_reporting():
    regions = [
        RegionDescriptor(addr=1000, size=16, label="pool:*", stride=64, count=3),
        RegionDescriptor(
            addr=2000,
            size=16,
            mem_type="VRAM",
            device_Id=3,
            label="pool:layer:v:",
            stride=32,
            count=4,
        ),
    ]
    config = KVCRConfig(nixl_agent_name="target", pool_layouts=[("pool", 16)])
    agent = FakeNixlAgent()
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        FakeBytesControl(),
        config,
        framework_regions=regions,
    )
    core = kvcr._core
    ref = MemoryRef(end_point_name="target", label="pool:layer:v:", element_index=2)
    [internal] = core._normalize_descriptors([ref])
    assert internal == _TransferRef("target", 2, "pool:layer:v:")
    with pytest.raises(TypeError, match="must be a list"):
        core._normalize_descriptors((ref,))
    with pytest.raises(ValueError, match="part labels must be unique"):
        core._normalize_descriptors([ref, ref])
    with patch.object(core, "_g3", object()):
        assert core._normalize_descriptors([ref]) == [internal]
    assert core._normalize_descriptors(
        [MemoryRef(end_point_name="target", label="pool:k", element_index=1)]
    ) == [_TransferRef("target", 1, "pool:k")]
    span = core._address_descriptor(internal)
    assert (span.addr, span.size, span.mem_type, span.device_Id) == (
        2064,
        16,
        "VRAM",
        3,
    )
    refs = [internal, internal]
    assert core._descriptor_bytes(refs) == core._descriptor_bytes(iter(refs)) == 32
    with pytest.raises(ValueError, match="element_index"):
        kvcr.deliver(
            {
                BlockKey(b"invalid"): [
                    MemoryRef(
                        end_point_name="target", label="pool:layer:v:", element_index=4
                    )
                ]
            }
        )
    assert agent.xfers == agent.transfers == []
    prefix = MemoryRef(end_point_name="target", element_index=1, label="pool:k")
    for bad in (
        MemoryRef(end_point_name="other", label="pool:layer:v:", element_index=2),
        MemoryRef(end_point_name="target", label="pool:layer:v:", element_index=-1),
        MemoryRef(end_point_name="target", label="pool:layer:v:", element_index=True),
        MemoryRef(end_point_name="target", label="wrong:v", element_index=0),
        MemoryRef(end_point_name="target", label=None, element_index=0),
        MemoryRef(end_point_name="target", label="pool:", element_index=0),
        MemoryRef(end_point_name="target", label="pool:*", element_index=0),
        MemoryRef(end_point_name="target", label="pool", element_index=0),
    ):
        with pytest.raises(ValueError):
            core._normalize_descriptors([prefix, bad])
    for bad in (span, internal):
        with pytest.raises(ValueError, match="must contain only MemoryRef entries"):
            core._normalize_descriptors([bad])
    with pytest.raises(ValueError, match="registration names must be unique"):
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl(),
            config,
            framework_regions=[
                regions[0],
                RegionDescriptor(addr=3000, size=16, label="pool:*"),
            ],
        )


def test_schedule_poll_wakes_on_async_immediate_and_bounded_polls(caplog) -> None:
    schedule_poll = Mock(side_effect=[RuntimeError("schedule boom"), None])
    on_event = Mock()
    inventory = []
    agent = FakeNixlAgent()
    local = (ctypes.c_ubyte * 16)()
    framework = (ctypes.c_ubyte * 16)()
    kvcr = _new_local_kvcr(
        agent,
        local,
        slot_count=1,
        framework_regions=[RegionDescriptor(addr=ctypes.addressof(framework), size=16)],
        on_resilience_event=on_event,
        inventory_sink=inventory.append,
        schedule_poll=schedule_poll,
    )
    schedule_poll.assert_not_called()

    # 1. Immediate completions isolate a callback exception, then coalesce
    # follow-up completions into one poll without rearming on drain.
    with caplog.at_level(logging.WARNING, logger="kvcr.runtime.core"):
        h1 = kvcr.deliver({})
        assert "schedule_poll callback failed" in caplog.text
    h2 = kvcr.deliver({})
    h3 = kvcr.deliver({})
    assert schedule_poll.call_count == 2
    assert list(kvcr.poll_completed()) == [(h1, {}), (h2, {}), (h3, {})]
    assert schedule_poll.call_count == 2

    # 2. Progress finalizes deposits so independent hints can join them.
    # Public results still wake the owner exactly once.
    key = BlockKey((123).to_bytes(8, "big"))
    notified = threading.Event()
    schedule_poll.reset_mock()
    schedule_poll.side_effect = notified.set
    dep = kvcr.deposit({key: [_mem_descriptor()]})
    agent.state = "DONE"
    assert notified.wait(5)
    assert list(kvcr.poll_completed()) == [(dep, _op_entries({key: True}))]
    schedule_poll.assert_called_once()

    # A delivery requires caller finalization. Behind a full batch the first
    # bounded poll must rearm and the second must return the delivery.
    progress = kvcr._core._progress
    batch_size = progress._batch_size
    agent.state = "PROC"
    notified.clear()
    schedule_poll.reset_mock()
    delivery = kvcr.deliver({key: [_mem_descriptor()]})
    for i in range(batch_size):
        progress._completed.put(RuntimeError(f"err-{i}"))
    agent.state = "DONE"
    assert notified.wait(5)
    assert schedule_poll.call_count == 1
    assert list(kvcr.poll_completed()) == []
    assert on_event.call_count == batch_size
    assert schedule_poll.call_count == 2
    assert list(kvcr.poll_completed()) == [(delivery, _op_entries({key: True}))]
    assert schedule_poll.call_count == 2

    # 3. Work arriving during poll_completed() is suppressed and rearms in finally.
    schedule_poll.reset_mock()
    mid_poll_error = RuntimeError("mid-poll")

    def enqueue_during_poll(_error: Exception) -> None:
        progress._completed.put(mid_poll_error)
        kvcr._core._request_poll()
        schedule_poll.assert_not_called()
        on_event.side_effect = None

    on_event.side_effect = enqueue_during_poll
    progress._completed.put(RuntimeError("trigger"))
    assert list(kvcr.poll_completed()) == []
    schedule_poll.assert_called_once()
    assert list(kvcr.poll_completed()) == []
    assert on_event.call_args.args == (mid_poll_error,)
    schedule_poll.assert_called_once()

    # A standalone removal has no public operation to wake the inventory sink.
    inventory.clear()
    notified.clear()
    schedule_poll.reset_mock()
    kvcr.submit_hint(_router_hint(None, action_type="kv.invalidate"))
    assert notified.wait(2)
    assert inventory == []
    assert list(kvcr.poll_completed()) == []
    assert inventory == [InventoryEvent((key,), CacheTier.LOCAL_G2, True)]
    schedule_poll.assert_called_once()
