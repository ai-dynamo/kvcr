# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native SSD authority stays outside Guard's shared-pool recovery records."""

import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
from _kvcr_test_utils import _PrefixAdapter
from test_ssd_pooling_g3 import pooling_module
from test_ssd_pooling_local import local_backend as local_backend
from test_ssd_pooling_local import publish

from kvcr.backends.local_dram_pools import _LocalDramResidency, _LocalDramState
from kvcr.g3_adapters.file.backend import _G3Residency
from kvcr.g3_adapters.ssd_pooling.backend import _NativeResidency
from kvcr.runtime.core import _BlockRecord, _KVCRCore
from kvcr.service.recovery_journal import (
    _attach_journal,
    _project_recovery_record,
    _recovery_frames,
    _RecoveryMirror,
)
from kvcr.types import BlockKey


def recovered(slot=0, *, g3=None):
    return _BlockRecord(
        local_dram=_LocalDramResidency([("", slot)], _LocalDramState.READY),
        g3=g3,
        position=slot,
    )


def test_native_projection_is_shared_by_journal_and_handback(local_backend):
    adapter, _, core, _ = local_backend
    key, native_only = BlockKey(b"overlap"), BlockKey(b"native-only")
    record = recovered(g3=_NativeResidency(42))
    mirror = _RecoveryMirror(("",))
    journal = SimpleNamespace(
        publish=Mock(side_effect=lambda *args: (mirror.apply(*args), True)[1]),
        invalidate=Mock(),
    )
    local = SimpleNamespace(observe_residency=Mock())
    _attach_journal(local, journal, adapter)
    notify = local.observe_residency.call_args.args[0]
    notify(key, record)
    frames = list(
        _recovery_frames(
            {key: record, native_only: _BlockRecord(g3=_NativeResidency(43))}
        )
    )
    assert len(frames) == 1
    assert journal.publish.call_args.args == frames[0]
    assert msgspec.msgpack.decode(frames[0][2]) == [[["", 0]], None, 0, None]
    # A callback for native-only SSD state does not publish a Guard location.
    publish(adapter, native_only)
    assert journal.publish.call_count == 1
    # Retiring G2 while SSD remains MUST withdraw the old Guard slot.
    record.local_dram = None
    notify(key, record)
    assert msgspec.msgpack.decode(journal.publish.call_args.args[2]) == [
        None,
        None,
        0,
        None,
    ]
    assert list(_recovery_frames({key: record})) == []
    assert mirror.take_records() == {}
    assert core._block_record_map[native_only].g3 is not None


@pytest.mark.parametrize("state", [_LocalDramState.FILLING, _LocalDramState.DISCARDING])
def test_uncommitted_g2_is_not_recovered_even_with_native_g3(state):
    record = recovered(g3=_NativeResidency(1))
    record.local_dram.state = state
    assert list(_recovery_frames({BlockKey(b"x"): record})) == []


def test_original_file_projection_retains_identical_slot_wire():
    projected = _project_recovery_record(recovered(g3=_G3Residency(("",), (19,))))
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(projected)) == [
        [["", 0]],
        [[""], [19]],
        0,
        None,
    ]


def test_mirror_adoption_strips_native_authority_and_preserves_overlap_g2():
    overlap, ssd = BlockKey(b"overlap"), BlockKey(b"ssd")
    records = {
        overlap: recovered(g3=_NativeResidency(1)),
        ssd: _BlockRecord(g3=_NativeResidency(2)),
    }
    mirror = _RecoveryMirror(("",))
    mirror.adopt(records)
    result = mirror.take_records()
    assert result is records and set(result) == {overlap}
    assert result[overlap].g3 is None
    assert result[overlap].local_dram.slots == (("", 0),)


@pytest.mark.parametrize("arrival", ["before", "during", "queued", "after"])
def test_authoritative_callbacks_merge_g2_without_duplicate_policy_admission(
    local_backend, arrival
):
    adapter, _, core, _ = local_backend
    overlap, g2_only, ssd_only = (
        BlockKey(value) for value in (b"overlap", b"g2", b"ssd")
    )
    core._g3 = adapter
    core._key_history_enabled = False
    core._policy = SimpleNamespace(on_ingest=Mock(), on_remove=Mock())
    core._on_ingest = lambda *args: _KVCRCore._on_ingest(core, *args)
    core._on_remove = lambda *args: _KVCRCore._on_remove(core, *args)
    core._local_dram = SimpleNamespace(
        adopt_recovery_slots=Mock(),
        rank_recovered=Mock(),
        _size_bytes=lambda r: 4096,
    )

    core._local_dram = SimpleNamespace(
        _pools=core._local_dram, _get_router_hash=lambda *args: None
    )

    def callbacks():
        publish(adapter, overlap)
        publish(adapter, ssd_only)

    if arrival == "before":
        callbacks()
    elif arrival == "during":
        core._local_dram._pools.adopt_recovery_slots.side_effect = lambda records: (
            callbacks()
        )
    elif arrival == "queued":
        from test_ssd_pooling_g3 import event

        for sequence, key in enumerate((overlap, ssd_only), 1):
            callback = event(adapter, sequence=sequence)
            callback["key"] = bytes(key).hex().encode()
            adapter._handoff([callback])
    g2 = recovered(0)
    _KVCRCore.adopt_recovery_records(core, {overlap: g2, g2_only: recovered(1)})
    if arrival == "after":
        callbacks()
    elif arrival == "queued":
        adapter.poll_main(())
    assert core._block_record_map[overlap].local_dram is g2.local_dram
    assert adapter.is_ready(overlap) and adapter.is_ready(ssd_only)
    assert core._block_record_map[g2_only].g3 is None
    calls = core._policy.on_ingest.call_args_list
    assert [call.args[0].block_key for call in calls].count(overlap) == 1
    assert [call.args[0].block_key for call in calls].count(g2_only) == 1
    assert [call.args[0].block_key for call in calls].count(ssd_only) == 1
    publish(adapter, overlap, "REMOVED")
    assert core._block_record_map[overlap].local_dram is g2.local_dram
    core._policy.on_remove.assert_not_called()


def test_empty_native_index_never_interprets_old_file_slots(local_backend):
    adapter, _, core, _ = local_backend
    overlap, stale = BlockKey(b"g2"), BlockKey(b"stale")
    core._g3 = adapter
    core._key_history_enabled = False
    core._policy.on_ingest = Mock()
    core._local_dram = SimpleNamespace(
        adopt_recovery_slots=Mock(), rank_recovered=Mock(), _size_bytes=lambda r: 4096
    )
    core._local_dram = SimpleNamespace(
        _pools=core._local_dram, _get_router_hash=lambda *args: None
    )
    _KVCRCore.adopt_recovery_records(
        core,
        {
            overlap: recovered(g3=_G3Residency(("",), (2,))),
            stale: _BlockRecord(g3=_G3Residency(("",), (3,))),
        },
    )
    assert set(core._block_record_map) == {overlap}
    assert core._block_record_map[overlap].local_dram is not None
    assert core._block_record_map[overlap].g3 is None
    assert not adapter.is_ready(stale)
    core._policy.on_ingest.assert_called_once()


def test_claim_uses_existing_g2_configuration_and_keeps_native_options(monkeypatch):
    from test_ssd_pooling_g3 import options

    from kvcr.config import (
        KVCRBackendConfigs,
        KVCRConfig,
        KVCRGuardConfig,
        LocalDramOptions,
    )
    from kvcr.service import recovery_journal as recovery

    selected = options()
    config = KVCRConfig("primary", [("", 4096)])
    backend = KVCRBackendConfigs(ssd_pooling_g3=selected)
    hold = SimpleNamespace(
        _attachment=object(), _pools=(), local_dram=LocalDramOptions([("", 4096, 4096)])
    )
    client = SimpleNamespace(claim=Mock(return_value=hold))
    monkeypatch.setattr(recovery, "KVCRClient", lambda path: client)
    monkeypatch.setattr(recovery, "read_handback", lambda *args: _RecoveryMirror(("",)))
    bindings = SimpleNamespace(
        framework_control=SimpleNamespace(
            control_bind_address=lambda: ("127.0.0.1", 1234), adopt_listener=Mock()
        )
    )
    claimed = recovery.claim_guarded_pool(
        config, KVCRGuardConfig("socket", 0, "digest"), bindings, backend
    )
    assert client.claim.call_args.args[4] is None
    build = Mock()
    monkeypatch.setattr(recovery, "_KVCRCore", build)
    recovery.claimed_core(config, bindings, backend, claimed)
    received = build.call_args.args[2]
    assert received.ssd_pooling_g3 is selected and received.g3 is None
    assert received.local_dram is hold.local_dram


@pytest.mark.parametrize("stage", ["registration"])
@pytest.mark.parametrize("cleanup_owner", ["native", "common"])
def test_guard_hold_survives_failed_startup_until_both_agents_stop(
    monkeypatch, stage, cleanup_owner
):
    from _kvcr_test_utils import (
        FakeBytesControl,
        FakeNixlAgent,
        FakePrimaryPinning,
        _use_nixl_agent,
    )
    from test_ssd_pooling_g3 import AgentDouble, options

    from kvcr import api
    from kvcr.api import KVCR, KVCRBindings
    from kvcr.config import (
        KVCRBackendConfigs,
        KVCRConfig,
        KVCRGuardConfig,
        LocalDramOptions,
    )
    from kvcr.g3_adapters.ssd_pooling import backend as ssd_pooling
    from kvcr.service import recovery_journal as recovery
    from kvcr.types import KVCRStartupError

    backing = ctypes.create_string_buffer(4096)
    selected = options()
    hold = SimpleNamespace(
        local_dram=LocalDramOptions([("", ctypes.addressof(backing), 4096)]),
        _attachment=object(),
        _incarnation=None,
        hand_listener_to=Mock(),
        release=Mock(),
        backing=backing,
    )
    mirror = _RecoveryMirror(("",))
    mirror.adopt({BlockKey(b"g2"): recovered()})
    claimed = recovery.ClaimedPool(hold, mirror, Mock())
    monkeypatch.setattr(recovery, "claim_guarded_pool", lambda *args: claimed)
    monkeypatch.setattr(recovery, "RecoveryJournal", lambda attachment: object())
    monkeypatch.setattr(recovery, "_attach_journal", Mock())
    created = []

    class FailingAgent(AgentDouble):
        def __init__(self, config):
            super().__init__(config)
            self.fail_close = cleanup_owner == "native"
            created.append(self)
            config["key_change_callback"](
                [
                    {
                        "kind": "STORED",
                        "namespace": selected.namespace,
                        "key": b"737364",
                        "owner": config["name"],
                        "sequence": 1,
                    }
                ]
            )

        def register_memory(self, regions):
            super().register_memory(regions)
            if stage == "registration" and cleanup_owner == "native":
                raise RuntimeError("partial native registration")

        def get_results(self, handle):
            result = super().get_results(handle)
            if stage == "replay":
                result["status"] = "ERROR"
            return result

    monkeypatch.setattr(
        ssd_pooling, "import_module", lambda name: pooling_module(FailingAgent)
    )
    common = FakeNixlAgent()
    original_register = common.register_memory
    original_deregister = common.deregister_memory
    if cleanup_owner == "common":
        common.deregister_memory = lambda *args: False
        if stage == "registration":
            common.register_memory = Mock(
                side_effect=RuntimeError("partial common registration")
            )
    pinning = FakePrimaryPinning()
    before = len(api._NONQUIESCENT_STARTUP_RESOURCES)
    with _use_nixl_agent(common), pytest.raises(KVCRStartupError):
        KVCR(
            KVCRConfig(
                "replacement",
                [("", 4096)],
                nixl_listen_port=1,
                startup_timeout_seconds=1,
            ),
            KVCRBindings(
                pinning.request_pin,
                pinning.poll_pin_results,
                pinning.release_pin,
                framework_control=FakeBytesControl(),
                key_adapter=_PrefixAdapter(),
            ),
            KVCRBackendConfigs(ssd_pooling_g3=selected),
            KVCRGuardConfig("socket", 0, "digest"),
        )
    assert len(api._NONQUIESCENT_STARTUP_RESOURCES) == before + 1
    core, retained_hold = api._NONQUIESCENT_STARTUP_RESOURCES[-1]
    assert retained_hold is hold and hold.backing is backing
    assert not core.is_quiescent()
    assert core._g3._staging._mapping is not None
    assert created[0].register_calls == 1
    hold.release.assert_not_called()
    # Repair teardown explicitly for the fixture. The failed public constructor
    # keeps its hold until process exit rather than exposing uncertain pool bytes.
    created[0].fail_close = False
    common.register_memory = original_register
    common.deregister_memory = original_deregister
    with pytest.raises(RuntimeError, match="startup/registration failed"):
        core.close()
    assert core.is_quiescent()
    hold.release.assert_not_called()
    hold.release(activated=False)
    assert core._g3._staging._mapping is None
    assert api._NONQUIESCENT_STARTUP_RESOURCES.pop() == (core, hold)
