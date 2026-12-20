# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One shared transport has explicit, independent protocol inboxes."""

from unittest.mock import Mock

import msgspec

from kvcr.control_dispatch import _ControlDispatcher


def test_control_channels_preserve_dram_bytes_and_own_transport_once():
    dram = msgspec.msgpack.encode({"type": "target_metadata", "body": b"unchanged"})
    g3 = msgspec.msgpack.encode({"type": "kvcr_g3", "g3_request": {"token": "x"}})
    transport = Mock(endpoint="tcp://local:1")
    transport.recv.return_value = [(dram, 1.0), (g3, 2.0), (b"invalid", 3.0)]
    dispatcher = _ControlDispatcher(transport)
    dispatcher.dram.initialize()
    dispatcher.g3.initialize()
    assert dispatcher.poll()
    assert dispatcher.dram.recv() == [(dram, 1.0), (b"invalid", 3.0)]
    assert dispatcher.g3.recv() == [g3]
    assert dispatcher.g3.recv() == []
    dispatcher.g3.send("tcp://peer:2", g3)
    transport.send.assert_called_once_with("tcp://peer:2", g3)
    assert dispatcher.g3.endpoint == dispatcher.dram.endpoint == transport.endpoint
    dispatcher.dram.close()
    dispatcher.g3.close()
    transport.initialize.assert_called_once_with()
    transport.close.assert_called_once_with()


def test_g3_inbox_bound_does_not_drop_dram_messages():
    g3 = msgspec.msgpack.encode({"type": "kvcr_g3"})
    dram = msgspec.msgpack.encode({"type": "start_write"})
    transport = Mock()
    transport.recv.return_value = [(g3, 1.0), (g3, 2.0), (dram, 3.0), (g3, 4.0)]
    dispatcher = _ControlDispatcher(transport, g3_capacity=2)
    dispatcher.poll()
    assert dispatcher.g3.recv() == [g3, g3]
    assert dispatcher.dram.recv() == [(dram, 3.0)]


def test_transport_without_optional_lifecycle_hooks():
    class Control:
        def recv(self):
            return []

        def send(self, endpoint, message):
            return True

    dispatcher = _ControlDispatcher(Control())
    dispatcher.initialize()
    assert not dispatcher.poll()
    dispatcher.close()


def test_initialization_failure_still_closes_transport():
    transport = Mock()
    transport.initialize.side_effect = RuntimeError("initialization failed")
    dispatcher = _ControlDispatcher(transport)
    import pytest

    with pytest.raises(RuntimeError, match="initialization failed"):
        dispatcher.dram.initialize()
    dispatcher.dram.close()
    transport.close.assert_called_once_with()


def test_core_preserves_framework_control_binding_and_recovery_hooks():
    from _kvcr_test_utils import (
        FakeBytesControl,
        FakeNixlAgent,
        FakePrimaryPinning,
        _new_kvcr,
    )

    control = FakeBytesControl()
    control.control_bind_address = Mock(return_value=("127.0.0.1", 1234))
    control.adopt_listener = Mock()
    runner = _new_kvcr(FakeNixlAgent(), FakePrimaryPinning(), control)
    try:
        assert runner._core.framework_control is control
        assert runner._core.framework_control.control_bind_address() == (
            "127.0.0.1",
            1234,
        )
        runner._core.framework_control.adopt_listener(11)
        control.adopt_listener.assert_called_once_with(11)
        assert (
            runner._core._remote_fw_dram._control
            is runner._core._control_dispatcher.dram
        )
    finally:
        runner.close()
        runner.close()
