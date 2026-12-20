# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Peer control dispatch over the framework transport."""

from types import SimpleNamespace
from unittest.mock import Mock

import msgspec

from kvcr.backends.remote_fw_dram import _RemoteFWDram
from kvcr.backends.remote_ops import _TargetMetadata


def test_g3_batch_bound_preserves_dram_and_malformed_start_write():
    remote = _RemoteFWDram.__new__(_RemoteFWDram)
    remote._kvcr = SimpleNamespace(_timer=lambda: None, _poll_g3_control=Mock())
    remote._control = Mock()
    remote._handle_target_metadata = Mock()
    remote._handle_malformed_start_write = Mock(return_value=False)
    progress = Mock()
    g3 = [
        (
            msgspec.msgpack.encode({"type": "kvcr_g3", "g3_request": {"token": i}}),
            0.0,
        )
        for i in range(257)
    ]
    malformed = msgspec.msgpack.encode({"type": "start_write", "op_handle": 1})
    metadata = _TargetMetadata()
    remote._control.recv.return_value = [
        *g3[:256],
        (malformed, 1.0),
        g3[256],
        (msgspec.msgpack.encode(metadata), 2.0),
    ]

    assert remote._process_control_messages(progress)

    remote._control.recv.assert_called_once_with()
    remote._handle_target_metadata.assert_called_once_with(progress, metadata)
    remote._handle_malformed_start_write.assert_called_once()
    assert remote._handle_malformed_start_write.call_args.args[:2] == (
        progress,
        malformed,
    )
    remote._kvcr._poll_g3_control.assert_called_once()
    (messages,) = remote._kvcr._poll_g3_control.call_args.args
    assert [message.g3_request["token"] for message in messages] == list(range(256))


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
        assert runner._core._remote_fw_dram._control is control
    finally:
        runner.close()
        runner.close()
