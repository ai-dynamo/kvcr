# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A capacity-only Guard: no claimant, layout pinned by the first writer."""

import ctypes
import os
from contextlib import closing
from unittest.mock import Mock

import msgspec
import pytest
import zmq
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    _router_hint,
    _use_nixl_agent,
    _wait_until,
    free_port,
)
from test_guard import _TEST_DIGEST, _TEST_SPEC, _fake_attachment, _guard
from test_hints_fetch import _envelope, _independent
from test_kvcr_remote_target import _CopyingWriteAgent, _Pair, _Peer, _set_digest

from kvcr.backends.remote_ops import _FetchGroup, _KeysToFetch, _TargetMetadata
from kvcr.runtime.control_channels import KVCRServiceError, ZmqPeerControlChannel
from kvcr.service import guard as guard_module
from kvcr.service.server import _KVCRService
from kvcr.types import BlockKey, CacheTier, QueryStatus

_LAYOUT = [("", 16)]
_KEY = BlockKey((1).to_bytes(8, "big"))


def _offer(layouts=_LAYOUT, digest=_TEST_DIGEST, endpoint="tcp://worker:1"):
    size = layouts[0][1] if layouts else 16
    return msgspec.msgpack.encode(
        _KeysToFetch(
            action_id="copy",
            message_id="m1",
            move=False,
            groups=(_FetchGroup((_KEY,), (1,), ("",), (size,)),),
            sender_control_endpoint=endpoint,
            sender_incarnation="worker-process",
            pool_layouts=layouts,
            compatibility_digest=digest,
        )
    )


class _GuardPeer:
    """The Guard in a `_Pair`, with each poll standing in for its actor thread."""

    def __init__(self):
        self.agent = _CopyingWriteAgent(metadata=b"guard")
        self.control = FakeBytesControl("tcp://guard:1", answers=False)
        self.control.close = lambda: None
        self.results = {}
        self.kvcr = self
        self.memory = ctypes.create_string_buffer(_TEST_SPEC.mapping_bytes)
        self.guard = _guard(capacity_control=self.control)
        self.guard._recovery.attachment = _fake_attachment()
        self.guard._recovery.attachment.address = ctypes.addressof(self.memory)

    def poll_completed(self):
        with _use_nixl_agent(self.agent):
            self.guard._poll()
        assert self.guard._failure is None
        return ()


def test_capacity_guard_pulls_an_offered_block_and_serves_it():
    pair = _Pair()
    guard = pair.target = _GuardPeer()
    writer, reader = pair.source, _Peer("reader")
    for peer in (writer, reader):
        _set_digest(peer, _TEST_DIGEST)
    writer.deposit(_KEY)
    writer.agent.state = guard.agent.state = "DONE"
    with closing(guard.guard):
        writer.kvcr.submit_hint(
            _envelope(_independent("copy", "tcp://guard:1", [1], "kv.prefetch"))
        )
        pair.until(
            lambda: (
                guard.guard._serving
                and guard.guard._core.query((_KEY,))
                == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
            )
        )

        pair.source = reader
        pair.offsets[0] = [0, 0]
        reader.kvcr.submit_hint(_router_hint("tcp://guard:1", (1,)), "read")
        handle = reader.kvcr.deliver({_KEY: [reader.ref(1)]}, request_id="read")
        pair.until(lambda: handle in reader.results)
        assert reader.results[handle][_KEY].success
        assert reader.primary.raw[16:] == b"a" * 16


def test_first_acceptable_offer_pins_the_layout(monkeypatch):
    core = Mock()
    monkeypatch.setattr(guard_module, "_KVCRCore", Mock(return_value=core))
    peer = _GuardPeer()
    guard = peer.guard
    with pytest.raises(KVCRServiceError, match="capacity-only"):
        guard.claim(Mock(), Mock(), ("127.0.0.1", 1))

    peer.control.incoming.extend(
        [
            b"junk",
            msgspec.msgpack.encode(_TargetMetadata()),
            _offer(digest=None),
            _offer(digest="other"),
            _offer(layouts=None),
            _offer(layouts=[("", 64)]),  # Larger than the pool.
            _offer(layouts=[("a", 16), ("b", 16)]),  # More pools than the Guard has.
        ]
    )
    peer.poll_completed()
    assert guard._configured is None and not guard._serving
    guard_module._KVCRCore.assert_not_called()

    # Once the layout is pinned, the worker checks the pull instead.
    later = _offer(layouts=[("", 8)], digest="other")
    peer.control.incoming.extend([_offer(), later])
    peer.poll_completed()
    config, _, backends = guard_module._KVCRCore.call_args.args
    assert config.pool_layouts == _LAYOUT
    assert backends.remote_fw_dram.compatibility_digest == _TEST_DIGEST
    core.start.assert_called_once_with()
    assert guard._serving
    received = core._independent_hint_handler.receive.call_args_list
    assert [call.args[0].pool_layouts for call in received] == [_LAYOUT, [("", 8)]]


def test_service_hands_the_guard_channel_to_its_core(tmp_path):
    """The Guard reads the first offer and its core then uses the same socket."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    guard_port, worker_port = free_port(), free_port()
    worker_endpoint = f"tcp://127.0.0.1:{worker_port}"
    context = zmq.Context.instance()
    with (
        _use_nixl_agent(FakeNixlAgent()),
        closing(context.socket(zmq.PULL)) as replies,
        closing(context.socket(zmq.PUSH)) as offers,
        closing(
            _KVCRService(
                tmp_path / "service.sock",
                tmp_path,
                guard_count=1,
                pool_sizes_bytes=(page_size,),
                compatibility_digest=_TEST_DIGEST,
                journal_bytes=2 * page_size,
                capacity_control=ZmqPeerControlChannel(
                    "127.0.0.1", guard_port, "127.0.0.1"
                ),
            )
        ) as service,
    ):
        offers.linger = replies.linger = 0
        replies.setsockopt(zmq.RCVTIMEO, 5000)
        replies.bind(worker_endpoint)
        offers.connect(f"tcp://127.0.0.1:{guard_port}")
        offers.send(_offer(layouts=[("", page_size)], endpoint=worker_endpoint))

        request = msgspec.msgpack.decode(replies.recv())
        assert request["type"] == "target_metadata"
        assert request["sender_control_endpoint"] == f"tcp://127.0.0.1:{guard_port}"
        assert request["compatibility_digest"] == _TEST_DIGEST
        assert request["pool_layouts"] == [["", page_size]]

        core = service._registry._guards[0]._core
        received = Mock(wraps=core._independent_hint_handler.receive)
        core._independent_hint_handler.receive = received
        offers.send(_offer(layouts=[("", page_size)], endpoint=worker_endpoint))
        _wait_until(lambda: received.called, timeout=5)
