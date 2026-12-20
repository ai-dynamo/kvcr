# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Correlated metadata and bounded membership across endpoint replacement."""

from copy import deepcopy

import pytest

from kvcr.g3_adapters.ssd_pooling.peers import _PeerDirectory

_FINGERPRINT = "f" * 64


class MembershipAgent:
    def __init__(self):
        self.members = {}
        self.removed = []
        self.fail_add = False
        self.fail_remove = False

    def add_peer(self, owner, endpoint):
        if self.fail_add:
            raise RuntimeError("add failed")
        assert owner not in self.members
        self.members[owner] = deepcopy(endpoint)

    def remove_peer(self, owner):
        if self.fail_remove:
            raise RuntimeError("remove failed")
        self.members.pop(owner)
        self.removed.append(owner)


def directory(number, *, capacity=4, fingerprint=_FINGERPRINT):
    result = _PeerDirectory(capacity, fingerprint)
    lifetime = f"{number:032x}"
    result.capability = {
        "version": 1,
        "owner": f"owner:{lifetime}",
        "lifetime": lifetime,
        "fingerprint": fingerprint,
        "endpoint": {
            "transfer": {"backend": "UCX", "metadata": b"opaque-" + bytes([number])},
        },
    }
    result.agent = MembershipAgent()
    return result


def connect(left, right, *, left_endpoint="left", right_endpoint="right"):
    request = left.begin(right_endpoint)
    response = right.reply(left_endpoint, left.capability["lifetime"], request)
    confirmation = left.receive(
        right_endpoint, right.capability["lifetime"], {"g3_reply": response}
    )
    ready = right.receive(
        left_endpoint, left.capability["lifetime"], confirmation.response
    )
    left.receive(right_endpoint, right.capability["lifetime"], ready.response)
    return request, response, confirmation.response, ready.response


def test_both_directions_are_registered_before_requester_ready():
    left, right = directory(1), directory(2)
    request = left.begin("right")
    response = right.reply("left", left.capability["lifetime"], request)
    assert not right.agent.members and not left.agent.members
    assert left.acquire("right") == (False, None)
    confirmation = left.receive(
        "right", right.capability["lifetime"], {"g3_reply": response}
    )
    assert len(left.agent.members) == 1 and not right.agent.members
    assert left.acquire("right") == (False, None)
    ready = right.receive("left", left.capability["lifetime"], confirmation.response)
    assert len(right.agent.members) == 1
    left.receive("right", right.capability["lifetime"], ready.response)
    resolved, peer = left.acquire("right")
    assert resolved and peer.owner == right.capability["owner"]
    assert (
        left.agent.members[peer.owner]["transfer"]
        == right.capability["endpoint"]["transfer"]
    )
    assert (
        right.agent.members[left.capability["owner"]]["transfer"]
        == left.capability["endpoint"]["transfer"]
    )
    left.release(peer)


def test_stale_reply_and_ready_cannot_replace_new_generation():
    left, old, new = directory(1), directory(2), directory(3)
    _, old_response, _, old_ready = connect(left, old)
    left.begin("right")
    assert (
        left.receive(
            "right", old.capability["lifetime"], {"g3_reply": old_response}
        ).response
        is None
    )
    left.receive("right", old.capability["lifetime"], old_ready)
    assert left.acquire("right") == (False, None)
    connect(left, new)
    left.receive("right", old.capability["lifetime"], {"g3_reply": old_response})
    left.receive("right", old.capability["lifetime"], old_ready)
    assert left.current["right"].owner == new.capability["owner"]
    assert old.capability["owner"] in left.agent.removed


def test_old_accepted_generation_is_retired_only_after_last_user():
    left, old, new = directory(1, capacity=2), directory(2), directory(3)
    connect(left, old)
    _, snapshot = left.acquire("right")
    connect(left, new)
    assert len(left.agent.members) == 2
    assert snapshot.owner in left.retired
    assert snapshot.owner not in left.agent.removed
    left.release(snapshot)
    assert snapshot.owner in left.agent.removed
    assert len(left.agent.members) == 1 and not left.retired


def test_capacity_exhaustion_never_removes_accepted_generation():
    left, old, new = directory(1, capacity=1), directory(2), directory(3)
    connect(left, old)
    _, snapshot = left.acquire("right")
    request = left.begin("right")
    response = new.reply("left", left.capability["lifetime"], request)
    assert (
        left.receive(
            "right", new.capability["lifetime"], {"g3_reply": response}
        ).response
        is None
    )
    assert left.acquire("right") == (True, None)
    assert len(left.agent.members) == len(left.retired) == 1
    left.release(snapshot)
    assert not left.agent.members
    connect(left, new)
    assert len(left.agent.members) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"fingerprint": "0" * 64},
        {"version": 2},
        {"owner": "wrong-owner"},
        {"endpoint": {}},
        {"endpoint": {"transfer": {"backend": "UCX", "metadata": "not-bytes"}}},
        {"endpoint": {"transfer": {"backend": "", "metadata": b"opaque"}}},
        {"endpoint": {"transfer": {"backend": "UCX", "metadata": b""}}},
        {
            "endpoint": {
                "transfer": {"backend": "UCX", "metadata": b"x" * ((1 << 20) + 1)}
            }
        },
    ],
)
def test_invalid_or_incompatible_capability_preserves_only_dram_path(change):
    left, right = directory(1), directory(2)
    right.capability.update(change)
    request = left.begin("right")
    response = right.reply("left", left.capability["lifetime"], request)
    left.receive("right", right.capability["lifetime"], {"g3_reply": response})
    assert left.acquire("right") == (True, None)
    assert not left.agent.members


def test_legacy_ack_cannot_authorize_ssd_connection():
    left = directory(1)
    left.begin("legacy")
    left.receive("legacy", "0" * 32, {})
    assert left.acquire("legacy") == (True, None)
    assert not left.agent.members


def test_metadata_and_peer_counts_are_bounded():
    left = directory(1, capacity=2)
    for index in range(8):
        right = directory(2 + index)
        connect(left, right, right_endpoint=str(index))
        assert len(left.current) + len(left.retired) <= 2
        assert len(left.agent.members) <= 2
        assert len(left.outgoing) <= 2 and len(left.challenges) <= 2
    for index in range(8):
        left.begin("pending-" + str(index))
    assert len(left.outgoing) == 2
    assert len(left.unavailable) <= 2


def test_membership_failure_keeps_ownership_and_capacity_accounting():
    left, right = directory(1), directory(2)
    connect(left, right)
    left.agent.fail_remove = True
    with pytest.raises(RuntimeError, match="remove failed"):
        left.invalidate("right")
    assert len(left.current) == len(left.agent.members) == 1
    assert left.acquire("right") == (True, None)
    left.agent.fail_remove = False
    left.invalidate("right")
    assert not left.current and not left.agent.members
    left.agent.fail_add = True
    request = left.begin("right")
    response = right.reply("left", left.capability["lifetime"], request)
    left.receive("right", right.capability["lifetime"], {"g3_reply": response})
    assert left.acquire("right") == (True, None)
    assert not left.current and not left.agent.members


@pytest.mark.parametrize("drop", ["request", "reply", "confirm", "ready"])
def test_lost_exchange_message_is_retried_without_rotating_nonce(drop):
    left, right = directory(1), directory(2)
    now = [0.0]
    left.clock = right.clock = lambda: now[0]
    request = left.begin("right")
    response = (
        None
        if drop == "request"
        else right.reply("left", left.capability["lifetime"], request)
    )
    confirmation = None
    ready = None
    if response is not None and drop != "reply":
        confirmation = left.receive(
            "right", right.capability["lifetime"], {"g3_reply": response}
        ).response
    if confirmation is not None and drop != "confirm":
        ready = right.receive(
            "left", left.capability["lifetime"], confirmation
        ).response
    if ready is not None and drop != "ready":
        left.receive("right", right.capability["lifetime"], ready)
    assert left.acquire("right") == (False, None)
    now[0] = 0.2
    retries = left.poll()
    assert len(retries) == 1
    endpoint, payload = retries[0]
    assert endpoint == "right"
    if "g3_request" in payload:
        repeated = left.begin("right")
        assert repeated["token"] == request["token"]
        response = right.reply("left", left.capability["lifetime"], repeated)
        confirmation = left.receive(
            "right", right.capability["lifetime"], {"g3_reply": response}
        ).response
    else:
        confirmation = {"g3_confirm": payload["g3_confirm"]}
    ready = right.receive("left", left.capability["lifetime"], confirmation).response
    left.receive("right", right.capability["lifetime"], ready)
    resolved, peer = left.acquire("right")
    assert resolved and peer is not None
    left.release(peer)
    assert len(left.agent.members) == len(right.agent.members) == 1


def test_exchange_expiry_recovers_capacity_for_reachable_endpoint():
    left, right = directory(1, capacity=1), directory(2)
    now = [0.0]
    left.clock = lambda: now[0]
    left.timeout = 1.0
    left.begin("unreachable")
    now[0] = 1.0
    connect(left, right)
    assert "unreachable" not in left.outgoing
    resolved, peer = left.acquire("right")
    assert resolved and peer is not None
    left.release(peer)


def test_delayed_old_inbound_confirmation_cannot_restore_retired_generation():
    left, old, new = directory(1), directory(2), directory(3)
    old_request = old.begin("left")
    old_reply = left.reply("right", old.capability["lifetime"], old_request)
    old_confirm = old.receive(
        "left", left.capability["lifetime"], {"g3_reply": old_reply}
    ).response
    connect(left, new)
    stale = left.receive("right", old.capability["lifetime"], old_confirm)
    assert not stale.accepted
    assert left.current["right"].owner == new.capability["owner"]
    assert old.capability["owner"] not in left.agent.members


def test_known_local_read_can_pin_ready_current_peer_during_refresh():
    left, old, new = directory(1), directory(2), directory(3)
    connect(left, old)
    left.begin("right")
    assert left.acquire("right") == (False, None)
    resolved, snapshot = left.acquire("right", allow_current=True)
    assert resolved and snapshot.owner == old.capability["owner"]
    connect(left, new)
    assert snapshot.owner in left.retired
    assert snapshot.owner not in left.agent.removed
    left.release(snapshot)
    assert snapshot.owner in left.agent.removed
    assert left.current["right"].owner == new.capability["owner"]


def test_known_local_read_never_pins_an_unready_new_generation():
    left, right = directory(1), directory(2)
    request = left.begin("right")
    reply = right.reply("left", left.capability["lifetime"], request)
    left.receive("right", right.capability["lifetime"], {"g3_reply": reply})
    assert left.acquire("right", allow_current=True) == (False, None)
    assert not left.current["right"].users


def test_failed_retired_peer_removal_preserves_last_lease_for_retry():
    left, old, new = directory(1, capacity=2), directory(2), directory(3)
    connect(left, old)
    _, snapshot = left.acquire("right")
    connect(left, new)
    left.agent.fail_remove = True
    for _ in range(2):
        with pytest.raises(RuntimeError, match="remove failed"):
            left.release(snapshot)
        assert snapshot.users == 1
        assert left.retired[snapshot.owner] is snapshot
        assert len(left.agent.members) == 2
    left.agent.fail_remove = False
    left.release(snapshot)
    assert snapshot.users == 0 and snapshot.owner not in left.retired
    assert left.agent.removed.count(snapshot.owner) == 1
    with pytest.raises(RuntimeError, match="more than once"):
        left.release(snapshot)
    assert snapshot.users == 0


def test_restarts_confirmation_after_endpoint_changes_owner():
    left, old, new = directory(1), directory(2), directory(3)
    now = [0.0]
    left.clock = lambda: now[0]
    request = left.begin("right")
    response = old.reply("left", left.capability["lifetime"], request)
    left.receive("right", old.capability["lifetime"], {"g3_reply": response})
    for tick in (0.2, 0.4, 0.6):
        now[0] = tick
        retries = left.poll()
    renewed = retries[0][1]["g3_request"]
    assert renewed["token"] != request["token"]
    assert left.outgoing["right"].created_at == 0.0
    response = new.reply("left", left.capability["lifetime"], renewed)
    confirmation = left.receive(
        "right", new.capability["lifetime"], {"g3_reply": response}
    ).response
    ready = new.receive("left", left.capability["lifetime"], confirmation).response
    left.receive("right", new.capability["lifetime"], ready)
    resolved, peer = left.acquire("right")
    assert resolved and peer.owner == new.capability["owner"]
    left.release(peer)


def test_handshake_reflects_inherited_endpoint_through_all_four_messages():
    from types import SimpleNamespace

    import msgspec

    from kvcr.g3_adapters.ssd_pooling.backend import _SsdPoolingG3

    messages = []

    def adapter(number, endpoint):
        instance = _SsdPoolingG3.__new__(_SsdPoolingG3)
        instance._peers = directory(number)
        instance.lifetime = instance._peers.capability["lifetime"]
        control = SimpleNamespace(
            endpoint=endpoint,
            send=lambda target, raw: messages.append((target, raw)),
        )
        instance._kvcr = SimpleNamespace(framework_control=control)
        return instance

    reader = adapter(1, "reader")
    guard = adapter(2, None)
    reader.request_peer("guard-alias", refresh=True)
    from kvcr.backends.remote_ops import _CONTROL_DECODER

    for receiver, expected_target, expected_sender in (
        (guard, "guard-alias", "reader"),
        (reader, "reader", "guard-alias"),
        (guard, "guard-alias", "reader"),
        (reader, "reader", "guard-alias"),
    ):
        target, raw = messages.pop(0)
        envelope = msgspec.msgpack.decode(raw)
        assert target == expected_target
        assert envelope["sender_control_endpoint"] == expected_sender
        assert envelope["source_control_endpoint"] == expected_target
        receiver.poll_peer_control([_CONTROL_DECODER.decode(raw)])
    assert not messages
    resolved, peer = reader._peers.acquire("guard-alias")
    assert resolved and peer.owner == guard._peers.capability["owner"]
    reader._peers.release(peer)
    assert reader._peers.current["guard-alias"].ready
    assert guard._peers.current["reader"].ready
