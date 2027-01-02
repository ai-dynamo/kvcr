# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
from typing import ClassVar
from unittest.mock import Mock

import msgspec
import pytest
from _kvcr_test_utils import _HintAction, _HintEnvelope, _router_hint

from kvcr.hints import dispatcher
from kvcr.hints.dispatcher import KV_FETCH, KV_INVALIDATE, KV_NO_RETAIN
from kvcr.hints.hint_types import HintType, _Hint, _KVFetchHint, _KVInvalidateHint
from kvcr.hints.parser import _LOGGED_HINT_ISSUES, parse_hints
from kvcr.hints.results import HintStatus


def _no_handler(core, dispatcher):
    """Handler factory for parser-only types: parsing must never build a handler."""
    raise AssertionError("parser tests build no handlers")


def _types(*extra: HintType) -> dict[str, HintType]:
    """``kv.fetch`` plus ``extra``, keyed by action type like the dispatcher's."""
    return {t.action_type: t for t in (KV_FETCH, *extra)}


def _fetch_hint(action_id, source, hashes, **extra) -> _HintAction:
    payload = {"source_control_endpoint": source, "block_hashes": list(hashes)}
    return _HintAction(action_id, "kv.fetch", "1.0", {**payload, **extra})


def test_parse_hints_returns_every_valid_action_in_order(monkeypatch):
    hint = _HintEnvelope(
        "0.1",
        "m",
        [
            _fetch_hint("a", "tcp://a:1", (1, 2, 1)),
            _HintAction("x", "kv.future_action", "1.0", {}),
            _fetch_hint("a", "", (3,)),  # Same ID as the first, valid fetch.
            _fetch_hint("b", "tcp://b:1", (4,), no_retain=None),
            _HintAction("nr", "kv.no_retain", "1.0", {"block_hashes": [1]}),
            _HintAction(
                "i",
                "kv.invalidate",
                "1.0",
                {"block_hashes": [1, 1], "no_retain": None, "include_g3": False},
            ),
        ],
    )
    hint = msgspec.msgpack.decode(msgspec.msgpack.encode(hint), type=_HintEnvelope)
    hints, rejected = parse_hints(hint, _types(KV_NO_RETAIN, KV_INVALIDATE))
    assert hints == [
        _KVFetchHint("a", "tcp://a:1", frozenset({1, 2})),
        _KVFetchHint("b", "tcp://b:1", frozenset({4})),
        _KVInvalidateHint("i", frozenset({1})),
    ]
    assert [(r.action_id, r.status, r.reason) for r in rejected] == [
        ("x", HintStatus.REJECTED, "unsupported_action_type"),
        ("a", HintStatus.REJECTED, "invalid router hint"),
        ("nr", HintStatus.REJECTED, "no_retain must be a boolean"),
    ]
    assert all(r.message_id == "m" for r in rejected)
    assert [r.action_type for r in rejected] == [
        "kv.future_action", "kv.fetch", "kv.no_retain",
    ]  # fmt: skip

    # A warning must not discard valid actions in the same receive batch.
    monkeypatch.setattr("kvcr.hints.parser._LOGGED_HINT_ISSUES", set())
    monkeypatch.setattr(
        "kvcr.hints.parser.logger.warning", Mock(side_effect=RuntimeError)
    )
    wire = msgspec.to_builtins(hint)
    wire["protocol_version"] = "2.0"
    actions = wire["actions"]
    first, _, _, second, _, clear = actions
    first["payload"]["block_hashes"] = (1, 2)
    # Only the fallback for malformed envelopes limits the number of actions.
    monkeypatch.setattr(dispatcher, "_MAX_ISOLATED_ACTIONS", len(actions) - 1)
    valid = dispatcher.filter_hint_actions(wire)
    assert valid["actions"] == [first, second, clear]
    assert dispatcher.filter_hint_actions(valid) is valid
    actions[1] = None
    assert not dispatcher.filter_hint_actions(wire)["actions"]
    actions.pop()
    assert dispatcher.filter_hint_actions(wire)["actions"] == [first, second]
    assert wire["actions"] is actions and first["payload"]["block_hashes"] == (1, 2)


@pytest.mark.parametrize("value", [1, "true", None, []])
def test_invalidate_include_g3_requires_a_boolean(value):
    hint = _router_hint(None, action_type="kv.invalidate")
    hint.actions[0].payload["include_g3"] = value
    hints, rejected = parse_hints(hint, _types(KV_INVALIDATE))
    assert hints == []
    assert [r.reason for r in rejected] == ["include_g3 must be a boolean"]


def test_parse_hints_rejects_invalid_actions_and_payloads():
    hint = _HintEnvelope(
        "0.1",
        7,
        [
            None,
            msgspec.to_builtins(_fetch_hint("dict", "tcp://dict:1", (2,))),
            _HintAction("a", "kv.fetch", "1.0", "bad"),
            _fetch_hint("ok", "tcp://source:1", (1,)),
        ],
    )
    hints, rejected = parse_hints(hint, _types())
    assert hints == [_KVFetchHint("ok", "tcp://source:1", frozenset({1}))]
    assert [(r.action_id, r.action_type, r.reason, r.message_id) for r in rejected] == [
        (None, "unknown", "invalid_hint", None),
        (None, "unknown", "invalid_hint", None),
        ("a", "kv.fetch", "invalid_payload", None),
    ]


@pytest.mark.parametrize(
    "hint",
    [
        None,
        {},
        msgspec.to_builtins(_router_hint("tcp://source:1")),
        _HintEnvelope("0.1", "m", "bad"),
    ],
)
def test_parse_hints_rejects_invalid_envelope(hint):
    with pytest.raises(ValueError, match="invalid router hint"):
        parse_hints(hint, _types())


def test_parse_hints_warns_once_per_mismatched_version_field(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _LOGGED_HINT_ISSUES.clear()
    kv_hint = _router_hint("tcp://source:1234", (123,))
    with caplog.at_level(logging.WARNING):
        for protocol, version in (("9.0", "2.0"), ("10.0", "3.0")):
            changed = msgspec.structs.replace(
                kv_hint,
                protocol_version=protocol,
                actions=[
                    msgspec.structs.replace(kv_hint.actions[0], action_version=version)
                ],
            )
            hints, _ = parse_hints(changed, _types())

    assert len(hints) == 1
    assert caplog.text.count("KV hint protocol_version mismatch") == 1
    assert caplog.text.count("kv.fetch action_version mismatch") == 1


def test_rejection_dedupe_is_bounded_for_unregistered_types(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _LOGGED_HINT_ISSUES.clear()
    hint = _HintEnvelope(
        "0.1",
        "m",
        [_HintAction(str(i), f"kv.future_{i}", "1.0", {}) for i in range(100)],
    )
    with caplog.at_level(logging.WARNING):
        parse_hints(hint, _types())
        _, rejected = parse_hints(hint, _types())
    # Every hint is still reported with its own type; only the log is shared.
    assert [r.action_type for r in rejected] == [f"kv.future_{i}" for i in range(100)]
    assert len(_LOGGED_HINT_ISSUES) == 1
    assert caplog.text.count("unsupported_action_type") == 1


@pytest.mark.parametrize("action_id", [None, 7, ["a"]])
def test_non_string_action_id_is_rejected(action_id) -> None:
    hint = _HintEnvelope(
        "0.1",
        "m",
        [
            _HintAction(action_id, "kv.fetch", "1.0", {}),
            _fetch_hint("ok", "tcp://a:1", (1,)),
        ],
    )
    hints, rejected = parse_hints(hint, _types())
    assert [h.action_id for h in hints] == ["ok"]
    assert [(r.action_id, r.action_type, r.reason) for r in rejected] == [
        (None, "unknown", "invalid_hint")
    ]


def test_parser_exception_rejects_only_its_hint() -> None:
    def parse(action_id, payload):
        raise TypeError("parser bug")

    types = _types(HintType("kv.broken", "1.0", parse, _no_handler))
    hint = _HintEnvelope(
        "0.1",
        "m",
        [
            _HintAction("x", "kv.broken", "1.0", {}),
            _fetch_hint("ok", "tcp://a:1", (1,)),
        ],
    )
    hints, rejected = parse_hints(hint, types)
    assert [h.action_id for h in hints] == ["ok"]
    assert [(r.action_id, r.reason) for r in rejected] == [("x", "invalid_hint")]


@pytest.mark.parametrize(
    "fetch_payload",
    [
        {"block_hashes": [1]},
        {"source_control_endpoint": "", "block_hashes": [1]},
        {"source_control_endpoint": "tcp://source:1", "block_hashes": []},
        {"source_control_endpoint": "tcp://source:1", "block_hashes": [True]},
        {"source_control_endpoint": "tcp://source:1", "block_hashes": [-1]},
        {"source_control_endpoint": "tcp://source:1", "block_hashes": [1 << 64]},
        {
            "source_control_endpoint": "tcp://source:1",
            "block_hashes": [1],
            "no_retain": 1,
        },
    ],
)
def test_kv_fetch_invalid_payload_is_rejected(fetch_payload: object) -> None:
    kv_hint = _router_hint("tcp://source:1")
    kv_hint.actions[0] = msgspec.structs.replace(
        kv_hint.actions[0], payload=fetch_payload
    )
    hints, rejected = parse_hints(kv_hint, _types())
    assert hints == []
    assert len(rejected) == 1 and rejected[0].status is HintStatus.REJECTED


def test_supplied_hint_type_is_parsed():
    class _Stub(_Hint):
        ACTION_TYPE: ClassVar[str] = "kv.stub"
        n: int

    def parse(action_id, payload):
        if "n" not in payload:
            raise ValueError("missing n")
        return _Stub(action_id, payload["n"])

    types = _types(HintType("kv.stub", "1.0", parse, _no_handler))
    hint = _HintEnvelope(
        "0.1",
        "m",
        [
            _HintAction("s", "kv.stub", "1.0", {"n": 3}),
            _HintAction("t", "kv.stub", "1.0", {}),
        ],
    )
    hints, rejected = parse_hints(hint, types)
    assert hints == [_Stub("s", 3)]
    assert [(r.action_id, r.reason) for r in rejected] == [("t", "missing n")]
