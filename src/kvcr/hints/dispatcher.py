# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Hint dispatch infrastructure.

``HintDispatcher`` owns the hint type table and reports every hint's
result; core holds one dispatcher and delegates to it. ``_HINT_TYPES`` binds
the supported hint types to their payload parsers and handlers.
"""

from __future__ import annotations

import logging
from collections import deque
from functools import partial
from typing import TYPE_CHECKING

import msgspec

from .hint_handler import _FetchHintHandler, _HintHandler, _NoRetainHintHandler
from .hint_types import (
    HintType,
    KvHintsEnvelope,
    _Hint,
    _HintAction,
    _KVEvictOnFetchHint,
    _KVFetchHint,
    _KVInvalidateHint,
    _KVMoveHint,
    _KVNoRetainHint,
    _KVPrefetchHint,
)
from .parser import (
    _parse_invalidate,
    _parse_payload,
    hint_message_id,
    parse_hints,
    reject_hint,
)
from .results import HintResult, HintStatus

if TYPE_CHECKING:
    from ..runtime.core import _KVCRCore

KV_FETCH = HintType(
    _KVFetchHint.ACTION_TYPE,
    "1.0",
    partial(_parse_payload, peer="source", hint_factory=_KVFetchHint),
    _FetchHintHandler,
)
KV_EVICT_ON_FETCH = HintType(
    _KVEvictOnFetchHint.ACTION_TYPE,
    "1.0",
    partial(_parse_payload, peer="source", hint_factory=_KVEvictOnFetchHint),
    _FetchHintHandler,
)
# Core builds the shared prefetch/move handler before the dispatcher.
KV_PREFETCH = HintType(
    _KVPrefetchHint.ACTION_TYPE,
    "1.0",
    partial(_parse_payload, peer="destination", hint_factory=_KVPrefetchHint),
    lambda core, dispatcher: core._independent_hint_handler,
)
KV_MOVE = HintType(
    _KVMoveHint.ACTION_TYPE,
    "1.0",
    partial(_parse_payload, peer="destination", hint_factory=_KVMoveHint),
    lambda core, dispatcher: core._independent_hint_handler,
)
KV_NO_RETAIN = HintType(
    _KVNoRetainHint.ACTION_TYPE,
    "1.0",
    partial(_parse_payload, peer=None, hint_factory=_KVNoRetainHint),
    _NoRetainHintHandler,
)
KV_INVALIDATE = HintType(
    _KVInvalidateHint.ACTION_TYPE,
    "1.0",
    _parse_invalidate,
    lambda core, dispatcher: core._independent_hint_handler,
)

# The supported hint types. Every dispatcher builds one handler per entry.
_HINT_TYPES: tuple[HintType, ...] = (
    KV_FETCH, KV_EVICT_ON_FETCH, KV_PREFETCH, KV_MOVE, KV_NO_RETAIN, KV_INVALIDATE,
)  # fmt: skip

_HintBatch = tuple[list[_Hint], str | None, str | None]

logger = logging.getLogger(__name__)
# Handlers run on hot paths; warn once per (phase, action type) about errors.
_LOGGED_HANDLER_ERRORS: set[str] = set()
_INBOX_CAPACITY = 256
_MAX_API_ONLY_POLLS = 3  # Give the socket first choice after three API-only turns.
_POLL_HASH_BUDGET = 1 << 13  # Hashes dispatched per poll; the rest keep their order.
_RAW_MESSAGE_BYTES = 16 << 20  # A larger control-socket envelope is dropped undecoded.
_RAW_BACKLOG_BYTES = 256 << 20  # Control-socket envelopes waiting undecoded.
_POLL_PARSE_BYTES = 1 << 20  # Envelope bytes decoded and parsed per poll, one at least.
_ENVELOPE_DECODER = msgspec.msgpack.Decoder(KvHintsEnvelope)
# Isolating malformed actions costs per action, however few bytes each takes.
_MAX_ISOLATED_ACTIONS = 1 << 13


def decode_hint_envelope(message: bytes) -> KvHintsEnvelope:
    """Decode a MessagePack envelope; action validation is ``parse_hints``'s."""
    try:
        return _ENVELOPE_DECODER.decode(message)
    except msgspec.ValidationError:
        # Isolate malformed actions just as request ingress does. Keep the
        # envelope validation, but leave action validation to the parser.
        fields = msgspec.msgpack.decode(message)
        actions = fields.pop("actions", None)
        if not isinstance(actions, list) or len(actions) > _MAX_ISOLATED_ACTIONS:
            raise
        envelope = msgspec.convert({**fields, "actions": []}, type=KvHintsEnvelope)
        envelope.actions.extend(
            _HintAction(*map(action.get, _HintAction.__struct_fields__))
            if isinstance(action, dict)
            else action
            for action in actions
        )
        return envelope


def _warn_handler_error(action_type: str, phase: str) -> None:
    """Log the active exception once per ``(phase, action_type)``."""
    issue = f"{phase}:{action_type}"
    if issue in _LOGGED_HANDLER_ERRORS:
        return
    _LOGGED_HANDLER_ERRORS.add(issue)
    logger.warning(
        "KV hint handler failed during %s; action_type=%s",
        phase,
        action_type,
        exc_info=True,
    )


class HintDispatcher:
    """Parse request ingress on the caller, control-socket ingress on progress in
    bounded batches, and dispatch independent hints on progress.

    Independent invalidation takes the state lock; source resolution uses its
    reader lock. Close handlers only after progress stops.
    """

    def __init__(self, core: _KVCRCore) -> None:
        self._core = core
        self._types = {hint_type.action_type: hint_type for hint_type in _HINT_TYPES}
        self._handlers: dict[str, _HintHandler] = {
            action_type: hint_type.handler_factory(core, self)
            for action_type, hint_type in self._types.items()
        }
        self._closed = False
        self._inbox: deque[_HintBatch] = deque()
        self._pending: _HintBatch | None = None
        self._api_only_polls = 0
        # Keep only the current socket envelope decoded, outside the API inbox.
        self._socket_batch: _HintBatch | None = None
        self._raw: deque[bytes] = deque()
        self._raw_bytes = 0

    def needs_progress_poll(self) -> bool:
        """Retry queued hints and unfinished cache work at the active poll interval."""
        return bool(
            self._pending
            or self._inbox
            or self._socket_batch
            or self._raw
            or self._core._background_items
            or self._core._independent_hint_handler._pending_operations
        )

    def submit_raw(self, message: bytes) -> None:
        """Queue a control-socket envelope; a later poll parses it."""
        if (
            len(message) > _RAW_MESSAGE_BYTES
            or self._raw_bytes + len(message) > _RAW_BACKLOG_BYTES
        ):
            # Warn once: to the sender an oversized hint looks like one never sent.
            known = "ingress_limit" in _LOGGED_HANDLER_ERRORS
            _LOGGED_HANDLER_ERRORS.add("ingress_limit")
            logger.log(
                logging.DEBUG if known else logging.WARNING,
                "KV hint dropped; ingress limit reached; bytes=%d",
                len(message),
            )
            return
        self._raw.append(message)
        self._raw_bytes += len(message)

    def poll(self) -> None:
        """Give API hints first choice and share any spare budget with socket hints."""
        if not (self._pending or self._inbox or self._socket_batch or self._raw):
            return
        budget = _POLL_HASH_BUDGET
        socket_first = self._api_only_polls >= _MAX_API_ONLY_POLLS
        if socket_first:
            budget = self._poll_socket(budget)
        while budget > 0 and (self._pending or self._inbox):
            batch = self._pending or self._inbox.popleft()
            self._pending, budget = self._dispatch_batch(batch, budget)
            if self._pending:
                break
        if not socket_first and (self._socket_batch or self._raw):
            if budget < _POLL_HASH_BUDGET:
                self._api_only_polls += 1
            if budget > 0:
                self._poll_socket(budget)

    def _poll_socket(self, budget: int) -> int:
        start_budget = budget
        parse_budget = _POLL_PARSE_BYTES
        # Also bound the number of small envelopes processed per turn.
        for _ in range(_INBOX_CAPACITY):
            if self._socket_batch is None:
                if not self._raw or parse_budget <= 0:
                    break
                message = self._raw.popleft()
                self._raw_bytes -= len(message)
                parse_budget -= len(message)
                try:
                    envelope = decode_hint_envelope(message)
                except Exception:  # Any undecodable input, not only failed validation.
                    logger.debug("KV hint envelope dropped: malformed", exc_info=True)
                    continue
                self.submit(envelope, None, direct=True)
            if self._socket_batch:
                self._socket_batch, budget = self._dispatch_batch(
                    self._socket_batch, budget
                )
                if self._socket_batch or budget <= 0:
                    break
        # A socket invalidation that missed the lock keeps its place.
        if budget < start_budget or self._socket_batch is None:
            self._api_only_polls = 0
        return budget

    def _dispatch_batch(
        self, batch: _HintBatch, budget: int
    ) -> tuple[_HintBatch | None, int]:
        hints, request_id, message_id = batch
        while hints and budget > 0:
            hint = hints[-1]
            locked = isinstance(hint, _KVInvalidateHint)
            if locked and not self._core._state_lock.acquire(blocking=False):
                break
            budget -= len(hint.block_hashes)
            try:
                self._submit_to_handler(hint, request_id, message_id)
            finally:
                if locked:
                    self._core._state_lock.release()
            hints.pop()
        return batch if hints else None, budget

    def submit(
        self,
        envelope: msgspec.Struct,
        request_id: str | None,
        *,
        direct: bool = False,
    ) -> None:
        """Parse either ingress; only independent actions enter the progress inbox."""
        self._core._progress.raise_if_failed()
        hints, rejected = parse_hints(envelope, self._types)
        for result in rejected:
            self.report(msgspec.structs.replace(result, request_id=request_id))
        message_id = hint_message_id(envelope)

        def reject(hint: _Hint, reason: str) -> None:
            self.report(
                reject_hint(
                    hint.action_id, hint.ACTION_TYPE, reason, message_id, request_id
                )
            )

        independent = []
        for hint in hints:
            if isinstance(hint, (_KVPrefetchHint, _KVInvalidateHint)):
                independent.append(hint)
            elif direct and not isinstance(hint, _KVNoRetainHint):
                reject(hint, "request_scoped_hint")
            else:
                self._submit_to_handler(hint, request_id, message_id)
        if not independent:
            return
        if not direct and len(self._inbox) >= _INBOX_CAPACITY:
            for hint in independent:
                reject(hint, "ingress_full")
            return
        # Dispatch pops from the tail, including after a budget or lock retry.
        independent.reverse()
        batch = independent, request_id, message_id
        if direct:
            self._socket_batch = batch
        else:
            self._inbox.append(batch)
            self._core._progress._signal_wake()

    def _submit_to_handler(
        self,
        hint: _Hint,
        request_id: str | None,
        message_id: str | None,
    ) -> None:
        # Contract: a handler reports admission exactly once, or raises before
        # doing so. ACCEPTED means admission, not asynchronous completion.
        # A raise means REJECTED, unless it is the fatal progress-thread
        # failure, which propagates to the caller as it does without hints.
        try:
            self._handlers[hint.ACTION_TYPE].submit(hint, request_id, message_id)
        except Exception:
            self._core._progress.raise_if_failed()
            _warn_handler_error(hint.ACTION_TYPE, "submit")
            self.report(
                HintResult(
                    action_id=hint.action_id,
                    action_type=hint.ACTION_TYPE,
                    status=HintStatus.REJECTED,
                    reason="handler_error",
                    request_id=request_id,
                    message_id=message_id,
                )
            )

    # Handlers warn through the dispatcher's once-per-issue logger.
    warn_handler_error = staticmethod(_warn_handler_error)

    def report(self, result: HintResult) -> None:
        """Record a hint's result; called by handlers and by the dispatcher.

        Results are logged at debug level only; rejections and handler errors
        already warn once per issue. No metric is emitted: integrations
        forward KVCR stats and may reject names they do not declare.
        """
        logger.debug(
            "KV hint result; action_id=%s action_type=%s status=%s reason=%s "
            "failures=%s",
            result.action_id,
            result.action_type,
            result.status.value,
            result.reason,
            result.failures,
        )

    # Main thread, under the state lock.

    def close(self) -> None:
        """Close handlers; idempotent."""
        if self._closed:
            return
        self._closed = True
        self._pending = None
        self._socket_batch = None
        self._raw.clear()
        self._raw_bytes = 0
        self._inbox.clear()
        closed: set[int] = set()
        for action_type, handler in self._handlers.items():
            if id(handler) in closed:
                continue
            closed.add(id(handler))
            try:
                handler.close()
            except Exception:
                _warn_handler_error(action_type, "close")
