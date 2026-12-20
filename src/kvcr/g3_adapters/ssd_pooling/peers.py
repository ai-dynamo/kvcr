# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, correlated private capability exchange; never a peer key catalog."""

import re
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, TypeVar

_Value = TypeVar("_Value")


@dataclass(frozen=True)
class _ExchangeResult:
    accepted: bool
    response: dict[str, object] | None = None


class _MembershipAgent(Protocol):
    def add_peer(self, owner: str, endpoint: dict[str, object]) -> None: ...
    def remove_peer(self, owner: str) -> None: ...


@dataclass
class _Peer:
    owner: str
    lifetime: str
    incarnation: str
    endpoint: dict[str, object]
    ready: bool = False
    users: int = 0


@dataclass
class _Exchange:
    token: str
    created_at: float
    last_sent_at: float
    peer: _Peer | None = None
    confirmation: dict[str, object] | None = None
    confirmation_retries: int = 0


@dataclass
class _Challenge:
    token: str
    request_token: str
    peer: _Peer
    created_at: float


def _token(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def _parse_capability(
    value: object, fingerprint: str, incarnation: object
) -> _Peer | None:
    if (
        not isinstance(value, Mapping)
        or type(value.get("version")) is not int
        or value["version"] != 1
    ):
        return None
    if value.get("fingerprint") != fingerprint or not _token(incarnation):
        return None
    owner, lifetime = value.get("owner"), value.get("lifetime")
    endpoint = value.get("endpoint")
    if (
        not isinstance(owner, str)
        or not 1 <= len(owner.encode()) <= 512
        or not _token(lifetime)
        or not owner.endswith(":" + lifetime)
        or not isinstance(endpoint, Mapping)
    ):
        return None
    transfer = endpoint.get("transfer")
    if (
        not isinstance(transfer, Mapping)
        or not isinstance(transfer.get("backend"), str)
        or not 1 <= len(transfer["backend"]) <= 64
        or not isinstance(transfer.get("metadata"), bytes)
        or not 1 <= len(transfer["metadata"]) <= 1 << 20
    ):
        return None
    return _Peer(
        owner,
        lifetime,
        incarnation,
        {
            "transfer": {
                "backend": transfer["backend"],
                "metadata": transfer["metadata"],
            },
        },
    )


class _PeerDirectory:
    """Progress-owned membership, pinned by admitted operation snapshots.

    A request/reply/confirmation/ready exchange proves both current processes
    installed each other's transfer metadata before either starts a load. All
    responses are tied to fresh nonces; old replies cannot replace a generation.
    """

    def __init__(
        self,
        capacity: int,
        fingerprint: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        timeout: float = 30.0,
        retry_interval: float = 0.1,
    ) -> None:
        self.clock = clock
        self.timeout = timeout
        self.retry_interval = retry_interval
        self.capacity = capacity
        self.fingerprint = fingerprint
        self.current: OrderedDict[str, _Peer] = OrderedDict()
        self.retired: dict[str, _Peer] = {}
        self.outgoing: OrderedDict[str, _Exchange] = OrderedDict()
        self.challenges: OrderedDict[str, _Challenge] = OrderedDict()
        self.unavailable: OrderedDict[str, None] = OrderedDict()
        self.capability: dict[str, object] | None = None
        self.agent: _MembershipAgent | None = None

    def _bounded_put(
        self, catalog: OrderedDict[str, _Value], endpoint: str, value: _Value
    ) -> None:
        catalog[endpoint] = value
        catalog.move_to_end(endpoint)
        while len(catalog) > self.capacity:
            catalog.popitem(last=False)

    def begin(self, endpoint: str) -> dict[str, object] | None:
        self._expire()
        if self.capability is None:
            return None
        exchange = self.outgoing.get(endpoint)
        if exchange is None:
            if len(self.outgoing) >= self.capacity:
                self._bounded_put(self.unavailable, endpoint, None)
                return None
            now = self.clock()
            exchange = _Exchange(uuid.uuid4().hex, now, now)
            self.outgoing[endpoint] = exchange
        self.unavailable.pop(endpoint, None)
        return {"token": exchange.token, "capability": self.capability}

    def reply(
        self, endpoint: str, incarnation: object, request: object
    ) -> dict[str, object] | None:
        if not isinstance(request, Mapping) or not _token(request.get("token")):
            return None
        peer = _parse_capability(
            request.get("capability"), self.fingerprint, incarnation
        )
        if peer is None or self.capability is None:
            return {"token": request["token"], "capability": None}
        self._expire()
        challenge = self.challenges.get(endpoint)
        if (
            challenge is None
            or challenge.request_token != request["token"]
            or challenge.peer != peer
        ):
            challenge = _Challenge(
                uuid.uuid4().hex, request["token"], peer, self.clock()
            )
            self._bounded_put(self.challenges, endpoint, challenge)
        return {
            "token": request["token"],
            "challenge": challenge.token,
            "capability": self.capability,
        }

    def receive(
        self, endpoint: str, incarnation: object, payload: Mapping[str, object]
    ) -> _ExchangeResult:
        reply = payload.get("g3_reply")
        if isinstance(reply, Mapping):
            exchange = self.outgoing.get(endpoint)
            if exchange is None or reply.get("token") != exchange.token:
                return _ExchangeResult(False)
            peer = _parse_capability(
                reply.get("capability"), self.fingerprint, incarnation
            )
            if peer is None or not _token(reply.get("challenge")):
                self.invalidate(endpoint)
                return _ExchangeResult(True)
            if exchange.peer is not None and (
                exchange.peer.owner != peer.owner
                or exchange.peer.incarnation != peer.incarnation
                or exchange.peer.endpoint != peer.endpoint
            ):
                return _ExchangeResult(False)
            installed = self._install(endpoint, peer)
            if installed is None:
                self.invalidate(endpoint)
                return _ExchangeResult(True)
            exchange.peer = installed
            confirmation = {
                "g3_confirm": {
                    "token": reply["challenge"],
                    "capability": self.capability,
                }
            }
            exchange.confirmation = confirmation
            exchange.last_sent_at = self.clock()
            return _ExchangeResult(True, confirmation)
        confirmation = payload.get("g3_confirm")
        if isinstance(confirmation, Mapping):
            challenge = self.challenges.get(endpoint)
            if challenge is None or confirmation.get("token") != challenge.token:
                return _ExchangeResult(False)
            peer = _parse_capability(
                confirmation.get("capability"), self.fingerprint, incarnation
            )
            if peer is None or peer != challenge.peer:
                return _ExchangeResult(False)
            installed = self._install(endpoint, peer)
            if installed is None:
                return _ExchangeResult(False)
            installed.ready = True
            return _ExchangeResult(
                True,
                {
                    "g3_ready": {
                        "token": challenge.request_token,
                        "owner": self.capability["owner"],
                        "lifetime": self.capability["lifetime"],
                    }
                },
            )
        ready = payload.get("g3_ready")
        if isinstance(ready, Mapping):
            exchange = self.outgoing.get(endpoint)
            peer = exchange.peer if exchange is not None else None
            if (
                peer is not None
                and ready.get("token") == exchange.token
                and ready.get("owner") == peer.owner
                and ready.get("lifetime") == peer.lifetime
                and incarnation == peer.incarnation
                and self.current.get(endpoint) is peer
            ):
                peer.ready = True
                self.outgoing.pop(endpoint)
                return _ExchangeResult(True)
            return _ExchangeResult(False)
        # A legacy peer's ordinary metadata acknowledgement contains no G3
        # extension. It remains usable for DRAM and cannot authorize SSD access.
        if endpoint in self.outgoing:
            self.invalidate(endpoint)
        return _ExchangeResult(True)

    def _expire(self) -> None:
        now = self.clock()
        for endpoint, exchange in tuple(self.outgoing.items()):
            if now - exchange.created_at >= self.timeout:
                self.invalidate(endpoint)
        for endpoint, challenge in tuple(self.challenges.items()):
            if now - challenge.created_at >= self.timeout:
                self.challenges.pop(endpoint)

    def poll(self) -> list[tuple[str, dict[str, object]]]:
        self._expire()
        now = self.clock()
        retry = []
        for endpoint, exchange in self.outgoing.items():
            if now - exchange.last_sent_at < self.retry_interval:
                continue
            exchange.last_sent_at = now
            if exchange.confirmation is not None:
                exchange.confirmation_retries += 1
                if exchange.confirmation_retries >= 3:
                    # The endpoint may have changed owners after its reply.
                    # Restart the exchange without extending its expiry.
                    exchange.token = uuid.uuid4().hex
                    exchange.peer = None
                    exchange.confirmation = None
                    exchange.confirmation_retries = 0
            if exchange.confirmation is not None:
                retry.append((endpoint, exchange.confirmation))
            else:
                retry.append(
                    (
                        endpoint,
                        {
                            "g3_request": {
                                "token": exchange.token,
                                "capability": self.capability,
                            }
                        },
                    )
                )
        return retry

    def _install(self, endpoint: str, peer: _Peer) -> _Peer | None:
        agent = self.agent
        if (
            agent is None
            or self.capability is None
            or peer.owner == self.capability["owner"]
        ):
            return None
        # Installing a proven generation retires older inbound challenges too.
        # Otherwise a delayed confirmation could restore the previous process.
        challenge = self.challenges.get(endpoint)
        if challenge is not None and challenge.peer.owner != peer.owner:
            self.challenges.pop(endpoint)
        exchange = self.outgoing.get(endpoint)
        if (
            exchange is not None
            and exchange.peer is not None
            and exchange.peer.owner != peer.owner
        ):
            self.outgoing.pop(endpoint)
        previous = self.current.get(endpoint)
        if previous is not None and previous.owner == peer.owner:
            if (
                previous.endpoint != peer.endpoint
                or previous.incarnation != peer.incarnation
            ):
                return None
            return previous
        if previous is not None:
            self._retire(endpoint)
        while len(self.current) + len(self.retired) >= self.capacity:
            victim = next(
                (name for name, value in self.current.items() if not value.users), None
            )
            if victim is None:
                return None
            self._retire(victim)
        try:
            agent.add_peer(peer.owner, peer.endpoint)
        except (RuntimeError, ValueError):
            return None
        self.current[endpoint] = peer
        return peer

    def _retire(self, endpoint: str) -> None:
        peer = self.current[endpoint]
        if peer.users:
            self.retired[peer.owner] = peer
        elif self.agent is not None:
            self.agent.remove_peer(peer.owner)
        self.current.pop(endpoint)

    def invalidate(self, endpoint: str) -> None:
        self.outgoing.pop(endpoint, None)
        self.challenges.pop(endpoint, None)
        self._bounded_put(self.unavailable, endpoint, None)
        if endpoint in self.current:
            self._retire(endpoint)

    def acquire(
        self, endpoint: str, *, allow_current: bool = False
    ) -> tuple[bool, _Peer | None]:
        if endpoint in self.unavailable:
            return True, None
        peer = self.current.get(endpoint)
        if (
            (allow_current or endpoint not in self.outgoing)
            and peer is not None
            and peer.ready
        ):
            peer.users += 1
            self.current.move_to_end(endpoint)
            return True, peer
        return endpoint in self.unavailable, None

    def release(self, peer: _Peer) -> None:
        if peer.users <= 0:
            raise RuntimeError("NIXL SSD Pooling peer released more than once")
        if peer.users == 1 and self.retired.get(peer.owner) is peer:
            # Retain the last lease if native removal fails, so cleanup can
            # retry without losing ownership or decrementing the count twice.
            if self.agent is not None:
                self.agent.remove_peer(peer.owner)
            self.retired.pop(peer.owner)
        peer.users -= 1

    def clear(self) -> None:
        if any(peer.users for peer in (*self.current.values(), *self.retired.values())):
            raise RuntimeError("NIXL SSD Pooling peers still have accepted users")
        self.current.clear()
        self.retired.clear()
        self.outgoing.clear()
        self.challenges.clear()
        self.unavailable.clear()
        self.agent = None
