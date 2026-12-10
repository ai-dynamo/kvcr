# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Ephemeral, generation-fenced metadata for coordinated Guard persistence.

Only native storage can prove bytes are ready. Directory answers are advisory;
consumers must still acquire the native source read lease before transfer.
"""

import argparse
import json
import math
import signal
import threading
import time
import uuid
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class OwnerDirectory:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.RLock()
        self.owners = {}
        self.ready = {}
        self.pending = {}
        self.epoch = 0
        self.counts = Counter()

    @staticmethod
    def _text(value, name, limit=4096):
        if not isinstance(value, str) or not value or len(value) > limit:
            raise ValueError(f"invalid {name}")
        return value

    @staticmethod
    def _ttl(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("invalid ttl_s")
        if not math.isfinite(value) or not 0.1 <= value <= 300:
            raise ValueError("ttl_s must be between .1 and 300")
        return value

    def _keys(self, values):
        if not isinstance(values, list) or len(values) > 32768:
            raise ValueError("keys must be a bounded list")
        for value in values:
            self._text(value, "key")
            if len(value) % 2 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("keys must be lowercase hexadecimal bytes")
        if len(set(values)) != len(values):
            raise ValueError("duplicate keys in batch")
        return values

    def _live(self, ns, owner, generation, now):
        current = self.owners.get((ns, owner))
        return bool(current and current[0] == generation and current[1] > now)

    def _ready(self, ns, key, now):
        identity = (ns, key)
        owners = self.ready.get(identity)
        if not owners:
            return []
        for owner, generation in list(owners.items()):
            if not self._live(ns, owner, generation, now):
                del owners[owner]
        if not owners:
            self.ready.pop(identity, None)
        return [
            {"owner": owner, "generation": generation}
            for owner, generation in sorted(owners.items())
        ]

    def apply(self, request):
        if not isinstance(request, dict):
            raise ValueError("request must be an object")
        op = request.get("op")
        if op not in {
            "register",
            "heartbeat",
            "lookup",
            "reserve",
            "commit",
            "abort",
            "remove",
            "announce",
        }:
            raise ValueError("unknown operation")
        ns = self._text(request.get("namespace"), "namespace")
        owner = generation = None
        if op != "lookup":
            owner = self._text(request.get("owner"), "owner")
            generation = self._text(request.get("generation"), "generation", 256)
        keys = None
        entries = None
        if op in {"lookup", "reserve", "remove", "announce"}:
            keys = self._keys(request.get("keys"))
        if op in {"commit", "abort"}:
            entries = request.get("entries")
            if not isinstance(entries, list) or len(entries) > 32768:
                raise ValueError("entries must be a bounded list")
            if any(not isinstance(e, dict) for e in entries):
                raise ValueError("invalid entries")
            self._keys([e.get("key") for e in entries])
            for entry in entries:
                self._text(entry.get("token"), "token", 256)
        ttl = None
        owner_ttl = None
        if op in {"register", "heartbeat", "reserve"}:
            ttl = self._ttl(request.get("ttl_s", 30))
        if op == "reserve":
            owner_ttl = self._ttl(request.get("owner_ttl_s", 30))
        with self.lock:
            now = self.clock()
            self.counts[op] += 1
            response = {"ok": True, "epoch": self.epoch}
            if op in {"register", "heartbeat"}:
                identity = (ns, owner)
                current = self.owners.get(identity)
                if op == "register":
                    self.owners[identity] = (generation, now + ttl)
                    self.epoch += 1
                    response["status"] = "registered"
                elif current is None:
                    response["status"] = "unknown"
                elif current[0] != generation:
                    response["status"] = "stale"
                else:
                    self.owners[identity] = (generation, now + ttl)
                    response["status"] = "renewed"
                response["epoch"] = self.epoch
                return response
            if op == "reserve":
                # First admission can register an endpoint. It cannot replace
                # a newer process generation through an old delayed request.
                current = self.owners.get((ns, owner))
                if current is None:
                    self.owners[(ns, owner)] = (generation, now + owner_ttl)
                elif current[0] == generation:
                    self.owners[(ns, owner)] = (generation, now + owner_ttl)
            results = {}
            if op in {"commit", "abort"}:
                for entry in entries:
                    key = entry["key"]
                    identity = (ns, key)
                    pending = self.pending.get(identity)
                    valid = (
                        pending
                        and pending["owner"] == owner
                        and pending["generation"] == generation
                        and pending["token"] == entry["token"]
                        and pending["expires"] > now
                        and self._live(ns, owner, generation, now)
                    )
                    status = "stale"
                    if valid:
                        del self.pending[identity]
                        if op == "commit":
                            self.ready.setdefault(identity, {})[owner] = generation
                            status = "committed"
                        else:
                            status = "aborted"
                        self.epoch += 1
                    results[key] = {"status": status}
            else:
                for key in keys:
                    identity = (ns, key)
                    owners = self._ready(ns, key, now)
                    if op == "lookup":
                        result = {
                            "status": "ready" if owners else "absent",
                            "owners": owners,
                        }
                    elif not self._live(ns, owner, generation, now):
                        result = {"status": "stale"}
                    elif op == "remove":
                        held = self.ready.get(identity, {})
                        removed = held.get(owner) == generation
                        if removed:
                            del held[owner]
                            if not held:
                                self.ready.pop(identity, None)
                            self.epoch += 1
                        result = {"status": "removed" if removed else "absent"}
                    elif op == "announce":
                        # Only the caller's native ready callback may announce.
                        # It also exposes safe local fallback writes, which can
                        # create additional replicas during directory failures.
                        self.ready.setdefault(identity, {})[owner] = generation
                        self.epoch += 1
                        result = {"status": "announced"}
                    elif owners:
                        result = {"status": "ready", "owners": owners}
                    else:
                        pending = self.pending.get(identity)
                        if pending and (
                            pending["expires"] <= now
                            or not self._live(
                                ns, pending["owner"], pending["generation"], now
                            )
                        ):
                            del self.pending[identity]
                            pending = None
                        if pending and (pending["owner"], pending["generation"]) != (
                            owner,
                            generation,
                        ):
                            result = {"status": "busy", "retry_after_ms": 25}
                        else:
                            if pending is None:
                                pending = {
                                    "owner": owner,
                                    "generation": generation,
                                    "token": uuid.uuid4().hex,
                                    "expires": now + ttl,
                                }
                                self.pending[identity] = pending
                                self.epoch += 1
                            result = {"status": "reserved", "token": pending["token"]}
                    results[key] = result
                    self.counts[f"{op}:{result['status']}"] += 1
            response.update(epoch=self.epoch, entries=results)
            return response

    def stats(self):
        with self.lock:
            return {
                "ok": True,
                "epoch": self.epoch,
                "owner_endpoints": len(self.owners),
                "recorded_keys": len(self.ready),
                "pending_reservations": len(self.pending),
                "operations": dict(self.counts),
                "scope": (
                    "Metadata counts may include expired entries until queried; "
                    "native source leases remain authoritative."
                ),
            }


def make_server(host, port, directory):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def respond(self, status, value):
            payload = json.dumps(value, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self.respond(
                200, directory.stats()
            ) if self.path == "/health" else self.respond(404, {"ok": False})

        def do_POST(self):
            if self.path != "/v1/batch":
                self.respond(404, {"ok": False})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16 * 1024 * 1024:
                    raise ValueError("invalid request size")
                request = json.loads(self.rfile.read(length))
                self.respond(200, directory.apply(request))
            except (ValueError, TypeError, KeyError) as error:
                self.close_connection = True
                self.respond(400, {"ok": False, "error": str(error)})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--status-file", type=Path, required=True)
    args = ap.parse_args()
    directory = OwnerDirectory()
    server = make_server(args.host, args.port, directory)
    stop = threading.Event()

    def halt(signum, frame):
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, halt)
    signal.signal(signal.SIGINT, halt)

    def write_status():
        args.status_file.parent.mkdir(parents=True, exist_ok=True)
        while not stop.is_set():
            value = directory.stats()
            value["observed_ns"] = time.time_ns()
            temporary = args.status_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(value) + "\n")
            temporary.replace(args.status_file)
            stop.wait(5)

    reporter = threading.Thread(target=write_status, daemon=True)
    reporter.start()
    try:
        server.serve_forever()
    finally:
        stop.set()
        server.server_close()
        reporter.join(timeout=6)


if __name__ == "__main__":
    main()
