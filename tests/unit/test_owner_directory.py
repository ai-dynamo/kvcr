# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Atomic directory safety and transport contracts, independent of GPU runtime."""

import importlib.util
import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

P = Path(__file__).resolve().parents[2] / "examples/coordinated_placement/directory.py"


def module():
    spec = importlib.util.spec_from_file_location("owner_directory", P)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def reserve(d, owner="peer-a", generation="g1", key="00", namespace="model/tp4"):
    return d.apply(
        {
            "op": "reserve",
            "namespace": namespace,
            "keys": [key],
            "owner": owner,
            "generation": generation,
            "ttl_s": 1,
            "owner_ttl_s": 10,
        }
    )["entries"][key]


def commit(d, entry, owner="peer-a", generation="g1", key="00", namespace="model/tp4"):
    return d.apply(
        {
            "op": "commit",
            "namespace": namespace,
            "owner": owner,
            "generation": generation,
            "entries": [{"key": key, "token": entry["token"]}],
        }
    )["entries"][key]


def lookup(d, key="00", namespace="model/tp4"):
    return d.apply({"op": "lookup", "namespace": namespace, "keys": [key]})["entries"][
        key
    ]


def test_uncommitted_reservation_never_appears_ready():
    d = module().OwnerDirectory()
    r = reserve(d)
    assert r["status"] == "reserved"
    assert lookup(d) == {"status": "absent", "owners": []}
    assert reserve(d, owner="peer-b")["status"] == "busy"
    assert commit(d, r)["status"] == "committed"
    assert lookup(d)["owners"] == [{"owner": "peer-a", "generation": "g1"}]
    assert reserve(d, owner="peer-b")["status"] == "ready"


def test_keys_preserve_cache_group_and_namespace_identity():
    d = module().OwnerDirectory()
    r = reserve(d, key="0001")
    commit(d, r, key="0001")
    assert lookup(d, "0101")["status"] == "absent"
    assert lookup(d, "0001", "other-model/tp4")["status"] == "absent"


def test_expired_reservation_cannot_commit_after_new_owner_wins():
    now = [0.0]
    d = module().OwnerDirectory(clock=lambda: now[0])
    old = reserve(d)
    now[0] = 1.01
    new = reserve(d, owner="peer-b")
    assert new["status"] == "reserved" and old["token"] != new["token"]
    assert commit(d, old)["status"] == "stale"
    assert commit(d, new, owner="peer-b")["status"] == "committed"
    assert lookup(d)["owners"] == [{"owner": "peer-b", "generation": "g1"}]


def test_owner_generation_fences_old_heartbeat_commit_and_remove():
    d = module().OwnerDirectory()
    old = reserve(d)
    commit(d, old)
    d.apply(
        {
            "op": "register",
            "namespace": "model/tp4",
            "owner": "peer-a",
            "generation": "g2",
            "ttl_s": 10,
        }
    )
    assert lookup(d)["status"] == "absent"
    heartbeat = d.apply(
        {
            "op": "heartbeat",
            "namespace": "model/tp4",
            "owner": "peer-a",
            "generation": "g1",
            "ttl_s": 10,
        }
    )
    assert heartbeat["status"] == "stale"
    new = reserve(d, generation="g2")
    assert commit(d, old)["status"] == "stale"
    assert commit(d, new, generation="g2")["status"] == "committed"
    removed = d.apply(
        {
            "op": "remove",
            "namespace": "model/tp4",
            "keys": ["00"],
            "owner": "peer-a",
            "generation": "g1",
        }
    )
    assert removed["entries"]["00"]["status"] == "stale"
    assert lookup(d)["owners"] == [{"owner": "peer-a", "generation": "g2"}]


def test_owner_expiry_invalidates_ready_availability():
    now = [0.0]
    d = module().OwnerDirectory(clock=lambda: now[0])
    r = reserve(d)
    commit(d, r)
    now[0] = 10.01
    assert lookup(d)["status"] == "absent"
    assert reserve(d, owner="peer-b")["status"] == "reserved"


def test_concurrent_reservation_has_one_winner():
    d = module().OwnerDirectory()
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(lambda i: reserve(d, owner=f"peer-{i}"), range(32)))
    assert sum(r["status"] == "reserved" for r in rows) == 1
    assert sum(r["status"] == "busy" for r in rows) == 31


def test_abort_and_remove_are_generation_scoped():
    d = module().OwnerDirectory()
    r = reserve(d)
    aborted = d.apply(
        {
            "op": "abort",
            "namespace": "model/tp4",
            "owner": "peer-a",
            "generation": "g1",
            "entries": [{"key": "00", "token": r["token"]}],
        }
    )
    assert aborted["entries"]["00"]["status"] == "aborted"
    r = reserve(d, owner="peer-b")
    commit(d, r, owner="peer-b")
    d.apply(
        {
            "op": "remove",
            "namespace": "model/tp4",
            "keys": ["00"],
            "owner": "peer-b",
            "generation": "g1",
        }
    )
    assert lookup(d)["status"] == "absent"


def test_http_batch_contract_and_health():
    m = module()
    server = m.make_server("127.0.0.1", 0, m.OwnerDirectory())
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        body = json.dumps(
            {"op": "lookup", "namespace": "m", "keys": ["00", "01"]}
        ).encode()
        request = urllib.request.Request(
            base + "/v1/batch", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            result = json.load(response)
        assert result["ok"] and set(result["entries"]) == {"00", "01"}
        with urllib.request.urlopen(base + "/health", timeout=2) as response:
            assert json.load(response)["ok"]
    finally:
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()
