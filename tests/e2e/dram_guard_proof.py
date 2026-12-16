# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DRAM-only Guard proof on the claim-and-promote path (no claimant).

Linux only, no GPU, no cluster, real NIXL. From the repo root:

    PYTHONPATH=src python tests/e2e/dram_guard_proof.py \\
        --workdir /dev/shm/<new> --logdir <new> --image <ref>

Each NIXL UCX agent takes about 21 MB of /dev/shm, and up to three are live at once
(Guard, source, a consumer). Docker's default 64 MB /dev/shm fits two: the third
segfaults in nixl create_backend. Run docker with --shm-size=1g.

The claimant step is a claim stub on KVCRClient.claim: it claims the one pool
group with a layout, the service's compatibility digest and a control bind
address, then exits without releasing. EOF does not end the lease; the Guard sees
the stub's pidfd report death and promotes, serving with framework_control bound
and g3=None.

Scope: this proof covers claim-and-promote only. It does not run the capacity-only
mode (no --control-port or --inventory-sink-path); that mode is covered by unit
tests with a mocked core or a pre-set first-writer gate, and a Guard core with no
key adapter has no test at all.

Rows:
  1  kvcr-service + claim stub; the stub exits and the Guard promotes:
     ``KVCR_EVENT guard_promoted ... recovered_blocks=0``.
  2  a source KVCR deposits N blocks with a per-block pattern; sha256 per block.
  3  the source gets a kv.move hint naming the Guard as destination; the Guard
     pulls (it sends start_write to the source). The promoted Guard has a
     bound control endpoint (control=127.0.0.1:<port>, from the claim's
     control_bind), so this is an ordinary PASS/FAIL row.
  4  a consumer KVCR pulls the N blocks from the Guard (kv.fetch hint + deliver into
     its own buffer); sha256 compared with step 2, and the Guard's log must show
     it serving >= N blocks. The blocks get there only through row 3: when row 3
     fails row 4 is FAIL or BLOCKED; both count as non-pass.
  5, 5a, 5b  DROPPED (restart survival: kill -9 the service, restart, re-claim):
     not in scope.

The driver measures. A refusal, a missing start_write or recovered_blocks != 0 is
recorded in its row and is not worked around (no change under src/). Any row that
is not PASS (FAIL, NOT_RUN, BLOCKED) makes the exit status 1.

Real: kvcr.service.server.main in its own process (Guard with a real NIXL agent);
the claim stub (KVCRClient.claim, its own process); source and consumer (public
KVCR API, real NIXL, ZMQ control). Test-only glue: the claim stub and the source's
key adapter (a dict between BlockKey and router hash).
"""

import argparse
import contextlib
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

SCRIPT = Path(__file__).resolve()
SRC = SCRIPT.parents[2] / "src"

BLOCK = 1 << 20  # bytes per block: small, so the pool is populated, not sparse
POOL_BYTES = 256 << 20  # the service's one pool (--pool-sizes-gb 0.25)
LAYOUT = [("", BLOCK)]  # the claim's pool layout: one pool, as the service has
DIGEST = "01" * 32
GUARD_INDEX = 0
MOVE_ACTION = "dgp-move"

PROMOTED = re.compile(
    r"KVCR_EVENT guard_promoted .*recovered_blocks=(\d+) .*control=(\S+)"
)
HINT_RESULT = re.compile(
    r"KV hint result; action_id=(\S+) action_type=(\S+) status=(\S+) reason=(\S+) "
    r"failures=(.*)$"
)
SOURCE_WRITE = re.compile(r"KVCR_EVENT source_transfer_requested .*blocks=(\d+)")
TARGET_PULL = re.compile(r"KVCR_EVENT target_transfer_started .*blocks=(\d+)")

ROWS = {  # step -> (name, pass check, expectation)
    "1": (
        "kvcr-service + claim stub (KVCRClient.claim, exit unreleased)",
        "log KVCR_EVENT guard_promoted ... recovered_blocks=0",
        None,
    ),
    "2": (
        "source KVCR deposits N patterned blocks",
        "N blocks resident; resident blocks read back into a cleared buffer "
        "have sha256 equal to the pattern",
        None,
    ),
    "3": (
        "kv.move via a test key adapter (Guard as write destination)",
        "Guard start_write observed for N blocks",
        None,
    ),
    "4": (
        "consumer KVCR fetches from Guard",
        "N blocks fetched, sha256 equal to step 2",
        None,
    ),
}
DROPPED = {  # Rows not run
    step: "restart survival not in scope" for step in ("5", "5a", "5b")
}


def _stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _say(log: Path, text: str) -> None:
    line = f"{_stamp()} {text}"
    with log.open("a") as out:
        out.write(line + "\n")
    print(line, flush=True)


def _key(index: int) -> bytes:
    """A 36 B key."""
    digest = hashlib.sha256(f"dram guard proof key {index}".encode()).digest()
    return b"DGP1" + digest


def _router_hash(index: int) -> int:
    return int.from_bytes(hashlib.sha256(_key(index)).digest()[:8], "little") >> 1


def _pattern(index: int) -> bytes:
    return hashlib.shake_256(f"dram guard proof block {index}".encode()).digest(BLOCK)


def _write_atomic(path: Path, text: str) -> None:
    """Create ``path`` with its content in place, so a poller never reads it empty."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _logging() -> None:
    import logging

    # KVCR() reads no log-level env, and start_write and hint results are
    # DEBUG: the peer sets its level from KVCR_LOG_LEVEL itself.
    logging.basicConfig(
        level=os.environ.get("KVCR_LOG_LEVEL", "INFO").upper(),
        stream=sys.stdout,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )


def _emit(tag: str, value) -> None:
    print(f"{tag} {json.dumps(value)}", flush=True)


# -- service process ----------------------------------------------------------


def _serve(argv: list[str]) -> None:
    """kvcr-service's main(), unchanged; the print records which kvcr ran."""
    import kvcr
    from kvcr.service import server

    print(f"DGP kvcr from {kvcr.__file__}", file=sys.stderr, flush=True)
    sys.argv = ["kvcr-service", *argv]
    server.main()


def _service_argv(work: Path) -> list[str]:
    """Only flags the service parses."""
    return [
        "--socket-path", str(work / "service.sock"),
        "--pool-dir", str(work / "pools"),
        "--guard-count", "1",
        "--pool-sizes-gb", repr(POOL_BYTES / (1 << 30)),  # one pool, fixed here
        "--compatibility-digest", DIGEST,
        "--disable-hugepages",
        "--startup-timeout-seconds", "120",
        "--log-level", "DEBUG",  # start_write and hint results are DEBUG
    ]  # fmt: skip


def _claim_stub(socket_path: str, control_port: int) -> int:
    """Claim the pool group, then exit without releasing.

    Admission: the client sends its own pidfd; the service takes SO_PEERPIDFD or
    verifies the sent one against SO_PEERCRED, so the stub must share the
    service's PID namespace and /proc. The digest must equal
    --compatibility-digest, guard_index must be in range, the layout must name
    one pool per --pool-sizes-gb entry and the control host must be a literal
    IPv4 address the service can bind. Any release, activated or not, stands the
    Guard down, so the stub never calls one: its death promotes.
    """
    from kvcr.service.protocol import KVCRClient

    try:
        hold = KVCRClient(socket_path).claim(
            GUARD_INDEX, LAYOUT, DIGEST, ("127.0.0.1", control_port)
        )
    except Exception as error:  # noqa: BLE001 - recorded in row 1
        _emit(
            "CLAIM",
            {
                "step": "refused",
                "reason": type(error).__name__,
                "message": str(error),
            },
        )
        return 1
    _emit(
        "CLAIM",
        {
            "step": "granted",
            "pid": os.getpid(),
            "incarnation": hold._incarnation,
            "heartbeat_enabled": hold._heartbeat_enabled,
            "pools": [[name, size] for name, _, size in hold.local_dram.pools],
            "control_listener_received": hold._control_listener_fd is not None,
        },
    )
    sys.stdout.flush()
    os._exit(0)  # no release, no finalizers: exit is the death the Guard watches


# -- source and consumer processes --------------------------------------------


class _KeyAdapter:
    """Test key adapter: BlockKey <-> router hash for the proof's N keys."""

    def __init__(self, count: int) -> None:
        self._hashes = {_key(i): _router_hash(i) for i in range(count)}
        self._keys = {h: k for k, h in self._hashes.items()}

    def encode_to_router(self, key):
        return self._hashes[bytes(key)]

    def decode_from_router(self, router_key):
        return self._keys[router_key]  # KeyError: not_found


def _kvcr(name: str, port: int, framework, count: int, **extra):
    import ctypes

    from kvcr import KVCR, KVCRBindings
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, RemoteFWDramOptions
    from kvcr.runtime.control_channels import ZmqPeerControlChannel
    from kvcr.types import RegionDescriptor

    local = extra.pop("local_dram", None)
    return KVCR(
        KVCRConfig(
            nixl_agent_name=name,
            pool_layouts=[("", BLOCK)],
            nixl_listen_port=0,
            operation_timeout_ms=60000,
            abandon_timeout_ms=120000,
            startup_timeout_seconds=120,
        ),
        KVCRBindings(
            framework_control=ZmqPeerControlChannel("127.0.0.1", port, "127.0.0.1"),
            **extra,
        ),
        KVCRBackendConfigs(
            framework_regions=[
                RegionDescriptor(
                    addr=ctypes.addressof(framework), size=BLOCK, label="", count=count
                )
            ],
            local_dram=local,
            remote_fw_dram=RemoteFWDramOptions(eager_ctrl_connect=False),
        ),
    )


def _refs(name: str, count: int) -> dict:
    from kvcr.types import BlockKey, MemoryRef

    return {
        BlockKey(_key(i)): [MemoryRef(end_point_name=name, label="", element_index=i)]
        for i in range(count)
    }


def _envelope(message: str, action: str, kind: str, payload: dict):
    from kvcr.hints.hint_types import KvHintsEnvelope, _HintAction

    return KvHintsEnvelope("0.1", message, [_HintAction(action, kind, "1.0", payload)])


def _wait_op(kvcr, handle, timeout_s: float) -> dict | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for done, entries in kvcr.poll_completed():
            if done == handle:
                return dict(entries)
        time.sleep(0.001)
    return None


def _source(port: int, count: int, work: Path) -> int:
    """Deposit ``count`` patterned blocks; on the trigger, send kv.move to the Guard;
    keep polling (a move source is admitted on this thread) until told to stop."""
    import ctypes

    from kvcr.config import LocalDramOptions

    _logging()
    name = "dgp-source"
    staging = ctypes.create_string_buffer(count * BLOCK)
    local = ctypes.create_string_buffer(2 * count * BLOCK)
    for i in range(count):
        ctypes.memmove(ctypes.addressof(staging) + i * BLOCK, _pattern(i), BLOCK)
    kvcr = _kvcr(
        name,
        port,
        staging,
        count,
        key_adapter=_KeyAdapter(count),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))], "UCX"),
    )
    refs = _refs(name, count)
    keys = list(refs)
    started = time.time()
    results = _wait_op(kvcr, kvcr.deposit(refs), 120)
    staged = [
        _sha(ctypes.string_at(ctypes.addressof(staging) + i * BLOCK, BLOCK))
        for i in range(count)
    ]
    statuses = kvcr.query(keys)
    # Read the resident blocks back: clear the staging buffer, deliver the blocks
    # from KVCR's local DRAM into it, and hash what arrived.
    ctypes.memset(staging, 0, len(staging))
    back = _wait_op(kvcr, kvcr.deliver(refs), 120)
    readback = [
        _sha(ctypes.string_at(ctypes.addressof(staging) + i * BLOCK, BLOCK))
        for i in range(count)
    ]
    _emit(
        "DEPOSITED",
        {
            "completed": results is not None,
            "success": sum(r.success for r in (results or {}).values()),
            "reasons": sorted({str(r.reason) for r in (results or {}).values()}),
            "resident": sum(s[0].name == "HIT" for s in statuses),
            "sha256": staged,
            "readback_completed": back is not None,
            "readback_success": sum(r.success for r in (back or {}).values()),
            "readback_sha256": readback,
            "seconds": round(time.time() - started, 3),
        },
    )
    resident = None
    while not (work / "source-stop").exists():
        kvcr.poll_completed()
        trigger = work / "source-move"
        if trigger.exists() and not (work / "source-moved").exists():
            guard = trigger.read_text().strip()
            # kv.move through the public hint API: the source's own control path
            # stamps sender_incarnation and sender_control_endpoint, which the
            # destination's requested() needs; an injected _KeysToFetch would have
            # to forge both. Only the key adapter is test glue.
            kvcr.submit_hint(
                _envelope(
                    "dgp-move-msg",
                    MOVE_ACTION,
                    "kv.move",
                    {
                        "block_hashes": [_router_hash(i) for i in range(count)],
                        "destination_control_endpoint": guard,
                    },
                )
            )
            (work / "source-moved").touch()
            _emit("MOVE_SUBMITTED", {"destination": guard, "wall": time.time()})
        now = sum(s[0].name == "HIT" for s in kvcr.query(keys))
        if now != resident:
            resident = now
            _emit("SOURCE_RESIDENT", {"blocks": now, "wall": time.time()})
        time.sleep(0.002)
    kvcr.close()
    return 0


def _consumer(name: str, port: int, count: int, work: Path, tag: str) -> int:
    """Start, report READY, and on the trigger pull ``count`` blocks from the Guard
    the trigger names into a zeroed buffer of its own (no local DRAM)."""
    import ctypes

    _logging()
    target = ctypes.create_string_buffer(count * BLOCK)
    kvcr = _kvcr(name, port, target, count, key_adapter=_KeyAdapter(count))
    _emit("READY", {"wall": time.time()})
    trigger = work / f"fetch-{tag}"
    while not trigger.exists():
        kvcr.poll_completed()
        time.sleep(0.01)
    guard = trigger.read_text().strip()
    ctypes.memset(target, 0, len(target))
    request = f"dgp-fetch-{tag}"
    started = time.time()
    kvcr.submit_hint(
        _envelope(
            f"dgp-fetch-msg-{tag}",
            f"dgp-fetch-{tag}",
            "kv.fetch",
            {
                "block_hashes": [_router_hash(i) for i in range(count)],
                "source_control_endpoint": guard,
            },
        ),
        request_id=request,
    )
    refs = _refs(name, count)
    results = _wait_op(kvcr, kvcr.deliver(refs, request_id=request), 120)
    done = time.time()
    entries = [results.get(key) if results else None for key in refs]
    _emit(
        "RESULT",
        {
            "source": guard,
            "completed": results is not None,
            "success": sum(bool(e and e.success) for e in entries),
            "statuses": [
                None if e is None else f"{e.status.name}:{e.reason}" for e in entries
            ],
            "sha256": [
                _sha(ctypes.string_at(ctypes.addressof(target) + i * BLOCK, BLOCK))
                for i in range(count)
            ],
            "started_wall": started,
            "done_wall": done,
        },
    )
    kvcr.close()
    return 0


# -- driver -------------------------------------------------------------------


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except FileNotFoundError:
        return ""


def _line(path: Path, needle: str) -> str | None:
    return next((x for x in _read(path).splitlines() if needle in x), None)


def _tagged(path: Path, tag: str) -> dict | None:
    found = _line(path, tag + " ")
    return json.loads(found.split(tag + " ", 1)[1]) if found else None


def _wait(what: str, predicate, timeout_s: float, *processes):
    deadline = time.monotonic() + timeout_s
    while True:
        value = predicate()
        if value:
            return value
        for process in processes:
            if process.poll() is not None:
                value = predicate()
                if value:
                    return value
                raise RuntimeError(f"process exited {process.returncode} ({what})")
        if time.monotonic() > deadline:
            raise RuntimeError(f"timed out after {timeout_s} s waiting for {what}")
        time.sleep(0.05)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class _Run:
    """One workdir: the service, its claim stub, source and consumer, their logs."""

    def __init__(self, log: Path, work: Path, logdir: Path, timeout_s: float, n: int):
        self.log, self.work, self.logdir = log, work, logdir
        self.timeout_s, self.n = timeout_s, n
        (work / "pools").mkdir(parents=True)
        path = [str(SRC), os.environ.get("PYTHONPATH", "")]
        self.env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(filter(None, path)),
            PYTHONFAULTHANDLER="1",  # a native crash leaves its Python stack
        )
        self.peer_env = dict(self.env, KVCR_LOG_LEVEL="DEBUG")
        self.argv = _service_argv(work)
        self.guard_port = _free_port()
        self.services: list[subprocess.Popen] = []
        self.peers: list[subprocess.Popen] = []
        self.times: dict[str, float] = {}

    def say(self, text: str) -> None:
        _say(self.log, text)

    def mark(self, name: str) -> float:
        self.times[name] = now = time.time()
        return now

    def start_service(self, log_name: str) -> tuple[subprocess.Popen, Path]:
        service_log = self.logdir / log_name
        with service_log.open("wb") as out:
            service = subprocess.Popen(
                [sys.executable, str(SCRIPT), "_serve", *self.argv],
                stdout=out,
                stderr=subprocess.STDOUT,
                env=self.env,
                start_new_session=True,  # its own group, killed at teardown
            )
        self.services.append(service)
        ready = _wait(
            "service ready",
            lambda: _line(service_log, "KVCR service ready"),
            self.timeout_s,
            service,
        )
        self.say(f"service pid {service.pid} ({log_name}): {ready.strip()}")
        return service, service_log

    def claim(self, log_name: str) -> dict:
        """One claim by the stub (its own process, so its exit is a death)."""
        command = [
            sys.executable, str(SCRIPT), "_claim",
            str(self.work / "service.sock"), str(self.guard_port),
        ]  # fmt: skip
        started = time.time()
        with (self.logdir / log_name).open("ab") as out:
            out.write(f"--- {_stamp()} {' '.join(command)}\n".encode())
            out.flush()
            try:
                completed = subprocess.run(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=out,
                    env=self.env,
                    timeout=self.timeout_s,
                )
                stdout, code = completed.stdout, completed.returncode
            except subprocess.TimeoutExpired as error:
                stdout, code = error.stdout or b"", "timeout"
            out.write(stdout)
        steps = []
        for text in stdout.decode(errors="replace").splitlines():
            if text.startswith("CLAIM "):
                with contextlib.suppress(ValueError):
                    steps.append(json.loads(text.split(" ", 1)[1]))
        last = steps[-1] if steps else {}
        return {
            "exit": code,
            "step": last.get("step"),
            "reason": last.get("reason"),
            "message": last.get("message"),
            "pid": last.get("pid"),
            "pools": last.get("pools"),
            "heartbeat_enabled": last.get("heartbeat_enabled"),
            "started_wall": started,
            "ended_wall": time.time(),
        }

    def promoted(self, service_log: Path, service) -> tuple[int, str, str]:
        found = _wait(
            "guard_promoted",
            lambda: _line(service_log, "KVCR_EVENT guard_promoted"),
            self.timeout_s,
            service,
        )
        match = PROMOTED.search(found)
        if match is None:
            raise RuntimeError(f"unparsed guard_promoted line: {found}")
        return int(match.group(1)), f"tcp://{match.group(2)}", found.strip()

    def peer(self, role: str, *args: str) -> tuple[subprocess.Popen, Path]:
        peer_log = self.logdir / f"{role}.log"
        with peer_log.open("wb") as out:
            process = subprocess.Popen(
                [sys.executable, str(SCRIPT), f"_{role.split('-')[0]}", *args],
                stdout=out,
                stderr=subprocess.STDOUT,
                env=self.peer_env,
            )
        self.peers.append(process)
        return process, peer_log

    def close(self) -> None:
        (self.work / "source-stop").touch()
        time.sleep(0.5)
        for process in self.peers:
            if process.poll() is None:
                process.kill()
            process.wait()
        for service in self.services:
            if service.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(service.pid, signal.SIGTERM)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    service.wait(15)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(service.pid, signal.SIGKILL)
            service.wait()
        self.say(
            f"teardown: services exited {[s.returncode for s in self.services]}; "
            "peers killed"
        )


def _row(step: str, passed: bool, observed, evidence) -> dict:
    name, check, expectation = ROWS[step]
    return {
        "step": step,
        "name": name,
        "pass_check": check,
        "expectation": expectation,
        "ran": True,
        "pass": bool(passed),
        "observed": observed,
        "evidence": [str(p) for p in evidence]
        if isinstance(evidence, list)
        else str(evidence),
    }


def _status(step: str, rows: dict) -> str:
    """PASS / FAIL / NOT_RUN / BLOCKED; every non-PASS counts toward exit 1."""
    row = rows[step]
    if row["pass"]:
        return "PASS"
    if not row["ran"]:
        if step == "4" and rows["3"]["ran"] and not rows["3"]["pass"]:
            return "BLOCKED"  # row 3 moved nothing in
        return "NOT_RUN"
    return "FAIL"


def _source_commit(override: str | None) -> str:
    """The HEAD of the source tree that ran (git, else .git/HEAD and its ref)."""
    if override:
        return override
    root = SCRIPT.parents[2]
    try:
        done = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if done.returncode == 0 and done.stdout.strip():
            return done.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        head = (root / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            return (root / ".git" / head[5:]).read_text().strip()
        return head
    except OSError:
        return "unknown"


def _hint_results(path: Path, action: str) -> list[dict]:
    found = []
    for text in _read(path).splitlines():
        match = HINT_RESULT.search(text)
        if match and match.group(1) == action:
            found.append(
                {
                    "action_type": match.group(2),
                    "status": match.group(3).lower(),  # HintStatus logs upper case
                    "reason": match.group(4),
                    "failures": match.group(5),
                }
            )
    return found


def _blocks(path: Path, pattern: re.Pattern) -> tuple[int, int]:
    lines = [pattern.search(t) for t in _read(path).splitlines()]
    hits = [int(m.group(1)) for m in lines if m]
    return len(hits), sum(hits)


def _served(path: Path, consumer: str) -> int:
    """Blocks the Guard's log shows it writing to ``consumer`` as a pull source."""
    pattern = re.compile(
        rf"KVCR_EVENT source_transfer_requested .*target={consumer} blocks=(\d+)"
    )
    return _blocks(path, pattern)[1]


def _proof(run: _Run, rows: dict, out: dict) -> None:
    n, work = run.n, run.work
    expected = [_sha(_pattern(i)) for i in range(n)]

    # 1: kvcr-service + claim stub; the stub exits unreleased, the Guard promotes.
    run.say(f"service argv: kvcr-service {' '.join(run.argv)}")
    service, service_log = run.start_service("service.log")
    run.mark("service_ready")
    first = run.claim("claim.log")
    run.mark("claim_exited")
    run.say(f"[1] stub claim: {first}")
    recovered, guard, line = 0, "", ""
    try:
        recovered, guard, line = run.promoted(service_log, service)
        run.mark("promoted")
    except RuntimeError as error:
        line = f"{type(error).__name__}: {error}"
    run.say(f"[1] {line}")
    rows["1"] = _row(
        "1",
        first["step"] == "granted"
        and bool(guard)
        and guard != "tcp://unbound"
        and recovered == 0,
        {
            "claim": first,
            "guard_promoted": line,
            "recovered_blocks": recovered if guard else None,
            "claim_exit_to_promoted_s": round(
                run.times["promoted"] - run.times["claim_exited"], 3
            )
            if "promoted" in run.times
            else None,
        },
        [service_log, run.logdir / "claim.log"],
    )
    if not guard:
        raise RuntimeError("step 1 failed: no promoted Guard; later steps not run")
    out["guard_endpoint"] = guard

    # 2: the source deposits N patterned blocks.
    source_port = _free_port()
    source, source_log = run.peer("source", str(source_port), str(n), str(work))
    deposited = _wait(
        "source deposit",
        lambda: _tagged(source_log, "DEPOSITED"),
        run.timeout_s,
        source,
    )
    run.say(
        f"[2] source deposit: completed {deposited['completed']}, success "
        f"{deposited['success']}/{n}, resident {deposited['resident']}, "
        f"reasons {deposited['reasons']}"
    )
    rows["2"] = _row(
        "2",
        deposited["success"] == n
        and deposited["resident"] == n
        and deposited["readback_success"] == n
        and deposited["readback_sha256"] == expected,
        {
            "success": deposited["success"],
            "resident": deposited["resident"],
            "reasons": deposited["reasons"],
            "staged_sha256_equal_pattern": deposited["sha256"] == expected,
            "readback_success": deposited["readback_success"],
            "readback_sha256_equal_pattern": deposited["readback_sha256"] == expected,
            "readback_sha256": deposited["readback_sha256"],
        },
        source_log,
    )

    # 3: kv.move at the source naming the Guard; the Guard pulls.
    _write_atomic(work / "source-move", guard)
    run.mark("move_submitted")
    outcome = None
    try:
        outcome = _wait(
            "the Guard's kv.move result",
            lambda: (
                _hint_results(service_log, MOVE_ACTION)
                or [
                    r
                    for r in _hint_results(source_log, MOVE_ACTION)
                    if r["status"] not in ("accepted", "completed")
                ]
            ),
            run.timeout_s,
            source,
        )[0]
    except RuntimeError as error:
        run.say(f"[3] no kv.move outcome: {error}")
    time.sleep(2)  # let the source apply _WriteAccepted before reading residency
    run.mark("move_outcome")
    writes, write_blocks = _blocks(source_log, SOURCE_WRITE)
    pulls, pull_blocks = _blocks(service_log, TARGET_PULL)
    resident = [
        json.loads(t.split("SOURCE_RESIDENT ", 1)[1])["blocks"]
        for t in _read(source_log).splitlines()
        if "SOURCE_RESIDENT " in t
    ]
    guard_results = _hint_results(service_log, MOVE_ACTION)
    if outcome is None:
        branch = "no kv.move outcome at the Guard or the source"
    elif not guard_results:
        branch = f"source refused the hint: {outcome['reason']}"
    elif outcome["status"] != "completed" and not write_blocks:
        branch = f"Guard refused or failed before start_write: {outcome['reason']}"
    elif outcome["status"] != "completed":
        branch = "start_write sent but the pull failed"
    elif write_blocks < n:
        branch = f"fewer than N blocks: {write_blocks}"
    elif not resident or resident[-1] != 0:
        branch = f"source still holds blocks after the move: {resident}"
    else:
        branch = None
    observed = {
        "guard_hint_result": guard_results,
        "source_hint_result": _hint_results(source_log, MOVE_ACTION),
        "source_start_write_events": writes,
        "source_start_write_blocks": write_blocks,
        "guard_target_pull_events": pulls,
        "guard_target_pull_blocks": pull_blocks,
        "source_resident_history": resident,
        "outcome_branch": branch,
    }
    run.say(f"[3] {observed}")
    rows["3"] = _row("3", branch is None, observed, [service_log, source_log])

    # 4: a consumer pulls the N blocks from the Guard.
    consumer, consumer_log = run.peer(
        "consumer-1", "dgp-consumer-1", str(_free_port()), str(n), str(work), "1"
    )
    _wait(
        "consumer-1 ready",
        lambda: _tagged(consumer_log, "READY"),
        run.timeout_s,
        consumer,
    )
    _write_atomic(work / "fetch-1", guard)
    fetched = _wait(
        "consumer-1 result",
        lambda: _tagged(consumer_log, "RESULT"),
        run.timeout_s,
        consumer,
    )
    equal = [a == b for a, b in zip(fetched["sha256"], expected, strict=True)]
    run.say(
        f"[4] consumer-1: success {fetched['success']}/{n}, sha256 equal "
        f"{sum(equal)}/{n}, statuses {sorted(set(map(str, fetched['statuses'])))}"
    )
    served = _served(service_log, "dgp-consumer-1")
    rows["4"] = _row(
        "4",
        rows["3"]["pass"] and fetched["success"] == n and all(equal) and served >= n,
        {
            "success": fetched["success"],
            "sha256_equal": sum(equal),
            "statuses": sorted(set(map(str, fetched["statuses"]))),
            "guard_log_served_blocks": served,
            "after_step3_pass": rows["3"]["pass"],
        },
        [consumer_log, service_log],
    )
    # 5, 5a, 5b: DROPPED (restart survival; see DROPPED).


def main() -> int:
    if sys.argv[1:2] == ["_serve"]:
        _serve(sys.argv[2:])
        return 0
    if sys.argv[1:2] == ["_claim"]:
        socket_path, control_port = sys.argv[2:4]
        return _claim_stub(socket_path, int(control_port))
    if sys.argv[1:2] == ["_source"]:
        port, count, work = sys.argv[2:5]
        return _source(int(port), int(count), Path(work))
    if sys.argv[1:2] == ["_consumer"]:
        name, port, count, work, tag = sys.argv[2:7]
        return _consumer(name, int(port), int(count), Path(work), tag)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workdir", type=Path, required=True, help="must not exist")
    parser.add_argument("--logdir", type=Path, required=True, help="logs, created")
    parser.add_argument("--blocks", type=int, default=16, help="N")
    parser.add_argument("--timeout-s", type=float, default=180, help="per wait")
    parser.add_argument(
        "--image",
        required=True,
        help="image reference the run used, recorded as given (not verified)",
    )
    parser.add_argument("--source-commit", help="source HEAD if git is unavailable")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Linux only: memfd, pidfd and /proc")
    if not 0 < args.blocks * BLOCK <= POOL_BYTES // 2:
        parser.error("--blocks must fit in half the Guard's pool")
    args.workdir.mkdir(parents=True)
    args.logdir.mkdir(parents=True, exist_ok=True)
    log = args.logdir / "driver.log"
    sys.path.insert(0, str(SRC))
    import kvcr

    commit = _source_commit(args.source_commit)
    _say(
        log,
        f"dram guard proof (main): source {commit}, kvcr {kvcr.__file__}, "
        f"N={args.blocks} block={BLOCK} pool={POOL_BYTES} "
        f"workdir {args.workdir}, python {sys.executable}, "
        f"UCX_TLS={os.environ.get('UCX_TLS')!r}",
    )
    run = _Run(log, args.workdir, args.logdir, args.timeout_s, args.blocks)
    rows: dict[str, dict] = {}
    out: dict = {}
    error = None

    def _terminate(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")  # so finally stops the service

    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)
    try:
        _proof(run, rows, out)
    except (Exception, KeyboardInterrupt) as failure:  # noqa: BLE001 - recorded, then cleaned up
        error = f"{type(failure).__name__}: {failure}"
        run.say(f"driver stopped: {error}")
    finally:
        run.close()
        for step in ROWS:
            rows.setdefault(
                step,
                {
                    **_row(step, False, f"not run ({error or 'skipped'})", ""),
                    "ran": False,
                },
            )
        for step in ROWS:
            rows[step]["status"] = _status(step, rows)
        statuses = {step: rows[step]["status"] for step in ROWS}
        regressions = [s for s, v in statuses.items() if v != "PASS"]
        report = {
            "source_commit": commit,
            "kvcr_file": kvcr.__file__,
            "n_blocks": args.blocks,
            "block_bytes": BLOCK,
            "pool_bytes": POOL_BYTES,
            "rows": [rows[step] for step in ROWS],
            "statuses": statuses,
            "regressions": regressions,
            "dropped_rows": DROPPED,
            "guard_endpoint": out.get("guard_endpoint"),
            "times_wall": run.times,
            "driver_error": error,
            "image_as_given": args.image,
        }
        result = args.logdir / "dram-guard-proof.json"
        result.write_text(json.dumps(report, indent=2) + "\n")
    summary = " ".join(f"{step}={status}" for step, status in statuses.items())
    _say(
        log,
        f"DRAM_GUARD_PROOF {summary} regressions={','.join(regressions) or 'none'} "
        f"dropped={','.join(DROPPED)} json={result}",
    )
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main())
