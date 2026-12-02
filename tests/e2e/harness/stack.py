# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Process management for the E2E stack.

Topology (one node, two GPUs, aggregated, TP=1):

    frontend (dynamo.frontend --router-mode kv, kvcr router policy)
    worker[0]  GPU 0  DP=1  KVCR tier -> kvcr_service[0] (Guard 0)
    worker[1]  GPU 1  DP=1  KVCR tier -> kvcr_service[1] (Guard 0)

Every worker is its own process group so a test can kill one engine without
touching its KVCR service, which must outlive the engine for TC-04.
"""

from __future__ import annotations

import ctypes.util
import importlib.util
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote

from .client import Client
from .common import (
    BLOCK_SIZE,
    BlockedError,
    ValidationError,
    save_json,
    utc_now,
    worker_identity,
)

GUARD = "guard"
NON_GUARD = "nonguard"
VLLM = "vllm"
SGLANG = "sglang"
ENGINES = (VLLM, SGLANG)
DISABLED = "disabled"
MODES = (GUARD, NON_GUARD)
MIN_GUARD_KERNEL = (6, 5)
GUARD_PROMOTED = "KVCR_EVENT guard_promoted"
STATE_AGENT_READY = "KV state-agent host started"
# Dynamo 1.8 sends KVCR fetch hints only under its kvcr router policy.
ROUTER_POLICY = "worker_selection:\n  {role}:\n    type: kvcr\n"
CACHE_OWNER_DOMAIN = (
    "01010101010101010101010101010101:02020202020202020202020202020202/0303030303030303"
)
RECOVERY_DISABLED = "KVCR pool recovery disabled"
# The call an engine makes for its model at startup, run on its own.
MODEL_FETCH = (
    "import asyncio, sys; "
    "from dynamo.common.model_fetch import fetch_model; "
    "asyncio.run(fetch_model(sys.argv[1]))"
)


def kernel_release() -> tuple[int, int]:
    match = re.match(r"(\d+)\.(\d+)", platform.release())
    if match is None:
        return (0, 0)
    return int(match.group(1)), int(match.group(2))


def check_port_available(port: int) -> None:
    """Reject active listeners; allow reuse after a prior service exited."""
    try:
        connection = socket.create_connection(("127.0.0.1", port), timeout=0.2)
    except OSError:
        pass
    else:
        connection.close()
        raise ValidationError(f"required TCP port {port} has an active listener")
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("0.0.0.0", port))
            listener.listen(1)
        except OSError as error:
            raise ValidationError(f"required TCP port {port} is unavailable: {error}")


def kvcr_service_command() -> list[str]:
    """Interpreter command that starts the KVCR service.

    KVCR 0.2.0 moved the service to ``kvcr.service.server`` (also installed as
    the ``kvcr-service`` console script); earlier releases expose it as
    ``kvcr.kvcr_service``. Pick by what the installed package provides so the
    harness runs against both.
    """
    try:
        new_layout = importlib.util.find_spec("kvcr.service") is not None
    except ModuleNotFoundError:
        # kvcr itself is missing; the service process reports that clearly.
        new_layout = False
    module = "kvcr.service.server" if new_layout else "kvcr.kvcr_service"
    return [sys.executable, "-m", module]


@dataclass
class Settings:
    model: str
    output: Path
    mode: str = GUARD
    # "vllm": dynamo.vllm with the OffloadingConnector KVCR tier (Guard or
    # non-Guard). "sglang": dynamo.sglang with HiCache and the KVCR storage
    # backend (the SGLang quick-start stack); KVCR runs inside the worker, so no
    # Guard, no sidecars, TC-01..03 only.
    engine: str = "vllm"
    # KVCR NIXL listen ports of the SGLang workers (vLLM's tier picks its own).
    kvcr_nixl_ports: tuple[int, ...] = (18771, 18772, 18773)
    # HiCache host staging per SGLang worker, GiB.
    hicache_gb: int = 2
    # SGLang backend's verify_transfer_bytes: blake2b over every delivered byte
    # on the request path (~360 ms for 183 MB). Functional evidence, not for
    # latency arms; off by default.
    sglang_verify_bytes: bool = False
    # Extra environment for every worker process (engine experiments).
    worker_env: dict[str, str] = field(default_factory=dict)
    # "agg": two decode workers, worker 0 KVCR source, worker 1 target.
    # "disagg": 2P+1D: workers 0/1 are prefill workers (KVCR
    # source/target, the P->D hop uses NixlConnector), worker 2 is the single
    # decode worker. Requests pin the prefill worker; the decode is shared.
    topology: str = "agg"
    gpus: tuple[int, ...] = (0, 1)
    http_port: int = 8000
    reference_http_port: int = 8001
    control_ports: tuple[int, ...] = (17771, 17772, 17773)
    event_ports: tuple[int, ...] = (20081, 20082, 20083)
    system_ports: tuple[int, ...] = (9091, 9092, 9093)
    nixl_side_channel_ports: tuple[int, ...] = (5601, 5602, 5603)
    sglang_ports: tuple[int, ...] = (24010, 24011, 24012)
    pool_gb: int = 2
    g2_slots: int = 256
    cpu_bytes_to_use: int = 2_000_000_000
    max_model_len: int = 32000
    gpu_memory_utilization: float = 0.8
    compatibility_digest: str = ""
    batch_invariant: bool = False
    state_agent: bool = True
    # KVCR's quick-start disables vLLM's hybrid KV cache manager. Models with
    # non-attention layers (Qwen3.5 GDN, Mamba hybrids) cannot be unified into
    # one KV group, so they need the manager kept on.
    disable_hybrid_kv_cache_manager: bool = True
    # Eager mode keeps the stack simple, but GDN/Mamba layers without CUDA
    # graphs decode very slowly (Qwen3.5 reference phase took ~40 min).
    enforce_eager: bool = True
    # Sidecar topology: kvcr_service instances run in their own containers and
    # share this directory (sockets + logs) with the vLLM container. None means
    # the harness launches the services itself in-process.
    external_services: Path | None = None
    readiness_timeout: float = 600
    request_timeout: float = 120
    extra_worker_args: list[str] = field(default_factory=list)
    # Extra environment for the Dynamo frontend only (e.g. DYN_LOG for router
    # debugging).
    frontend_env: dict[str, str] = field(default_factory=dict)
    model_revision: str | None = None
    block_size: int = BLOCK_SIZE

    def __post_init__(self) -> None:
        if not self.compatibility_digest:
            self.compatibility_digest = f"kvcr-e2e-{self.model}-{uuid.uuid4().hex[:8]}"


class Managed:
    """A child process in its own session with a log file."""

    def __init__(self, name: str, command: list[str], env: dict[str, str], log: Path):
        self.name = name
        self.command = command
        self.log_path = log
        self.started_at = utc_now()
        self.stopped = False
        self._log = log.open("ab")
        try:
            self.process = subprocess.Popen(
                command,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        except BaseException:
            self._log.close()
            raise

    @property
    def pid(self) -> int:
        return self.process.pid

    def alive(self) -> bool:
        return self.process.poll() is None

    def signal_group(self, number: int) -> bool:
        try:
            os.killpg(self.process.pid, number)
            return True
        except ProcessLookupError:
            return False

    def stop(self, grace: float = 20) -> dict[str, Any]:
        outcome: dict[str, Any] = {"name": self.name, "pid": self.process.pid}
        self.stopped = True
        self.signal_group(signal.SIGTERM)
        try:
            self.process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            outcome["sigkill"] = True
        # Descendants may survive their leader; sweep the whole group.
        self.signal_group(signal.SIGKILL)
        try:
            self.process.wait(timeout=10)
            outcome["exit_code"] = self.process.returncode
        except subprocess.TimeoutExpired:
            outcome["error"] = "process did not exit"
        self._log.close()
        return outcome

    def log_text(self) -> str:
        return self.log_path.read_text(errors="replace")


class ExternalService:
    """A kvcr_service that lives in another container; observed, not owned.

    Liveness is a connect() to its Unix socket; its log is a file the sidecar
    writes into the shared directory. stop() is a no-op: the sidecar's lifetime
    belongs to the orchestrator, which is exactly what TC-04 relies on.
    """

    def __init__(self, name: str, socket_path: Path, log_path: Path) -> None:
        self.name = name
        self.socket_path = socket_path
        self.log_path = log_path
        self.stopped = False
        self.started_at = utc_now()

    def alive(self) -> bool:
        try:
            probe = socket.socket(socket.AF_UNIX)
            probe.settimeout(1)
            probe.connect(str(self.socket_path))
            probe.close()
            return True
        except OSError:
            return False

    def log_text(self) -> str:
        try:
            return self.log_path.read_text(errors="replace")
        except OSError:
            return ""

    def stop(self, grace: float = 0) -> dict[str, Any]:
        return {"name": self.name, "external": True}


class Stack:
    def __init__(self, settings: Settings, evidence: Path) -> None:
        self.settings = settings
        self.evidence = evidence
        self.model_snapshot: str | None = None
        self.evidence.mkdir(parents=True, exist_ok=True)
        self.children: list[Managed] = []
        self.discovery: tempfile.TemporaryDirectory | None = None
        self.services: dict[int, Managed] = {}
        self.state_agent: Managed | None = None
        self.workers: dict[int, Managed] = {}
        self.worker_ids: dict[int, str] = {}
        self.retired_ids: set[str] = set()
        self.frontend: Managed | None = None
        self.kvcr_run_dir = Path(tempfile.mkdtemp(prefix="e2e-run-"))
        self.pool_dir = Path("/dev/shm/e2e-pool-" + uuid.uuid4().hex[:8])
        self.deadline_check: Callable[[], None] = lambda: None

    # -- preflight ---------------------------------------------------------

    def preflight(self) -> dict[str, Any]:
        import torch

        shm = os.statvfs("/dev/shm")
        data: dict[str, Any] = {
            "kernel": platform.release(),
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "shm_available_bytes": shm.f_bavail * shm.f_frsize,
            "libatomic": ctypes.util.find_library("atomic"),
            "mode": self.settings.mode,
            "devices": [],
        }
        save_json(self.evidence / "preflight.json", data)
        needed = max(self.settings.gpus) + 1
        if not data["cuda_available"] or data["device_count"] < needed:
            raise BlockedError(f"The run needs {needed} usable CUDA GPU(s) on one node")
        for index in sorted(set(self.settings.gpus)):
            value = torch.ones(16, device=f"cuda:{index}").sum().item()
            data["devices"].append(
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "probe": value,
                }
            )
            if value != 16:
                raise ValidationError(f"CUDA compute probe failed on GPU {index}")
        if self.settings.mode == GUARD:
            if kernel_release() < MIN_GUARD_KERNEL:
                raise BlockedError(
                    "Guard mode needs Linux "
                    f"{MIN_GUARD_KERNEL[0]}.{MIN_GUARD_KERNEL[1]}+ "
                    f"(SO_PEERPIDFD); this node runs {platform.release()}"
                )
            if data["libatomic"] is None:
                raise BlockedError("Guard mode needs the system libatomic runtime")
            needed = 2 * (self.settings.pool_gb * 1024**3 + 128 * 1024**2)
            if (
                self.settings.external_services is None
                and data["shm_available_bytes"] < needed
            ):
                raise BlockedError(
                    f"/dev/shm has {data['shm_available_bytes']} bytes free; two Guard "
                    f"pools need at least {needed}"
                )
        for port in (
            self.settings.http_port,
            self.settings.reference_http_port,
            *self.settings.control_ports,
            *self.settings.event_ports,
            *self.settings.system_ports,
        ):
            check_port_available(port)
        save_json(self.evidence / "preflight.json", data)
        return data

    # -- environment -------------------------------------------------------

    def base_env(self) -> dict[str, str]:
        if self.discovery is None:
            self.discovery = tempfile.TemporaryDirectory(prefix="e2e-disc-")
        env = os.environ.copy()
        env.pop("NATS_SERVER", None)
        env.update(
            DYN_REQUEST_PLANE="tcp",
            DYN_EVENT_PLANE="zmq",
            PYTHONHASHSEED="0",
            VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES="1",
        )
        env["DYN_DISCOVERY_BACKEND"] = "file"
        env["DYN_FILE_KV"] = self.discovery.name
        if self.settings.batch_invariant:
            env["VLLM_BATCH_INVARIANT"] = "1"
        return env

    def reset_discovery(self) -> None:
        if self.discovery is not None:
            self.discovery.cleanup()
            self.discovery = None

    # -- configuration -----------------------------------------------------

    def tier_config(self, index: int) -> dict[str, Any]:
        tier: dict[str, Any] = {
            "type": "kvcr",
            "router_capabilities": ["router_hint"],
            "control_host": "0.0.0.0",
            "control_ports": [self.settings.control_ports[index]],
            "control_advertise_host": "127.0.0.1",
            "operation_timeout_ms": 5000,
            "abandon_timeout_ms": 10000,
            "enable_telemetry": True,
        }
        if self.settings.mode == GUARD:
            tier["kvcr_service_socket_path"] = str(self.service_socket(index))
            tier["compatibility_digest"] = self.settings.compatibility_digest
        else:
            tier["secondary_g2_slots"] = self.settings.g2_slots
        return tier

    @staticmethod
    def cache_owner_id(slot: int) -> str:
        """Stable per-slot CacheOwnerId; a replacement worker reuses its slot."""
        return f"{CACHE_OWNER_DOMAIN}/{slot:032x}"

    @staticmethod
    def advertise_host() -> str:
        """A non-loopback address of this host for the state agent's raw ZMQ link."""
        host = socket.gethostbyname(socket.gethostname())
        if host.startswith("127."):
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(("10.255.255.255", 1))
                host = probe.getsockname()[0]
        return host

    def uses_state_agent(self) -> bool:
        if self.settings.engine == SGLANG:
            # The SGLang backend publishes KVCR-owned inventory only through
            # Dynamo's KV state-agent host.
            return self.settings.state_agent
        return self.settings.mode == GUARD and self.settings.state_agent

    def transfer_config(self, index: int) -> dict[str, Any]:
        extra: dict[str, Any] = {
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": self.settings.cpu_bytes_to_use,
            "self_describing_kv_events": True,
            "secondary_tiers": [self.tier_config(index)],
        }
        if self.uses_state_agent():
            extra["dynamo_state_agent"] = {
                "raw_advertise_host": self.advertise_host(),
                "cache_owner_ids": {"0": self.cache_owner_id(index)},
            }
        return {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": extra,
        }

    # -- topology helpers --------------------------------------------------

    @property
    def disagg(self) -> bool:
        return self.settings.topology == "disagg"

    @property
    def decode_index(self) -> int | None:
        return 2 if self.disagg else None

    @property
    def served_role(self) -> str:
        """Which worker id identifies the KVCR-relevant worker of a response."""
        return "prefill" if self.disagg else "decode"

    def identity(self, body: dict[str, Any]) -> str | None:
        return worker_identity(body, self.served_role)[0]

    def pin(self, index: int) -> dict[str, str | None]:
        """Request kwargs that route a request through worker[index]."""
        if not self.disagg:
            return {"worker": self.worker_ids.get(index)}
        return {
            "prefill": self.worker_ids.get(index),
            "worker": self.worker_ids.get(2),
        }

    def disaggregation_mode(self, index: int) -> str | None:
        if not self.disagg:
            return None
        return "decode" if index == 2 else "prefill"

    def kv_transfer_config(self, index: int, *, kvcr: bool) -> dict[str, Any] | None:
        mode = self.disaggregation_mode(index)
        if mode is None:
            return self.transfer_config(index) if kvcr else None
        if mode == "decode":
            return {"kv_connector": "NixlConnector", "kv_role": "kv_consumer"}
        nixl = {"kv_connector": "NixlConnector", "kv_role": "kv_producer"}
        if not kvcr:
            return nixl
        kvcr_cfg = self.transfer_config(index)
        extra: dict[str, Any] = {"connectors": [kvcr_cfg, nixl]}
        # Dynamo reads dynamo_state_agent only from the top-level extra config;
        # nested in MultiConnector the state agent never attaches to a prefill
        # worker. vLLM's MultiConnector ignores keys other than "connectors",
        # but its nested OffloadingConnector rejects keys it does not declare.
        state_agent = kvcr_cfg["kv_connector_extra_config"].pop(
            "dynamo_state_agent", None
        )
        if state_agent is not None:
            extra["dynamo_state_agent"] = state_agent
        return {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": extra,
        }

    def events_config(self, index: int) -> dict[str, Any]:
        return {
            "publisher": "zmq",
            "topic": "kv-events",
            "endpoint": f"tcp://*:{self.settings.event_ports[index]}",
            "enable_kv_cache_events": True,
        }

    def sglang_kvcr_config(self, index: int) -> dict[str, Any]:
        """``--hicache-storage-backend-extra-config`` for worker[index].

        Mirrors KVCR's SGLang quick start: KVCR DRAM inside the worker, remote
        hints on, prefix keys passed to the storage layer, telemetry on so the
        worker logs the KVCR counters the cases read (``enable_telemetry`` in
        the SGLang release, ``diagnostic_telemetry`` in older HiCache commits;
        each warns about the other's key and ignores it). The control address
        must be routable (the backend rejects loopback).
        """
        return {
            "publish_inventory": True,
            "control_advertise_host": self.advertise_host(),
            "control_port": self.settings.control_ports[index],
            "nixl_listen_port": self.settings.kvcr_nixl_ports[index],
            "local_dram_bytes": self.settings.pool_gb << 30,
            "enable_remote_hint": True,
            "hicache_storage_pass_prefix_keys": True,
            "align_storage_prefix": True,
            "combine_page_reads": True,
            "combine_page_writes": True,
            "diagnostic_telemetry": True,
            "enable_telemetry": True,
            "verify_transfer_bytes": self.settings.sglang_verify_bytes,
            "startup_timeout_seconds": 300,
            "operation_timeout_ms": 20000,
            "abandon_timeout_ms": 60000,
        }

    def sglang_worker_command(self, index: int, *, kvcr: bool) -> list[str]:
        command = [
            sys.executable,
            "-m",
            "dynamo.sglang",
            "--model-path",
            self.model_snapshot or self.settings.model,
            "--served-model-name",
            self.settings.model,
            "--tp-size",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.settings.sglang_ports[index]),
            "--dtype",
            "bfloat16",
            # Deterministic inference with the radix cache needs fa3/fa4/triton
            # (SGLang RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND); the
            # quick start's trtllm_mha stays the default otherwise. A
            # --worker-arg --attention-backend replaces it (one flag only).
            *(
                []
                if any(
                    arg.startswith("--attention-backend")
                    for arg in self.settings.extra_worker_args
                )
                else [
                    "--attention-backend",
                    "fa3" if self.settings.batch_invariant else "trtllm_mha",
                ]
            ),
            "--context-length",
            str(min(self.settings.max_model_len, 8192)),
            "--max-total-tokens",
            str(min(self.settings.max_model_len, 8192)),
            "--chunked-prefill-size",
            str(min(self.settings.max_model_len, 8192)),
            "--max-running-requests",
            "4",
            "--page-size",
            str(BLOCK_SIZE),
            "--mem-fraction-static",
            str(self.settings.gpu_memory_utilization),
            # SGLang 1.0 split --disable-cuda-graph (and the piecewise graph) into
            # the decode and prefill graphs.
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--incremental-streaming-output",
            "--enable-metrics",
            # SGLang's batch-invariant mode; the token comparison against the
            # reference needs it (a bare Qwen3-0.6B diverged at token 11
            # between two identical runs without it).
            *(
                ["--enable-deterministic-inference"]
                if self.settings.batch_invariant
                else []
            ),
            *self.settings.extra_worker_args,
        ]
        if kvcr:
            command += [
                "--enable-hierarchical-cache",
                "--hicache-size",
                str(self.settings.hicache_gb),
                "--hicache-mem-layout",
                "page_first",
                "--hicache-write-policy",
                "write_through",
                "--hicache-storage-backend",
                "kvcr",
                "--hicache-storage-prefetch-policy",
                "wait_complete",
                "--hicache-storage-backend-extra-config",
                json.dumps(self.sglang_kvcr_config(index)),
                "--kv-events-config",
                json.dumps(
                    {
                        "publisher": "zmq",
                        "format": "dynamo",
                        "topic": "",
                        "endpoint": f"tcp://*:{self.settings.event_ports[index]}",
                    }
                ),
            ]
        return command

    def worker_command(self, index: int, *, kvcr: bool) -> list[str]:
        if self.settings.engine == SGLANG:
            return self.sglang_worker_command(index, kvcr=kvcr)
        command = [
            sys.executable,
            "-m",
            "dynamo.vllm",
            "--model",
            self.model_snapshot or self.settings.model,
            *(
                ["--served-model-name", self.settings.model]
                if self.model_snapshot
                else []
            ),
            "--tensor-parallel-size",
            "1",
            "--data-parallel-size",
            "1",
            "--block-size",
            str(self.settings.block_size),
            "--max-model-len",
            str(self.settings.max_model_len),
            "--enable-prefix-caching",
            *(
                ["--disable-hybrid-kv-cache-manager"]
                if self.settings.disable_hybrid_kv_cache_manager
                else []
            ),
            *(["--enforce-eager"] if self.settings.enforce_eager else []),
            "--gpu-memory-utilization",
            str(self.settings.gpu_memory_utilization),
            *self.settings.extra_worker_args,
        ]
        mode = self.disaggregation_mode(index)
        if mode is not None:
            command += ["--disaggregation-mode", mode]
        transfer = self.kv_transfer_config(index, kvcr=kvcr)
        if transfer is not None:
            command += ["--kv-transfer-config", json.dumps(transfer)]
        if kvcr or (mode is not None):
            command += ["--kv-events-config", json.dumps(self.events_config(index))]
        return command

    def service_socket(self, index: int) -> Path:
        if self.settings.external_services is not None:
            return self.settings.external_services / f"memory-{index}.sock"
        return self.kvcr_run_dir / f"memory-{index}.sock"

    def attach_service(self, index: int) -> ExternalService:
        """Sidecar topology: wait for the shared socket instead of launching."""
        assert self.settings.external_services is not None
        service = ExternalService(
            f"kvcr-service-{index}",
            self.service_socket(index),
            self.settings.external_services / f"kvcr-service-{index}.log",
        )
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if service.alive():
                self.services[index] = service  # type: ignore[assignment]
                save_json(
                    self.evidence / f"{service.name}.launch.json",
                    {
                        "external": True,
                        "socket": str(service.socket_path),
                        "log": str(service.log_path),
                        "attached_at": utc_now(),
                    },
                )
                return service
            time.sleep(1)
        raise ValidationError(
            f"external kvcr_service {index} socket {service.socket_path} not reachable"
        )

    # -- launching ---------------------------------------------------------

    def _spawn(self, name: str, command: list[str], env: dict[str, str]) -> Managed:
        log = self.evidence / f"{name}.log"
        child = Managed(name, command, env, log)
        self.children.append(child)
        save_json(
            self.evidence / f"{name}.launch.json",
            {
                "command": command,
                "pid": child.pid,
                "started_at": child.started_at,
                "environment_overrides": {
                    key: env[key]
                    for key in sorted(env)
                    if key.startswith(
                        ("DYN_", "VLLM_", "CUDA_", "KVCR_", "PYTHONHASHSEED")
                    )
                },
            },
        )
        return child

    def frontend_command(self, port: int) -> list[str]:
        policy = self.evidence / "router-policy.yaml"
        # In 2P+1D the KVCR tiers, and so the fetch hints, sit on the prefill workers.
        role = "prefill" if self.disagg else "aggregated"
        policy.write_text(ROUTER_POLICY.format(role=role))
        return [
            sys.executable,
            "-m",
            "dynamo.frontend",
            "--router-mode",
            "kv",
            "--router-policy-config",
            str(policy),
            "--http-port",
            str(port),
        ]

    def start_frontend(self, port: int, name: str = "frontend") -> Managed:
        command = self.frontend_command(port)
        env = self.base_env()
        env.update(self.settings.frontend_env)
        self.frontend = self._spawn(name, command, env)
        return self.frontend

    def start_state_agent(self) -> Managed:
        """Run Dynamo's KV state-agent host so a dead engine's cache stays routable.

        Without it the router drops a vanished worker's blocks and never hints
        at its Guard. One host serves both worker slots.
        """
        command = [
            sys.executable,
            "-m",
            "dynamo.kv_state_agent",
            "--max-slots",
            "2",
        ]
        env = self.base_env()
        env["DYN_SYSTEM_PORT"] = str(max(self.settings.system_ports) + 1)
        agent = self._spawn("kv-state-agent", command, env)
        self.state_agent = agent
        self.wait_log(agent, STATE_AGENT_READY, 120)
        return agent

    def start_service(self, index: int) -> Managed:
        if self.settings.mode != GUARD:
            raise ValidationError("KVCR services are only launched in Guard mode")
        if self.settings.external_services is not None:
            return self.attach_service(index)  # type: ignore[return-value]
        pool_dir = self.pool_dir / str(index)
        pool_dir.mkdir(parents=True, exist_ok=True)
        command = [
            *kvcr_service_command(),
            "--socket-path",
            str(self.service_socket(index)),
            "--pool-dir",
            str(pool_dir),
            "--guard-count",
            "1",
            "--pool-sizes-gb",
            str(self.settings.pool_gb),
            "--compatibility-digest",
            self.settings.compatibility_digest,
            "--log-level",
            "DEBUG",
        ]
        service = self._spawn(f"kvcr-service-{index}", command, self.base_env())
        self.services[index] = service
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if not service.alive():
                raise ValidationError(
                    f"kvcr_service {index} exited early: {service.process.returncode}"
                )
            try:
                probe = socket.socket(socket.AF_UNIX)
                probe.settimeout(1)
                probe.connect(str(self.service_socket(index)))
                probe.close()
                return service
            except OSError:
                time.sleep(0.5)
        raise ValidationError(f"kvcr_service {index} socket did not become ready")

    def fetch_model(self) -> None:
        """Fill the model cache before two engines start at the same time.

        Two engines that fetch one model into an empty cache fail on its blob
        lock: hf-hub gives up after about 5 s.
        """
        log = self.evidence / "model-fetch.log"
        command = [sys.executable, "-c", MODEL_FETCH, self.settings.model]
        if self.settings.model_revision:
            command = [
                sys.executable,
                "-c",
                "import sys; from huggingface_hub import snapshot_download; "
                "print(snapshot_download(sys.argv[1], revision=sys.argv[2]))",
                self.settings.model,
                self.settings.model_revision,
            ]
        try:
            with log.open("w") as output:
                result = subprocess.run(
                    command,
                    stdout=subprocess.PIPE if self.settings.model_revision else output,
                    stderr=output,
                    text=True,
                    timeout=self.settings.readiness_timeout,
                )
                if result.returncode == 0 and self.settings.model_revision:
                    self.model_snapshot = result.stdout.strip()
                    if (
                        not Path(self.model_snapshot).is_absolute()
                        or not Path(self.model_snapshot).is_dir()
                    ):
                        raise ValidationError(
                            f"model fetch returned no local snapshot; see {log.name}"
                        )
                    print(self.model_snapshot, file=output)
        except subprocess.TimeoutExpired as error:
            raise ValidationError(f"model fetch timed out; see {log.name}") from error
        if result.returncode != 0:
            raise ValidationError(
                f"model fetch exited with status {result.returncode}; see {log.name}"
            )

    def start_worker(self, index: int, *, kvcr: bool = True, tag: str = "") -> Managed:
        env = self.base_env()
        env.update(self.settings.worker_env)
        env["CUDA_VISIBLE_DEVICES"] = str(self.settings.gpus[index])
        env["VLLM_LOGGING_LEVEL"] = "DEBUG"
        env["DYN_SYSTEM_PORT"] = str(self.settings.system_ports[index])
        if self.disagg:
            # Three NIXL side channels on one host; Dynamo only sets the host
            # when it recognises a top-level NixlConnector.
            env.setdefault("VLLM_NIXL_SIDE_CHANNEL_HOST", "127.0.0.1")
            env["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(
                self.settings.nixl_side_channel_ports[index]
            )
        name = f"worker-{index}{tag}"
        if self.settings.engine == SGLANG:
            env["PROMETHEUS_MULTIPROC_DIR"] = str(self.evidence / f"{name}.prometheus")
            Path(env["PROMETHEUS_MULTIPROC_DIR"]).mkdir(parents=True, exist_ok=True)
            save_json(
                self.evidence / f"{name}.kvcr-config.json",
                self.sglang_kvcr_config(index) if kvcr else None,
            )
        else:
            save_json(
                self.evidence / f"{name}.kv-transfer-config.json",
                self.kv_transfer_config(index, kvcr=kvcr),
            )
        worker = self._spawn(name, self.worker_command(index, kvcr=kvcr), env)
        self.workers[index] = worker
        previous = self.worker_ids.pop(index, None)
        if previous is not None:
            self.retired_ids.add(previous)
        return worker

    # -- readiness ---------------------------------------------------------

    def check_children(self, *names: str) -> None:
        for child in self.children:
            if names and child.name not in names:
                continue
            if child in self.workers.values() or child is self.frontend:
                if not child.alive():
                    raise ValidationError(
                        f"{child.name} exited early with status "
                        f"{child.process.returncode}"
                    )
            elif (
                child in list(self.services.values()) or child is self.state_agent
            ) and not child.alive():
                raise ValidationError(
                    f"{child.name} exited with status {child.process.returncode}"
                )

    def wait_model(self, client: Client) -> dict[str, Any]:
        deadline = time.monotonic() + self.settings.readiness_timeout
        last = "model not registered"
        while time.monotonic() < deadline:
            self.deadline_check()
            self.check_children()
            try:
                data = client.models(timeout=5)
            except Exception as error:  # noqa: BLE001 - readiness polling
                last = str(error)
            else:
                if any(
                    m.get("id") == self.settings.model for m in data.get("data", [])
                ):
                    return data
                last = (
                    f"model not listed yet: "
                    f"{[m.get('id') for m in data.get('data', [])]}"
                )
            time.sleep(2)
        raise ValidationError(f"model readiness timed out: {last}")

    def discovery_instance_ids(self) -> set[str]:
        """Instance IDs registered in the file discovery store (decimal strings).

        Dynamo's file store names model/instance records by hex instance ID, so
        the directory itself lists every registered worker.
        """
        if self.discovery is None:
            return set()
        found: set[str] = set()
        root = Path(self.discovery.name)
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            key = unquote(path.relative_to(root).as_posix())
            parts = key.lower().split("/")
            if "instances" not in parts and "models" not in parts:
                continue
            if len(parts) < 2 or parts[-2] != "generate":
                continue
            if re.fullmatch(r"[0-9a-f]{1,16}", parts[-1]):
                found.add(str(int(parts[-1], 16)))
        return found

    def discover_worker(self, client: Client, index: int) -> str:
        """Learn the instance ID of worker[index].

        Workers start one at a time, so the first unknown decode_worker_id
        belongs to the worker most recently launched. Unhinted probes let the
        router choose; when it keeps choosing a known worker, candidates from
        the discovery store are confirmed with a pinned probe instead.
        """
        known = {wid for i, wid in self.worker_ids.items() if i != index}
        known |= self.retired_ids
        errors = 0
        attempt = 0
        deadline = time.monotonic() + self.settings.readiness_timeout
        while time.monotonic() < deadline:
            attempt += 1
            self.deadline_check()
            self.check_children()
            candidates = [
                wid for wid in self.discovery_instance_ids() if wid not in known
            ]
            pinned = candidates[0] if attempt % 2 and len(candidates) == 1 else None
            role = "decode" if (not self.disagg or index == 2) else "prefill"
            pin: dict[str, str | None] = {"worker": pinned}
            if self.disagg and index != 2:
                # The prefill router rejects a request that pins only the decode
                # worker, so pin both or neither.
                pin = (
                    {"prefill": pinned, "worker": self.worker_ids.get(2)}
                    if pinned is not None
                    else {}
                )
            probe = client.completion(
                f"probe-w{index}-{attempt:02d}",
                f"identity probe {uuid.uuid4().hex}",
                max_tokens=1,
                extra_fields=["worker_id"],
                **pin,
            )
            if probe.ok and probe.body is not None:
                worker, _ = worker_identity(probe.body, role)
                if worker is not None and worker not in known:
                    self.worker_ids[index] = worker
                    return worker
            else:
                errors += 1
            time.sleep(3)
        raise ValidationError(
            f"worker {index} was never selected by the router in {attempt} probes "
            f"({errors} probe errors; discovery candidates "
            f"{sorted(self.discovery_instance_ids() - known)})"
        )

    # -- failure injection -------------------------------------------------

    def kill_worker(self, index: int) -> dict[str, Any]:
        worker = self.workers.pop(index)
        killed_at = utc_now()
        worker.stopped = True
        worker.signal_group(signal.SIGKILL)
        try:
            worker.process.wait(timeout=30)
        except subprocess.TimeoutExpired as error:
            raise ValidationError(f"worker {index} survived SIGKILL") from error
        retired = self.worker_ids.pop(index, None)
        if retired is not None:
            self.retired_ids.add(retired)
        return {
            "worker": worker.name,
            "pid": worker.pid,
            "killed_at": killed_at,
            "instance_id": retired,
        }

    def wait_log(
        self, child: Managed, needle: str, timeout: float, count: int = 1
    ) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.deadline_check()
            text = child.log_text()
            if text.count(needle) >= count:
                return text
            if not child.alive():
                raise ValidationError(
                    f"{child.name} exited while waiting for {needle!r}"
                )
            time.sleep(1)
        raise ValidationError(f"{child.name} did not log {needle!r} within {timeout}s")

    # -- teardown ----------------------------------------------------------

    def stop(self, *children: Managed) -> list[dict[str, Any]]:
        outcomes = []
        targets = list(children) or list(reversed(self.children))
        for child in targets:
            if not child.stopped:
                outcomes.append(child.stop())
        return outcomes

    def cleanup(self) -> dict[str, Any]:
        outcomes = self.stop()
        self.reset_discovery()
        removed = []
        for path in (self.kvcr_run_dir, self.pool_dir):
            if path.exists():
                for item in sorted(path.rglob("*"), reverse=True):
                    try:
                        item.unlink() if not item.is_dir() else item.rmdir()
                    except OSError:
                        pass
                try:
                    path.rmdir()
                    removed.append(str(path))
                except OSError:
                    pass
        report = {"owned_processes": outcomes, "removed_paths": removed}
        save_json(self.evidence / "cleanup.json", report)
        if any("error" in outcome for outcome in outcomes):
            raise ValidationError("owned process cleanup did not finish")
        return report
