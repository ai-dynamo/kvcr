#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Jinja embeds these functions before the selected case launcher.
prepare_container() {
  # Only replica zero runs the state agent. Its siblings stay idle and skip installation.
  if [[ $1 == state-agent && ${GROVE_PCLQ_POD_INDEX:?missing Grove pod index} != 0 ]]; then
    exec sleep infinity
  fi

  : "${BENCHMARK_RUN:?benchmark_run must be nonempty}"
  : "${KVCR_COMMIT:?kvcr_commit must be nonempty}"
  kvcr_dir=$(mktemp -d /tmp/kvcr-python.XXXXXX)
  python3 -m pip --isolated install --disable-pip-version-check --no-cache-dir \
    --index-url https://pypi.org/simple --no-deps --target "$kvcr_dir" \
    "kvcr @ https://github.com/ai-dynamo/kvcr/archive/$KVCR_COMMIT.tar.gz"
  export PYTHONPATH="$kvcr_dir${PYTHONPATH:+:$PYTHONPATH}"
  python3 -c 'import os; from importlib.metadata import version; print("Installed KVCR", version("kvcr"), "from", os.environ["KVCR_COMMIT"])'
}

start_frontend() {
  local worker_type=$1 router_config="$kvcr_dir/router.yaml"
  export OTEL_SERVICE_NAME="kvcr-$NIGHTLY_CASE-$KVCR_MODE-frontend"
  cat > "$router_config" <<ROUTER
worker_selection:
  $worker_type:
    type: kvcr
    parameters:
      shared_cache_multiplier: 0.5
ROUTER
  exec python3 -m dynamo.frontend --http-port 8000 --model-path "$MODEL_DIR" \
    --router-mode kv --router-kv-events --router-policy-config "$router_config"
}

start_state_agent() {
  local owner_count=$1
  if [[ -n ${DYN_NAMESPACE_WORKER_SUFFIX:-} ]]; then
    export DYN_NAMESPACE="$DYN_NAMESPACE-$DYN_NAMESPACE_WORKER_SUFFIX"
  fi
  exec python3 -m dynamo.kv_state_agent --max-slots "$owner_count"
}

start_guard() {
  export UCX_NET_DEVICES=all
  exec python3 -m kvcr.service.server --socket-path /run/kvcr/memory.sock \
    --pool-dir /dev/shm/kvcr --guard-count 1 --pool-sizes-gb "$GUARD_POOL_GIB" \
    --compatibility-digest "$GUARD_COMPATIBILITY_DIGEST" --startup-timeout-seconds 120 \
    --health-host 0.0.0.0 --health-port 9092
}

# Grove indexes restart at zero in each group. Offset them to give every cache owner a unique ID.
grove_owner_slot() {
  local first_slot=$1 replica_count=$2 index=${GROVE_PCLQ_POD_INDEX:?missing Grove pod index}
  if [[ ! $index =~ ^[0-9]+$ ]] || (( 10#$index >= replica_count )); then
    echo "Invalid Grove pod index: $index" >&2
    return 1
  fi
  echo "$((first_slot + 10#$index))"
}

kv_events_config='{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:23080","enable_kv_cache_events":true}'

kv_transfer_config() {
  python3 - "$@" <<'PY'
import json
import os
import socket
import sys
import time


def wait_for_guard(path):
    deadline = time.monotonic() + 120
    while True:
        try:
            with socket.socket(socket.AF_UNIX) as connection:
                connection.settimeout(1)
                connection.connect(path)
            return
        except OSError as error:
            if time.monotonic() >= deadline:
                raise SystemExit(f"Guard socket did not become ready: {error}") from error
            time.sleep(1)


pod_ip = os.environ["POD_IP"]
owner_slot = int(sys.argv[1])
owner_id = f"01010101010101010101010101010101:02020202020202020202020202020202/0303030303030303/{owner_slot:032x}"
registration = {"raw_advertise_host": pod_ip, "cache_owner_ids": {"0": owner_id}}
serving_mode = sys.argv[2]
tier = {
    "type": "kvcr",
    "router_capabilities": ["router_hint"],
    "control_host": "0.0.0.0",
    "control_ports": [23280],
    "control_advertise_host": pod_ip,
    "enable_telemetry": True,
    "operation_timeout_ms": 5000,
    "abandon_timeout_ms": 10000,
    "policy": "lru",
}
mode = os.environ["KVCR_MODE"]
if mode == "native":
    tier["secondary_g2_slots"] = int(os.environ["G2_SLOTS"])
elif mode == "guard":
    path = "/run/kvcr/memory.sock"
    # Aggregated workers start alongside Guard. Prefills have an ordered Guard init sidecar.
    if serving_mode == "agg":
        wait_for_guard(path)
    tier["kvcr_service_socket_path"] = path
    tier["compatibility_digest"] = os.environ["GUARD_COMPATIBILITY_DIGEST"]
else:
    raise SystemExit(f"Unknown KVCR mode: {mode}")

offloading = {
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "spec_name": "TieringOffloadingSpec",
        "cpu_bytes_to_use": int(os.environ["PRIMARY_BYTES"]),
        "self_describing_kv_events": True,
        "dynamo_state_agent": registration,
        "offload_prompt_only": True,
        "secondary_tiers": [tier],
    },
}
transfer = offloading
if serving_mode == "prefill":
    transfer = {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            # Dynamo reads this at the top level. vLLM rejects it on the nested connector.
            "dynamo_state_agent": offloading["kv_connector_extra_config"].pop("dynamo_state_agent"),
            "connectors": [offloading, {"kv_connector": "NixlConnector", "kv_role": "kv_producer"}],
        },
    }
print(json.dumps(transfer))
PY
}
