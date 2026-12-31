#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Two prefill replicas use slots 0 and 1. The third prefill (slot 2) shares a host with decode.
prepare_container "$1"
case "$1" in
  frontend)    start_frontend "$2" ;;
  state-agent) start_state_agent "$2" ;;
  guard)       start_guard ;;
  prefill-a)   slot=$(grove_owner_slot 0 2); phase=prefill ;;
  p2)          slot=2; phase=prefill ;;
  d0)          phase=decode ;;
  *) echo "Unknown N-01 role: $1" >&2; exit 2 ;;
esac

export UCX_NET_DEVICES=all VLLM_HOST_IP="$POD_IP"
export VLLM_NIXL_SIDE_CHANNEL_HOST="$POD_IP" VLLM_NIXL_SIDE_CHANNEL_PORT=5600

if [[ $phase == prefill ]]; then
  gpu_kv_cache_bytes=41G
  export OTEL_SERVICE_NAME="kvcr-$NIGHTLY_CASE-$KVCR_MODE-p$slot"
  transfer=$(kv_transfer_config "$slot" prefill)
  cache_args=(--enable-prefix-caching --kv-transfer-config "$transfer" --kv-events-config "$kv_events_config")
else
  gpu_kv_cache_bytes=192G
  export OTEL_SERVICE_NAME="kvcr-$NIGHTLY_CASE-$KVCR_MODE-d0"
  cache_args=(--no-enable-prefix-caching --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}')
fi

yarn='{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000}}'
exec python3 -m dynamo.vllm \
  --model "$MODEL_DIR" --tokenizer "$MODEL_DIR" \
  --served-model-name Qwen/Qwen3-32B --disaggregation-mode "$phase" \
  --hf-overrides "$yarn" --block-size 64 --tensor-parallel-size 1 --max-model-len 131072 \
  --dtype bfloat16 --kv-cache-dtype auto --max-num-seqs 1024 --max-num-batched-tokens 16384 \
  --scheduling-policy fcfs --stream-interval 1 --kv-cache-memory-bytes "$gpu_kv_cache_bytes" \
  "${cache_args[@]}"
