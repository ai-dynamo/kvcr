#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Nemotron Lightning BF16. Four single-GPU workers share one host.
prepare_container "$1"
case "$1" in
  frontend)    start_frontend "$2" ;;
  state-agent) start_state_agent "$2" ;;
  guard)       start_guard ;;
  aggregated)  slot=$(grove_owner_slot "$2" "$3") ;;
  *) echo "Unknown N-02 role: $1" >&2; exit 2 ;;
esac

export UCX_NET_DEVICES=all VLLM_HOST_IP="$POD_IP"
export OTEL_SERVICE_NAME="kvcr-$NIGHTLY_CASE-$KVCR_MODE-a$slot"
transfer=$(kv_transfer_config "$slot" agg)

exec python3 -m dynamo.vllm \
  --model "$MODEL_DIR" --tokenizer "$MODEL_DIR" \
  --served-model-name "$MODEL_ID" --disaggregation-mode agg \
  --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 262144 \
  --max-num-seqs 512 --max-num-batched-tokens 10240 \
  --scheduling-policy fcfs --stream-interval 1 --kv-cache-memory-bytes 21G \
  --enable-prefix-caching --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype float32 \
  --async-scheduling --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-cache-dtype auto \
  --kv-transfer-config "$transfer" --kv-events-config "$kv_events_config"
