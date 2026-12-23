#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Qwen3.5-397B NVFP4. Each host runs two TP2 workers. The second group starts at slot 2.
prepare_container "$1"
case "$1" in
  frontend)    start_frontend "$2" ;;
  state-agent) start_state_agent "$2" ;;
  guard)       start_guard ;;
  aggregated)  slot=$(grove_owner_slot "$2" "$3") ;;
  *) echo "Unknown N-03 role: $1" >&2; exit 2 ;;
esac

export UCX_NET_DEVICES=all VLLM_HOST_IP="$POD_IP"
export OTEL_SERVICE_NAME="kvcr-$NIGHTLY_CASE-$KVCR_MODE-a$slot"
transfer=$(kv_transfer_config "$slot" agg)

exec python3 -m dynamo.vllm \
  --model "$MODEL_DIR" --tokenizer "$MODEL_DIR" \
  --served-model-name "$MODEL_ID" --disaggregation-mode agg \
  --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 262144 \
  --max-num-seqs 48 --max-num-batched-tokens 16384 \
  --scheduling-policy fcfs --stream-interval 1 --kv-cache-memory-bytes 128G \
  --enable-prefix-caching --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype float32 \
  --async-scheduling --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --kv-cache-dtype fp8_e4m3 --distributed-executor-backend mp --language-model-only --block-size 64 \
  --kv-transfer-config "$transfer" --kv-events-config "$kv_events_config"
