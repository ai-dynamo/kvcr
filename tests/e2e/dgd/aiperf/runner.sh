#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
# Keep the Hugging Face cache and AIPerf’s results in this Job’s scratch emptyDir.
export HF_HOME=/scratch/hf HF_HUB_DISABLE_XET=1 AIPERF_DATASET_MMAP_CACHE_ENABLED=false
export HF_DATASETS_CACHE="$HF_HOME/datasets"
results=/scratch/aiperf

# Check the frontend model and tokenizer after DGD readiness.
python=/opt/aiperf/venv/bin/python
"$python" - <<'PYTHON'
import json
import os
from pathlib import Path
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

if not (Path(os.environ["MODEL_DIR"]) / "tokenizer.json").is_file():
    raise SystemExit("Missing tokenizer in pinned model snapshot")

target = os.environ["MODEL_ID"]
endpoint = os.environ["FRONTEND_URL"] + "/v1/models"
deadline = monotonic() + 120
print(f"Waiting for {target} at {endpoint}", flush=True)
while True:
    try:
        with urlopen(endpoint, timeout=10) as response:
            if any(model["id"] == target for model in json.load(response)["data"]):
                break
        reason = "model is not listed"
    except (URLError, TimeoutError) as error:
        reason = str(error)
    if monotonic() >= deadline:
        raise SystemExit(f"Model readiness timed out at {endpoint}: {reason}")
    sleep(5)

print("Verified frontend model and tokenizer", flush=True)
PYTHON

# Prepare the pinned Weka trace once in this Job's fresh cache.
"$python" - <<'PYTHON'
import hashlib
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

repo = "semianalysisai/cc-traces-weka-062126-256k"
revision = "8fecd2fc56694469f758f0afbbb6335ad3043740"
trace = Path(hf_hub_download(repo, "traces.jsonl", repo_type="dataset", revision=revision))
with trace.open("rb") as file:
    digest = hashlib.file_digest(file, "sha256").hexdigest()
if digest != "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef":
    raise SystemExit("The Weka trace failed checksum verification")
dataset = load_dataset(repo, split="train", revision=revision, trust_remote_code=False)
if len(dataset) != 393:
    raise SystemExit(f"Unexpected dataset row count: {len(dataset)}")
print(f"Pinned June Weka cache prepared: {revision} {digest}, fingerprint {dataset._fingerprint}", flush=True)
PYTHON
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# Warm up, then issue measured AgentX traffic for 30 minutes.
/opt/aiperf/venv/bin/aiperf profile --scenario agentx \
  --url "$FRONTEND_URL" --model "$MODEL_ID" --tokenizer "$MODEL_DIR" \
  --public-dataset semianalysis_cc_traces_weka_062126_256k \
  --concurrency "$CONCURRENCY" --max-context-length "$TRACE_CAP" \
  --random-seed 42 --benchmark-duration 1800 --benchmark-grace-period 30 \
  --warmup-requests-per-lane 10 --agentic-warmup-grace-period 900 \
  --request-timeout-seconds 300 --no-server-metrics \
  --export-level records --slice-duration 60 \
  --output-artifact-dir "$results"

# Send the results over OTLP. The AIPerf image has no OpenTelemetry exporter and its venv has
# no pip, so the exporter gets a venv of its own.
otlp=/scratch/otlp
if ! { "$python" -m venv "$otlp" &&
  "$otlp/bin/pip" install --isolated --quiet --disable-pip-version-check --no-cache-dir \
    --index-url https://pypi.org/simple --only-binary=:all: \
    opentelemetry-sdk==1.46.1 opentelemetry-exporter-otlp-proto-grpc==1.46.1 &&
  "$otlp/bin/python" - "$results" --run "$BENCHMARK_RUN" --case "$BENCHMARK_CASE" <<'PYTHON'
{% include 'aiperf/aiperf_otlp_export.py' %}
PYTHON
}; then
  echo "Sending the AIPerf results over OTLP failed" >&2
fi
