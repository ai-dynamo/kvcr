<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nightly KVCR tests on GB300

Deploy the case’s DynamoGraphDeployment (DGD). Once its workers and frontend are ready, create the matching AIPerf Job.

| Case | What the replay tests | Serving template | Worker command | Replay template |
|---|---|---|---|---|
| N‑01 · Qwen3‑32B | Cross-host KVCR reuse among 3 prefill workers feeding 1 decode worker | [N‑01 DGD](n01-dgd.yaml) | [launch.sh](n01/launch.sh) | [N‑01 AIPerf Job](aiperf/n01-job.yaml) |
| N‑02 · Nemotron Lightning 30B | Same-host KVCR reuse across 4 single-GPU workers serving a hybrid Mamba model | [N‑02 DGD](n02-dgd.yaml) | [launch.sh](n02/launch.sh) | [N‑02 AIPerf Job](aiperf/n02-job.yaml) |
| N‑03 · Qwen3.5‑397B NVFP4 | Cross-host KVCR reuse with a hybrid GDN model served by 4 two-GPU workers on 2 hosts | [N‑03 DGD](n03-dgd.yaml) | [launch.sh](n03/launch.sh) | [N‑03 AIPerf Job](aiperf/n03-job.yaml) |

Use Jinja `StrictUndefined` with the loader rooted at `tests/e2e/dgd`. The DGD embeds [serving-common.sh](serving-common.sh) and its case’s worker command. The Job embeds [runner.sh](aiperf/runner.sh). [`render.py`](render.py) renders one: `--mode` sets `mode`, and each `--var name=value` sets another input.

| Inputs | Values |
|---|---|
| Both templates | `mode` (`native` or `guard`), `dgd_name` (used for the frontend address), `benchmark_run` (nonempty run ID) |
| DGD only | `dynamo_arm64_image`, `dynamo_runtime_version`, `kvcr_commit` (installed from source) |
| Optional for both | `model_pvc` defaults to `shared-model-cache`. `model_snapshot_root` defaults to `/models/hub`. |

In Native mode the worker owns its secondary cache. In Guard mode a sidecar keeps it across worker restarts within the pod. Read KVCR transfer counts and durations from the cache-owning workers. The Guard sidecar exposes health probes.

Collect the Job log before cleanup. The result files in `/scratch/aiperf` disappear with the pod. After a successful replay, the [OTLP exporter](aiperf/aiperf_otlp_export.py) sends summary metrics tagged with `benchmark.run` and `benchmark.case`, matching the serving tags. Export failures appear in the Job log.

## Reference runs and configuration choices

Both modes use the same budgets. The vLLM CPU cache per cache-owning worker is 4 GiB for N‑01 and N‑02 and 64 GiB for N‑03.

| Case | GPU KV cache per GPU | Basis |
|---|---|---|
| N‑01 | 41 GiB per prefill GPU, 192 GiB on the decode GPU | Prefill uses about 20% of the available memory. The single decoder serves all eight sessions and reached about 179 GiB in the AWS C8 replay. |
| N‑02 | 21 GiB | About 10% of the available memory. |
| N‑03 | 128 GiB on each GPU in a TP2 worker | At C128 on AWS, the Native replay with the larger GPU and CPU caches had 3 request timeouts, down from 43 with the previous budgets. |

For all three cases, we took the 0.5 shared-cache weight from [Dynamo’s example router configuration](https://github.com/ai-dynamo/dynamo/blob/9d6fc17ae46f3fe6178ba3380cf2cb9d01fa63cb/components/src/dynamo/replay/tests/e2e/configs/unified_cli/fixtures/router-policy-kvcr.yaml).

| Case | Published reference | What we carried over | Our nightly choices |
|---|---|---|---|
| N‑01 | [Dynamo H200 recipe](https://github.com/ai-dynamo/dynamo/blob/9d6fc17ae46f3fe6178ba3380cf2cb9d01fa63cb/recipes/qwen3-32b/README.md) with six prefill and two decode workers at TP2. | The 3:1 ratio and [131,072-token YaRN context](https://github.com/ai-dynamo/dynamo/blob/9d6fc17ae46f3fe6178ba3380cf2cb9d01fa63cb/recipes/qwen3-32b/vllm/disagg-kv-router/deploy.yaml#L43-L66). | We pinned [Qwen3‑32B](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) and used TP1, with two prefills on one GB300 host and the third prefill and decoder on the other. We budgeted 2,048 slots (32 GiB) per prefill for one 95th-percentile shared Weka prefix. |
| N‑02 | Dynamo [GB200 MTP](https://github.com/ai-dynamo/dynamo/blob/9d6fc17ae46f3fe6178ba3380cf2cb9d01fa63cb/recipes/nemotron-3.5-lightning/vllm/agg-gb200-mtp-bf16/deploy.yaml) and [B200 KV-router](https://github.com/ai-dynamo/dynamo/blob/9d6fc17ae46f3fe6178ba3380cf2cb9d01fa63cb/recipes/nemotron-3.5-lightning/vllm/agg-b200-dspark-kv-router-bf16/deploy.yaml) recipes. | Nemotron Lightning BF16 with three-token MTP from GB200, four KV-routed TP1 workers from B200. | We combined them on one GB300 host and kept the [checkpoint’s FP32 temporal Mamba state](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/config.json). We chose 512 secondary-cache slots per worker as a starting point and can tune that capacity. |
| N‑03 | [InferenceX GB300 benchmark](https://inferencex.semianalysis.com/api/v1/reproduce?id=438855), one two-GPU worker. | TP2 and FP8 attention KV from InferenceX, three-token MTP from the [B200 model preset](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/recipes/models/Qwen/Qwen3.5-397B-A17B.yaml#L174-L222). | We pinned the [original NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.5-397B-A17B-NVFP4/tree/12b28061efd8145b11226e4fab2528ee4f39ef09) and placed two workers on each of two hosts. Each worker has 1,024 secondary-cache slots (67 GiB). |

**AgentX workload.** We follow the [InferenceX client](https://inferencex.semianalysis.com/api/v1/server-log?id=438855&file=agentic%2Fconc_32%2Fbenchmark.log) for the [June Weka trace](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/tree/8fecd2fc56694469f758f0afbbb6335ad3043740) and the 10-request warm-up per lane. Each replay measures 30 minutes. N‑01 follows the [AgentX tutorial’s C8](https://github.com/ai-dynamo/aiperf/blob/1f5db27cec9871aa95fb894f9c333b4102709753/docs/tutorials/agentx-mvp.md#L19-L33) with a 128,000-token cap. N‑02 uses C72 and N‑03 uses C128, both capped at 256,000 tokens. N‑03 scales the reference’s 32 concurrent sessions per TP2 worker to four workers.
