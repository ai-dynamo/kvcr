<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nightly KVCR tests on GB300

Each case has two templates. The DynamoGraphDeployment (DGD) starts the model and its workers. Once serving is ready, the AIPerf Job sends the June Weka AgentX workload to the Dynamo frontend.

| Case | What the replay tests | Serving template | Worker command | Replay template |
|---|---|---|---|---|
| N‑01 · Qwen3‑32B | Cross-host KVCR reuse among 3 prefill workers feeding 1 decode worker | [N‑01 DGD](n01-dgd.yaml) | [launch.sh](n01/launch.sh) | [N‑01 AIPerf Job](aiperf/n01-job.yaml) |
| N‑02 · Nemotron Lightning 30B | Same-host KVCR reuse across 4 single-GPU workers serving a hybrid Mamba model | [N‑02 DGD](n02-dgd.yaml) | [launch.sh](n02/launch.sh) | [N‑02 AIPerf Job](aiperf/n02-job.yaml) |
| N‑03 · Qwen3.5‑397B NVFP4 | Cross-host KVCR reuse with a hybrid GDN model served by 4 two-GPU workers on 2 hosts | [N‑03 DGD](n03-dgd.yaml) | [launch.sh](n03/launch.sh) | [N‑03 AIPerf Job](aiperf/n03-job.yaml) |

Render both templates with Jinja’s `StrictUndefined`. [`render.py`](render.py) renders one: `--mode` sets `mode`, and each `--var name=value` sets another input. Both take `mode` (`native` or `guard`), `dgd_name` (also used to reach the frontend), and `benchmark_run` (a nonempty run ID). The DGD also takes `dynamo_arm64_image`, `dynamo_runtime_version`, and `kvcr_commit`. Serving pods install that KVCR commit from its GitHub source archive. In **Native**, each cache-owning worker manages its secondary KV cache. In **Guard**, a sidecar owns the cache so it can survive a worker restart within the same pod.

The DGD sets `ad.datadoghq.com/tags` so Datadog can tag GPU and container metrics with `benchmark.run` and `benchmark.case`. The AIPerf Job writes its files to `/scratch/aiperf` on a pod-local `emptyDir`. CI can collect the pod log before cleanup. After a successful replay, the runner uses the [OTLP export script](aiperf/aiperf_otlp_export.py) to send summary metrics with the same tags. An export failure is recorded in the log. Deleting the pod removes the result files.

Each case’s `launch.sh` contains the vLLM worker command for both modes. The launcher sets vLLM’s per-GPU KV cache budget. The DGD sets the host cache budgets and pod placement. Set the Jinja loader root to `tests/e2e/dgd`. Rendering embeds the [shared serving functions](serving-common.sh) and the selected case’s launcher into the serving containers. The AIPerf Jobs embed [runner.sh](aiperf/runner.sh).

In Guard mode, look for KVCR transfer counts (blocks and bytes) and operation durations on the vLLM workers that own cache slots. These are the prefill workers in N‑01 and all four workers in N‑02 and N‑03. The standalone Guard sidecar exposes `/live` and `/ready` health probes only. Dynamo's metrics exporter uses the configured one-second interval as its RPC timeout in the runtime tested on AWS.

The model PVC defaults to `shared-model-cache` and the snapshot root to `/models/hub`. Both templates accept overrides through `model_pvc` and `model_snapshot_root`.

## Reference runs and configuration choices

Native and Guard use the same cache budgets. Each cache-owning worker gets 4 GiB of vLLM primary CPU cache in N‑01 and N‑02, and 10 GiB in N‑03. The launchers set fixed GPU KV cache sizes based on the memory vLLM estimated was available after loading the model and accounting for runtime overhead on AWS GB300.

| Case | GPU KV cache per GPU | Basis |
|---|---|---|
| N‑01 | 41 GiB per prefill GPU, 192 GiB on the decode GPU | Prefill uses about 20% of the available memory. The single decoder serves all eight sessions and reached about 179 GiB in the AWS C8 replay. |
| N‑02 | 21 GiB | About 10% of the available memory. |
| N‑03 | 44 GiB on each GPU in a TP2 worker | About 30% of the available memory per GPU. |

For all three cases, we took the 0.5 shared-cache weight from [Dynamo’s example router configuration](https://github.com/ai-dynamo/dynamo/blob/9d6fc17ae46f3fe6178ba3380cf2cb9d01fa63cb/components/src/dynamo/replay/tests/e2e/configs/unified_cli/fixtures/router-policy-kvcr.yaml). We found no benchmark comparing routing weights.

| Case | Published reference | What we carried over | Our nightly choices |
|---|---|---|---|
| N‑01 | [Dynamo H200 recipe](https://github.com/ai-dynamo/dynamo/blob/9d6fc17ae46f3fe6178ba3380cf2cb9d01fa63cb/recipes/qwen3-32b/README.md) with six prefill and two decode workers at TP2. | The 3:1 ratio and [131,072-token YaRN context](https://github.com/ai-dynamo/dynamo/blob/9d6fc17ae46f3fe6178ba3380cf2cb9d01fa63cb/recipes/qwen3-32b/vllm/disagg-kv-router/deploy.yaml#L43-L66). | We pinned [Qwen3‑32B](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) and used TP1, with two prefills on one GB300 host and the third prefill and decoder on the other. We budgeted 2,048 slots (32 GiB) per prefill for one 95th-percentile shared Weka prefix. |
| N‑02 | Dynamo [GB200 MTP](https://github.com/ai-dynamo/dynamo/blob/9d6fc17ae46f3fe6178ba3380cf2cb9d01fa63cb/recipes/nemotron-3.5-lightning/vllm/agg-gb200-mtp-bf16/deploy.yaml) and [B200 KV-router](https://github.com/ai-dynamo/dynamo/blob/9d6fc17ae46f3fe6178ba3380cf2cb9d01fa63cb/recipes/nemotron-3.5-lightning/vllm/agg-b200-dspark-kv-router-bf16/deploy.yaml) recipes. | Nemotron Lightning BF16 with three-token MTP from GB200, four KV-routed TP1 workers from B200. | We combined them on one GB300 host and kept the [checkpoint’s FP32 temporal Mamba state](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/config.json). We chose 512 secondary-cache slots per worker as a starting point and can tune that capacity. |
| N‑03 | [InferenceX GB300 benchmark](https://inferencex.semianalysis.com/api/v1/reproduce?id=438855), one two-GPU worker. | TP2 and FP8 attention KV from InferenceX, three-token MTP from the [B200 model preset](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/recipes/models/Qwen/Qwen3.5-397B-A17B.yaml#L174-L222). | We pinned the [original NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.5-397B-A17B-NVFP4/tree/12b28061efd8145b11226e4fab2528ee4f39ef09) and placed two workers on each of two hosts. Each worker has 512 secondary-cache slots (33.5 GiB). |

**AIPerf workload.** Our AgentX replay follows the [InferenceX client](https://inferencex.semianalysis.com/api/v1/server-log?id=438855&file=agentic%2Fconc_32%2Fbenchmark.log) in using the [June Weka trace](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/tree/8fecd2fc56694469f758f0afbbb6335ad3043740) and 10 warm-up requests per lane. N‑01 uses [the tutorial’s 8 concurrent sessions](https://github.com/ai-dynamo/aiperf/blob/1f5db27cec9871aa95fb894f9c333b4102709753/docs/tutorials/agentx-mvp.md#L19-L33) and a 128,000-token trace cap for one decoder. N‑02 uses 72 concurrent sessions and N‑03 uses 128, each across four workers with a 256,000-token cap. N‑03 scales the InferenceX concurrency of 32 on one TP2 worker to four TP2 workers. We chose a 30-minute measurement window after warm-up.
