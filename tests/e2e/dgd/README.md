<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nightly KVCR end-to-end tests

Each GB300 case runs the June Weka workload in Native and Guard mode.

| Case | Serving DGD | AIPerf Job |
|---|---|---|
| N‑01 · Qwen3‑32B | [Native](n01-native.yaml) · [Guard](n01-guard.yaml) | [Native](aiperf/n01-native-job.yaml) · [Guard](aiperf/n01-guard-job.yaml) |
| N‑02 · Nemotron Lightning 30B | [Native](n02-native.yaml) · [Guard](n02-guard.yaml) | [Native](aiperf/n02-native-job.yaml) · [Guard](aiperf/n02-guard-job.yaml) |
| N‑03 · Qwen3.5‑397B NVFP4 | [Native](n03-native.yaml) · [Guard](n03-guard.yaml) | [Native](aiperf/n03-native-job.yaml) · [Guard](aiperf/n03-guard-job.yaml) |

## Run order

1. Fill the CI inputs and deploy the selected DGD and the [shared AIPerf runner](aiperf/runner.configmap.yaml).
2. Wait for the DGD to report Ready, then pass the four worker metrics URLs to the matching AIPerf Job.
3. Create the Job. It runs on the frontend’s node, waits for the model, and measures 30 minutes of AgentX replay after warmup.
4. Collect the benchmark results and serving logs before teardown.

[Dynamo CI reference](https://github.com/ai-dynamo/dynamo/blob/ea23e5130c1bfbadec477b99449d0cee5598caa0/.github/workflows/shared-recipe-perf.yml#L195-L229)
