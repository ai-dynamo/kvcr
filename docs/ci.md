# Two-GPU vLLM CI

`docker-build.yml` publishes the KVCR integration image to ECR and passes its
digest to `vllm-e2e.yml` for GPU testing.

## Coverage

The matrix runs each pinned model in aggregated and disaggregated
topologies, with and without Guard (`guard` and `nonguard`).

| Model | Architecture |
| --- | --- |
| `Qwen/Qwen3-0.6B` | Dense attention |
| `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | Hybrid attention/Mamba |
| `Qwen/Qwen3.5-0.8B` | Hybrid attention/GDN |

Pinned model revisions and base launch settings are in `tests/e2e/ci_profiles.json`.
TC-01–03 run in all 12 configurations. TC-04 also runs in the six Guard configurations.
Each profile uses a random run tag to derive the expected rooms.
The TC-02 full and partial prompts share a room.
Dense requires exact output token IDs. GDN and Mamba require
the expected room to appear once as a separate number, with no other numbers
in the answer. A final period is allowed. The TC-02 prefix seed has no
question and keeps the exact-token check for every model.

| Case | Checks |
| --- | --- |
| TC-01 | Cold output, KVCR commit and warm reuse. Aggregated Guard profiles also evict the prefix and check same-worker read-back from the KVCR pool, including hybrid state pages. |
| TC-02 | Prefix delivery, misses and release. On seeded hybrids the first partial hit must match the bare engine’s cached-token count. Positive transfers are checked against page and byte counters. |
| TC-03 | Hinted peer transfer with source/target KVCR telemetry, plus a separate cold request to check hint isolation. |
| TC-04 | Guard takeover after worker death, preserved-prefix transfer, replacement attachment and cache-hit/output checks. |

## Running the same checks on a cluster

Run from the tested checkout inside the CI image with two GPUs visible.
Aggregated workers use one GPU each. In disaggregated profiles, two prefill
workers share GPU 0 and the decoder uses GPU 1. Guard requires Linux 6.5+.

`run_ci_profile.py` reads the launch configuration from `ci_profiles.json`,
selects the test cases and flags, and calls `run_e2e.py` to run them.

```bash
python3 -u tests/e2e/run_ci_profile.py \
  --profile vllm-mamba-disagg-guard --output-dir artifacts/mamba-disagg-guard
```

Use a fresh output directory for each run. Add `--dry-run` to print the
harness command or `--gpus` to override GPU placement. To reproduce a
specific run's prompts, generate the command for the same profile and append
`--prompt-tag` with the `prompt_tag` value from `run/result.json`.
For direct hybrid runs with `run_e2e.py`, set `--ssm-groups` to the model's
group count to grade room questions by the expected room number.

## Results

Failed, blocked or missing cases fail CI. Each `<profile>-<attempt>` artifact
contains `run/result.json`, `run/junit.xml`, `run/provenance.json`, reference and
request/response records, and `run/stack/` launch commands, logs and cleanup
records. The resolved model path and download log are in `run/stack/model-fetch.log`.

For room questions, see `reference.output_checks` and each case's
`measurements.output_checks` in `run/result.json` for the room and token matches.
