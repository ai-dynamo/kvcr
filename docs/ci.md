# Two-GPU vLLM CI

`docker-build.yml` publishes the KVCR integration image to ECR and passes its
digest to `vllm-e2e.yml` for GPU testing.

## Coverage

The matrix runs each pinned model in aggregated and disaggregated
topologies, in native and Guard modes.

| Model | Architecture |
| --- | --- |
| `Qwen/Qwen3-0.6B` | Dense attention |
| `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | Hybrid attention/Mamba |
| `Qwen/Qwen3.5-0.8B` | Hybrid attention/GDN |

Pinned model revisions and launch settings are in `tests/e2e/ci_profiles.json`.
TC-01–03 run in all 12 configurations. TC-04 also runs in the six Guard configurations.
Native means KVCR without Guard. Outputs are compared exactly with an independent
KVCR-disabled reference.

| Case | Checks |
| --- | --- |
| TC-01 | Cold output, KVCR commit and warm reuse. The dense aggregated Guard profile also evicts the prefix from GPU and host caches to prove read-back from the KVCR pool. |
| TC-02 | Prefix delivery, misses and release; partial-hit assertions apply when the reference engine supports that reuse. |
| TC-03 | Hinted peer transfer with source/target KVCR telemetry, plus a separate cold request to check hint isolation. |
| TC-04 | Guard takeover after worker death, preserved-prefix transfer, replacement attachment and cache-hit/output checks. |

## Running the same checks on a cluster

Run from the tested checkout inside the CI image with two GPUs visible.
Aggregated workers use one GPU each. In disaggregated profiles, two prefill
workers share GPU 0 and the decoder uses GPU 1. Guard requires Linux 6.5+.

`run_ci_profile.py` reads the selected profile from `ci_profiles.json` and
passes its model, topology, mode, and test cases to `run_e2e.py`, which
launches the workers and runs the tests.

```bash
python3 -u tests/e2e/run_ci_profile.py \
  --profile vllm-mamba-disagg-guard --output-dir artifacts/mamba-disagg-guard
```

Use a fresh output directory for each run. Add `--dry-run` to print the
harness command or `--gpus` to override GPU placement. To reproduce a
specific prompt, pass the tag from `run/result.json` to the printed command
with `--prompt-tag`.

## Results

Failed, blocked or missing cases fail CI. Each `<profile>-<attempt>` artifact
contains `run/result.json`, `run/junit.xml`, `run/provenance.json`, reference and
request/response records, and `run/stack/` launch commands, logs and cleanup
records. The resolved model path and download log are in `run/stack/model-fetch.log`.
