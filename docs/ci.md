# Two-GPU vLLM and SGLang CI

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

## SGLang

> [!NOTE]
> **HiCache blocks the GPU E2E verdict.** A lane whose integration is not in an
> SGLang release yet is advisory: it runs on every PR, but a failure is a
> warning in the run's annotations and summary.

`build-sglang-<lane>` builds the [SGLang quick start](quick-start-sglang.md)
image from the KVCR commit under test, once per lane, with `QS_MODE` set to the
lane. CI therefore tests the stack users run: `Dockerfile.quick-start-sglang`
pins the SGLang image, the SGLang commit of each integration and the Dynamo
revision, and a change to them in a PR is tested by that PR. `sglang-e2e.yml`
runs the image. The harness reads the backend's `KVCR telemetry` lines
(`enable_telemetry`).

Once Dynamo's `sglang-runtime-nightly` image carries an SGLang release with the
integration, the lane moves to it, as the vLLM lane uses Dynamo's vLLM image.

The rows in `tests/e2e/ci_profiles_sglang.json` reuse the pinned checkpoints from
`ci_profiles.json`:

| Integration | KVCR path | Rows when enabled |
| --- | --- | --- |
| `hicache` | HiCache storage backend: GPU -> host staging -> KVCR DRAM in the worker | dense, agg |

### Lane settings

- **Every PR:** `"enabled"` per integration in `tests/e2e/ci_profiles_sglang.json`
  (on). `"blocking": true` makes a failure fail the GPU E2E verdict (HiCache);
  it stays `false` until the integration is in an SGLang release.
- **One run:** dispatch the Docker Build workflow with the `sglang` input
  (`hicache`).
- **More rows:** list more `models` (`mamba`, `gdn`; their launch settings are
  already in the catalog) or `topologies` for the integration. Add a topology to
  `topologies` first (GPU mapping); the harness runs SGLang aggregated only today.
  Hybrid rows are `gating: false` and need the hybrid support in SGLang first.

KVCR runs inside each SGLang worker, so there is no Guard mode and only TC-01–03
run, aggregated on GPUs `0,1`. Hybrid rows use the Triton attention backend and
the seeded TC-02 prompt layout.

### When the integration merges upstream

1. Move the quick start's pins for the integration to upstream: an SGLang
   release, or Dynamo's SGLang image, that carries it.
2. Run the lane once by dispatching the Docker Build workflow with `sglang=hicache`;
   revalidate dense TC-01-03 and read the KVCR reuse evidence in the artifacts.
3. Set `"blocking": true` for the integration, then add rows (hybrids, disagg) as
   SGLang supports them.

```bash
python3 -u tests/e2e/run_ci_profile.py \
  --profile sglang-hicache-dense-agg --output-dir artifacts/sglang-hicache-dense-agg
```

## Results

Failed, blocked or missing cases fail CI. Each `<profile>-<attempt>` artifact
contains `run/result.json`, `run/junit.xml`, `run/provenance.json`, reference and
request/response records, and `run/stack/` launch commands, logs and cleanup
records. The resolved model path and download log are in `run/stack/model-fetch.log`.

For room questions, see `reference.output_checks` and each case's
`measurements.output_checks` in `run/result.json` for the room and token matches.
