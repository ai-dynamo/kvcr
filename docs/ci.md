# Two-GPU vLLM and SGLang CI

`docker-build.yml` calls `vllm-build.yml`, which builds `Dockerfile.ci` from the
selected vLLM image, installs Dynamo and KVCR from the tested commit and
publishes to ECR, then passes the image by digest to `vllm-e2e.yml`. Manual builds can select the base image, Dynamo
version and KVCR ref. A newer run on the same branch cancels the older run.

## Coverage

Each model runs aggregated and disaggregated, in native and Guard modes:

| Model | Architecture |
| --- | --- |
| `Qwen/Qwen3-0.6B` | Dense attention |
| `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | Hybrid attention/Mamba |
| `Qwen/Qwen3.5-0.8B` | Hybrid attention/GDN |

Pinned model revisions and launch settings are in `tests/e2e/ci_profiles.json`.
TC-01–03 run in all 12 configurations; TC-04 runs in the six Guard configurations.
Native means KVCR without Guard. Outputs are compared exactly with an independent
KVCR-disabled reference.

| Case | Checks |
| --- | --- |
| TC-01 | Cold output, KVCR commit and warm reuse. |
| TC-02 | Prefix delivery, misses and release; partial-hit assertions apply when the reference engine supports that reuse. |
| TC-03 | Hinted peer transfer with source/target KVCR telemetry, plus a separate cold request to check hint isolation. |
| TC-04 | Guard takeover after worker death, preserved-prefix transfer, replacement attachment and cache-hit/output checks. |

## Execution

Each job owns two GPUs, with TP=1/DP=1 per worker. Aggregated workers use GPUs
`0,1`; disaggregated uses two prefill workers on GPU `0` and a decoder on GPU `1`.
Jobs run independently: a failure does not cancel the other configurations.
Available runner capacity determines parallelism. Guard requires Linux 6.5+.

The profile runner prefetches the pinned model into the standard Hugging Face
cache before starting workers. CI uses `/scratch/huggingface`. The harness
manages its workers, services and temporary directories.

## Running the same checks on a cluster

To reproduce the Mamba disaggregated Guard job, run this from the tested checkout
inside the CI image with two GPUs visible.

```bash
python3 -u tests/e2e/run_ci_profile.py \
  --profile vllm-mamba-disagg-guard --output-dir artifacts/mamba-disagg-guard
```

Add `--dry-run` to print the command without running tests, or `--gpus` to override
local placement. Use a fresh output directory for each run. Add model settings in
`ci_profiles.json`; test assertions live in
[`kvcr_e2e/cases.py`](../tests/e2e/kvcr_e2e/cases.py).

For manual harness runs, use the [Docker wrapper](../scripts/docker/run_e2e.sh),
[Kubernetes pod generator](../scripts/k8s/e2e-pod.py), or
[Slurm submission script](../scripts/dlcluster/submit.sh).

## SGLang

> [!NOTE]
> **SGLang lanes are advisory.** KVCR's SGLang integrations are not merged into
> SGLang yet (HiCache: sgl-project/sglang#45647, linker: #45650), so the lanes
> test the pinned PR commits on every PR but do not block the GPU E2E verdict: a
> failure is a warning in the run's annotations and summary.

`build-sglang-<lane>` builds `Dockerfile.ci-sglang`, the counterpart of the vLLM
image, once per lane: the pinned SGLang image
(`lmsysorg/sglang:v0.5.21-cu130-runtime`), the commit of the lane's SGLang PR,
the Dynamo wheel and the KVCR commit under test. The pins are `PR_SGLANG_*` in
`sglang-build.yml`, the commits the v0.2.0 SGLang quick start uses. Its
`PR_DYNAMO_VERSION` is newer than the vLLM lane's, since the SGLang E2E needs
Dynamo's `kvcr` router policy. `sglang-e2e.yml` runs the image, and the
pins are recorded in `/opt/kvcr-build-metadata.json`.

The rows in `tests/e2e/ci_profiles_sglang.json` reuse the pinned checkpoints from
`ci_profiles.json`:

| Integration | KVCR path | Rows when enabled |
| --- | --- | --- |
| `hicache` | HiCache storage backend: GPU -> host staging -> KVCR DRAM in the worker | dense, agg |
| `linker` | Direct linker: GPU KV pages to and from KVCR DRAM in the worker, layer by layer (TP1, dense only) | dense, agg |

### Lane settings

- **Every PR:** `"enabled"` per integration in `tests/e2e/ci_profiles_sglang.json`
  (on). `"blocking": true` makes a failure fail the GPU E2E verdict; it stays
  `false` until the integration is merged upstream.
- **One run:** dispatch the Docker Build workflow with the `sglang` input
  (`hicache`, `linker` or `both`), and `sglang_image` to test another SGLang image.
- **More rows:** list more `models` (`mamba`, `gdn`; their launch settings are
  already in the catalog) or `topologies` for the integration. Add a topology to
  `topologies` first (GPU mapping); the harness runs SGLang aggregated only today.
  Hybrid rows are `gating: false` and need the hybrid support in SGLang first.

The linker's `KVCR telemetry` lines count `source_write` and delivery blocks per
(page, KV layer); the harness divides them by the pinned checkpoint's KV-cache
layer count (all layers for dense, `full_attention` layers for Qwen3.5, `*`
layers for Nemotron-H) and keeps the raw value as `_per_layer:<metric>`.
`local_fill` is counted per page.

KVCR runs inside each SGLang worker, so there is no Guard mode and only TC-01–03
run, aggregated on GPUs `0,1`. Hybrid rows use the Triton attention backend and
the seeded TC-02 prompt layout.

### When the integration merges upstream

1. Move the lane's pins to upstream: `PR_SGLANG_IMAGE` to an SGLang release that
   carries the integration and the lane's commit to the merged one, or drop the
   SGLang install once the release has it, as for vLLM. The build is then
   shorter, and the lanes can share one image.
2. Run the lane once by dispatching the Docker Build workflow with the `sglang`
   input; revalidate dense TC-01-03 and read the KVCR reuse evidence in the artifacts.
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
records. Model download output is in `prefetch.log`.
