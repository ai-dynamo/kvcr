# Two-GPU vLLM CI

`docker-build.yml` builds the integration image (`Dockerfile.ci`: the selected vLLM
image plus Dynamo wheels and KVCR from the tested commit), publishes it to ECR and
calls `vllm-e2e.yml` with the image pinned by digest. That workflow runs three jobs on
the two-GPU runner:

| Job | What it verifies |
| --- | --- |
| `peer-transfer` | `tests/e2e/run_vllm_kvcr.py`: data-parallel 2, seed rank 0, retrieve on rank 1; positive cached tokens and successful transfer / `remote_deliver` telemetry |
| `phase1` | `tests/e2e/run_phase1.py --mode guard --cases TC-01,TC-02,TC-03,TC-04`: KVCR-disabled reference engine, then Guard-mode TC-01 (store/commit/reuse), TC-02 (local DRAM flow incl. partial prefix), TC-03 (hinted peer transfer), TC-04 (Guard takeover and replacement) with token comparison and telemetry reconciliation on every request |
| `phase1-2p1d` | `run_phase1.py --topology disagg --gpus 0,0,1 --gpu-memory-utilization 0.35 --cases TC-01,TC-02,TC-03,TC-04`: 2P+1D on two GPUs, prefill workers share GPU 0, decode on GPU 1, `kvcr-service` sidecars as background processes of the step; functional verdicts only, latencies are not comparable with a dedicated-GPU layout |

Guard mode needs a runner kernel of 6.5 or newer (`SO_PEERPIDFD`); otherwise the
harness reports BLOCKED and the job fails. The harness has only TC-01 to TC-04.
TC-05 (performance arms) and TC-06 (Guard recovery timing) are not in it yet.

## Running the same checks on a cluster

Inside any image that has KVCR, vLLM, Dynamo and NIXL installed, with two visible
GPUs:

```bash
python3 tests/e2e/run_phase1.py --output-dir artifacts/phase1/run --mode guard \
  --batch-invariant --max-model-len 4096 --cpu-bytes-to-use 1000000000 \
  --worker-arg=--num-gpu-blocks-override=128 --tc01-evict-filler 10 \
  --cases TC-01,TC-02,TC-03,TC-04
```

`.ci/docker/run_phase1.sh` wraps the same run in a container with the
shared-memory and GPU settings the harness needs. It does not add the flags
above, so pass each one with `--harness-arg`:

```bash
.ci/docker/run_phase1.sh --gpus 0,1 --image <ref> \
  --harness-arg=--batch-invariant --harness-arg=--max-model-len=4096 \
  --harness-arg=--cpu-bytes-to-use=1000000000 \
  --harness-arg=--worker-arg=--num-gpu-blocks-override=128 \
  --harness-arg=--tc01-evict-filler=10
```

`.ci/k8s/phase1-pod.py` renders the same run as Kubernetes objects. It adds
`--batch-invariant` and takes the other flags with `--harness-arg` in the same way.

## Evidence

`artifacts/phase1/run/` holds `result.json` (per-case checks, measurements,
limitations), `junit.xml`, `provenance.json` (package versions, harness digest,
image source revisions when present), `reference/` and `requests/` (every
request and response), and `stack/` (launch commands and logs of the frontend,
workers, `kvcr_service` instances and the state agent). A failed check names the
request stage and the metric values it compared; the matching request/response
files and worker logs are in the same tree.
