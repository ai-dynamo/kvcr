<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KVCR Quick Start with SGLang

Build and run [Dynamo](https://github.com/ai-dynamo/dynamo), SGLang and KV Cache Runner (KVCR) without editing their serving code. Two SGLang workers each keep KV pages in a KVCR DRAM pool and publish which pages they hold. A Dynamo state agent indexes those KVCR-owned pages, so the Dynamo KV router can tell a worker which peer to fetch a cached prefix from (a source hint). In the check at the end, worker 0 computes a prompt and worker 1 serves the same prompt from worker 0's KVCR DRAM instead of recomputing it.

This guide covers two SGLang integrations, selected with `QS_MODE`:

- `hicache`: SGLang stages KV through HiCache host memory; KVCR stores it in a separate DRAM pool. Two of the three SGLang PRs for this path are merged upstream: [#51088](https://github.com/sgl-project/sglang/pull/51088) forwards request KV hints to storage backends and [#51381](https://github.com/sgl-project/sglang/pull/51381) adds the KVCR storage backend. The remaining one, [#52402](https://github.com/sgl-project/sglang/pull/52402), publishes which pages KVCR holds so the router can send hints. This mode builds commit `2c924b5` (the #52402 head as of 2026-12-02) over the dated `lmsysorg/sglang` nightly image whose dependency pins match it, with Dynamo `main` at `a720f81`.
- `linker` (experimental): SGLang's external cache linker hands GPU KV pages to KVCR, which keeps them in DRAM and delivers them layer by layer into another worker's device pools. There is no HiCache host tier. Upstream review is in [SGLang #54916](https://github.com/sgl-project/sglang/pull/54916). Until #54916 also publishes which pages KVCR holds, this mode builds commit `002d6d8` of the earlier, closed draft [#45650](https://github.com/sgl-project/sglang/pull/45650) from the PR author's fork, with Dynamo `fe81cfd`.

> [!IMPORTANT]
> Both modes are previews built from pinned source revisions, including open SGLang PRs. The linker supports TP1 workers for now and is tested with the dense Qwen3-32B BF16 model; TP>1, hybrid pools and other models are not validated yet.

For vLLM, use the [vLLM quick start](quick-start-vllm.md). For implementation and API development, use the [developer guide](dev-guide.md).

## Prerequisites

- A Linux x86-64 host with two available NVIDIA Hopper or Blackwell GPUs (tested on H20 and B200). `linker` loads Qwen3-32B BF16 (about 65 GB of weights) on each GPU, so it needs more than 80 GB per GPU.
- An NVIDIA R580 or newer driver with CUDA 13.0 support (tested with 580.95.05 and 580.126.20; `hicache` also with 615.71.09).
- Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), Git, and public access to Docker Hub, GitHub, PyPI, `pypi.nvidia.com`, `flashinfer.ai`, crates.io and Hugging Face. These public indexes need no login.
- Allow 32 GiB host RAM and 150 GiB disk for `hicache`, or 128 GiB and 250 GiB for `linker`.

This example uses two independent TP1 workers on one host, `trtllm_mha`, 64-token pages, and the Python radix tree. `hicache` runs Qwen3-0.6B BF16 with 2 GiB of HiCache staging and a separate 1 GiB KVCR DRAM pool per worker. `linker` runs Qwen3-32B BF16 with a 4 GiB KVCR DRAM pool per worker. The same-host transport is UCX TCP/shared memory with CUDA-copy support, not an RDMA performance test.

## 1. Build the integration image

Clone the repository and build the SGLang image from [Dockerfile.quick-start-sglang](../Dockerfile.quick-start-sglang):

```bash
set -euo pipefail
export QS_MODE=hicache                # or linker
git clone https://github.com/ai-dynamo/kvcr.git kvcr-sgl-quick-start
cd kvcr-sgl-quick-start
git rev-parse HEAD
export QS_TAG="kvcr-sgl-quick-start:$QS_MODE-$(date -u +%Y%m%dT%H%M%SZ)-$$"
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 --progress=plain \
  --file Dockerfile.quick-start-sglang --build-arg QS_MODE="$QS_MODE" --tag "$QS_TAG" .
export QS_IMAGE_ID="$(docker image inspect "$QS_TAG" --format '{{.Id}}')"
```

The Dockerfile pins the SGLang base image, SGLang source and Dynamo revision for each mode; mismatched SGLang and KVCR revisions silently drop peer hints. KVCR is installed from the local checkout used as the build context (`.`), including any local changes; record the printed commit when reporting problems. The build pulls a base image of about 15 GB and compiles Dynamo's Rust bindings, so expect 20-40 minutes. It ends with an import/version check that fails the build on a mismatch; a good build prints `SGLang hicache import/version checks passed; GPU verification still required` (or `linker`). The `hicache` base is a dated SGLang nightly image; if it can no longer be pulled, use a newer guide revision.

## 2. Start the container

Select two available GPUs; this example uses `0,1`. No host ports are published.

```bash
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv
case "$QS_MODE" in
  hicache) export QS_MODEL=Qwen/Qwen3-0.6B QS_MODEL_REV=c1899de289a04d12100db370d81485cdf75e47ca ;;
  linker) export QS_MODEL=Qwen/Qwen3-32B QS_MODEL_REV=9216db5781bf21249d130ec9da846c4624c16137 ;;
esac
export QS_NAME="kvcr-sgl-$QS_MODE-$(date -u +%Y%m%dT%H%M%SZ)-$$"
docker volume create "$QS_NAME-models"
export QS_CID="$(docker run --detach --init --name "$QS_NAME" \
  --gpus '"device=0,1"' --shm-size 8g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --env QS_MODE="$QS_MODE" --env MODEL="$QS_MODEL" --env MODEL_PATH=/model \
  --volume "$QS_NAME-models:/model" \
  "$QS_IMAGE_ID" sleep infinity)"
docker exec "$QS_CID" python3 -c \
  "from huggingface_hub import snapshot_download; snapshot_download('$QS_MODEL', revision='$QS_MODEL_REV', local_dir='/model')"
printf 'Container: %s\n' "$QS_CID"
```

Pick two GPUs with no running processes and put their indices in `--gpus '"device=A,B"'`; inside the container they are always `0` and `1`. Open separate terminals with `docker exec -it <container-id> bash`, using the printed ID: one for the state agent, one for the router, one per worker, and one for requests. All inherit the same private discovery directory and TCP/ZMQ settings. The public model needs no HF token, so Hugging Face's unauthenticated-request warning is expected. Commands in Steps 3-6 run inside the container.

## 3. Start the KV state agent

```bash
set -o pipefail
env -u NATS_SERVER DYN_NAMESPACE=kvcrqs DYN_SYSTEM_PORT=24004 \
  python3 -m dynamo.kv_state_agent --max-slots 4 \
  2>&1 | tee /tmp/state-agent.log
```

Keep this process running. It is ready when it logs `KV state-agent host started with max_slots=4`. NATS is unset because this example uses file discovery and ZMQ events.

## 4. Start the Dynamo KV router

```bash
set -o pipefail
env -u NATS_SERVER DYN_SYSTEM_PORT=24003 python3 -m dynamo.frontend \
  --http-host 127.0.0.1 --http-port 24000 --namespace kvcrqs \
  --router-mode kv --router-policy-config /opt/sglang-router-policy.yaml \
  2>&1 | tee /tmp/frontend.log
```

The KV router supplies source hints; a round-robin router does not demonstrate router-guided peer reuse. The Dockerfile writes the router policy for each mode: `hicache` selects Dynamo's `kvcr` policy, which sends KVCR fetch hints, and `linker` uses the two-tier cost policy of its Dynamo revision. The router is ready when it logs `HTTP server listening`. On multi-socket hosts it also prints a NUMA CPU-affinity warning, which does not affect this functional check.

## 5. Start two workers

Run this block in **each** worker terminal, setting `RANK=0` in the first and `RANK=1` in the second. Keep both running throughout verification.

```bash
set -euo pipefail
export RANK=0                         # Use 1 in the second terminal.
export PROMETHEUS_MULTIPROC_DIR="/tmp/sgl-metrics-$RANK"
rm -rf "$PROMETHEUS_MULTIPROC_DIR" && mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
KVCR_CONFIG="$(python3 - <<'PY'
import ipaddress, json, os, socket
rank = int(os.environ['RANK'])
host = os.environ.get('KVCR_ADVERTISE_HOST') or socket.gethostbyname(socket.gethostname())
assert not ipaddress.ip_address(host).is_loopback, 'Set KVCR_ADVERTISE_HOST to a reachable container address'
config = {
    'publish_inventory': True, 'startup_timeout_seconds': 300,
    'operation_timeout_ms': 20000, 'abandon_timeout_ms': 60000,
}
if os.environ['QS_MODE'] == 'hicache':
    config.update({
        'control_advertise_host': host,
        'control_port': 24100 + rank * 32, 'nixl_listen_port': 24200 + rank * 32,
        'local_dram_bytes': 1 << 30,
        'enable_remote_hint': True, 'hicache_storage_pass_prefix_keys': True,
    })
else:
    config.update({
        'kvcr_service_socket_path': None, 'dram_size_gb': 4, 'advertise_host': host,
        'control_port': 24100 + rank * 32, 'nixl_port': 24200 + rank * 32,
        'enable_telemetry': True,
    })
print(json.dumps(config))
PY
)"
if [ "$QS_MODE" = hicache ]; then
  MODE_ARGS=(--mem-fraction-static 0.5 --enable-hierarchical-cache --hicache-size 2
    --hicache-mem-layout page_first --hicache-write-policy write_through
    --hicache-storage-backend kvcr --hicache-storage-prefetch-policy wait_complete
    --disable-decode-cuda-graph --disable-prefill-cuda-graph)
else
  MODE_ARGS=(--mem-fraction-static 0.8 --kv-cache-dtype bfloat16
    --enable-unified-cache-external-linker --unified-cache-external-linker-backend kvcr
    --disable-cuda-graph --disable-piecewise-cuda-graph)
fi
env -u NATS_SERVER CUDA_VISIBLE_DEVICES="$RANK" DYN_SYSTEM_PORT="$((24001 + RANK))" \
  DYN_TCP_RPC_PORT="$((24030 + RANK))" \
  python3 -m dynamo.sglang --endpoint dyn://kvcrqs.backend.generate \
  --model-path "$MODEL_PATH" --served-model-name "$MODEL" --tp-size 1 \
  --host 127.0.0.1 --port "$((24010 + RANK))" \
  --dtype bfloat16 --attention-backend trtllm_mha \
  --context-length 8192 --max-total-tokens 8192 --chunked-prefill-size 8192 \
  --max-running-requests 1 --page-size 64 "${MODE_ARGS[@]}" \
  --incremental-streaming-output --enable-metrics \
  --hicache-storage-backend-extra-config "$KVCR_CONFIG" \
  --kv-events-config "{\"publisher\":\"zmq\",\"format\":\"dynamo\",\"topic\":\"\",\"endpoint\":\"tcp://*:$((24020 + RANK))\"}" \
  2>&1 | tee "/tmp/worker-$RANK.log"
```

`publish_inventory` enables KVCR-owned event publication. Control, NIXL, request-plane, metrics and event ports must be distinct; the HiCache check in Step 6 finds each worker's Dynamo instance ID from its fixed request-plane port (`DYN_TCP_RPC_PORT`). The linker also reads its KVCR settings from `--hicache-storage-backend-extra-config`, with its own key names. The ownership descriptor requires a reachable non-loopback control address, even in this same-container example. Both terminals derive the container IP automatically; set the same `KVCR_ADVERTISE_HOST` in both if hostname resolution is unsuitable. KV events bind `*` inside that private network namespace.

## 6. Verify peer reuse

Wait until both worker logs contain `Successfully registered LLM with runtime config` and the frontend log has two `Adding worker WorkerWithDpRank` lines (logged at WARN level by design). Allow up to 20 minutes per worker for first-use compilation; on B200 with `hicache` this took about 3 minutes. Both workers may log `Removing stale PyTorch extension lock` while compiling the same extension; that is expected. Then, in the request terminal, require `ready: true`:

```bash
python3 - <<'PY'
import json, os, urllib.request
url = f"http://127.0.0.1:24000/v1/models/{os.environ['MODEL']}/ready"
with urllib.request.urlopen(url, timeout=15) as response:
    status = json.load(response)
assert status.get('ready') is True, status
print(status)
PY
```

### HiCache

This check sends a fresh 2048-token prefix to worker 0, then requests the identical prefix on worker 1. Run it once per fresh pair of workers; a rerun meets warm caches and fails the cold-request assertions. The first request can compile additional attention kernels after readiness. A pass prints `worker 0: cached_tokens=0, output_tokens=16` and `worker 1: cached_tokens=1984, output_tokens=16`.

```bash
python3 - <<'PY'
import json, os, re, time, urllib.request, uuid
from pathlib import Path
from transformers import AutoTokenizer

instances = {}  # request-plane port -> Dynamo instance ID, from file discovery
for path in Path(os.environ['DYN_FILE_KV']).rglob('*'):
    if path.is_file() and '/instances/' in path.as_posix():
        record = json.loads(path.read_text())
        if record.get('endpoint') == 'generate':
            address = record['transport']['tcp'].split('/', 1)[0]
            instances[int(address.rsplit(':', 1)[1])] = int(record['instance_id'])
workers = [instances[24030 + rank] for rank in (0, 1)]
assert workers[0] != workers[1]
frontend = Path('/tmp/frontend.log').read_text()
assert all(f'Adding worker WorkerWithDpRank {{ worker_id: {w}, dp_rank: 0 }}' in frontend for w in workers)
for rank in (0, 1):
    log = re.sub(r'\x1b\[[0-9;]*m', '', Path(f'/tmp/worker-{rank}.log').read_text())
    assert 'Successfully registered LLM with runtime config' in log
tokenizer = AutoTokenizer.from_pretrained(os.environ['MODEL_PATH'])
prompt = f'Document {uuid.uuid4().hex}. ' + 'The capital of France is Paris. ' * 600
tokens = tokenizer.encode(prompt, add_special_tokens=False)[:2048]
assert len(tokens) == 2048
outputs = []
for rank, worker in enumerate(workers):
    if rank:
        time.sleep(15)  # Deposit, KV events and router indexing are asynchronous.
    payload = dict(model=os.environ['MODEL'], prompt=tokens, temperature=0,
                   max_tokens=16, ignore_eos=True, stream=True,
                   stream_options={'include_usage': True},
                   nvext={'backend_instance_id': worker, 'dp_rank': 0,
                          'extra_fields': ['worker_id', 'engine_data', 'completion_token_ids']})
    request = urllib.request.Request('http://127.0.0.1:24000/v1/completions',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=180) as response:
        raw = response.read().decode()
    Path(f'/tmp/response-{rank}.sse').write_text(raw)
    events = [json.loads(line[5:]) for line in raw.splitlines()
              if line.startswith('data:') and line[5:].strip() != '[DONE]']
    assert not any('error' in event for event in events)
    ext = [event.get('nvext', {}) for event in events]
    ids = [token for item in ext for token in item.get('completion_token_ids', [])]
    reported = [item['worker_id'] for item in ext if 'worker_id' in item]
    assert reported and all(x['prefill_worker_id'] == x['decode_worker_id'] == worker for x in reported)
    usage = [event['usage'] for event in events if event.get('usage')][-1]
    cache = [item.get('engine_data', {}).get('kv_cache_hit', {}) for item in ext]
    hits = [item['reused_tokens'] for item in cache if 'reused_tokens' in item]
    assert hits and max(hits) == (1984 if rank else 0)
    assert usage['prompt_tokens'] == 2048 and usage['completion_tokens'] == len(ids) == 16
    assert sum(c.get('finish_reason') is not None for e in events for c in e.get('choices', [])) == 1
    outputs.append(ids)
    print(f'worker {rank}: cached_tokens={max(hits)}, output_tokens={len(ids)}')
assert outputs[0] == outputs[1], 'Cold/restored output token IDs differ'
print('Response checks passed; verify terminal transfer logs below before declaring success.')
PY
```

Then confirm where worker 1's cached tokens came from. Worker 1 never computed this prefix, so they must have been restored from worker 0's KVCR DRAM:

- Both workers attached their KVCR inventory to the state agent (`Attached 1 KVCR inventory owners`) and started KVCR on control ports **24100** and **24132** (`KVCR L3 ready`, logged when a worker's first request arrives, not at startup).
- Worker 1 logged one `HiCache prefetch success` with **1984** tokens completed and loaded; worker 0, the cold prefill, logged none. The destination recomputes the final page for logits.
- Worker 1's metrics report **1984** completed HiCache prefetched tokens.

This KVCR backend does not log per-transfer block or byte counts. Run the checks in the request terminal:

```bash
python3 - <<'PY'
import re
from pathlib import Path
from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.multiprocess import MultiProcessCollector

logs = [re.sub(r'\x1b\[[0-9;]*m', '', Path(f'/tmp/worker-{rank}.log').read_text()) for rank in (0, 1)]
for rank, log in enumerate(logs):
    assert 'Attached 1 KVCR inventory owners' in log, rank
    assert re.search(rf'KVCR L3 ready: endpoint=tcp://\S+:{24100 + 32 * rank} ', log), rank
assert 'HiCache prefetch success' not in logs[0]
loads = re.findall(r'HiCache prefetch success \S+ completed=(\d+) matched=\d+ loaded=(\d+)', logs[1])
assert loads == [('1984', '1984')], loads
registry = CollectorRegistry()
MultiProcessCollector(registry, path='/tmp/sgl-metrics-1')
rows = generate_latest(registry).decode().splitlines()
total = sum(float(row.rsplit(None, 1)[1]) for row in rows
            if row.split('{', 1)[0] == 'sglang:prefetched_tokens_total')
assert total == 1984, total
print('Completed HiCache prefetched tokens:', total)
PY
```

### Direct linker

This check sends a fresh prompt of about 4,300 tokens with a random code in the middle to worker 0, then the identical prompt to worker 1, then again to worker 0. It pins only the destination; Dynamo still supplies the source hint. Worker 1 must reuse every complete page before the last prompt token, every output must contain the code, and worker 1's output must match worker 0's warm replay, which uses the same cached prefix (a cold prefill can differ in later greedy tokens). The first request on each worker JIT-compiles kernels and can take several minutes. Do not probe this prompt before the test.

```bash
python3 - <<'PY'
import json, os, random, re, time, urllib.request, uuid
from pathlib import Path
from transformers import AutoTokenizer

workers = []
for rank in (0, 1):
    log = Path(f'/tmp/worker-{rank}.log').read_text()
    log = re.sub(r'\x1b\[[0-9;]*m', '', log)
    ids = set(re.findall(r'Backend admission gate created[^\n]*worker_id=([0-9a-f]+)', log))
    assert len(ids) == 1 and 'Successfully registered LLM with runtime config' in log
    workers.append(int(ids.pop(), 16))
assert workers[0] != workers[1]
frontend = Path('/tmp/frontend.log').read_text()
assert all(f'Adding worker WorkerWithDpRank {{ worker_id: {w}, dp_rank: 0 }}' in frontend for w in workers)
tokenizer = AutoTokenizer.from_pretrained(os.environ['MODEL_PATH'])
code = str(random.randrange(100000, 1000000))
filler = 'The capital of France is Paris. ' * 300
prompt = (f'Document {uuid.uuid4().hex}. {filler}The access code for vault 7 is {code}. '
          f'{filler}Question: what is the access code for vault 7? Answer: The access code for vault 7 is')
tokens = tokenizer.encode(prompt, add_special_tokens=False)
expected = (len(tokens) - 1) // 64 * 64
outputs = []
for rank, worker in enumerate(workers + workers[:1]):
    if rank:
        time.sleep(15)  # Deposit, KV events and router indexing are asynchronous.
    payload = dict(model=os.environ['MODEL'], prompt=tokens, temperature=0,
                   max_tokens=16, stream=True, stream_options={'include_usage': True},
                   nvext={'backend_instance_id': worker, 'dp_rank': 0,
                          'extra_fields': ['worker_id', 'engine_data', 'completion_token_ids']})
    request = urllib.request.Request('http://127.0.0.1:24000/v1/completions',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=900) as response:
        raw = response.read().decode()
    Path(f'/tmp/response-{rank}.sse').write_text(raw)
    events = [json.loads(line[5:]) for line in raw.splitlines()
              if line.startswith('data:') and line[5:].strip() != '[DONE]']
    assert not any('error' in event for event in events)
    ext = [event.get('nvext', {}) for event in events]
    ids = [token for item in ext for token in item.get('completion_token_ids', [])]
    reported = [item['worker_id'] for item in ext if 'worker_id' in item]
    assert reported and all(x['prefill_worker_id'] == x['decode_worker_id'] == worker for x in reported)
    cache = [item.get('engine_data', {}).get('kv_cache_hit', {}) for item in ext]
    hits = [item['reused_tokens'] for item in cache if 'reused_tokens' in item]
    assert hits and max(hits) == (expected if rank else 0), (rank, hits, expected)
    text = tokenizer.decode(ids)
    assert code in text, (rank, code, text)
    outputs.append(ids)
    print(f'request {rank} (worker {rank % 2}): cached_tokens={max(hits)}/{len(tokens)}, output={text!r}')
assert outputs[1] == outputs[2], 'Restored output differs from the warm replay on worker 0'
print('Response checks passed; verify transfer telemetry below before declaring success.')
PY
```

Then confirm a physical peer transfer from the `KVCR telemetry` lines. Each line covers one interval; sum them once:

```bash
python3 - <<'PY'
import json, re
from collections import Counter
from pathlib import Path
for rank in (0, 1):
    totals = Counter()
    for line in Path(f'/tmp/worker-{rank}.log').read_text().splitlines():
        if (match := re.search(r'KVCR telemetry rank=\d+ interval_s=\S+ stats=(\{.*\})', line)):
            totals.update({k: v for k, v in json.loads(match.group(1)).items()
                           if k.endswith(('.counter', '.count'))})
    print(f'worker {rank}:', json.dumps(dict(sorted(totals.items())), indent=2))
PY
```

- Destination (worker 1): `kvcr_transfer_blocks[remote_deliver].counter` equals reused pages times layers (`cached_tokens / 64 * 64` for this 64-layer model, so it equals `cached_tokens`) and there is no `failed` entry.
- Source (worker 0): nonzero `kvcr_transfer_bytes[source_write].counter` and no `failed` entry.

A cache-hit counter alone is not proof of transfer. If any check fails, preserve the logs and investigate; retry with fresh workers and a new prompt, not a warm destination. This smoke test does not qualify general accuracy, performance, cross-host RDMA, TP>1 or hybrid pools.

## Cleanup and troubleshooting

On the host, collect the session's evidence, then stop only its container:

```bash
export QS_EVIDENCE="$(mktemp -d /tmp/kvcr-sgl-evidence.XXXXXX)"
for log in state-agent frontend worker-0 worker-1; do
  docker cp "$QS_CID:/tmp/$log.log" "$QS_EVIDENCE/" || true
done
for rank in 0 1 2; do                 # response-2 exists only in linker mode
  docker cp "$QS_CID:/tmp/response-$rank.sse" "$QS_EVIDENCE/" || true
done
docker cp "$QS_CID:/opt/sglang-installed-packages.txt" "$QS_EVIDENCE/" || true
docker stop --time 90 "$QS_CID"
docker rm "$QS_CID"
```

The model volume (`$QS_NAME-models`) and the image (`$QS_TAG`) remain; remove them with `docker volume rm` and `docker image rm` when you no longer need them. For a failed run, collect whichever evidence exists. To retry in the same container, stop all four processes, remove `/tmp/sgl-metrics-*` and `$DYN_FILE_KV`, and restart from Step 3, or start a fresh container.

- **Build/import failure:** use the pinned source and kernel versions together and check the final import/version output.
- **Startup failure:** check worker logs, GPU architecture, driver, memory and unique ports. Model readiness is not a transfer pass.
- **Cache miss:** check source deposit, KV events, router discovery and hints. In linker mode, `KVCR remote hints disabled` in a worker log means its layout cannot serve peers.
- **Transfer failure:** retain `UCX_TLS=tcp,sm,self,cuda_copy`; on hosts with InfiniBand, NIXL's `accelerated IB support was not found` warning is expected for this TCP/shared-memory example; missing CUDA memory support can prevent NIXL startup even for host-staged data. In linker mode, failed loads are not recomputed and can stop the worker; size `dram_size_gb` for the working set.
