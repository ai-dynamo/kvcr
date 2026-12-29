<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KVCR Quick Start with SGLang

Build and run Dynamo, SGLang and KVCR without editing their serving code. A Dynamo state agent indexes KVCR-owned blocks so the router can generate source hints for peer delivery. This guide covers two SGLang integrations, selected with `QS_MODE`:

- `hicache`: SGLang stages KV through HiCache host memory; KVCR stores it in a separate DRAM pool. This is merged into SGLang main; this mode builds commit [`7b45c744`](https://github.com/sgl-project/sglang/commit/7b45c744300d009291840da94a548e95303474b0).
- `linker` (experimental): SGLang's external cache linker hands GPU KV pages to KVCR, which keeps them in DRAM and delivers them layer by layer into another worker's device pools. There is no HiCache host tier. This mode builds [SGLang #54916](https://github.com/sgl-project/sglang/pull/54916) at commit [`b671a0a1`](https://github.com/linhu-nv/sglang/commit/b671a0a1e306e9da44313dccf36a458ccd304ded).

> [!IMPORTANT]
> The linker is built from the unmerged SGLang PR above. This guide runs the dense Qwen3-32B BF16 model on TP1 workers; TP>1 and hybrid pools are not validated yet.

For vLLM, use the [vLLM quick start](quick-start-vllm.md). For implementation and API development, use the [developer guide](dev-guide.md).

## Prerequisites

- A Linux x86-64 host with two available NVIDIA Hopper or Blackwell GPUs (tested on H20 and B200).
- An NVIDIA R580 driver with CUDA 13.0 support (tested with 580.95.05 and 580.126.20).
- Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), Git, and public access to Docker Hub, GitHub, PyPI, crates.io and Hugging Face. These public indexes need no login.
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
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 \
  --file Dockerfile.quick-start-sglang --build-arg QS_MODE="$QS_MODE" --tag "$QS_TAG" .
export QS_IMAGE_ID="$(docker image inspect "$QS_TAG" --format '{{.Id}}')"
```

The Dockerfile pins the SGLang and Dynamo revisions for each mode; mismatched SGLang and KVCR revisions silently drop peer hints. KVCR is installed from the local checkout used as the build context (`.`), including any local changes. Continue only if the final import/version checks pass.

## 2. Start the container

For profiling, first prepare the optional [Nsight/report mounts](profiling.md#capture-vllm-and-sglang-workers) in this host terminal.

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
  "${KVCR_PROFILE_MOUNTS[@]}" \
  --gpus '"device=0,1"' --shm-size 8g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --env QS_MODE="$QS_MODE" --env MODEL="$QS_MODEL" --env MODEL_PATH=/model \
  --volume "$QS_NAME-models:/model" \
  "$QS_IMAGE_ID" sleep infinity)"
docker exec "$QS_CID" python3 -c \
  "from huggingface_hub import snapshot_download; snapshot_download('$QS_MODEL', revision='$QS_MODEL_REV', local_dir='/model')"
printf 'Container: %s\n' "$QS_CID"
```

Open separate terminals with `docker exec -it <container-id> bash`, using the printed ID: one for the state agent, one for the router, one per worker, and one for requests. All inherit the same private discovery directory and TCP/ZMQ settings. The public model needs no HF token. Commands in Steps 3-6 run inside the container.

## 3. Start the KV state agent

```bash
set -o pipefail
env -u NATS_SERVER DYN_NAMESPACE=kvcrqs DYN_SYSTEM_PORT=24004 \
  python3 -m dynamo.kv_state_agent --max-slots 4 \
  2>&1 | tee /tmp/state-agent.log
```

Keep this process running.

## 4. Start the Dynamo KV router

```bash
set -o pipefail
env -u NATS_SERVER DYN_SYSTEM_PORT=24003 python3 -m dynamo.frontend \
  --http-host 127.0.0.1 --http-port 24000 --namespace kvcrqs \
  --router-mode kv --router-policy-config /opt/sglang-router-policy.yaml \
  2>&1 | tee /tmp/frontend.log
```

The KV router supplies source hints; a round-robin router does not demonstrate router-guided peer reuse.

## 5. Start two workers

Run this block in **each** worker terminal, setting `RANK=0` in the first and `RANK=1` in the second. Keep both running throughout verification.

For an NVTX capture, first follow the [framework profiling setup](profiling.md#capture-vllm-and-sglang-workers) in each terminal, using separate source and target report names. The optional `KVCR_PROFILE` array wraps only this worker and its children. Start with `QS_MODE=hicache`.

```bash
set -euo pipefail
export RANK=0                         # Use 1 in the second terminal.
export PROMETHEUS_MULTIPROC_DIR="/tmp/sgl-metrics-$RANK"
mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
KVCR_CONFIG="$(python3 - <<'PY'
import ipaddress, json, os, socket
rank = int(os.environ['RANK'])
host = os.environ.get('KVCR_ADVERTISE_HOST') or socket.gethostbyname(socket.gethostname())
assert not ipaddress.ip_address(host).is_loopback, 'Set KVCR_ADVERTISE_HOST to a reachable container address'
config = {
    'publish_inventory': True, 'startup_timeout_seconds': 300,
    'operation_timeout_ms': 20000, 'abandon_timeout_ms': 60000, 'enable_telemetry': True,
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
    })
print(json.dumps(config))
PY
)"
if [ "$QS_MODE" = hicache ]; then
  MODE_ARGS=(--mem-fraction-static 0.5 --enable-hierarchical-cache --hicache-size 2
    --hicache-mem-layout page_first --hicache-write-policy write_through
    --hicache-storage-backend kvcr --hicache-storage-prefetch-policy wait_complete
    --hicache-storage-backend-extra-config "$KVCR_CONFIG")
else
  MODE_ARGS=(--mem-fraction-static 0.8 --kv-cache-dtype bfloat16
    --enable-unified-cache-external-linker --unified-cache-external-linker-backend kvcr
    --unified-cache-external-linker-config "$KVCR_CONFIG")
fi
env -u NATS_SERVER CUDA_VISIBLE_DEVICES="$RANK" DYN_SYSTEM_PORT="$((24001 + RANK))" \
  DYN_TCP_RPC_PORT="$((24030 + RANK))" \
  "${KVCR_PROFILE[@]}" python3 -m dynamo.sglang --endpoint dyn://kvcrqs.backend.generate \
  --model-path "$MODEL_PATH" --served-model-name "$MODEL" --tp-size 1 \
  --host 127.0.0.1 --port "$((24010 + RANK))" \
  --dtype bfloat16 --attention-backend trtllm_mha \
  --context-length 8192 --max-total-tokens 8192 --chunked-prefill-size 8192 \
  --max-running-requests 1 --page-size 64 "${MODE_ARGS[@]}" \
  --incremental-streaming-output --enable-metrics \
  --kv-events-config "{\"publisher\":\"zmq\",\"format\":\"dynamo\",\"topic\":\"\",\"endpoint\":\"tcp://*:$((24020 + RANK))\"}" \
  2>&1 | tee "/tmp/worker-$RANK.log"
```

`publish_inventory` enables KVCR-owned event publication, and `enable_telemetry` logs KVCR transfer counters as `KVCR telemetry` lines, at most one every 5 seconds per worker. Control, NIXL, metrics and event ports must be distinct. The ownership descriptor requires a reachable non-loopback control address, even in this same-container example. Both terminals derive the container IP automatically; set the same `KVCR_ADVERTISE_HOST` in both if hostname resolution is unsuitable. KV events bind `*` inside that private network namespace.

## 6. Verify peer reuse

Wait for successful LLM registration in both worker logs and `Adding worker` for both IDs in the frontend log. Allow up to 20 minutes per worker for first-use compilation. Then, in the request terminal, require `ready: true`:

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

This check sends a fresh 2048-token prefix to worker 0, then requests the identical prefix on worker 1. Do not probe this prefix before the test. The first request can compile additional attention kernels after readiness.

```bash
python3 - <<'PY'
import json, os, re, time, urllib.request, uuid
from pathlib import Path
from transformers import AutoTokenizer

instances = {}  # DYN_TCP_RPC_PORT -> worker ID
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
print('Response checks passed; run the checks below before declaring success.')
PY
```

Then confirm that worker 1 restored the prefix from worker 0's KVCR DRAM. Both workers attached their KVCR inventory and started KVCR on ports **24100** and **24132**; worker 1 logged one `HiCache prefetch success` of **1984** tokens, worker 0 none, and worker 1's metrics report **1984** completed HiCache prefetched tokens. The destination recomputes the final page for logits. Summed over all `KVCR telemetry` lines, worker 1 received **31** blocks (one per 64-token page) from peers, worker 0 wrote the same **31**, and neither has a `failed` entry. In the request terminal:

```bash
python3 - <<'PY'
import json, re, time
from collections import Counter
from pathlib import Path
from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.multiprocess import MultiProcessCollector

time.sleep(10)  # Let each worker log the telemetry interval that holds the transfer.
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
telemetry = []
for log in logs:
    totals = Counter()
    for stats in re.findall(r'KVCR telemetry rank=\d+ interval_s=\S+ stats=(\{.*\})', log):
        totals.update({k: v for k, v in json.loads(stats).items() if k.endswith(('.counter', '.count'))})
    assert not [k for k in totals if 'failed' in k], totals
    telemetry.append(totals)
delivered = telemetry[1]['kvcr_transfer_blocks[remote_deliver].counter']
written = telemetry[0]['kvcr_transfer_blocks[source_write].counter']
assert delivered == written == 1984 // 64, (delivered, written)
print('KVCR blocks delivered to worker 1 / written by worker 0:', delivered, written)
PY
```

### Direct linker

This check sends a fresh prompt of about 4,300 tokens with a random code in the middle to worker 0, then the identical prompt to worker 1, then again to worker 0. It pins only the destination; Dynamo still supplies the source hint. Worker 1 must reuse every complete page before the last prompt token, every output must contain the code, and worker 1's output must match worker 0's warm replay, which uses the same cached prefix (a cold prefill can differ in later greedy tokens). The first request on each worker JIT-compiles kernels and can take several minutes. Do not probe this prompt before the test.

```bash
python3 - <<'PY'
import json, os, random, re, time, urllib.request, uuid
from pathlib import Path
from transformers import AutoTokenizer

instances = {}  # DYN_TCP_RPC_PORT -> worker ID
for path in Path(os.environ['DYN_FILE_KV']).rglob('*'):
    if path.is_file() and '/instances/' in path.as_posix():
        record = json.loads(path.read_text())
        if record.get('endpoint') == 'generate':
            address = record['transport']['tcp'].split('/', 1)[0]
            instances[int(address.rsplit(':', 1)[1])] = int(record['instance_id'])
workers = [instances[24030 + rank] for rank in (0, 1)]
for rank in (0, 1):
    log = re.sub(r'\x1b\[[0-9;]*m', '', Path(f'/tmp/worker-{rank}.log').read_text())
    assert 'Successfully registered LLM with runtime config' in log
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
  docker cp "$QS_CID:/tmp/$log.log" "$QS_EVIDENCE/"
done
for rank in 0 1 2; do                 # response-2 exists only in linker mode
  docker cp "$QS_CID:/tmp/response-$rank.sse" "$QS_EVIDENCE/" || true
done
docker cp "$QS_CID:/opt/sglang-installed-packages.txt" "$QS_EVIDENCE/"
docker stop --time 90 "$QS_CID"
docker rm "$QS_CID"
```

Keep the model volume and any underlying GPU allocation unless you deliberately choose to release them. For a failed run, collect whichever evidence exists.

- **Build/import failure:** use the pinned source and kernel versions together and check the final import/version output.
- **Startup failure:** check worker logs, GPU architecture, driver, memory and unique ports. Model readiness is not a transfer pass.
- **Cache miss:** check source deposit, KV events, router discovery and hints. In linker mode, `KVCR remote hints disabled` in a worker log means its layout cannot serve peers.
- **Transfer failure:** retain `UCX_TLS=tcp,sm,self,cuda_copy`; missing CUDA memory support can prevent NIXL startup even for host-staged data. In linker mode, failed loads are not recomputed and can stop the worker; size `dram_size_gb` for the working set.
