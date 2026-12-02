# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Run the KVCR E2E correctness cases on one node.

Sequence:
  1. preflight        GPUs, shared memory, kernel (Guard), ports
  2. reference        KVCR disabled worker; each selected reference prompt run twice
  3. stack            KV router and workers, with KVCR services in Guard mode
                      aggregated: two workers; disaggregated: two prefill, one decode
  4. cases            TC-01, TC-02, TC-03 same-node, TC-04 (Guard only),
  5. evidence         result.json, junit.xml, all requests/responses/logs

Exit status is 0 only when every selected case is PASS. BLOCKED cases are
reported as skipped with the missing condition and make the run fail unless
--allow-blocked is given.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import signal
import socket
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness.cases import (  # noqa: E402
    CASES,
    TC02_SECTION_COUNTS,
    Context,
    Prompts,
    output_checks,
    room_numbers,
    run_case,
)
from harness.client import Client  # noqa: E402
from harness.common import (  # noqa: E402
    BLOCKED,
    FAIL,
    PASS,
    BlockedError,
    TokenSample,
    ValidationError,
    compare_tokens,
    extract_sample,
    save_json,
    utc_now,
    write_junit,
)
from harness.stack import (  # noqa: E402
    ENGINES,
    GUARD,
    MODES,
    NON_GUARD,
    SGLANG,
    Settings,
    Stack,
)


def provenance(args: argparse.Namespace) -> dict[str, Any]:
    versions = {}
    for distribution in (
        "kvcr",
        "nixl",
        "vllm",
        "sglang",
        "ai-dynamo",
        "ai-dynamo-runtime",
        "torch",
    ):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    manifest = Path("/opt/kvcr-build-metadata.json")
    if not manifest.exists():
        manifest = Path("/opt/kvcr-build/source-revisions.json")
    package = Path(__file__).resolve().parent / "harness"
    digest = hashlib.sha256()
    for path in sorted(package.glob("*.py")) + [Path(__file__).resolve()]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "versions": versions,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "image_source_revisions": json.loads(manifest.read_text())
        if manifest.exists()
        else None,
        "harness_sha256": digest.hexdigest(),
    }


class Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.output = args.output_dir.resolve()
        if self.output.exists():
            stray = [p for p in self.output.rglob("*") if p.is_file()]
            if stray:
                raise ValidationError(
                    f"output directory must be empty: {self.output} (found {stray[0]})"
                )
        self.output.mkdir(parents=True, exist_ok=True)
        self.deadline = time.monotonic() + args.timeout
        self.settings = Settings(
            model=args.model,
            model_revision=args.model_revision,
            block_size=args.hit_block_tokens,
            output=self.output,
            mode=args.mode,
            engine=args.engine,
            sglang_verify_bytes=args.sglang_verify_bytes,
            worker_env=dict(
                item.split("=", 1) for item in args.worker_env if "=" in item
            ),
            topology=args.topology,
            gpus=tuple(args.gpus),
            http_port=args.http_port,
            reference_http_port=args.reference_http_port,
            pool_gb=args.pool_gb,
            compatibility_digest=args.compatibility_digest or "",
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            cpu_bytes_to_use=args.cpu_bytes_to_use,
            batch_invariant=args.batch_invariant,
            state_agent=not args.no_state_agent,
            readiness_timeout=args.readiness_timeout,
            request_timeout=args.request_timeout,
            extra_worker_args=list(args.worker_arg),
            frontend_env=dict(
                item.split("=", 1) for item in args.frontend_env if "=" in item
            ),
            disable_hybrid_kv_cache_manager=not args.keep_hybrid_kv_cache_manager,
            enforce_eager=not args.no_enforce_eager,
            external_services=args.external_services,
        )
        self.stack = Stack(self.settings, self.output / "stack")
        self.stack.deadline_check = self.check_deadline
        self.tag = args.prompt_tag or uuid.uuid4().hex[:12]
        self.prompts = Prompts(
            self.tag,
            rooms=room_numbers(self.tag),
            tc02_shared=args.tc02_shared_sections,
            tc02_sections=args.tc02_sections,
            seed_prefix=args.tc02_seed_prefix,
            tc02_extra_shared=args.tc02_extra_shared_sections,
        )
        self.references: dict[str, TokenSample] = {}
        # cached_tokens the KVCR-disabled engine reported per reference request,
        # in order; tells a case what the engine alone can reuse.
        self.reference_cached: dict[str, list[int | None]] = {}
        self.result: dict[str, Any] = {
            "plan": "KVCR Test Plan v7",
            "started_at": utc_now(),
            "status": "running",
            "mode": args.mode,
            "deployment": (
                "disaggregated" if args.topology == "disagg" else "aggregated"
            ),
            "model": args.model,
            "prompt_tag": self.tag,
            "prompt_sections": self.prompts.sections,
            "max_tokens": args.max_tokens,
            "hit_block_tokens": args.hit_block_tokens,
            "ssm_groups": args.ssm_groups,
            "page_bytes": args.page_bytes,
            "tc02_sections": [args.tc02_shared_sections, args.tc02_sections],
            "tc02_seed_prefix": args.tc02_seed_prefix,
            "worker_args": list(args.worker_arg),
            "engine": args.engine,
            "sglang_verify_bytes": args.sglang_verify_bytes,
            "worker_env": sorted(args.worker_env),
            "disable_hybrid_kv_cache_manager": not args.keep_hybrid_kv_cache_manager,
            "enforce_eager": not args.no_enforce_eager,
            "topology": args.topology,
            "layout": "sidecar" if args.external_services else "single-container",
            "external_services": str(args.external_services)
            if args.external_services
            else None,
            "batch_invariant": args.batch_invariant,
            "state_agent": self.stack.uses_state_agent(),
            "selected_cases": list(args.cases),
            "cases": [],
            "reference": {},
            "limitations": [
                (
                    "2P+1D: workers 0/1 are prefill workers with KVCR tiers, worker 2 "
                    "the decode worker; requests pin the prefill worker, so KVCR "
                    "source/target are the two prefill workers."
                    if args.topology == "disagg"
                    else "Two GPUs, aggregated deployment; disaggregated 1P+1D has no "
                    "valid KVCR source/target here and is not run."
                ),
                "The warm TC-01 request checks reuse after a KVCR commit. When "
                "eviction is enabled, the read-back request also checks local_deliver.",
            ],
        }
        self.save()

    def save(self) -> None:
        save_json(self.output / "result.json", self.result)

    def check_deadline(self) -> None:
        if time.monotonic() > self.deadline:
            raise ValidationError("overall run deadline expired")

    # -- phases ------------------------------------------------------------

    def _prepare_prompts(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Pair each selected prompt with its expected token IDs."""
        from transformers import AutoTokenizer

        snapshot = self.stack.model_snapshot
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot or self.settings.model, local_files_only=snapshot is not None
        )
        if tokenizer.chat_template:
            marker = "PlaceholderForUserText"
            template = tokenizer.apply_chat_template(
                [{"role": "user", "content": marker}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if template.count(marker) != 1:
                raise ValidationError(
                    f"{self.settings.model}: chat template must include the user "
                    "text exactly once"
                )
            opening, closing = template.split(marker)
            self.prompts = replace(self.prompts, chat_start=opening, chat_end=closing)
        return {
            name: (text, tuple(tokenizer.encode(text)))
            for name, text in self.prompts.all(self.args.cases).items()
        }

    def reference_phase(self) -> None:
        """Establish reference tokens from a KVCR-disabled engine, twice each."""
        evidence = self.output / "reference"
        evidence.mkdir()
        stack = self.stack
        stack.start_frontend(
            self.settings.reference_http_port, name="reference-frontend"
        )
        if stack.disagg or self.settings.model_revision:
            # Resolve the pinned snapshot and avoid concurrent engine downloads.
            stack.fetch_model()
        prompts = self._prepare_prompts()
        worker = stack.start_worker(0, kvcr=False, tag="-reference")
        decode_ref = (
            stack.start_worker(2, kvcr=False, tag="-reference")
            if stack.disagg
            else None
        )
        client = Client(
            f"http://127.0.0.1:{self.settings.reference_http_port}",
            self.args.model,
            evidence,
            max_tokens=self.args.max_tokens,
            request_timeout=self.args.request_timeout,
        )
        stack.wait_model(client)
        if stack.disagg:
            stack.discover_worker(client, 2)
        stack.discover_worker(client, 0)
        launch = json.loads((stack.evidence / f"{worker.name}.launch.json").read_text())
        bypass = not any(
            "OffloadingConnector" in part or '"kvcr"' in part
            for part in launch["command"]
        )
        samples: dict[str, list[TokenSample]] = {}
        room_checks = {}
        failed_outputs = []
        unstable = []
        unstable_detail: dict[str, Any] = {}
        for name, (prompt, expected_ids) in prompts.items():
            runs = []
            bodies = []
            for repeat in (1, 2):
                response = client.completion(
                    f"ref-{name}-{repeat}", prompt, **stack.pin(0)
                )
                if not response.ok or response.body is None:
                    raise ValidationError(
                        f"reference request {name} failed: {response.error}"
                    )
                sample = extract_sample(response.body)
                if sample.prompt_token_ids != expected_ids:
                    raise ValidationError(
                        f"ref-{name}-{repeat}: engine prompt IDs differ from model "
                        f"tokenizer (engine={len(sample.prompt_token_ids)} tokens, "
                        f"expected={len(expected_ids)}, tag={self.tag})"
                    )
                runs.append(sample)
                bodies.append(response.body)
                details = (response.body.get("usage") or {}).get(
                    "prompt_tokens_details"
                ) or {}
                cached_value = details.get("cached_tokens")
                self.reference_cached.setdefault(name, []).append(
                    cached_value if type(cached_value) is int else None
                )
            samples[name] = runs
            # Serving replies use the second bare reply as their reference.
            canonical = runs[-1]
            labels = ["1", "2"]
            divergence = {}
            for label, run in zip(labels, runs):
                problems = [
                    p
                    for p in compare_tokens(canonical, run)
                    if "prompt token IDs" not in p
                ]
                if problems:
                    first = next(
                        (
                            i
                            for i, (x, y) in enumerate(
                                zip(
                                    canonical.completion_token_ids,
                                    run.completion_token_ids,
                                )
                            )
                            if x != y
                        ),
                        min(canonical.length, run.length),
                    )
                    divergence[label] = {
                        "first_divergent_token": first,
                        "problems": problems,
                    }
            if divergence:
                unstable_detail[name] = divergence
            if room := self.prompts.rooms.get(name):
                checks = output_checks(
                    room, bodies, canonical, runs[0], ssm_groups=self.args.ssm_groups
                )
                room_checks[name] = checks
                if not checks[checks["gate"]]:
                    failed_outputs.append(name)
                    continue
            elif divergence:
                unstable.append(name)
                continue
            self.references[name] = canonical
        # Filesystem paths the harness itself chose may contain "kvcr" (the HF
        # cache, the evidence tree); they say nothing about the engine, so
        # blank them before counting mentions.
        own_names = [
            str(self.output),
            os.environ.get("HF_HOME", ""),
            socket.gethostname(),
        ]
        scrubbed = worker.log_text()
        for name in sorted(
            {n for n in own_names if n and "kvcr" in n.lower()}, key=len, reverse=True
        ):
            scrubbed = scrubbed.replace(name, "<harness-name>")
        kvcr_mentions = len(re.findall(r"(?i)kvcr", scrubbed))
        kvcr_lines = [
            line[:200] for line in scrubbed.splitlines() if re.search(r"(?i)kvcr", line)
        ][:10]
        self.result["reference"] = {
            "kvcr_disabled_in_launch": bypass,
            "batch_invariant": self.settings.batch_invariant,
            "unstable": unstable_detail,
            **({"output_checks": room_checks} if room_checks else {}),
            "kvcr_mentions_in_worker_log": kvcr_mentions,
            "cached_tokens": self.reference_cached,
            "kvcr_lines_in_worker_log": kvcr_lines,
            "prompts": {
                name: {
                    "prompt_tokens": max(len(run.prompt_token_ids) for run in runs),
                    "completion_tokens": [run.length for run in runs],
                    "finish_reason": [run.finish_reason for run in runs],
                    "stable": name not in unstable_detail,
                }
                for name, runs in samples.items()
            },
        }
        save_json(
            evidence / "reference-tokens.json",
            {name: sample.__dict__ for name, sample in self.references.items()},
        )
        self.save()
        stack.stop(*[c for c in (worker, decode_ref, stack.frontend) if c is not None])  # type: ignore[arg-type]
        # Forget the reference handles: the cases phase may start the decode
        # worker before worker 0 and must not see the stopped reference worker.
        for index in (0, 2):
            stack.workers.pop(index, None)
            stack.worker_ids.pop(index, None)
        stack.reset_discovery()
        if not bypass or kvcr_mentions:
            raise ValidationError("reference engine was not verified KVCR-free")
        if failed_outputs:
            raise ValidationError(
                f"reference output check failed for: {failed_outputs}"
            )
        if unstable:
            raise ValidationError(f"reference generation unstable for: {unstable}")

    def stack_phase(self) -> Client:
        stack = self.stack
        client = Client(
            f"http://127.0.0.1:{self.settings.http_port}",
            self.args.model,
            self.output / "requests",
            max_tokens=self.args.max_tokens,
            request_timeout=self.args.request_timeout,
        )
        client.evidence.mkdir()
        if self.settings.mode == GUARD:
            for index in (0, 1):
                stack.start_service(index)
        if stack.uses_state_agent():
            # Guard mode (vLLM) and every SGLang run: the SGLang backend waits
            # for a live KV state-agent host at startup.
            stack.start_state_agent()
        stack.start_frontend(self.settings.http_port)
        if stack.disagg:
            # The frontend lists the model only once a prefill worker is
            # registered, so bring up prefill 0 and the decode worker together
            # and identify the decode worker first.
            stack.start_worker(0)
            stack.start_worker(2)
            stack.wait_model(client)
            stack.discover_worker(client, 2)
            stack.discover_worker(client, 0)
            remaining = (1,)
        else:
            remaining = (0, 1)
        for index in remaining:
            stack.start_worker(index)
            stack.wait_model(client)
            stack.discover_worker(client, index)
        self.result["workers"] = {
            str(index): {"instance_id": wid, "gpu": self.settings.gpus[index]}
            for index, wid in stack.worker_ids.items()
        }
        self.result["compatibility_digest"] = self.settings.compatibility_digest
        self.save()
        return client

    def cases_phase(self, client: Client) -> None:
        ctx = Context(
            self.stack,
            client,
            self.prompts,
            self.references,
            index_wait=self.args.index_wait,
            telemetry_timeout=self.args.telemetry_timeout,
            recovery_timeout=self.args.recovery_timeout,
            hit_block_tokens=self.args.hit_block_tokens,
            tc01_evict_filler=self.args.tc01_evict_filler,
            engine_cached=self.reference_cached,
            tc02_seed_prefix=self.args.tc02_seed_prefix,
            tc02_evict_target=self.args.tc02_evict_target,
            ssm_groups=self.args.ssm_groups,
            page_bytes=self.args.page_bytes,
        )
        for name in self.args.cases:
            self.check_deadline()
            result = run_case(name, ctx)
            self.result["cases"].append(result.to_dict())
            self.result["requests"] = client.log
            self.save()
            print(
                json.dumps(
                    {"case": name, "status": result.status, "error": result.error}
                )
            )
            for check in result.checks:
                if not check.passed:
                    print(f"  FAIL: {check.name}: {check.detail}", flush=True)
            if result.status == FAIL and self.args.stop_on_fail:
                break

    # -- lifecycle ---------------------------------------------------------

    def run(self) -> int:
        blocked_all: str | None = None
        try:
            save_json(self.output / "provenance.json", provenance(self.args))
            self.result["preflight"] = self.stack.preflight()
            self.reference_phase()
            client = self.stack_phase()
            self.cases_phase(client)
        except BlockedError as blocked:
            blocked_all = str(blocked)
        except (Exception, KeyboardInterrupt) as error:
            self.result["error"] = f"{type(error).__name__}: {error}"
        finally:
            self.cleaning_up = True
            try:
                self.stack.cleanup()
            except Exception as error:  # noqa: BLE001
                self.result["cleanup_error"] = str(error)
        if blocked_all is not None:
            for name in self.args.cases:
                if not any(case["case"] == name for case in self.result["cases"]):
                    self.result["cases"].append(
                        {
                            "case": name,
                            "title": name,
                            "requirement": "",
                            "status": BLOCKED,
                            "checks": [],
                            "evidence": [],
                            "error": blocked_all,
                            "started_at": utc_now(),
                            "finished_at": utc_now(),
                            "measurements": {},
                        }
                    )
        statuses = {case["status"] for case in self.result["cases"]}
        missing = [
            n
            for n in self.args.cases
            if not any(c["case"] == n for c in self.result["cases"])
        ]
        if (
            missing
            or "error" in self.result
            or "cleanup_error" in self.result
            or FAIL in statuses
        ):
            self.result["status"] = FAIL
        elif BLOCKED in statuses:
            self.result["status"] = BLOCKED
        else:
            self.result["status"] = PASS
        self.result["missing_cases"] = missing
        self.result["finished_at"] = utc_now()
        self.save()
        write_junit(self.output, self.result)
        print(
            json.dumps(
                {
                    "status": self.result["status"],
                    "cases": {c["case"]: c["status"] for c in self.result["cases"]},
                    "error": self.result.get("error"),
                    "result": str(self.output / "result.json"),
                }
            )
        )
        if self.result["status"] == PASS:
            return 0
        if self.result["status"] == BLOCKED and self.args.allow_blocked:
            return 0
        return 1


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--model-revision", help="Hugging Face revision to fetch once for all workers"
    )
    parser.add_argument("--mode", choices=MODES, default=GUARD)
    parser.add_argument(
        "--sglang-verify-bytes",
        action="store_true",
        help="SGLang engine: enable the backend's verify_transfer_bytes digests "
        "(functional evidence; adds ~2 ms/MB to every delivery)",
    )
    parser.add_argument(
        "--worker-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra environment for every worker process, repeatable",
    )
    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default="vllm",
        help="vllm: dynamo.vllm + OffloadingConnector KVCR tier; sglang: "
        "dynamo.sglang + HiCache KVCR storage backend (no Guard: --mode nonguard, "
        "TC-01..03 only)",
    )
    parser.add_argument(
        "--gpus",
        default="0,1",
        help="CUDA device indices: two for --topology agg (0,1), three for disagg "
        "(0,1,2; or 0,0,1 to run both prefill workers on GPU 0)",
    )
    parser.add_argument(
        "--cases",
        default="TC-01,TC-02,TC-03,TC-04",
        help="comma-separated cases. TC-04 needs --mode guard and the state agent; "
        "elsewhere it is reported BLOCKED, which fails the run unless "
        "--allow-blocked is given",
    )
    parser.add_argument("--http-port", type=int, default=8000)
    parser.add_argument("--reference-http-port", type=int, default=8001)
    parser.add_argument(
        "--pool-gb", type=int, default=2, help="Guard pool size per worker"
    )
    parser.add_argument("--compatibility-digest", default=None)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
        help="vLLM --gpu-memory-utilization per worker (<= 0.45 when both share "
        "one GPU)",
    )
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument(
        "--tc01-evict-filler",
        type=int,
        default=0,
        help="TC-01: after the warm request send this many never-seen prompts "
        "to worker 0 to evict its GPU prefix cache, then "
        "request the TC-01 prompt again and require the hit to be read back "
        "from the KVCR pool (local_deliver); 0 = skip. Size the filler workload "
        "above the GPU cache (--worker-arg=--num-gpu-blocks-override) and "
        "vLLM's host tier (--cpu-bytes-to-use), which answers before KVCR, and "
        "below the KVCR pool (--pool-gb)",
    )
    parser.add_argument(
        "--hit-block-tokens",
        type=int,
        default=64,
        help="vLLM worker block size in tokens, also used to validate cache hits "
        "and delivered pages (dense: 64, Qwen3.5 GDN: 576, Nemotron Mamba: 1024)",
    )
    parser.add_argument(
        "--ssm-groups",
        type=int,
        default=0,
        help="SSM/linear-attention KV cache groups. A positive count requires one "
        "state page per group per hit and grades room questions by room number. "
        "Zero (default) grades by exact output token IDs.",
    )
    parser.add_argument(
        "--page-bytes",
        type=int,
        default=0,
        help="KVCR page size in bytes when known; transfer bytes must equal "
        "pages * page bytes (0 = skip)",
    )
    parser.add_argument(
        "--tc02-shared-sections",
        type=int,
        help="Override the TC-02 shared prefix length in sections",
    )
    parser.add_argument(
        "--tc02-sections",
        type=int,
        help="Override the TC-02 total length in sections",
    )
    parser.add_argument(
        "--tc02-extra-shared-sections",
        type=int,
        default=0,
        help="TC-02: sections shared by full and partial prompts after P1 (never "
        "served "
        "alone); with --tc02-seed-prefix the shared prefix then exceeds the last "
        "SSM checkpoint",
    )
    parser.add_argument(
        "--tc02-evict-target",
        type=int,
        default=0,
        help="TC-02: send this many short filler prompts to evict worker 1's GPU "
        "prefix cache, then repeat the partial request and record where the prefix "
        "is served from (0 = skip)",
    )
    parser.add_argument(
        "--tc02-seed-prefix",
        action="store_true",
        help="TC-02: serve the shared prefix P1 alone on worker 0 before the full "
        "prompt (hybrid models: vLLM mamba_cache_mode=align keeps SSM state only at "
        "a request's last aligned boundary, so the P1/P2 junction needs its own "
        "request)",
    )
    parser.add_argument(
        "--topology",
        choices=("agg", "disagg"),
        default="agg",
        help="agg: two decode workers (default). disagg: 2P+1D, workers 0/1 are "
        "prefill workers (KVCR source/target) and worker 2 the shared decode worker; "
        "the two prefill workers can share a GPU",
    )
    parser.add_argument(
        "--frontend-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="environment for the Dynamo frontend process only, e.g. "
        "DYN_LOG=info,dynamo_kv_router=debug,dynamo_llm::kv_router=debug",
    )
    parser.add_argument(
        "--cpu-bytes-to-use",
        type=int,
        default=2_000_000_000,
        help="vLLM host primary tier bytes per worker (OffloadingConnector "
        "cpu_bytes_to_use)",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=32000,
        help="vLLM --max-model-len for every engine (lower it together with "
        "--worker-arg=--num-gpu-blocks-override=N, vLLM requires N*block_size >= this)",
    )
    parser.add_argument(
        "--keep-hybrid-kv-cache-manager",
        action="store_true",
        help="do not pass --disable-hybrid-kv-cache-manager to vLLM (needed for "
        "SSM/linear-attention hybrids such as Qwen3.5)",
    )
    parser.add_argument(
        "--no-enforce-eager",
        action="store_true",
        help="let vLLM use CUDA graphs (much faster decode for GDN/Mamba hybrids)",
    )
    parser.add_argument(
        "--external-services",
        type=Path,
        default=None,
        help="sidecar topology: directory shared with kvcr_service containers holding "
        "memory-<i>.sock and kvcr-service-<i>.log; the harness attaches instead of "
        "launching the services (Guard mode only)",
    )
    parser.add_argument(
        "--worker-arg",
        action="append",
        default=[],
        help="extra dynamo.vllm argument, repeatable (e.g. "
        "--worker-arg=--mamba-cache-mode=align)",
    )
    parser.add_argument(
        "--prompt-tag", default=None, help="Fixed tag for reproducible prompts"
    )
    parser.add_argument(
        "--batch-invariant", action="store_true", help="Set VLLM_BATCH_INVARIANT=1"
    )
    parser.add_argument(
        "--no-state-agent",
        action="store_true",
        help="Guard mode: do not run dynamo.kv_state_agent (TC-04 then has no hint)",
    )
    parser.add_argument(
        "--timeout", type=float, default=2400, help="Overall deadline in seconds"
    )
    parser.add_argument("--readiness-timeout", type=float, default=600)
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--telemetry-timeout", type=float, default=60)
    parser.add_argument("--recovery-timeout", type=float, default=180)
    parser.add_argument("--index-wait", type=float, default=15)
    parser.add_argument("--stop-on-fail", action="store_true")
    parser.add_argument(
        "--allow-blocked", action="store_true", help="Exit 0 when only BLOCKED remains"
    )
    args = parser.parse_args(argv)
    gpus = [part.strip() for part in args.gpus.split(",")]
    wanted_gpus = 3 if args.topology == "disagg" else 2
    if len(gpus) != wanted_gpus or not all(part.isdecimal() for part in gpus):
        parser.error(
            f"--gpus needs {wanted_gpus} CUDA device indices for --topology "
            f"{args.topology}"
        )
    args.gpus = [int(part) for part in gpus]
    if args.engine == SGLANG:
        # KVCR runs inside the SGLang worker: no Guard service, no sidecars,
        # no disaggregated layout, so the Guard cases cannot run.
        if args.mode != NON_GUARD:
            parser.error("--engine sglang needs --mode nonguard (no Guard service)")
        if args.topology != "agg" or args.external_services:
            parser.error("--engine sglang supports only --topology agg on one node")
        unsupported = {"TC-04", "TC-06"} & set(args.cases.split(","))
        if unsupported:
            parser.error(
                f"--engine sglang cannot run {sorted(unsupported)} (Guard cases)"
            )
    if args.gpus[0] == args.gpus[1] and args.gpu_memory_utilization > 0.45:
        parser.error("two workers on one GPU need --gpu-memory-utilization <= 0.45")
    if not 0.05 <= args.gpu_memory_utilization <= 0.95:
        parser.error("--gpu-memory-utilization must be within 0.05..0.95")
    if not 0 <= args.tc01_evict_filler <= 512:
        parser.error("--tc01-evict-filler must be 0..512")
    cases = [part.strip().upper() for part in args.cases.split(",") if part.strip()]
    unknown = [case for case in cases if case not in CASES]
    if unknown or not cases:
        parser.error(f"unknown cases {unknown}; choose from {sorted(CASES)}")
    args.cases = cases
    for name in (
        "timeout",
        "readiness_timeout",
        "request_timeout",
        "telemetry_timeout",
        "recovery_timeout",
    ):
        if not 0 < getattr(args, name) <= 7200:
            parser.error(f"--{name.replace('_', '-')} must be >0 and <=7200 seconds")
    if not 0 <= args.index_wait <= 300:
        parser.error("--index-wait must be between 0 and 300 seconds")
    if not 1 <= args.max_tokens <= 512 or not 1 <= args.pool_gb <= 64:
        parser.error("--max-tokens must be 1..512 and --pool-gb 1..64")
    if args.hit_block_tokens < 1 or args.hit_block_tokens % 64:
        parser.error("--hit-block-tokens must be a positive multiple of 64")
    if args.ssm_groups < 0 or args.page_bytes < 0:
        parser.error("--ssm-groups and --page-bytes must be >= 0")
    if args.ssm_groups and args.hit_block_tokens == 64:
        parser.error("--ssm-groups needs the hybrid --hit-block-tokens")
    counts = TC02_SECTION_COUNTS.get(args.hit_block_tokens)
    if counts is None:
        if "TC-02" in args.cases and (
            args.tc02_shared_sections is None or args.tc02_sections is None
        ):
            parser.error("untested TC-02 block size: set both TC-02 section counts")
        counts = TC02_SECTION_COUNTS[64]
    if args.tc02_shared_sections is None:
        args.tc02_shared_sections = counts[0]
    if args.tc02_sections is None:
        args.tc02_sections = counts[1]
    if not 2 <= args.tc02_shared_sections < args.tc02_sections <= 1000:
        parser.error("--tc02-shared-sections must be < --tc02-sections (<= 1000)")
    if args.http_port == args.reference_http_port:
        parser.error("--http-port and --reference-http-port must differ")
    if args.external_services is not None:
        if args.mode != GUARD:
            parser.error("--external-services requires --mode guard")
        if not args.compatibility_digest:
            parser.error(
                "--external-services needs --compatibility-digest matching the sidecars"
            )
    return args


def main() -> int:
    args = arguments()
    try:
        runner = Runner(args)
    except Exception as error:  # noqa: BLE001
        print(f"Cannot initialize run: {error}", file=sys.stderr)
        return 1

    stop_requested = False

    def interrupted(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            if getattr(runner, "cleaning_up", False):
                runner.result["error"] = f"received signal {signum} during cleanup"
                return
            raise KeyboardInterrupt(f"received signal {signum}")

    previous = {
        n: signal.signal(n, interrupted) for n in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        return runner.run()
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


if __name__ == "__main__":
    raise SystemExit(main())
