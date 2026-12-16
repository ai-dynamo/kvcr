# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render or run one configuration from the vLLM CI matrix."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

E2E = Path(__file__).resolve().parent


def load_profiles() -> dict[str, dict]:
    catalog = json.loads((E2E / "ci_profiles.json").read_text())
    profiles = {
        f"vllm-{family}-{topology}-{mode}": {
            **model,
            "topology": topology,
            "mode": mode,
            "gpus": gpus,
        }
        for family, model in catalog["models"].items()
        for topology, gpus in catalog["topologies"].items()
        for mode in catalog["modes"]
    }
    for name, overrides in catalog["launch_overrides"].items():
        profiles[name]["launch"] = profiles[name]["launch"] | overrides
    return profiles


def build_command(profile: dict, output: Path, gpus: str | None = None):
    launch = profile["launch"]
    cases = "TC-01,TC-02,TC-03" + (",TC-04" if profile["mode"] == "guard" else "")
    command = [
        sys.executable,
        "-u",
        str(E2E / "run_e2e.py"),
        "--output-dir",
        str(output / "run"),
        "--model",
        profile["id"],
        "--model-revision",
        profile["revision"],
        "--mode",
        "nonguard" if profile["mode"] == "native" else "guard",
        "--topology",
        profile["topology"],
        "--cases",
        cases,
        "--gpus",
        gpus or ",".join(map(str, profile["gpus"])),
        "--gpu-memory-utilization",
        str(profile["gpu_memory_utilization"][profile["topology"]]),
    ]
    for key in (
        "max_model_len",
        "max_tokens",
        "cpu_bytes_to_use",
        "hit_block_tokens",
        "ssm_groups",
        "page_bytes",
        "timeout",
        "request_timeout",
    ):
        command += ["--" + key.replace("_", "-"), str(launch[key])]
    for key in ("batch_invariant", "keep_hybrid_kv_cache_manager", "tc02_seed_prefix"):
        if launch[key]:
            command.append("--" + key.replace("_", "-"))
    if "tc01_evict_filler" in launch:
        command += ["--tc01-evict-filler", str(launch["tc01_evict_filler"])]
    command += [f"--worker-arg={arg}" for arg in launch.get("worker_args", [])]
    return command


def main() -> int:
    profiles = load_profiles()
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--matrix", action="store_true")
    selection.add_argument("--profile", choices=profiles)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--gpus", help="local GPU override; CI uses the configured mapping"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.matrix:
        print(json.dumps({"include": [{"profile": name} for name in profiles]}))
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required with --profile")
    profile = profiles[args.profile]
    command = build_command(profile, args.output_dir.resolve(), args.gpus)
    env = {
        "VLLM_BATCH_INVARIANT": "1" if profile["launch"]["batch_invariant"] else "0",
        "UCX_TLS": "tcp,sm,self,cuda_copy",
    }
    if (
        profile["launch"]["keep_hybrid_kv_cache_manager"]
        and profile["topology"] == "disagg"
    ):
        # NIXL needs the DS convolution-state layout on both prefill and decode.
        env["VLLM_SSM_CONV_STATE_LAYOUT"] = "DS"
    print(
        shlex.join(
            ["env", *(f"{key}={value}" for key, value in env.items()), *command]
        ),
        flush=True,
    )
    if args.dry_run:
        return 0
    os.environ.update(env)
    # Replace this process so cancellation reaches the existing harness directly.
    os.execv(command[0], command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
