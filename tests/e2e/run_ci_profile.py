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
# TC-01 eviction settings: (GPU cache blocks, filler requests).
TC01_EVICTION = {"dense": (128, 10), "gdn": (32, 20), "mamba": (32, 12)}


def load_profiles() -> dict[str, dict]:
    catalog = json.loads((E2E / "ci_profiles.json").read_text())
    return {
        f"vllm-{family}-{topology}-{mode}": {
            **model,
            "family": family,
            "topology": topology,
            "mode": mode,
            "gpus": gpus,
        }
        for family, model in catalog["models"].items()
        for topology, gpus in catalog["topologies"].items()
        for mode in catalog["modes"]
    }


def build_command(profile: dict, output: Path, gpus: str | None = None):
    launch = profile["launch"]
    cases = "TC-01,TC-02,TC-03" + (",TC-04" if profile["mode"] == "guard" else "")
    eviction_args = []
    if profile["topology"] == "agg" and profile["mode"] == "guard":
        family = profile["family"]
        gpu_blocks, fillers = TC01_EVICTION[family]
        if family == "dense":
            launch = launch | {"max-model-len": 4096, "cpu-bytes-to-use": 1_000_000_000}
        eviction_args = [
            "--tc01-evict-filler",
            str(fillers),
            f"--worker-arg=--num-gpu-blocks-override={gpu_blocks}",
        ]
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
        profile["mode"],
        "--topology",
        profile["topology"],
        "--cases",
        cases,
        "--gpus",
        gpus or ",".join(map(str, profile["gpus"])),
        "--gpu-memory-utilization",
        str(profile["gpu-memory-utilization"][profile["topology"]]),
    ]
    for key, value in launch.items():
        if isinstance(value, bool):
            if value:
                command.append(f"--{key}")
        else:
            command.extend([f"--{key}", str(value)])
    if launch["ssm-groups"]:
        command.append("--tc02-seed-prefix")
    return command + eviction_args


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
        "VLLM_BATCH_INVARIANT": "1" if profile["launch"]["batch-invariant"] else "0",
        "UCX_TLS": "tcp,sm,self,cuda_copy",
    }
    if (
        profile["launch"]["keep-hybrid-kv-cache-manager"]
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
