# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Runtime selection for KVCR GPU builds."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMAGE = r"\S+@(sha256:[0-9a-f]{64})"
# Each copy of the pinned vLLM image and Dynamo wheel. The image names differ
# (the release lane has no tag), so the digest is what must agree.
COPIES = {
    ".github/workflows/docker-build.yml": (
        rf"^ +MANUAL_DEFAULT_VLLM_IMAGE: {IMAGE}$",
        r"^ +MANUAL_DEFAULT_DYNAMO_VERSION: (\S+)$",
    ),
    ".github/workflows/release.yml": (
        rf"^ +base_image: {IMAGE}$",
        r"^ +dynamo_version: (\d\S*)$",
    ),
    "Dockerfile.quick-start-vllm": (
        rf"^ARG VLLM_IMAGE={IMAGE}$",
        r"^ARG DYNAMO_VERSION=(\S+)$",
    ),
}


def pinned(path):
    text = (ROOT / path).read_text()
    found = [re.findall(pattern, text, flags=re.MULTILINE) for pattern in COPIES[path]]
    assert [len(values) for values in found] == [1, 1], f"{path}: {found}"
    return found[0][0], found[1][0]


def test_every_copy_pins_the_same_vllm_image_and_dynamo_wheel():
    pins = {path: pinned(path) for path in COPIES}
    assert len(set(pins.values())) == 1, pins


def test_nightly_runtime_defaults():
    workflow = (ROOT / ".github/workflows/docker-build.yml").read_text()
    dockerfile = (ROOT / "Dockerfile.ci").read_text()
    images = re.findall(r"^ +DYNAMO_NIGHTLY_IMAGE: (\S+)$", workflow, re.M)
    assert len(images) == 1
    assert re.findall(r"^ARG VLLM_IMAGE=(\S+)$", dockerfile, re.M) == images
    assert "ARG DYNAMO_VERSION=bundled" in dockerfile.splitlines()
