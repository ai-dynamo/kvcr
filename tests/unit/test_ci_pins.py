# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pull-request builds, the release lane and the quick start pin one stack."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMAGE = r"\S+@(sha256:[0-9a-f]{64})"
# Each copy of the pinned vLLM image and Dynamo wheel. The image names differ
# (the release lane has no tag), so the digest is what must agree.
COPIES = {
    ".github/workflows/docker-build.yml": (
        rf"^ +PR_VLLM_IMAGE: {IMAGE}$",
        r"^ +PR_DYNAMO_VERSION: (\S+)$",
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
