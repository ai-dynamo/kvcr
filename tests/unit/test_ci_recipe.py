# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Reminders for workarounds carried in the CI recipe."""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

# Dockerfile.ci carries vllm-project/vllm#69317 for this vLLM image. When a pin
# moves, check whether the new image registers kvcr_unserved_blocks: if it
# does, delete the carry step from Dockerfile.ci and this test; if it does
# not, update the digest below.
VLLM_69317_CARRIED_FOR = (
    "sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
)
VLLM_PINS = ("Dockerfile.quick-start-vllm", ".github/workflows/release.yml")


def test_vllm_69317_carry_is_reviewed_when_the_vllm_pin_moves():
    recipe = REPO / "Dockerfile.ci"
    if not recipe.is_file():
        pytest.skip("not running from a repository checkout")
    assert "vllm-project/vllm#69317" in recipe.read_text(), (
        "Dockerfile.ci no longer carries vllm#69317: delete this test too"
    )
    pins = {
        path: set(
            re.findall(
                r"vllm/vllm-openai[^\s@]*@(sha256:[0-9a-f]{64})",
                (REPO / path).read_text(),
            )
        )
        for path in VLLM_PINS
    }
    assert all(pins.values()), f"no pinned vLLM image found: {pins}"
    moved = {
        path: sorted(found)
        for path, found in pins.items()
        if found != {VLLM_69317_CARRIED_FOR}
    }
    assert not moved, (
        f"The vLLM pin moved: {moved}. If the new image registers "
        "kvcr_unserved_blocks (vllm-project/vllm#69317), delete the carry step "
        "from Dockerfile.ci and this test; otherwise update "
        "VLLM_69317_CARRIED_FOR."
    )
