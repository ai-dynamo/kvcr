# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU tests for the Kubernetes renderer of the Phase 1 run."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".ci" / "k8s" / "phase1-pod.py"
TEAM = [
    *("--image", "registry.example/kvcr-ci:abc", "--tests-sha", "abc"),
    *("--namespace", "team-ns", "--pvc", "team-pvc", "--work-dir", "/cache/team/kvcr"),
]


def render(*arguments):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments], capture_output=True, text=True
    )


@pytest.mark.parametrize("layout", [[], ["--two-node"]])
def test_rendered_objects_use_only_the_given_names_and_paths(layout):
    done = render(*TEAM, "--name", "run-1", *layout)
    assert done.returncode == 0, done.stderr
    items = json.loads(done.stdout)["items"]
    pods = [item for item in items if item["kind"] == "Pod"]
    assert len(pods) == (2 if layout else 1)
    assert {item["metadata"]["namespace"] for item in items} == {"team-ns"}
    for pod in pods:
        assert set(pod["metadata"]["labels"]) == {"app", "run", "tests-sha", "role"}
        assert "imagePullSecrets" not in pod["spec"]
        claims = [
            volume["persistentVolumeClaim"]["claimName"]
            for volume in pod["spec"]["volumes"]
            if "persistentVolumeClaim" in volume
        ]
        assert claims == ["team-pvc"]
        main = pod["spec"]["containers"][0]
        environment = {item["name"]: item["value"] for item in main["env"]}
        assert environment["HF_HOME"] == "/cache/team/kvcr/hf"
    harness = json.loads(pods[-1]["metadata"]["annotations"]["kvcr.phase1/harness"])
    assert harness[1] == "/cache/team/kvcr/tests/tests/e2e/run_phase1.py"
    output = harness[harness.index("--output-dir") + 1]
    assert output == "/cache/team/kvcr/evidence/run-1/run"
    # Tests, evidence and the model cache: nothing outside the work directory.
    paths = re.findall(r"/cache/[\w./-]+", done.stdout)
    assert paths and all(path.startswith("/cache/team/kvcr/") for path in paths)


def test_pull_secret_and_model_cache_follow_their_flags():
    done = render(*TEAM, "--pull-secret", "team-secret", "--hf-home", "/cache/hub")
    assert done.returncode == 0, done.stderr
    pod = json.loads(done.stdout)["items"][0]
    assert pod["spec"]["imagePullSecrets"] == [{"name": "team-secret"}]
    main = pod["spec"]["containers"][0]
    assert {"name": "HF_HOME", "value": "/cache/hub"} in main["env"]


@pytest.mark.parametrize(
    "drop, message",
    [
        ("--namespace", "--namespace"),
        ("--work-dir", "--work-dir"),
    ],
)
def test_namespace_and_work_directory_have_no_default(drop, message):
    arguments = list(TEAM)
    at = arguments.index(drop)
    del arguments[at : at + 2]
    done = render(*arguments)
    assert done.returncode == 2 and message in done.stderr


def test_work_directory_must_be_on_the_mounted_volume():
    arguments = [*TEAM[: TEAM.index("--work-dir")], "--work-dir", "/data/kvcr"]
    done = render(*arguments)
    assert done.returncode == 2 and "under /cache" in done.stderr
