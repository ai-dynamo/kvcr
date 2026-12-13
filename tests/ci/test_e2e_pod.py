# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU tests for the Kubernetes renderer of the E2E run."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".ci" / "k8s" / "e2e-pod.py"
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
    harness = json.loads(pods[-1]["metadata"]["annotations"]["kvcr.e2e/harness"])
    assert harness[1] == "/cache/team/kvcr/tests/tests/e2e/run_e2e.py"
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


def start_command(tmp_path, layout, role, overlay):
    """The start command of one GPU container, with the work directory moved
    under tmp_path so that it can run here."""
    done = render(*TEAM, "--name", "run-1", *layout, "--overlay", overlay)
    assert done.returncode == 0, done.stderr
    pods = [item for item in json.loads(done.stdout)["items"] if item["kind"] == "Pod"]
    pod = next(item for item in pods if item["metadata"]["labels"]["role"] == role)
    shell, flag, script, *_ = pod["spec"]["containers"][0]["command"]
    assert [shell, flag] == ["sh", "-c"]
    return script.replace("/cache/team/kvcr", str(tmp_path))


def node_agent_stub(tmp_path):
    package = tmp_path / "tests" / "tests" / "e2e" / "kvcr_e2e"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "node_agent.py").write_text("print('started')\n")


OVERLAY = "/cache/team/kvcr/patch/module.py:/cache/team/kvcr/image/module.py"
CONTAINERS = pytest.mark.parametrize(
    "layout, role", [([], "single"), (["--two-node"], "a"), (["--two-node"], "b")]
)


@CONTAINERS
def test_a_failed_overlay_copy_stops_the_container_before_the_harness(
    tmp_path, layout, role
):
    # patch/module.py does not exist: the copy fails and nothing may start.
    node_agent_stub(tmp_path)
    script = start_command(tmp_path, layout, role, OVERLAY)
    done = subprocess.run(
        ["sh", "-c", script, "--", "echo", "started"], capture_output=True, text=True
    )
    assert done.returncode != 0 and "started" not in done.stdout
    assert not (tmp_path / "evidence").exists()


@CONTAINERS
def test_the_container_starts_the_harness_after_the_overlay_copy(
    tmp_path, layout, role
):
    node_agent_stub(tmp_path)
    (tmp_path / "patch").mkdir()
    (tmp_path / "patch" / "module.py").write_text("patched")
    (tmp_path / "image").mkdir()
    script = start_command(tmp_path, layout, role, OVERLAY)
    done = subprocess.run(
        ["sh", "-c", script, "--", "echo", "started"], capture_output=True, text=True
    )
    # A refused ulimit does not stop the container.
    assert done.returncode == 0 and "started" in done.stdout, done.stderr
    assert (tmp_path / "image" / "module.py").read_text() == "patched"
    assert (tmp_path / "evidence" / "run-1").is_dir() == (role != "b")
