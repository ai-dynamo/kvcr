#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate the per-PR CI coverage matrix (ci_matrix.json).

python tests/e2e/ci_matrix.py   # report every rule the JSON breaks

docs/ci-matrix.html shows the matrix in a browser; it reads the JSON itself.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MATRIX = Path(__file__).with_suffix(".json")

ANY = "any"
NONE = "none"
# Statuses whose combinations may use `any` in place of a concrete value.
WILDCARD_STATUSES = {"not_applicable", "skipped"}
# Combination field -> the top-level table its value must be a key of.
DIMENSIONS = {
    "lane": "lanes",
    "model_profile": "model_profiles",
    "mode": "modes",
    "topology": "topologies",
}
REQUIRED = ("id", *DIMENSIONS, "cases", "status")
# Fixed vocabularies the rules below depend on: top-level table -> its keys.
# The JSON describes each value; validate() keeps the two in step.
FIXED = {
    "placeholders": {ANY, NONE},
    "job_sources": {"main", "candidate"},
    "evidence_kinds": {"ci", "manual"},
}
# JSON has no comments, so the rules validate() enforces are stated here.
# - `automated` is only for a job defined on main. The combination needs `job` with
#   `source: main`, job names that exist in the workflow, and at least one `evidence`
#   item of kind `ci`.
# - Every job of a workflow that a combination names with `source: main` is listed by
#   some combination, so a job added to that workflow needs a combination.
# - A job that exists only on an unmerged PR is `pending`. It may name that job with
#   `job.source: candidate` and `job.ref` naming the PR, or leave `job` out while the PR
#   is still changing.
# - An `automated` combination belongs to an enabled lane: test selection runs enabled
#   lanes only, so the matrix cannot claim a job that is never selected.
# - `pending` needs a `reason` and an `owner` or an `issue`. Owner and issue are empty
#   for now and will be filled in.
# - `not_applicable` and `skipped` need a `reason`.
# - There is no manual-only status. A manual run is `evidence` of kind `manual` on a
#   pending combination; it never makes the combination automated.
# - `any` (in lane, model_profile, mode or topology) is allowed only on `not_applicable`
#   and `skipped` combinations. `none` is for combinations that use no model or GPU.
# - `model_profile` names a key of `model_profiles`, so a model changes in one place.
# - A combination that is not listed is not claimed; this is not a full Cartesian
#   product.


def load(path: Path = MATRIX) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _workflow_jobs(path: Path) -> set[str]:
    """Job ids of a workflow file: the two-space keys under `jobs:` (no YAML parser)."""
    text = path.read_text(encoding="utf-8")
    _, _, body = text.partition("\njobs:\n")
    return set(re.findall(r"^  ([\w-]+):", body, flags=re.MULTILINE))


def validate(matrix: dict) -> list[str]:
    """Return every violation of the editing rules (EDITING_RULES)."""
    errors = []
    for table, names in FIXED.items():
        if set(matrix[table]) != names:
            errors.append(f"{table} must define exactly {', '.join(sorted(names))}")
    seen = set()
    listed: dict[str, set[str]] = {}
    for index, combination in enumerate(matrix["combinations"]):
        name = combination.get("id", f"combinations[{index}]")
        missing = [key for key in REQUIRED if key not in combination]
        if missing:
            errors.append(f"{name}: missing {', '.join(missing)}")
            continue
        if name in seen:
            errors.append(f"{name}: duplicate id")
        seen.add(name)

        status = combination["status"]
        if status not in matrix["statuses"]:
            errors.append(f"{name}: unknown status {status!r}")
        for field, table in DIMENSIONS.items():
            value = combination[field]
            if value == ANY:
                if status not in WILDCARD_STATUSES:
                    errors.append(f"{name}: {field} `any` is not allowed on {status}")
            elif value == NONE:
                if field == "lane":
                    errors.append(f"{name}: lane cannot be `none`")
            elif value not in matrix[table]:
                errors.append(f"{name}: unknown {field} {value!r}")
        for case in combination["cases"]:
            if case not in matrix["test_cases"]:
                errors.append(f"{name}: unknown case {case!r}")

        job = combination.get("job")
        if job:
            if job.get("source") not in FIXED["job_sources"]:
                errors.append(f"{name}: job.source must be main or candidate")
            if not job.get("workflow") or not job.get("jobs"):
                errors.append(f"{name}: job needs workflow and jobs")
            elif not (REPO / job["workflow"]).is_file():
                errors.append(f"{name}: no such workflow {job['workflow']}")
            elif job.get("source") == "main":
                defined = _workflow_jobs(REPO / job["workflow"])
                listed.setdefault(job["workflow"], set()).update(job["jobs"])
                for missing_job in (j for j in job["jobs"] if j not in defined):
                    errors.append(
                        f"{name}: no job {missing_job!r} in {job['workflow']}"
                    )
            if job.get("source") == "candidate" and not job.get("ref"):
                errors.append(f"{name}: a candidate job needs job.ref")
        for item in combination.get("evidence", []):
            if item.get("kind") not in FIXED["evidence_kinds"]:
                errors.append(f"{name}: evidence kind must be ci or manual")
            if not item.get("url") or not item.get("checked"):
                errors.append(f"{name}: evidence needs url and checked")

        on_main = bool(job) and job.get("source") == "main"
        if status == "automated":
            if not on_main:
                errors.append(f"{name}: automated needs a job with source main")
            if not any(e.get("kind") == "ci" for e in combination.get("evidence", [])):
                errors.append(f"{name}: automated needs ci evidence")
            lane = matrix["lanes"].get(combination["lane"], {})
            if not lane.get("enabled"):
                errors.append(f"{name}: automated needs an enabled lane")
        else:
            if on_main:
                errors.append(f"{name}: has a job on main but is {status}")
            if not combination.get("reason"):
                errors.append(f"{name}: {status} needs a reason")
        # Both may be empty for now; they are filled in once the owners are agreed.
        if status == "pending" and not (
            "owner" in combination or "issue" in combination
        ):
            errors.append(f"{name}: pending needs an owner or an issue")
    for workflow, jobs in sorted(listed.items()):
        for unlisted in sorted(_workflow_jobs(REPO / workflow) - jobs):
            errors.append(f"{workflow}: job {unlisted!r} is not in any combination")
    return errors


def main() -> int:
    errors = validate(load())
    if errors:
        print(
            "\n".join(f"ci_matrix.json: {error}" for error in errors), file=sys.stderr
        )
        return 1
    print("ci_matrix.json follows its rules")
    return 0


if __name__ == "__main__":
    sys.exit(main())
