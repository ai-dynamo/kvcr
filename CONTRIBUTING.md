<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contributing to kvcr

Thank you for your interest in contributing to KVCR (KV Cache Runner)!

KVCR is a component that works with the KV router to simplify the KV cache
management boundary.

**This project accepts external contributions.** Contributions from outside
NVIDIA are welcome and are accepted under the Developer Certificate of Origin
(DCO) sign-off described in [Signing Your Work](#signing-your-work) below. Every
commit in a pull request must carry a `Signed-off-by` line; this is enforced on
every pull request by the `dco` CI workflow.

Before opening a pull request, make sure you can contribute your work to open
source - that your code introduces no license or patent conflict. You must
certify compliance with this project's [license terms](LICENSE) and sign off on
the Developer Certificate of Origin before your pull request can be merged.

## How to Contribute

Standard GitHub PR workflow:

1. Create a topic branch from `main`.
2. Make your changes; keep PRs focused (one logical change per PR).
3. Make sure every new source file carries the SPDX header block (see
   [Source Headers](#source-headers) below).
4. Sign off your commits (see [Signing Your Work](#signing-your-work) below).
5. Open the PR. CI must pass.

Group each change with the tests that establish its behavior. Split changes a reviewer
could reasonably accept or revert independently, and fold superseded experiments into the final commits.

For PR titles and descriptions, see the [PR writing guide](.agents/skills/pr-writing/SKILL.md).
For code reviews and merge readiness, see the [PR review guide](.agents/skills/pr-review/SKILL.md).

For security disclosures, do **not** open a public issue or pull request - see
[SECURITY.md](SECURITY.md).

## Testing and CI

Before opening a PR, run lint and unit tests:

```bash
uv run ruff check src tests
uv run pytest tests/unit -q
```

CI runs both checks automatically.

GPU E2E tests require maintainer approval with `/ok to test <commit-sha>`
on the PR. The Docker Build workflow builds and publishes the test image,
then runs the two-GPU test to verify cross-rank KV cache reuse.

Check the "Verify cross-rank KVCR reuse" step for results.
Full logs and responses are available in the `kvcr-vllm-e2e-<attempt>`
artifact.

The DGD Benchmark workflow runs the nightly cases in `tests/e2e/dgd/` on the
`dynamo-aws-gb300` cluster. The Nightly workflow runs it with Dynamo's
`vllm-runtime-nightly:latest` image, pinned by digest for the whole run, and
maintainers can start it from the Actions tab on `main`, the only branch with
access to the cluster; there they can also name another image. The workflow
lists the cases, each with a mode, native or guard, a DynamoGraphDeployment
(DGD) template and an AIPerf Job template; add a case there to run it. The
cases run one at a time, since the cluster gives KVCR 8 GPUs, as many as the
largest case uses. They share the run's namespace, `gh-kvcr-deploy-<run id>`,
the only name the cluster admits, and the names of each case's objects and pods
begin with `kvcr-<run id>-<attempt>-<case>`: `tests/e2e/dgd/render.py` renders
both templates for the mode, the workflow deploys the DGD, waits until it is
ready, and runs the AIPerf Job against it. When AIPerf finishes, the Job sends
its results over OTLP to the cluster's Datadog collector as `aiperf.*` gauges,
tagged `benchmark.run:gh-<run id>-<attempt>` and `benchmark.case:<case>`; the
serving pods' metrics and the GPU metrics that the Datadog agent collects for
them carry the same tags. `<run id>` and
`<attempt>` are the GitHub Actions run ID and attempt, those of the Nightly run
when the schedule starts it, so a run in Datadog leads back to
`https://github.com/ai-dynamo/kvcr/actions/runs/<run id>`. That run's summary
names the Dynamo image, and its commit is the KVCR commit the pods install,
from GitHub's source archive, when they start. Its artifacts,
`dgd-benchmark-<case>-<attempt>`, kept for 14 days, hold the rest: the logs of
the case's pods, including AIPerf's with its summary, their events, the deployed
resources, and the rendered manifests. A case ends within two hours, the
longest session the cluster login allows: up to 30 minutes for the DGD to
become ready and 60 for AIPerf. It then deletes its DGD, and a last job deletes
the namespace after every case and waits until it is gone. Before the cases
start, a first job deletes the namespaces of finished runs that their last job
left behind. Runs share the cluster's GPUs, so a run waits until the one before
it ends. The models come from a PVC that the cluster provides in the namespace.
GB300 nodes are arm64, so the image needs an arm64 build; a run without one
fails before it deploys anything.

## Signing Your Work

We require that all contributors "sign-off" on their commits. This certifies that the contribution is your original work, or you have rights to submit it under the same license, or a compatible license.

- Any contribution which contains commits that are not Signed-Off will not be accepted.
- To sign off on a commit you simply use the `--signoff` (or `-s`) option when committing your changes:

  ```bash
  $ git commit -s -m "Add cool feature."
  ```

  This will append the following to your commit message:

  ```
  Signed-off-by: Your Name <your@email.com>
  ```

- Full text of the DCO (https://developercertificate.org/):

  ```
  Developer Certificate of Origin
  Version 1.1

  Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

  Everyone is permitted to copy and distribute verbatim copies of this
  license document, but changing it is not allowed.


  Developer's Certificate of Origin 1.1

  By making a contribution to this project, I certify that:

  (a) The contribution was created in whole or in part by me and I
      have the right to submit it under the open source license
      indicated in the file; or

  (b) The contribution is based upon previous work that, to the best
      of my knowledge, is covered under an appropriate open source
      license and I have the right under that license to submit that
      work with modifications, whether created in whole or in part
      by me, under the same open source license (unless I am
      permitted to submit under a different license), as indicated
      in the file; or

  (c) The contribution was provided directly to me by some other
      person who certified (a), (b) or (c) and I have not modified
      it.

  (d) I understand and agree that this project and the contribution
      are public and that a record of the contribution (including all
      personal information I submit with it, including my sign-off) is
      maintained indefinitely and may be redistributed consistent with
      this project or the open source license(s) involved.
  ```

## Source Headers

All new source files must carry the SPDX header block. Use the form appropriate for the file type.

**Rust / C-style comments:**

```
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
```

**Shell / Python / YAML / TOML:**

```
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
```

## License

By contributing, you agree that your contributions are licensed under the [Apache 2.0 license](LICENSE) of this project.
