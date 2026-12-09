---
name: perf-exploration
description: Use when investigating a KVCR performance bottleneck or comparing optimization candidates to decide which changes to keep.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Explore a KVCR performance improvement

**Establish a baseline.** Identify the suspected bottleneck, the workload that reaches it, and the metric that matters to the caller. Record the baseline revision and enough of the workload, configuration, and hardware to repeat the comparison. Verify that both versions produce the expected result and complete the same useful work.

**Choose where to fix the cost.** Trace who creates the work, who can safely avoid it, and where the time is spent. If an adapter splits a transfer into many small spans, compare emitting fewer spans there with merging them in KVCR. Check which sizes or layouts switch the transport path or move work onto the submitting thread. Before making a caller-specific win a shared default, check a contrasting workload and consider whether the backend owns the tuning decision.

**Measure each candidate against its parent.** Use local commits as checkpoints when helpful. Group changes that implement one idea, including its prerequisites and regression tests. For each independently meaningful candidate, record what changed, which revisions you compared, and the result. Hold the workload and configuration constant. Match the intended cache and worker state across variants, and verify which path each run exercised. When results are close or conditions drift, alternate which variant runs first. If the difference is small relative to the variation across paired runs, report it as inconclusive.

**Check which changes earn their place.** If two changes depend on each other, measure the pair as a unit. If both can stand alone and their effects overlap, try the second change alone against the combination. Drop or revise candidates whose gain disappears in the relevant workload. If two versions perform comparably, prefer the one a maintainer can follow. State any separate correctness or maintenance reason for retaining a change.

When a prerequisite or competing fix lands, rerun the remaining candidates against the new baseline on a workload that exposes the suspected cost. For a deferred idea, record what would justify revisiting it, such as a profile showing eviction time spent scanning unrelated pools.

**Validate the final combination.** Use focused benchmarks to screen candidates when a full run is expensive. Measure the PR’s contribution by comparing the same base revision with and without the retained changes. Use the original baseline separately when reporting cumulative improvement across revisions. Measure at the boundary of the claim, including setup, conversion, or cleanup costs the caller pays. For a serving-performance claim, run a representative serving workload. Report the workload, before and after results, and any tradeoff that affected the decision. Fold superseded attempts into the final logical commits.
