---
name: perf-exploration
description: Use when investigating a KVCR performance bottleneck or comparing optimization candidates to decide which changes to keep.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Explore a KVCR performance improvement

**Establish a baseline.** Identify the suspected bottleneck, the workload that reaches it, and the metric that matters to the caller. Record the baseline revision and enough of the workload, configuration, and hardware to repeat the comparison. Verify equivalent useful work and correct results. Define the metric’s unit before aggregating. A token reused across four ranks counts once for logical reuse. Bytes transferred on each rank count toward physical traffic. Check whether counters are cumulative or interval deltas, and account for overlap when combining stage timings.

**Choose where to fix the cost.** Trace who creates the work, who can safely avoid it, and where the time is spent. If an adapter splits a transfer into many small spans, compare emitting fewer spans there with merging them in KVCR. Check which sizes or layouts switch the transport path or move work onto the submitting thread. Before making an adapter-specific optimization the KVCR default, test a contrasting workload. Use another caller when the tradeoff depends on the caller. If the best setting depends on the transport, let the backend choose it.

**Measure each candidate against its parent.** Use local commits as checkpoints when helpful. For each independent idea, record the revisions and result. Match the workload, effective settings, and initial cache and worker state apart from the change under test. Check how much work took the intended path in each run. If the candidate changes the hit or fallback rate, report that mix.

Balance run order across repeated comparisons. When conditions are noisy or the claimed gain is small, repeat the baseline against itself to estimate variation. For paired runs, judge the gain from the size and variability of the differences within matched pairs. Report the result as inconclusive if those differences cannot distinguish a gain from zero.

**Check which changes earn their place.** If two changes depend on each other, measure the pair as a unit. If both can stand alone and their effects overlap, try the second change alone against the combination. Drop or revise candidates whose gain disappears in the relevant workload. If two versions perform comparably, prefer the one a maintainer can follow. State any separate correctness or maintenance reason for retaining a change.

When a prerequisite or competing fix lands, rerun the remaining candidates against the new baseline on a workload that exposes the suspected cost. For a deferred idea, record what would justify revisiting it, such as a profile showing eviction time spent scanning unrelated pools.

**Validate the final combination.** Use focused benchmarks to screen candidates when a full run is expensive. Measure the PR’s contribution by comparing the same base revision with and without the retained changes. Use the original baseline separately when reporting cumulative improvement across revisions. Measure at the boundary of the claim, including setup, conversion, or cleanup costs the caller pays. Compare serving latency at matched offered load. For a capacity claim, vary the load and compare the highest throughput each version sustains at the same latency and error-rate targets. Check the tradeoff the change could create. For example, if a restore thread improves time to first token while competing with decode, also check inter-token latency. Report the workload and before-and-after results.
