---
name: pr-review
description: Use when reviewing or re-reviewing a KVCR pull request for merge readiness, missed scenarios, implementation cost, or test coverage and redundancy.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KVCR PR review

Start with the behavior the caller relies on. What could a caller do before this PR, what can they do now, and what must still be true afterward? In a full review, also judge whether the change solves the stated problem, whether a simpler implementation would serve the same callers, and which tests could be combined or removed.

## Establish what changed

Read the current head against its merge base. On a re-review, use the previous head and review comments to locate the fixes, replay the original scenarios, then check the whole diff for interactions introduced by the rebase or fix. Try a suspected regression on the base as well, or compare the same code path there. Identify an existing issue separately if the PR exposes it more often or changes its consequence. Use the design overview for intent and the implementation and its callers for current behavior.

## Find the missing scenario

Follow one affected key or request from a real entry point through completion and cleanup. At the changed decision, identify who owns the state, which other actor can change it, and when the code next relies on that decision. Check admission, callbacks, waits, and acknowledgments where ownership or timing can change. Verify the proposed ordering against the actual locks, thread ownership, and callback contract.

- **Reverse an order that matters.** If a source read can race a G3 spill, trace both orders. If the read claims the DRAM copy first, can the spill retire it? If retirement wins, can the read still use a valid framework copy? Check which buffer supplies the bytes.
- **Follow the next use.** Have the source admit a MOVE between layer reads, let the copy finish after the protection window, then request the next layer. Verify which peer served it. A successful move and a cache hit alone leave that question open.
- **Look for a counterexample to the fix.** When a stalled receiver resumes, both an expired request and a fresh request can be in its socket queue. Run both through a proposed deadline rule. For a safety claim, follow cancellation and quarantine to the first point where the destination can actually be reused.

Choose variations that reach different code or change the outcome. For a batch, a served key and a missed key can expose cleanup hidden by an all-success test. A cache hit, a framework fallback, or a promoted Guard matters when it takes a different path through the changed decision.

## Judge the code and tests

For a suspected bug, give the shortest reachable event sequence, expected and actual outcomes, and the user-visible consequence. Try to disprove it by finding the guard or cleanup elsewhere. When ordering is disputed, use the existing fake clock or transport to drive the real entry point. If a test needs a policy callback to call a forbidden API, find the actor that can legally produce the race or withdraw the finding.

Trace new fields, helpers, and interfaces to their consumers. What behavior would disappear if one were removed? Look for state already owned elsewhere or data expanded only to be summarized again. For example, grouped failure reasons already give the count for each reason. For an interface change, check the actual providers and callers to see where the responsibility belongs. Favor the version a maintainer can follow even when it takes a few more lines.

Review added tests alongside neighboring tests on the base. Name the defect each new case catches or the one that could still pass. When two tests drive the same path, identify the standalone test or setup to delete, the existing test to extend, and the assertion or parameter that preserves coverage. A shared fixture alone is a weak reason to combine different failure or ownership paths. For telemetry, check whether a small mapping test or one existing lifecycle test can cover the signal before repeating a full transfer for each label.

Run the focused tests where feasible. Distinguish local results, cases exercised by CI, and conclusions from code inspection. When PR size is a concern, break down additions and deletions by source, tests, and docs against the merge base.

For performance, compare work per key, batch, or poll across the common path and the affected fallback. For a scan, check how many entries it visits to serve one key or one pool. For a cache keyed by peer or request, check what bounds its growth as entries go stale. Weigh representative measurements, including modes that currently skip the work, before recommending a hot-path rewrite.

For a hot-path lock, identify the threads that need it and the update or resource lifetime it protects. Could a single owner serialize the update, or a held reference keep the resource alive through its last use? If the lock is needed, look for owner-only work that can move outside it. Trace what can change after unlock and which bookkeeping must finish before callbacks or shutdown.

Lead with a merge recommendation. Tie each blocker to a concrete consequence, a location on the reviewed head, and the smallest correction or regression check. Identify optional cleanups and any consequential verification gaps. On a re-review, say which prior issues are resolved and distinguish cleanups already applied from cuts still available. If further cuts would obscure the code or lose coverage, say which behavior earns the extra lines. Return feedback to the requester unless they explicitly ask you to post it.
