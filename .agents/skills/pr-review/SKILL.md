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

Identify the reviewed head and compare it with its merge base. Record the base revision when it affects the comparison. Before giving a merge verdict, confirm the head is still current. If it moved, inspect the delta. On a re-review, use prior comments to locate fixes, replay the affected scenarios, and widen the review when the fix or rebase changes how components interact. Reuse applicable test results for comment-only edits and name the revision those tests ran on. Try a suspected regression on the base as well, or compare the same code path there. Identify an existing issue separately if the PR exposes it more often or changes its consequence.

Use the [design overview](../../../docs/design_overview.md) for intent and the implementation and its callers for current behavior. If the PR changes the intended architecture or contract, flag any gap in the design overview. Keep implementation mechanics in code or developer documentation. If fixes or a rebase change scope, defaults, or caller-visible behavior, check the final title, description, and affected usage docs against the diff. See the [PR writing guide](../pr-writing/SKILL.md).

## Find the missing scenario

Follow one affected key or request from a real entry point through completion and cleanup. At the changed decision, identify who owns the state, which other actor can change it, and when the code next relies on that decision. Check admission, callbacks, waits, and acknowledgments where ownership or timing can change. Verify the proposed ordering against the actual locks, thread ownership, and callback contract.

These examples illustrate ways to find a missed scenario. Choose one that fits the changed behavior, or follow a different path through the code.

- **Reverse an order that matters.** If a source read can race a G3 spill, trace both orders. If the read claims the DRAM copy first, can the spill retire it? If retirement wins, can the read still use a valid framework copy? Check which buffer supplies the bytes.
- **Follow the next use.** Have the source admit a MOVE between layer reads, let the copy finish after the protection window, then request the next layer. Verify which peer served it. A successful move and a cache hit alone leave that question open.
- **Look for a counterexample to the fix.** When a stalled receiver resumes, both an expired request and a fresh request can be in its socket queue. Run both through a proposed deadline rule. For a safety claim, follow cancellation and quarantine to the first point where the destination can actually be reused.

Choose variations that reach different code or change the outcome. For a batch, a served key and a missed key can expose cleanup hidden by an all-success test. A cache hit, a framework fallback, or a promoted Guard matters when it takes a different path through the changed decision.

## Judge the code and tests

For a suspected bug, give the shortest reachable event sequence, expected and actual outcomes, and the user-visible consequence. Try to disprove it by finding the guard or cleanup elsewhere. For a disputed race, drive the real entry point and force the ordering with a fake clock, an event, or controlled transport completion. Bound any waits and assert that the critical event occurred in the required order. If a test needs a policy callback to call a forbidden API, find the actor that can legally produce the race or withdraw the finding.

Trace new fields, helpers, and interfaces to their consumers. What behavior would disappear if one were removed? Look for state already owned elsewhere or data expanded only to be summarized again. For example, grouped failure reasons already give the count for each reason. For an interface change, check which provider or caller owns the behavior. Follow framework-facing APIs, metrics, and messages into the supported consumer release. Check how it handles new imports or unknown values on the affected path. A reviewer should be able to trace the caller's request to its outcome and tell from the names who owns each decision. If a simpler version appears equivalent, identify the behavior or measured benefit that earns the extra complexity.

For each added comment, ask what a maintainer would miss without it. Follow the surrounding class’s convention for shared context, such as a class docstring or one comment above related fields. Keep an inline comment when it explains a constraint specific to that line, such as why a claim must outlive a callback. Use the shortest explanation that preserves the reason.

Compare each new case with existing tests and name the defect it catches. Assert an outcome the caller or component relies on. For example, hold a reader, attempt a competing allocation, and verify the reader’s bytes remain intact. If a regression test’s value is disputed, run it against the base or temporarily remove the fix in an isolated checkout. Check that it fails at the intended assertion.

When tests exercise the same path, name the test or setup to remove, the existing test to extend, and the assertion that preserves coverage. Keep distinct failure or ownership paths separate when merging would obscure them. For telemetry labels, consider whether a mapping test covers the behavior.

Start with the diff, existing tests, and CI results for the reviewed head. If a specific question could change the merge verdict, run the smallest test that answers it. Expand only if the result leaves a consequential question open. Distinguish local results, cases exercised by CI, and conclusions from code inspection. When PR size is a concern, break down additions and deletions by source, tests, and docs against the merge base.

For performance, compare work per key, batch, or poll across the common path and the affected fallback. For a scan, check how many entries it visits to serve one key or one pool. For a cache keyed by peer or request, check what bounds its growth as entries go stale. Measure at the boundary of the claim. A claim about submission time includes any conversion, copying, serialization, and cleanup on that path. A native-call benchmark supports a claim about that call alone. Include modes that currently skip the work when weighing a hot-path rewrite.

For a hot-path lock, identify the threads that need it and the update or resource lifetime it protects. Could a single owner serialize the update, or a held reference keep the resource alive through its last use? If the lock is needed, look for owner-only work that can move outside it. Trace what can change after unlock and which bookkeeping must finish before callbacks or shutdown.

Lead with a merge recommendation. Tie each blocker to a concrete consequence, a location on the reviewed head, and the smallest correction or regression check. Identify optional cleanups and any consequential verification gaps. On a re-review, say which prior issues are resolved and distinguish cleanups already applied from cuts still available. If further cuts would obscure the code or lose coverage, say which behavior earns the extra lines. Return feedback to the requester unless they explicitly ask you to post it.
