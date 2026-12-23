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

Read the PR description and identify its target branch and head. Compare the head with their merge base. Record the base revision when it affects the comparison. Before giving a merge verdict, confirm the head is still current. If it moved, inspect the delta. On a re-review, read the overall review and inline threads. Verify claimed fixes at the current head, replay the affected scenarios, and widen the review when a fix or rebase changes how components interact. Reuse applicable test results for comment-only edits and name the revision those tests ran on. Try a suspected regression on the base as well, or compare the same code path there. Identify an existing issue separately if the PR exposes it more often or changes its consequence.

Use the design overview for intent, especially its sections on the [state model](../../../docs/design_overview.md#state-model), [asynchronous execution](../../../docs/design_overview.md#asynchronous-execution), and [failed peers](../../../docs/design_overview.md#failed-peers-and-dangling-operations). Check the implementation and its callers for current behavior. If the PR changes the intended architecture or contract, flag any gap in the design overview. Keep implementation mechanics in code or developer documentation. If fixes or a rebase change scope, defaults, or caller-visible behavior, check the final title, description, and affected usage docs against the diff. See the [PR writing guide](../pr-writing/SKILL.md).

## Find the missing scenario

Follow one affected key or request from a real entry point through completion and cleanup. At the changed decision, identify who owns the state, which other actor can change it, and when the code next relies on that decision. Check admission, callbacks, waits, and acknowledgments where ownership or timing can change. Verify the proposed ordering against the actual locks, thread ownership, and callback contract. If a retry or cleanup is deferred, trace what happens if cancellation, shutdown, or completion arrives before it runs. Who can observe or change the intermediate state?

Choose an example that fits the change, or trace a different path.

- **Reverse an order that matters.** If a source read can race a G3 spill, trace both orders. If the read claims the DRAM copy first, can the spill retire it? If retirement wins, can the read still use a valid framework copy? Check which buffer supplies the bytes.
- **Follow the next use.** Have the source admit a MOVE between layer reads, let the copy finish after the protection window, then request the next layer. Verify which peer served it. A successful move and a cache hit alone leave that question open. [Layer-read regression in #225](https://github.com/ai-dynamo/kvcr/blob/4454e1f782befc32d403b4f5b63acbdf3a5e61b7/tests/unit/test_hints_fetch.py#L286-L306)
- **Look for a counterexample to the fix.** When a stalled receiver resumes, both an expired request and a fresh request can be in its socket queue. Run both through a proposed deadline rule. For a safety claim, follow cancellation and quarantine to the first point where the destination can actually be reused.

Choose variations that reach different code or change the outcome. When a decision carries over to the next call, vary one input and check whether the earlier decision still applies. For example, is the source preference scoped to the piece, block, or request? If the PR changes a limit, compare the last accepted value with the first rejected one. If a fallback test could pass with every key missing, have one key return recognizable bytes while another falls back. The same batch can expose cleanup bugs hidden by all-success cases. Use distinct bytes when a wrong pool or rank could otherwise pass.

## Judge the code and tests

For a suspected bug, give the shortest reachable event sequence, expected and actual outcomes, and the user-visible consequence. Try to disprove it by finding the guard or cleanup elsewhere. When a small test can settle a disputed race, drive the real entry point with a fake clock, an event, or controlled transport completion. Check that the fake or synchronization point forces the intended batch or ordering. Bound waits and make sure the test fails if it misses that condition. If confirming it would take a substantial new harness, say which ordering is unverified and name the smallest check that would settle it. A proposed reproducer must use an actor permitted to make the call.

Before enforcing a stronger guarantee, identify which caller needs it and what goes wrong without it. Does the existing contract already allow that outcome? Keep speculative requirements and independent improvements out of the change.

Trace new fields, helpers, and classes to their consumers. Do the names make clear who owns each decision? What behavior or measured benefit would a simpler version lose? Look for state already owned elsewhere or data expanded only to be summarized again. For example, grouped failure reasons already give the count for each reason. For a single-use helper, check whether its name clarifies a decision or isolates a responsibility that would be harder to follow inline.

When a PR adds a queue, timer, or operation class, trace the closest existing operation. Which differences in ownership or lifetime require separate handling? A new message type can often reuse the existing progress loop for completion, deadlines, and shutdown.

For an interface change, check which provider or caller owns the behavior. Which supported implementation needs the proposed fallback? If only a test fake lacks a required method, update the fake. Follow framework-facing APIs, metrics, and messages into the supported consumer release. Check how it handles new imports or unknown values on the affected path.

For each added comment, ask what a maintainer would miss without it. Follow the surrounding class’s convention for shared context, such as a class docstring or one comment above related fields. Keep an inline comment when it explains a constraint specific to that line, such as why a claim must outlive a callback. Use the shortest explanation that preserves the reason.

Compare each new case with existing tests and name the defect it catches. Assert an outcome the caller or component relies on. When a test inspects private state, ask whether the next public operation would expose the same defect. For example, hold a reader, attempt a competing allocation, and verify the reader’s bytes remain intact. If a regression test’s value is disputed, run it against the base or temporarily remove the fix in an isolated checkout. Check that it fails at the intended assertion.

When tests exercise the same path, name the test or setup to remove, the existing test to extend, and the assertion that preserves coverage. Preserve assertions that catch different defects on the same path. A transfer count can catch duplicate submission, while verifying that the slot becomes reusable can catch a leaked claim. Keep distinct failure or ownership paths separate when merging would obscure them. For telemetry labels, consider whether a mapping test covers the behavior.

Start with the diff, existing tests, and CI results for the reviewed head. If a specific question could change the merge verdict, run the smallest test that answers it. Expand only if the result leaves a consequential question open. Distinguish local results, cases exercised by CI, and conclusions from code inspection. When PR size is a concern, break down additions and deletions by source, tests, and docs against the merge base.

For performance, compare work per key, batch, or poll across the common path and the affected fallback. For a scan, check how many entries it visits to serve one key or one pool. For a cache keyed by peer or request, check what bounds its growth as entries go stale. Measure at the boundary of the claim. A claim about submission time includes any conversion, copying, serialization, and cleanup on that path. A native-call benchmark supports a claim about that call alone. Include modes that currently skip the work when weighing a hot-path rewrite.

For a hot-path lock, identify the threads that need it and the update or resource lifetime it protects. Could a single owner serialize the update, or a held reference keep the resource alive through its last use? If the lock is needed, look for owner-only work that can move outside it. Trace what can change after unlock and which bookkeeping must finish before callbacks or shutdown.

Lead with a merge recommendation. A blocker is a reachable contract violation or material regression the PR introduces, exposes, or worsens on a supported path, including opt-in modes. For a fallback the design permits, show a material change in its frequency or cost. Tie each blocker to its consequence, location, and smallest correction or regression check. “No blockers” is a valid verdict.

Check review suggestions against the original requirements and performance goals before implementing them. Preserve established constraints when simplifying code or documentation. Revisit settled decisions when the implementation changes or new evidence warrants it. Avoid another review round solely to choose between equivalent styles.

Report consequential verification gaps. Suggest a cleanup when you can name what it simplifies or which test can absorb the same coverage. If a proposed cut loses coverage, name the behavior it would leave untested. On a re-review, distinguish resolved findings from remaining ones. Return feedback to the requester unless they explicitly ask you to post it.
