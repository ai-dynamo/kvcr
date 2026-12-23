<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Developing KVCR

Before designing a nontrivial change, read the relevant part of the [design overview](docs/design_overview.md). Build on its goals, component responsibilities, and API guarantees. Check the code to see what exists today, and call out any deliberate departure from the intended design.

Use the relevant questions in the [PR review guide](.agents/skills/pr-review/SKILL.md) to shape the change. What must the caller observe? Can the component that already owns the state handle the change? Which existing test could catch a regression?

When exploring a performance improvement, use the [performance exploration guide](.agents/skills/perf-exploration/SKILL.md) to measure candidates and choose which changes to keep.

Once the change works, use the PR review guide to review the diff against its base. An independent review is especially useful when correctness depends on which thread or peer acts first.

If review leads to a fix, replay the scenario that exposed it and check the affected callers and tests. Revisit the wider diff if the fix changes ownership, timing, or behavior across components.

When preparing or updating a PR, use the [PR writing guide](.agents/skills/pr-writing/SKILL.md). Check that the title, description, comments, and public docstrings reflect the final implementation. Keep the design overview focused on intended behavior and architecture.
