<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Developing KVCR

Before a nontrivial code change, use the relevant questions in the [PR review guide](.agents/skills/pr-review/SKILL.md) to shape the design. What must the caller observe? Can the component that already owns the state handle the change? Which existing test could catch a regression?

Once the change works, use the same guide to review the diff against its base. An independent review is especially useful when correctness depends on which thread or peer acts first.

If review leads to a fix, replay the scenario that exposed it and check the affected callers and tests. Revisit the wider diff if the fix changes ownership, timing, or behavior across components.
