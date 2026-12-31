# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Drive the E2E cases and the runner verdict on the CPU.

A fake stack and client answer every request from a script and append the
metrics sample a real worker would log. Each test changes one observation and
names the check that must catch it; these never claim a GPU pass.
"""

import importlib.util
import json
import signal
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

E2E = Path(__file__).parents[2] / "tests" / "e2e"
sys.path.insert(0, str(E2E))

from harness import cases, common, telemetry  # noqa: E402
from harness.client import Response  # noqa: E402
from harness.stack import (  # noqa: E402
    GUARD,
    NON_GUARD,
    RECOVERY_DISABLED,
    Settings,
    Stack,
)

_SPEC = importlib.util.spec_from_file_location(
    "kvcr_e2e_runner_cases", E2E / "run_e2e.py"
)
assert _SPEC is not None and _SPEC.loader is not None
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)

BLOCK = common.BLOCK_SIZE
PAGE = 7340032  # bytes of one KV block of the CI model; any constant works here
PROMPT_TOKENS = 1443  # 22 full blocks and a partial one
BLOCKS = PROMPT_TOKENS // BLOCK
PROMPT_IDS = tuple(range(PROMPT_TOKENS))
COMPLETION = [7, 8, 9]
STORE_FAILURES = telemetry.STORE_FAILURES


def blocks(scope):
    return telemetry.metric(telemetry.TRANSFER_BLOCKS, scope)


def transfer_bytes(scope):
    return telemetry.metric(telemetry.TRANSFER_BYTES, scope)


def fill(count):
    """What a worker logs after it commits `count` blocks into its pool."""
    return {
        blocks(telemetry.LOCAL_FILL): count,
        transfer_bytes(telemetry.LOCAL_FILL): count * PAGE,
        telemetry.duration_count(telemetry.LOCAL_FILL): 1,
        telemetry.TIER_WRITE_BYTES: count * PAGE,
    }


def deliver(count):
    """What a worker logs after it reads `count` blocks back from its pool."""
    return {
        blocks(telemetry.LOCAL_DELIVER): count,
        transfer_bytes(telemetry.LOCAL_DELIVER): count * PAGE,
        telemetry.duration_count(telemetry.LOCAL_DELIVER): 1,
        telemetry.TIER_READ_BYTES: count * PAGE,
    }


def source(count, result="success"):
    """What the source worker logs after it writes `count` blocks for a peer."""
    return {
        blocks(telemetry.SOURCE_WRITE): count,
        transfer_bytes(telemetry.SOURCE_WRITE): count * PAGE,
        telemetry.duration_count(telemetry.TRANSFER): 1,
        telemetry.duration_count(telemetry.SOURCE_WRITE, result): 1,
    }


def target(count, result="success"):
    """What the target worker logs after it receives `count` blocks from a peer."""
    return {
        blocks(telemetry.REMOTE_DELIVER): count,
        telemetry.duration_count(telemetry.REMOTE_DELIVER, result): 1,
        telemetry.TIER_READ_BYTES: count * PAGE,
    }


@dataclass
class Step:
    """One scripted answer: the hit it reports and what each worker logs."""

    cached: int = 0
    logs: dict[int, dict[str, int]] = field(default_factory=dict)
    prompt_ids: tuple[int, ...] = PROMPT_IDS
    status: int = 200
    # Lines the KVCR service of worker 0 logs while it serves this request.
    service: tuple[str, ...] = ()
    text: str | None = None


class Clock:
    """One second per request, so no sample falls into a neighbour's window."""

    def __init__(self):
        self.now = datetime(2026, 9, 25, 10, 0, 0, tzinfo=timezone.utc)
        self.lock = threading.Lock()

    def tick(self):
        with self.lock:
            self.now += timedelta(seconds=1)
            return self.now

    def stamp(self):
        return self.tick().isoformat(timespec="milliseconds")


class FakeWorker:
    def __init__(self, log_path):
        self.log_path = log_path
        log_path.write_text("")


class FakeService:
    name = "kvcr-service-0"

    def __init__(self):
        self.lines = []
        self.running = True

    def log_text(self):
        return "".join(line + "\n" for line in self.lines)

    def alive(self):
        return self.running


def promoted(recovered):
    return (
        "INFO:kvcr.service.guard:KVCR_EVENT guard_promoted guard=0 pool=pool_0 "
        f"recovered_blocks={recovered} agent=KVCR-Guard-x control=0.0.0.0:17771"
    )


def guard_sent(count, result="success"):
    """The line a promoted Guard logs after it writes `count` blocks for a peer."""
    return (
        "DEBUG:kvcr.runtime.core:KVCR_EVENT source_transfer_completed op=7 "
        f"source_op=1 target=KVCR-y blocks={count} bytes={count * PAGE} "
        f"result={result} unserved=-"
    )


class FakeStack:
    served_role = "decode"

    def __init__(self, root, workers=2):
        self.root = root
        self.workers = {i: FakeWorker(root / f"worker-{i}.log") for i in range(workers)}
        self.worker_ids = {i: f"instance-{i}" for i in range(workers)}
        self.settings = SimpleNamespace(mode=GUARD, state_agent=True)
        self.services = {0: FakeService()}
        # What the service of worker 0 logs when its worker dies and when a
        # replacement attaches.
        self.on_kill = [promoted(2 * BLOCKS)]
        self.on_attach = []

    def check_children(self, *names):
        pass

    def pin(self, index):
        return {"worker": self.worker_ids[index]}

    def identity(self, body):
        return common.worker_identity(body, self.served_role)[0]

    def kill_worker(self, index):
        self.workers.pop(index)
        self.services[index].lines += self.on_kill
        return {"worker": f"worker-{index}", "instance_id": self.worker_ids.pop(index)}

    def wait_log(self, child, needle, timeout, count=1):
        if child.log_text().count(needle) < count:
            raise common.ValidationError(
                f"{child.name} did not log {needle!r} within {timeout}s"
            )
        return child.log_text()

    def start_worker(self, index, *, tag=""):
        self.workers[index] = FakeWorker(self.root / f"worker-{index}{tag}.log")
        self.services[index].lines += self.on_attach

    def wait_model(self, client):
        return {}

    def discover_worker(self, client, index):
        self.worker_ids[index] = f"instance-{index}-replacement"
        return self.worker_ids[index]


class FakeClient:
    def __init__(self, stack, clock, script):
        self.stack = stack
        self.clock = clock
        self.script = script
        self.evidence = stack.root
        self.stages = []
        self.log = []

    def completion(self, stage, prompt, *, worker=None, max_tokens=None, **_):
        step = self.script[stage] if stage in self.script else self.script["*"]
        started = self.clock.tick()
        with self.clock.lock:
            self.stages.append(stage)
            self.stack.services[0].lines += step.service
            for index, metrics in step.logs.items():
                stamp = (started + timedelta(milliseconds=250)).isoformat()
                values = ", ".join(f"{name}={value}" for name, value in metrics.items())
                with self.stack.workers[index].log_path.open("a") as log:
                    log.write(
                        f"{stamp} INFO metrics.log: KV Transfer metrics: {values}\n"
                    )
        body = {
            "choices": [{"text": "x", "finish_reason": "length"}],
            "usage": {
                "prompt_tokens": len(step.prompt_ids),
                "prompt_tokens_details": {"cached_tokens": step.cached},
            },
            "nvext": {
                "prompt_token_ids": list(step.prompt_ids),
                "completion_token_ids": COMPLETION,
                "worker_id": {"decode_worker_id": worker, "decode_dp_rank": 0},
            },
        }
        if step.text is not None:
            set_answer(body, step.text)
        return Response(
            stage=stage,
            started_at=started.isoformat(timespec="milliseconds"),
            finished_at=(started + timedelta(milliseconds=500)).isoformat(
                timespec="milliseconds"
            ),
            latency_seconds=0.5,
            http_status=step.status,
            body=body if step.status == 200 else None,
            error=None if step.status == 200 else f"status {step.status}",
            request_file=f"{stage}.request.json",
            response_file=f"{stage}.response.json",
        )


def set_answer(body, text):
    body["choices"][0]["text"] = text
    body["nvext"]["completion_token_ids"] = list(text.encode())


def reference(prompt_ids=PROMPT_IDS, text=None):
    ids = COMPLETION if text is None else text.encode()
    return common.TokenSample(tuple(prompt_ids), tuple(ids), "length")


def context(tmp_path, monkeypatch, script, references=None, **options):
    clock = Clock()
    monkeypatch.setattr(cases, "utc_now", clock.stamp)
    stack = FakeStack(tmp_path)
    client = FakeClient(stack, clock, script)
    prompts = cases.Prompts("run", cases.room_numbers("run"))
    return cases.Context(
        stack,
        client,
        prompts,
        {**dict.fromkeys(prompts.all(), reference()), **(references or {})},
        index_wait=0,
        telemetry_timeout=0,
        recovery_timeout=0,
        **options,
    )


def failed_checks(result):
    return [check.name for check in result.checks if not check.passed]


# -- TC-01 -------------------------------------------------------------------


READ_BACK = (
    "tc01-dram-w0: hit read back from the KVCR pool (local_deliver covers the hit)"
)


FILLERS_COMMITTED = "tc01 evict: filler blocks were committed into the KVCR pool"


def tc01_script(**changes):
    script = {
        "tc01-cold-w0": Step(0, {0: fill(BLOCKS)}),
        "tc01-reuse-w0": Step(BLOCKS * BLOCK, {0: {blocks(telemetry.LOCAL_FILL): 0}}),
        "tc01-dram-w0": Step(BLOCKS * BLOCK, {0: deliver(BLOCKS)}),
        "*": Step(0, {0: fill(BLOCKS)}),  # eviction fillers
    }
    script.update(changes)
    return script


def test_tc01_passes_and_reads_the_hit_back_from_the_pool(tmp_path, monkeypatch):
    ctx = context(tmp_path, monkeypatch, tc01_script(), tc01_evict_filler=3)
    result = cases.tc01(ctx)
    assert result.status == common.PASS, failed_checks(result)
    stages = ctx.client.stages
    assert stages[:2] == ["tc01-cold-w0", "tc01-reuse-w0"]
    assert sorted(stages[2:-1]) == [f"tc01-evict-filler_{i}" for i in range(3)]
    assert stages[-1] == "tc01-dram-w0"
    names = [check.name for check in result.checks]
    assert any("local_deliver covers the hit" in name for name in names)
    assert result.measurements["dram_window"][blocks(telemetry.LOCAL_DELIVER)] == BLOCKS


def test_tc01_without_fillers_skips_the_read_back(tmp_path, monkeypatch):
    ctx = context(tmp_path, monkeypatch, tc01_script())
    result = cases.tc01(ctx)
    assert result.status == common.PASS, failed_checks(result)
    assert ctx.client.stages == ["tc01-cold-w0", "tc01-reuse-w0"]


@pytest.mark.parametrize(
    "change, failed",
    [
        # The pool returned one block less than the hit: something else served it.
        (
            {"tc01-dram-w0": Step(BLOCKS * BLOCK, {0: deliver(BLOCKS - 1)})},
            [READ_BACK],
        ),
        # The pool tier read fewer bytes than KVCR says it delivered.
        (
            {
                "tc01-dram-w0": Step(
                    BLOCKS * BLOCK,
                    {0: {**deliver(BLOCKS), telemetry.TIER_READ_BYTES: PAGE}},
                )
            },
            ["tc01-dram-w0: local_deliver bytes == kvcr tier read bytes"],
        ),
        # A correct answer that was recomputed is not a read-back.
        (
            {"tc01-dram-w0": Step(0, {0: deliver(0)})},
            [
                "tc01-dram-w0: cache hit is positive and block-aligned",
                READ_BACK,
                "tc01-dram-w0: local_deliver bytes == kvcr tier read bytes",
            ],
        ),
        # The cold request committed nothing into the pool.
        (
            {"tc01-cold-w0": Step(0, {0: fill(0)})},
            ["tc01 store->commit: KVCR local_fill committed blocks after cold request"],
        ),
        # The first request must be cold, or it proves no store.
        (
            {"tc01-cold-w0": Step(BLOCK, {0: fill(BLOCKS)})},
            ["tc01-cold-w0: cold request has 0 cached tokens"],
        ),
        # A store that found no room reaches only vLLM's tiering counter.
        (
            {"tc01-cold-w0": Step(0, {0: {**fill(10), STORE_FAILURES: 2}})},
            ["tc01 store->commit: no positive KVCR failed/partial metrics"],
        ),
        (
            {
                "tc01-dram-w0": Step(
                    BLOCKS * BLOCK,
                    {
                        0: {
                            **deliver(BLOCKS),
                            telemetry.duration_count(
                                telemetry.LOCAL_DELIVER, "failed"
                            ): 1,
                        }
                    },
                )
            },
            ["tc01-dram-w0: no positive KVCR failed/partial metrics"],
        ),
        (
            {"tc01-reuse-w0": Step(0, {0: {blocks(telemetry.LOCAL_FILL): 0}})},
            ["tc01-reuse-w0: cache hit is positive and block-aligned"],
        ),
        (
            {
                "tc01-reuse-w0": Step(
                    BLOCKS * BLOCK,
                    {0: {telemetry.duration_count(telemetry.LOCAL_FILL, "failed"): 1}},
                )
            },
            ["tc01-reuse-w0: no positive KVCR failed/partial metrics"],
        ),
        (
            {"tc01-reuse-w0": Step(BLOCKS * BLOCK, prompt_ids=PROMPT_IDS[:-1])},
            ["tc01-reuse-w0: effective prompt IDs equal reference"],
        ),
        (
            {"*": Step(status=500)},
            [
                "tc01 evict: every filler request succeeded on worker 0",
                FILLERS_COMMITTED,
            ],
        ),
        # No filler block reached the pool.
        ({"*": Step(0, {0: fill(0)})}, [FILLERS_COMMITTED]),
    ],
)
def test_tc01_fails_on_the_check_that_names_the_defect(
    tmp_path, monkeypatch, change, failed
):
    ctx = context(tmp_path, monkeypatch, tc01_script(**change), tc01_evict_filler=3)
    result = cases.tc01(ctx)
    assert result.status == common.FAIL
    assert failed_checks(result) == failed


def test_tc01_waits_for_every_filler_commit_before_the_read_back(tmp_path, monkeypatch):
    ctx = context(tmp_path, monkeypatch, tc01_script(), tc01_evict_filler=3)
    waits = []
    wait_settled = ctx.wait_settled

    def spy(worker, start, scope, enough):
        window = wait_settled(worker, start, scope, enough)
        waits.append((scope, enough, window.blocks(scope)))
        return window

    monkeypatch.setattr(ctx, "wait_settled", spy)
    result = cases.tc01(ctx)
    assert result.status == common.PASS, failed_checks(result)
    # The eviction step waits for the complete blocks of all three fillers
    # together, not for the first commit.
    assert waits == [(telemetry.LOCAL_FILL, 3 * BLOCKS, 3 * BLOCKS)]
    assert (
        result.measurements["dram_eviction"]["filler_local_fill_blocks"] == 3 * BLOCKS
    )


def test_tc01_accepts_fillers_the_engine_stored_only_in_part(tmp_path, monkeypatch):
    """vLLM skips chunks when its host tier has no room; the pool gets the rest."""
    partial = {**fill(BLOCKS - 5), telemetry.ALLOCATION_FAILURES: 1}
    script = tc01_script(**{"*": Step(0, {0: partial})})
    ctx = context(tmp_path, monkeypatch, script, tc01_evict_filler=3)
    result = cases.tc01(ctx)
    assert result.status == common.PASS, failed_checks(result)
    eviction = result.measurements["dram_eviction"]
    assert eviction["filler_local_fill_blocks"] == 3 * (BLOCKS - 5)
    assert eviction["filler_allocation_failures"] == 3


@pytest.mark.parametrize(
    "samples, total, sleeps",
    [
        ([10], 10, 0),  # every block is in: no later sample is needed
        ([4, 6], 10, 1),  # still growing
        ([4, 0], 4, 1),  # a later sample added nothing: settled below `enough`
        ([0, 4, 0], 4, 2),  # nothing yet is not settled
    ],
)
def test_wait_settled_ends_when_the_count_is_reached_or_stops_growing(
    tmp_path, monkeypatch, samples, total, sleeps
):
    ctx = context(tmp_path, monkeypatch, {})
    ctx.telemetry_timeout = 30
    clock = ctx.client.clock
    start = clock.stamp()
    pending = list(samples)
    slept = []

    def log_next(seconds=None):
        # Fails the test instead of spinning when the wait outlasts the script.
        count = pending.pop(0)
        slept.append(seconds)
        with ctx.stack.workers[0].log_path.open("a") as log:
            log.write(
                f"{clock.tick().isoformat()} INFO metrics.log: KV Transfer metrics: "
                f"{blocks(telemetry.LOCAL_FILL)}={count}\n"
            )

    log_next()
    monkeypatch.setattr(cases.time, "sleep", log_next)
    window = ctx.wait_settled(0, start, telemetry.LOCAL_FILL, 10)
    assert window.blocks(telemetry.LOCAL_FILL) == total
    assert len(slept) - 1 == sleeps and not pending


@pytest.mark.parametrize("delivered", [1, 4])
def test_tc01_hybrid_read_back_requires_the_attention_and_state_pages(
    tmp_path, monkeypatch, delivered
):
    script = tc01_script(**{"*": Step(0, {0: fill(2)})})
    script["tc01-reuse-w0"] = Step(576, {0: {blocks(telemetry.LOCAL_FILL): 0}})
    script["tc01-dram-w0"] = Step(576, {0: deliver(delivered)})
    ctx = context(
        tmp_path,
        monkeypatch,
        script,
        tc01_evict_filler=3,
        hit_block_tokens=576,
        ssm_groups=3,
        page_bytes=PAGE,
    )
    for step in script.values():
        step.text = ctx.prompts.rooms["tc01"]
    result = cases.tc01(ctx)
    assert failed_checks(result) == ([] if delivered == 4 else [READ_BACK])


@pytest.mark.parametrize(
    "error, status",
    [(RuntimeError("boom"), common.FAIL), (common.BlockedError("no"), common.BLOCKED)],
)
def test_run_case_keeps_what_the_case_recorded_before_it_stopped(
    tmp_path, monkeypatch, error, status
):
    def stops(ctx):
        result = ctx.open_case("TC-S", "stops half way", "R0")
        result.check("first step", True, "seen")
        result.evidence.append("first.response.json")
        result.measurements["window"] = {"blocks": 3}
        raise error

    monkeypatch.setitem(cases.CASES, "TC-S", stops)
    ctx = context(tmp_path, monkeypatch, {})
    result = cases.run_case("TC-S", ctx)
    assert (result.status, result.title) == (status, "stops half way")
    assert str(error) in result.error and result.finished_at is not None
    assert [(check.name, check.passed) for check in result.checks] == [
        ("first step", True)
    ]
    assert result.evidence == ["first.response.json"]
    assert result.measurements == {"window": {"blocks": 3}}


def test_run_case_does_not_reuse_the_result_of_the_previous_case(tmp_path, monkeypatch):
    def before_any_result(_ctx):
        raise RuntimeError("early")

    monkeypatch.setitem(cases.CASES, "TC-E", before_any_result)
    ctx = context(tmp_path, monkeypatch, tc01_script())
    assert cases.run_case("TC-01", ctx).status == common.PASS
    result = cases.run_case("TC-E", ctx)
    assert (result.case, result.status, result.checks) == ("TC-E", common.FAIL, [])


def test_tc01_stops_when_the_request_reaches_the_wrong_worker(tmp_path, monkeypatch):
    ctx = context(tmp_path, monkeypatch, tc01_script(), tc01_evict_filler=3)
    ctx.stack.worker_ids[0] = "replaced"
    monkeypatch.setattr(ctx.stack, "pin", lambda index: {"worker": "instance-0"})
    result = cases.tc01(ctx)
    assert result.status == common.FAIL
    assert failed_checks(result) == ["tc01-cold-w0: served by worker 0"]
    assert ctx.client.stages == ["tc01-cold-w0"]


# -- TC-02 -------------------------------------------------------------------

SHARED = 11 * BLOCK + 17  # tokens the partial prompt shares with the seeded one
HELD = SHARED // BLOCK
PARTIAL_IDS = PROMPT_IDS[:SHARED] + tuple(
    range(50_000, 50_000 + PROMPT_TOKENS - SHARED)
)
ALLOCATED = telemetry.metric(telemetry.STATE, "local_g2_allocated_slots")
PINNED = telemetry.metric(telemetry.STATE, "pinned_keys")
LOAD_FAILURES = "vllm:kv_offload_tiering_promotion_job_failures:('1:kvcr',)"


def partial_step(count, prompt_ids=PARTIAL_IDS, *, block=BLOCK, ssm_groups=0):
    pages = count + ssm_groups
    return Step(
        count * block,
        {0: source(pages, "partial"), 1: target(pages, "partial")},
        prompt_ids,
    )


def tc02_script(*, block=BLOCK, ssm_groups=0, **changes):
    full = (PROMPT_TOKENS - 1) // block
    shared = SHARED // block
    script = {
        "tc02-seed-full-w0": Step(0, {0: fill(full + ssm_groups)}),
        "tc02-partial-w1": partial_step(shared, block=block, ssm_groups=ssm_groups),
        "tc02-partial-again-w1": Step(full * block, prompt_ids=PARTIAL_IDS),
        "tc02-partial-w0": Step(shared * block, prompt_ids=PARTIAL_IDS),
        "tc02-present-w1": Step(full * block, {1: target(full - shared + ssm_groups)}),
        "tc02-absent-w1": Step(
            0,
            {0: {ALLOCATED: 44, PINNED: 0}, 1: {blocks(telemetry.REMOTE_DELIVER): 0}},
        ),
    }
    script.update(changes)
    return script


def run_tc02(tmp_path, monkeypatch, script, partial_ids=PARTIAL_IDS):
    ctx = context(
        tmp_path,
        monkeypatch,
        script,
        references={"tc02_partial": reference(partial_ids)},
    )
    return cases.tc02(ctx), ctx


def test_tc02_passes_when_worker_1_reads_the_whole_prefix_from_worker_0(
    tmp_path, monkeypatch
):
    result, ctx = run_tc02(tmp_path, monkeypatch, tc02_script())
    assert result.status == common.PASS, failed_checks(result)
    assert ctx.client.stages == list(tc02_script())
    assert result.measurements["tc02_partial_shared_prefix_tokens"] == SHARED


def test_tc02_seeded_hybrid_rejects_one_block_when_bare_reused_two(
    tmp_path, monkeypatch
):
    block, groups = 256, 3
    script = tc02_script(block=block, ssm_groups=groups)
    script["tc02-seed-prefix-w0"] = Step(0, {0: fill(2 + groups)})
    script["tc02-seed-full-w0"].cached = 2 * block
    script["tc02-partial-w1"] = partial_step(1, block=block, ssm_groups=groups)
    ctx = context(
        tmp_path,
        monkeypatch,
        script,
        references={"tc02_p1": reference(), "tc02_partial": reference(PARTIAL_IDS)},
        tc02_seed_prefix=True,
        hit_block_tokens=block,
        ssm_groups=groups,
        engine_cached={"tc02_partial": [2 * block, 5 * block]},
    )
    for step in script.values():
        step.text = ctx.prompts.rooms["tc02_full"]
    script["tc02-seed-prefix-w0"].text = None
    script["tc02-absent-w1"].text = ctx.prompts.rooms["tc02_absent"]
    result = cases.tc02(ctx)
    assert failed_checks(result) == ["tc02-partial-w1: cached tokens match bare engine"]


def test_tc02_accepts_the_signals_of_an_expected_partial_delivery(
    tmp_path, monkeypatch
):
    # A partial delivery leaves a failed load job on the target and a failed
    # pin wait on the source; neither is a defect in the partial step.
    pin_wait = telemetry.duration_count("framework_pin_wait", "failed")
    step = Step(
        HELD * BLOCK,
        {
            0: {**source(HELD, "partial"), pin_wait: 1},
            1: {**target(HELD, "partial"), LOAD_FAILURES: 1},
        },
        PARTIAL_IDS,
    )
    result, _ = run_tc02(
        tmp_path, monkeypatch, tc02_script(**{"tc02-partial-w1": step})
    )
    assert result.status == common.PASS, failed_checks(result)


@pytest.mark.parametrize(
    "change, failed",
    [
        # Only 2 of the 11 shared blocks arrived; the telemetry agrees with the hit.
        (
            {"tc02-partial-w1": partial_step(2)},
            ["tc02-partial-w1: hit covers the whole shared prefix"],
        ),
        # A hit past the shared prefix would be data of another prompt.
        (
            {"tc02-partial-w1": partial_step(HELD + 1)},
            [
                "tc02-partial-w1: cache hit is positive and block-aligned",
                "tc02-partial-w1: hit covers the whole shared prefix",
            ],
        ),
        # A failed store on the source is not one of the expected partial signals.
        (
            {
                "tc02-partial-w1": Step(
                    HELD * BLOCK,
                    {
                        0: {**source(HELD, "partial"), STORE_FAILURES: 1},
                        1: target(HELD, "partial"),
                    },
                    PARTIAL_IDS,
                )
            },
            ["tc02 partial deliver: no unexpected KVCR failed/partial metrics"],
        ),
        # Worker 1 holds 11 blocks; 1 delivered block cannot explain a 22-block hit.
        (
            {"tc02-present-w1": Step(BLOCKS * BLOCK, {1: target(1)})},
            ["tc02-present-w1: remaining blocks delivered from worker 0 via KVCR"],
        ),
        # Worker 1 must not fetch again a block it already holds.
        (
            {"tc02-present-w1": Step(BLOCKS * BLOCK, {1: target(BLOCKS - HELD + 1)})},
            ["tc02-present-w1: remaining blocks delivered from worker 0 via KVCR"],
        ),
        (
            {
                "tc02-present-w1": Step(
                    (BLOCKS - 1) * BLOCK, {1: target(BLOCKS - 1 - HELD)}
                )
            },
            ["tc02-present-w1: hit covers the whole seeded prefix"],
        ),
        (
            {
                "tc02-absent-w1": Step(
                    0,
                    {
                        0: {ALLOCATED: 44, PINNED: 0},
                        1: {blocks(telemetry.REMOTE_DELIVER): 3},
                    },
                )
            },
            ["tc02-absent-w1: no remote delivery for a miss"],
        ),
        (
            {"tc02-absent-w1": Step(0, {0: {ALLOCATED: 44, PINNED: 2}})},
            ["tc02 release: source framework pins released after delivery"],
        ),
        (
            {"tc02-absent-w1": Step(0, {0: {ALLOCATED: 0, PINNED: 0}})},
            ["tc02 release: source pool still holds committed blocks after delivery"],
        ),
    ],
)
def test_tc02_fails_on_the_check_that_names_the_defect(
    tmp_path, monkeypatch, change, failed
):
    result, _ = run_tc02(tmp_path, monkeypatch, tc02_script(**change))
    assert result.status == common.FAIL
    assert failed_checks(result) == failed


@pytest.mark.parametrize(
    "change, failed",
    [
        (
            {"tc02-partial-w1": Step(0, prompt_ids=PARTIAL_IDS)},
            [
                "tc02-partial-w1: cache hit is positive and block-aligned",
                "tc02-partial-w1: hit covers the whole shared prefix",
            ],
        ),
        (
            {"tc02-present-w1": Step(0)},
            [
                "tc02-present-w1: cache hit is positive and block-aligned",
                "tc02-present-w1: hit covers the whole seeded prefix",
            ],
        ),
    ],
)
def test_tc02_does_not_wait_for_the_delivery_of_a_hit_of_zero_blocks(
    tmp_path, monkeypatch, change, failed
):
    ctx = context(
        tmp_path,
        monkeypatch,
        tc02_script(**change),
        references={"tc02_partial": reference(PARTIAL_IDS)},
    )
    unsatisfied = []
    wait_window = ctx.wait_window

    def spy(worker, start, predicate, **options):
        window = wait_window(worker, start, predicate, **options)
        if not predicate(window):
            unsatisfied.append((worker, start))
        return window

    monkeypatch.setattr(ctx, "wait_window", spy)
    result = cases.tc02(ctx)
    # The hit check fails the case; no wait is left that only the telemetry
    # timeout could end, and what the workers logged is still recorded.
    assert failed_checks(result) == failed
    assert unsatisfied == []
    stage = next(iter(change)).removeprefix("tc02-").removesuffix("-w1")
    assert f"tc02 {stage} deliver" in result.measurements


def test_tc02_keeps_the_shared_prefix_as_held_after_a_shorter_partial_hit(
    tmp_path, monkeypatch
):
    # Worker 1 got 2 of the 11 shared blocks delivered and computed the other 9,
    # so the seeded prompt then needs only the blocks past the shared prefix.
    script = tc02_script(**{"tc02-partial-w1": partial_step(2)})
    result, _ = run_tc02(tmp_path, monkeypatch, script)
    assert failed_checks(result) == [
        "tc02-partial-w1: hit covers the whole shared prefix"
    ]
    present = "tc02-present-w1: remaining blocks delivered from worker 0 via KVCR"
    detail = next(check.detail for check in result.checks if check.name == present)
    assert f"remote_deliver blocks={BLOCKS - HELD}" in detail
    assert f"blocks already on worker 1={HELD}" in detail


def test_tc02_fails_when_the_partial_prompt_shares_the_whole_seeded_prompt(
    tmp_path, monkeypatch
):
    # Broken prompt geometry: nothing is left that only worker 0 holds.
    whole = BLOCKS * BLOCK + 12
    ids = PROMPT_IDS[:whole] + tuple(range(50_000, 50_000 + PROMPT_TOKENS - whole))
    script = tc02_script(
        **{
            "tc02-partial-w1": partial_step(BLOCKS, ids),
            "tc02-partial-again-w1": Step(BLOCKS * BLOCK, prompt_ids=ids),
            "tc02-partial-w0": Step(BLOCKS * BLOCK, prompt_ids=ids),
            "tc02-present-w1": Step(BLOCKS * BLOCK, {1: target(0)}),
        }
    )
    result, _ = run_tc02(tmp_path, monkeypatch, script, ids)
    assert failed_checks(result) == [
        "tc02-partial-w1: hit covers fewer blocks than the seeded prompt"
    ]


def test_a_hit_of_zero_blocks_is_never_covered_by_a_delivery(tmp_path, monkeypatch):
    ctx = context(tmp_path, monkeypatch, {})
    assert not ctx.delivery_covers(0, 0)
    assert ctx.delivery_covers(BLOCKS, BLOCKS)
    assert not ctx.delivery_covers(BLOCKS + 1, BLOCKS)


# -- TC-03 -------------------------------------------------------------------


TRANSFER_03 = "tc03 transfer: "


def tc03_script(**changes):
    script = {
        "tc03-seed-w0": Step(0, {0: fill(BLOCKS)}),
        "tc03-hinted-w1": Step(BLOCKS * BLOCK, {0: source(BLOCKS), 1: target(BLOCKS)}),
        "tc03-isolated-w1": Step(0),
    }
    script.update(changes)
    return script


def hinted(cached_blocks, worker_0, worker_1):
    return {"tc03-hinted-w1": Step(cached_blocks * BLOCK, {0: worker_0, 1: worker_1})}


def test_tc03_passes_when_the_hinted_request_gets_the_whole_prefix(
    tmp_path, monkeypatch
):
    ctx = context(tmp_path, monkeypatch, tc03_script())
    result = cases.tc03(ctx)
    assert result.status == common.PASS, failed_checks(result)
    assert sorted(ctx.client.stages) == sorted(tc03_script())


@pytest.mark.parametrize(
    "change, failed",
    [
        # A delivery of 3 of 22 blocks, with telemetry that matches the hit.
        (
            hinted(3, source(3), target(3)),
            ["tc03-hinted-w1: hit covers the whole seeded prefix"],
        ),
        (
            {"tc03-hinted-w1": Step(0)},
            [
                "tc03-hinted-w1: cache hit is positive and block-aligned",
                "tc03-hinted-w1: hit covers the whole seeded prefix",
            ],
        ),
        (
            hinted(BLOCKS, source(BLOCKS + 1), target(BLOCKS + 1)),
            [TRANSFER_03 + "target remote_deliver pages cover the cached blocks"],
        ),
        (
            hinted(
                BLOCKS,
                {**source(BLOCKS), blocks(telemetry.SOURCE_WRITE): BLOCKS + 1},
                target(BLOCKS),
            ),
            [
                TRANSFER_03
                + "source source_write blocks == target remote_deliver blocks"
            ],
        ),
        (
            hinted(
                BLOCKS,
                {
                    **source(BLOCKS),
                    transfer_bytes(telemetry.SOURCE_WRITE): (BLOCKS - 1) * PAGE,
                },
                target(BLOCKS),
            ),
            [TRANSFER_03 + "source bytes == target tier read bytes"],
        ),
        # Where the whole prefix is expected, a partial delivery is a failure.
        (
            hinted(BLOCKS, source(BLOCKS), target(BLOCKS, "partial")),
            [
                TRANSFER_03 + "transfer/source_write/remote_deliver successes recorded",
                TRANSFER_03 + "no unexpected KVCR failed/partial metrics",
            ],
        ),
        (
            hinted(
                BLOCKS,
                {
                    **source(BLOCKS),
                    telemetry.duration_count(telemetry.SOURCE_WRITE, "partial"): 1,
                },
                target(BLOCKS),
            ),
            [TRANSFER_03 + "no unexpected KVCR failed/partial metrics"],
        ),
        # Hints are request-scoped: the fresh request must not get a hit.
        (
            {"tc03-isolated-w1": Step(BLOCK)},
            ["tc03-isolated-w1: cold request has 0 cached tokens"],
        ),
        (
            {
                "tc03-seed-w0": Step(
                    0, {0: fill(BLOCKS), 1: {blocks(telemetry.REMOTE_DELIVER): 5}}
                )
            },
            ["tc03: target worker 1 is cold for this prefix"],
        ),
        (
            {"tc03-seed-w0": Step(0, {0: {**fill(BLOCKS), STORE_FAILURES: 1}})},
            ["tc03 source commits prefix: no positive KVCR failed/partial metrics"],
        ),
    ],
)
def test_tc03_fails_on_the_check_that_names_the_defect(
    tmp_path, monkeypatch, change, failed
):
    ctx = context(tmp_path, monkeypatch, tc03_script(**change))
    result = cases.tc03(ctx)
    assert result.status == common.FAIL
    assert failed_checks(result) == failed


# -- TC-04 -------------------------------------------------------------------

SERVED = "tc04-guard-served-w1"
PRESERVED = "tc04-preserved-w0-replacement"
SINGLE_OWNER = "tc04: replacement attached without a second promotion (single owner)"


def guard_served(count=BLOCKS, lines=None):
    return Step(
        count * BLOCK,
        {1: target(count)},
        service=(guard_sent(count),) if lines is None else lines,
    )


def tc04_script(**changes):
    script = {
        "tc04-protect-w0": Step(0, {0: fill(BLOCKS)}),
        "tc04-protect-second-w0": Step(0, {0: fill(BLOCKS)}),
        SERVED: guard_served(),
        "tc04-guard-served-second-w1": guard_served(),
        PRESERVED: Step(BLOCKS * BLOCK, {0: deliver(BLOCKS)}),
        "tc04-fresh-w0-replacement": Step(0, {0: fill(BLOCKS)}),
    }
    script.update(changes)
    return script


def test_tc04_passes_and_reads_the_preserved_prefix_before_new_data(
    tmp_path, monkeypatch
):
    ctx = context(tmp_path, monkeypatch, tc04_script())
    result = cases.tc04(ctx)
    assert result.status == common.PASS, failed_checks(result)
    # The read-back comes first: a commit into a full pool evicts preserved blocks.
    assert ctx.client.stages == list(tc04_script())
    assert result.measurements["guard_recovered_blocks"] == 2 * BLOCKS
    assert result.measurements["committed_blocks_before_failure"] == 2 * BLOCKS
    assert ctx.stack.worker_ids[0] == "instance-0-replacement"
    assert (tmp_path / "TC-04.kill.json").exists()


def test_tc04_is_blocked_outside_guard_mode(tmp_path, monkeypatch):
    ctx = context(tmp_path, monkeypatch, tc04_script())
    ctx.stack.settings.mode = NON_GUARD
    result = cases.run_case("TC-04", ctx)
    assert result.status == common.BLOCKED and ctx.client.stages == []


def test_tc04_is_blocked_without_the_state_agent(tmp_path, monkeypatch):
    # No state agent, no hint for the blocks the Guard holds: the takeover
    # cannot be shown, which is a missing precondition and not a KVCR defect.
    ctx = context(tmp_path, monkeypatch, tc04_script())
    ctx.stack.settings.state_agent = False
    result = cases.run_case("TC-04", ctx)
    assert result.status == common.BLOCKED and ctx.client.stages == []
    assert "kv_state_agent" in result.error
    assert result.title == "Guard protection, takeover, re-attach"


def test_tc04_does_not_wait_for_the_delivery_of_a_hit_of_zero_blocks(
    tmp_path, monkeypatch
):
    ctx = context(tmp_path, monkeypatch, tc04_script(**{SERVED: Step(0)}))
    unsatisfied = []
    wait_window = ctx.wait_window

    def spy(worker, start, predicate, **options):
        window = wait_window(worker, start, predicate, **options)
        if not predicate(window):
            unsatisfied.append((worker, start))
        return window

    monkeypatch.setattr(ctx, "wait_window", spy)
    result = cases.tc04(ctx)
    assert f"{SERVED}: cache hit is positive and block-aligned" in failed_checks(result)
    assert unsatisfied == []
    assert "guard_served_window_1" in result.measurements


@pytest.mark.parametrize(
    "change, failed",
    [
        # As in CI before the read-back moved: 21 of 22 blocks came from the pool.
        (
            {PRESERVED: Step((BLOCKS - 1) * BLOCK, {0: deliver(BLOCKS - 1)})},
            [f"{PRESERVED}: hit covers the whole preserved prefix"],
        ),
        (
            {PRESERVED: Step(BLOCKS * BLOCK, {0: deliver(BLOCKS - 1)})},
            [
                f"{PRESERVED}: preserved blocks read back from the reclaimed pool "
                "(local_deliver covers the hit)"
            ],
        ),
        (
            {
                PRESERVED: Step(
                    BLOCKS * BLOCK,
                    {0: {**deliver(BLOCKS), telemetry.TIER_READ_BYTES: PAGE}},
                )
            },
            [f"{PRESERVED}: local_deliver bytes == kvcr tier read bytes"],
        ),
        (
            {
                PRESERVED: Step(
                    BLOCKS * BLOCK,
                    {
                        0: {
                            **deliver(BLOCKS),
                            telemetry.duration_count(
                                telemetry.LOCAL_DELIVER, "failed"
                            ): 1,
                        }
                    },
                )
            },
            [f"{PRESERVED}: no positive KVCR failed/partial metrics"],
        ),
        # The Guard served 3 of 22 blocks; its log and worker 1 agree on that.
        (
            {SERVED: guard_served(3)},
            [f"{SERVED}: hit covers the whole preserved prefix"],
        ),
        (
            {
                SERVED: Step(
                    BLOCKS * BLOCK,
                    {1: target(BLOCKS - 1)},
                    service=(guard_sent(BLOCKS - 1),),
                )
            },
            [f"{SERVED}: Guard-served blocks delivered to worker 1 (remote_deliver)"],
        ),
        # Worker 1 read more bytes than the Guard sent.
        (
            {SERVED: guard_served(lines=(guard_sent(BLOCKS - 1),))},
            [f"{SERVED}: Guard source bytes == worker 1 tier read bytes"],
        ),
        # The Guard logged no transfer: something else answered the hit.
        (
            {SERVED: guard_served(lines=())},
            [f"{SERVED}: Guard source bytes == worker 1 tier read bytes"],
        ),
        (
            {SERVED: guard_served(lines=(guard_sent(BLOCKS, "failed"),))},
            [f"{SERVED}: Guard source bytes == worker 1 tier read bytes"],
        ),
        (
            {
                SERVED: Step(
                    BLOCKS * BLOCK,
                    {
                        1: {
                            **target(BLOCKS),
                            telemetry.duration_count(
                                telemetry.REMOTE_DELIVER, "partial"
                            ): 1,
                        }
                    },
                    service=(guard_sent(BLOCKS),),
                )
            },
            [f"{SERVED}: no positive KVCR failed/partial metrics while Guard served"],
        ),
        (
            {"tc04-fresh-w0-replacement": Step(BLOCK, {0: fill(BLOCKS)})},
            ["tc04-fresh-w0-replacement: cold request has 0 cached tokens"],
        ),
    ],
)
def test_tc04_fails_on_the_check_that_names_the_defect(
    tmp_path, monkeypatch, change, failed
):
    ctx = context(tmp_path, monkeypatch, tc04_script(**change))
    result = cases.tc04(ctx)
    assert result.status == common.FAIL
    assert failed_checks(result) == failed


def tc04_with_stack(tmp_path, monkeypatch, prepare):
    ctx = context(tmp_path, monkeypatch, tc04_script())
    prepare(ctx.stack)
    return cases.run_case("TC-04", ctx)


def test_tc04_fails_when_the_guard_recovers_fewer_blocks_than_were_committed(
    tmp_path, monkeypatch
):
    def prepare(stack):
        stack.on_kill = [promoted(2 * BLOCKS - 1)]

    result = tc04_with_stack(tmp_path, monkeypatch, prepare)
    assert failed_checks(result) == ["tc04: Guard recovered the committed blocks"]


def test_tc04_fails_when_the_guard_never_promotes(tmp_path, monkeypatch):
    def prepare(stack):
        stack.on_kill = []

    result = tc04_with_stack(tmp_path, monkeypatch, prepare)
    assert result.status == common.FAIL
    assert "did not log 'KVCR_EVENT guard_promoted'" in result.error


def test_tc04_fails_when_the_service_dies_with_its_worker(tmp_path, monkeypatch):
    def prepare(stack):
        kill = stack.kill_worker

        def kill_both(index):
            stack.services[index].running = False
            return kill(index)

        stack.kill_worker = kill_both

    result = tc04_with_stack(tmp_path, monkeypatch, prepare)
    assert failed_checks(result) == [
        "tc04: service kept running and promoted its Guard after engine death",
        SINGLE_OWNER,
    ]


@pytest.mark.parametrize(
    "line",
    [
        promoted(2 * BLOCKS),  # a second promotion: two owners of one pool
        f"WARNING:kvcr.service.guard:{RECOVERY_DISABLED}; claimable but cold",
    ],
)
def test_tc04_fails_when_the_replacement_does_not_take_the_pool_back_cleanly(
    tmp_path, monkeypatch, line
):
    def prepare(stack):
        stack.on_attach = [line]

    result = tc04_with_stack(tmp_path, monkeypatch, prepare)
    assert failed_checks(result) == [SINGLE_OWNER]


def test_tc04_fails_when_recovery_is_disabled_before_the_failure(tmp_path, monkeypatch):
    def prepare(stack):
        stack.services[0].lines.append(
            f"WARNING:kvcr.service.guard:{RECOVERY_DISABLED}"
        )

    result = tc04_with_stack(tmp_path, monkeypatch, prepare)
    assert failed_checks(result) == [
        "tc04: warm recovery still enabled before failure",
        SINGLE_OWNER,
    ]


class RecordingWorker:
    name = "worker-0"
    pid = 4242
    stopped = False

    def __init__(self):
        self.signals = []
        self.process = SimpleNamespace(wait=lambda timeout: -9)

    def signal_group(self, number):
        self.signals.append(number)
        return True


def test_kill_worker_sends_sigkill_and_retires_the_instance_id(tmp_path):
    stack = Stack(Settings(model="m", output=tmp_path, mode=GUARD), tmp_path / "s")
    worker = RecordingWorker()
    stack.workers[0] = worker
    stack.worker_ids[0] = "old"
    report = stack.kill_worker(0)
    assert worker.signals == [signal.SIGKILL] and worker.stopped
    assert stack.workers == {} and stack.worker_ids == {}
    assert stack.retired_ids == {"old"}
    assert (report["worker"], report["pid"], report["instance_id"]) == (
        "worker-0",
        4242,
        "old",
    )


# -- runner verdict ----------------------------------------------------------


def make_runner(tmp_path, monkeypatch, *extra):
    run = runner.Runner(
        runner.arguments(
            ["--output-dir", str(tmp_path / "out"), "--cases", "TC-01", *extra]
        )
    )
    monkeypatch.setattr(runner, "provenance", lambda _args: {})
    monkeypatch.setattr(run.stack, "preflight", lambda: {})
    monkeypatch.setattr(run, "reference_phase", lambda: None)
    monkeypatch.setattr(run, "stack_phase", lambda: None)
    return run


def record(run, status):
    return lambda _client: run.result["cases"].append(
        {"case": "TC-01", "title": "t", "status": status, "checks": []}
    )


@pytest.mark.parametrize(
    "status, extra, exit_code",
    [
        ("PASS", [], 0),
        ("FAIL", [], 1),
        ("BLOCKED", [], 1),
        ("BLOCKED", ["--allow-blocked"], 0),
    ],
)
def test_run_status_and_exit_follow_the_cases(
    tmp_path, monkeypatch, status, extra, exit_code
):
    run = make_runner(tmp_path, monkeypatch, *extra)
    monkeypatch.setattr(run, "cases_phase", record(run, status))
    assert run.run() == exit_code
    assert run.result["status"] == status
    saved = json.loads((tmp_path / "out" / "result.json").read_text())
    assert saved["status"] == status and saved["missing_cases"] == []


def test_run_fails_when_a_selected_case_did_not_run(tmp_path, monkeypatch):
    run = make_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(run, "cases_phase", lambda _client: None)
    assert run.run() == 1
    assert run.result["status"] == "FAIL" and run.result["missing_cases"] == ["TC-01"]


def test_run_fails_on_a_cleanup_error_after_passing_cases(tmp_path, monkeypatch):
    run = make_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(run, "cases_phase", record(run, "PASS"))

    def cleanup():
        raise RuntimeError("left a process behind")

    monkeypatch.setattr(run.stack, "cleanup", cleanup)
    assert run.run() == 1
    assert run.result["status"] == "FAIL"
    assert run.result["cleanup_error"] == "left a process behind"


def test_run_reports_blocked_for_every_case_when_the_stack_is_blocked(
    tmp_path, monkeypatch
):
    run = make_runner(tmp_path, monkeypatch)

    def blocked():
        raise common.BlockedError("needs Linux 6.5")

    monkeypatch.setattr(run, "reference_phase", blocked)
    assert run.run() == 1
    assert run.result["status"] == "BLOCKED"
    assert [(c["case"], c["error"]) for c in run.result["cases"]] == [
        ("TC-01", "needs Linux 6.5")
    ]


def test_cases_phase_hands_the_run_options_to_every_case(tmp_path, monkeypatch):
    run = runner.Runner(
        runner.arguments(
            [
                "--output-dir",
                str(tmp_path / "out"),
                "--cases",
                "TC-01,TC-04",
                "--recovery-timeout",
                "77",
                "--telemetry-timeout",
                "9",
                "--index-wait",
                "3",
                "--tc01-evict-filler",
                "5",
            ]
        )
    )
    seen = []

    def run_case(name, ctx):
        seen.append(
            (
                name,
                ctx.recovery_timeout,
                ctx.telemetry_timeout,
                ctx.index_wait,
                ctx.tc01_evict_filler,
            )
        )
        result = common.CaseResult(name, name, "")
        result.check("ran", True)
        result.finish()
        return result

    monkeypatch.setattr(runner, "run_case", run_case)
    run.cases_phase(SimpleNamespace(log=[]))
    assert seen == [("TC-01", 77, 9, 3, 5), ("TC-04", 77, 9, 3, 5)]
    assert [case["status"] for case in run.result["cases"]] == ["PASS", "PASS"]


# -- reference phase ---------------------------------------------------------


class ReferenceWorker:
    name = "worker-0-reference"

    def __init__(self, log):
        self.log = log

    def log_text(self):
        return self.log


def reference_runner(
    tmp_path,
    monkeypatch,
    *,
    command,
    log="engine ready\n",
    flip=False,
    answers=(),
    chat_template="<user>{}</user><assistant>",
    case="TC-01",
    extra=(),
):
    """A runner whose reference engine is a fake launched with `command`.

    `run.started` lists the model fetch and the engines in the order they start.
    """
    run = runner.Runner(
        runner.arguments(
            ["--output-dir", str(tmp_path / "out"), "--cases", case, *extra]
        )
    )
    tokenizer = SimpleNamespace(
        chat_template=chat_template,
        apply_chat_template=lambda messages, **_: chat_template.format(
            messages[0]["content"]
        ),
        encode=lambda text: [1, 2],
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)
        ),
    )
    stack = run.stack
    worker = ReferenceWorker(log)
    run.started = []

    def start_worker(index, *, kvcr, tag):
        assert (kvcr, tag) == (False, "-reference")
        run.started.append(f"worker-{index}")
        common.save_json(
            stack.evidence / f"{worker.name}.launch.json", {"command": command}
        )
        return worker

    monkeypatch.setattr(stack, "start_frontend", lambda port, name: None)
    monkeypatch.setattr(stack, "fetch_model", lambda: run.started.append("fetch"))
    monkeypatch.setattr(stack, "start_worker", start_worker)
    monkeypatch.setattr(stack, "wait_model", lambda client: {})
    monkeypatch.setattr(stack, "discover_worker", lambda client, index: "instance-0")
    monkeypatch.setattr(stack, "stop", lambda *children: [])
    monkeypatch.setattr(stack, "reset_discovery", lambda: None)

    class Client:
        def __init__(self, *_args, **_kwargs):
            self.calls = 0

        def completion(self, stage, prompt, **_):
            self.calls += 1
            completion = [7, 8, 9 + self.calls] if flip else COMPLETION
            body = {
                "choices": [{"text": "x", "finish_reason": "length"}],
                "usage": {"prompt_tokens_details": {"cached_tokens": 0}},
                "nvext": {
                    "prompt_token_ids": [1, 2],
                    "completion_token_ids": completion,
                },
            }
            if answers:
                set_answer(body, answers[self.calls - 1])
            return Response(stage, "", "", 0.0, 200, body, None, "", "")

    monkeypatch.setattr(runner, "Client", Client)
    return run


BARE = ["python", "-m", "dynamo.vllm", "--model", "m"]


@pytest.mark.parametrize("chat_template", [None, "<user>{}</user><assistant>"])
def test_reference_phase_keeps_stable_tokens_of_a_kvcr_free_engine(
    tmp_path, monkeypatch, chat_template
):
    run = reference_runner(
        tmp_path, monkeypatch, command=BARE, chat_template=chat_template
    )
    raw = run.prompts.tc01
    run.reference_phase()
    assert run.prompts.tc01 == (chat_template.format(raw) if chat_template else raw)
    assert run.references == {"tc01": common.TokenSample((1, 2), (7, 8, 9), "length")}
    assert run.result["reference"]["kvcr_disabled_in_launch"] is True
    assert run.started == ["worker-0"]


def test_disagg_reference_phase_fetches_the_model_before_its_two_engines(
    tmp_path, monkeypatch
):
    # Both engines start together; with an empty cache they would race for the
    # blob lock of the model.
    disagg = [
        *("--topology", "disagg", "--gpus", "0,0,1"),
        *("--gpu-memory-utilization", "0.35"),
        *("--external-services", str(tmp_path / "svc"), "--compatibility-digest", "d"),
    ]
    run = reference_runner(tmp_path, monkeypatch, command=BARE, extra=disagg)
    run.reference_phase()
    assert run.started == ["fetch", "worker-0", "worker-2"]
    assert set(run.references) == {"tc01"}


@pytest.mark.parametrize(
    "case, prompts",
    [
        ("TC-02", {"tc02_full", "tc02_partial", "tc02_absent"}),
        ("TC-03", {"tc03", "tc03_isolated"}),
        ("TC-04", {"tc04", "tc04_fresh", "tc04_second"}),
    ],
)
def test_reference_phase_generates_every_prompt_of_the_selected_case(
    tmp_path, monkeypatch, case, prompts
):
    run = reference_runner(tmp_path, monkeypatch, command=BARE, case=case)
    run.reference_phase()
    assert set(run.references) == prompts


@pytest.mark.parametrize(
    "command, log",
    [
        (
            [*BARE, "--kv-transfer-config", '{"kv_connector": "OffloadingConnector"}'],
            "engine ready\n",
        ),
        ([*BARE, "--kv-transfer-config", '{"type": "kvcr"}'], "engine ready\n"),
        (BARE, "INFO KVCR tier attached\n"),
    ],
)
def test_reference_phase_rejects_an_engine_that_is_not_kvcr_free(
    tmp_path, monkeypatch, command, log
):
    run = reference_runner(tmp_path, monkeypatch, command=command, log=log)
    with pytest.raises(common.ValidationError, match="not verified KVCR-free"):
        run.reference_phase()


def test_reference_phase_rejects_unstable_generation(tmp_path, monkeypatch):
    run = reference_runner(tmp_path, monkeypatch, command=BARE, flip=True)
    with pytest.raises(common.ValidationError, match="reference output check failed"):
        run.reference_phase()
    assert run.references == {}


@pytest.mark.parametrize(
    "text, matches",
    [
        ("5436", True),
        ("The key is in room 5436. ", True),
        ("Room 5437", False),
        ("5436 or 5436", False),
        ("5436.0", False),
        ("id5436", False),
        ("5436x", False),
    ],
)
def test_room_matches(text, matches):
    assert cases.room_matches(text, "5436") == matches


@pytest.mark.parametrize("hybrid", [False, True])
def test_room_reference_records_drift_and_uses_the_model_gate(
    tmp_path, monkeypatch, hybrid
):
    run = reference_runner(
        tmp_path, monkeypatch, command=BARE, answers=("5436", "Room 5436.")
    )
    run.prompts = cases.Prompts("tag", rooms={"tc01": "5436"})
    run.args.ssm_groups = 3 if hybrid else 0
    if hybrid:
        run.reference_phase()
    else:
        with pytest.raises(
            common.ValidationError, match="reference output check failed"
        ):
            run.reference_phase()
    checks = run.result["reference"]["output_checks"]["tc01"]
    assert checks["room_match"] and not checks["token_ids_match"]
    assert ("tc01" in run.references) == hybrid


@pytest.mark.parametrize("answer, passes", [("Room 5436.", True), ("5437", False)])
def test_tc02_hybrid_repeat_checks_the_room(tmp_path, monkeypatch, answer, passes):
    stage = "tc02-partial-again-w1"
    block, groups = 576, 3
    script = tc02_script(block=block, ssm_groups=groups)
    for step in script.values():
        step.text = "5436"
    script["tc02-absent-w1"].text = "6789"
    script[stage].text = answer
    rooms = {"tc02_full": "5436", "tc02_partial": "5436", "tc02_absent": "6789"}
    refs = {name: reference(text=room) for name, room in rooms.items()}
    refs["tc02_partial"] = reference(PARTIAL_IDS, "5436")
    ctx = context(
        tmp_path, monkeypatch, script, refs, hit_block_tokens=block, ssm_groups=groups
    )
    ctx.prompts = cases.Prompts("run", rooms=rooms)
    result = cases.tc02(ctx)
    assert result.status == (common.PASS if passes else common.FAIL)
    assert failed_checks(result) == ([] if passes else [f"{stage}: room_match"])
    repeat = result.measurements["output_checks"][stage]
    assert repeat["room_match"] == passes and not repeat["token_ids_match"]
