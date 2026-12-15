# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""E2E test cases TC-01 .. TC-04 from the KVCR test plan v7.

Each case receives the running stack, the reference token samples, and an
evidence directory. A case records checks; the runner derives PASS/FAIL.
BlockedError marks the combination BLOCKED with the missing condition.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime

from .client import Client, Response
from .common import (
    BLOCK_SIZE,
    BlockedError,
    CaseResult,
    TokenSample,
    ValidationError,
    cached_tokens,
    compare_tokens,
    extract_sample,
    utc_now,
)
from .stack import Stack
from .telemetry import (
    ALLOCATION_FAILURES,
    LOCAL_DELIVER,
    LOCAL_FILL,
    TIER_READ_BYTES,
    TIER_WRITE_BYTES,
    Window,
    read_window,
)


@dataclass(frozen=True)
class Prompts:
    """Deterministic prompt texts derived from one recorded run tag."""

    tag: str

    @staticmethod
    def section(tag: str, index: int) -> str:
        return f"{tag} section{index} cache routing data"

    def prefix(self, tag: str, start: int, stop: int) -> str:
        return " ".join(self.section(tag, i) for i in range(start, stop))

    @property
    def tail(self) -> str:
        return " Repeat the first word of this text exactly, then continue the list:"

    @property
    def tc01(self) -> str:
        return self.prefix(self.tag + "a", 0, 80) + self.tail

    def filler(self, index: int) -> str:
        """A never-seen prompt of ~20 full blocks. Enough of them push the
        oldest blocks out of a capped GPU prefix cache; they are generated with
        one token and never compared to a reference."""
        return self.prefix(f"{self.tag}x{index}", 0, 80) + self.tail

    def all(self) -> dict[str, str]:
        return {"tc01": self.tc01}


def parse_iso(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


class Context:
    """Everything a case needs; also the single place that talks to the stack."""

    def __init__(
        self,
        stack: Stack,
        client: Client,
        prompts: Prompts,
        references: dict[str, TokenSample],
        *,
        index_wait: float,
        telemetry_timeout: float,
        hit_block_tokens: int = BLOCK_SIZE,
        tc01_evict_filler: int = 0,
    ) -> None:
        self.stack = stack
        self.client = client
        self.prompts = prompts
        self.references = references
        self.index_wait = index_wait
        self.telemetry_timeout = telemetry_timeout
        # TC-01: filler prompts sent to worker 0 to evict its GPU prefix cache
        # before the read-back request; 0 skips that step.
        self.tc01_evict_filler = tc01_evict_filler
        # Tokens per prefix-cache hit block. 64 (vLLM --block-size) for dense
        # models; hybrid models (Qwen3.5) raise the attention block to 576 so
        # cached_tokens is a multiple of that.
        self.hit_block_tokens = hit_block_tokens
        # Result of the case that is running; see open_case.
        self.current: CaseResult | None = None

    def open_case(self, case: str, title: str, requirement: str) -> CaseResult:
        """Create the result of a case and keep it here, so that run_case can
        still report its checks, evidence and measurements when the case stops
        on an exception."""
        self.current = CaseResult(case, title, requirement)
        return self.current

    # -- request helpers ---------------------------------------------------

    def request(self, stage: str, prompt: str, worker_index: int) -> Response:
        self.stack.check_children()
        worker_id = self.stack.worker_ids[worker_index]
        del worker_id
        return self.client.completion(stage, prompt, **self.stack.pin(worker_index))

    def require_ok(
        self, result: CaseResult, response: Response, worker_index: int
    ) -> bool:
        ok = result.check(
            f"{response.stage}: HTTP 200 with JSON body",
            response.ok,
            response.error or f"status {response.http_status}",
        )
        if not ok:
            return False
        worker = self.stack.identity(response.body or {})
        return result.check(
            f"{response.stage}: served by worker {worker_index}",
            worker == self.stack.worker_ids[worker_index],
            f"{self.stack.served_role}_worker_id={worker}",
        )

    def compare(
        self, result: CaseResult, response: Response, reference_key: str
    ) -> bool:
        if not response.ok or response.body is None:
            return result.check(
                f"{response.stage}: tokens equal reference", False, "no body"
            )
        sample = extract_sample(response.body)
        problems = compare_tokens(self.references[reference_key], sample)
        return result.check(
            f"{response.stage}: tokens equal reference ({reference_key})",
            not problems,
            "; ".join(problems)
            or f"{sample.length} tokens, finish={sample.finish_reason}",
        )

    def cached(self, response: Response) -> int:
        value = cached_tokens(response.body or {})
        if value is None:
            raise ValidationError(f"{response.stage}: response lacks cached_tokens")
        return value

    def check_cold(self, result: CaseResult, response: Response) -> None:
        cached = self.cached(response)
        result.check(
            f"{response.stage}: cold request has 0 cached tokens",
            cached == 0,
            str(cached),
        )

    def check_hit(
        self, result: CaseResult, response: Response, *, max_blocks: int | None = None
    ) -> int:
        cached = self.cached(response)
        block = self.hit_block_tokens
        aligned, detail = hit_verdict(cached, block, max_blocks)
        result.check(
            f"{response.stage}: cache hit is positive and block-aligned",
            aligned,
            detail,
        )
        return cached // block

    # -- telemetry helpers -------------------------------------------------

    def wait_window(
        self,
        worker_index: int,
        start: str,
        predicate,
        *,
        tag: str = "",
    ) -> Window:
        """Poll a worker's log until the summed window satisfies predicate.

        The engine emits one interval sample per logging period; the sample
        that covers a request can arrive several seconds after the response.
        """
        started = parse_iso(start)
        deadline = time.monotonic() + self.telemetry_timeout
        log = self.stack.workers[worker_index].log_path
        result = read_window(log, started)
        while time.monotonic() < deadline:
            result = read_window(log, started)
            if predicate(result):
                break
            time.sleep(1)
        return result

    def wait_settled(
        self, worker_index: int, start: str, scope: str, enough: int
    ) -> Window:
        """Poll a worker's log until the scope's blocks reach `enough` or settle.

        Settled: a later interval sample left a positive block count unchanged,
        so no transfer of that scope is still in flight.
        """
        started = parse_iso(start)
        deadline = time.monotonic() + self.telemetry_timeout
        log = self.stack.workers[worker_index].log_path
        result = read_window(log, started)
        grown = (0, 0)  # the block count and the samples when it last grew
        while time.monotonic() < deadline:
            result = read_window(log, started)
            blocks = result.blocks(scope)
            if blocks >= enough:
                break
            if blocks > grown[0]:
                grown = (blocks, result.samples)
            elif blocks > 0 and result.samples > grown[1]:
                break
            time.sleep(1)
        return result

    def settle(self, worker_index: int, start: str) -> Window:
        """Wait one extra interval so the window includes the request's sample."""
        started = parse_iso(start)
        log = self.stack.workers[worker_index].log_path
        deadline = time.monotonic() + self.telemetry_timeout
        while time.monotonic() < deadline:
            current = read_window(log, started)
            if current.samples >= 2:
                return current
            time.sleep(1)
        return read_window(log, started)

    def local_commit_checks(
        self, result: CaseResult, worker_index: int, start: str, label: str
    ):
        """The cold request's blocks were stored and committed into the KVCR tier."""
        window = self.wait_window(
            worker_index, start, lambda w: w.blocks(LOCAL_FILL) > 0
        )
        fills = window.blocks(LOCAL_FILL)
        result.check(
            f"{label}: KVCR local_fill committed blocks after cold request",
            fills > 0 and window.successes(LOCAL_FILL) >= 1,
            f"local_fill blocks={fills}, successes={window.successes(LOCAL_FILL)}, "
            f"tier write bytes={window.get(TIER_WRITE_BYTES)}",
        )
        result.check(
            f"{label}: no positive KVCR failed/partial metrics",
            not window.peer_failures,
            str(window.peer_failures),
        )
        result.measurements[label] = window.totals
        return window


def hit_verdict(
    cached: int, block: int, max_blocks: int | None = None
) -> tuple[bool, str]:
    """A served prefix counts as a hit only if cached_tokens is a positive
    multiple of the hit block (and within the bound when one is given). A
    correct answer with zero cached tokens is a recomputation, not a recovery.
    """
    aligned = cached > 0 and cached % block == 0
    detail = f"cached_tokens={cached} (block {block})"
    if max_blocks is not None:
        detail += f", upper bound {max_blocks * block}"
        aligned = aligned and cached <= max_blocks * block
    return aligned, detail


# -- cases -------------------------------------------------------------------


def tc01(ctx: Context) -> CaseResult:
    result = ctx.open_case("TC-01", "Integration generation correctness", "R1")
    prompt = ctx.prompts.tc01
    cold = ctx.request("tc01-cold-w0", prompt, 0)
    result.evidence += [cold.request_file, cold.response_file]
    if not ctx.require_ok(result, cold, 0):
        result.finish()
        return result
    ctx.compare(result, cold, "tc01")
    ctx.check_cold(result, cold)
    ctx.local_commit_checks(result, 0, cold.started_at, "tc01 store->commit")
    time.sleep(ctx.index_wait)
    # Warm path: the same prompt again on worker 0. This checks that the output
    # stays equal to the reference when a prefix hit is in play and that KVCR
    # reports no failure; the hit itself normally comes from vLLM's GPU prefix
    # cache, so local_deliver is recorded here and asserted in the read-back
    # step below.
    reuse = ctx.request("tc01-reuse-w0", prompt, 0)
    result.evidence += [reuse.request_file, reuse.response_file]
    reuse_ok = ctx.require_ok(result, reuse, 0)
    if reuse_ok:
        ctx.compare(result, reuse, "tc01")
        ctx.check_hit(result, reuse)
        window = ctx.settle(0, reuse.started_at)
        result.check(
            "tc01-reuse-w0: no positive KVCR failed/partial metrics",
            not window.peer_failures,
            str(window.peer_failures),
        )
        result.measurements["reuse_window"] = window.totals
        result.measurements["reuse_kvcr_local_deliver_blocks"] = window.blocks(
            LOCAL_DELIVER
        )
    if reuse_ok and ctx.tc01_evict_filler > 0:
        tc01_read_back(ctx, result, prompt)
    result.finish()
    return result


def tc01_read_back(ctx: Context, result: CaseResult, prompt: str) -> None:
    """Evict worker 0's GPU prefix cache, then request the TC-01 prompt again.

    With the GPU cache gone, vLLM's lookup misses and the KVCR connector has
    to deliver the committed blocks from its DRAM pool (local_deliver). This is
    the same-worker read path; the warm request above cannot show it because
    the GPU prefix cache answers first. The filler count comes from
    --tc01-evict-filler and must exceed the GPU cache (see
    --num-gpu-blocks-override) while staying below the KVCR pool, or the pool
    evicts the TC-01 blocks too.
    """
    fillers = [
        (f"filler_{i}", ctx.prompts.filler(i)) for i in range(ctx.tc01_evict_filler)
    ]
    evict_start = utc_now()
    pin = ctx.stack.pin(0)

    def one(item: tuple[str, str]) -> Response:
        name, text = item
        return ctx.client.completion(f"tc01-evict-{name}", text, max_tokens=1, **pin)

    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(one, fillers))
    filler_tokens = [
        ((r.body or {}).get("usage") or {}).get("prompt_tokens") or 0 for r in responses
    ]
    prompt_tokens = sum(filler_tokens)
    result.check(
        "tc01 evict: every filler request succeeded on worker 0",
        all(r.ok for r in responses),
        f"{sum(r.ok for r in responses)} of {len(responses)} ok, "
        f"{prompt_tokens} prompt tokens",
    )
    # The fillers commit their own blocks. Wait until those commits are over,
    # so that none is still in flight when the read-back request starts. A
    # dense model has `expected` complete blocks in the filler prompts; for
    # other block geometries only a positive count is known. The engine stores
    # best-effort: with no free space in its host tier it skips chunks
    # (ALLOCATION_FAILURES) and they never reach the pool. So the wait also
    # ends when the count stops growing, and the check asks for a positive one.
    expected = 1
    if ctx.hit_block_tokens == BLOCK_SIZE:
        expected = max(
            1, sum(max(0, tokens - 1) // BLOCK_SIZE for tokens in filler_tokens)
        )
    evicted = ctx.wait_settled(0, evict_start, LOCAL_FILL, expected)
    committed = evicted.blocks(LOCAL_FILL)
    skipped = evicted.get(ALLOCATION_FAILURES)
    result.check(
        "tc01 evict: filler blocks were committed into the KVCR pool",
        committed > 0,
        f"local_fill blocks={committed}, waited for {expected}, "
        f"host tier allocation failures={skipped}",
    )
    time.sleep(ctx.index_wait)
    again = ctx.request("tc01-dram-w0", prompt, 0)
    result.evidence += [again.request_file, again.response_file]
    if not ctx.require_ok(result, again, 0):
        return
    ctx.compare(result, again, "tc01")
    hit_blocks = ctx.check_hit(result, again)
    window = ctx.wait_window(
        0,
        again.started_at,
        lambda w: w.blocks(LOCAL_DELIVER) >= hit_blocks and hit_blocks > 0,
    )
    delivered = window.blocks(LOCAL_DELIVER)
    result.check(
        "tc01-dram-w0: hit read back from the KVCR pool (local_deliver == hit blocks)",
        delivered == hit_blocks and hit_blocks > 0,
        f"local_deliver blocks={delivered}, hit blocks={hit_blocks}, "
        f"local_deliver bytes={window.bytes(LOCAL_DELIVER)}, "
        f"kvcr tier read bytes={window.get(TIER_READ_BYTES)}, "
        f"host load bytes={window.get('vllm:kv_offload_load_bytes')}",
    )
    read_bytes = window.get(TIER_READ_BYTES)
    result.check(
        "tc01-dram-w0: local_deliver bytes == kvcr tier read bytes",
        window.bytes(LOCAL_DELIVER) == read_bytes and read_bytes > 0,
        f"local_deliver bytes={window.bytes(LOCAL_DELIVER)}, "
        f"kvcr tier read bytes={read_bytes}",
    )
    result.check(
        "tc01-dram-w0: no positive KVCR failed/partial metrics",
        not window.peer_failures,
        str(window.peer_failures),
    )
    result.measurements["dram_window"] = window.totals
    result.measurements["dram_eviction"] = {
        "filler_prompts": len(fillers),
        "filler_prompt_tokens": prompt_tokens,
        "filler_local_fill_blocks": committed,
        "filler_allocation_failures": skipped,
    }


CASES = {"TC-01": tc01}


def run_case(name: str, ctx: Context) -> CaseResult:
    started = utc_now()
    ctx.current = None
    try:
        return CASES[name](ctx)
    except BlockedError as blocked:
        status, error = "BLOCKED", str(blocked)
    except Exception as failure:  # noqa: BLE001 - every failure becomes evidence
        status, error = "FAIL", f"{type(failure).__name__}: {failure}"
    # Keep what the case recorded before it stopped: those checks, evidence
    # files and measurements belong to the failure.
    result = ctx.current
    if result is None:
        result = CaseResult(name, name, "")
        result.started_at = started
    result.status = status
    result.error = error
    result.finish()
    return result
