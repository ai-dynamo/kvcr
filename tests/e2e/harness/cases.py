# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""E2E test cases TC-01 .. TC-04 from the KVCR test plan v7.

Each case receives the running stack, the reference token samples, and an
evidence directory. A case records checks; the runner derives PASS/FAIL.
BlockedError marks the combination BLOCKED with the missing condition.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .client import Client, Response
from .common import (
    BLOCK_SIZE,
    BlockedError,
    CaseResult,
    TokenSample,
    ValidationError,
    cached_tokens,
    common_prefix_length,
    compare_tokens,
    expected_hit_blocks,
    extract_sample,
    save_json,
    utc_now,
)
from .stack import GUARD, GUARD_PROMOTED, RECOVERY_DISABLED, Stack
from .telemetry import (
    ALLOCATION_FAILURES,
    LOCAL_DELIVER,
    LOCAL_FILL,
    REMOTE_DELIVER,
    SOURCE_WRITE,
    TIER_READ_BYTES,
    TIER_WRITE_BYTES,
    TRANSFER,
    Window,
    duration_count,
    latest_gauge,
    read_window,
)

PROMOTED = re.compile(
    r"KVCR_EVENT guard_promoted guard=(\d+) pool=(\S+) recovered_blocks=(\d+)"
)
# The source side of a peer transfer, as the KVCR service logs it at DEBUG
# level. A promoted Guard has no worker log, so this line is its byte count.
SOURCE_SENT = re.compile(
    r"KVCR_EVENT source_transfer_completed .*?\bblocks=(\d+) bytes=(\d+) "
    r"result=(\w+)"
)


# TC-02 needs two reusable blocks before the split and one more in the full
# prompt. Counts are (shared, total), in room paragraphs.
TC02_SECTION_COUNTS = {64: (33, 66), 576: (55, 81), 1024: (102, 152)}
PARAGRAPH = (
    "A stream runs through the meadow. Water flows around the stones. "
    "Willow branches hang over the bank."
)


def room_numbers(tag: str) -> dict[str, str]:
    rooms = {}
    for name in (
        "tc01",
        "tc02_shared",
        "tc02_absent",
        "tc03",
        "tc03_isolated",
        "tc04",
        "tc04_fresh",
        "tc04_second",
    ):
        digest = hashlib.sha256(f"{tag}:{name}".encode()).digest()
        offset = int.from_bytes(digest[:8], "big") % 9000
        while str(1000 + offset) in rooms.values():
            offset = (offset + 1) % 9000
        rooms[name] = str(1000 + offset)
    rooms["tc02_full"] = rooms["tc02_partial"] = rooms.pop("tc02_shared")
    return rooms


def room_matches(text: object, room: str) -> bool:
    return (
        isinstance(text, str)
        and re.findall(r"\d+", text) == [room]
        and re.search(rf"(?<!\S){room}(?=\s|$|\.\s*$)", text) is not None
    )


def output_checks(
    room: str,
    bodies: list[dict],
    reference: TokenSample,
    sample: TokenSample,
    *,
    ssm_groups: int,
) -> dict:
    """Record the same two observations for a reference pair or a serving reply."""
    answers = []
    for body in bodies:
        choices = body.get("choices") or []
        text = choices[0].get("text") if len(choices) == 1 else None
        answers.append({"text": text, "room_match": room_matches(text, room)})
    exact = sample.completion_token_ids == reference.completion_token_ids
    checks = {
        "expected_room": room,
        "answers": answers,
        "room_match": all(answer["room_match"] for answer in answers),
        "token_ids_match": exact,
        "gate": "room_match" if ssm_groups > 0 else "token_ids_match",
    }
    if not exact:
        checks.update(
            reference_ids=reference.completion_token_ids,
            observed_ids=sample.completion_token_ids,
        )
    return checks


@dataclass(frozen=True)
class Prompts:
    """Deterministic prompt texts derived from one recorded run tag."""

    tag: str
    rooms: dict[str, str]
    tc02_shared: int = TC02_SECTION_COUNTS[64][0]
    tc02_sections: int = TC02_SECTION_COUNTS[64][1]
    # Serve the shared prefix P1 as its own request before the full prompt, so
    # an engine that only checkpoints SSM state at a request's last aligned
    # boundary (vLLM mamba_cache_mode=align) holds the state at the P1/P2
    # junction; otherwise a hybrid model cannot reuse a partial prefix at all.
    seed_prefix: bool = False
    # Extra sections Q shared by the full and partial prompts AFTER P1 but
    # never served on their own: the shared prefix then runs past P1's last
    # SSM checkpoint, to measure whether KVCR pulls attention pages beyond
    # the block the engine can actually reuse.
    tc02_extra_shared: int = 0
    chat_start: str = ""
    chat_end: str = ""

    sections = 66

    def room_prefix(self, name: str, sections: int) -> str:
        padding = " ".join([PARAGRAPH] * sections)
        fact = f"The key is located in room {self.rooms[name]}."
        return f"{self.chat_start}{fact}\n\n{padding}"

    @property
    def room_question(self) -> str:
        return (
            "\n\nWhich room contains the key? Reply with only the room number."
            + self.chat_end
        )

    @staticmethod
    def eviction_filler(tag: str, sections: int) -> str:
        return tag + " " + " ".join([PARAGRAPH] * sections)

    def single(self, name: str) -> str:
        return self.room_prefix(name, self.sections) + self.room_question

    @property
    def tc01(self) -> str:
        return self.single("tc01")

    def filler(self, index: int) -> str:
        """A distinct eviction request whose generated answer is ignored."""
        return self.eviction_filler(f"{self.tag}x{index}", self.sections)

    @property
    def tc02_p1(self) -> str:
        return self.room_prefix("tc02_full", self.tc02_shared)

    @property
    def tc02_q(self) -> str:
        """Shared continuation after P1 (empty unless tc02_extra_shared > 0)."""
        if not self.tc02_extra_shared:
            return ""
        return " " + " ".join([PARAGRAPH] * self.tc02_extra_shared)

    def tc02_branch(self, sentence: str) -> str:
        rest = " ".join([PARAGRAPH] * (self.tc02_sections - self.tc02_shared))
        return f"{self.tc02_p1}{self.tc02_q} {sentence} {rest}{self.room_question}"

    @property
    def tc02_full(self) -> str:
        return self.tc02_branch("The trail follows the stream.")

    @property
    def tc02_partial(self) -> str:
        return self.tc02_branch("The trail crosses the meadow.")

    @property
    def tc02_absent(self) -> str:
        return self.single("tc02_absent")

    @property
    def tc03(self) -> str:
        return self.single("tc03")

    @property
    def tc03_isolated(self) -> str:
        return self.single("tc03_isolated")

    @property
    def tc04(self) -> str:
        return self.single("tc04")

    @property
    def tc04_fresh(self) -> str:
        return self.single("tc04_fresh")

    @property
    def tc04_second(self) -> str:
        return self.single("tc04_second")

    def short_filler(self, index: int) -> str:
        """One full 64-token block with the dense CI tokenizer
        plus a tail. Sub-block prompts are freed, not cached, and evict nothing."""
        return self.eviction_filler(f"{self.tag}y{index}", 4)

    def all(self, cases: Collection[str] | None = None) -> dict[str, str]:
        # P1, full, partial is the reference engine's cache-seeding order.
        by_case = {
            "TC-01": ("tc01",),
            "TC-02": ("tc02_p1", "tc02_full", "tc02_partial", "tc02_absent"),
            "TC-03": ("tc03", "tc03_isolated"),
            "TC-04": ("tc04", "tc04_fresh", "tc04_second"),
        }
        return {
            name: getattr(self, name)
            for case, names in by_case.items()
            if cases is None or case in cases
            for name in names
            if name != "tc02_p1" or self.seed_prefix
        }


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
        recovery_timeout: float,
        hit_block_tokens: int = BLOCK_SIZE,
        tc01_evict_filler: int = 0,
        engine_cached: dict[str, list[int | None]] | None = None,
        tc02_seed_prefix: bool = False,
        tc02_evict_target: int = 0,
        ssm_groups: int = 0,
        page_bytes: int = 0,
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
        self.recovery_timeout = recovery_timeout
        # Tokens per prefix-cache hit block. 64 (vLLM --block-size) for dense
        # models; hybrid models (Qwen3.5) raise the attention block to 576 so
        # cached_tokens is a multiple of that, and every KVCR transfer carries
        # extra SSM state pages, so delivered pages exceed hit blocks.
        self.hit_block_tokens = hit_block_tokens
        # Hybrid geometry: KVCR pages per hit = attention blocks + one state page
        # per SSM group (0 = dense, or unknown: only pages >= blocks is checked).
        self.ssm_groups = ssm_groups
        # Bytes per KVCR page when known: transfer bytes must equal pages * size.
        self.page_bytes = page_bytes
        # Reference-phase cached_tokens per prompt (KVCR disabled), request order.
        self.engine_cached = engine_cached or {}
        self.tc02_seed_prefix = tc02_seed_prefix
        self.tc02_evict_target = tc02_evict_target
        # Result of the case that is running; see open_case.
        self.current: CaseResult | None = None

    def open_case(self, case: str, title: str, requirement: str) -> CaseResult:
        """Create the result of a case and keep it here, so that run_case can
        still report its checks, evidence and measurements when the case stops
        on an exception."""
        self.current = CaseResult(case, title, requirement)
        return self.current

    @property
    def engine_partial_prefix_reuse(self) -> bool | None:
        """Did the KVCR-disabled engine reuse the shared prefix of tc02_partial?

        The reference phase serves tc02_full then tc02_partial, so the first
        tc02_partial request is exactly TC-02's partial-prefix situation on the
        bare engine. None when the reference did not record it.
        """
        values = self.engine_cached.get("tc02_partial") or []
        if not values or values[0] is None:
            return None
        return values[0] > 0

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
                f"{response.stage}: output comparison", False, "no body"
            )
        sample = extract_sample(response.body)
        reference = self.references[reference_key]
        if room := self.prompts.rooms.get(reference_key):
            checks = output_checks(
                room, [response.body], reference, sample, ssm_groups=self.ssm_groups
            )
            result.measurements.setdefault("output_checks", {})[response.stage] = checks
            prompt_ok = result.check(
                f"{response.stage}: effective prompt IDs equal reference",
                sample.prompt_token_ids == reference.prompt_token_ids,
            )
            gate = checks["gate"]
            return (
                result.check(f"{response.stage}: {gate}", checks[gate], str(checks))
                and prompt_ok
            )
        problems = compare_tokens(reference, sample)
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

    def check_whole_prefix(
        self, result: CaseResult, response: Response, blocks: int, what: str
    ) -> None:
        """The hit on a prompt that is already stored covers all of it.

        Without this lower bound a delivery of one block passes: the transfer
        checks compare with the reported hit, not with what was stored. A
        hybrid model reuses a prefix only up to an SSM checkpoint, which this
        harness does not model, so the check applies to 64-token blocks.
        """
        if self.hit_block_tokens != BLOCK_SIZE:
            return
        prompt = len(extract_sample(response.body or {}).prompt_token_ids)
        whole = expected_hit_blocks(prompt, prompt, self.hit_block_tokens)
        result.check(
            f"{response.stage}: hit covers the whole {what} prefix",
            blocks == whole,
            f"hit blocks={blocks}, {what} prefix blocks={whole}",
        )

    def delivery_covers(
        self, delivered: int | float, hit_blocks: int, *, hits: int = 1
    ) -> bool:
        """Delivered KVCR pages account for the reported hit.

        Dense: one page per 64-token block, so pages == hit blocks. Hybrid:
        attention pages plus one state page per SSM group and hit, so pages ==
        blocks + ssm_groups * hits when the geometry is given (--ssm-groups),
        else only pages >= blocks.
        """
        if hit_blocks <= 0:
            return False
        if self.hit_block_tokens == BLOCK_SIZE:
            return delivered == hit_blocks
        if self.ssm_groups > 0:
            return delivered == hit_blocks + self.ssm_groups * hits
        return delivered >= hit_blocks

    def expected_pages(self, hit_blocks: int, *, hits: int = 1) -> str:
        if self.hit_block_tokens == BLOCK_SIZE or self.ssm_groups <= 0:
            return str(hit_blocks)
        return f"{hit_blocks}+{self.ssm_groups}*{hits}"

    def bytes_match_pages(
        self, result: CaseResult, label: str, nbytes: int | float, pages: int | float
    ) -> None:
        """When the page size is known, transfer bytes must be pages * page size."""
        if self.page_bytes <= 0:
            return
        result.check(
            f"{label}: transfer bytes == pages * page bytes",
            pages > 0 and nbytes == pages * self.page_bytes,
            f"bytes={nbytes}, pages={pages}, page bytes={self.page_bytes}",
        )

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

    def peer_transfer_checks(
        self,
        result: CaseResult,
        *,
        source: int,
        target: int,
        start: str,
        hit_blocks: int,
        label: str,
        allow_partial: bool = False,
    ) -> None:
        """Source write and target delivery must agree with the reported hit.

        allow_partial accepts a delivery the target reports as 'partial' and the
        matching source pin miss for the uncovered key; both are the expected
        signals when the request shares only part of the seeded prefix. The
        source labels its side of such a write 'success' in KVCR 0.2.0 and
        'partial' since kvcr#155 (which also counts the blocks it could not
        serve in kvcr_unserved_blocks); either is accepted, the block and byte
        equalities above are what prove the transfer.

        A hit of zero blocks has no transfer to account for, and check_hit has
        already failed the case: the waits below need a hit and would only run
        into the telemetry timeout, so both windows are recorded as they are.
        """
        if hit_blocks <= 0:
            result.measurements[label] = {
                "source_window": self.settle(source, start).totals,
                "target_window": self.settle(target, start).totals,
            }
            return
        source_window = self.wait_window(
            source,
            start,
            lambda w: w.blocks(SOURCE_WRITE) >= hit_blocks and hit_blocks > 0,
        )
        written_pages = max(hit_blocks, source_window.blocks(SOURCE_WRITE))
        target_window = self.wait_window(
            target,
            start,
            lambda w: w.blocks(REMOTE_DELIVER) >= written_pages and hit_blocks > 0,
        )
        delivered = target_window.blocks(REMOTE_DELIVER)
        written = source_window.blocks(SOURCE_WRITE)
        result.check(
            f"{label}: target remote_deliver pages cover the cached blocks",
            self.delivery_covers(delivered, hit_blocks),
            f"remote_deliver={delivered}, cached blocks={hit_blocks}, "
            f"expected pages={self.expected_pages(hit_blocks)}, "
            f"block tokens={self.hit_block_tokens}",
        )
        result.check(
            f"{label}: source source_write blocks == target remote_deliver blocks",
            written == delivered and written > 0,
            f"source_write={written}, remote_deliver={delivered}",
        )
        partial = target_window.get(duration_count(REMOTE_DELIVER, "partial"))
        source_partial = source_window.get(duration_count(SOURCE_WRITE, "partial"))
        delivered_ok = target_window.successes(REMOTE_DELIVER) + (
            partial if allow_partial else 0
        )
        written_ok = source_window.successes(SOURCE_WRITE) + (
            source_partial if allow_partial else 0
        )
        result.check(
            f"{label}: transfer/source_write/remote_deliver successes recorded",
            source_window.successes(TRANSFER) >= 1
            and written_ok >= 1
            and delivered_ok >= 1,
            f"transfer={source_window.successes(TRANSFER)}, "
            f"source_write success={source_window.successes(SOURCE_WRITE)} "
            f"partial={source_partial}, "
            f"remote_deliver success={target_window.successes(REMOTE_DELIVER)} "
            f"partial={partial}",
        )
        source_bytes = source_window.bytes(SOURCE_WRITE)
        target_bytes = target_window.get(TIER_READ_BYTES)
        result.check(
            f"{label}: source bytes == target tier read bytes",
            source_bytes == target_bytes and source_bytes > 0,
            f"source_write bytes={source_bytes}, kvcr tier read bytes={target_bytes}",
        )
        self.bytes_match_pages(result, label, source_bytes, written)
        failures = source_window.peer_failures + target_window.peer_failures
        if allow_partial:
            expected = (
                duration_count(REMOTE_DELIVER, "partial"),
                duration_count(SOURCE_WRITE, "partial"),
                duration_count("framework_pin_wait", "failed"),
            )
            failures = [
                entry
                for entry in failures
                if not any(
                    entry["metric"].startswith(name[: -len("_count")])
                    for name in expected
                )
            ]
        result.check(
            f"{label}: no unexpected KVCR failed/partial metrics",
            not failures,
            str(failures),
        )
        result.measurements[label] = {
            "source_window": source_window.totals,
            "target_window": target_window.totals,
        }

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

    def save(self, result: CaseResult, name: str, value: Any) -> None:
        path = self.client.evidence / f"{result.case}.{name}.json"
        save_json(path, value)
        result.evidence.append(path.name)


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
    # A warm hit usually comes from vLLM's GPU cache. Only the read-back step
    # below requires a local_deliver from the KVCR pool.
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

    Filler requests put pressure on the GPU cache and vLLM host tier while
    the original prefix must remain in the KVCR pool. The repeated request
    must show local delivery on worker 0, including state pages on hybrids.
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
        lambda w: (
            hit_blocks > 0 and w.blocks(LOCAL_DELIVER) >= hit_blocks + ctx.ssm_groups
        ),
    )
    delivered = window.blocks(LOCAL_DELIVER)
    result.check(
        "tc01-dram-w0: hit read back from the KVCR pool (local_deliver covers the hit)",
        ctx.delivery_covers(delivered, hit_blocks),
        f"local_deliver pages={delivered}, hit blocks={hit_blocks}, "
        f"expected pages={ctx.expected_pages(hit_blocks)}, "
        f"local_deliver bytes={window.bytes(LOCAL_DELIVER)}, "
        f"kvcr tier read bytes={window.get(TIER_READ_BYTES)}, "
        f"host load bytes={window.get('vllm:kv_offload_load_bytes')}",
    )
    ctx.bytes_match_pages(
        result, "tc01-dram-w0", window.bytes(LOCAL_DELIVER), delivered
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


def tc02(ctx: Context) -> CaseResult:
    """R2: the DRAM pool end to end, seen from a peer.

    "Local DRAM" is worker 0's KVCR pool. On the first partial-prefix request,
    source and target must agree on the pages and bytes transferred when the
    bare engine supports that reuse. Hybrid transfers include state pages.
    The absent prompt shows a miss is not reported as a hit, and the release check
    shows the source pins are dropped afterwards. The same-worker read path
    (pool back into the owner's own GPU) is covered by TC-01's read-back step
    and TC-04's replacement worker, not here: pages a worker receives stay in
    vLLM's host tier on that worker, so the after-evict step below can only
    record where a received prefix lives.
    """
    result = ctx.open_case("TC-02", "Local DRAM full flow", "R2")
    p = ctx.prompts
    if ctx.tc02_seed_prefix:
        prefix_req = ctx.request("tc02-seed-prefix-w0", p.tc02_p1, 0)
        result.evidence += [prefix_req.request_file, prefix_req.response_file]
        ctx.require_ok(result, prefix_req, 0)
        ctx.compare(result, prefix_req, "tc02_p1")
        ctx.check_cold(result, prefix_req)
        ctx.local_commit_checks(
            result, 0, prefix_req.started_at, "tc02 prefix store->commit on w0"
        )
        time.sleep(ctx.index_wait)
    seed = ctx.request("tc02-seed-full-w0", p.tc02_full, 0)
    result.evidence += [seed.request_file, seed.response_file]
    if not ctx.require_ok(result, seed, 0):
        result.finish()
        return result
    ctx.compare(result, seed, "tc02_full")
    if ctx.tc02_seed_prefix:
        # Serving P1 first makes the full prompt a partial-prefix hit on worker 0.
        seed_hit_blocks = ctx.check_hit(result, seed)
        result.measurements["tc02_seed_full_hit_blocks"] = seed_hit_blocks
    else:
        ctx.check_cold(result, seed)
    ctx.local_commit_checks(result, 0, seed.started_at, "tc02 store->commit on w0")
    time.sleep(ctx.index_wait)

    # Complete blocks of the seeded prompt that worker 1 holds after the partial
    # step; None when that is not known (hybrid model, or the eviction step ran).
    # Worker 1 computes whatever part of the shared prefix was not delivered, so
    # it holds the whole shared prefix even after a shorter hit: this is the
    # bound, not the hit the partial step reported.
    held: int | None = None
    # partial hit: worker 1 is cold; only the shared P1 blocks can be delivered.
    partial = ctx.request("tc02-partial-w1", p.tc02_partial, 1)
    result.evidence += [partial.request_file, partial.response_file]
    if ctx.require_ok(result, partial, 1):
        ctx.compare(result, partial, "tc02_partial")
        full_ids = extract_sample(seed.body or {}).prompt_token_ids
        part_ids = extract_sample(partial.body or {}).prompt_token_ids
        shared = common_prefix_length(full_ids, part_ids)
        bound = expected_hit_blocks(len(part_ids), shared, ctx.hit_block_tokens)
        result.measurements["tc02_partial_shared_prefix_tokens"] = shared
        result.measurements["tc02_prompt_tokens"] = {
            "full": len(full_ids),
            "partial": len(part_ids),
        }
        reference_hits = ctx.engine_cached.get("tc02_partial")
        result.measurements["engine_partial_prefix_reuse"] = {
            "reference_cached_tokens": reference_hits,
            "reuses": ctx.engine_partial_prefix_reuse,
        }
        if ctx.tc02_seed_prefix and ctx.ssm_groups > 0:
            bare_hit = reference_hits[0] if reference_hits else None
            actual_hit = ctx.cached(partial)
            result.check(
                "tc02-partial-w1: cached tokens match bare engine",
                actual_hit == bare_hit,
                f"cached_tokens={actual_hit}, bare_cached_tokens={bare_hit}",
            )
        seeded_blocks = (len(full_ids) - 1) // ctx.hit_block_tokens
        if ctx.engine_partial_prefix_reuse is False:
            # The first bare partial request had no hit. Record both workers'
            # counters without requiring a positive transfer for this request.
            window = ctx.settle(1, partial.started_at)
            source = ctx.settle(0, partial.started_at)
            result.check(
                "tc02-partial-w1: bare partial request had no hit "
                "(reference cached_tokens=0), positive transfer not required",
                True,
                f"cached_tokens={ctx.cached(partial)}, remote_deliver pages="
                f"{window.blocks(REMOTE_DELIVER)}, source_write pages="
                f"{source.blocks(SOURCE_WRITE)}, target "
                f"failures={window.peer_failures}",
            )
            result.measurements["tc02 partial (engine limit)"] = {
                "target_window": window.totals,
                "source_window": source.totals,
            }
        else:
            blocks = ctx.check_hit(result, partial, max_blocks=bound)
            if ctx.hit_block_tokens == BLOCK_SIZE:
                # Worker 0 stored every block of the shared prefix.
                result.check(
                    "tc02-partial-w1: hit covers the whole shared prefix",
                    blocks == bound,
                    f"hit blocks={blocks}, shared prefix blocks={bound}",
                )
                if not ctx.tc02_evict_target:
                    held = bound
            result.check(
                "tc02-partial-w1: hit covers fewer blocks than the seeded prompt",
                blocks < seeded_blocks,
                f"hit blocks={blocks}, seeded prompt blocks={seeded_blocks}",
            )
            ctx.peer_transfer_checks(
                result,
                source=0,
                target=1,
                start=partial.started_at,
                hit_blocks=blocks,
                label="tc02 partial deliver",
                allow_partial=True,
            )

    if ctx.require_ok(result, partial, 1):
        # Repeat on the receiving worker and the worker that seeded the prefix
        # so the answers and cache hits can be compared across paths.
        for stage, worker, key in (
            ("tc02-partial-again-w1", 1, "tc02_partial"),
            ("tc02-partial-w0", 0, "tc02_partial"),
        ):
            again = ctx.request(stage, p.tc02_partial, worker)
            result.evidence += [again.request_file, again.response_file]
            if ctx.require_ok(result, again, worker):
                ctx.compare(result, again, key)
                result.measurements[f"{stage}_cached_tokens"] = ctx.cached(again)

    # Fill worker 1's GPU cache with short prompts, then check where it serves
    # the partial prefix from after eviction.
    if ctx.tc02_evict_target > 0 and ctx.require_ok(result, partial, 1):
        evict_start = utc_now()
        fillers = [
            (f"short_{i}", p.short_filler(i)) for i in range(ctx.tc02_evict_target)
        ]
        pin = ctx.stack.pin(1)

        def one(item: tuple[str, str]) -> Response:
            name, prompt = item
            return ctx.client.completion(
                f"tc02-evict-{name}", prompt, max_tokens=1, **pin
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            evict_responses = list(pool.map(one, fillers))
        result.check(
            "tc02 evict: every short filler request succeeded on worker 1",
            all(r.ok for r in evict_responses),
            f"{sum(r.ok for r in evict_responses)} of {len(evict_responses)} ok",
        )
        evict_window = ctx.settle(1, evict_start)
        time.sleep(ctx.index_wait)
        again2 = ctx.request("tc02-partial-after-evict-w1", p.tc02_partial, 1)
        result.evidence += [again2.request_file, again2.response_file]
        if ctx.require_ok(result, again2, 1):
            ctx.compare(result, again2, "tc02_partial")
            window2 = ctx.settle(1, again2.started_at)
            cached2 = ctx.cached(again2)
            served_from = (
                "gone (cold)"
                if cached2 == 0
                else "worker 0 via KVCR again"
                if window2.blocks(REMOTE_DELIVER) > 0
                else "worker 1 local (host tier or GPU)"
            )
            result.check(
                "tc02 after-evict: delivered prefix location recorded (informational)",
                True,
                f"cached_tokens={cached2}, "
                f"remote_deliver={window2.blocks(REMOTE_DELIVER)}, "
                f"local_deliver={window2.blocks(LOCAL_DELIVER)}, "
                f"host load bytes={window2.get('vllm:kv_offload_load_bytes')}, -> "
                f"{served_from}",
            )
            result.measurements["tc02_after_evict"] = {
                "cached_tokens": cached2,
                "served_from": served_from,
                "filler_requests": len(fillers),
                "filler_window": evict_window.totals,
                "request_window": window2.totals,
            }

    # present: the remainder (P2) still has to come from worker 0's KVCR pool.
    present = ctx.request("tc02-present-w1", p.tc02_full, 1)
    result.evidence += [present.request_file, present.response_file]
    if ctx.require_ok(result, present, 1):
        ctx.compare(result, present, "tc02_full")
        blocks = ctx.check_hit(result, present)
        ctx.check_whole_prefix(result, present, blocks, "seeded")
        if blocks:
            # Worker 1 kept the shared-prefix blocks of the partial step, so the
            # rest of this hit can only come from worker 0's pool.
            remaining = 1 if held is None else max(1, blocks - held)
            window = ctx.wait_window(
                1, present.started_at, lambda w: w.blocks(REMOTE_DELIVER) >= remaining
            )
            delivered = window.blocks(REMOTE_DELIVER)
            result.check(
                "tc02-present-w1: remaining blocks delivered from worker 0 via KVCR",
                (delivered > 0 if held is None else delivered == blocks - held)
                and window.successes(REMOTE_DELIVER) >= 1,
                f"remote_deliver blocks={delivered}, hit blocks={blocks}, "
                f"blocks already on worker 1={held}",
            )
        else:
            # No hit (check_hit has failed the case), so no delivery to wait for.
            window = ctx.settle(1, present.started_at)
        result.check(
            "tc02-present-w1: no positive KVCR failed/partial metrics",
            not window.peer_failures,
            str(window.peer_failures),
        )
        result.measurements["tc02 present deliver"] = window.totals

    # absent: never-seen data must not be reported as a hit anywhere.
    absent = ctx.request("tc02-absent-w1", p.tc02_absent, 1)
    result.evidence += [absent.request_file, absent.response_file]
    if ctx.require_ok(result, absent, 1):
        ctx.compare(result, absent, "tc02_absent")
        ctx.check_cold(result, absent)
        window = ctx.settle(1, absent.started_at)
        result.check(
            "tc02-absent-w1: no remote delivery for a miss",
            window.blocks(REMOTE_DELIVER) == 0,
            f"remote_deliver blocks={window.blocks(REMOTE_DELIVER)}",
        )

    # release: consumers finished; the source still owns its committed blocks.
    settle = ctx.settle(0, absent.started_at)
    allocated = latest_gauge(ctx.stack.workers[0].log_path, "local_g2_allocated_slots")
    pinned = latest_gauge(ctx.stack.workers[0].log_path, "pinned_keys")
    result.check(
        "tc02 release: source pool still holds committed blocks after delivery",
        allocated is not None and allocated > 0,
        f"local_g2_allocated_slots={allocated}",
    )
    result.check(
        "tc02 release: source framework pins released after delivery",
        pinned == 0,
        f"pinned_keys={pinned}",
    )
    result.measurements["release_window"] = settle.totals
    result.finish()
    return result


def tc03(ctx: Context) -> CaseResult:
    result = ctx.open_case("TC-03", "Request hints and peer transfer, same-node", "R4")
    p = ctx.prompts
    seed = ctx.request("tc03-seed-w0", p.tc03, 0)
    result.evidence += [seed.request_file, seed.response_file]
    if not ctx.require_ok(result, seed, 0):
        result.finish()
        return result
    ctx.compare(result, seed, "tc03")
    ctx.check_cold(result, seed)
    ctx.local_commit_checks(result, 0, seed.started_at, "tc03 source commits prefix")
    before = read_window(ctx.stack.workers[1].log_path, parse_iso(seed.started_at))
    result.check(
        "tc03: target worker 1 is cold for this prefix",
        before.blocks(REMOTE_DELIVER) == 0,
        f"remote_deliver before request={before.blocks(REMOTE_DELIVER)}",
    )
    time.sleep(ctx.index_wait)

    # Two requests reach worker 1 together: one hinted (seeded on worker 0) and
    # one fresh. Hints are request-scoped, so the fresh one must not benefit.
    with ThreadPoolExecutor(max_workers=2) as pool:
        hinted_future = pool.submit(ctx.request, "tc03-hinted-w1", p.tc03, 1)
        isolated_future = pool.submit(
            ctx.request, "tc03-isolated-w1", p.tc03_isolated, 1
        )
        hinted = hinted_future.result()
        isolated = isolated_future.result()
    result.evidence += [
        hinted.request_file,
        hinted.response_file,
        isolated.request_file,
        isolated.response_file,
    ]
    blocks = 0
    if ctx.require_ok(result, hinted, 1):
        ctx.compare(result, hinted, "tc03")
        blocks = ctx.check_hit(result, hinted)
        ctx.check_whole_prefix(result, hinted, blocks, "seeded")
    if ctx.require_ok(result, isolated, 1):
        ctx.compare(result, isolated, "tc03_isolated")
        ctx.check_cold(result, isolated)
    start = min(hinted.started_at, isolated.started_at)
    if blocks:
        ctx.peer_transfer_checks(
            result,
            source=0,
            target=1,
            start=start,
            hit_blocks=blocks,
            label="tc03 transfer",
        )
    result.finish()
    return result


def tc04(ctx: Context) -> CaseResult:
    result = ctx.open_case("TC-04", "Guard protection, takeover, re-attach", "R3")
    if ctx.stack.settings.mode != GUARD:
        raise BlockedError("TC-04 runs only in Guard mode")
    if not ctx.stack.settings.state_agent:
        raise BlockedError(
            "TC-04 needs dynamo.kv_state_agent (--no-state-agent was given): "
            "without it worker 1 gets no hint for the blocks the Guard holds"
        )
    p = ctx.prompts
    service = ctx.stack.services[0]
    seed = ctx.request("tc04-protect-w0", p.tc04, 0)
    result.evidence += [seed.request_file, seed.response_file]
    if not ctx.require_ok(result, seed, 0):
        result.finish()
        return result
    ctx.compare(result, seed, "tc04")
    ctx.check_cold(result, seed)
    committed = ctx.local_commit_checks(
        result, 0, seed.started_at, "tc04 protected commit"
    )
    committed_blocks = committed.blocks(LOCAL_FILL)
    second_seed = ctx.request("tc04-protect-second-w0", p.tc04_second, 0)
    result.evidence += [second_seed.request_file, second_seed.response_file]
    if ctx.require_ok(result, second_seed, 0):
        ctx.compare(result, second_seed, "tc04_second")
        ctx.check_cold(result, second_seed)
        second = ctx.local_commit_checks(
            result, 0, second_seed.started_at, "tc04 protected commit (second prompt)"
        )
        committed_blocks += second.blocks(LOCAL_FILL)
    # Only the KVCR service logs this warning; a worker log never has it.
    result.check(
        "tc04: warm recovery still enabled before failure",
        RECOVERY_DISABLED not in service.log_text(),
        "no 'KVCR pool recovery disabled' in the service log",
    )
    time.sleep(ctx.index_wait)

    # Engine failure: the whole worker process group dies; its service survives.
    promotions_before = service.log_text().count(GUARD_PROMOTED)
    kill = ctx.stack.kill_worker(0)
    ctx.save(result, "kill", kill)
    killed = time.monotonic()
    text = ctx.stack.wait_log(
        service, GUARD_PROMOTED, ctx.recovery_timeout, promotions_before + 1
    )
    promoted_after = time.monotonic() - killed
    match = PROMOTED.findall(text)[-1] if PROMOTED.findall(text) else None
    recovered = int(match[2]) if match else -1
    result.measurements["guard_promotion_seconds_after_kill"] = round(promoted_after, 3)
    result.measurements["guard_recovered_blocks"] = recovered
    result.measurements["committed_blocks_before_failure"] = committed_blocks
    result.check(
        "tc04: service kept running and promoted its Guard after engine death",
        service.alive() and match is not None,
        f"guard_promoted after {promoted_after:.1f}s: {match}",
    )
    result.check(
        "tc04: Guard recovered the committed blocks",
        recovered >= committed_blocks > 0,
        f"recovered_blocks={recovered}, committed local_fill blocks={committed_blocks}",
    )

    # Takeover: worker 1 reads preserved prefixes from the Guard. Worker 1 had
    # already exchanged NIXL metadata with the dead primary at this endpoint, so
    # the first and second requests are checked separately.
    for attempt, (stage, key) in enumerate(
        (
            ("tc04-guard-served-w1", "tc04"),
            ("tc04-guard-served-second-w1", "tc04_second"),
        ),
        start=1,
    ):
        sent_before = len(SOURCE_SENT.findall(service.log_text()))
        served = ctx.request(stage, getattr(p, key), 1)
        result.evidence += [served.request_file, served.response_file]
        result.measurements[f"guard_served_request_{attempt}_latency_seconds"] = round(
            served.latency_seconds, 3
        )
        if not ctx.require_ok(result, served, 1):
            continue
        ctx.compare(result, served, key)
        blocks = ctx.check_hit(result, served)
        ctx.check_whole_prefix(result, served, blocks, "preserved")
        if blocks:
            window = ctx.wait_window(
                1, served.started_at, lambda w, b=blocks: w.blocks(REMOTE_DELIVER) >= b
            )
        else:
            # No hit (check_hit has failed the case), so no delivery to wait for.
            window = ctx.settle(1, served.started_at)
        result.check(
            f"{stage}: Guard-served blocks delivered to worker 1 (remote_deliver)",
            ctx.delivery_covers(window.blocks(REMOTE_DELIVER), blocks)
            and window.successes(REMOTE_DELIVER) >= 1,
            f"remote_deliver blocks={window.blocks(REMOTE_DELIVER)}, "
            f"hit blocks={blocks}, expected pages={ctx.expected_pages(blocks)}, "
            f"tier read bytes={window.get(TIER_READ_BYTES)}",
        )
        ctx.bytes_match_pages(
            result, stage, window.get(TIER_READ_BYTES), window.blocks(REMOTE_DELIVER)
        )
        sent = SOURCE_SENT.findall(service.log_text())[sent_before:]
        guard_bytes = sum(
            int(size) for _, size, outcome in sent if outcome == "success"
        )
        result.check(
            f"{stage}: Guard source bytes == worker 1 tier read bytes",
            guard_bytes == window.get(TIER_READ_BYTES) and guard_bytes > 0,
            f"guard source_transfer_completed (blocks, bytes, result)={sent}, "
            f"kvcr tier read bytes={window.get(TIER_READ_BYTES)}",
        )
        result.check(
            f"{stage}: no positive KVCR failed/partial metrics while Guard served",
            not window.peer_failures,
            str(window.peer_failures),
        )
        result.measurements[f"guard_served_window_{attempt}"] = window.totals
        result.measurements[f"guard_service_log_after_request_{attempt}"] = [
            line[:300]
            for line in service.log_text().splitlines()
            if "WARNING" in line or "Error" in line
        ][-6:]

    # Re-attach: a replacement worker claims the pool group back.
    ctx.stack.start_worker(0, tag="-replacement")
    reattached = time.monotonic()
    ctx.stack.wait_model(ctx.client)
    ctx.stack.discover_worker(ctx.client, 0)
    result.measurements["replacement_ready_seconds"] = round(
        time.monotonic() - reattached, 3
    )
    result.check(
        "tc04: replacement attached without a second promotion (single owner)",
        service.alive()
        and service.log_text().count(GUARD_PROMOTED) == promotions_before + 1
        and RECOVERY_DISABLED not in service.log_text(),
        f"guard_promoted events={service.log_text().count(GUARD_PROMOTED)}",
    )
    # Read the preserved prefix back before anything new is stored: a commit
    # into a full pool evicts the oldest blocks, which are the preserved ones.
    again = ctx.request("tc04-preserved-w0-replacement", p.tc04, 0)
    result.evidence += [again.request_file, again.response_file]
    if ctx.require_ok(result, again, 0):
        ctx.compare(result, again, "tc04")
        # The preserved prefix must be served from the reclaimed pool, not
        # recomputed: a positive, block-aligned hit, the blocks read back
        # through KVCR (local_deliver) and no KVCR failures. The replacement is
        # a fresh process with empty GPU and host tiers, so nothing else can
        # answer this hit.
        hit_blocks = ctx.check_hit(result, again)
        ctx.check_whole_prefix(result, again, hit_blocks, "preserved")
        window = ctx.wait_window(
            0,
            again.started_at,
            lambda w: ctx.delivery_covers(w.blocks(LOCAL_DELIVER), hit_blocks),
        )
        delivered = window.blocks(LOCAL_DELIVER)
        result.check(
            "tc04-preserved-w0-replacement: preserved blocks read back from the "
            "reclaimed pool (local_deliver covers the hit)",
            ctx.delivery_covers(delivered, hit_blocks),
            f"local_deliver pages={delivered}, "
            f"expected={ctx.expected_pages(hit_blocks)}",
        )
        read_bytes = window.get(TIER_READ_BYTES)
        result.check(
            "tc04-preserved-w0-replacement: local_deliver bytes == kvcr tier read "
            "bytes",
            window.bytes(LOCAL_DELIVER) == read_bytes and read_bytes > 0,
            f"local_deliver bytes={window.bytes(LOCAL_DELIVER)}, "
            f"kvcr tier read bytes={read_bytes}",
        )
        result.check(
            "tc04-preserved-w0-replacement: no positive KVCR failed/partial metrics",
            not window.peer_failures,
            str(window.peer_failures),
        )
        result.measurements["replacement_preserved_prefix_cached_tokens"] = ctx.cached(
            again
        )
        result.measurements["replacement_preserved_prefix_window"] = window.totals
    fresh = ctx.request("tc04-fresh-w0-replacement", p.tc04_fresh, 0)
    result.evidence += [fresh.request_file, fresh.response_file]
    if ctx.require_ok(result, fresh, 0):
        ctx.compare(result, fresh, "tc04_fresh")
        ctx.check_cold(result, fresh)
        ctx.local_commit_checks(
            result, 0, fresh.started_at, "tc04 replacement commits new data"
        )
    result.finish()
    return result


CASES = {"TC-01": tc01, "TC-02": tc02, "TC-03": tc03, "TC-04": tc04}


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
