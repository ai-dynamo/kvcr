# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Optional, best-effort NVTX annotations for framework pin lifetimes.

Context is recorded once; transitions carry only local identity and changes.
Reusable attributes are owned by the emitting thread, with separate storage for
reentrant emission. NVTX consumes payload values synchronously at each call.
Neither profiler presence nor telemetry configuration controls payload work.
With ``KVCR_TRACER_EXPORTER=otlp`` the same annotations are aggregated in process and
exported as OTLP metrics instead; see ``metric_pipeline``.
"""

import logging
import os
import re
from functools import lru_cache
from hashlib import blake2b
from importlib import import_module
from threading import Lock

from ..types import OpEntryStatus, Reason
from .payload import Status, _PayloadEmitter
from .pin import _PinTrace

# Zero blocks for one of these reasons is a miss; for any other, a failure.
_MISS_REASONS = (
    Reason.NOT_RESIDENT,
    Reason.REMEMBERED_MISS,
    Reason.UNKNOWN,
    Reason.NONE,
)

_LOGGER = logging.getLogger(__name__)
_WARNED: set[str] = set()
_NON_FAILURE_REASONS = (
    Reason.NONE,
    Reason.UNKNOWN,
    Reason.RELEASE_ERROR,
    Reason.SHUTDOWN,
)
_MEMORY_KINDS = {"DRAM": 1, "VRAM": 2, "FILE": 3}
_MEMORY_NAMES = {kind: name.lower() for name, kind in _MEMORY_KINDS.items()}
_PEER_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")
_PEER_NAME_LIMIT = 48
# Largest block count of each transfer size bucket; anything larger is "128+".
_SIZE_BUCKETS = ((1, "1"), (7, "2-7"), (31, "8-31"), (127, "32-127"))
# Ranges repeated under a name carrying the transfer's locality and size.
_TRANSFER_RANGES = frozenset(
    (
        "source.write",
        "target.remote",
        "op.deliver.lifecycle",
        "op.fetch.lifecycle",
        "op.deposit.lifecycle",
    )
)


def _source_kinds(op, kvcr):
    """Blocks and bytes of a source write by memory owner: managed or framework."""
    totals = {"managed": [0, 0], "framework": [0, 0]}
    for kind, block in zip(
        getattr(op.nvtx_state, "source_kinds", ()), op.src_descriptors
    ):
        totals[kind][0] += 1
        totals[kind][1] += kvcr._descriptor_bytes(tuple(block))
    return {kind: tuple(total) for kind, total in totals.items()}


def _agent_label(agent):
    """An agent name as a safe, bounded metric event-name suffix."""
    return _PEER_UNSAFE.sub("_", str(agent))[:_PEER_NAME_LIMIT]


def _endpoint_host(endpoint):
    """The host of a ``tcp://host:port`` control endpoint, or None."""
    if not isinstance(endpoint, str) or "://" not in endpoint:
        return None
    return endpoint.partition("://")[2].rpartition(":")[0].strip("[]") or None


def _control_endpoint(kvcr):
    """This worker's advertised control endpoint, or None."""
    return getattr(getattr(kvcr, "framework_control", None), "endpoint", None)


def transfer_tags(blocks, own_endpoint=None, peer_endpoint=None):
    """The ``locality`` and ``size`` of one transfer, in name-suffix order.

    ``locality`` is ``same-host`` or ``cross-node``, known only when both
    control endpoints are. Hosts are compared as advertised, with no name
    resolution on the progress thread, so one host advertised under two
    names reads as cross-node. ``size`` buckets the requested block count:
    1, 2-7, 8-31, 32-127 or 128+. The values become a name suffix, such as
    ``target.remote.cross-node.8-31``: at most ten names per event, so a
    backend can split one run's counts and durations by both.
    """
    tags = []
    own, peer = _endpoint_host(own_endpoint), _endpoint_host(peer_endpoint)
    if own and peer:
        tags.append(("locality", "same-host" if own == peer else "cross-node"))
    if blocks > 0:
        size = next((label for top, label in _SIZE_BUCKETS if blocks <= top), "128+")
        tags.append(("size", size))
    return tuple(tags)


def _warn_once(key: str, message: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        _LOGGER.warning(message)


def _load_backend():
    nvtx = import_module("nvtx")
    numpy = import_module("numpy")
    return nvtx.get_domain("KVCR"), numpy


def _load_otlp_backend():
    numpy = import_module("numpy")
    metric_pipeline = import_module(".metric_pipeline", __name__)
    return metric_pipeline.get_pipeline(), numpy


def pin_result_blocks(result):
    """Keep diagnostic traversal of a framework-supplied mapping best effort."""
    try:
        return sum(refs is not None for refs in result[1].values())
    except Exception:
        return -1


def create_tracer():
    """Return None before optional imports when off; absence is harmless."""
    level = os.getenv("KVCR_NVTX_LEVEL", "off")
    if level == "off":
        return None
    if level not in ("low", "medium"):
        _warn_once("level", "Invalid KVCR_NVTX_LEVEL; expected off, low or medium.")
        return None
    otlp = os.getenv("KVCR_TRACER_EXPORTER") == "otlp"
    try:
        domain, numpy = _load_otlp_backend() if otlp else _load_backend()
        return _PinTracer(domain, numpy, level)
    except Exception as error:
        _warn_once(
            "backend",
            f"KVCR OTLP metrics unavailable ({error}); install the otlp extra "
            "and check the OTEL_* settings."
            if otlp
            else "KVCR NVTX unavailable; install the profiling extra to enable it.",
        )
        return None


class _PinTracer(_PayloadEmitter):
    def __init__(self, domain, numpy, level):
        super().__init__(domain, numpy, level)
        self._worker_identity = lru_cache(maxsize=128)(identity)

    def begin(self, block_count, *, source_op_id=0, op_handle=0):
        pin_id = next(self._ids)
        try:
            wait_range_id = self._emit(
                "source.pin.wait",
                pin_id,
                {},
                category=self.category,
                method=self.domain.start_range,
            )
        except Exception:
            wait_range_id = None
        return _PinTrace(
            self,
            pin_id,
            block_count,
            source_op_id,
            op_handle,
            _wait_range_id=wait_range_id,
        )

    def pop(self, pushed):
        if pushed:
            try:
                self.domain.pop_range()
            except Exception:
                pass

    def name_progress_thread(self):
        # Python 3.12 does not propagate Thread.name to Linux. Nsight displays
        # the OS name; nvtx 0.2.16 has no Python thread-naming API.
        try:
            import ctypes

            ctypes.CDLL(None).prctl(15, ctypes.c_char_p(b"kvcr-progress"), 0, 0, 0)
        except Exception:
            pass

    def identity(self, agent):
        """Name this worker once, so a backend can read the name of a peer.

        Other workers report their traffic by this agent name. The metric
        tags of this mark (pod, node) say which worker the name belongs to.
        """
        try:
            trace = self.lifecycle(target_agent=agent)
            if trace is not None:
                trace.mark(f"worker.identity.{_agent_label(agent)}", once=True)
        except Exception:
            pass

    def lifecycle(
        self, *, target_agent=None, target_incarnation=None, request_id=None, **fields
    ):
        try:
            hi, lo = self._worker_identity(target_agent)
            inc_hi, inc_lo = self._worker_identity(target_incarnation)
            req_hi, req_lo = identity(request_id)
            return _LifecycleTrace(
                self,
                next(self._ids),
                {
                    "target_agent_hi": hi,
                    "target_agent_lo": lo,
                    "target_incarnation_hi": inc_hi,
                    "target_incarnation_lo": inc_lo,
                    "request_hi": req_hi,
                    "request_lo": req_lo,
                    "request_known": request_id is not None,
                    **fields,
                },
                request_id,
                peer=target_agent,
            )
        except Exception:
            return None

    def source(self, op, kvcr):
        """Prepare context once; diagnostics cannot interrupt a source write."""
        try:
            detail = {}
            if self.level == "medium":
                refs = tuple(ref for block in op.src_descriptors for ref in block)
                targets = tuple(ref for block in op.dst_descriptors for ref in block)
                detail = dict(
                    selected_bytes=kvcr._descriptor_bytes(refs),
                    source_tier=tier(refs),
                    destination_tier=tier(targets),
                    source_memory=memory_kind(refs, kvcr._memory_regions),
                )
            trace = self.lifecycle(
                target_agent=op.route[0] or None,
                target_incarnation=op.nvtx_state.target_incarnation,
                op_handle=op.op_handle,
                source_op_id=op.op_id[1],
                route_generation=op.route[1],
                requested_blocks=op.nvtx_state.requested_blocks,
                selected_blocks=len(op.source_keys),
                **detail,
            )
            if trace is not None:
                if self.level == "medium":
                    trace.source_kinds = _source_kinds(op, kvcr)
                trace.tags = transfer_tags(
                    op.nvtx_state.requested_blocks,
                    _control_endpoint(kvcr),
                    getattr(op.nvtx_state, "target_endpoint", None),
                )
                trace.start("source.write")
            return trace
        except Exception:
            return None

    def fetch_operation(self, kvcr, handle, request_id, blocks):
        """Time a fetch into KVCR-managed memory from request to returned result.

        Its marks are ``op.fetch.completion_queued`` and
        ``op.fetch.completion_returned`` and its range ``op.fetch.lifecycle``.
        Blocks are counted; bytes are not, because the destination memory is
        chosen after the fetch starts. Named by size only: blocks already in
        KVCR DRAM need no pull, so a named source does not make the fetch
        cross-node. Its pulls carry the locality, as ``target.remote``.
        """
        try:
            trace = self.lifecycle(
                target_agent=kvcr.nixl_agent_name,
                request_id=request_id,
                op_handle=handle,
                requested_blocks=blocks,
            )
            if trace is not None:
                trace.tags = transfer_tags(blocks)
                trace.completion_prefix = "op.fetch"
                trace.range_name = "op.fetch.lifecycle"
                trace.start(trace.range_name)
            return trace
        except Exception:
            return None

    def deposit_operation(self, kvcr, handle, blocks):
        """Time a deposit into KVCR DRAM from request to returned result.

        Its marks are ``op.deposit.completion_queued`` and
        ``op.deposit.completion_returned`` and its range
        ``op.deposit.lifecycle``; the caller times the call itself as
        ``op.deposit``. Bytes are counted at medium detail. Named by size;
        a deposit stays on this host, so it has no locality.
        """
        try:
            detail = {}
            if self.level == "medium":
                try:
                    detail["requested_bytes"] = kvcr._descriptor_bytes(
                        tuple(ref for block in blocks.values() for ref in block)
                    )
                except Exception:
                    pass
            trace = self.lifecycle(
                target_agent=kvcr.nixl_agent_name,
                op_handle=handle,
                requested_blocks=len(blocks),
                **detail,
            )
            if trace is not None:
                trace.tags = transfer_tags(len(blocks))
                trace.completion_prefix = "op.deposit"
                trace.range_name = "op.deposit.lifecycle"
                trace.start(trace.range_name)
            return trace
        except Exception:
            return None

    def operation(
        self,
        kvcr,
        handle,
        blocks,
        request_id,
        *,
        local_fill=False,
        hint_trace_id=0,
        range_name="op.deliver.lifecycle",
        peer_endpoint=None,
    ):
        """Time a deliver, or a target's pull from one source (``target.remote``).

        Named by size, and by locality when the peer is given: a pull knows
        its source, a deliver has not chosen its sources when it starts.
        """
        try:
            detail = {}
            if self.level == "medium":
                refs = tuple(ref for block in blocks.values() for ref in block)
                detail = dict(
                    requested_bytes=kvcr._descriptor_bytes(refs),
                    destination_tier=tier(refs),
                    destination_memory=memory_kind(refs, kvcr._memory_regions),
                )
            trace = self.lifecycle(
                target_agent=kvcr.nixl_agent_name,
                target_incarnation=kvcr._remote_fw_dram._dangling_ops.incarnation,
                request_id=request_id,
                op_handle=handle,
                local_fill=local_fill,
                hint_trace_id=hint_trace_id,
                requested_blocks=len(blocks),
                **detail,
            )
            if trace is not None:
                trace.tags = transfer_tags(
                    len(blocks), _control_endpoint(kvcr), peer_endpoint
                )
                trace.start(range_name)
            return trace
        except Exception:
            return None

    def local_copy(self, op_handle, *, local_fill, blocks, byte_count, memory=0):
        """Start a range over one local DRAM copy; GB/s needs bytes at every level.

        A second range, ``local.copy.fill`` or ``local.copy.deliver``, names
        the direction: a metrics backend drops range fields such as
        ``local_fill``, so only the name can split copies into and out of
        KVCR DRAM. When the framework side's memory kind is known (``memory``,
        passed at medium detail), a third range adds it to the name, such as
        ``local.copy.fill.vram`` or ``local.copy.fill.dram``.
        """
        try:
            trace_id = next(self._ids)
            fields = dict(
                op_handle=op_handle,
                local_fill=local_fill,
                requested_blocks=blocks,
                requested_bytes=byte_count,
            )
            range_id = self._emit(
                "local.copy", trace_id, fields, method=self.domain.start_range
            )
            direction = f"local.copy.{'fill' if local_fill else 'deliver'}"
            direction_id = None
            try:
                direction_id = self._emit(
                    direction, trace_id, fields, method=self.domain.start_range
                )
            except Exception:
                pass
            kind = None
            kind_id = None
            if memory in _MEMORY_NAMES:
                kind = f"{direction}.{_MEMORY_NAMES[memory]}"
                try:
                    kind_id = self._emit(
                        kind, trace_id, fields, method=self.domain.start_range
                    )
                except Exception:
                    pass
            return trace_id, range_id, direction, direction_id, kind, kind_id
        except Exception:
            return None

    def local_copy_completed(self, trace, success, blocks, byte_count):
        """Mark the copy result, then end its ranges exactly once."""
        trace_id, range_id, direction, direction_id, kind, kind_id = trace
        result = dict(
            status=Status.SUCCESS if success else Status.FAILED,
            completed_blocks=blocks if success else 0,
            completed_bytes=byte_count if success else 0,
        )
        names = ["local.copy.completed", f"{direction}.completed"]
        if kind is not None:
            names.append(f"{kind}.completed")
        for name in names:
            try:
                self._emit(name, trace_id, result, method=self.domain.mark)
            except Exception:
                pass
        for ended in (kind_id, direction_id, range_id):
            if ended is not None:
                try:
                    self.domain.end_range(ended)
                except Exception:
                    pass

    def timed(self, name):
        """Start a range over one setup or release step; every level.

        Used for ``setup.register_memory``, ``peer.connect`` and
        ``source.pin.release``. Pass the result to ``timed_end``.
        """
        try:
            trace_id = next(self._ids)
            range_id = self._emit(name, trace_id, {}, method=self.domain.start_range)
            return name, trace_id, range_id
        except Exception:
            return None

    def timed_end(self, trace, success, **counts):
        """Mark ``{name}.completed`` with status and counts, then end the range.

        A metrics backend drops range fields, so counts such as
        ``completed_bytes`` go on the mark.
        """
        if trace is None:
            return
        name, trace_id, range_id = trace
        try:
            self._emit(
                f"{name}.completed",
                trace_id,
                {"status": Status.SUCCESS if success else Status.FAILED, **counts},
                method=self.domain.mark,
            )
        except Exception:
            pass
        if range_id is not None:
            try:
                self.domain.end_range(range_id)
            except Exception:
                pass

    def event(self, name, status=Status.SUCCESS, **counts):
        """Count one occurrence, such as a reused peer connection or pin."""
        try:
            self._emit(
                name,
                next(self._ids),
                {"status": status, **counts},
                method=self.domain.mark,
            )
        except Exception:
            pass


def reason_from_name(name):
    """The Reason with this name; anything else is UNKNOWN."""
    try:
        return Reason(name)
    except ValueError:
        return Reason.UNKNOWN


def identity(value):
    """Stable 128-bit label identity; no Python hash randomization or truncation."""
    if value is None:
        return 0, 0
    digest = blake2b(value.encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(digest[:8], "big"), int.from_bytes(digest[8:], "big")


def tier(refs):
    """Storage ownership, deliberately independent of DRAM versus VRAM."""
    kinds = {1 if ref.framework else 2 for ref in refs}
    return next(iter(kinds)) if len(kinds) == 1 else 3 if kinds else 0


def memory_kind(refs, regions):
    kinds = set()
    for ref in refs:
        table = regions[0 if ref.framework else 1]
        region = table.get(ref.label)
        if region is None:
            region = table.get(
                ref.label.partition(":")[0] + (":*" if ref.framework else "")
            )
        kinds.add(_MEMORY_KINDS.get(getattr(region, "mem_type", None), 0))
    return next(iter(kinds)) if len(kinds) == 1 else 0


class _LifecycleTrace:
    """One-time context emission plus operation lifecycle bookkeeping."""

    def __init__(self, tracer, trace_id, fields, request_id, peer=None):
        self.tracer, self.trace_id = tracer, trace_id
        self.peer = peer
        self.requested_blocks = fields.get("requested_blocks", -1)
        self.selected_bytes = fields.get("selected_bytes", -1)
        self.requested_bytes = fields.get("requested_bytes", -1)
        # Verified registration kinds, known only at medium detail.
        self.source_memory = fields.get("source_memory", 0)
        # Blocks and bytes by who owns the source memory; set by source() at medium.
        self.source_kinds = {}
        # A fetch names its marks and range apart from a deliver, so they are not mixed.
        self.completion_prefix = "op"
        self.range_name = "op.deliver.lifecycle"
        self.destination_memory = fields.get("destination_memory", 0)
        # A transfer's locality and size; named into its repeated marks and ranges.
        self.tags = ()
        # Where a deliver's blocks went; names a repeat of its lifecycle range.
        self.route = None
        self._observed = set()
        self.failure_reason = Reason.UNKNOWN
        self.completion_fields = {}
        self._ranges = {}
        self._range_lock = Lock()
        try:
            if tracer.level == "medium" and request_id is not None:
                encoded = request_id.encode("utf-8")
                display = tracer.numpy.frombuffer(
                    encoded[:256].ljust(256, b"\0"), dtype="u1"
                )
                fields.update(
                    request_display_known=1,
                    length=min(len(encoded), 256),
                    truncated=len(encoded) > 256,
                    value_utf8=display,
                )
            tracer._emit(
                "request.context",
                self.trace_id,
                fields,
                method=tracer.domain.mark,
                context=True,
            )
        except Exception:
            pass

    def start(self, name, **fields):
        """The owner finishes start before handing work to another thread.

        Source/native start and end stay on the progress thread. Concurrent
        endings are supported; overlapping start/end of one range is not.
        """
        if name in self._ranges:
            return
        try:
            self._ranges[name] = self.tracer._emit(
                name,
                self.trace_id,
                fields,
                method=self.tracer.domain.start_range,
            )
        except Exception:
            pass
        if name in _TRANSFER_RANGES and self.suffix and self.tracer.level == "medium":
            # A second range named by the transfer's tags, so a backend can
            # split durations by locality and size through the range name.
            self.start(f"{name}.{self.suffix}")

    def end(self, name):
        """Claim the ending once; zero is a valid native range ID."""
        with self._range_lock:
            range_id = self._ranges.pop(name, None)
        if range_id is not None:
            try:
                self.tracer.domain.end_range(range_id)
            except Exception:
                pass
        if name in _TRANSFER_RANGES and self.suffix:
            self.end(f"{name}.{self.suffix}")
        if name == self.range_name and self.route:
            self.end(f"{name}.{self.route}")

    def routed(self, route):
        """Repeat the lifecycle range under the route its blocks took.

        ``op.deliver.lifecycle.local``, for example, starts at dispatch and
        ends with the lifecycle range, so a backend separates local, remote
        and G3 deliveries by name. Every detail level; the first route wins.
        """
        if self.route is None and self.range_name in self._ranges:
            self.route = route
            self.start(f"{self.range_name}.{route}")

    @property
    def suffix(self):
        """The transfer's tag values as a name suffix: ``cross-node.8-31``."""
        return ".".join(value for _, value in self.tags)

    def tagged_mark(self, name, **fields):
        """Repeat a completion under a name that carries the transfer's tags.

        ``target.write_done.received.cross-node.8-31``, for example: a
        metrics backend then separates one run's transfers by locality and
        size through the event name, with no extra attribute. Medium detail
        only; see transfer_tags.
        """
        if self.suffix:
            self.mark(
                f"{name}.{self.suffix}",
                once=True,
                detail=True,
                retain_cause=True,
                **fields,
            )

    def shutdown_unresolved(self, name):
        self.mark(name, once=True, status=Status.UNRESOLVED, reason=Reason.SHUTDOWN)

    def reject(self, name, reason, *, status=Status.REJECTED):
        self.mark(name, once=True, status=status, reason=reason)

    def cancel_requested(self, name, cancelled):
        self.mark(
            name,
            once=True,
            status=Status.CANCELLED if cancelled else Status.TIMEOUT,
            reason=Reason.CANCELLED if cancelled else Reason.DEADLINE,
        )

    @staticmethod
    def _unavailable_status(entries):
        # No source answered when there was no route to ask; that is not a miss.
        no_route = (Reason.HINT_UNAVAILABLE.value, Reason.HINT_INVALIDATED.value)
        return (
            Status.REJECTED
            if all(entry.reason in no_route for entry in entries.values())
            else Status.MISS
        )

    def completed(self, entries):
        try:
            completed = sum(entry.success for entry in entries.values())
            all_completed = completed == len(entries)
            self.completion_fields = dict(
                status=Status.SUCCESS
                if all_completed
                else Status.PARTIAL
                if completed
                else self._unavailable_status(entries)
                if entries
                and all(
                    entry.status is OpEntryStatus.UNAVAILABLE
                    for entry in entries.values()
                )
                else Status.FAILED,
                reason=Reason.NONE if all_completed else self.failure_reason,
                completed_blocks=completed,
                completed_bytes=self.requested_bytes
                if all_completed
                else -1
                if completed
                else 0,
            )
            queued = f"{self.completion_prefix}.completion_queued"
            first = queued not in self._observed
            self.mark(queued, once=True, **self.completion_fields)
            if first:
                # From queued to returned: how long a finished operation waits
                # for the caller to collect it. Ends with the lifecycle range.
                self.start(f"{self.completion_prefix}.completion_wait")
        except Exception:
            pass

    def returned(self):
        try:
            self.mark(
                f"{self.completion_prefix}.completion_returned",
                once=True,
                **self.completion_fields,
            )
            self.tagged_mark(
                f"{self.completion_prefix}.completion_returned",
                **self.completion_fields,
            )
        except Exception:
            self.end(self.range_name)

    def target_result(self, op, reason):
        try:
            complete = len(op.completed_keys)
            byte_count = (
                op._backend._kvcr._descriptor_bytes(
                    ref
                    for key, refs in zip(op.ordered_keys, op.dst_descriptors)
                    if key in op.completed_keys
                    for ref in refs
                )
                if self.tracer.level == "medium"
                else -1
                if complete
                else 0
            )
            status = (
                Status.SUCCESS
                if op.success and complete == len(op.keys)
                else Status.PARTIAL
                if complete
                else Status.MISS
                if op.success and reason in _MISS_REASONS
                else Status.FAILED
            )
            result = dict(
                status=status,
                reason=reason,
                completed_blocks=complete,
                completed_bytes=byte_count,
            )
            self.mark("target.write_done.received", once=True, **result)
            self.memory_mark("target", self.destination_memory, **result)
            self.tagged_mark("target.write_done.received", **result)
        except Exception:
            pass

    def complete_source(self, success, blocks, *, reason=None):
        requested = self.requested_blocks
        status = Status.SUCCESS if success else Status.FAILED
        if reason is None:
            reason = (
                Reason.NONE if success and blocks >= requested else self.failure_reason
            )
        if success and blocks < requested:
            status = (
                Status.PARTIAL
                if blocks
                else Status.MISS
                if reason in _MISS_REASONS
                else Status.FAILED
            )
        try:
            result = dict(
                status=status,
                reason=reason,
                completed_blocks=blocks if success else 0,
                completed_bytes=self.selected_bytes if success and blocks else 0,
            )
            self.mark("source.write.completed", once=True, **result)
            self.memory_mark("source", self.source_memory, **result)
            self.peer_mark(**result)
            self.tagged_mark("source.write.completed", **result)
            self.source_kind_marks(success and bool(blocks), **result)
        finally:
            self.end("source.write")

    def memory_mark(self, side, kind, **fields):
        """Repeat a completion under a name that carries the memory kind.

        A metrics backend then separates DRAM, VRAM and FILE traffic by event
        name, with no extra attribute. The kind is known only at medium detail
        and only for this side: the source worker knows its source memory and
        the target worker its destination memory.
        """
        name = _MEMORY_NAMES.get(kind)
        if name is not None:
            self.mark(
                f"{side}.memory.{name}",
                once=True,
                detail=True,
                retain_cause=True,
                **fields,
            )

    def source_kind_marks(self, completed, **fields):
        """Repeat a completed source write by who owned the source memory.

        ``source.kind.managed`` is KVCR-owned DRAM; ``source.kind.framework``
        is framework memory read through a framework pin. Medium detail only.
        """
        if not completed:
            return
        for kind, (blocks, nbytes) in self.source_kinds.items():
            if blocks:
                self.mark(
                    f"source.kind.{kind}",
                    once=True,
                    detail=True,
                    retain_cause=True,
                    **{**fields, "completed_blocks": blocks, "completed_bytes": nbytes},
                )

    def peer_mark(self, **fields):
        """Repeat a source completion under a name that carries the target.

        The source worker knows which target agent it wrote to. A metrics
        backend then separates traffic by target worker through the event
        name, with no extra attribute. Medium detail only. The name is cut to a
        safe character set and length so it stays a usable metric tag value.
        """
        if not self.peer:
            return
        self.mark(
            f"source.peer.{_agent_label(self.peer)}",
            once=True,
            detail=True,
            retain_cause=True,
            **fields,
        )

    def mark(self, name, *, once=False, detail=False, retain_cause=False, **fields):
        reason = fields.get("reason", Reason.NONE)
        if not retain_cause and reason not in _NON_FAILURE_REASONS:
            self.failure_reason = reason
        if detail and self.tracer.level != "medium":
            return
        if once:
            if name in self._observed:
                return
            self._observed.add(name)
        try:
            self.tracer._emit(
                name,
                self.trace_id,
                fields,
                method=self.tracer.domain.mark,
            )
        except Exception:
            pass
        finally:
            if name in (
                f"{self.completion_prefix}.completion_returned",
                "op.rejected",
                "op.shutdown_unreturned",
            ):
                self.end(f"{self.completion_prefix}.completion_wait")
                self.end(self.range_name)

    def push(self, name, **fields):
        try:
            self.tracer._emit(
                name,
                self.trace_id,
                fields,
                method=self.tracer.domain.push_range,
            )
            return True
        except Exception:
            return False
