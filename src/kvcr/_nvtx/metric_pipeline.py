# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Aggregates KVCR's trace annotations into metrics, in place of NVTX.

Each emitting thread adds to its own in-process totals. A daemon thread hands
them to ``otlp_export`` every ``OTEL_METRIC_EXPORT_INTERVAL``. This module does
not import OpenTelemetry; ``otlp_export`` does, when the pipeline is created.
See docs/otlp-trace-export.md.
"""

import logging
import os
import time
from importlib import import_module
from itertools import count
from threading import Lock, Thread, local

from ..types import Reason
from .payload import Status

_LOGGER = logging.getLogger(__name__)

_COUNT_SUFFIXES = ("_blocks", "_bytes")
_PIPELINE = None
_PIPELINE_LOCK = Lock()


def get_pipeline():
    """This process's pipeline, created on first use; every tracer shares it.

    Raises when a setting is invalid or OpenTelemetry is not installed.
    """
    global _PIPELINE
    with _PIPELINE_LOCK:
        if _PIPELINE is None:
            interval = _milliseconds("OTEL_METRIC_EXPORT_INTERVAL", 60000)
            timeout = _milliseconds("OTEL_METRIC_EXPORT_TIMEOUT", 30000)
            otlp_export = import_module(".otlp_export", __package__)
            _PIPELINE = MetricPipeline(otlp_export.create_export(timeout), interval)
        return _PIPELINE


def _milliseconds(variable, default):
    milliseconds = int(os.environ.get(variable) or default)
    if milliseconds <= 0:
        raise ValueError(f"{variable} must be positive")
    return milliseconds


class _Shard:
    """One thread's totals since the last export.

    Its lock is shared only with the export thread, once per interval. One lock
    shared by the emitting threads forms a convoy under the GIL: a context
    switch per annotation once two threads emit.
    """

    def __init__(self):
        self.lock = Lock()
        self.events, self.counts, self.spans = {}, {}, {}

    def add_span(self, name, n, total, low, high):
        """Adds to a range's count, sum, minimum and maximum."""
        n0, total0, low0, high0 = self.spans.get(name, (0, 0.0, low, high))
        self.spans[name] = (n0 + n, total0 + total, min(low0, low), max(high0, high))

    def add(self, events, counts, spans):
        """Adds totals taken from another shard."""
        for event, n in events.items():
            self.events[event] = self.events.get(event, 0) + n
        for key, value in counts.items():
            self.counts[key] = self.counts.get(key, 0) + value
        for name, stats in spans.items():
            self.add_span(name, *stats)


class _ThreadState(local):
    """The calling thread's open scope ranges and its shard."""

    def __init__(self, shards):
        self.stack = []
        self.shard = _Shard()
        shards.append(self.shard)


class MetricPipeline:
    """Takes the NVTX domain's place in the tracer: each annotation adds to the
    calling thread's totals, and a daemon thread exports every thread's totals
    once per interval. One per process.

    With ``takes_fields`` set, the tracer passes each annotation's name, trace
    ID and field values instead of building an NVTX payload; context marks are
    not passed at all. Only totals per export interval are kept: nothing
    identifies a call, a request or a peer. Each export carries what was
    recorded since the previous one (delta temporality); an export that raises
    loses its interval's data. A finished thread's shard stays, empty.
    """

    takes_fields = True

    def __init__(self, export, interval_ms):
        self._export = export
        self._interval = interval_ms / 1000
        self._range_ids = count()
        self._ranges = {}
        self._shards = []
        self._thread = _ThreadState(self._shards)
        self._start_ns = time.time_ns()
        self._warned = False
        # Nothing exports at exit: the daemon thread dies with the process, so
        # what was recorded since its last export, at most one interval, is lost.
        Thread(target=self._run, name="kvcr-otlp", daemon=True).start()

    def get_category_id(self, name):
        """NVTX categories have no metric attribute."""
        return 0

    def mark(self, name, trace_id, fields):
        """Counts by name, status and reason, and adds ``*_blocks`` and
        ``*_bytes`` values above 0. The trace ID and other fields are ignored."""
        event = (
            name,
            fields.get("status", Status.PENDING),
            fields.get("reason", Reason.NONE),
        )
        shard = self._thread.shard
        with shard.lock:
            shard.events[event] = shard.events.get(event, 0) + 1
            for field, value in fields.items():
                if field.endswith(_COUNT_SUFFIXES) and value > 0:
                    key = (name, field)
                    shard.counts[key] = shard.counts.get(key, 0) + value

    def push_range(self, name, trace_id, fields):
        """Times a scope by name; the trace ID and fields are ignored."""
        self._thread.stack.append((name, time.perf_counter()))

    def pop_range(self):
        ended = time.perf_counter()
        name, started = self._thread.stack.pop()
        self._add_span(name, ended - started)

    def start_range(self, name, trace_id, fields):
        """Times a range by name, ending on any thread; the trace ID and
        fields are ignored."""
        range_id = next(self._range_ids)
        self._ranges[range_id] = (name, time.perf_counter())
        return range_id

    def end_range(self, range_id):
        ended = time.perf_counter()
        name, started = self._ranges.pop(range_id)
        self._add_span(name, ended - started)

    def _add_span(self, name, seconds):
        shard = self._thread.shard
        with shard.lock:
            shard.add_span(name, 1, seconds, seconds, seconds)

    def _run(self):
        while True:
            time.sleep(self._interval)
            self._flush()

    def _flush(self):
        """Export what was recorded since the last export; never raises."""
        totals = _Shard()
        for shard in self._shards:
            with shard.lock:
                taken = shard.events, shard.counts, shard.spans
                shard.events, shard.counts, shard.spans = {}, {}, {}
            totals.add(*taken)
        if not (totals.events or totals.counts or totals.spans):
            return True
        start, self._start_ns = self._start_ns, time.time_ns()
        try:
            self._export(totals, start, self._start_ns)
            return True
        except Exception as error:
            log = _LOGGER.debug if self._warned else _LOGGER.warning
            self._warned = True
            log("KVCR OTLP metrics export failed: %s", error)
            return False
