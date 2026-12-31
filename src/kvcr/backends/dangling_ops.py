# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Cancellation, quarantine, and lifecycle events for unresolved remote writes."""

import uuid
from dataclasses import dataclass, replace
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, cast

from ..runtime.core import logger
from ..runtime.local_cuda import _IpcWrite
from ..types import BlockKey, MemoryRef, OpHandle, Reason, TransferError
from .remote_ops import _SourceWriteState, _WriteProbe, _WriteProbeAck

if TYPE_CHECKING:
    from ..runtime.progress import _KVCRProgress
    from .remote_fw_dram import _RemoteFWDram
    from .remote_ops import _SourceWriteOp, _TargetPullOp

_QUARANTINE_PROBE_INTERVAL_SECONDS = 1.0


def _log_resilience_event(error: Exception) -> None:
    log = (
        logger.info
        if isinstance(error, TransferError) and error.state == "quiesced"
        else logger.error
    )
    log("%s", error)


@dataclass
class _SourceWriteStatus:
    submitted: bool = False
    cancel_requested: bool = False
    cancel_deadline: float | None = None
    abandoned: bool = False
    target_incarnation: str | None = None
    accepted_keys: set[BlockKey] | None = None
    cuda_ipc: _IpcWrite | None = None


class _DanglingOps:
    """Progress-thread resilience policy for operations that retain their memory."""

    def __init__(self, backend: "_RemoteFWDram") -> None:
        self._backend = backend
        self.incarnation = uuid.uuid4().hex
        self.dead_incarnations: set[str] = set()
        self.sources: dict[str, str] = {}
        self.source_writes: dict[tuple[str, OpHandle], _SourceWriteStatus] = {}

    def poll_source(
        self, progress: "_KVCRProgress", op: "_SourceWriteOp", *, cancelling: bool
    ) -> tuple[bool, Any | None] | None:
        status = self.source_writes[(op.route[0], op.op_handle)]
        if cancelling and status.cancel_deadline is None:
            config = self._backend._kvcr.config
            status.cancel_deadline = (
                op.deadline
                + (config.abandon_timeout_ms - config.operation_timeout_ms) / 1000
            )
            self._backend._send_write_done(
                progress,
                op.remote_agent,
                op.op_handle,
                False,
                terminal=False,
                reason=op.failure_reason.value,
            )
        result = progress.poll_transfer(
            cast(int, op.transfer_id), require_completion=True
        )
        if (
            result is None
            and cancelling
            and not status.abandoned
            and self._backend._kvcr._clock() >= cast(float, status.cancel_deadline)
        ):
            status.abandoned = True
            self.report_source(op, "uncertain")
            self._backend._progress_outbound.append(replace(op))
        return result

    def finish_source(self, op: "_SourceWriteOp") -> None:
        write_id = (op.route[0], op.op_handle)
        status = self.source_writes.get(write_id)
        if op.state is not _SourceWriteState.WAITING_ACK:
            self.source_writes.pop(write_id, None)
        elif status is not None:
            status.submitted = False  # Native access ended; probes can confirm it.
        local = self._backend._kvcr._local_dram
        if local is not None:
            local._pools.finish_partial_reads(op.op_id, success=op.success)
        if status is not None and op.local_sources:
            local._pools.release_readers(
                op.source_keys, op.local_sources, success=op.success
            )
            op.local_sources = ()
        if status is not None and status.abandoned:
            self.report_source(op, "quiesced")

    def report_source(
        self, op: "_SourceWriteOp", state: Literal["uncertain", "quiesced"]
    ) -> None:
        self._backend._progress_outbound.append(
            TransferError(
                "KVCR source write memory",
                OpHandle(op.op_id[1]),
                state=state,
                source_blocks={
                    key: [
                        MemoryRef(
                            end_point_name=ref.end_point_name,
                            label=ref.label,
                            element_index=ref.element_index,
                        )
                        for ref in descriptors
                    ]
                    for key, descriptors in zip(op.source_keys, op.src_descriptors)
                },
                source_owners={
                    key: "framework" if descriptors[0].framework else "kvcr"
                    for key, descriptors in zip(op.source_keys, op.src_descriptors)
                },
            )
        )

    def poll_target(
        self, progress: "_KVCRProgress", op: "_TargetPullOp", now: float
    ) -> bool:
        if not op.uncertain:
            op.uncertain = True
            self.report_target(op, "uncertain")
            self._backend._progress_outbound.append(replace(op))
            self._backend._invalidate_control_peer(op.remote_ctrl_ep)
        # Probes can be lost during takeover. Retry for one more abandonment
        # interval, keeping the destination quarantined until we have proof.
        elif (
            not op.source_incarnation
            or now < op.retry_probe_at
            or now > op.deadline + self._backend._kvcr.config.abandon_timeout_ms / 1000
        ):
            return False
        op.retry_probe_at = now + _QUARANTINE_PROBE_INTERVAL_SECONDS
        return self.probe(progress, op)

    def report_target(
        self, op: "_TargetPullOp", state: Literal["uncertain", "quiesced"]
    ) -> None:
        self._backend._progress_outbound.append(
            TransferError(
                "KVCR remote write memory",
                op.op_id[1],
                state=state,
                destination_regions=[
                    MemoryRef(
                        end_point_name=ref.end_point_name,
                        label=ref.label,
                        element_index=ref.element_index,
                    )
                    for ref in chain.from_iterable(op.dst_descriptors)
                ],
                destination_owner="kvcr" if op.local_fill else "framework",
            )
        )

    def probe(self, progress: "_KVCRProgress", op: "_TargetPullOp") -> bool:
        return self._backend._send_control(
            progress,
            op.remote_ctrl_ep,
            _WriteProbe(
                op_handle=op.op_id[1],
                source_incarnation=op.source_incarnation,
            ),
        )

    def handle_probe(self, progress: "_KVCRProgress", payload: _WriteProbe) -> None:
        target_agent = payload.target_agent
        handle = payload.op_handle
        reply_to = payload.sender_control_endpoint
        endpoint = payload.source_control_endpoint
        expected = payload.source_incarnation
        if (
            not isinstance(target_agent, str)
            or not target_agent
            or not reply_to
            or not endpoint
        ):
            return
        status = self.source_writes.get((target_agent, handle))
        if expected in (None, self.incarnation):
            # A probe can overtake start_write after a control reconnect. Keep
            # this small cancellation fence until restart, even if no op exists.
            status = self.source_writes.setdefault(
                (target_agent, handle), _SourceWriteStatus()
            )
            status.cancel_requested = True
        response = _WriteProbeAck(
            sender_control_endpoint=endpoint,
            op_handle=handle,
            terminal=expected in (None, self.incarnation)
            and (status is None or not status.submitted),
        )
        if expected and expected in self.dead_incarnations:
            response.dead_incarnation = expected
        self._backend._send_control(progress, reply_to, response)

    def handle_probe_ack(
        self, progress: "_KVCRProgress", payload: _WriteProbeAck
    ) -> None:
        endpoint = payload.sender_control_endpoint
        handle = payload.op_handle
        terminal = payload.terminal
        incarnation = payload.sender_incarnation
        if endpoint is None or not incarnation:
            return
        op = cast(
            "_TargetPullOp | None", progress._in_flight_ops.get(("target", handle))
        )
        if op is None or op.remote_ctrl_ep != endpoint:
            return
        expected = op.source_incarnation
        if expected and payload.dead_incarnation == expected:
            # Guard verifies death or clean shutdown, not just an expired heartbeat.
            # A delayed reply must not overwrite a newer writer identity.
            if self.sources.get(endpoint) in (None, expected):
                self.sources[endpoint] = incarnation
            # A replacement cannot attest to the original CUDA stream or imports.
            if op.ipc_exposed:
                return
            self._backend._refused_writes[("target", handle)] = {
                "success": False,
                "reason": Reason.SOURCE_RESTARTED.value,
            }
        elif expected == incarnation and terminal:
            self._backend._refused_writes[("target", handle)] = {"success": False}
