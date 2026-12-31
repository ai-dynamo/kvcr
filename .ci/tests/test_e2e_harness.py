# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU checks of the E2E harness logic; these never claim a GPU pass."""

import importlib.util
import json
import sys
import types
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import pytest

E2E = Path(__file__).parents[2] / "tests" / "e2e"
sys.path.insert(0, str(E2E))

import run_ci_profile  # noqa: E402
from harness import cases, common, stack, telemetry  # noqa: E402

_SPEC = importlib.util.spec_from_file_location("kvcr_e2e_runner", E2E / "run_e2e.py")
assert _SPEC is not None and _SPEC.loader is not None
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


def sample(metrics, stamp="2026-09-25T10:00:05Z"):
    values = ", ".join(f"{key}={value}" for key, value in metrics.items())
    return (
        f"{stamp} INFO loggers.log: Engine 000: statistics\n"
        f"{stamp} INFO metrics.log: KV Transfer metrics: {values}\n"
    )


def at(second):
    return datetime(2026, 9, 25, 10, 0, second, tzinfo=timezone.utc)


# -- telemetry ---------------------------------------------------------------


def test_metric_names_match_vllm_log_form():
    assert telemetry.metric("kvcr_transfer_blocks", "source_write") == (
        "vllm:kvcr_transfer_blocks:('source_write',)"
    )
    assert telemetry.duration_count("remote_deliver") == (
        "vllm:kvcr_duration_seconds:('remote_deliver', 'success')_count"
    )
    assert telemetry.TIER_READ_BYTES == "vllm:kv_offload_tiering_read_bytes:('1:kvcr',)"


def vllm_sample(metrics, stamp):
    """A metrics line in vLLM's own log format: second-precision stamp."""
    values = ", ".join(f"{key}={value}" for key, value in metrics.items())
    return (
        f"(MainProcess pid=1) INFO {stamp} [metrics.py:108] "
        f"KV Transfer metrics: {values}\n"
    )


# vLLM's stamps carry no year: line_timestamp takes the current one, or the
# previous one when the stamp would lie more than a day ahead. The tests below
# use 2026-09-25 stamps and must read them as that day whenever they run, so
# they freeze the clock: once later in the same year, once early in the next.
TODAY = pytest.mark.parametrize("today", ["2026-09-26", "2027-03-01"])


def freeze_clock(monkeypatch, today):
    now = datetime.fromisoformat(today).replace(tzinfo=timezone.utc)

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz else now.replace(tzinfo=None)

    monkeypatch.setattr(telemetry, "datetime", Frozen)


@TODAY
def test_vllm_stamp_without_a_year_reads_as_the_most_recent_such_day(
    monkeypatch, today
):
    freeze_clock(monkeypatch, today)
    stamp = telemetry.line_timestamp(vllm_sample({"vllm:x": 1}, "09-25 10:00:10"))
    assert stamp == datetime(2026, 9, 25, 10, 0, 10, tzinfo=timezone.utc)


@TODAY
def test_window_same_second_sample_counts_only_when_flushed_after_the_request(
    monkeypatch, today
):
    # vLLM's logger stamps to the second. A request started at 10:00:10.415;
    # a sample flushed at 10:00:10.9 (after Dynamo logged the request at
    # 10:00:10.43) carries its delivery and must count; a sample flushed at
    # 10:00:10.1, before any request line, belongs to the previous request.
    freeze_clock(monkeypatch, today)
    blocks = telemetry.metric(telemetry.TRANSFER_BLOCKS, telemetry.REMOTE_DELIVER)
    year = 2026
    stamp = "09-25 10:00:10"
    start = datetime(year, 9, 25, 10, 0, 10, 415000, tzinfo=timezone.utc)
    end = start.replace(second=14)
    after = (
        vllm_sample({blocks: 5}, "09-25 10:00:00")
        + f"{year}-09-25T10:00:10.430000Z INFO handle_payload: request\n"
        + vllm_sample({blocks: 22}, stamp)
    )
    snapshots, errors = telemetry.parse_log(after)
    assert errors == []
    assert (
        telemetry.window(snapshots, errors, start, end).blocks(telemetry.REMOTE_DELIVER)
        == 22
    )
    before = (
        vllm_sample({blocks: 5}, "09-25 10:00:00")
        + f"{year}-09-25T10:00:09.900000Z INFO handle_payload: previous request\n"
        + vllm_sample({blocks: 11}, stamp)
        + f"{year}-09-25T10:00:10.430000Z INFO handle_payload: this request\n"
    )
    snapshots, errors = telemetry.parse_log(before)
    assert (
        telemetry.window(snapshots, errors, start, end).blocks(telemetry.REMOTE_DELIVER)
        == 0
    )


@TODAY
def test_parse_log_ignores_naive_or_partial_leading_timestamps(monkeypatch, today):
    # Lines that start with a bare date or a zone-less time must not be taken as
    # request stamps: they are naive datetimes and cannot be compared with the
    # aware request start (this crashed TC-01 in CI).
    freeze_clock(monkeypatch, today)
    blocks = telemetry.metric(telemetry.TRANSFER_BLOCKS, telemetry.REMOTE_DELIVER)
    year = 2026
    text = (
        f"{year}-09-25 some tool banner\n"
        f"{year}-09-25T10:00:09 naive stamp without zone\n"
        + vllm_sample({blocks: 3}, "09-25 10:00:10")
    )
    snapshots, errors = telemetry.parse_log(text)
    assert errors == [] and len(snapshots) == 1
    assert snapshots[0].second_precision and snapshots[0].preceded_by is None
    start = datetime(year, 9, 25, 10, 0, 10, 415000, tzinfo=timezone.utc)
    window = telemetry.window(snapshots, errors, start)
    assert window.blocks(telemetry.REMOTE_DELIVER) == 0


def test_parse_log_reads_sglang_native_stats():
    # SGLang's KVCR backend logs one JSON payload per interval, stamped with an
    # epoch; its tuple keys map onto the vLLM metric names the cases use, and
    # the tier read/write bytes are derived from the KVCR transfer bytes.
    payload = {
        "epoch": 1790000010.25,
        "agent": "a",
        "endpoint": "tcp://10.0.0.1:17771",
        "interval_seconds": 5.0,
        "metrics": {
            json.dumps(
                ["counter", "kvcr_transfer_blocks", ["remote_deliver"], "value"]
            ): 22,
            json.dumps(["counter", "kvcr_transfer_blocks", ["local_fill"], "value"]): 2,
            json.dumps(
                ["counter", "kvcr_transfer_bytes", ["local_fill"], "value"]
            ): 4096,
            json.dumps(
                [
                    "histogram",
                    "kvcr_duration_seconds",
                    ["remote_deliver", "success"],
                    "count",
                ]
            ): 1,
            json.dumps(
                [
                    "histogram",
                    "kvcr_duration_seconds",
                    ["remote_deliver", "success"],
                    "bucket_3",
                ]
            ): 1,
            json.dumps(
                ["gauge", "kvcr_state", ["local_g2_allocated_slots"], "value"]
            ): 7,
        },
    }
    text = (
        "[2026-09-25 10:00:10] INFO kvcr_store: KVCR L3 ready: endpoint=x\n"
        "[2026-09-25 10:00:10] INFO kvcr_store: KVCR L3 native stats "
        f"{json.dumps(payload)}\n"
    )
    snapshots, errors = telemetry.parse_log(text)
    assert errors == [] and len(snapshots) == 1
    start = datetime.fromtimestamp(1790000000, tz=timezone.utc)
    window = telemetry.window(snapshots, errors, start)
    assert window.blocks(telemetry.REMOTE_DELIVER) == 22
    assert window.get(telemetry.duration_count(telemetry.REMOTE_DELIVER)) == 1
    # KVCR counts no bytes for remote_deliver: 22 blocks x (4096 / 2) per block.
    assert window.get(telemetry.TIER_READ_BYTES) == 22 * 2048
    assert window.get(telemetry.TIER_WRITE_BYTES) == 4096
    assert window.gauge("local_g2_allocated_slots") == 7
    assert snapshots[0].second_precision is False


def test_sglang_release_telemetry_maps_to_vllm_metrics():
    stats = {
        "kvcr_transfer_blocks[local_fill].counter": 2,
        "kvcr_transfer_bytes[local_fill].counter": 4096,
        "kvcr_transfer_blocks[remote_deliver].counter": 22,
        "kvcr_duration_seconds[remote_deliver,success].count": 1,
        "kvcr_duration_seconds[remote_deliver,success].sum": 0.25,
        "kvcr_duration_seconds[remote_deliver,success].max": 0.25,
        "kvcr_state[local_g2_allocated_slots].gauge": 7,
    }
    text = (
        "2026-09-25T10:00:10.500000Z INFO kvcr_store: KVCR L3 ready: endpoint=x\n"
        "2026-09-25T10:00:15.500000Z INFO telemetry: KVCR telemetry rank=0 "
        f"interval_s=5.000000 stats={json.dumps(stats, sort_keys=True)}\n"
        "[2026-09-25 10:00:20 TP0] KVCR telemetry rank=0 interval_s=5.000000 "
        f"stats={json.dumps({'kvcr_state[local_g2_allocated_slots].gauge': 3})}\n"
    )
    snapshots, errors = telemetry.parse_log(text)
    assert errors == [] and len(snapshots) == 2
    assert snapshots[0].second_precision is False
    assert snapshots[1].second_precision is True
    start = datetime(2026, 9, 25, 10, 0, 10, tzinfo=timezone.utc)
    window = telemetry.window(snapshots, errors, start)
    assert window.blocks(telemetry.REMOTE_DELIVER) == 22
    assert window.get(telemetry.duration_count(telemetry.REMOTE_DELIVER)) == 1
    # KVCR counts no bytes for remote_deliver: 22 blocks x (4096 / 2) per block.
    assert window.get(telemetry.TIER_READ_BYTES) == 22 * 2048
    assert window.get(telemetry.TIER_WRITE_BYTES) == 4096
    assert window.gauge("local_g2_allocated_slots") == 3


def test_window_sums_intervals_and_keeps_latest_gauge():
    blocks = telemetry.metric(telemetry.TRANSFER_BLOCKS, telemetry.REMOTE_DELIVER)
    gauge = telemetry.metric(telemetry.STATE, "pinned_keys")
    text = (
        sample({blocks: 3, gauge: 7}, "2026-09-25T10:00:01Z")
        + sample({blocks: 4, gauge: 2}, "2026-09-25T10:00:06Z")
        + sample({blocks: 9, gauge: 0}, "2026-09-25T10:00:30Z")
        + "2026-09-25T10:00:31Z INFO metrics.log: KV Transfer metrics: vllm:x=1"
    )
    snapshots, errors = telemetry.parse_log(text)
    assert errors == [] and len(snapshots) == 3  # the trailing partial line waits
    window = telemetry.window(snapshots, errors, at(5), at(10))
    assert window.blocks(telemetry.REMOTE_DELIVER) == 4
    assert window.gauge("pinned_keys") == 2
    assert window.samples == 1 and window.first_after_end is True
    everything = telemetry.window(snapshots, errors, at(0))
    assert everything.blocks(telemetry.REMOTE_DELIVER) == 16
    assert everything.gauge("pinned_keys") == 0


def test_window_flags_positive_failed_and_partial_kvcr_metrics():
    failed = telemetry.duration_count(telemetry.REMOTE_DELIVER, "failed")
    partial = telemetry.duration_count(telemetry.REMOTE_DELIVER, "partial")
    text = sample({failed: 0, partial: 1})
    snapshots, errors = telemetry.parse_log(text)
    window = telemetry.window(snapshots, errors, at(0))
    assert [entry["metric"] for entry in window.peer_failures] == [partial]
    snapshots, errors = telemetry.parse_log(sample({failed: 2, partial: 0}))
    window = telemetry.window(snapshots, errors, at(0))
    assert [entry["metric"] for entry in window.peer_failures] == [failed]


def test_window_flags_failed_kvcr_store_jobs_but_not_failed_loads():
    # A store that finds no room in the pool moves only vLLM's tiering counter.
    # The load-side counter also moves on an expected partial delivery, so it
    # is not a failure by itself.
    stores = "vllm:kv_offload_tiering_cascade_job_failures:('1:kvcr',)"
    loads = "vllm:kv_offload_tiering_promotion_job_failures:('1:kvcr',)"
    other_tier = "vllm:kv_offload_tiering_cascade_job_failures:('0:cpu',)"
    assert telemetry.STORE_FAILURES == stores
    snapshots, errors = telemetry.parse_log(
        sample({stores: 2, loads: 1, other_tier: 3})
    )
    window = telemetry.window(snapshots, errors, at(0))
    assert errors == []
    assert [(e["metric"], e["value"]) for e in window.peer_failures] == [(stores, 2)]
    snapshots, errors = telemetry.parse_log(sample({stores: 0, loads: 1}))
    assert telemetry.window(snapshots, errors, at(0)).peer_failures == []


def test_parse_log_reports_incomplete_lines():
    text = "2026-09-25T10:00:05Z INFO KV Transfer metrics: vllm:a=1, vllm:b=oops\n"
    snapshots, errors = telemetry.parse_log(text)
    assert snapshots == [] and errors and "incomplete" in errors[0]


def test_latest_gauge_reads_the_last_sample(tmp_path):
    gauge = telemetry.metric(telemetry.STATE, "local_g2_allocated_slots")
    log = tmp_path / "worker.log"
    log.write_text(sample({gauge: 40}, "2026-09-25T10:00:01Z") + sample({gauge: 41}))
    assert telemetry.latest_gauge(log, "local_g2_allocated_slots") == 41
    assert telemetry.latest_gauge(log, "missing") is None


# -- token comparison --------------------------------------------------------


def body(prompt, completion, finish="length", extra=None):
    payload = {
        "choices": [{"text": "x", "finish_reason": finish}],
        "usage": {"prompt_tokens_details": {"cached_tokens": 128}},
        "nvext": {"prompt_token_ids": prompt, "completion_token_ids": completion},
    }
    payload["nvext"].update(extra or {})
    return payload


def test_extract_sample_and_identical_tokens_pass():
    reference = common.extract_sample(body([1, 2, 3], [7, 8]))
    observed = common.extract_sample(body([1, 2, 3], [7, 8]))
    assert common.compare_tokens(reference, observed) == []
    assert common.cached_tokens(body([1], [2])) == 128


@pytest.mark.parametrize(
    "observed, expected",
    [
        (body([1, 2, 3], [7, 9]), "diverge at position 1"),
        (body([1, 2, 3], [7]), "length 1 != reference 2"),
        (body([1, 2, 4], [7, 8]), "prompt token IDs differ"),
        (body([1, 2, 3], [7, 8], finish="stop"), "finish reason"),
    ],
)
def test_compare_tokens_reports_every_kind_of_mismatch(observed, expected):
    reference = common.extract_sample(body([1, 2, 3], [7, 8]))
    problems = common.compare_tokens(reference, common.extract_sample(observed))
    assert any(expected in problem for problem in problems)


def test_missing_token_ids_is_blocked_not_failed():
    with pytest.raises(common.BlockedError):
        common.extract_sample({"choices": [{"text": "x"}], "nvext": {}})
    with pytest.raises(common.BlockedError):
        common.extract_sample(
            {
                "choices": [],
                "nvext": {"completion_token_ids": [1], "prompt_token_ids": "x"},
            }
        )


def test_expected_hit_blocks_excludes_last_block_and_caps_by_shared_prefix():
    assert common.expected_hit_blocks(64 * 10, 64 * 10) == 9
    assert common.expected_hit_blocks(64 * 10 + 1, 64 * 10) == 10
    assert common.expected_hit_blocks(64 * 40, 64 * 20 + 5) == 20
    assert common.expected_hit_blocks(0, 100) == 0


# -- prompts -----------------------------------------------------------------


def test_prompts_share_only_the_intended_prefix():
    prompts = cases.Prompts("abc", cases.room_numbers("abc"))
    texts = prompts.all()
    assert len(set(texts.values())) == len(texts)
    p1 = prompts.tc02_p1
    assert texts["tc02_full"].startswith(p1) and texts["tc02_partial"].startswith(p1)
    assert texts["tc02_full"][len(p1) :] != texts["tc02_partial"][len(p1) :]
    assert not texts["tc02_absent"].startswith(p1.split("\n\n")[0])
    assert all(text.endswith(prompts.room_question) for text in texts.values())


# -- case results, BLOCKED handling, JUnit -----------------------------------


def test_case_result_status_follows_checks():
    result = common.CaseResult("TC-09", "x", "R9")
    result.check("a", True)
    result.check("b", False, "why")
    result.finish()
    assert result.status == common.FAIL
    empty = common.CaseResult("TC-09", "x", "R9")
    empty.finish()
    assert empty.status == common.FAIL and "no checks" in empty.error


def test_run_case_maps_blocked_and_exceptions_to_statuses(monkeypatch):
    def blocked(_ctx):
        raise common.BlockedError("needs Linux 6.5")

    def broken(_ctx):
        raise RuntimeError("boom")

    monkeypatch.setitem(cases.CASES, "TC-B", blocked)
    monkeypatch.setitem(cases.CASES, "TC-X", broken)
    ctx = types.SimpleNamespace(current=None)
    assert cases.run_case("TC-B", ctx).status == common.BLOCKED
    failed = cases.run_case("TC-X", ctx)
    assert failed.status == common.FAIL and "boom" in failed.error


def test_junit_marks_blocked_as_skipped_and_fail_as_failure(tmp_path):
    run = {
        "started_at": "2026-09-25T10:00:00+00:00",
        "cases": [
            {
                "case": "TC-01",
                "title": "a",
                "status": "PASS",
                "checks": [{"name": "n", "passed": True, "detail": "d"}],
                "error": None,
            },
            {
                "case": "TC-02",
                "title": "b",
                "status": "FAIL",
                "checks": [{"name": "n", "passed": False, "detail": "d"}],
                "error": "bad",
            },
            {
                "case": "TC-04",
                "title": "c",
                "status": "BLOCKED",
                "checks": [],
                "error": "kernel",
            },
        ],
    }
    common.write_junit(tmp_path, run)
    suite = ET.parse(tmp_path / "junit.xml").getroot()
    assert suite.attrib["tests"] == "3"
    assert suite.attrib["failures"] == "1" and suite.attrib["skipped"] == "1"
    kinds = [child.tag for case in suite for child in case]
    assert kinds == ["system-out", "failure", "skipped"]


# -- stack configuration -----------------------------------------------------


def test_guard_and_nonguard_tier_configs(tmp_path, monkeypatch):
    monkeypatch.setattr(stack.Stack, "advertise_host", staticmethod(lambda: "10.0.0.5"))
    settings = stack.Settings(model="m", output=tmp_path, mode=stack.GUARD)
    guard = stack.Stack(settings, tmp_path / "g")
    tier = guard.tier_config(1)
    assert tier["kvcr_service_socket_path"].endswith("memory-1.sock")
    assert tier["compatibility_digest"] == settings.compatibility_digest
    assert tier["control_ports"] == [17772] and "secondary_g2_slots" not in tier
    plain = stack.Stack(
        stack.Settings(model="m", output=tmp_path, mode=stack.NON_GUARD), tmp_path / "n"
    )
    plain_tier = plain.tier_config(0)
    assert plain_tier["secondary_g2_slots"] == 256
    assert "kvcr_service_socket_path" not in plain_tier
    command = guard.worker_command(0, kvcr=False)
    assert "--kv-transfer-config" not in command and "--data-parallel-size" in command
    with_kvcr = guard.worker_command(0, kvcr=True)
    transfer = json.loads(with_kvcr[with_kvcr.index("--kv-transfer-config") + 1])
    assert transfer["kv_connector_extra_config"]["secondary_tiers"][0]["type"] == "kvcr"


def test_frontend_starts_with_the_kvcr_router_policy(tmp_path):
    settings = stack.Settings(model="m", output=tmp_path, mode=stack.GUARD)
    command = stack.Stack(settings, tmp_path / "g").frontend_command(8000)
    assert command[command.index("--router-mode") + 1] == "kv"
    policy = Path(command[command.index("--router-policy-config") + 1])
    assert policy.read_text() == "worker_selection:\n  aggregated:\n    type: kvcr\n"
    disagg = stack.Settings(
        model="m", output=tmp_path, mode=stack.GUARD, topology="disagg"
    )
    command = stack.Stack(disagg, tmp_path / "d").frontend_command(8000)
    policy = Path(command[command.index("--router-policy-config") + 1])
    assert policy.read_text() == "worker_selection:\n  prefill:\n    type: kvcr\n"


def test_disagg_prefill_worker_attaches_the_state_agent(tmp_path, monkeypatch):
    # Dynamo reads dynamo_state_agent only from the top-level extra config.
    monkeypatch.setattr(stack.Stack, "advertise_host", staticmethod(lambda: "10.0.0.5"))
    settings = stack.Settings(
        model="m", output=tmp_path, mode=stack.GUARD, topology="disagg"
    )
    command = stack.Stack(settings, tmp_path / "d").worker_command(0, kvcr=True)
    transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
    assert transfer["kv_connector"] == "MultiConnector"
    extra = transfer["kv_connector_extra_config"]
    kvcr = extra["connectors"][0]["kv_connector_extra_config"]
    assert extra["dynamo_state_agent"] == {
        "raw_advertise_host": "10.0.0.5",
        "cache_owner_ids": {"0": stack.Stack.cache_owner_id(0)},
    }
    # vLLM's OffloadingConnector rejects keys that it does not declare.
    assert "dynamo_state_agent" not in kvcr
    off = stack.Settings(
        model="m",
        output=tmp_path,
        mode=stack.GUARD,
        topology="disagg",
        state_agent=False,
    )
    command = stack.Stack(off, tmp_path / "o").worker_command(0, kvcr=True)
    transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
    assert set(transfer["kv_connector_extra_config"]) == {"connectors"}


def test_worker_evidence_saves_the_launched_transfer_config(tmp_path, monkeypatch):
    monkeypatch.setattr(stack.Stack, "advertise_host", staticmethod(lambda: "10.0.0.5"))
    launched = {}

    def spawn(self, name, command, env):
        launched[name] = command
        return types.SimpleNamespace(name=name)

    monkeypatch.setattr(stack.Stack, "_spawn", spawn)
    flag = "--kv-transfer-config"
    for topology, gpus in (("agg", (0, 1)), ("disagg", (0, 0, 1))):
        settings = stack.Settings(
            model="m", output=tmp_path, mode=stack.GUARD, topology=topology, gpus=gpus
        )
        run = stack.Stack(settings, tmp_path / topology)
        for index in range(len(gpus)):
            for kvcr in (True, False):
                run.start_worker(index, kvcr=kvcr)
                command = launched[f"worker-{index}"]
                evidence = run.evidence / f"worker-{index}.kv-transfer-config.json"
                expected = (
                    json.loads(command[command.index(flag) + 1])
                    if flag in command
                    else None
                )
                assert json.loads(evidence.read_text()) == expected, (topology, index)
        run.reset_discovery()


# -- model fetch -------------------------------------------------------------


def fake_dynamo(tmp_path, monkeypatch, body):
    """Put a dynamo.common.model_fetch whose fetch_model runs `body` on the path."""
    package = tmp_path / "fake" / "dynamo" / "common"
    package.mkdir(parents=True)
    for init in (package.parent / "__init__.py", package / "__init__.py"):
        init.write_text("")
    (package / "model_fetch.py").write_text(
        f"import asyncio\n\n\nasync def fetch_model(name):\n    {body}\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fake"))


def fetching_stack(tmp_path, **settings):
    return stack.Stack(
        stack.Settings(model="org/model", output=tmp_path, **settings), tmp_path / "s"
    )


def test_fetch_model_downloads_the_model_the_way_an_engine_does(tmp_path, monkeypatch):
    fake_dynamo(tmp_path, monkeypatch, "print('fetched', name)")
    fetching_stack(tmp_path).fetch_model()
    assert (tmp_path / "s" / "model-fetch.log").read_text() == "fetched org/model\n"


@pytest.mark.parametrize(
    "body, timeout, error",
    [
        ("raise OSError('no route to the hub')", 600, "exited with status 1"),
        ("await asyncio.sleep(60)", 0.5, "timed out"),
    ],
)
def test_fetch_model_stops_the_run_when_the_download_does_not_finish(
    tmp_path, monkeypatch, body, timeout, error
):
    fake_dynamo(tmp_path, monkeypatch, body)
    fetching = fetching_stack(tmp_path, readiness_timeout=timeout)
    with pytest.raises(common.ValidationError, match=error):
        fetching.fetch_model()


def test_kernel_release_parsing(monkeypatch):
    monkeypatch.setattr(stack.platform, "release", lambda: "5.15.0-1055-aws")
    assert stack.kernel_release() == (5, 15) < stack.MIN_GUARD_KERNEL
    monkeypatch.setattr(stack.platform, "release", lambda: "6.14.0-37-generic")
    assert stack.kernel_release() >= stack.MIN_GUARD_KERNEL
    monkeypatch.setattr(stack.platform, "release", lambda: "weird")
    assert stack.kernel_release() == (0, 0)


# -- runner arguments --------------------------------------------------------


def test_vllm_ci_matrix(tmp_path):
    profiles = {
        name: profile
        for name, profile in run_ci_profile.load_profiles().items()
        if profile["engine"] == "vllm"
    }
    assert set(profiles) == {
        f"vllm-{family}-{topology}-{mode}"
        for family in ("dense", "gdn", "mamba")
        for topology in ("agg", "disagg")
        for mode in ("nonguard", "guard")
    }
    for name, profile in profiles.items():
        command = run_ci_profile.build_command(profile, tmp_path)
        args = runner.arguments(command[3:])  # Skip python -u run_e2e.py.
        assert args.mode == profile["mode"], name
        assert ("TC-04" in args.cases) == (args.mode == stack.GUARD), name


def test_sglang_ci_matrix(tmp_path):
    profiles = {
        name: profile
        for name, profile in run_ci_profile.load_profiles().items()
        if profile["engine"] == "sglang"
    }
    assert "sglang-hicache-dense-agg" in profiles
    for name, profile in profiles.items():
        command = run_ci_profile.build_command(profile, tmp_path)
        args = runner.arguments(command[3:])  # Skip python -u run_e2e.py.
        assert args.engine == "sglang" and args.mode == stack.NON_GUARD, name
        assert args.model_revision == profile["revision"], name
        assert args.cases == ["TC-01", "TC-02", "TC-03"], name


def test_arguments_validate_gpus_and_cases(tmp_path):
    args = runner.arguments(["--output-dir", str(tmp_path), "--cases", "tc-01, TC-04"])
    assert args.gpus == [0, 1] and args.cases == ["TC-01", "TC-04"]
    for bad in (
        ["--gpus", "0"],
        ["--gpus", "1,1"],
        ["--cases", "TC-99"],
        ["--http-port", "8001"],
        ["--timeout", "0"],
    ):
        with pytest.raises(SystemExit):
            runner.arguments(["--output-dir", str(tmp_path), *bad])


DISAGG = [
    "--topology",
    "disagg",
    "--gpus",
    "0,0,1",
    "--gpu-memory-utilization",
    "0.35",
]
SERVICES = ["--external-services", "svc", "--compatibility-digest", "d"]


@pytest.mark.parametrize(
    "extra, deployment, topology, layout",
    [
        ([], "aggregated", "agg", "single-container"),
        (SERVICES, "aggregated", "agg", "sidecar"),
        ([*DISAGG, *SERVICES], "disaggregated", "disagg", "sidecar"),
    ],
)
def test_result_tells_the_deployment_from_the_process_layout(
    tmp_path, extra, deployment, topology, layout
):
    output = tmp_path / "out"
    runner.Runner(runner.arguments(["--output-dir", str(output), *extra]))
    saved = json.loads((output / "result.json").read_text())
    assert (saved["deployment"], saved["topology"], saved["layout"]) == (
        deployment,
        topology,
        layout,
    )


def test_runner_refuses_non_empty_output(tmp_path):
    (tmp_path / "stale").write_text("x")
    args = runner.arguments(["--output-dir", str(tmp_path)])
    with pytest.raises(common.ValidationError):
        runner.Runner(args)


def test_discovery_instance_ids_reads_url_encoded_record_names(tmp_path):
    settings = stack.Settings(model="m", output=tmp_path, mode=stack.NON_GUARD)
    s = stack.Stack(settings, tmp_path / "s")
    s.base_env()
    root = Path(s.discovery.name)
    (root / "v1" / "instances").mkdir(parents=True)
    (root / "v1" / "models").mkdir(parents=True)
    for name in (
        "dynamo%2Fbackend%2Fgenerate%2Fc69d07089b72b3c9",
        "dynamo%2Fbackend%2Fclear%5Fkv%5Fblocks%2Fc69d07089b72b3c9",
    ):
        (root / "v1" / "instances" / name).write_text("{}")
    (root / "v1" / "models" / "dynamo%2Fbackend%2Fgenerate%2F4ee6").write_text("{}")
    (
        root / "v1" / "instances" / "dynamo%2Fbackend%2Fworker%5Fkv%5Fquery%2Fabcd"
    ).write_text("{}")
    (root / "other").mkdir()
    (root / "other" / "ff").write_text("{}")
    assert s.discovery_instance_ids() == {str(0xC69D07089B72B3C9), str(0x4EE6)}
    assert str(0xC69D07089B72B3C9) == "14311602924402422729"
    s.reset_discovery()


def test_state_agent_config_only_in_guard_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(stack.Stack, "advertise_host", staticmethod(lambda: "10.0.0.5"))
    guard = stack.Stack(
        stack.Settings(model="m", output=tmp_path, mode=stack.GUARD), tmp_path / "g"
    )
    extra = guard.transfer_config(1)["kv_connector_extra_config"]
    agent = extra["dynamo_state_agent"]
    assert agent["raw_advertise_host"] == "10.0.0.5"
    assert agent["cache_owner_ids"] == {"0": stack.Stack.cache_owner_id(1)}
    assert stack.Stack.cache_owner_id(1).endswith("/" + "0" * 31 + "1")
    plain = stack.Stack(
        stack.Settings(model="m", output=tmp_path, mode=stack.NON_GUARD), tmp_path / "n"
    )
    assert (
        "dynamo_state_agent"
        not in plain.transfer_config(0)["kv_connector_extra_config"]
    )
    off = stack.Stack(
        stack.Settings(model="m", output=tmp_path, mode=stack.GUARD, state_agent=False),
        tmp_path / "o",
    )
    assert (
        "dynamo_state_agent" not in off.transfer_config(0)["kv_connector_extra_config"]
    )


# -- negative verdicts (review of #103) ----------------------------------------


def _ctx(**geometry):
    return cases.Context(
        None,
        None,
        None,
        {},
        index_wait=0,
        telemetry_timeout=0,
        recovery_timeout=0,
        **geometry,
    )


def test_zero_hit_replacement_recovery_fails():
    # A replacement that answers correctly but recomputed the prefix is not a recovery.
    assert cases.hit_verdict(0, 64) == (False, "cached_tokens=0 (block 64)")
    assert cases.hit_verdict(1472, 64)[0]
    assert not cases.hit_verdict(1500, 576)[0], "hybrid hits must be 576-aligned"
    assert not cases.hit_verdict(1472, 64, max_blocks=10)[0], (
        "above the shared-prefix bound"
    )


def test_filler_prompts_are_never_seen_and_distinct():
    # Eviction fillers must not share a prefix with the measured prompt or each
    # other, or they would be cache hits instead of evicting anything.
    prompts = cases.Prompts("run", cases.room_numbers("run"))
    fillers = [prompts.filler(i) for i in range(4)]
    assert len(set(fillers)) == 4
    assert prompts.tc01 not in fillers
    assert all(not f.startswith(prompts.tc01[:40]) for f in fillers)
    assert all(f.count(cases.PARAGRAPH) == prompts.sections for f in fillers)
    assert prompts.short_filler(0).startswith("runy0 ")
    assert prompts.short_filler(0).count(cases.PARAGRAPH) == 4


def test_missing_ssm_pages_fail_hybrid_delivery():
    page = 18874368  # Qwen3.5-4B KVCR page: 94371840 bytes / 5 pages
    strict = _ctx(hit_block_tokens=576, ssm_groups=3, page_bytes=page)
    assert strict.delivery_covers(5, 2), "2 attention + 3 SSM pages"
    assert not strict.delivery_covers(2, 2), "attention pages only: SSM state missing"
    assert not strict.delivery_covers(4, 2), "one SSM group missing"
    assert not strict.delivery_covers(6, 2), "an extra page is also wrong"
    assert strict.expected_pages(2) == "2+3*1"
    result = common.CaseResult("TC-05", "x", "perf")
    strict.bytes_match_pages(result, "short", 4 * page, 5)
    strict.bytes_match_pages(result, "exact", 5 * page, 5)
    assert [check.passed for check in result.checks] == [False, True]

    # Without the geometry the check is only a lower bound; that is why the
    # hybrid job must pass --ssm-groups and --page-bytes.
    lenient = _ctx(hit_block_tokens=576)
    assert lenient.delivery_covers(2, 2)
    lenient.bytes_match_pages(result, "skipped", 1, 5)
    assert len(result.checks) == 2


@pytest.mark.parametrize("source_result", ["success", "partial"])
def test_partial_delivery_accepts_both_source_write_labels(monkeypatch, source_result):
    # KVCR 0.2.0 labels the source side of a partial delivery "success"; since
    # kvcr#155 it is "partial", like the target side.
    page = 7340032
    source = {
        telemetry.metric(telemetry.TRANSFER_BLOCKS, telemetry.SOURCE_WRITE): 11,
        telemetry.metric(telemetry.TRANSFER_BYTES, telemetry.SOURCE_WRITE): 11 * page,
        telemetry.duration_count(telemetry.TRANSFER): 1,
        telemetry.duration_count(telemetry.SOURCE_WRITE, source_result): 1,
    }
    target = {
        telemetry.metric(telemetry.TRANSFER_BLOCKS, telemetry.REMOTE_DELIVER): 11,
        telemetry.TIER_READ_BYTES: 11 * page,
        telemetry.duration_count(telemetry.REMOTE_DELIVER, "partial"): 1,
    }
    windows = {}
    for worker, metrics in ((0, source), (1, target)):
        snapshots, errors = telemetry.parse_log(sample(metrics))
        windows[worker] = telemetry.window(snapshots, errors, at(0))
    ctx = _ctx()
    monkeypatch.setattr(
        ctx, "wait_window", lambda worker, start, predicate, **kwargs: windows[worker]
    )
    stamp = "2026-09-25T10:00:00Z"
    partial = common.CaseResult("TC-02", "x", "R2")
    ctx.peer_transfer_checks(
        partial,
        source=0,
        target=1,
        start=stamp,
        hit_blocks=11,
        label="partial",
        allow_partial=True,
    )
    assert [check.name for check in partial.checks if not check.passed] == []
    # The same telemetry is not acceptable where a whole prefix was expected.
    full = common.CaseResult("TC-03", "x", "R4")
    ctx.peer_transfer_checks(
        full, source=0, target=1, start=stamp, hit_blocks=11, label="full"
    )
    assert not all(check.passed for check in full.checks)
