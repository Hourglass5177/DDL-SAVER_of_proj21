"""Focused persistence tests for offload telemetry."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

from src.integration.vllm.offloading.metrics import (
    OffloadMetrics,
    _MetricsSink,
    aggregate_metrics,
)


def test_sink_retries_short_writes(tmp_path, monkeypatch):
    path = tmp_path / "short-write.jsonl"
    sink = _MetricsSink(path)
    original_write = os.write
    writes = []

    def short_write(fd, payload):
        count = min(3, len(payload))
        writes.append(count)
        return original_write(fd, payload[:count])

    monkeypatch.setattr(os, "write", short_write)
    sink.append(b'{"event":"complete"}\n', immediate=True)

    assert len(writes) > 1
    assert path.read_bytes() == b'{"event":"complete"}\n'


def test_nonterminal_event_flushes_on_periodic_cycle(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "periodic", "scheduler")
    metrics.record("external_lookup", request_id="request-1")

    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        if "external_lookup" in metrics.path.read_text():
            break
        time.sleep(0.02)

    assert "external_lookup" in metrics.path.read_text()


def test_gpu_apc_funnel_is_reduced_into_native_summary(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "gpu-hook", "scheduler")
    metrics.record(
        "gpu_apc_admission_decision",
        success=True,
        blocks=10,
        admitted_blocks=7,
        bypassed_blocks=3,
    )
    metrics.record(
        "gpu_apc_victim_decision",
        success=True,
        blocks=8,
        candidate_blocks=8,
        selected_blocks=0,
        required_blocks=2,
        lru_fallback=True,
        mixed_ready_candidate_blocks=3,
        native_union_loss_blocks=1,
        union_gain_blocks=0,
        reason="insufficient_evidence",
    )
    metrics.record(
        "gpu_apc_victim_applied",
        success=True,
        blocks=2,
        selected_blocks=2,
        applied_blocks=2,
        backed_evicted_blocks=2,
        backing_requested_blocks=1,
        union_loss_blocks=0,
        union_gain_blocks=1,
    )

    funnel = aggregate_metrics(tmp_path, "gpu-hook")["gpu_apc_funnel"]

    assert funnel["gpu_apc_admission_decision"]["totals"] == {
        "admitted_blocks": 7,
        "bypassed_blocks": 3,
    }
    assert funnel["gpu_apc_victim_decision"]["totals"]["lru_fallback"] == 1
    assert funnel["gpu_apc_victim_decision"]["totals"]["native_union_loss_blocks"] == 1
    assert funnel["gpu_apc_victim_applied"]["totals"]["union_gain_blocks"] == 1
    assert funnel["gpu_apc_victim_applied"]["totals"]["backing_requested_blocks"] == 1
    assert funnel["gpu_apc_victim_decision"]["reasons"] == {
        "insufficient_evidence": 1
    }


def test_geometry_and_cpu_to_ssd_store_path_are_reduced(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "tier-path", "scheduler")
    metrics.record(
        "cache_geometry",
        success=True,
        block_tokens=16,
        expected_kv_groups=1,
        gpu_logical_blocks=160,
        cpu_logical_blocks=192,
        ssd_logical_blocks=224,
        cpu_physical_key_blocks=192,
        ssd_physical_key_blocks=224,
        physical_key_block_bytes=10,
        logical_block_bytes=10,
        cpu_bytes=1920,
        ssd_bytes=2240,
    )
    metrics.record(
        "cpu_store_complete",
        success=True,
        completed_blocks=2,
        completed_key_ids=["one", "two"],
    )
    metrics.record(
        "ssd_store_complete",
        success=True,
        completed_blocks=2,
        completed_key_ids=["two", "three"],
    )

    summary = aggregate_metrics(tmp_path, "tier-path")

    assert summary["cache_geometry"]["gpu_logical_blocks"] == 160
    assert summary["cache_geometry"]["physical_key_block_bytes"] == 10
    assert summary["cache_geometry"]["logical_block_bytes"] == 10
    assert summary["tier_store_path"] == {
        "cpu_completed_key_blocks": 2,
        "ssd_completed_key_blocks": 2,
        "cpu_ssd_overlap_key_blocks": 1,
    }


def test_promotion_ssd_lease_tracks_rewrite_ownership(tmp_path):
    metrics = OffloadMetrics(str(tmp_path), "lease", "scheduler")
    metrics.record(
        "promotion_ssd_lease_marked",
        success=True,
        marked_blocks=3,
    )
    metrics.record(
        "promotion_ssd_lease_selected",
        success=True,
        job_id=7,
        leased_blocks=3,
        lower_tier_union_gain_blocks=3,
        key_ids=["premature", "demoted", "open"],
    )
    metrics.record(
        "ssd_store_complete",
        success=True,
        job_id=7,
        completed_blocks=3,
        completed_key_ids=["new-a", "new-b", "new-c"],
    )
    metrics.record(
        "promotion_ssd_lease_selected",
        success=True,
        job_id=9,
        leased_blocks=1,
        lower_tier_union_gain_blocks=1,
        key_ids=["failed"],
    )
    metrics.record(
        "ssd_store_complete",
        success=True,
        job_id=9,
        completed_blocks=0,
        completed_key_ids=[],
        resource_skipped_key_ids=["new-failed"],
    )
    metrics.record(
        "promotion_ssd_lease_demotion_requested",
        success=True,
        blocks=1,
        key_ids=["demoted"],
    )
    metrics.record(
        "ssd_store_complete",
        success=True,
        job_id=8,
        completed_blocks=2,
        completed_key_ids=["premature", "demoted"],
    )
    metrics.record(
        "promotion_ssd_lease_demotion_applied",
        success=True,
        blocks=1,
        key_ids=["demoted"],
    )

    summary = aggregate_metrics(tmp_path, "lease")

    assert summary["promotion_ssd_lease"] == {
        "marked_blocks": 3,
        "selected_blocks": 4,
        "consumed_different_blocks": 3,
        "lower_tier_union_gain_blocks": 3,
        "premature_rewrite_blocks": 1,
        "demote_requested_blocks": 1,
        "demote_backed_blocks": 1,
        "demote_applied_blocks": 1,
        "open_cpu_authoritative_blocks": 2,
        "open_demotion_blocks": 0,
        "backed_not_applied_blocks": 0,
    }


def test_completed_external_load_survives_immediate_sigterm(tmp_path):
    script = """
import os
import signal
import sys
from src.integration.vllm.offloading.metrics import OffloadMetrics

metrics = OffloadMetrics(sys.argv[1], "terminated", "scheduler")
metrics.record(
    "external_gpu_load_completed",
    success=True,
    request_id="request-1",
    block_tokens=16,
    expected_kv_groups=1,
    key_source_classes=[{
        "key_id": "key-1",
        "logical_position": 0,
        "group_index": 0,
        "source": "cpu_primary",
    }],
)
os.kill(os.getpid(), signal.SIGTERM)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=os.getcwd(),
        check=False,
    )

    assert completed.returncode == -signal.SIGTERM
    paths = list(tmp_path.glob("terminated.scheduler.p*.jsonl"))
    assert len(paths) == 1
    events = [json.loads(line) for line in paths[0].read_text().splitlines()]
    assert events[-1]["event"] == "external_gpu_load_completed"
    assert events[-1]["request_id"] == "request-1"
