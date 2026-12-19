# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for bounded intra-job parallel SSD reads in ``NativeKVEngine``.

A load job with at least ``read_parallel_min_chunks`` readable items is split
into ``read_sub_batch_chunks`` sub-batches; at most
``read_max_parallel_batches`` of them are active per job, sub-batches rotate
round-robin across jobs and the global in-flight chunk/byte budgets bound how
many are dispatched.  Small jobs keep the original sequential path.  One job
still produces one ``FinishedJob``: sub-batch results are aggregated in
original order and only the longest contiguous successful prefix is reported
as ``successful_keys``.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path

import numpy as np
import pytest

from tests.v1.kv_offload.conftest import make_offloading_config
from tests.v1.kv_offload.tiering.test_fs_tier import key, make_job
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.tiering.base import ParentContext
from vllm.v1.kv_offload.tiering.native_ssd.manager import NativeSsdTierManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

try:
    from vllm.fs_io_C import NativeKVEngine
except ImportError:  # pragma: no cover - only on unbuilt checkouts
    NativeKVEngine = None  # type: ignore[assignment,misc]

pytestmark = pytest.mark.skipif(
    NativeKVEngine is None,
    reason="the native KV engine tests require a built fs_io_C extension",
)

_SLOT_BYTES = 4096
_ALIGN = 4096


# ---------------------------------------------------------------------------
# Engine helpers
# ---------------------------------------------------------------------------


def _key(n: int) -> bytes:
    return f"k{n:04d}".encode()


def _fill_source_chunks(region: np.ndarray, count: int) -> None:
    width = region.shape[1]
    idx = np.arange(width, dtype=np.int64)
    for i in range(count):
        region[i] = ((idx * 37 + (i + 1) * 101 + (idx >> 8)) % 251).astype(np.uint8)


class _ParallelSlots:
    """A DRAM region plus a NativeKVEngine with parallel read defaults."""

    def __init__(
        self,
        tmp_path,
        *,
        num_slots: int = 64,
        num_chunks: int = 128,
        read_threads: int = 2,
        write_threads: int = 1,
        max_inflight_jobs: int = 16,
        read_parallel_min_chunks: int = 64,
        read_sub_batch_chunks: int = 32,
        read_max_parallel_batches: int = 2,
        read_max_inflight_chunks: int = 0,
        read_max_inflight_bytes: int = 0,
        read_congestion_min_jobs: int = 0,
        name: str = "slots.bin",
    ):
        self.slot_bytes = _SLOT_BYTES
        self.region = np.zeros((num_chunks, self.slot_bytes), dtype=np.uint8)
        _fill_source_chunks(self.region, num_slots)
        self.path = Path(tmp_path) / name
        self.engine = NativeKVEngine(
            str(self.path),
            num_slots,
            self.slot_bytes,
            self.region.ctypes.data,
            num_chunks,
            self.slot_bytes,
            read_threads,
            write_threads,
            max_inflight_jobs,
            0,
            _ALIGN,
            read_parallel_min_chunks=read_parallel_min_chunks,
            read_sub_batch_chunks=read_sub_batch_chunks,
            read_max_parallel_batches=read_max_parallel_batches,
            read_max_inflight_chunks=read_max_inflight_chunks,
            read_max_inflight_bytes=read_max_inflight_bytes,
            read_congestion_min_jobs=read_congestion_min_jobs,
        )

    def source(self, chunk: int) -> bytes:
        return self.region[chunk].tobytes()

    def store(self, keys, chunks, job_id: int = 1):
        assert self.engine.submit_store(job_id, keys, chunks) is True
        assert self.engine.drain(10.0) is True
        return self.engine.poll_finished()

    def shutdown(self) -> None:
        self.engine.set_io_paused(False, False)
        self.engine.shutdown()


def _store_keys(slots: _ParallelSlots, keys, job_id: int = 1):
    results = slots.store(keys, list(range(len(keys))), job_id=job_id)
    assert len(results) == 1 and results[0]["success"] is True
    return results[0]


def _drain(engine, timeout: float = 10.0):
    assert engine.drain(timeout) is True
    return engine.poll_finished()


def _load(slots: _ParallelSlots, job_id: int, keys, chunks):
    assert slots.engine.submit_load(job_id, keys, chunks) is True
    results = _drain(slots.engine)
    assert len(results) == 1
    return results[0]


def _wait_until(predicate, timeout: float = 5.0, message: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {message}"
        time.sleep(0.001)


def _wait_results(engine, count: int, timeout: float = 5.0):
    results = []
    deadline = time.monotonic() + timeout
    while len(results) < count:
        results.extend(engine.poll_finished())
        if len(results) >= count:
            break
        assert time.monotonic() < deadline, "timed out waiting for engine results"
        time.sleep(0.001)
    return results


# ---------------------------------------------------------------------------
# Engine: dispatch, budgets and sequential fallback
# ---------------------------------------------------------------------------


def test_small_load_keeps_sequential_path_and_threshold_job_splits(tmp_path):
    slots = _ParallelSlots(tmp_path, num_slots=70, num_chunks=140, read_threads=2)
    try:
        keys = [_key(i) for i in range(65)]
        _store_keys(slots, keys)

        # 63 readable items stay on the legacy single-task path.
        small = keys[:63]
        small_result = _load(slots, 100, small, list(range(70, 133)))
        assert small_result["success"] is True
        assert list(small_result["successful_keys"]) == small
        assert small_result["transfer_bytes"] == 63 * slots.slot_bytes
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 0
        assert stats["parallel_read_jobs"] == 0
        assert stats["queued_read_tasks"] == 0

        # 65 items split into 32 + 32 + 1 sub-batches.
        big = keys
        big_result = _load(slots, 101, big, list(range(70, 135)))
        assert big_result["success"] is True
        assert list(big_result["successful_keys"]) == big
        assert big_result["transfer_bytes"] == 65 * slots.slot_bytes
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 3
        assert stats["read_batches_completed"] == 3
        assert stats["peak_inflight_read_chunks"] == 64  # 2 x 32, never 3 batches
        assert stats["parallel_read_jobs"] == 0
        assert stats["inflight_read_chunks"] == 0
        for i, chunk in enumerate(range(70, 135)):
            assert np.array_equal(slots.region[chunk], slots.region[i])
    finally:
        slots.shutdown()


@pytest.mark.parametrize("budget_kind", ["chunks", "bytes"])
def test_inflight_budget_bounds_dispatched_sub_batches(tmp_path, budget_kind):
    if budget_kind == "chunks":
        budget = {"read_max_inflight_chunks": 32}
    else:
        budget = {"read_max_inflight_bytes": 32 * _SLOT_BYTES}
    slots = _ParallelSlots(
        tmp_path, num_slots=64, num_chunks=192, read_threads=2, **budget
    )
    try:
        keys = [_key(i) for i in range(64)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, keys, list(range(64, 128))) is True
        assert slots.engine.submit_load(2, keys, list(range(128, 192))) is True

        # Only one 32-chunk sub-batch fits the budget across both jobs.
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 1
        assert stats["queued_read_tasks"] == 1
        assert stats["running_read_tasks"] == 0
        assert stats["inflight_read_chunks"] == 32
        assert stats["inflight_read_bytes"] == 32 * slots.slot_bytes
        assert stats["peak_inflight_read_chunks"] == 32
        assert stats["peak_inflight_read_bytes"] == 32 * slots.slot_bytes
        assert stats["parallel_read_jobs"] == 2
        assert stats["pending_read_jobs"] == 2
        # Both jobs load the same 64 keys, so each slot carries two refs.
        assert stats["pinned_slots"] == 64

        slots.engine.set_io_paused(False, False)
        results = _drain(slots.engine)
        by_id = {r["job_id"]: r for r in results}
        assert set(by_id) == {1, 2}
        for job_id, dest_start in ((1, 64), (2, 128)):
            result = by_id[job_id]
            assert result["success"] is True
            assert list(result["successful_keys"]) == keys
            assert result["transfer_bytes"] == 64 * slots.slot_bytes
            for i in range(64):
                assert np.array_equal(slots.region[dest_start + i], slots.region[i])
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 4
        assert stats["read_batches_completed"] == 4
        assert stats["peak_inflight_read_chunks"] == 32
        assert stats["peak_inflight_read_bytes"] == 32 * slots.slot_bytes
        assert stats["inflight_read_chunks"] == 0
        assert stats["inflight_read_bytes"] == 0
        assert stats["parallel_read_jobs"] == 0
        assert stats["pending_read_jobs"] == 0
    finally:
        slots.shutdown()


def test_at_most_two_sub_batches_are_active_per_job(tmp_path):
    slots = _ParallelSlots(tmp_path, num_slots=128, num_chunks=256, read_threads=4)
    try:
        keys = [_key(i) for i in range(128)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, keys, list(range(128, 256))) is True

        # A 128-item job has four sub-batches, but only two are active.
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 2
        assert stats["queued_read_tasks"] == 2
        assert stats["inflight_read_chunks"] == 64
        assert stats["peak_inflight_read_chunks"] == 64
        assert stats["parallel_read_jobs"] == 1

        slots.engine.set_io_paused(False, False)
        [result] = _drain(slots.engine)
        assert result["job_id"] == 1 and result["success"] is True
        assert list(result["successful_keys"]) == keys
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 4
        assert stats["read_batches_completed"] == 4
        assert stats["peak_inflight_read_chunks"] == 64
        for i in range(128):
            assert np.array_equal(slots.region[128 + i], slots.region[i])
    finally:
        slots.shutdown()


def test_round_robin_dispatches_other_jobs_before_next_batch(tmp_path):
    slots = _ParallelSlots(
        tmp_path,
        num_slots=128,
        num_chunks=256,
        read_threads=1,
        read_max_inflight_chunks=32,
    )
    try:
        keys = [_key(i) for i in range(128)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, keys[:64], list(range(128, 192))) is True
        assert slots.engine.submit_load(2, keys[64:], list(range(192, 256))) is True
        # The budget admits one sub-batch: job 1's first batch is queued.
        assert slots.engine.stats()["read_batches_dispatched"] == 1

        # Job 1's second batch is slow; after its first batch completes the
        # next dispatch must go to job 2, not back to job 1.
        slots.engine.set_read_batch_delay(1, 1, 2.0)
        slots.engine.set_io_paused(False, False)
        _wait_until(
            lambda: slots.engine.stats()["read_batches_completed"] == 2,
            timeout=1.5,
            message="job 2's first sub-batch to complete before job 1's delayed one",
        )
        stats = slots.engine.stats()
        assert stats["read_batches_completed"] == 2
        # Job 1's delayed second batch has already been dispatched (and sleeps);
        # job 2's first batch was dispatched before it.
        assert stats["read_batches_dispatched"] == 3
        # Job 2's first destination chunk is loaded; job 1's delayed second
        # batch has not written its destination yet.
        assert np.array_equal(slots.region[192], slots.region[64])
        assert not np.any(slots.region[160])
        assert slots.engine.poll_finished() == []

        by_id = {r["job_id"]: r for r in _drain(slots.engine)}
        assert set(by_id) == {1, 2}
        assert (
            by_id[1]["success"] is True
            and list(by_id[1]["successful_keys"]) == keys[:64]
        )
        assert (
            by_id[2]["success"] is True
            and list(by_id[2]["successful_keys"]) == keys[64:]
        )
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 4
        assert stats["read_batches_completed"] == 4
    finally:
        slots.shutdown()


# ---------------------------------------------------------------------------
# Engine: aggregation, short reads, cancel, drain/reset and protection
# ---------------------------------------------------------------------------


def test_out_of_order_completion_aggregates_in_original_order(tmp_path):
    slots = _ParallelSlots(tmp_path, num_slots=64, num_chunks=128, read_threads=2)
    try:
        keys = [_key(i) for i in range(64)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, keys, list(range(64, 128))) is True
        slots.engine.set_read_batch_delay(1, 0, 0.4)
        slots.engine.set_io_paused(False, False)

        # Batch 1 completes first while batch 0 sleeps; no result is emitted.
        _wait_until(
            lambda: slots.engine.stats()["read_batches_completed"] == 1,
            message="batch 1 to complete first",
        )
        stats = slots.engine.stats()
        assert stats["pending_read_jobs"] == 1
        assert stats["inflight_read_chunks"] == 32
        assert slots.engine.poll_finished() == []
        assert np.array_equal(slots.region[96], slots.region[32])
        assert not np.any(slots.region[64])

        results = _drain(slots.engine)
        assert len(results) == 1
        result = results[0]
        assert result["job_id"] == 1 and result["success"] is True
        assert list(result["successful_keys"]) == keys
        assert result["transfer_bytes"] == 64 * slots.slot_bytes
        for i in range(64):
            assert np.array_equal(slots.region[64 + i], slots.region[i])
        stats = slots.engine.stats()
        assert stats["read_batches_completed"] == 2
        assert stats["read_batches_dispatched"] == 2
    finally:
        slots.shutdown()


def test_late_batch_success_does_not_extend_prefix_past_early_failure(tmp_path):
    slots = _ParallelSlots(tmp_path, num_slots=64, num_chunks=128, read_threads=2)
    try:
        keys = [_key(i) for i in range(64)]
        _store_keys(slots, keys)
        # Order the job so batch 0 maps to the high slots that are truncated
        # away and batch 1 maps to the intact low slots.
        order = keys[32:] + keys[:32]
        os.truncate(slots.path, 32 * slots.slot_bytes)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, order, list(range(64, 128))) is True
        slots.engine.set_read_batch_delay(1, 0, 0.5)
        slots.engine.set_io_paused(False, False)

        # Batch 1 (slots 0..31) completes successfully first, out of order.
        _wait_until(
            lambda: slots.engine.stats()["read_batches_completed"] == 1,
            message="late batch to complete before the delayed failing batch",
        )
        assert slots.engine.stats()["pending_read_jobs"] == 1
        assert slots.engine.poll_finished() == []

        [result] = _drain(slots.engine)
        assert result["job_id"] == 1 and result["success"] is False
        # Item 0 failed, so the longest contiguous successful prefix is empty
        # even though the later sub-batch read its 32 items successfully.
        assert list(result["successful_keys"]) == []
        assert result["transfer_bytes"] == 32 * slots.slot_bytes
        stats = slots.engine.stats()
        assert stats["short_reads"] == 1
        assert stats["load_bytes"] == 32 * slots.slot_bytes
        assert stats["read_batches_completed"] == 2
        assert stats["ready_slots"] == 63
        assert stats["free_slots"] == 1
        assert stats["pinned_slots"] == 0
        assert slots.engine.lookup(keys[32]) is False
        assert slots.engine.lookup(keys[0]) is True
        assert slots.engine.lookup(keys[63]) is True
        # Batch 1 wrote its destination chunks; batch 0 wrote nothing.
        for i in range(32):
            assert np.array_equal(slots.region[96 + i], slots.region[i])
        assert not np.any(slots.region[64:96])
    finally:
        slots.shutdown()


def test_short_read_in_later_batch_publishes_the_contiguous_prefix(tmp_path):
    slots = _ParallelSlots(tmp_path, num_slots=64, num_chunks=128, read_threads=2)
    try:
        keys = [_key(i) for i in range(64)]
        _store_keys(slots, keys)
        os.truncate(slots.path, 32 * slots.slot_bytes)

        [result] = _drain_after_submit(slots, 1, keys, list(range(64, 128)))
        assert result["job_id"] == 1 and result["success"] is False
        assert list(result["successful_keys"]) == keys[:32]
        assert result["transfer_bytes"] == 32 * slots.slot_bytes
        stats = slots.engine.stats()
        assert stats["short_reads"] == 1
        assert stats["read_batches_completed"] == 2
        assert stats["pinned_slots"] == 0
        assert stats["ready_slots"] == 63 and stats["free_slots"] == 1
        assert slots.engine.lookup(keys[31]) is True
        assert slots.engine.lookup(keys[32]) is False
        assert slots.engine.lookup(keys[63]) is True
        for i in range(32):
            assert np.array_equal(slots.region[64 + i], slots.region[i])
        assert not np.any(slots.region[96:128])
    finally:
        slots.shutdown()


def _drain_after_submit(slots: _ParallelSlots, job_id: int, keys, chunks):
    assert slots.engine.submit_load(job_id, keys, chunks) is True
    results = _drain(slots.engine)
    assert len(results) == 1
    return results


def test_cancel_paused_job_purges_queued_batches_and_reports_once(tmp_path):
    slots = _ParallelSlots(
        tmp_path,
        num_slots=64,
        num_chunks=128,
        read_threads=2,
        read_max_inflight_chunks=64,
    )
    try:
        keys = [_key(i) for i in range(64)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, keys, list(range(64, 128))) is True
        assert slots.engine.stats()["queued_read_tasks"] == 2

        assert slots.engine.cancel_load(1) is True
        # No sub-batch was running: both queued tasks are dropped and the job
        # completes immediately with an empty prefix.
        results = slots.engine.poll_finished()
        assert len(results) == 1
        result = results[0]
        assert result["job_id"] == 1 and result["is_load"] is True
        assert result["success"] is False
        assert list(result["successful_keys"]) == []
        assert result["transfer_bytes"] == 0
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 2
        assert stats["read_batches_cancelled"] == 2
        assert stats["read_batches_completed"] == 0
        assert stats["inflight_read_chunks"] == 0
        assert stats["queued_read_tasks"] == 0
        assert stats["parallel_read_jobs"] == 0
        assert stats["pending_read_jobs"] == 0
        assert stats["pinned_slots"] == 0
        assert stats["cancelled_read_jobs"] == 1
        assert stats["load_bytes"] == 0

        # Duplicate and late cancels are no-ops.
        assert slots.engine.cancel_load(1) is False
        assert slots.engine.cancel_load(999) is False
        assert slots.engine.stats()["cancelled_read_jobs"] == 1
        slots.engine.set_io_paused(False, False)
        assert slots.engine.drain(0.0) is True
        assert slots.engine.poll_finished() == []
        assert slots.engine.lookup_many(keys) == [True] * 64

        # The engine still serves later parallel loads.
        [next_result] = _drain_after_submit(slots, 2, keys, list(range(64, 128)))
        assert next_result["job_id"] == 2 and next_result["success"] is True
        assert list(next_result["successful_keys"]) == keys
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 4
        assert stats["read_batches_completed"] == 2
        # Late cancel of a finished job is rejected.
        assert slots.engine.cancel_load(2) is False
        assert stats["cancelled_read_jobs"] == 1
    finally:
        slots.shutdown()


def test_cancel_running_job_waits_for_running_batches_and_drops_the_tail(tmp_path):
    slots = _ParallelSlots(tmp_path, num_slots=96, num_chunks=192, read_threads=2)
    try:
        keys = [_key(i) for i in range(96)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, keys, list(range(96, 192))) is True
        assert slots.engine.stats()["read_batches_dispatched"] == 2
        slots.engine.set_read_batch_delay(1, 0, 1.0)
        slots.engine.set_read_batch_delay(1, 1, 1.0)
        slots.engine.set_io_paused(False, False)
        _wait_until(
            lambda: slots.engine.stats()["running_read_tasks"] == 2,
            message="both dispatched sub-batches to start",
        )
        assert slots.engine.stats()["read_batches_completed"] == 0

        assert slots.engine.cancel_load(1) is True
        # The two running sub-batches must finish before the single result.
        assert slots.engine.poll_finished() == []
        assert slots.engine.drain(0.0) is False
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 2  # third batch never starts
        assert stats["running_read_tasks"] == 2
        assert stats["pending_read_jobs"] == 1
        assert slots.engine.cancel_load(1) is False

        results = _drain(slots.engine)
        assert len(results) == 1
        result = results[0]
        assert result["job_id"] == 1 and result["success"] is False
        assert list(result["successful_keys"]) == keys[:64]
        assert result["transfer_bytes"] == 64 * slots.slot_bytes
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 2
        assert stats["read_batches_completed"] == 2
        assert stats["cancelled_read_jobs"] == 1
        assert stats["load_bytes"] == 64 * slots.slot_bytes
        assert stats["pinned_slots"] == 0
        assert slots.engine.lookup_many(keys) == [True] * 96
        for i in range(64):
            assert np.array_equal(slots.region[96 + i], slots.region[i])
        assert not np.any(slots.region[160:192])
    finally:
        slots.shutdown()


def test_cancel_waiting_job_with_no_dispatched_batches(tmp_path):
    slots = _ParallelSlots(
        tmp_path,
        num_slots=64,
        num_chunks=192,
        read_threads=2,
        read_max_inflight_chunks=32,
    )
    try:
        keys = [_key(i) for i in range(64)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, keys, list(range(64, 128))) is True
        assert slots.engine.submit_load(2, keys, list(range(128, 192))) is True
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 1
        assert stats["parallel_read_jobs"] == 2
        assert stats["pinned_slots"] == 64  # both jobs pin the same 64 slots

        # Job 2 never got a batch past the budget: cancelling it releases its
        # pins and reports immediately while job 1 keeps its queued batch.
        assert slots.engine.cancel_load(2) is True
        results = slots.engine.poll_finished()
        assert len(results) == 1
        cancelled = results[0]
        assert cancelled["job_id"] == 2 and cancelled["success"] is False
        assert list(cancelled["successful_keys"]) == []
        assert cancelled["transfer_bytes"] == 0
        stats = slots.engine.stats()
        assert stats["parallel_read_jobs"] == 1
        assert stats["pinned_slots"] == 64
        assert stats["inflight_read_chunks"] == 32
        assert stats["read_batches_dispatched"] == 1
        assert slots.engine.lookup_many(keys) == [True] * 64
        assert slots.engine.cancel_load(2) is False

        assert slots.engine.cancel_load(1) is True
        [first] = slots.engine.poll_finished()
        assert first["job_id"] == 1 and first["success"] is False
        stats = slots.engine.stats()
        assert stats["parallel_read_jobs"] == 0
        assert stats["pending_read_jobs"] == 0
        assert stats["pinned_slots"] == 0
        assert stats["read_batches_dispatched"] == 1
        assert stats["read_batches_cancelled"] == 1
        slots.engine.set_io_paused(False, False)
        assert slots.engine.drain(0.0) is True
        assert slots.engine.poll_finished() == []
    finally:
        slots.shutdown()


def test_cancel_queued_small_load_releases_its_pins(tmp_path):
    slots = _ParallelSlots(tmp_path, num_slots=4, num_chunks=8, read_threads=1)
    try:
        keys = [_key(i) for i in range(4)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, keys, [4, 5, 6, 7]) is True
        assert slots.engine.stats()["pinned_slots"] == 4
        assert slots.engine.cancel_load(1) is True
        results = slots.engine.poll_finished()
        assert len(results) == 1
        result = results[0]
        assert result["job_id"] == 1 and result["success"] is False
        assert list(result["successful_keys"]) == []
        assert result["transfer_bytes"] == 0
        assert slots.engine.stats()["pinned_slots"] == 0
        assert slots.engine.stats()["pending_read_jobs"] == 0
        slots.engine.set_io_paused(False, False)
        assert slots.engine.drain(0.0) is True
        [loaded] = _drain_after_submit(slots, 2, keys, [4, 5, 6, 7])
        assert loaded["success"] is True and slots.engine.stats()["pinned_slots"] == 0
    finally:
        slots.shutdown()


def test_drain_waits_for_running_sub_batches_and_clear_index_requires_drained_state(
    tmp_path,
):
    slots = _ParallelSlots(tmp_path, num_slots=64, num_chunks=128, read_threads=2)
    try:
        keys = [_key(i) for i in range(64)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, keys, list(range(64, 128))) is True
        assert slots.engine.drain(0.0) is False
        with pytest.raises(RuntimeError, match="drained"):
            slots.engine.clear_index()

        slots.engine.set_read_batch_delay(1, 0, 0.5)
        slots.engine.set_io_paused(False, False)
        _wait_until(
            lambda: slots.engine.stats()["read_batches_completed"] == 1,
            message="the fast sub-batch to complete",
        )
        # The delayed sub-batch still holds the job open.
        assert slots.engine.drain(0.0) is False
        with pytest.raises(RuntimeError, match="drained"):
            slots.engine.clear_index()

        assert slots.engine.drain(5.0) is True
        [result] = slots.engine.poll_finished()
        assert result["success"] is True and len(result["successful_keys"]) == 64
        slots.engine.clear_index()
        assert slots.engine.lookup_many(keys) == [False] * 64
        stats = slots.engine.stats()
        assert stats["ready_slots"] == 0 and stats["pinned_slots"] == 0
        assert stats["pending_read_jobs"] == 0
    finally:
        slots.shutdown()


def test_concurrent_store_cannot_evict_slots_pinned_by_parallel_load(tmp_path):
    slots = _ParallelSlots(tmp_path, num_slots=65, num_chunks=140, read_threads=2)
    try:
        keys = [_key(i) for i in range(64)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, keys, list(range(64, 128))) is True
        stats = slots.engine.stats()
        assert stats["pinned_slots"] == 64
        assert stats["ready_slots"] == 64 and stats["free_slots"] == 1

        # One free slot admits a new key without touching the pinned slots.
        assert slots.engine.submit_store(2, [b"new1"], [128]) is True
        [stored] = _wait_results(slots.engine, 1)
        assert stored["job_id"] == 2 and stored["success"] is True
        assert stored["evicted_keys"] == []
        assert slots.engine.stats()["pinned_slots"] == 64
        assert slots.engine.lookup(b"new1") is True

        # Eviction picks the unpinned new1, never a pinned load source.
        assert slots.engine.submit_store(3, [b"new2"], [129]) is True
        [stored] = _wait_results(slots.engine, 1)
        assert stored["job_id"] == 3 and stored["success"] is True
        assert list(stored["evicted_keys"]) == [b"new1"]
        assert slots.engine.lookup(b"new1") is False
        assert slots.engine.lookup(b"new2") is True
        assert slots.engine.lookup_many(keys) == [True] * 64
        assert slots.engine.stats()["pinned_slots"] == 64

        # Only one evictable slot exists, so a two-key store cannot fit.
        assert slots.engine.submit_store(4, [b"new3", b"new4"], [130, 131]) is True
        [rejected] = _wait_results(slots.engine, 1)
        assert rejected["job_id"] == 4 and rejected["success"] is False
        assert rejected["evicted_keys"] == []
        assert slots.engine.lookup_many(keys) == [True] * 64
        assert slots.engine.lookup(b"new2") is True

        slots.engine.set_io_paused(False, False)
        [loaded] = _drain(slots.engine)
        assert loaded["job_id"] == 1 and loaded["success"] is True
        assert list(loaded["successful_keys"]) == keys
        assert slots.engine.stats()["pinned_slots"] == 0
        for i in range(64):
            assert np.array_equal(slots.region[64 + i], slots.region[i])
    finally:
        slots.shutdown()


def test_parallel_load_budget_queue_full_and_recovery(tmp_path):
    slots = _ParallelSlots(
        tmp_path,
        num_slots=64,
        num_chunks=192,
        read_threads=2,
        max_inflight_jobs=1,
    )
    try:
        keys = [_key(i) for i in range(64)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)
        assert slots.engine.submit_load(1, keys, list(range(64, 128))) is True
        # The single in-flight job slot is taken: the second submit is rejected
        # without pinning anything or dispatching its sub-batches.
        assert slots.engine.submit_load(2, keys, list(range(128, 192))) is False
        stats = slots.engine.stats()
        assert stats["queue_rejections"] == 1
        assert stats["load_jobs"] == 1
        assert stats["inflight_read_jobs"] == 1
        assert stats["pending_read_jobs"] == 1
        assert stats["parallel_read_jobs"] == 1
        assert stats["read_batches_dispatched"] == 2
        assert stats["pinned_slots"] == 64

        slots.engine.set_io_paused(False, False)
        results = _drain(slots.engine)
        assert len(results) == 1 and results[0]["job_id"] == 1
        assert results[0]["success"] is True
        # Polling freed the in-flight budget for a retry.
        assert slots.engine.submit_load(2, keys, list(range(128, 192))) is True
        [retried] = _drain(slots.engine)
        assert retried["job_id"] == 2 and retried["success"] is True
        assert retried["transfer_bytes"] == 64 * slots.slot_bytes
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 4
        assert stats["read_batches_completed"] == 4
    finally:
        slots.shutdown()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"read_parallel_min_chunks": -1}, "read_parallel_min_chunks"),
        ({"read_sub_batch_chunks": 0}, "read_sub_batch_chunks"),
        ({"read_max_parallel_batches": 0}, "read_max_parallel_batches"),
        ({"read_max_inflight_chunks": -1}, "read_max_inflight_chunks"),
        ({"read_max_inflight_chunks": 16}, "read_max_inflight_chunks"),
        ({"read_max_inflight_bytes": -1}, "read_max_inflight_bytes"),
        (
            {"read_max_inflight_bytes": 16 * _SLOT_BYTES},
            "read_max_inflight_bytes",
        ),
    ],
)
def test_invalid_parallel_read_config_is_rejected(tmp_path, kwargs, match):
    region = np.zeros((8, _SLOT_BYTES), dtype=np.uint8)
    with pytest.raises(ValueError, match=match):
        NativeKVEngine(
            str(tmp_path / "slots.bin"),
            8,
            _SLOT_BYTES,
            region.ctypes.data,
            8,
            _SLOT_BYTES,
            2,
            1,
            8,
            0,
            _ALIGN,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# NativeSsdTierManager: config exposure and opt-in wiring
# ---------------------------------------------------------------------------


def _make_ssd_tier(tmp_path, *, num_chunks: int = 128, **tier_kwargs):
    rows = np.zeros((num_chunks, _SLOT_BYTES), dtype=np.uint8)
    for i in range(num_chunks):
        idx = np.arange(_SLOT_BYTES, dtype=np.int64)
        rows[i] = ((idx * 37 + (i + 1) * 101) % 251).astype(np.uint8)
    view = memoryview(rows.view(np.int8))
    spec = TieringOffloadingSpec(
        make_offloading_config(
            engine_id=f"parallel-{uuid.uuid4().hex}",
            cpu_bytes_to_use=num_chunks * _SLOT_BYTES,
            worker_kv_bytes_per_block=_SLOT_BYTES,
            extra_config={
                "cpu_bytes_to_use": num_chunks * _SLOT_BYTES,
                "secondary_tiers": [],
            },
        )
    )
    tier = NativeSsdTierManager(
        offloading_spec=spec,
        parent_ctx=ParentContext(lock=threading.Lock(), kv_view=view),
        tier_type="native_ssd",
        root_dir=str(tmp_path),
        ssd_bytes_to_use=num_chunks * _SLOT_BYTES,
        n_read_threads=2,
        n_write_threads=1,
        use_o_direct=False,
        **tier_kwargs,
    )
    return tier, rows, view


def test_tier_parallel_read_is_opt_in_and_config_is_exposed(tmp_path):
    # Defaults keep the legacy sequential read path.
    default_tier, rows, view = _make_ssd_tier(tmp_path / "default")
    try:
        assert default_tier.read_parallel_min_chunks == 0
        assert default_tier.read_sub_batch_chunks == 32
        assert default_tier.read_max_parallel_batches == 2
        assert default_tier.read_max_inflight_chunks == 0
        assert default_tier.read_max_inflight_bytes == 0
        assert default_tier.layout_info["read_parallel_min_chunks"] == 0
        info = dict(default_tier.config_info())
        assert set(info) == set(NativeSsdTierManager.config_info_keys({}))
        assert info["native_ssd_read_parallel_min_chunks"] == "0"
        assert info["native_ssd_read_sub_batch_chunks"] == "32"
        assert info["native_ssd_read_max_parallel_batches"] == "2"
        assert info["native_ssd_read_max_inflight_chunks"] == "0"
        assert info["native_ssd_read_max_inflight_bytes"] == "0"

        keys = [key(i) for i in range(64)]
        default_tier.submit_store(make_job(1, keys, list(range(64))))
        assert default_tier.engine.drain(10.0) is True
        [stored] = list(default_tier.get_finished_jobs())
        assert stored.success is True
        default_tier.submit_load(
            make_job(2, keys, list(range(64, 128)), is_promotion=True)
        )
        assert default_tier.engine.drain(10.0) is True
        [loaded] = list(default_tier.get_finished_jobs())
        assert loaded.success is True
        assert loaded.transfer_bytes == 64 * _SLOT_BYTES
        stats = default_tier.engine.stats()
        assert stats["read_batches_dispatched"] == 0  # legacy sequential path
    finally:
        default_tier.shutdown()
        view.release()
        rows = None

    # Opting in passes the options to the engine and runs sub-batches.
    tier, rows, view = _make_ssd_tier(
        tmp_path / "parallel",
        read_parallel_min_chunks=64,
        read_sub_batch_chunks=32,
        read_max_parallel_batches=2,
        read_max_inflight_chunks=64,
        read_max_inflight_bytes=64 * _SLOT_BYTES,
    )
    try:
        assert tier.read_parallel_min_chunks == 64
        assert tier.read_sub_batch_chunks == 32
        assert tier.read_max_parallel_batches == 2
        assert tier.read_max_inflight_chunks == 64
        assert tier.read_max_inflight_bytes == 64 * _SLOT_BYTES
        layout = tier.layout_info
        assert layout["read_parallel_min_chunks"] == 64
        assert layout["read_sub_batch_chunks"] == 32
        assert layout["read_max_parallel_batches"] == 2
        assert layout["read_max_inflight_chunks"] == 64
        assert layout["read_max_inflight_bytes"] == 64 * _SLOT_BYTES
        info = dict(tier.config_info())
        assert info["native_ssd_read_parallel_min_chunks"] == "64"
        assert info["native_ssd_read_sub_batch_chunks"] == "32"
        assert info["native_ssd_read_max_parallel_batches"] == "2"
        assert info["native_ssd_read_max_inflight_chunks"] == "64"
        assert info["native_ssd_read_max_inflight_bytes"] == str(64 * _SLOT_BYTES)

        keys = [key(i) for i in range(64)]
        tier.submit_store(make_job(1, keys, list(range(64))))
        assert tier.engine.drain(10.0) is True
        [stored] = list(tier.get_finished_jobs())
        assert stored.success is True
        tier.submit_load(make_job(2, keys, list(range(64, 128)), is_promotion=True))
        assert tier.engine.drain(10.0) is True
        [loaded] = list(tier.get_finished_jobs())
        assert loaded.job_id == 2 and loaded.success is True
        assert loaded.transfer_bytes == 64 * _SLOT_BYTES
        stats = tier.engine.stats()
        assert stats["read_batches_dispatched"] == 2
        assert stats["read_batches_completed"] == 2
        for i in range(64):
            assert np.array_equal(rows[64 + i], rows[i])
    finally:
        tier.shutdown()
        view.release()
        rows = None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"read_parallel_min_chunks": -1}, "read_parallel_min_chunks"),
        ({"read_sub_batch_chunks": 0}, "read_sub_batch_chunks"),
        ({"read_max_parallel_batches": 0}, "read_max_parallel_batches"),
        ({"read_max_inflight_chunks": -1}, "read_max_inflight_chunks"),
        ({"read_max_inflight_chunks": 16}, "read_max_inflight_chunks"),
        ({"read_max_inflight_bytes": 16 * _SLOT_BYTES}, "read_max_inflight_bytes"),
    ],
)
def test_tier_rejects_invalid_parallel_read_config(tmp_path, kwargs, match):
    rows = np.zeros((4, _SLOT_BYTES), dtype=np.uint8)
    view = memoryview(rows.view(np.int8))
    try:
        spec = TieringOffloadingSpec(
            make_offloading_config(
                engine_id=f"parallel-bad-{uuid.uuid4().hex}",
                cpu_bytes_to_use=4 * _SLOT_BYTES,
                worker_kv_bytes_per_block=_SLOT_BYTES,
                extra_config={
                    "cpu_bytes_to_use": 4 * _SLOT_BYTES,
                    "secondary_tiers": [],
                },
            )
        )
        with pytest.raises(ValueError, match=match):
            NativeSsdTierManager(
                offloading_spec=spec,
                parent_ctx=ParentContext(lock=threading.Lock(), kv_view=view),
                tier_type="native_ssd",
                root_dir=str(tmp_path),
                ssd_bytes_to_use=4 * _SLOT_BYTES,
                n_read_threads=1,
                n_write_threads=1,
                use_o_direct=False,
                **kwargs,
            )
    finally:
        view.release()
        rows = None


def test_eager_promotion_uses_parallel_read_through_tiering_manager(tmp_path):
    spec = TieringOffloadingSpec(
        make_offloading_config(
            engine_id=f"parallel-e2e-{uuid.uuid4().hex}",
            cpu_bytes_to_use=64 * _SLOT_BYTES,
            worker_kv_bytes_per_block=_SLOT_BYTES,
            extra_config={
                "primary_backend": "native",
                "ssd_write_policy": "eager",
                "secondary_tiers": [
                    {
                        "type": "native_ssd",
                        "root_dir": str(tmp_path),
                        "ssd_bytes_to_use": 64 * _SLOT_BYTES,
                        "n_read_threads": 2,
                        "n_write_threads": 1,
                        "use_o_direct": False,
                        "read_parallel_min_chunks": 64,
                        "read_sub_batch_chunks": 32,
                        "read_max_parallel_batches": 2,
                        "read_max_inflight_chunks": 64,
                    }
                ],
            },
        )
    )
    manager = spec.get_manager()
    tier = manager.secondary_tiers[0]
    schedule_end = ScheduleEndContext(
        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
    )

    def wait_idle() -> None:
        deadline = time.monotonic() + 10.0
        while manager.has_pending_work():
            manager.on_schedule_end(schedule_end)
            assert time.monotonic() < deadline, "timed out waiting for offload state"
            time.sleep(0.001)

    try:
        keys = [key(i) for i in range(64)]
        ctx = ReqContext(req_id="writer")
        manager.on_new_request(ctx)
        out = manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and list(out.keys_to_store) == keys
        manager.complete_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
        wait_idle()
        assert [tier.lookup(k, ctx) for k in keys] == [LookupResult.HIT] * 64

        # Reset drops the DRAM copies but keeps the SSD tier; the 64-key
        # promotion then goes through the parallel sub-batch read path.
        manager.on_request_finished(ctx)
        manager.reset_cache()
        manager.on_reset_flushed()
        assert tier.engine.stats()["read_batches_dispatched"] == 0

        reader = ReqContext(req_id="reader")
        manager.on_new_request(reader)
        assert [manager.lookup(k, reader) for k in keys] == [
            LookupResult.HIT_PENDING
        ] * 64
        manager.on_schedule_end(schedule_end)  # flush the pending promotion load
        wait_idle()
        assert [manager.lookup(k, reader) for k in keys] == [LookupResult.HIT] * 64
        stats = tier.engine.stats()
        assert stats["read_batches_dispatched"] == 2
        assert stats["read_batches_completed"] == 2
        assert stats["load_bytes"] == 64 * _SLOT_BYTES
        assert stats["pinned_slots"] == 0

        assert manager.commit_hits(keys, reader) is not None
        load_spec = manager.prepare_load(keys, reader)
        assert len(load_spec.chunk_ids) == 64
        manager.complete_load(keys, reader)
        manager.on_request_finished(reader)
        assert not manager.has_pending_work()
    finally:
        manager.shutdown()
        with suppress(Exception):
            tier._region_view.release()
        if spec._scheduler_mmap is not None:
            spec._scheduler_mmap.cleanup()


# ---------------------------------------------------------------------------
# Congestion cap: a long parallel job yields a worker to other readable loads
# ---------------------------------------------------------------------------


def test_congestion_cap_limits_active_sub_batches_under_load(tmp_path):
    """With >=2 readable load jobs, a parallel job keeps one active batch."""
    slots = _ParallelSlots(
        tmp_path,
        num_slots=128,
        num_chunks=256,
        read_threads=2,
        read_parallel_min_chunks=64,
        read_sub_batch_chunks=32,
        read_max_parallel_batches=2,
        read_congestion_min_jobs=2,
    )
    try:
        keys = [_key(i) for i in range(128)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)

        # A lone 64-item job is not congested: both of its sub-batches dispatch.
        assert slots.engine.submit_load(1, keys[:64], list(range(128, 192))) is True
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 2
        assert stats["queued_read_tasks"] == 2
        assert stats["peak_inflight_read_chunks"] == 64

        # A second readable load raises pending_read to 2 -> congested: the
        # new job dispatches one batch, while the first job's second active
        # batch is not added either (it already has two).
        assert slots.engine.submit_load(2, keys[64:], list(range(192, 256))) is True
        stats = slots.engine.stats()
        assert stats["pending_read_jobs"] == 2
        assert stats["read_batches_dispatched"] == 3
        assert stats["queued_read_tasks"] == 3
        assert stats["peak_inflight_read_chunks"] == 96

        slots.engine.set_io_paused(False, False)
        results = _drain(slots.engine)
        assert {r["job_id"] for r in results} == {1, 2}
        assert all(r["success"] for r in results)
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 4
        assert stats["read_batches_completed"] == 4
        assert stats["pending_read_jobs"] == 0
        for i in range(64):
            assert np.array_equal(slots.region[128 + i], slots.region[i])
            assert np.array_equal(slots.region[192 + i], slots.region[64 + i])
    finally:
        slots.shutdown()


def test_congestion_cap_yields_a_worker_to_a_short_load(tmp_path):
    """A queued short/sequential load counts toward congestion and gets a thread."""
    slots = _ParallelSlots(
        tmp_path,
        num_slots=64,
        num_chunks=192,
        read_threads=2,
        read_parallel_min_chunks=64,
        read_sub_batch_chunks=32,
        read_max_parallel_batches=2,
        read_congestion_min_jobs=2,
    )
    try:
        keys = [_key(i) for i in range(64)]
        _store_keys(slots, keys)
        slots.engine.set_io_paused(True, False)

        # Short load (32 chunks) stays sequential and waits in read_q_.
        assert slots.engine.submit_load(1, keys[:32], list(range(64, 96))) is True
        # The long job sees pending_read=2: only one sub-batch is dispatched,
        # leaving the second worker for the queued short load.
        assert slots.engine.submit_load(2, keys, list(range(96, 160))) is True
        stats = slots.engine.stats()
        assert stats["pending_read_jobs"] == 2
        assert stats["queued_read_jobs"] == 1
        assert stats["read_batches_dispatched"] == 1
        assert stats["queued_read_tasks"] == 1
        assert stats["parallel_read_jobs"] == 1
        assert stats["peak_inflight_read_chunks"] == 32

        slots.engine.set_io_paused(False, False)
        results = _drain(slots.engine)
        assert {r["job_id"] for r in results} == {1, 2}
        by_id = {r["job_id"]: r for r in results}
        assert by_id[1]["success"] is True and by_id[1]["transfer_bytes"] == (
            32 * slots.slot_bytes
        )
        assert by_id[2]["success"] is True and by_id[2]["transfer_bytes"] == (
            64 * slots.slot_bytes
        )
        for i in range(32):
            assert np.array_equal(slots.region[64 + i], slots.region[i])
        for i in range(64):
            assert np.array_equal(slots.region[96 + i], slots.region[i])
        stats = slots.engine.stats()
        assert stats["read_batches_dispatched"] == 2
        assert stats["read_batches_completed"] == 2
        assert stats["queued_read_jobs"] == 0
        assert stats["pending_read_jobs"] == 0
    finally:
        slots.shutdown()


def test_invalid_congestion_cap_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="read_congestion_min_jobs"):
        _ParallelSlots(
            tmp_path, num_slots=64, num_chunks=128, read_congestion_min_jobs=-1
        )
