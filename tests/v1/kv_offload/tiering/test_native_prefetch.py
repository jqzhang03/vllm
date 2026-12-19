# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for bounded queued-request SSD->DRAM prefetch (first version).

A real native DRAM primary + one ``native_ssd`` tier build the manager from
``TieringOffloadingSpec``. Prefetch admission is driven through the public
``prefetch_request`` / ``commit_hits`` / ``on_request_finished`` /
``on_schedule_end`` / ``reset_cache`` surface; assertions use observable
outcomes (lookup results, resident slots, committed sources and the dedicated
prefetch counters).
"""

from __future__ import annotations

import sys
import time
import uuid
from contextlib import contextmanager, suppress

import numpy as np
import pytest

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.base import TieringOffloadingMetrics
from vllm.v1.kv_offload.tiering.manager import PrefetchConfig
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.metrics.cache_hit_source import CacheHitSource

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="native prefetch tests require Linux"
)

_ROW_BYTES = 4096
_SCHEDULE_END = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)
_PF = TieringOffloadingMetrics


def _key(n: int) -> OffloadKey:
    return make_offload_key(n.to_bytes(4, "big"), 0)


def _ctx(req_id: str) -> ReqContext:
    return ReqContext(req_id=req_id)


def _demand(req_id: str, keys: list[OffloadKey]) -> ReqContext:
    return ReqContext(
        req_id=req_id,
        _offload_key_positions={key: 64 * (i + 1) for i, key in enumerate(keys)},
    )


def _make_spec(
    tmp_path,
    *,
    num_chunks: int = 8,
    ssd_slots: int = 8,
    prefetch: dict | None = None,
    min_reload_chunks: int = 0,
    policy: str = "eager",
    **tier_kwargs,
) -> TieringOffloadingSpec:
    tier_config = {
        "type": "native_ssd",
        "root_dir": str(tmp_path),
        "ssd_bytes_to_use": ssd_slots * _ROW_BYTES,
        "n_read_threads": 1,
        "n_write_threads": 1,
        "use_o_direct": False,
        "min_reload_chunks": min_reload_chunks,
        **tier_kwargs,
    }
    extra_config: dict = {
        "primary_backend": "native",
        "ssd_write_policy": policy,
        "secondary_tiers": [tier_config],
    }
    if prefetch:
        extra_config.update(prefetch)
    return TieringOffloadingSpec(
        make_offloading_config(
            engine_id=f"prefetch-{uuid.uuid4().hex}",
            cpu_bytes_to_use=num_chunks * _ROW_BYTES,
            worker_kv_bytes_per_block=_ROW_BYTES,
            extra_config=extra_config,
        )
    )


class _Harness:
    def __init__(self, tmp_path, **spec_kwargs):
        self.spec = _make_spec(tmp_path, **spec_kwargs)
        self.manager = self.spec.get_manager()
        self.primary = self.manager.primary_tier
        self.tier = self.manager.secondary_tiers[0]
        self.view = np.asarray(self.primary.get_kv_memoryview())
        self.rows = self.view.view(np.uint8)
        # get_stats() returns per-interval deltas; the tests accumulate them.
        self.pf_totals: dict[str, float] = {}

    def close(self) -> None:
        with suppress(Exception):
            self.tier.engine.set_io_paused(False, False)
        self.rows = None
        self.view = None
        self.manager.shutdown()
        with suppress(Exception):
            self.tier._region_view.release()
        if self.spec._scheduler_mmap is not None:
            self.spec._scheduler_mmap.cleanup()


@contextmanager
def _open(tmp_path, **spec_kwargs):
    h = _Harness(tmp_path, **spec_kwargs)
    try:
        yield h
    finally:
        h.close()


def _settle(h: _Harness) -> None:
    """Drain and reap all tier jobs through the manager's step hook."""
    deadline = time.monotonic() + 10.0
    while True:
        assert h.tier.engine.drain(5.0) is True
        h.manager.on_schedule_end(_SCHEDULE_END)
        if not h.manager.has_pending_work():
            return
        assert time.monotonic() < deadline, "timed out waiting for pending work"
        time.sleep(0.001)


def _fill_ssd(h: _Harness, keys: list[OffloadKey], ctx: ReqContext) -> None:
    """Store `keys` (primary + eager cascade to SSD) and wait for completion."""
    h.manager.on_new_request(ctx)
    out = h.manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert out is not None and list(out.keys_to_store) == list(keys)
    h.manager.complete_store(
        list(out.keys_to_store), ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    _settle(h)
    h.manager.on_request_finished(ctx)
    _settle(h)


def _reset(h: _Harness) -> None:
    h.manager.reset_cache()
    h.manager.on_reset_flushed()
    assert not h.manager.has_pending_work()


_PREFETCH_COUNTERS = (
    _PF.PREFETCH_PROBES,
    _PF.PREFETCH_REQUESTS,
    _PF.PREFETCH_CHUNKS,
    _PF.PREFETCH_BYTES,
    _PF.PREFETCH_DEFERRED,
    _PF.PREFETCH_CONSUMED_CHUNKS,
    _PF.PREFETCH_UNUSED_CHUNKS,
    _PF.PREFETCH_CANCELLED_CHUNKS,
    _PF.PREFETCH_EVICTED_CHUNKS,
)


def _prefetch_counts(h: _Harness) -> dict[str, float]:
    """Accumulated prefetch counters since the harness was created."""
    stats = h.manager.get_stats()
    reduced = stats.reduce() if stats is not None else {}
    for name in _PREFETCH_COUNTERS:
        h.pf_totals[name] = h.pf_totals.get(name, 0.0) + reduced.get(name, 0.0)
    return dict(h.pf_totals)


def _pending_prefetch(h: _Harness) -> list[tuple[int, bool, int]]:
    return [
        (tier_idx, entry.prefetch, len(entry.keys))
        for tier_idx, by_ctx in h.manager._pending_load_submissions.items()
        for entry in by_ctx.values()
    ]


def _prefetch_ready(h: _Harness) -> list[OffloadKey]:
    return sorted(h.manager._prefetch_keys, key=lambda k: k)


def test_bounded_prefetch_skips_hits_respects_budget_and_consumes(tmp_path):
    """A whole prefix must fit every budget; resident chunks are skipped."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 1,
            "prefetch_max_chunks": 4,
            "prefetch_max_bytes": 4 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 1,
            "prefetch_reserve_free_chunks": 0,
        },
    ) as h:
        keys = [_key(i) for i in range(5)]
        warm = _ctx("warm")
        _fill_ssd(h, keys, warm)
        _reset(h)
        assert h.tier.engine.stats()["ready_slots"] == 5

        # Five contiguous SSD chunks exceed max_chunks=4 -> whole probe deferred.
        r1 = _ctx("r1")
        h.manager.on_new_request(r1)
        assert h.manager.prefetch_request(r1, keys) == 0
        assert h.manager._inflight_promotion_keys == set()
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_PROBES] == 1
        assert c[_PF.PREFETCH_DEFERRED] == 1
        assert c[_PF.PREFETCH_REQUESTS] == 0

        # A prefix that fits is admitted as one batch of free-slot promotions.
        assert h.manager.prefetch_request(r1, keys[:4]) == 4
        assert _pending_prefetch(h) == [(0, True, 4)]
        assert set(h.manager._inflight_promotion_keys) == set(keys[:4])
        assert _prefetch_ready(h) == keys[:4]
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_PROBES] == 2
        assert c[_PF.PREFETCH_REQUESTS] == 1
        assert c[_PF.PREFETCH_CHUNKS] == 4
        assert c[_PF.PREFETCH_BYTES] == 4 * _ROW_BYTES

        # max_requests=1: another request is deferred while r1 is active.
        r2 = _ctx("r2")
        h.manager.on_new_request(r2)
        assert h.manager.prefetch_request(r2, [keys[4]]) == 0
        # Lookup sees the shared promotion as in-flight instead of starting one.
        assert h.manager.lookup(keys[0], r1) is LookupResult.HIT_PENDING
        assert h.manager.lookup(keys[0], r2) is LookupResult.HIT_PENDING
        assert set(h.manager._inflight_promotion_keys) == set(keys[:4])

        # Flush + complete the prefetch job: chunks become READY in primary.
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 1
        assert h.tier.engine.drain(5.0) is True
        h.manager.on_schedule_end(_SCHEDULE_END)
        for key in keys[:4]:
            assert h.manager.lookup(key, r1) is LookupResult.HIT
            assert h.manager.lookup(key, r2) is LookupResult.HIT
        assert h.manager._inflight_promotion_keys == set()

        # Scheduling r1 commits the prefetched keys as disk hits and consumes them.
        sources = h.manager.commit_hits(keys[:4], r1)
        assert sources == dict.fromkeys(keys[:4], CacheHitSource.DISK)
        assert _prefetch_ready(h) == []
        assert h.manager._prefetch_entries == {}
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 4
        h.manager.on_request_finished(r1)

        # Existing DRAM hits are skipped: only the missing tail is prefetched.
        r3 = _ctx("r3")
        h.manager.on_new_request(r3)
        assert h.manager.prefetch_request(r3, keys) == 1
        assert _prefetch_ready(h) == [keys[4]]
        _settle(h)
        assert h.manager.lookup(keys[4], r3) is LookupResult.HIT
        assert h.manager.commit_hits([keys[4]], r3) == {keys[4]: CacheHitSource.DISK}
        h.manager.on_request_finished(r3)
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}


def test_prefetch_readmission_threshold_and_reserve_budgets(tmp_path):
    """Reload admission and the on-demand DRAM reserve both defer prefetch."""
    with _open(
        tmp_path,
        num_chunks=4,
        ssd_slots=4,
        min_reload_chunks=2,
        prefetch={
            "prefetch_max_requests": 2,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 2,
            "prefetch_reserve_free_chunks": 2,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        assert h.primary.get_num_free_chunks() == 4

        # One SSD chunk is below min_reload_chunks=2 -> admission rejects it.
        r1 = _ctx("r1")
        h.manager.on_new_request(r1)
        assert h.manager.prefetch_request(r1, keys[:1]) == 0
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_DEFERRED] == 1

        # Three chunks would leave only one free slot (< reserve 2) -> defer.
        assert h.manager.prefetch_request(r1, keys[:3]) == 0
        # Two chunks keep exactly the reserve -> admitted.
        assert h.manager.prefetch_request(r1, keys[:2]) == 2
        assert _pending_prefetch(h) == [(0, True, 2)]
        _settle(h)
        for key in keys[:2]:
            assert h.manager.lookup(key, r1) is LookupResult.HIT
        assert h.manager.commit_hits(keys[:2], r1) == dict.fromkeys(
            keys[:2], CacheHitSource.DISK
        )
        h.manager.on_request_finished(r1)
        assert h.manager._prefetch_keys == set()


def test_prefetch_timeout_cancels_without_double_release(tmp_path):
    """A timed-out prefetch issues native cancel_load and releases once."""
    with _open(
        tmp_path,
        num_chunks=4,
        ssd_slots=4,
        prefetch={
            "prefetch_max_requests": 2,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 2,
            "prefetch_timeout_s": 0.05,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)

        r1 = _ctx("r1")
        h.manager.on_new_request(r1)
        assert h.manager.prefetch_request(r1, keys) == 4
        # Keep the load queued so the timeout sees it still in flight.
        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 1
        assert h.tier.engine.stats()["inflight_read_jobs"] == 1
        time.sleep(0.06)
        h.manager.on_schedule_end(_SCHEDULE_END)  # timeout -> native cancel
        h.tier.engine.set_io_paused(False, False)
        _settle(h)

        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 4
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 0
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._prefetch_job_keys == {}
        assert h.manager._inflight_promotion_keys == set()
        stats = h.tier.engine.stats()
        assert stats["inflight_read_jobs"] == 0 and stats["pinned_slots"] == 0
        # The SSD copy stays READY; the cancelled promotion left no DRAM slot
        # behind: all four primary slots are free and lookups miss.
        assert stats["ready_slots"] == 4
        assert h.primary.get_num_free_chunks() == 4
        for key in keys:
            assert h.primary.lookup(key, r1) is LookupResult.MISS
        h.manager.on_request_finished(r1)


def test_prefetch_shared_job_survives_owner_finish_for_on_demand_consumer(tmp_path):
    """A second request's committed plan keeps the shared promotion alive."""
    with _open(
        tmp_path,
        num_chunks=4,
        ssd_slots=4,
        prefetch={
            "prefetch_max_requests": 2,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 2,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)

        owner = _ctx("owner")
        h.manager.on_new_request(owner)
        assert h.manager.prefetch_request(owner, keys) == 4
        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 1

        # A scheduled request takes over the shared in-flight promotion.
        consumer = _ctx("consumer")
        h.manager.on_new_request(consumer)
        assert [h.manager.lookup(key, consumer) for key in keys] == (
            [LookupResult.HIT_PENDING] * 4
        )
        assert h.manager.commit_hits(keys, consumer) == dict.fromkeys(
            keys, CacheHitSource.DISK
        )

        # The prefetch owner finishes (or is cancelled): the shared job stays.
        h.manager.on_request_finished(owner)
        assert h.manager._prefetch_job_keys, "shared promotion must not be cancelled"
        h.tier.engine.set_io_paused(False, False)
        _settle(h)

        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 0
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 4
        for key in keys:
            assert h.manager.lookup(key, consumer) is LookupResult.HIT
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        h.manager.on_request_finished(consumer)


def test_prefetch_reset_and_shorter_commit_accounting(tmp_path):
    """reset_cache drops prefetch state; a shortened commit counts leftovers."""
    with _open(
        tmp_path,
        num_chunks=6,
        ssd_slots=6,
        prefetch={
            "prefetch_max_requests": 2,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 2,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))

        # Pending prefetch submissions are discarded by a cache reset.
        _reset(h)
        r1 = _ctx("r1")
        h.manager.on_new_request(r1)
        assert h.manager.prefetch_request(r1, keys) == 4
        h.manager.reset_cache()
        h.manager.on_reset_flushed()
        assert h.manager._pending_load_submissions == {}
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._inflight_promotion_keys == set()
        assert not h.manager.has_pending_work()

        # A commit that uses only part of the prefetched run counts the rest
        # as unused and releases prefetch ownership.
        _reset(h)
        r2 = _ctx("r2")
        h.manager.on_new_request(r2)
        assert h.manager.prefetch_request(r2, keys) == 4
        _settle(h)
        assert h.manager.commit_hits(keys[:2], r2) == dict.fromkeys(
            keys[:2], CacheHitSource.DISK
        )
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 2
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 2
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        h.manager.on_request_finished(r2)


def test_prefetch_engine_handles_full_prefix_and_prefetch_config_validation(tmp_path):
    """A full re-run of the same 4 keys stays idempotent; bad configs fail."""
    with _open(
        tmp_path,
        num_chunks=4,
        ssd_slots=4,
        prefetch={
            "prefetch_max_requests": 1,
            "prefetch_max_chunks": 4,
            "prefetch_max_bytes": 4 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 1,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        r1 = _ctx("r1")
        h.manager.on_new_request(r1)
        assert h.manager.prefetch_request(r1, keys) == 4
        _settle(h)
        assert h.manager.commit_hits(keys, r1) == dict.fromkeys(
            keys, CacheHitSource.DISK
        )
        h.manager.on_request_finished(r1)
        _settle(h)
        counts = _prefetch_counts(h)
        assert counts[_PF.PREFETCH_REQUESTS] == 1
        assert counts[_PF.PREFETCH_CHUNKS] == 4
        assert counts[_PF.PREFETCH_CONSUMED_CHUNKS] == 4
        assert counts[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert counts[_PF.PREFETCH_CANCELLED_CHUNKS] == 0
        assert counts[_PF.PREFETCH_EVICTED_CHUNKS] == 0

    with pytest.raises(ValueError, match="prefetch_max_chunks"):
        PrefetchConfig(max_requests=1, max_chunks=0, max_bytes=1).validate()


# ---------------------------------------------------------------------------
# Same-step reservations and unique-chunk accounting
# ---------------------------------------------------------------------------


def test_prefetch_same_step_job_budget_counts_pending_admissions(tmp_path):
    """A staged (not yet flushed) prefetch admission already owns a job slot."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 1,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        r1, r2 = _ctx("r1"), _ctx("r2")
        h.manager.on_new_request(r1)
        h.manager.on_new_request(r2)

        assert h.manager.prefetch_request(r1, keys[:2]) == 2
        assert _pending_prefetch(h) == [(0, True, 2)]
        assert h.manager._prefetch_job_keys == {}
        # Still same step: r2 would become a second prefetch job, but the only
        # job slot is already promised to the staged r1 admission.
        assert h.manager.prefetch_request(r2, keys[2:]) == 0
        assert _pending_prefetch(h) == [(0, True, 2)]
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_REQUESTS] == 1
        assert c[_PF.PREFETCH_DEFERRED] == 1

        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 1
        _settle(h)
        assert h.tier.engine.stats()["load_bytes"] == 2 * _ROW_BYTES
        assert h.manager._prefetch_job_keys == {}
        assert set(h.manager._prefetch_keys) == set(keys[:2])
        h.manager.on_request_finished(r1)
        h.manager.on_request_finished(r2)


def test_prefetch_same_step_slot_budget_counts_pending_reservations(tmp_path):
    """Staged prefetch chunks count against the free-slot reserve before flush."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
            "prefetch_reserve_free_chunks": 2,
        },
    ) as h:
        keys = [_key(i) for i in range(8)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        assert h.primary.get_num_free_chunks() == 8
        r1, r2 = _ctx("r1"), _ctx("r2")
        h.manager.on_new_request(r1)
        h.manager.on_new_request(r2)

        # 8 free - 0 staged - 4 new = 4 >= reserve 2 -> admitted.
        assert h.manager.prefetch_request(r1, keys[:4]) == 4
        # Same step: 8 - 4 staged - 4 new = 0 < reserve 2 -> deferred.
        assert h.manager.prefetch_request(r2, keys[4:]) == 0
        assert _pending_prefetch(h) == [(0, True, 4)]
        h.manager.on_schedule_end(_SCHEDULE_END)
        _settle(h)
        # Flush兑现 the reservation: four free slots remain, i.e. the reserve.
        assert h.primary.get_num_free_chunks() == 4
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_REQUESTS] == 1
        assert c[_PF.PREFETCH_DEFERRED] == 1
        assert c[_PF.PREFETCH_CHUNKS] == 4
        h.manager.on_request_finished(r1)
        h.manager.on_request_finished(r2)


def test_prefetch_slot_budget_counts_pending_on_demand_promotions(tmp_path):
    """An on-demand promotion staged in the same step also reserves its slots."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
            "prefetch_reserve_free_chunks": 2,
        },
    ) as h:
        keys = [_key(i) for i in range(8)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        demand, pf1, pf2 = _ctx("demand"), _ctx("pf1"), _ctx("pf2")
        h.manager.on_new_request(demand)
        for key in keys[:2]:
            assert h.manager.lookup(key, demand) is LookupResult.HIT_PENDING
        h.manager.on_new_request(pf1)
        h.manager.on_new_request(pf2)
        # 8 free - 2 staged on-demand - 4 prefetch = 2 >= reserve 2 -> admitted.
        assert h.manager.prefetch_request(pf1, keys[2:6]) == 4
        assert _pending_prefetch(h) == [(0, False, 2), (0, True, 4)]
        # 8 - (2 + 4 staged) - 2 new = 0 < 2 -> deferred.
        assert h.manager.prefetch_request(pf2, keys[6:]) == 0
        h.manager.on_schedule_end(_SCHEDULE_END)
        _settle(h)
        assert h.primary.get_num_free_chunks() == 2
        assert h.manager.lookup(keys[0], demand) is LookupResult.HIT
        assert h.manager.lookup(keys[2], pf1) is LookupResult.HIT
        h.manager.on_request_finished(demand)
        h.manager.on_request_finished(pf1)
        h.manager.on_request_finished(pf2)


def test_prefetch_overlap_counts_unique_chunks_only(tmp_path):
    """A tail probe then a full prefix counts four unique chunks, not six."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        a, b = _ctx("a"), _ctx("b")
        h.manager.on_new_request(a)
        h.manager.on_new_request(b)

        # Probe: only the two tail chunks are expected.
        assert h.manager.prefetch_request(a, keys[2:]) == 2
        # The four-chunk prefix overlaps them: only the two new chunks are
        # admitted and budgeted; the tail is shared in-flight progress.
        assert h.manager.prefetch_request(b, keys) == 2
        pending_lens = sorted(
            len(e.keys) for e in h.manager._pending_load_submissions[0].values()
        )
        assert pending_lens == [2, 2]
        assert set(h.manager._prefetch_keys) == set(keys)
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_PROBES] == 2
        assert c[_PF.PREFETCH_REQUESTS] == 2
        assert c[_PF.PREFETCH_CHUNKS] == 4  # not 2 + 4 = 6
        assert c[_PF.PREFETCH_BYTES] == 4 * _ROW_BYTES
        assert h.manager._prefetch_consumers == {"b": set(keys[2:])}

        h.manager.on_schedule_end(_SCHEDULE_END)
        assert sorted(len(v) for v in h.manager._prefetch_job_keys.values()) == [2, 2]
        assert h.tier.engine.drain(5.0) is True
        h.manager.on_schedule_end(_SCHEDULE_END)
        for key in keys:
            assert h.manager.lookup(key, b) is LookupResult.HIT
        assert h.primary.get_num_free_chunks() == 4  # exactly four slots allocated

        assert h.manager.commit_hits(keys, b) == dict.fromkeys(
            keys, CacheHitSource.DISK
        )
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 4
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 0
        assert c[_PF.PREFETCH_EVICTED_CHUNKS] == 0
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._prefetch_consumers == {}
        h.manager.on_request_finished(a)
        h.manager.on_request_finished(b)


def test_prefetch_cross_step_overlap_and_owner_finish_keeps_shared_job(tmp_path):
    """A cross-step shared prefix survives its owner finishing early."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        owner, consumer = _ctx("owner"), _ctx("consumer")
        h.manager.on_new_request(owner)
        h.manager.on_new_request(consumer)

        assert h.manager.prefetch_request(owner, keys[2:]) == 2
        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 1

        # Next step: owner's tail promotion is in flight; the consumer's full
        # prefix shares it and adds only its two unique front chunks.
        assert h.manager.prefetch_request(consumer, keys) == 2
        assert h.manager._prefetch_consumers == {"consumer": set(keys[2:])}
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CHUNKS] == 4
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 2

        # Owner finishes before the shared promotion lands: the claim keeps the
        # job alive for the consumer's admitted prefix.
        h.manager.on_request_finished(owner)
        assert len(h.manager._prefetch_job_keys) == 2
        assert "owner" not in h.manager._prefetch_entries
        assert set(h.manager._prefetch_keys) == set(keys)

        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        for key in keys:
            assert h.manager.lookup(key, consumer) is LookupResult.HIT
        assert h.manager.commit_hits(keys, consumer) == dict.fromkeys(
            keys, CacheHitSource.DISK
        )
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 4
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 0
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._prefetch_consumers == {}
        h.manager.on_request_finished(consumer)


def test_prefetch_shared_consumer_cancel_releases_claims_and_jobs(tmp_path):
    """Cancelling the shared consumer lets both owners' jobs cancel once."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        owner, consumer = _ctx("owner"), _ctx("consumer")
        h.manager.on_new_request(owner)
        h.manager.on_new_request(consumer)

        assert h.manager.prefetch_request(owner, keys[2:]) == 2
        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert h.manager.prefetch_request(consumer, keys) == 2
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 2

        # The shared consumer cancels (finishes without committing): its claim
        # goes away and its own unique-chunk job is cancelled.
        h.manager.on_request_finished(consumer)
        assert h.manager._prefetch_consumers == {}
        assert "consumer" not in h.manager._prefetch_entries
        # Only the consumer's own job has a pending native cancel so far; the
        # owner is still active, so its job stays.
        assert len(h.manager._prefetch_job_keys) == 2
        assert len(h.manager._prefetch_cancel_requested) == 1

        h.manager.on_request_finished(owner)
        assert len(h.manager._prefetch_cancel_requested) == 2
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        assert h.manager._prefetch_job_keys == {}
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 4
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 0
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._inflight_promotion_keys == set()
        assert h.primary.get_num_free_chunks() == 8
        assert h.tier.engine.stats()["inflight_read_jobs"] == 0


def test_prefetch_inflight_prefix_shortening_counts_unused_once(tmp_path):
    """A shortened in-flight commit leaves the rest unused without double count."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        r = _ctx("r")
        h.manager.on_new_request(r)
        assert h.manager.prefetch_request(r, keys) == 4
        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 1

        # Commit a shorter prefix while the promotion is still in flight.
        assert h.manager.commit_hits(keys[:2], r) == dict.fromkeys(
            keys[:2], CacheHitSource.DISK
        )
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 2
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 2
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        # The in-flight write targets stay protected until the job completes.
        assert h.manager._inflight_promotion_keys == set(keys)

        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 2
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 2
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 0
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_job_keys == {}
        assert h.manager._inflight_promotion_keys == set()
        assert h.primary.get_num_free_chunks() == 4
        for key in keys:
            assert h.manager.lookup(key, r) is LookupResult.HIT
        h.manager.on_request_finished(r)


def test_prefetch_reserves_one_reload_queue_slot_for_on_demand(tmp_path):
    """With reload admission on, prefetch never takes the last read-queue slot."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        max_reload_inflight_jobs=2,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        r1, r2 = _ctx("r1"), _ctx("r2")
        demand = ReqContext(
            req_id="demand",
            _offload_key_positions={keys[2]: 0, keys[3]: 1},
        )
        h.manager.on_new_request(r1)
        h.manager.on_new_request(r2)
        h.manager.on_new_request(demand)

        assert h.manager.prefetch_request(r1, keys[:2]) == 2
        # Admitting r2 would leave zero read-queue slots for on-demand reloads
        # (busy 0 + staged 1 + new 1 == max_reload_inflight_jobs=2).
        assert h.manager.prefetch_request(r2, keys[2:]) == 0

        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert h.tier.engine.stats()["inflight_read_jobs"] == 1
        # The on-demand reload still fits (busy 1 < limit 2) and is admitted;
        # without the reservation it would be rejected as congested.
        assert h.manager.lookup(keys[2], demand) is LookupResult.HIT_PENDING
        h.manager.on_schedule_end(_SCHEDULE_END)
        h.tier.engine.set_io_paused(False, False)
        _settle(h)

        assert h.manager.lookup(keys[2], demand) is LookupResult.HIT
        assert h.manager.commit_hits([keys[2]], demand) == {
            keys[2]: CacheHitSource.DISK
        }
        assert h.manager.commit_hits(keys[:2], r1) == dict.fromkeys(
            keys[:2], CacheHitSource.DISK
        )
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_REQUESTS] == 1
        assert c[_PF.PREFETCH_DEFERRED] == 1
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 2
        for ctx in (r1, r2, demand):
            h.manager.on_request_finished(ctx)


def test_prefetch_on_eviction_uses_free_slots_only_and_demand_has_priority(tmp_path):
    """Prefetch leaves a reserve under on_eviction; on-demand reload wins slots."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        policy="on_eviction",
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(12)]
        a = _ctx("a")
        h.manager.on_new_request(a)
        out = h.manager.prepare_store(keys[:6], a, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and list(out.keys_to_store) == keys[:6]
        h.manager.complete_store(
            list(out.keys_to_store), a, trigger=StoreTrigger.ON_COMPUTE
        )
        _settle(h)
        assert h.primary.get_num_free_chunks() == 2

        # Two demotion cycles create SSD copies of 0..3 while keeping 2 free
        # slots and 6 resident chunks.
        b = _ctx("b")
        h.manager.on_new_request(b)
        h.tier.engine.set_io_paused(False, True)
        out = h.manager.prepare_store(keys[6:10], b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert list(out.keys_to_store) == keys[6:8]
        assert list(out.keys_to_retry) == keys[8:10]
        assert list(out.evicted_keys) == keys[:2]
        h.manager.complete_store(
            list(out.keys_to_store), b, trigger=StoreTrigger.ON_COMPUTE
        )
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        assert h.primary.num_reserved_evictions == 0
        assert h.tier.lookup(keys[0], a) is LookupResult.HIT
        assert h.primary.get_num_free_chunks() == 2

        h.tier.engine.set_io_paused(False, True)
        out = h.manager.prepare_store(keys[8:12], b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert list(out.keys_to_store) == keys[8:10]
        assert list(out.keys_to_retry) == keys[10:12]
        assert list(out.evicted_keys) == keys[2:4]
        h.manager.complete_store(
            list(out.keys_to_store), b, trigger=StoreTrigger.ON_COMPUTE
        )
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        assert h.primary.num_reserved_evictions == 0
        assert h.tier.lookup(keys[2], b) is LookupResult.HIT
        assert h.primary.get_num_free_chunks() == 2
        evictions_before = h.primary._pool.stats()["evictions"]

        # Prefetch may only use the two free slots: a three-chunk prefix is
        # deferred without evicting any resident DRAM chunk.
        pf = _ctx("pf")
        h.manager.on_new_request(pf)
        assert h.manager.prefetch_request(pf, keys[:3]) == 0
        assert h.primary._pool.stats()["evictions"] == evictions_before
        assert h.primary.get_num_free_chunks() == 2
        assert h.manager.prefetch_request(pf, keys[:2]) == 2
        h.manager.on_schedule_end(_SCHEDULE_END)
        _settle(h)
        assert h.primary.get_num_free_chunks() == 0
        assert h.primary.lookup(keys[0], pf) is LookupResult.HIT

        # An on-demand reload has priority: it evicts a cold resident chunk
        # (not the prefetched ones) to allocate its slot.
        demand = ReqContext(
            req_id="demand",
            _offload_key_positions={keys[2]: 0, keys[3]: 1},
        )
        h.manager.on_new_request(demand)
        assert h.manager.lookup(keys[2], demand) is LookupResult.HIT_PENDING
        h.manager.on_schedule_end(_SCHEDULE_END)
        _settle(h)
        assert h.manager.lookup(keys[2], demand) is LookupResult.HIT
        assert h.manager.commit_hits([keys[2]], demand) == {
            keys[2]: CacheHitSource.DISK
        }
        assert h.manager.commit_hits(keys[:2], pf) == dict.fromkeys(
            keys[:2], CacheHitSource.DISK
        )
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 2
        assert c[_PF.PREFETCH_EVICTED_CHUNKS] == 0
        assert h.manager._prefetch_keys == set()

        # Cold resident blocks still demote under capacity pressure.
        out = h.manager.prepare_store(keys[10:12], b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert list(out.keys_to_store) == []
        assert list(out.keys_to_retry) == keys[10:12]
        demoted = list(out.evicted_keys)
        assert len(demoted) == 2
        _settle(h)
        assert h.primary.num_reserved_evictions == 0
        for key in demoted:
            assert h.tier.lookup(key, b) is LookupResult.HIT
        assert h.primary._pool.stats()["evictions"] > evictions_before
        for ctx in (a, b, pf, demand):
            h.manager.on_request_finished(ctx)


# ---------------------------------------------------------------------------
# Native read-queue capacity in prefetch admission and on-demand bursts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("hard_cap", "explicit_cap"), [(1, 0), (1, 4)])
def test_prefetch_respects_native_hard_read_queue_cap_for_on_demand(
    tmp_path, hard_cap, explicit_cap
):
    """The native hard cap limits the read queue even without an explicit cap."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        max_inflight_jobs=hard_cap,
        max_reload_inflight_jobs=explicit_cap,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        assert h.tier.max_inflight_jobs == hard_cap
        assert h.tier.layout_info["max_inflight_jobs"] == hard_cap
        assert h.tier.read_queue_capacity() == hard_cap

        # One shared native read slot: prefetch must leave it to on-demand.
        pf = _ctx("pf")
        h.manager.on_new_request(pf)
        assert h.manager.prefetch_request(pf, keys[:2]) == 0
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_DEFERRED] == 1
        assert c[_PF.PREFETCH_CHUNKS] == 0
        assert h.manager._prefetch_keys == set()

        # The on-demand reload gets the slot instead of being submit-rejected.
        demand = _demand("demand", keys[2:4])
        h.manager.on_new_request(demand)
        h.tier.engine.set_io_paused(True, False)
        assert [h.manager.lookup(k, demand) for k in keys[2:4]] == (
            [LookupResult.HIT_PENDING] * 2
        )
        h.manager.on_schedule_end(_SCHEDULE_END)
        stats = h.tier.engine.stats()
        assert stats["inflight_read_jobs"] == 1
        assert stats["queue_rejections"] == 0
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        assert [h.manager.lookup(k, demand) for k in keys[2:4]] == (
            [LookupResult.HIT] * 2
        )
        assert h.manager.commit_hits(keys[2:4], demand) == dict.fromkeys(
            keys[2:4], CacheHitSource.DISK
        )
        for ctx in (pf, demand):
            h.manager.on_request_finished(ctx)


@pytest.mark.parametrize(("hard_cap", "explicit_cap"), [(2, 4), (4, 2)])
def test_prefetch_read_queue_capacity_is_min_of_hard_and_explicit_caps(
    tmp_path, hard_cap, explicit_cap
):
    """The effective read-queue capacity is the tighter positive limit."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        max_inflight_jobs=hard_cap,
        max_reload_inflight_jobs=explicit_cap,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(8)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        assert h.tier.read_queue_capacity() == min(hard_cap, explicit_cap)
        pf1, pf2 = _ctx("pf1"), _ctx("pf2")
        h.manager.on_new_request(pf1)
        h.manager.on_new_request(pf2)
        assert h.manager.prefetch_request(pf1, keys[:2]) == 2
        # Capacity 2: a second prefetch job would take the on-demand slot.
        assert h.manager.prefetch_request(pf2, keys[2:4]) == 0
        assert _pending_prefetch(h) == [(0, True, 2)]

        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert h.tier.engine.stats()["inflight_read_jobs"] == 1

        demand = _demand("demand", keys[4:6])
        h.manager.on_new_request(demand)
        assert h.manager.lookup(keys[4], demand) is LookupResult.HIT_PENDING
        assert h.manager.lookup(keys[5], demand) is LookupResult.HIT_PENDING
        # A same-step burst beyond the effective cap is refused, not staged.
        burst = _demand("burst", [keys[6]])
        h.manager.on_new_request(burst)
        assert h.manager.lookup(keys[6], burst) is LookupResult.MISS
        h.manager.on_schedule_end(_SCHEDULE_END)
        stats = h.tier.engine.stats()
        assert stats["inflight_read_jobs"] == 2
        assert stats["queue_rejections"] == 0
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        for ctx, ks in ((pf1, keys[:2]), (demand, keys[4:6])):
            assert [h.manager.lookup(k, ctx) for k in ks] == (
                [LookupResult.HIT] * len(ks)
            )
            assert h.manager.commit_hits(ks, ctx) == dict.fromkeys(
                ks, CacheHitSource.DISK
            )
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_REQUESTS] == 1
        assert c[_PF.PREFETCH_DEFERRED] == 1
        for ctx in (pf1, pf2, demand, burst):
            h.manager.on_request_finished(ctx)


@pytest.mark.parametrize(("hard_cap", "explicit_cap"), [(2, 4), (4, 2), (2, 0)])
def test_on_demand_burst_counts_same_step_staged_jobs(tmp_path, hard_cap, explicit_cap):
    """A same-step on-demand burst is admitted up to effective capacity."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        max_inflight_jobs=hard_cap,
        max_reload_inflight_jobs=explicit_cap,
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        demands = [_demand(f"d{i}", [keys[i]]) for i in range(3)]
        for ctx in demands:
            h.manager.on_new_request(ctx)
        h.tier.engine.set_io_paused(True, False)
        results = [h.manager.lookup(keys[i], demands[i]) for i in range(3)]
        assert results == [
            LookupResult.HIT_PENDING,
            LookupResult.HIT_PENDING,
            LookupResult.MISS,
        ]
        h.manager.on_schedule_end(_SCHEDULE_END)
        stats = h.tier.engine.stats()
        assert stats["inflight_read_jobs"] == 2
        assert stats["queue_rejections"] == 0
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        for i in range(2):
            assert h.manager.lookup(keys[i], demands[i]) is LookupResult.HIT
            assert h.manager.commit_hits([keys[i]], demands[i]) == {
                keys[i]: CacheHitSource.DISK
            }
        # The refused member retries once capacity frees up.
        assert h.manager.lookup(keys[2], demands[2]) is LookupResult.HIT_PENDING
        h.manager.on_schedule_end(_SCHEDULE_END)
        _settle(h)
        assert h.manager.lookup(keys[2], demands[2]) is LookupResult.HIT
        assert h.manager.commit_hits([keys[2]], demands[2]) == {
            keys[2]: CacheHitSource.DISK
        }
        assert h.tier.engine.stats()["queue_rejections"] == 0
        for ctx in demands:
            h.manager.on_request_finished(ctx)


def test_demand_staged_before_prefetch_reserves_read_queue_slot(tmp_path):
    """An on-demand job staged first counts against prefetch admission."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        max_inflight_jobs=2,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(6)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        d1, pf, d2 = _demand("d1", [keys[0]]), _ctx("pf"), _demand("d2", [keys[1]])
        for ctx in (d1, pf, d2):
            h.manager.on_new_request(ctx)
        h.tier.engine.set_io_paused(True, False)
        assert h.manager.lookup(keys[0], d1) is LookupResult.HIT_PENDING
        # One on-demand job is staged; prefetch may not take the last slot.
        assert h.manager.prefetch_request(pf, keys[2:4]) == 0
        assert h.manager.lookup(keys[1], d2) is LookupResult.HIT_PENDING
        # Two staged on-demand jobs now fill capacity; prefetch still defers.
        assert h.manager.prefetch_request(pf, keys[2:4]) == 0
        h.manager.on_schedule_end(_SCHEDULE_END)
        stats = h.tier.engine.stats()
        assert stats["inflight_read_jobs"] == 2
        assert stats["queue_rejections"] == 0
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        assert h.manager.lookup(keys[0], d1) is LookupResult.HIT
        assert h.manager.lookup(keys[1], d2) is LookupResult.HIT
        assert h.manager.commit_hits([keys[0]], d1) == {keys[0]: CacheHitSource.DISK}
        assert h.manager.commit_hits([keys[1]], d2) == {keys[1]: CacheHitSource.DISK}
        # Once the queue drains, the prefetch probe admits its prefix again.
        assert h.manager.prefetch_request(pf, keys[2:4]) == 2
        for ctx in (d1, pf, d2):
            h.manager.on_request_finished(ctx)


def test_prefetch_staged_before_demand_leaves_reserved_slot(tmp_path):
    """Prefetch leaves one read slot that a same-step on-demand lookup uses."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        max_inflight_jobs=2,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(6)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        pf = _ctx("pf")
        d1, d2 = _demand("d1", [keys[2]]), _demand("d2", [keys[3]])
        for ctx in (pf, d1, d2):
            h.manager.on_new_request(ctx)
        h.tier.engine.set_io_paused(True, False)
        assert h.manager.prefetch_request(pf, keys[:2]) == 2
        # Capacity 2: the staged prefetch job leaves one on-demand slot.
        assert h.manager.lookup(keys[2], d1) is LookupResult.HIT_PENDING
        assert h.manager.lookup(keys[3], d2) is LookupResult.MISS
        h.manager.on_schedule_end(_SCHEDULE_END)
        stats = h.tier.engine.stats()
        assert stats["inflight_read_jobs"] == 2
        assert stats["queue_rejections"] == 0
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        assert [h.manager.lookup(k, pf) for k in keys[:2]] == ([LookupResult.HIT] * 2)
        assert h.manager.lookup(keys[2], d1) is LookupResult.HIT
        assert h.manager.commit_hits(keys[:2], pf) == dict.fromkeys(
            keys[:2], CacheHitSource.DISK
        )
        assert h.manager.commit_hits([keys[2]], d1) == {keys[2]: CacheHitSource.DISK}
        # The burst member retries once the queue drains.
        assert h.manager.lookup(keys[3], d2) is LookupResult.HIT_PENDING
        h.manager.on_schedule_end(_SCHEDULE_END)
        _settle(h)
        assert h.manager.lookup(keys[3], d2) is LookupResult.HIT
        assert h.manager.commit_hits([keys[3]], d2) == {keys[3]: CacheHitSource.DISK}
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_REQUESTS] == 1
        assert c[_PF.PREFETCH_DEFERRED] == 0
        for ctx in (pf, d1, d2):
            h.manager.on_request_finished(ctx)


# ---------------------------------------------------------------------------
# Shared prefetch cancellation, takeover and disk provenance accounting
# ---------------------------------------------------------------------------


def test_prefetch_owner_finish_before_flush_keeps_consumer_prefix(tmp_path):
    """An owner exiting pre-flush must not drop a consumer's shared prefix."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        owner, consumer = _ctx("owner"), _ctx("consumer")
        h.manager.on_new_request(owner)
        h.manager.on_new_request(consumer)
        assert h.manager.prefetch_request(owner, keys[2:4]) == 2
        assert h.manager.prefetch_request(consumer, keys) == 2
        assert h.manager._prefetch_consumers == {"consumer": set(keys[2:4])}

        h.manager.on_request_finished(owner)
        assert "owner" not in h.manager._prefetch_entries
        assert h.manager._prefetch_keys == set(keys)
        assert h.manager._inflight_promotion_keys == set(keys)
        pending_keys = {
            key
            for by_ctx in h.manager._pending_load_submissions.values()
            for entry in by_ctx.values()
            for key in entry.keys
        }
        assert pending_keys == set(keys)

        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 2
        assert {
            key for job in h.manager._prefetch_job_keys.values() for key in job
        } == set(keys)
        assert h.manager._prefetch_cancel_requested == set()
        h.tier.engine.set_io_paused(False, False)
        _settle(h)

        assert [h.manager.lookup(k, consumer) for k in keys] == ([LookupResult.HIT] * 4)
        assert h.manager.commit_hits(keys, consumer) == dict.fromkeys(
            keys, CacheHitSource.DISK
        )
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 4
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 0
        assert c[_PF.PREFETCH_EVICTED_CHUNKS] == 0
        assert h.primary.get_num_free_chunks() == 4
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._prefetch_job_keys == {}
        assert h.manager._prefetch_consumers == {}
        assert h.manager._inflight_promotion_keys == set()
        h.manager.on_request_finished(consumer)


def test_prefetch_owner_finish_before_flush_after_consumer_commit(tmp_path):
    """A committed consumer plan keeps the owner's staged record alive."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        owner, consumer = _ctx("owner"), _ctx("consumer")
        h.manager.on_new_request(owner)
        h.manager.on_new_request(consumer)
        assert h.manager.prefetch_request(owner, keys[2:4]) == 2
        assert h.manager.prefetch_request(consumer, keys) == 2
        assert [h.manager.lookup(k, consumer) for k in keys] == (
            [LookupResult.HIT_PENDING] * 4
        )
        assert h.manager.commit_hits(keys, consumer) == dict.fromkeys(
            keys, CacheHitSource.DISK
        )
        assert _prefetch_counts(h)[_PF.PREFETCH_CONSUMED_CHUNKS] == 4

        h.manager.on_request_finished(owner)
        # The committed consumer plan still needs the owner's two blocks.
        pending_keys = {
            key
            for by_ctx in h.manager._pending_load_submissions.values()
            for entry in by_ctx.values()
            for key in entry.keys
        }
        assert set(keys[2:4]) <= pending_keys
        assert h.manager._inflight_promotion_keys == set(keys)
        assert h.manager._prefetch_keys == set()

        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 2
        assert h.tier.engine.stats()["inflight_read_jobs"] == 2
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        assert [h.manager.lookup(k, consumer) for k in keys] == ([LookupResult.HIT] * 4)
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._prefetch_job_keys == {}
        assert h.manager._prefetch_consumers == {}
        assert h.manager._inflight_promotion_keys == set()
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 4
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 0
        assert h.primary.get_num_free_chunks() == 4
        h.manager.on_request_finished(consumer)


def test_prefetch_three_requests_keep_shared_disk_provenance(tmp_path):
    """Last consumer still sees disk provenance after two earlier requests exit."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(6)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        owner, c1, c2 = _ctx("owner"), _ctx("c1"), _ctx("c2")
        for ctx in (owner, c1, c2):
            h.manager.on_new_request(ctx)

        # Owner prefetches the two-block tail and its job finishes (resident).
        assert h.manager.prefetch_request(owner, keys[4:6]) == 2
        _settle(h)
        assert h.manager._prefetch_keys == set(keys[4:6])
        assert h.manager._prefetch_job_keys == {}

        # c1 prefetches the six-block prefix: only its four front blocks are
        # new; the resident owner tail keeps its own provenance.
        assert h.manager.prefetch_request(c1, keys) == 4
        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 1

        # c2 takes all six blocks on demand while c1's job is in flight.
        lookups = [h.manager.lookup(k, c2) for k in keys]
        assert lookups == [LookupResult.HIT_PENDING] * 4 + [LookupResult.HIT] * 2
        claims_before_commit = {
            req_id: set(claimed)
            for req_id, claimed in h.manager._prefetch_consumers.items()
        }

        # c1 commits its four blocks and exits; the owner exits next.
        assert h.manager.commit_hits(keys[:4], c1) == dict.fromkeys(
            keys[:4], CacheHitSource.DISK
        )
        h.manager.on_request_finished(c1)
        h.manager.on_request_finished(owner)

        # The last consumer commits all six blocks; all were prefetched -> disk.
        sources = h.manager.commit_hits(keys, c2)
        assert sources == dict.fromkeys(keys, CacheHitSource.DISK)
        assert claims_before_commit.get("c2") == set(keys)
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 6
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 0
        assert c[_PF.PREFETCH_EVICTED_CHUNKS] == 0

        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        assert [h.manager.lookup(k, c2) for k in keys] == ([LookupResult.HIT] * 6)
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._prefetch_job_keys == {}
        assert h.manager._prefetch_consumers == {}
        assert h.manager._inflight_promotion_keys == set()
        h.manager.on_request_finished(c2)


def test_prefetch_two_consumers_take_over_before_flush(tmp_path):
    """Owner and first consumer exit pre-flush; the last consumer keeps all."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(5)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        owner, c1, c2 = _ctx("owner"), _ctx("c1"), _ctx("c2")
        for ctx in (owner, c1, c2):
            h.manager.on_new_request(ctx)
        assert h.manager.prefetch_request(owner, keys[2:4]) == 2
        assert h.manager.prefetch_request(c1, keys[:4]) == 2
        # c2's five-block prefix adds only its last block; four are shared.
        assert h.manager.prefetch_request(c2, keys) == 1
        assert h.manager._prefetch_consumers == {
            "c1": set(keys[2:4]),
            "c2": set(keys[:4]),
        }
        assert h.manager._prefetch_keys == set(keys)

        h.manager.on_request_finished(owner)
        h.manager.on_request_finished(c1)
        pending_keys = {
            key
            for by_ctx in h.manager._pending_load_submissions.values()
            for entry in by_ctx.values()
            for key in entry.keys
        }
        assert h.manager._prefetch_keys == set(keys)
        assert pending_keys == set(keys)
        assert h.manager._inflight_promotion_keys == set(keys)
        assert h.manager._prefetch_consumers == {"c2": set(keys[:4])}

        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 3
        assert {
            key for job in h.manager._prefetch_job_keys.values() for key in job
        } == set(keys)
        assert h.manager._prefetch_cancel_requested == set()
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        assert [h.manager.lookup(k, c2) for k in keys] == ([LookupResult.HIT] * 5)
        assert h.manager.commit_hits(keys, c2) == dict.fromkeys(
            keys, CacheHitSource.DISK
        )
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 5
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 0
        assert h.primary.get_num_free_chunks() == 3
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._prefetch_job_keys == {}
        assert h.manager._prefetch_consumers == {}
        assert h.manager._inflight_promotion_keys == set()
        h.manager.on_request_finished(c2)


def test_prefetch_two_consumers_take_over_after_flush(tmp_path):
    """Owner and first consumer exit post-flush; the last keeps all jobs alive."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
        },
    ) as h:
        keys = [_key(i) for i in range(5)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        owner, c1, c2 = _ctx("owner"), _ctx("c1"), _ctx("c2")
        for ctx in (owner, c1, c2):
            h.manager.on_new_request(ctx)
        assert h.manager.prefetch_request(owner, keys[2:4]) == 2
        assert h.manager.prefetch_request(c1, keys[:4]) == 2
        assert h.manager.prefetch_request(c2, keys) == 1
        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 3
        assert h.tier.engine.stats()["inflight_read_jobs"] == 3

        h.manager.on_request_finished(owner)
        h.manager.on_request_finished(c1)
        assert h.manager._prefetch_keys == set(keys)
        assert len(h.manager._prefetch_job_keys) == 3
        assert h.manager._prefetch_cancel_requested == set()
        assert h.manager._prefetch_consumers == {"c2": set(keys[:4])}

        assert [h.manager.lookup(k, c2) for k in keys] == (
            [LookupResult.HIT_PENDING] * 5
        )
        assert h.manager.commit_hits(keys, c2) == dict.fromkeys(
            keys, CacheHitSource.DISK
        )
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 5
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 0
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        assert [h.manager.lookup(k, c2) for k in keys] == ([LookupResult.HIT] * 5)
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._prefetch_job_keys == {}
        assert h.manager._prefetch_consumers == {}
        assert h.manager._inflight_promotion_keys == set()
        h.manager.on_request_finished(c2)


def test_prefetch_timeout_keeps_shared_progress_for_active_consumer(tmp_path):
    """An owner timeout keeps the shared job while a consumer still claims it."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
            "prefetch_timeout_s": 0.3,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        owner, consumer = _ctx("owner"), _ctx("consumer")
        h.manager.on_new_request(owner)
        h.manager.on_new_request(consumer)
        assert h.manager.prefetch_request(owner, keys[2:4]) == 2
        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 1
        time.sleep(0.35)
        assert h.manager.prefetch_request(consumer, keys) == 2
        # Flush consumer's job; the timed-out owner releases only its entry.
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert "owner" not in h.manager._prefetch_entries
        assert h.manager._prefetch_keys == set(keys)
        assert h.manager._prefetch_consumers == {"consumer": set(keys[2:4])}
        assert len(h.manager._prefetch_job_keys) == 2
        assert h.manager._prefetch_cancel_requested == set()

        assert [h.manager.lookup(k, consumer) for k in keys] == (
            [LookupResult.HIT_PENDING] * 4
        )
        assert h.manager.commit_hits(keys, consumer) == dict.fromkeys(
            keys, CacheHitSource.DISK
        )
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        assert [h.manager.lookup(k, consumer) for k in keys] == ([LookupResult.HIT] * 4)
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 4
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 0
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._prefetch_job_keys == {}
        assert h.manager._prefetch_consumers == {}
        assert h.manager._inflight_promotion_keys == set()
        h.manager.on_request_finished(owner)
        h.manager.on_request_finished(consumer)


def test_prefetch_timeout_shared_last_claim_expires_cancels_all(tmp_path):
    """With no claim left, a timed-out shared prefetch cancels every job."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
            "prefetch_timeout_s": 0.05,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        owner, consumer = _ctx("owner"), _ctx("consumer")
        h.manager.on_new_request(owner)
        h.manager.on_new_request(consumer)
        assert h.manager.prefetch_request(owner, keys[2:4]) == 2
        assert h.manager.prefetch_request(consumer, keys) == 2
        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert len(h.manager._prefetch_job_keys) == 2
        time.sleep(0.06)
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert h.manager._prefetch_entries == {}
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_consumers == {}

        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 4
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 0
        assert h.manager._prefetch_job_keys == {}
        assert h.manager._prefetch_cancel_requested == set()
        assert h.manager._inflight_promotion_keys == set()
        stats = h.tier.engine.stats()
        assert stats["inflight_read_jobs"] == 0 and stats["pinned_slots"] == 0
        assert h.primary.get_num_free_chunks() == 8
        h.manager.on_request_finished(owner)
        h.manager.on_request_finished(consumer)


def test_prefetch_owner_timeout_then_consumer_exit_cancels_shared_jobs(tmp_path):
    """The last consumer's exit cancels jobs kept alive by its claim."""
    with _open(
        tmp_path,
        num_chunks=8,
        ssd_slots=8,
        prefetch={
            "prefetch_max_requests": 4,
            "prefetch_max_chunks": 8,
            "prefetch_max_bytes": 8 * _ROW_BYTES,
            "prefetch_max_inflight_jobs": 4,
            "prefetch_timeout_s": 0.2,
        },
    ) as h:
        keys = [_key(i) for i in range(4)]
        _fill_ssd(h, keys, _ctx("warm"))
        _reset(h)
        owner, consumer = _ctx("owner"), _ctx("consumer")
        h.manager.on_new_request(owner)
        h.manager.on_new_request(consumer)
        assert h.manager.prefetch_request(owner, keys[2:4]) == 2
        h.tier.engine.set_io_paused(True, False)
        h.manager.on_schedule_end(_SCHEDULE_END)
        time.sleep(0.25)
        assert h.manager.prefetch_request(consumer, keys) == 2
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert "owner" not in h.manager._prefetch_entries
        assert h.manager._prefetch_keys == set(keys)
        assert h.manager._prefetch_consumers == {"consumer": set(keys[2:4])}
        assert h.tier.engine.stats()["inflight_read_jobs"] == 2

        # The last claimant exits without committing: both jobs are cancelled.
        h.manager.on_request_finished(consumer)
        assert h.manager._prefetch_keys == set()
        assert h.manager._prefetch_entries == {}
        assert h.manager._prefetch_consumers == {}
        h.tier.engine.set_io_paused(False, False)
        _settle(h)
        c = _prefetch_counts(h)
        assert c[_PF.PREFETCH_CANCELLED_CHUNKS] == 4
        assert c[_PF.PREFETCH_UNUSED_CHUNKS] == 0
        assert c[_PF.PREFETCH_CONSUMED_CHUNKS] == 0
        assert h.manager._prefetch_job_keys == {}
        assert h.manager._prefetch_cancel_requested == set()
        assert h.manager._inflight_promotion_keys == set()
        stats = h.tier.engine.stats()
        assert stats["inflight_read_jobs"] == 0 and stats["pinned_slots"] == 0
        assert h.primary.get_num_free_chunks() == 8
        h.manager.on_request_finished(owner)
