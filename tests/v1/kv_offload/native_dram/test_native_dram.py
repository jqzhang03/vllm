# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the native C++ DRAM primary tier.

Covers the C++ ``NativeDramPool`` slot/quota/LRU/refcount state, operation-
sequence parity with the Python LRU primary manager, and a tiering end-to-end
flow through ``TieringOffloadingManager`` (cascade, eviction, promotion,
partial promotion failure, shared pins and deferred write release).
"""

import threading
import time
import uuid
from unittest.mock import MagicMock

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
from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

fs_io_C = pytest.importorskip("vllm.fs_io_C")
NativeDramPool = getattr(fs_io_C, "NativeDramPool", None)
if NativeDramPool is None:  # pragma: no cover - old extension without the pool
    pytest.skip(
        "vllm.fs_io_C was built without NativeDramPool; rebuild the fs_io_C extension",
        allow_module_level=True,
    )

from vllm.v1.kv_offload.native_dram import (  # noqa: E402
    NativeDramPrimaryTierManager,
)

# NativeDramPool.lookup_state() values.
MISS = 0
HIT = 1
WRITE_PENDING = 2
INVALIDATED = 3

_SCHEDULE_END = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)


def _key(n: int, group: int = 0) -> OffloadKey:
    return make_offload_key(n.to_bytes(4, "big"), group)


def _context(req_id: str, positions: dict[int, int]) -> ReqContext:
    return ReqContext(
        req_id=req_id,
        _offload_key_positions={_key(i): pos for i, pos in positions.items()},
    )


def _make_region(num_chunks: int, row_bytes: int = 16) -> MagicMock:
    region = MagicMock()
    region.num_chunks = num_chunks
    region.create_kv_memoryview.return_value = memoryview(
        np.zeros((num_chunks, row_bytes), dtype=np.int8)
    )
    return region


def _norm_store(out) -> tuple | None:
    if out is None:
        return None
    return (
        tuple(out.keys_to_store),
        tuple(int(c) for c in out.store_spec.chunk_ids),
        tuple(out.evicted_keys),
        tuple(out.keys_to_retry),
    )


def _norm_events(events) -> list[tuple]:
    return [
        (
            tuple(event.keys),
            event.removed,
            event.metadata_only,
            event.removal_expected,
            event.req_id,
            tuple(event.positions) if event.positions is not None else None,
        )
        for event in events
    ]


# ---------------------------------------------------------------------------
# NativeDramPool unit tests
# ---------------------------------------------------------------------------


def test_pool_quota_write_pending_and_failed_store_recycles_slot():
    pool = NativeDramPool(0, 2, 16)
    k0, k1, k2 = (_key(i) for i in range(3))

    assert pool.get_num_available_chunks() == 2
    assert pool.num_free() == 2
    assert pool.num_evictable() == 0

    out = pool.prepare_store([k0, k1])
    assert out["chunk_ids"] == [0, 1]
    assert out["evicted_keys"] == []
    # Write-pending is visible but not readable or evictable.
    assert pool.lookup_state(k0) == WRITE_PENDING
    assert pool.lookup_state(k0) == WRITE_PENDING
    assert pool.lookup(k0) is False
    assert pool.is_evictable(k0) is False
    assert pool.is_invalidated(k0) is False
    assert pool.num_write_pending() == 2
    assert pool.get_num_available_chunks() == 0
    assert pool.prepare_store([k2]) is None

    done = pool.complete_store([k0], True, now=10.0)
    assert done["stored_keys"] == [k0]
    assert pool.lookup_state(k0) == HIT
    assert pool.is_evictable(k0) is True
    assert pool.get_num_available_chunks() == 1

    failed = pool.complete_store([k1], False, now=11.0)
    assert failed["stored_keys"] == []
    assert failed["removed_keys"] == [k1]
    assert failed["removed"][0]["was_ready"] is False
    assert pool.lookup_state(k1) == MISS
    assert pool.get_num_available_chunks() == 2

    # The failed store's chunk came back through the LIFO free list.
    out = pool.prepare_store([k2])
    assert out["chunk_ids"] == [1]
    assert pool.complete_store([k2], True, now=12.0)["stored_keys"] == [k2]
    assert pool.stats()["evictions"] == 0


def test_pool_lru_order_uses_request_rank_position_and_finish():
    pool = NativeDramPool(0, 3, 16)
    k = [_key(i) for i in range(7)]

    out = pool.prepare_store([k[0], k[1], k[2]])
    assert out["chunk_ids"] == [0, 1, 2]
    pool.complete_store([k[0], k[1], k[2]], True, now=1.0)
    assert pool.get_num_available_chunks() == 3

    # No positions: plain insertion order is the LRU order.
    out = pool.prepare_store([k[3]])
    assert out["evicted_keys"] == [k[0]]
    assert out["chunk_ids"] == [0]
    pool.complete_store([k[3]], True, now=2.0)

    # A request-scoped access raises k1 above k2 and k3.
    pool.on_request_access([k[1]], "req", [8])
    out = pool.prepare_store([k[4]])
    assert out["evicted_keys"] == [k[2]]
    assert out["chunk_ids"] == [2]
    pool.complete_store([k[4]], True, now=3.0)

    out = pool.prepare_store([k[5]])
    assert out["evicted_keys"] == [k[3]]
    assert out["chunk_ids"] == [0]
    pool.complete_store([k[5]], True, now=4.0)
    assert pool.stats()["evictions"] == 3

    # Tail-to-head finalization: the last listed key ends up most recent.
    pool.on_request_finished("req", [k[4], k[1]])
    out = pool.prepare_store([k[6]])
    # k1 is the head (most recent), k5 was not covered so it stays oldest.
    assert out["evicted_keys"] == [k[5]]
    assert out["chunk_ids"] == [0]
    pool.complete_store([k[6]], True, now=5.0)

    # Positioned inserts order a request's chunk by token position: the tail
    # (largest position) is evicted before the head.
    pool2 = NativeDramPool(0, 2, 16)
    out = pool2.prepare_store([k[0], k[1]], "pos-req", [16, 32])
    pool2.complete_store([k[0], k[1]], True, now=1.0)
    pool2.on_request_finished("pos-req", [k[1], k[0]])
    out = pool2.prepare_store([k[2]])
    assert out["evicted_keys"] == [k[1]]
    assert out["chunk_ids"] == [1]


def test_pool_finalization_can_flip_an_access_rank():
    pool = NativeDramPool(0, 2, 16)
    k = [_key(i) for i in range(3)]
    pool.prepare_store([k[0], k[1]])
    pool.complete_store([k[0], k[1]], True, now=1.0)

    # Access makes k0 the most recent key.
    pool.on_request_access([k[0]], "req", [8])
    # Finishing the request says k1 is its head, so k1 becomes most recent.
    pool.on_request_finished("req", [k[0], k[1]])
    out = pool.prepare_store([k[2]])
    assert out["evicted_keys"] == [k[0]]
    assert out["chunk_ids"] == [0]


def test_pool_pin_protection_and_invalidation_waits_for_last_release():
    pool = NativeDramPool(0, 2, 16)
    k = [_key(i) for i in range(4)]
    out = pool.prepare_store([k[0], k[1]])
    assert out["chunk_ids"] == [0, 1]
    pool.complete_store([k[0], k[1]], True, now=1.0)

    # Two references on one slot: neither a pinned slot nor its peer can be
    # taken by the second pin; the slot only becomes evictable at ref_cnt 0.
    assert pool.prepare_load([k[0]]) == [0]
    assert pool.prepare_load([k[0]]) == [0]
    assert pool.is_evictable(k[0]) is False
    assert pool.get_num_available_chunks() == 1

    out = pool.prepare_store([k[2]])
    assert out["evicted_keys"] == [k[1]]
    assert out["chunk_ids"] == [1]
    pool.complete_store([k[2]], True, now=2.0)

    # Invalidation of a pinned chunk is deferred: lookups miss, but the slot
    # stays resident until its last reference is released.
    inv = pool.invalidate([k[0]])
    assert inv["removed_keys"] == []
    assert pool.is_invalidated(k[0]) is True
    assert pool.lookup_state(k[0]) == INVALIDATED
    assert pool.is_evictable(k[0]) is False
    assert pool.get_num_available_chunks() == 1

    first = pool.complete_load([k[0]])
    assert first["removed_keys"] == []
    assert pool.lookup_state(k[0]) == INVALIDATED
    assert pool.get_num_available_chunks() == 1

    last = pool.complete_load([k[0]])
    assert last["removed_keys"] == [k[0]]
    assert last["removed"][0]["was_ready"] is True
    assert pool.lookup_state(k[0]) == MISS
    assert pool.is_invalidated(k[0]) is False
    assert pool.get_num_available_chunks() == 2

    # The last release freed chunk 0, which the next store reuses.
    out = pool.prepare_store([k[3]])
    assert out["evicted_keys"] == []
    assert out["chunk_ids"] == [0]
    pool.complete_store([k[3]], True, now=3.0)

    # An unpinned ready chunk is removed immediately by invalidate().
    removed = pool.invalidate([k[3]])
    assert removed["removed_keys"] == [k[3]]
    assert pool.lookup_state(k[3]) == MISS
    assert pool.get_num_available_chunks() == 2

    # Write-pending invalidation is dropped when the store completes.
    pool.prepare_store([k[3]])
    assert pool.invalidate([k[3]])["removed_keys"] == []
    assert pool.lookup_state(k[3]) == INVALIDATED
    dropped = pool.complete_store([k[3]], True, now=4.0)
    assert dropped["stored_keys"] == []
    assert dropped["removed_keys"] == [k[3]]
    assert pool.lookup_state(k[3]) == MISS
    assert pool.get_num_available_chunks() == 2


def test_pool_deferred_write_release_holds_chunks_out_of_free_pool():
    pool = NativeDramPool(0, 2, 16)
    k = [_key(i) for i in range(5)]
    out = pool.prepare_store([k[0], k[1]])
    assert out["chunk_ids"] == [0, 1]
    pool.complete_store([k[0]], True, now=1.0)

    # k1's pending write is failed into the deferred-release holding area.
    deferred = pool.defer_write_release([k[1]])
    assert deferred == [1]
    assert pool.lookup_state(k[1]) == MISS
    assert pool.num_deferred_release() == 1
    assert pool.num_write_pending() == 1
    assert pool.get_num_available_chunks() == 1

    # k0 is evicted to admit k2; the deferred chunk 1 is not available yet
    # and neither is k2's write-pending chunk 0.
    out = pool.prepare_store([k[2]])
    assert out["evicted_keys"] == [k[0]]
    assert out["chunk_ids"] == [0]
    assert pool.prepare_store([k[3]]) is None

    with pytest.raises(RuntimeError):
        pool.reset()

    assert pool.release_deferred_write([1]) == 1
    assert pool.num_deferred_release() == 0
    assert pool.num_write_pending() == 1
    assert pool.get_num_available_chunks() == 1

    # Finish k2, then the released chunk 1 is the next reused slot.
    pool.complete_store([k[2]], True, now=2.0)
    assert pool.get_num_available_chunks() == 2
    out = pool.prepare_store([k[3]])
    assert out["evicted_keys"] == []
    assert out["chunk_ids"] == [1]
    # k2 is the only evictable chunk, so k4 replaces it on chunk 0.
    out = pool.prepare_store([k[4]])
    assert out["evicted_keys"] == [k[2]]
    assert out["chunk_ids"] == [0]

    with pytest.raises(ValueError):
        pool.release_deferred_write([1])
    with pytest.raises(ValueError):
        pool.defer_write_release([k[0]])

    # Reset clears even write-pending chunks; slot ids restart at 0.
    pool.reset()
    assert pool.get_num_available_chunks() == 2
    assert pool.num_resident() == 0
    assert pool.stats()["num_allocated"] == 0
    assert pool.stats()["next_rank"] == 0
    assert pool.lookup_state(k[3]) == MISS
    assert pool.prepare_store([k[0]])["chunk_ids"] == [0]


def test_pool_reset_shutdown_and_invalid_arguments():
    pool = NativeDramPool(0, 2, 16)
    k = [_key(i) for i in range(3)]

    with pytest.raises(ValueError):
        NativeDramPool(0, -1, 16)
    with pytest.raises(ValueError):
        NativeDramPool(0, 2, -1)

    pool.prepare_store([k[0]], "r", [16])
    with pytest.raises(ValueError):
        pool.prepare_store([k[0]], "r", [16])
    with pytest.raises(ValueError):
        pool.prepare_store([k[1], k[1]])
    with pytest.raises(ValueError):
        pool.prepare_load([k[1]])
    pool.complete_store([k[0]], True, now=1.0)
    with pytest.raises(ValueError):
        pool.complete_load([k[0]])
    with pytest.raises(ValueError):
        pool.complete_load([k[1]])

    pool.reset()
    assert pool.get_num_available_chunks() == 2
    assert pool.lookup_state(k[0]) == MISS
    assert pool.stats()["request_ranks"] == 0

    pool.shutdown()
    assert pool.closed is True
    pool.shutdown()
    assert pool.closed is True
    with pytest.raises(RuntimeError):
        pool.prepare_store([k[0]])
    with pytest.raises(RuntimeError):
        pool.reset()


# ---------------------------------------------------------------------------
# Parity with the Python LRU primary manager
# ---------------------------------------------------------------------------


def _parity_invalidate(manager, keys: list[OffloadKey]) -> None:
    """Drive invalidation in both managers (CPU exposes only the private hook)."""
    if isinstance(manager, NativeDramPrimaryTierManager):
        manager.invalidate(keys)
    else:
        manager._invalidate(keys)


def _run_parity_script(manager) -> list[tuple]:
    k = [_key(i) for i in range(12)]
    trace: list[tuple] = []

    def events() -> list[tuple]:
        return _norm_events(list(manager.take_events()))

    def snap(*keys: OffloadKey) -> tuple:
        return tuple(
            (
                manager.get_num_available_chunks(),
                manager.is_evictable(key),
                manager.is_invalidated(key),
            )
            for key in keys
        )

    def store(keys, ctx, *, drain=False):
        out = manager.prepare_store(
            keys, ctx, trigger=StoreTrigger.ON_COMPUTE, drain=drain
        )
        trace.append(("prepare_store", _norm_store(out)))
        trace.append(("events", events()))
        return out

    def complete(keys, ctx, success=True):
        removed = manager.complete_store(
            keys, ctx, trigger=StoreTrigger.ON_COMPUTE, success=success
        )
        trace.append(("complete_store", tuple(removed)))
        trace.append(("events", events()))

    ctx1 = _context("r1", {0: 16, 1: 32, 2: 48, 3: 64})
    trace.append(("new", manager.on_new_request(ctx1).policy.name))
    trace.append(("lookup", [manager.lookup(k[i], ctx1).name for i in (0, 1, 2, 3)]))
    store([k[0], k[1], k[2]], ctx1)
    trace.append(("avail", manager.get_num_available_chunks()))
    complete([k[0], k[1]], ctx1)
    trace.append(("lookup", [manager.lookup(k[i], ctx1).name for i in (0, 1, 2, 3)]))
    trace.append(("snap", snap(k[0], k[1], k[2])))
    spec = manager.prepare_load([k[0]], ctx1)
    trace.append(("prepare_load", tuple(int(c) for c in spec.chunk_ids)))
    trace.append(("snap", snap(k[0])))
    trace.append(("events", events()))
    store([k[3]], ctx1)
    trace.append(("avail", manager.get_num_available_chunks()))
    complete([k[2]], ctx1, success=False)
    complete([k[3]], ctx1, success=True)
    trace.append(("lookup", [manager.lookup(k[i], ctx1).name for i in (0, 1, 2, 3)]))
    manager.on_request_finished(ctx1)
    trace.append(("avail", manager.get_num_available_chunks()))

    # r2 evicts k3 and k1 while k0 is still pinned; partial failure leaves k2.
    ctx2 = _context("r2", {4: 16, 5: 32, 6: 48})
    trace.append(("new", manager.on_new_request(ctx2).policy.name))
    trace.append(("lookup", [manager.lookup(k[i], ctx2).name for i in (4, 5, 6)]))
    store([k[4], k[5], k[6]], ctx2)
    trace.append(("snap", snap(k[0], k[1], k[2], k[3], k[4])))
    complete([k[4], k[5], k[6]], ctx2)
    trace.append(("lookup", [manager.lookup(k[i], ctx2).name for i in (0, 1, 3, 4)]))
    spec = manager.prepare_load([k[0], k[4]], ctx2)
    trace.append(("prepare_load", tuple(int(c) for c in spec.chunk_ids)))
    trace.append(("snap", snap(k[0], k[4])))
    manager.complete_load([k[0], k[4]], ctx2)
    trace.append(("events", events()))
    trace.append(("snap", snap(k[0], k[4])))

    # Invalidation: k4 (unpinned) leaves now, k0 waits for its last reference.
    _parity_invalidate(manager, [k[0], k[4]])
    trace.append(("events", events()))
    trace.append(("lookup", [manager.lookup(k[i], ctx2).name for i in (0, 4)]))
    trace.append(("snap", snap(k[0], k[4])))
    manager.complete_load([k[0]], ctx2)
    trace.append(("events", events()))
    trace.append(("lookup", [manager.lookup(k[i], ctx2).name for i in (0, 4)]))
    trace.append(("snap", snap(k[0], k[4])))
    manager.on_request_finished(ctx2)

    # r3 offers five keys into four storable slots: the tail is retried.
    ctx3 = _context("r3", {7: 16, 8: 32, 9: 48, 10: 64, 11: 80})
    trace.append(("new", manager.on_new_request(ctx3).policy.name))
    trace.append(("lookup", [manager.lookup(k[i], ctx3).name for i in range(7, 12)]))
    out = store([k[i] for i in range(7, 12)], ctx3)
    trace.append(("retry", tuple(out.keys_to_retry) if out is not None else None))
    trace.append(("avail", manager.get_num_available_chunks()))
    complete([k[7], k[8]], ctx3, success=False)
    complete([k[9], k[10]], ctx3, success=True)
    trace.append(("lookup", [manager.lookup(k[i], ctx3).name for i in range(7, 12)]))
    trace.append(("snap", snap(k[7], k[9], k[10], k[11])))
    manager.on_request_finished(ctx3)

    manager.reset_cache()
    trace.append(("avail-after-reset", manager.get_num_available_chunks()))
    trace.append(("lookup-after-reset", manager.lookup(k[0], ctx3).name))

    # Tiering aliases: prepare_write/complete_write/prepare_read/complete_read
    # and the deferred-release pair.
    ctx5 = _context("r5", {0: 16, 1: 32, 2: 48, 3: 64})
    trace.append(("new", manager.on_new_request(ctx5).policy.name))
    out = manager.prepare_write([k[0], k[1]], ctx5)
    trace.append(("prepare_write", _norm_store(out)))
    trace.append(("events", events()))
    trace.append(("complete_write", manager.complete_write([k[0]], ctx5, True)))
    trace.append(("events", events()))
    trace.append(("complete_write", manager.complete_write([k[1]], ctx5, False)))
    trace.append(("events", events()))
    spec = manager.prepare_read([k[0]], ctx5)
    trace.append(("prepare_read", tuple(int(c) for c in spec.chunk_ids)))
    trace.append(("snap", snap(k[0])))
    manager.complete_read([k[0]], ctx5)
    trace.append(("events", events()))
    trace.append(("snap", snap(k[0])))

    out = manager.prepare_store([k[2], k[3]], ctx5, trigger=StoreTrigger.ON_COMPUTE)
    trace.append(("prepare_store", _norm_store(out)))
    trace.append(("events", events()))
    deferred_ids = manager.defer_write_release([k[2]])
    trace.append(("defer_write_release", tuple(deferred_ids)))
    trace.append(
        ("deferred_count", getattr(manager, "num_deferred_release_chunks", None))
    )
    trace.append(("events", events()))
    trace.append(("lookup", [manager.lookup(k[2], ctx5).name]))
    trace.append(("snap", snap(k[2], k[3])))
    out = store([k[4]], ctx5)
    trace.append(("avail", manager.get_num_available_chunks()))
    manager.release_deferred_write(deferred_ids)
    out = store([k[5]], ctx5)
    complete([k[3], k[4], k[5]], ctx5, success=True)
    trace.append(("snap", snap(k[3], k[4], k[5])))
    manager.on_request_finished(ctx5)

    manager.reset_cache()
    trace.append(("avail-after-reset", manager.get_num_available_chunks()))
    ctx7 = _context("r7", {0: 16})
    trace.append(("new", manager.on_new_request(ctx7).policy.name))
    out = store([k[0]], ctx7)
    trace.append(("avail", manager.get_num_available_chunks()))
    complete([k[0]], ctx7, success=True)
    trace.append(("lookup", [manager.lookup(k[0], ctx7).name]))
    manager.on_request_finished(ctx7)
    return trace


def _comparable_stats(manager) -> dict[str, int | float]:
    stats = manager.get_stats()
    assert stats is not None
    reduced = stats.reduce()
    # Histogram sums are wall-clock sample sums; their counts are deterministic.
    return {key: value for key, value in reduced.items() if not key.endswith("_sum")}


def test_operation_sequence_parity_with_cpu_lru_manager():
    cpu = CPUPrimaryTierOffloadingManager(
        num_chunks=4,
        mmap_region=_make_region(4),
        cache_policy="lru",
        enable_events=True,
        store_threshold=0,
    )
    native = NativeDramPrimaryTierManager(
        num_chunks=4,
        mmap_region=_make_region(4),
        cache_policy="lru",
        enable_events=True,
        store_threshold=0,
    )
    try:
        cpu_trace = _run_parity_script(cpu)
        native_trace = _run_parity_script(native)
        assert native_trace == cpu_trace
        native_stats = _comparable_stats(native)
        cpu_stats = _comparable_stats(cpu)
        assert native_stats == cpu_stats
    finally:
        native.shutdown()
        cpu.shutdown()


def test_manager_invalidation_parity_and_shared_pins():
    """NativeDramPrimaryTierManager matches CPU invalidation for shared pins."""
    cpu = CPUPrimaryTierOffloadingManager(
        num_chunks=2, mmap_region=_make_region(2), enable_events=True
    )
    native = NativeDramPrimaryTierManager(
        num_chunks=2, mmap_region=_make_region(2), enable_events=True
    )
    k = [_key(i) for i in range(3)]
    ctx = _context("req", {0: 16, 1: 32, 2: 48})
    try:
        for manager in (cpu, native):
            manager.on_new_request(ctx)
            out = manager.prepare_store(
                [k[0], k[1]], ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            assert out is not None and list(out.store_spec.chunk_ids) == [0, 1]
            manager.complete_store([k[0], k[1]], ctx, trigger=StoreTrigger.ON_COMPUTE)
            manager.prepare_load([k[0]], ctx)
            manager.prepare_read([k[0]], ctx)
        cpu._invalidate([k[0], k[1]])
        native.invalidate([k[0], k[1]])
        for manager in (cpu, native):
            assert manager.lookup(k[0], ctx) is LookupResult.MISS
            assert manager.lookup(k[1], ctx) is LookupResult.MISS
            assert manager.is_invalidated(k[0]) is True
            assert manager.is_invalidated(k[1]) is False
            assert manager.is_evictable(k[1]) is None
            manager.complete_load([k[0]], ctx)
            assert manager.is_invalidated(k[0]) is True
            manager.complete_load([k[0]], ctx)
            assert manager.lookup(k[0], ctx) is LookupResult.MISS
            assert manager.is_invalidated(k[0]) is False
            assert manager.get_num_available_chunks() == 2
            removed = manager.complete_store(
                [k[2]], ctx, trigger=StoreTrigger.ON_COMPUTE, success=False
            )
            assert removed == []
    finally:
        native.shutdown()
        cpu.shutdown()


# ---------------------------------------------------------------------------
# Tiering end-to-end with the native primary tier
# ---------------------------------------------------------------------------


class _ControllableTier(ExampleSecondaryTierManager):
    """Example secondary tier whose next promotion can fail (partially)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fail_next_load = False
        self.fail_next_load_ok_prefix = 0
        self.promotion_batches: list[list[OffloadKey]] = []

    def submit_load(self, job_metadata: TransferJob) -> None:
        self.promotion_batches.append(list(job_metadata.requested_keys))
        if not self.fail_next_load:
            super().submit_load(job_metadata)
            return
        self.fail_next_load = False
        if not job_metadata.materialize():
            self.completed_jobs.append(
                JobResult(job_id=job_metadata.job_id, success=True)
            )
            return
        keys = list(job_metadata.keys)
        ok = keys[: self.fail_next_load_ok_prefix]
        self.completed_jobs.append(
            JobResult(
                job_id=job_metadata.job_id,
                success=len(ok) == len(keys),
                successful_keys=ok if len(ok) < len(keys) else None,
            )
        )


def _make_native_tiering_manager(num_chunks: int = 4):
    region = _make_region(num_chunks)
    primary = NativeDramPrimaryTierManager(
        num_chunks=num_chunks,
        mmap_region=region,
        enable_events=True,
        store_threshold=0,
    )
    lock = threading.Lock()
    parent_ctx = ParentContext(lock=lock, kv_view=primary.get_kv_memoryview())
    tier = _ControllableTier(MagicMock(), parent_ctx, "example")
    manager = TieringOffloadingManager(
        lock=lock,
        primary_tier=primary,
        secondary_tiers=[tier],
        tier_poll_interval_s=0,
    )
    return manager, primary, tier, region


def test_tiering_native_primary_cascade_eviction_and_partial_promotion_failure():
    manager, primary, tier, region = _make_native_tiering_manager(4)
    k = [_key(i) for i in range(8)]
    try:
        with manager.lock:
            # Stage 1: store + cascade pin and GPU load pin share one slot;
            # the slot frees only after the last reference is released.
            ctx_a = _context("req-a", {0: 16})
            manager.on_new_request(ctx_a)
            out = manager.prepare_store([k[0]], ctx_a, trigger=StoreTrigger.ON_COMPUTE)
            assert out is not None
            assert out.keys_to_store == [k[0]]
            assert list(out.store_spec.chunk_ids) == [0]
            manager.complete_store([k[0]], ctx_a, trigger=StoreTrigger.ON_COMPUTE)
            assert primary.lookup(k[0], ctx_a) is LookupResult.HIT
            # The cascade to the secondary tier pins the slot for reading.
            assert primary.is_evictable(k[0]) is False
            assert primary.get_num_available_chunks() == 3

            load_spec = manager.prepare_load([k[0]], ctx_a)
            assert list(load_spec.chunk_ids) == [0]
            assert primary.is_evictable(k[0]) is False
            manager.complete_load([k[0]], ctx_a)
            # Cascade read pin still holds the slot after the load pin is gone.
            assert primary.is_evictable(k[0]) is False
            assert primary.get_num_available_chunks() == 3
            # The first end-of-step call resets the per-step poll gate; the
            # next one processes the completed cascade job.
            manager.on_schedule_end(_SCHEDULE_END)
            manager.on_schedule_end(_SCHEDULE_END)
            assert primary.is_evictable(k[0]) is True
            assert primary.get_num_available_chunks() == 4
            assert tier.lookup(k[0], ctx_a) is LookupResult.HIT
            manager.on_request_finished(ctx_a)

            # Stage 2: fill the primary tier; LRU evicts k0 to the secondary.
            ctx_b = _context("req-b", {1: 16, 2: 32, 3: 48, 4: 64})
            manager.on_new_request(ctx_b)
            out = manager.prepare_store(
                [k[1], k[2], k[3], k[4]],
                ctx_b,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            assert out is not None
            assert out.keys_to_store == [k[1], k[2], k[3], k[4]]
            assert out.evicted_keys == [k[0]]
            assert list(out.store_spec.chunk_ids) == [1, 2, 3, 0]
            manager.complete_store(
                [k[1], k[2], k[3], k[4]],
                ctx_b,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            manager.on_schedule_end(_SCHEDULE_END)
            manager.on_schedule_end(_SCHEDULE_END)
            assert primary.lookup(k[0], ctx_b) is LookupResult.MISS
            assert tier.lookup(k[0], ctx_b) is LookupResult.HIT
            assert primary.get_num_available_chunks() == 4
            manager.on_request_finished(ctx_b)

            # Stage 3: promote k0 back and load it from DRAM.
            ctx_c = _context("req-c", {0: 16})
            manager.on_new_request(ctx_c)
            assert manager.lookup(k[0], ctx_c) is LookupResult.HIT_PENDING
            manager.on_schedule_end(_SCHEDULE_END)  # flush promotion
            manager.on_schedule_end(_SCHEDULE_END)  # process completion
            assert manager.lookup(k[0], ctx_c) is LookupResult.HIT
            assert primary.lookup(k[0], ctx_c) is LookupResult.HIT
            mapping = manager.commit_hits([k[0]], ctx_c)
            assert mapping is not None and k[0] in mapping
            assert primary.is_evictable(k[0]) is False  # plan pin
            load_spec = manager.prepare_load([k[0]], ctx_c)
            # The promoted key reused the slot that k4 (LRU) released.
            assert list(load_spec.chunk_ids) == [0]
            assert primary.is_evictable(k[0]) is False  # load pin
            manager.complete_load([k[0]], ctx_c)
            assert primary.is_evictable(k[0]) is True
            manager.on_request_finished(ctx_c)

            # Stage 4: evict k3 and k2 (the LRU tail after k4 left), then
            # promote both; the promotion succeeds for k3 and fails for k2.
            ctx_d = _context("req-d", {5: 16, 6: 32})
            manager.on_new_request(ctx_d)
            out = manager.prepare_store(
                [k[5], k[6]], ctx_d, trigger=StoreTrigger.ON_COMPUTE
            )
            assert out is not None and out.keys_to_store == [k[5], k[6]]
            assert out.evicted_keys == [k[3], k[2]]
            assert list(out.store_spec.chunk_ids) == [2, 3]
            manager.complete_store([k[5], k[6]], ctx_d, trigger=StoreTrigger.ON_COMPUTE)
            manager.on_schedule_end(_SCHEDULE_END)
            manager.on_schedule_end(_SCHEDULE_END)
            assert primary.lookup(k[3], ctx_d) is LookupResult.MISS
            assert primary.lookup(k[2], ctx_d) is LookupResult.MISS
            assert tier.lookup(k[3], ctx_d) is LookupResult.HIT
            assert tier.lookup(k[2], ctx_d) is LookupResult.HIT
            manager.on_request_finished(ctx_d)

            ctx_e = _context("req-e", {3: 16, 2: 32})
            manager.on_new_request(ctx_e)
            assert manager.lookup(k[3], ctx_e) is LookupResult.HIT_PENDING
            assert manager.lookup(k[2], ctx_e) is LookupResult.HIT_PENDING
            tier.fail_next_load = True
            tier.fail_next_load_ok_prefix = 1
            manager.on_schedule_end(_SCHEDULE_END)  # flush one batched promotion
            assert tier.promotion_batches[-1] == [k[3], k[2]]
            manager.on_schedule_end(_SCHEDULE_END)  # process partial failure
            assert primary.lookup(k[3], ctx_e) is LookupResult.HIT
            assert primary.lookup(k[2], ctx_e) is LookupResult.MISS
            assert tier.lookup(k[2], ctx_e) is LookupResult.HIT
            # k2 was never made resident: the pair cannot be committed.
            assert manager.commit_hits([k[3], k[2]], ctx_e) is None

            # The failed key is still offered by the tier: promote it again.
            assert manager.lookup(k[2], ctx_e) is LookupResult.HIT_PENDING
            manager.on_schedule_end(_SCHEDULE_END)
            manager.on_schedule_end(_SCHEDULE_END)
            assert manager.lookup(k[2], ctx_e) is LookupResult.HIT
            mapping = manager.commit_hits([k[3], k[2]], ctx_e)
            assert mapping is not None and set(mapping) == {k[3], k[2]}
            load_spec = manager.prepare_load([k[3], k[2]], ctx_e)
            assert list(load_spec.chunk_ids) == [0, 1]
            manager.complete_load([k[3], k[2]], ctx_e)
            assert primary.is_evictable(k[3]) is True
            assert primary.is_evictable(k[2]) is True
            manager.on_request_finished(ctx_e)

            assert primary.get_num_available_chunks() == 4
            stats = manager.get_stats()
            assert stats is not None
            reduced = stats.reduce()
            assert reduced[CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC] == 0.0
            assert reduced[CPUOffloadingMetrics.CPU_CACHE_WRITE_USAGE_PERC] == 0.0
            assert reduced[CPUOffloadingMetrics.CPU_CACHE_READ_USAGE_PERC] == 0.0
            assert reduced[CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC] == 1.0
            assert any(
                key.startswith(CPUOffloadingMetrics.CPU_CHUNK_EVICTIONS)
                for key in reduced
            )
    finally:
        manager.shutdown()

    region.cleanup.assert_called()
    with pytest.raises(ValueError):
        _ = primary.get_kv_memoryview().nbytes


def test_tiering_spec_native_backend_wiring_and_cleanup():
    key = _key(0)
    spec = TieringOffloadingSpec(
        make_offloading_config(
            engine_id=f"native-dram-{uuid.uuid4().hex}",
            cpu_bytes_to_use=16384,
            extra_config={
                "primary_backend": "native",
                "secondary_tiers": [{"type": "example", "custom_param": 7}],
            },
        )
    )
    assert spec.num_chunks == 4
    manager = spec.get_manager()
    try:
        assert isinstance(manager, TieringOffloadingManager)
        assert isinstance(manager.primary_tier, NativeDramPrimaryTierManager)
        assert manager.primary_tier._num_chunks == 4
        assert len(manager.secondary_tiers) == 1
        assert manager.primary_tier.get_kv_memoryview().strides[0] == (
            spec.kv_bytes_per_chunk
        )
        ctx = ReqContext(req_id="spec-req", _offload_key_positions={key: 16})
        with manager.lock:
            manager.on_new_request(ctx)
            out = manager.prepare_store([key], ctx, trigger=StoreTrigger.ON_COMPUTE)
            assert out is not None
            assert list(out.store_spec.chunk_ids) == [0]
            manager.complete_store([key], ctx, trigger=StoreTrigger.ON_COMPUTE)
            manager.on_schedule_end(_SCHEDULE_END)
            assert manager.lookup(key, ctx) is LookupResult.HIT
            assert manager.secondary_tiers[0].lookup(key, ctx) is LookupResult.HIT
        assert len(manager.config_info()) == 2
    finally:
        manager.shutdown()
    assert spec._scheduler_mmap is not None
    assert spec._scheduler_mmap.mmap_obj is None


def test_tiering_native_primary_with_native_ssd_roundtrips_bytes(tmp_path):
    """Native primary + native_ssd secondary: evict k0, promote it, check bytes."""
    row_bytes = 4096
    num_chunks = 4
    spec = TieringOffloadingSpec(
        make_offloading_config(
            engine_id=f"native-dram-ssd-{uuid.uuid4().hex}",
            cpu_bytes_to_use=num_chunks * row_bytes,
            extra_config={
                "primary_backend": "native",
                "secondary_tiers": [
                    {
                        "type": "native_ssd",
                        "root_dir": str(tmp_path),
                        # The SSD tier is larger than DRAM so k0 survives
                        # on SSD after the primary evicts it.
                        "ssd_bytes_to_use": 8 * row_bytes,
                        "n_read_threads": 1,
                        "n_write_threads": 1,
                        "use_o_direct": False,
                    }
                ],
            },
        )
    )
    manager = spec.get_manager()
    primary = manager.primary_tier
    tier = manager.secondary_tiers[0]
    assert isinstance(primary, NativeDramPrimaryTierManager)
    assert tier.tier_type == "native_ssd"
    view = np.asarray(primary.get_kv_memoryview())
    k = [_key(i) for i in range(5)]

    def wait_for(predicate, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            manager.on_schedule_end(_SCHEDULE_END)
            if predicate():
                return True
            time.sleep(0.001)
        return predicate()

    try:
        with manager.lock:
            # Store k0, write a recognizable pattern into its DRAM row and
            # let the cascade copy it to the SSD slot.
            ctx_a = _context("ssd-a", {0: 16})
            manager.on_new_request(ctx_a)
            out = manager.prepare_store([k[0]], ctx_a, trigger=StoreTrigger.ON_COMPUTE)
            assert out is not None
            assert list(out.store_spec.chunk_ids) == [0]
            view[0] = 0x5A
            manager.complete_store([k[0]], ctx_a, trigger=StoreTrigger.ON_COMPUTE)
            assert wait_for(lambda: tier.lookup(k[0], ctx_a) is LookupResult.HIT)
            assert wait_for(lambda: primary.is_evictable(k[0]) is True)
            manager.on_request_finished(ctx_a)

            # Fill primary with k1..k4; LRU evicts k0 while it stays on SSD.
            ctx_b = _context("ssd-b", {1: 16, 2: 32, 3: 48, 4: 64})
            manager.on_new_request(ctx_b)
            out = manager.prepare_store(
                [k[1], k[2], k[3], k[4]],
                ctx_b,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            assert out is not None
            assert out.evicted_keys == [k[0]]
            assert list(out.store_spec.chunk_ids) == [1, 2, 3, 0]
            for idx, chunk_id in enumerate(out.store_spec.chunk_ids, start=1):
                view[int(chunk_id)] = 0x60 + idx
            manager.complete_store(
                [k[1], k[2], k[3], k[4]],
                ctx_b,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            assert wait_for(
                lambda: all(
                    primary.is_evictable(k[i]) is True
                    and tier.lookup(k[i], ctx_b) is LookupResult.HIT
                    for i in (1, 2, 3, 4)
                )
            )
            assert primary.lookup(k[0], ctx_b) is LookupResult.MISS
            assert tier.lookup(k[0], ctx_b) is LookupResult.HIT
            manager.on_request_finished(ctx_b)

            # Promote k0 from SSD; the bytes read back into the DRAM row must
            # be the pattern the cascade wrote.
            ctx_c = _context("ssd-c", {0: 16})
            manager.on_new_request(ctx_c)
            assert manager.lookup(k[0], ctx_c) is LookupResult.HIT_PENDING
            assert wait_for(lambda: manager.lookup(k[0], ctx_c) is LookupResult.HIT)
            assert primary.lookup(k[0], ctx_c) is LookupResult.HIT
            load_spec = manager.prepare_load([k[0]], ctx_c)
            chunk = int(load_spec.chunk_ids[0])
            assert bytes(view[chunk]) == bytes([0x5A]) * row_bytes
            manager.complete_load([k[0]], ctx_c)
            manager.on_request_finished(ctx_c)

            stats = manager.get_stats()
            assert stats is not None
            reduced = stats.reduce()
            assert reduced[CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC] == 1.0
            assert any(
                key.startswith("vllm:kv_offload_native_ssd_write_bytes")
                for key in reduced
            )
    finally:
        manager.shutdown()
        # Drop the test's numpy view and the native_ssd tier's flat byte view;
        # both export the primary mapping, so the mmap cannot close before
        # they are gone (cleanup otherwise retains the mapping and warns).
        view = None
        tier._region_view.release()
        spec._scheduler_mmap.cleanup()
    assert spec._scheduler_mmap is not None
    assert spec._scheduler_mmap.mmap_obj is None


def test_tiering_spec_default_backend_stays_python():
    spec = TieringOffloadingSpec(
        make_offloading_config(
            engine_id=f"default-dram-{uuid.uuid4().hex}",
            cpu_bytes_to_use=16384,
            extra_config={"secondary_tiers": [{"type": "example"}]},
        )
    )
    manager = spec.get_manager()
    try:
        assert isinstance(manager.primary_tier, CPUPrimaryTierOffloadingManager)
        assert not isinstance(manager.primary_tier, NativeDramPrimaryTierManager)
    finally:
        manager.shutdown()
    assert spec._scheduler_mmap is not None
    assert spec._scheduler_mmap.mmap_obj is None


@pytest.mark.parametrize(
    ("extra_config", "match"),
    [
        ({"primary_backend": "bogus"}, "primary_backend"),
        (
            {"primary_backend": "native", "eviction_policy": "arc"},
            "eviction_policy",
        ),
        (
            {
                "primary_backend": "native",
                "cache_policy_module_path": "my_policy.module",
            },
            "cache_policy_module_path",
        ),
        ({"primary_backend": "native", "store_threshold": 2}, "store_threshold"),
    ],
)
def test_tiering_spec_rejects_unsupported_native_options(extra_config, match):
    with pytest.raises(ValueError, match=match):
        TieringOffloadingSpec(
            make_offloading_config(
                engine_id=f"bad-native-{uuid.uuid4().hex}",
                cpu_bytes_to_use=16384,
                extra_config=extra_config,
            )
        )


def test_native_manager_rejects_unsupported_constructor_options():
    with pytest.raises(ValueError, match="eviction_policy"):
        NativeDramPrimaryTierManager(
            num_chunks=2, mmap_region=_make_region(2), cache_policy="arc"
        )
    with pytest.raises(ValueError, match="cache_policy_module_path"):
        NativeDramPrimaryTierManager(
            num_chunks=2,
            mmap_region=_make_region(2),
            cache_policy_module_path="my_policy.module",
        )
    with pytest.raises(ValueError, match="store_threshold"):
        NativeDramPrimaryTierManager(
            num_chunks=2, mmap_region=_make_region(2), store_threshold=2
        )
