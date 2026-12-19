# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DRAM pressure-triggered SSD demotion (``ssd_write_policy``).

``on_eviction`` must not write to SSD while DRAM has free slots.  When a store
runs out of slots, the C++ pool retains LRU victims atomically and the tiering
manager demotes them asynchronously while holding their references.  These
tests pin down the config gate, the C++ reservation API, LRU order, the
published-copy dedupe rule, the in-flight cap and retries, reload priority,
write failures, queue rejections, back-pressure drops, reset, and the new
metrics.
"""

from __future__ import annotations

import errno
import resource
import signal
import sys
import threading
import time
import uuid
from collections.abc import Callable, Collection
from contextlib import contextmanager, suppress
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.v1.kv_offload.conftest import make_offloading_config
from tests.v1.kv_offload.tiering.test_fs_tier import make_job
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadingCounterMetadata,
    OffloadingGaugeMetadata,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics
from vllm.v1.kv_offload.native_dram.manager import NativeDramPrimaryTierManager
from vllm.v1.kv_offload.tiering.base import (
    ParentContext,
    StoreOutcome,
    TieringOffloadingMetrics,
)
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.native_ssd.manager import (
    NativeSsdMetrics,
    NativeSsdTierManager,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

fs_io_C = pytest.importorskip("vllm.fs_io_C")
NativeDramPool = getattr(fs_io_C, "NativeDramPool", None)
if NativeDramPool is None:  # pragma: no cover - old extension without the pool
    pytest.skip(
        "vllm.fs_io_C was built without NativeDramPool; rebuild the fs_io_C extension",
        allow_module_level=True,
    )
NativeKVEngine = getattr(fs_io_C, "NativeKVEngine", None)

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or NativeKVEngine is None,
    reason="the native SSD slot file and RLIMIT_FSIZE tests require Linux",
)

_ROW_BYTES = 4096
_DEMOTION_SUBMITTED = TieringOffloadingMetrics.DEMOTION_SUBMITTED
_DEMOTION_COMPLETED = TieringOffloadingMetrics.DEMOTION_COMPLETED
_DEMOTION_FAILED = TieringOffloadingMetrics.DEMOTION_FAILED
_DEMOTION_DROPPED = TieringOffloadingMetrics.DEMOTION_DROPPED
_DEMOTION_RECLAIMED = TieringOffloadingMetrics.DEMOTION_RECLAIMED
_DEMOTION_WRITE_BYTES = TieringOffloadingMetrics.DEMOTION_WRITE_BYTES
_DEMOTION_RESERVED_SLOTS = TieringOffloadingMetrics.DEMOTION_RESERVED_SLOTS
_SSD_LABEL = "('1:native_ssd',)"
_SCHEDULE_END = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)


def _key(n: int) -> OffloadKey:
    return make_offload_key(n.to_bytes(4, "big"), 0)


def _ctx(req_id: str, positions: dict[int, int] | None = None) -> ReqContext:
    return ReqContext(
        req_id=req_id,
        _offload_key_positions={_key(i): p for i, p in (positions or {}).items()},
    )


def _demotion_metric(reduced: dict[str, float], name: str) -> float:
    return reduced.get(f"{name}:{_SSD_LABEL}", 0)


def _reduced(manager: TieringOffloadingManager) -> dict[str, float]:
    stats = manager.get_stats()
    assert stats is not None
    return stats.reduce()


@contextmanager
def _file_size_limit(limit: int):
    """Lower RLIMIT_FSIZE for this process and ignore the SIGXFSZ signal."""
    old_soft, old_hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    old_handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    if old_hard != resource.RLIM_INFINITY:
        limit = min(limit, int(old_hard))
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, old_hard))
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (old_soft, old_hard))
        signal.signal(signal.SIGXFSZ, old_handler)


def _make_spec(
    tmp_path,
    *,
    num_chunks: int = 4,
    ssd_slots: int = 4,
    policy: str = "on_eviction",
    **tier_kwargs,
) -> TieringOffloadingSpec:
    tier_config = {
        "type": "native_ssd",
        "root_dir": str(tmp_path),
        "ssd_bytes_to_use": ssd_slots * _ROW_BYTES,
        "n_read_threads": 1,
        "n_write_threads": 1,
        "use_o_direct": False,
        **tier_kwargs,
    }
    return TieringOffloadingSpec(
        make_offloading_config(
            engine_id=f"evict-{uuid.uuid4().hex}",
            cpu_bytes_to_use=num_chunks * _ROW_BYTES,
            worker_kv_bytes_per_block=_ROW_BYTES,
            extra_config={
                "primary_backend": "native",
                "ssd_write_policy": policy,
                "secondary_tiers": [tier_config],
            },
        )
    )


class _Harness:
    """A native DRAM primary + one native_ssd tier built by TieringOffloadingSpec."""

    def __init__(self, tmp_path, **spec_kwargs):
        self.spec = _make_spec(tmp_path, **spec_kwargs)
        self.manager = self.spec.get_manager()
        self.primary = self.manager.primary_tier
        self.tier = self.manager.secondary_tiers[0]
        self.view = np.asarray(self.primary.get_kv_memoryview())
        self.rows = self.view.view(np.uint8)

    def close(self) -> None:
        # Never let teardown block on a test's paused writes: shutdown() drains
        # the engine, and a failed assertion may leave the pause still set.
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
    harness = _Harness(tmp_path, **spec_kwargs)
    try:
        yield harness
    finally:
        harness.close()


def _wait_until(
    manager: TieringOffloadingManager,
    predicate: Callable[[], bool],
    timeout: float = 10.0,
) -> None:
    deadline = time.monotonic() + timeout
    while True:
        manager.on_schedule_end(_SCHEDULE_END)
        if predicate():
            return
        assert time.monotonic() < deadline, "timed out waiting for offload state"
        time.sleep(0.001)


def _wait_idle(manager: TieringOffloadingManager) -> None:
    _wait_until(manager, lambda: not manager.has_pending_work())


def _fill(
    manager: TieringOffloadingManager,
    keys: Collection[OffloadKey],
    ctx: ReqContext,
) -> list[int]:
    out = manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert out is not None
    assert list(out.keys_to_store) == list(keys)
    assert not out.evicted_keys and not out.keys_to_retry
    manager.complete_store(
        list(out.keys_to_store), ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    return [int(chunk_id) for chunk_id in out.store_spec.chunk_ids]


def _make_native_primary(num_chunks: int) -> NativeDramPrimaryTierManager:
    region = MagicMock()
    region.num_chunks = num_chunks
    region.create_kv_memoryview.return_value = memoryview(
        np.zeros((num_chunks, 16), dtype=np.int8)
    )
    return NativeDramPrimaryTierManager(
        num_chunks=num_chunks,
        mmap_region=region,
        enable_events=True,
        store_threshold=0,
    )


# ---------------------------------------------------------------------------
# C++ pool and primary-tier reservation API
# ---------------------------------------------------------------------------


def test_pool_reserves_lru_victims_and_releases_them():
    pool = NativeDramPool(0, 4, 16)
    k = [_key(i) for i in range(8)]
    assert pool.prepare_store([k[0], k[1], k[2], k[3]])["chunk_ids"] == [0, 1, 2, 3]
    pool.complete_store([k[0], k[1], k[2], k[3]], True, now=1.0)
    assert pool.get_num_available_chunks() == 4

    # Protected keys are skipped and the rest come oldest-first in LRU order.
    victims = pool.reserve_evictions(4, [k[0]])
    assert [v["key"] for v in victims] == [k[1], k[2], k[3]]
    assert [v["chunk_id"] for v in victims] == [1, 2, 3]
    assert pool.num_reserved_evictions() == 3
    assert pool.get_num_available_chunks() == 1
    assert pool.num_free() == 0 and pool.num_evictable() == 1
    assert pool.lookup_state(k[1]) == 0
    assert pool.is_evictable(k[1]) is None

    # A reserved slot can be neither allocated nor evicted over.
    assert pool.prepare_store([k[4]], allow_eviction=False) is None
    eager = pool.prepare_store([k[4]])
    assert eager["evicted_keys"] == [k[0]] and eager["chunk_ids"] == [0]

    # Invalid releases fail without releasing anything.
    with pytest.raises(ValueError):
        pool.commit_evictions([99])
    with pytest.raises(ValueError):
        pool.drop_evictions([1, 1])
    assert pool.num_reserved_evictions() == 3

    assert pool.commit_evictions([1]) == 1
    assert pool.drop_evictions([2, 3]) == 2
    assert pool.num_reserved_evictions() == 0
    # Free slots are usable without eviction again.
    free_fit = pool.prepare_store([k[5]], allow_eviction=False)
    assert free_fit is not None and free_fit["evicted_keys"] == []
    stats = pool.stats()
    assert stats["evictions"] == 4
    assert stats["eviction_commits"] == 1
    assert stats["eviction_drops"] == 2
    assert stats["reserved_eviction_chunks"] == 0

    # reset() refuses while a victim is reserved; drop releases it.
    pool.complete_store([k[4]], True, now=2.0)
    victim = pool.reserve_evictions(1)
    assert [v["key"] for v in victim] == [k[4]]
    with pytest.raises(RuntimeError, match="reserved evictions"):
        pool.reset()
    assert pool.drop_evictions([victim[0]["chunk_id"]]) == 1
    pool.reset()
    assert pool.get_num_available_chunks() == 4
    assert pool.prepare_store([k[6]], allow_eviction=False)["chunk_ids"] == [0]

    with pytest.raises(ValueError):
        pool.commit_evictions([0])


def test_primary_reserve_protects_offer_and_drain_prefix():
    primary = _make_native_primary(4)
    k = [_key(i) for i in range(8)]
    ctx_a = _ctx("req-a")
    primary.on_new_request(ctx_a)
    assert (
        primary.prepare_store(
            [k[0], k[1], k[2], k[3]], ctx_a, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    primary.complete_store(
        [k[0], k[1], k[2], k[3]], ctx_a, trigger=StoreTrigger.ON_COMPUTE
    )

    # A plain offer protects its own resident keys from becoming victims.
    victims = primary.reserve_evictions([k[0]], _ctx("offer"), max_count=2)
    assert [v.key for v in victims] == [k[1], k[2]]
    assert primary.num_reserved_evictions == 2
    assert primary.is_evictable(k[0]) is True
    assert primary.is_evictable(k[1]) is None
    primary.commit_evictions([v.chunk_id for v in victims])
    assert primary.num_reserved_evictions == 0

    # A drain also protects this request's already-stored prefix.
    assert primary.reserve_evictions([k[4]], ctx_a, drain=True, max_count=4) == []
    assert primary.num_reserved_evictions == 0

    # Without drain protection the prefix is evictable again.
    victims = primary.reserve_evictions([k[4]], ctx_a, max_count=1)
    assert [v.key for v in victims] == [k[0]]
    events = list(primary.take_events())
    assert [event.keys for event in events if event.removed] == [
        [k[1], k[2]],
        [k[0]],
    ]
    primary.drop_evictions([v.chunk_id for v in victims])

    stats = primary.get_stats()
    assert stats is not None
    reduced = stats.reduce()
    evictions = sum(
        value
        for name, value in reduced.items()
        if name.startswith(CPUOffloadingMetrics.CPU_CHUNK_EVICTIONS)
    )
    assert evictions == 3
    primary.shutdown()


# ---------------------------------------------------------------------------
# on_eviction end-to-end through TieringOffloadingManager
# ---------------------------------------------------------------------------


def test_on_eviction_writes_nothing_to_ssd_while_dram_has_free_slots(tmp_path):
    with _open(tmp_path) as h:
        ctx = _ctx("fill")
        h.manager.on_new_request(ctx)
        _fill(h.manager, [_key(i) for i in range(4)], ctx)
        h.manager.on_schedule_end(_SCHEDULE_END)
        h.manager.on_schedule_end(_SCHEDULE_END)

        assert h.tier.engine.stats()["store_jobs"] == 0
        assert h.tier.engine.stats()["store_bytes"] == 0
        assert h.tier.engine.stats()["ready_slots"] == 0
        for i in range(4):
            assert h.primary.lookup(_key(i), ctx) is LookupResult.HIT
            assert h.tier.engine.lookup(_key(i)) is False
        assert not h.manager.has_pending_work()

        reduced = _reduced(h.manager)
        for name in (
            _DEMOTION_SUBMITTED,
            _DEMOTION_COMPLETED,
            _DEMOTION_FAILED,
            _DEMOTION_DROPPED,
            _DEMOTION_RECLAIMED,
            _DEMOTION_WRITE_BYTES,
        ):
            assert _demotion_metric(reduced, name) == 0
        assert _demotion_metric(reduced, _DEMOTION_RESERVED_SLOTS) == 0
        assert reduced.get(NativeSsdMetrics.WRITE_BYTES, 0) == 0
        h.manager.on_request_finished(ctx)


def test_on_eviction_demotes_lru_victim_and_reloads_the_bytes(tmp_path):
    with _open(tmp_path) as h:
        k = [_key(i) for i in range(5)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        chunk_ids = _fill(h.manager, k[:4], ctx_a)
        for index, chunk_id in enumerate(chunk_ids):
            h.rows[chunk_id] = 0x10 + index

        # Writes are paused so the demotion stays in flight while we inspect it.
        h.tier.engine.set_io_paused(False, True)
        ctx_b = _ctx("b")
        h.manager.on_new_request(ctx_b)
        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert out.keys_to_store == []
        assert out.keys_to_retry == [k[4]]
        assert out.evicted_keys == [k[0]]
        assert list(out.store_spec.chunk_ids) == []
        # The victim slot is retained, not free and not evictable.
        assert h.primary.num_reserved_evictions == 1
        pool_stats = h.primary._pool.stats()
        assert pool_stats["reserved_eviction_chunks"] == 1
        assert pool_stats["evictable_chunks"] == 3
        assert pool_stats["free_chunks"] == 0
        assert h.primary.lookup(k[0], ctx_b) is LookupResult.MISS
        # An in-flight write is not a published copy: a reload misses.
        assert h.tier.lookup(k[0], ctx_b) is LookupResult.MISS
        assert h.tier.probe_published([k[0]]) == [False]

        # Retrying the offer while the demotion is in flight must not evict more.
        retried = h.manager.prepare_store(
            [k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE
        )
        assert retried is not None
        assert retried.keys_to_store == [] and retried.keys_to_retry == [k[4]]
        assert retried.evicted_keys == []
        assert h.primary.num_reserved_evictions == 1
        assert h.primary._pool.stats()["evictions"] == 1

        h.tier.engine.set_io_paused(False, False)
        _wait_idle(h.manager)
        assert h.primary.num_reserved_evictions == 0
        assert h.tier.engine.lookup(k[0]) is True
        assert h.tier.lookup(k[0], ctx_b) is LookupResult.HIT
        assert h.primary._pool.stats()["eviction_commits"] == 1

        reduced = _reduced(h.manager)
        assert _demotion_metric(reduced, _DEMOTION_SUBMITTED) == 1
        assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 1
        assert _demotion_metric(reduced, _DEMOTION_FAILED) == 0
        assert _demotion_metric(reduced, _DEMOTION_DROPPED) == 0
        assert _demotion_metric(reduced, _DEMOTION_WRITE_BYTES) == _ROW_BYTES
        assert reduced.get(NativeSsdMetrics.WRITE_BYTES) == _ROW_BYTES

        # The retried store now takes the freed slot.
        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert out.keys_to_store == [k[4]]
        assert out.evicted_keys == [] and out.keys_to_retry == []
        assert [int(c) for c in out.store_spec.chunk_ids] == [0]
        h.manager.complete_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)

        # Promote k0 from SSD; the demoted bytes must round-trip exactly.
        ctx_c = _ctx("c", {0: 16})
        h.manager.on_new_request(ctx_c)
        assert h.manager.lookup(k[0], ctx_c) is LookupResult.HIT_PENDING
        _wait_until(
            h.manager, lambda: h.primary.lookup(k[0], ctx_c) is LookupResult.HIT
        )
        assert h.manager.lookup(k[0], ctx_c) is LookupResult.HIT
        load_spec = h.manager.prepare_load([k[0]], ctx_c)
        promoted_chunk = int(load_spec.chunk_ids[0])
        assert bytes(h.rows[promoted_chunk]) == bytes([0x10]) * _ROW_BYTES
        h.manager.complete_load([k[0]], ctx_c)
        assert _reduced(h.manager).get(NativeSsdMetrics.READ_BYTES) == _ROW_BYTES

        for ctx in (ctx_a, ctx_b, ctx_c):
            h.manager.on_request_finished(ctx)


def test_on_eviction_cap_limits_inflight_demotions_and_retries_multi_key(tmp_path):
    with _open(tmp_path) as h:
        k = [_key(i) for i in range(8)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:4], ctx_a)

        # 4 DRAM slots -> at most 2 slots are held by in-flight demotions.
        assert h.manager._demotion_slot_cap == 2
        h.tier.engine.set_io_paused(False, True)
        ctx_b = _ctx("b", {4: 16, 5: 32, 6: 48, 7: 64})
        h.manager.on_new_request(ctx_b)
        offer = k[4:8]
        out = h.manager.prepare_store(offer, ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert out.keys_to_store == []
        assert out.keys_to_retry == offer
        assert out.evicted_keys == [k[0], k[1]]
        assert h.primary.num_reserved_evictions == 2
        assert h.tier.engine.stats()["inflight_write_jobs"] == 1

        # At the cap, a retried offer evicts nothing more.
        out = h.manager.prepare_store(offer, ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert out.keys_to_store == [] and out.keys_to_retry == offer
        assert out.evicted_keys == []
        assert h.primary.num_reserved_evictions == 2
        assert h.primary._pool.stats()["evictions"] == 2

        h.tier.engine.set_io_paused(False, False)
        _wait_idle(h.manager)
        assert h.primary.num_reserved_evictions == 0
        assert h.primary._pool.stats()["eviction_commits"] == 2

        # Two free slots admit the first two keys; the tail still needs eviction.
        out = h.manager.prepare_store(offer, ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert out.keys_to_store == [k[4], k[5]]
        assert out.keys_to_retry == [k[6], k[7]]
        assert out.evicted_keys == [k[2], k[3]]
        h.manager.complete_store([k[4], k[5]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert h.primary.num_reserved_evictions == 2
        _wait_idle(h.manager)

        out = h.manager.prepare_store(
            [k[6], k[7]], ctx_b, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out is not None
        assert out.keys_to_store == [k[6], k[7]]
        assert out.evicted_keys == [] and out.keys_to_retry == []
        h.manager.complete_store([k[6], k[7]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)

        for i in range(4):
            assert h.primary.lookup(k[i], ctx_b) is LookupResult.MISS
            assert h.primary.lookup(k[4 + i], ctx_b) is LookupResult.HIT
            assert h.tier.engine.lookup(k[i]) is True

        reduced = _reduced(h.manager)
        assert _demotion_metric(reduced, _DEMOTION_SUBMITTED) == 4
        assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 4
        assert _demotion_metric(reduced, _DEMOTION_WRITE_BYTES) == 4 * _ROW_BYTES
        assert _demotion_metric(reduced, _DEMOTION_RESERVED_SLOTS) == 0
        assert reduced.get(NativeSsdMetrics.WRITE_BYTES) == 4 * _ROW_BYTES
        h.manager.on_request_finished(ctx_a)
        h.manager.on_request_finished(ctx_b)


def test_on_eviction_reclaims_a_published_ssd_copy_without_writing(tmp_path):
    with _open(tmp_path) as h:
        k = [_key(i) for i in range(6)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:4], ctx_a)

        # Demote k0 once so a published SSD copy exists; k4 takes its slot.
        ctx_b = _ctx("b")
        h.manager.on_new_request(ctx_b)
        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.evicted_keys == [k[0]]
        _wait_idle(h.manager)
        assert h.tier.engine.lookup(k[0]) is True
        assert h.tier.engine.stats()["store_jobs"] == 1
        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[4]]
        h.manager.complete_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)

        # Re-store the same key in DRAM while its SSD copy stays published.
        # This demotes the LRU k1 to make room, then stores k0 in its slot.
        ctx_r = _ctx("r")
        h.manager.on_new_request(ctx_r)
        out = h.manager.prepare_store([k[0]], ctx_r, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.evicted_keys == [k[1]]
        _wait_idle(h.manager)
        out = h.manager.prepare_store([k[0]], ctx_r, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[0]]
        assert out.evicted_keys == [] and out.keys_to_retry == []
        h.manager.complete_store([k[0]], ctx_r, trigger=StoreTrigger.ON_COMPUTE)
        assert h.tier.engine.lookup(k[1]) is True

        # Raise the recency of the other three DRAM chunks (k2, k3, k4) so k0
        # becomes the LRU victim.
        ctx_x = _ctx("x", {2: 16, 3: 32, 4: 48})
        h.manager.on_new_request(ctx_x)
        h.manager.prepare_load([k[2], k[3], k[4]], ctx_x)
        h.manager.complete_load([k[2], k[3], k[4]], ctx_x)
        h.manager.on_request_finished(ctx_x)

        # The eviction victim already has a published SSD copy: no new write.
        ctx_y = _ctx("y")
        h.manager.on_new_request(ctx_y)
        out = h.manager.prepare_store([k[5]], ctx_y, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert out.keys_to_store == []
        assert out.keys_to_retry == [k[5]]
        assert out.evicted_keys == [k[0]]
        assert h.primary.num_reserved_evictions == 0
        assert h.tier.engine.stats()["store_jobs"] == 2
        assert h.primary._pool.stats()["eviction_commits"] == 3
        assert h.tier.engine.lookup(k[0]) is True

        # The freed slot admits the retried store.
        out = h.manager.prepare_store([k[5]], ctx_y, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert out.keys_to_store == [k[5]]
        assert out.evicted_keys == [] and out.keys_to_retry == []
        h.manager.complete_store([k[5]], ctx_y, trigger=StoreTrigger.ON_COMPUTE)
        assert h.primary.lookup(k[5], ctx_y) is LookupResult.HIT

        reduced = _reduced(h.manager)
        assert _demotion_metric(reduced, _DEMOTION_SUBMITTED) == 2
        assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 2
        assert _demotion_metric(reduced, _DEMOTION_RECLAIMED) == 1
        assert _demotion_metric(reduced, _DEMOTION_WRITE_BYTES) == 2 * _ROW_BYTES
        assert reduced.get(NativeSsdMetrics.WRITE_BYTES) == 2 * _ROW_BYTES
        for ctx in (ctx_a, ctx_b, ctx_r, ctx_y):
            h.manager.on_request_finished(ctx)


def test_on_eviction_reload_has_priority_and_inflight_demotion_is_protected(tmp_path):
    with _open(tmp_path) as h:
        k = [_key(i) for i in range(6)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:4], ctx_a)

        # Build one published SSD copy (k0) while k4 takes k0's DRAM slot.
        ctx_b = _ctx("b")
        h.manager.on_new_request(ctx_b)
        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.evicted_keys == [k[0]]
        _wait_idle(h.manager)
        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[4]]
        h.manager.complete_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)

        # Start a demotion of the LRU chunk k1 and keep it in flight.
        h.tier.engine.set_io_paused(False, True)
        ctx_c = _ctx("c")
        h.manager.on_new_request(ctx_c)
        out = h.manager.prepare_store([k[5]], ctx_c, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.evicted_keys == [k[1]]
        assert h.primary.num_reserved_evictions == 1

        ctx_r = _ctx("reader")
        h.manager.on_new_request(ctx_r)
        # k1's demotion is not published yet: the reload must miss, not hit.
        assert h.manager.lookup(k[1], ctx_r) is LookupResult.MISS
        assert h.tier.engine.stats()["load_jobs"] == 0

        # k0 is published, so reload runs while k1 is still reserved.  The
        # promotion allocation may evict an unreserved cold chunk (k2), never
        # the reserved k1.
        assert h.manager.lookup(k[0], ctx_r) is LookupResult.HIT_PENDING
        _wait_until(
            h.manager, lambda: h.primary.lookup(k[0], ctx_r) is LookupResult.HIT
        )
        assert h.primary.lookup(k[2], ctx_r) is LookupResult.MISS
        assert h.primary.lookup(k[1], ctx_r) is LookupResult.MISS
        assert h.primary.num_reserved_evictions == 1
        assert h.primary._pool.stats()["eviction_drops"] == 0
        assert h.tier.engine.stats()["inflight_write_jobs"] == 1

        # Resume the demotion: k1 is published and its reservation is committed.
        h.tier.engine.set_io_paused(False, False)
        _wait_idle(h.manager)
        assert h.primary.num_reserved_evictions == 0
        assert h.primary._pool.stats()["eviction_commits"] == 2
        assert h.tier.engine.lookup(k[1]) is True
        assert h.manager.lookup(k[1], ctx_r) is LookupResult.HIT_PENDING
        _wait_until(
            h.manager, lambda: h.primary.lookup(k[1], ctx_r) is LookupResult.HIT
        )
        assert h.manager.lookup(k[1], ctx_r) is LookupResult.HIT

        reduced = _reduced(h.manager)
        assert _demotion_metric(reduced, _DEMOTION_SUBMITTED) == 2
        assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 2
        assert _demotion_metric(reduced, _DEMOTION_WRITE_BYTES) == 2 * _ROW_BYTES
        for ctx in (ctx_a, ctx_b, ctx_c, ctx_r):
            h.manager.on_request_finished(ctx)


def test_on_eviction_all_slots_referenced_falls_back_to_retry_and_recompute(tmp_path):
    with _open(tmp_path, num_chunks=2, ssd_slots=2) as h:
        k = [_key(i) for i in range(4)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:2], ctx_a)

        # Demote k0 and store k2 into its slot: DRAM holds k1, k2; SSD holds k0.
        ctx_b = _ctx("b")
        h.manager.on_new_request(ctx_b)
        out = h.manager.prepare_store([k[2]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.evicted_keys == [k[0]]
        _wait_idle(h.manager)
        out = h.manager.prepare_store([k[2]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[2]]
        h.manager.complete_store([k[2]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert h.tier.engine.lookup(k[0]) is True

        # Pin every DRAM slot: no victim exists, so the store keeps retrying.
        ctx_pin = _ctx("pin")
        h.manager.on_new_request(ctx_pin)
        h.manager.prepare_load([k[1], k[2]], ctx_pin)
        ctx_c = _ctx("c")
        h.manager.on_new_request(ctx_c)
        out = h.manager.prepare_store([k[3]], ctx_c, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert out.keys_to_store == [] and out.keys_to_retry == [k[3]]
        assert out.evicted_keys == []
        assert h.primary.num_reserved_evictions == 0
        assert h.tier.engine.stats()["store_jobs"] == 1

        # Promotion admission sees zero available slots and falls back to
        # recompute (MISS), not a stuck HIT_PENDING.
        ctx_r = _ctx("reader")
        h.manager.on_new_request(ctx_r)
        assert h.manager.lookup(k[0], ctx_r) is LookupResult.MISS
        assert h.tier.engine.stats()["inflight_read_jobs"] == 0

        # Releasing the pins makes room again; both paths resume.
        h.manager.complete_load([k[1], k[2]], ctx_pin)
        h.manager.on_request_finished(ctx_pin)
        # Promotion admission budgets are per scheduler step.
        h.manager.on_schedule_end(_SCHEDULE_END)
        assert h.manager.lookup(k[0], ctx_r) is LookupResult.HIT_PENDING
        _wait_until(
            h.manager, lambda: h.primary.lookup(k[0], ctx_r) is LookupResult.HIT
        )
        assert h.manager.lookup(k[0], ctx_r) is LookupResult.HIT
        out = h.manager.prepare_store([k[3]], ctx_c, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == []
        assert out.evicted_keys == [k[1]] and out.keys_to_retry == [k[3]]
        _wait_idle(h.manager)
        out = h.manager.prepare_store([k[3]], ctx_c, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[3]]
        h.manager.complete_store([k[3]], ctx_c, trigger=StoreTrigger.ON_COMPUTE)

        reduced = _reduced(h.manager)
        assert _demotion_metric(reduced, _DEMOTION_SUBMITTED) == 2
        assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 2
        for ctx in (ctx_a, ctx_b, ctx_c, ctx_r):
            h.manager.on_request_finished(ctx)


def test_on_eviction_write_failure_releases_the_reservation_and_retries(tmp_path):
    with _open(tmp_path, num_chunks=2, ssd_slots=2) as h:
        k = [_key(i) for i in range(4)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:2], ctx_a)

        # First demotion (k0) writes SSD slot 0 successfully; k2 takes its slot.
        ctx_b = _ctx("b")
        h.manager.on_new_request(ctx_b)
        out = h.manager.prepare_store([k[2]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.evicted_keys == [k[0]]
        _wait_idle(h.manager)
        out = h.manager.prepare_store([k[2]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[2]]
        h.manager.complete_store([k[2]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)

        # Limit file writes to one slot: the next demotion (k1, slot 1) fails.
        ctx_c = _ctx("c")
        h.manager.on_new_request(ctx_c)
        with _file_size_limit(_ROW_BYTES):
            out = h.manager.prepare_store(
                [k[3]], ctx_c, trigger=StoreTrigger.ON_COMPUTE
            )
            assert out is not None and out.evicted_keys == [k[1]]
            assert h.tier.engine.drain(5.0) is True
        _wait_idle(h.manager)

        engine_stats = h.tier.engine.stats()
        assert engine_stats["failed_jobs"] == 1
        assert engine_stats["last_errno"] == errno.EFBIG
        assert h.primary.num_reserved_evictions == 0
        assert h.primary._pool.stats()["eviction_drops"] == 1
        assert h.primary.lookup(k[1], ctx_c) is LookupResult.MISS
        assert h.tier.engine.lookup(k[1]) is False

        # The dropped victim's slot is free, so the retried store succeeds.
        out = h.manager.prepare_store([k[3]], ctx_c, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[3]]
        assert out.evicted_keys == [] and out.keys_to_retry == []
        h.manager.complete_store([k[3]], ctx_c, trigger=StoreTrigger.ON_COMPUTE)
        assert h.primary.lookup(k[3], ctx_c) is LookupResult.HIT
        assert h.tier.engine.lookup(k[1]) is False

        reduced = _reduced(h.manager)
        assert _demotion_metric(reduced, _DEMOTION_SUBMITTED) == 2
        assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 1
        assert _demotion_metric(reduced, _DEMOTION_FAILED) == 1
        assert _demotion_metric(reduced, _DEMOTION_DROPPED) == 0
        assert _demotion_metric(reduced, _DEMOTION_WRITE_BYTES) == _ROW_BYTES
        for ctx in (ctx_a, ctx_b, ctx_c):
            h.manager.on_request_finished(ctx)


def test_on_eviction_not_accepted_demotion_releases_after_consuming_result(tmp_path):
    with _open(tmp_path, num_chunks=4, ssd_slots=4, max_inflight_jobs=1) as h:
        k = [_key(i) for i in range(7)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:4], ctx_a)

        # One paused job fills the single write-queue slot.
        h.tier.engine.set_io_paused(False, True)
        ctx_b = _ctx("b")
        h.manager.on_new_request(ctx_b)
        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.evicted_keys == [k[0]]
        assert h.tier.engine.stats()["inflight_write_jobs"] == 1

        # A second demotion is rejected by the tier's full queue.
        ctx_c = _ctx("c", {5: 16, 6: 32})
        h.manager.on_new_request(ctx_c)
        out = h.manager.prepare_store(
            [k[5], k[6]], ctx_c, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out is not None and out.evicted_keys == [k[1]]
        assert h.primary.num_reserved_evictions == 2
        assert h.tier.engine.stats()["queue_rejections"] == 1

        # The rejected result is consumed on the next step, then released.
        h.manager.on_schedule_end(_SCHEDULE_END)  # reset this step's poll gate
        h.manager.on_schedule_end(_SCHEDULE_END)  # consume the rejected result
        assert h.primary.num_reserved_evictions == 1
        assert h.primary._pool.stats()["eviction_drops"] == 1
        assert h.primary.lookup(k[1], ctx_c) is LookupResult.MISS
        assert h.tier.engine.lookup(k[1]) is False

        # Resume: the accepted demotion commits and both slots are free again.
        h.tier.engine.set_io_paused(False, False)
        _wait_idle(h.manager)
        assert h.primary.num_reserved_evictions == 0
        assert h.primary._pool.stats()["eviction_commits"] == 1
        assert h.tier.engine.lookup(k[0]) is True

        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[4]]
        h.manager.complete_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)

        reduced = _reduced(h.manager)
        assert _demotion_metric(reduced, _DEMOTION_SUBMITTED) == 2
        assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 1
        assert _demotion_metric(reduced, _DEMOTION_FAILED) == 1
        assert _demotion_metric(reduced, _DEMOTION_DROPPED) == 0
        assert _demotion_metric(reduced, _DEMOTION_RESERVED_SLOTS) == 0
        for ctx in (ctx_a, ctx_b, ctx_c):
            h.manager.on_request_finished(ctx)


def test_on_eviction_backpressure_drops_the_cold_copy(tmp_path):
    with _open(
        tmp_path,
        num_chunks=2,
        ssd_slots=2,
        backpressure={
            "backpressure_cls": "EMABackpressureDetector",
            "policy_cls": "DropStorePolicy",
            "failure_threshold": 1,
        },
    ) as h:
        k = [_key(i) for i in range(4)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:2], ctx_a)

        # A failed demotion trips the tier's back-pressure detector.
        ctx_b = _ctx("b")
        h.manager.on_new_request(ctx_b)
        with _file_size_limit(0):
            out = h.manager.prepare_store(
                [k[2]], ctx_b, trigger=StoreTrigger.ON_COMPUTE
            )
            assert out is not None and out.evicted_keys == [k[0]]
            assert h.tier.engine.drain(5.0) is True
        _wait_idle(h.manager)
        assert h.tier.bp_detector is not None
        assert h.tier.bp_detector.is_under_pressure() is True
        assert h.primary._pool.stats()["eviction_drops"] == 1

        # The retry stores k2 in the dropped slot, filling DRAM again.
        out = h.manager.prepare_store([k[2]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[2]]
        h.manager.complete_store([k[2]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)

        # Under back-pressure the next victim is dropped without a write.
        ctx_c = _ctx("c")
        h.manager.on_new_request(ctx_c)
        out = h.manager.prepare_store([k[3]], ctx_c, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None
        assert out.evicted_keys == [k[1]]
        assert out.keys_to_store == [] and out.keys_to_retry == [k[3]]
        assert h.primary.num_reserved_evictions == 0
        assert h.tier.engine.stats()["store_jobs"] == 1
        assert h.tier.engine.lookup(k[1]) is False

        out = h.manager.prepare_store([k[3]], ctx_c, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[3]]
        h.manager.complete_store([k[3]], ctx_c, trigger=StoreTrigger.ON_COMPUTE)

        reduced = _reduced(h.manager)
        assert _demotion_metric(reduced, _DEMOTION_SUBMITTED) == 1
        assert _demotion_metric(reduced, _DEMOTION_FAILED) == 1
        assert _demotion_metric(reduced, _DEMOTION_DROPPED) == 1
        assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 0
        assert _demotion_metric(reduced, _DEMOTION_WRITE_BYTES) == 0
        for ctx in (ctx_a, ctx_b, ctx_c):
            h.manager.on_request_finished(ctx)


def test_on_eviction_reset_drains_demotion_and_releases_reservations(tmp_path):
    with _open(tmp_path, num_chunks=4, ssd_slots=4) as h:
        k = [_key(i) for i in range(5)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:4], ctx_a)

        h.tier.engine.set_io_paused(False, True)
        ctx_b = _ctx("b")
        h.manager.on_new_request(ctx_b)
        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.evicted_keys == [k[0]]
        assert h.primary.num_reserved_evictions == 1
        assert h.manager.has_pending_work()

        # reset_cache() called while the demotion is in flight waits for the
        # writer thread; resume it so drain_jobs() can complete.
        errors: list[BaseException] = []

        def reset() -> None:
            try:
                h.manager.reset_cache()
            except BaseException as exc:  # pragma: no cover - re-raised below
                errors.append(exc)

        thread = threading.Thread(target=reset)
        thread.start()
        h.tier.engine.set_io_paused(False, False)
        thread.join(timeout=10.0)
        assert not thread.is_alive()
        assert not errors
        assert h.primary.num_reserved_evictions == 0
        assert h.primary._pool.stats()["eviction_commits"] == 1
        assert h.primary.get_num_available_chunks() == 4
        assert not h.manager.has_pending_work()
        assert h.tier.engine.lookup(k[0]) is True
        h.manager.on_reset_flushed()

        # The SSD copy survives the reset and reloads through a fresh request.
        ctx_c = _ctx("c")
        h.manager.on_new_request(ctx_c)
        assert h.manager.lookup(k[0], ctx_c) is LookupResult.HIT_PENDING
        _wait_until(
            h.manager, lambda: h.primary.lookup(k[0], ctx_c) is LookupResult.HIT
        )
        assert h.manager.lookup(k[0], ctx_c) is LookupResult.HIT
        h.manager.on_request_finished(ctx_c)
        for ctx in (ctx_a, ctx_b):
            if ctx.req_id in h.manager._req_state:
                h.manager.on_request_finished(ctx)


# ---------------------------------------------------------------------------
# Per-key demotion outcomes: partial, replica and in-flight duplicate writes
# ---------------------------------------------------------------------------


def test_on_eviction_partial_demotion_commits_published_and_drops_failed(
    tmp_path, monkeypatch
):
    with _open(tmp_path, num_chunks=4, ssd_slots=4) as h:
        k = [_key(i) for i in range(6)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:4], ctx_a)

        recorded = []
        real_get_finished = h.tier.get_finished_jobs

        def recording_get_finished():
            results = list(real_get_finished())
            recorded.extend(results)
            return results

        monkeypatch.setattr(h.tier, "get_finished_jobs", recording_get_finished)

        # One-row write limit: of the two reserved victims, k0 publishes and
        # k1's write is short.
        ctx_b = _ctx("b", {4: 16, 5: 32})
        h.manager.on_new_request(ctx_b)
        with _file_size_limit(_ROW_BYTES):
            out = h.manager.prepare_store(
                [k[4], k[5]], ctx_b, trigger=StoreTrigger.ON_COMPUTE
            )
            assert out is not None
            assert out.evicted_keys == [k[0], k[1]]
            assert out.keys_to_store == [] and out.keys_to_retry == [k[4], k[5]]
            assert h.primary.num_reserved_evictions == 2
            assert h.tier.engine.drain(5.0) is True
        _wait_idle(h.manager)

        assert len(recorded) == 1
        partial = recorded[0]
        assert partial.success is False
        assert partial.store_outcomes == (StoreOutcome.PUBLISHED, StoreOutcome.FAILED)
        assert partial.transfer_bytes == _ROW_BYTES
        assert h.primary.num_reserved_evictions == 0
        pool_stats = h.primary._pool.stats()
        assert pool_stats["eviction_commits"] == 1
        assert pool_stats["eviction_drops"] == 1
        assert h.tier.engine.lookup(k[0]) is True
        assert h.tier.engine.lookup(k[1]) is False
        assert h.primary.lookup(k[0], ctx_b) is LookupResult.MISS
        assert h.primary.lookup(k[1], ctx_b) is LookupResult.MISS
        engine_stats = h.tier.engine.stats()
        assert engine_stats["failed_jobs"] == 1 and engine_stats["short_writes"] == 1
        assert engine_stats["last_errno"] == errno.EFBIG
        assert engine_stats["store_bytes"] == _ROW_BYTES

        reduced = _reduced(h.manager)
        assert _demotion_metric(reduced, _DEMOTION_SUBMITTED) == 2
        assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 1
        assert _demotion_metric(reduced, _DEMOTION_FAILED) == 1
        assert _demotion_metric(reduced, _DEMOTION_RECLAIMED) == 0
        assert _demotion_metric(reduced, _DEMOTION_WRITE_BYTES) == _ROW_BYTES
        assert reduced.get(NativeSsdMetrics.WRITE_BYTES) == _ROW_BYTES
        # Tiering write accounting is aligned with the published prefix of the
        # partial demotion job: actual bytes and time are kept (not skipped).
        assert (
            _demotion_metric(reduced, TieringOffloadingMetrics.WRITE_BYTES)
            == _ROW_BYTES
        )
        write_time = _demotion_metric(reduced, TieringOffloadingMetrics.WRITE_TIME)
        assert 0 < write_time < 1.0
        assert _demotion_metric(reduced, TieringOffloadingMetrics.WRITE_WAIT_TIME) == 0
        assert (
            _demotion_metric(reduced, TieringOffloadingMetrics.CASCADE_JOB_FAILURES)
            == 1
        )

        # The committed and dropped slots both admit the retried offer.
        out = h.manager.prepare_store(
            [k[4], k[5]], ctx_b, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out is not None and out.keys_to_store == [k[4], k[5]]
        assert out.evicted_keys == [] and out.keys_to_retry == []
        h.manager.complete_store([k[4], k[5]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        for ctx in (ctx_a, ctx_b):
            h.manager.on_request_finished(ctx)


def test_complete_demotion_rejects_outcome_bytes_mismatch(tmp_path, monkeypatch):
    with _open(tmp_path, num_chunks=4, ssd_slots=4) as h:
        k = [_key(i) for i in range(5)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:4], ctx_a)

        real_get_finished = h.tier.get_finished_jobs

        def corrupting_get_finished():
            results = list(real_get_finished())
            for result in results:
                if result.store_outcomes is not None:
                    result.transfer_bytes = (result.transfer_bytes or 0) + 1
            return results

        monkeypatch.setattr(h.tier, "get_finished_jobs", corrupting_get_finished)
        ctx_b = _ctx("b")
        h.manager.on_new_request(ctx_b)
        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.evicted_keys == [k[0]]
        job_id = next(iter(h.manager._jobs))
        victim_ids = [int(c) for c in h.manager._jobs[job_id].transfer_job.chunk_ids]
        assert h.tier.engine.drain(5.0) is True

        # A result whose bytes disagree with its per-key outcomes is rejected
        # before any reservation is committed or dropped.
        h.manager.on_schedule_end(_SCHEDULE_END)  # reset this step's poll gate
        with pytest.raises(ValueError, match="transfer bytes"):
            h.manager.on_schedule_end(_SCHEDULE_END)
        assert h.primary.num_reserved_evictions == 1
        pool_stats = h.primary._pool.stats()
        assert pool_stats["eviction_commits"] == 0
        assert pool_stats["eviction_drops"] == 0
        h.primary.drop_evictions(victim_ids)
        assert h.primary.num_reserved_evictions == 0


def test_on_eviction_ready_replica_demotion_commits_and_reclaims(tmp_path, monkeypatch):
    with _open(tmp_path, num_chunks=4, ssd_slots=4) as h:
        k = [_key(i) for i in range(6)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:4], ctx_a)

        # Demote k0 once so a published SSD copy exists; k4 takes its slot.
        ctx_b = _ctx("b")
        h.manager.on_new_request(ctx_b)
        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.evicted_keys == [k[0]]
        _wait_idle(h.manager)
        assert h.tier.engine.lookup(k[0]) is True
        out = h.manager.prepare_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[4]]
        h.manager.complete_store([k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE)

        # Re-store k0 in DRAM while its SSD copy stays published.
        ctx_r = _ctx("r")
        h.manager.on_new_request(ctx_r)
        out = h.manager.prepare_store([k[0]], ctx_r, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.evicted_keys == [k[1]]
        _wait_idle(h.manager)
        out = h.manager.prepare_store([k[0]], ctx_r, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[0]]
        h.manager.complete_store([k[0]], ctx_r, trigger=StoreTrigger.ON_COMPUTE)

        # Raise k2/k3/k4 recency so k0 is the LRU victim.
        ctx_x = _ctx("x", {2: 16, 3: 32, 4: 48})
        h.manager.on_new_request(ctx_x)
        h.manager.prepare_load([k[2], k[3], k[4]], ctx_x)
        h.manager.complete_load([k[2], k[3], k[4]], ctx_x)
        h.manager.on_request_finished(ctx_x)

        # Simulate the probe-to-submit race: the probe saw k0 in flight, but by
        # the time the demotion job reaches the engine its copy is READY.  The
        # demotion job reports a replica outcome, so it writes no bytes.
        store_bytes = h.tier.engine.stats()["store_bytes"]
        commits_before = h.primary._pool.stats()["eviction_commits"]
        ctx_y = _ctx("y")
        h.manager.on_new_request(ctx_y)
        with monkeypatch.context() as patched:
            patched.setattr(
                h.tier, "probe_published", lambda keys: [False] * len(list(keys))
            )
            out = h.manager.prepare_store(
                [k[5]], ctx_y, trigger=StoreTrigger.ON_COMPUTE
            )
            assert out is not None
            assert out.evicted_keys == [k[0]]
            assert out.keys_to_store == [] and out.keys_to_retry == [k[5]]
            _wait_idle(h.manager)

        assert h.primary.num_reserved_evictions == 0
        pool_stats = h.primary._pool.stats()
        assert pool_stats["eviction_commits"] == commits_before + 1
        assert pool_stats["eviction_drops"] == 0
        engine_stats = h.tier.engine.stats()
        assert engine_stats["store_bytes"] == store_bytes
        assert engine_stats["store_jobs"] == 3
        assert engine_stats["duplicate_writes"] == 1
        assert h.tier.engine.lookup(k[0]) is True

        reduced = _reduced(h.manager)
        assert _demotion_metric(reduced, _DEMOTION_SUBMITTED) == 3
        assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 2
        assert _demotion_metric(reduced, _DEMOTION_RECLAIMED) == 1
        assert _demotion_metric(reduced, _DEMOTION_FAILED) == 0
        assert _demotion_metric(reduced, _DEMOTION_WRITE_BYTES) == 2 * _ROW_BYTES
        assert reduced.get(NativeSsdMetrics.WRITE_BYTES) == 2 * _ROW_BYTES

        out = h.manager.prepare_store([k[5]], ctx_y, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[5]]
        h.manager.complete_store([k[5]], ctx_y, trigger=StoreTrigger.ON_COMPUTE)
        assert h.primary.lookup(k[5], ctx_y) is LookupResult.HIT
        for ctx in (ctx_a, ctx_b, ctx_r, ctx_y):
            h.manager.on_request_finished(ctx)


@pytest.mark.parametrize(
    "original_publishes", [True, False], ids=["published", "failed"]
)
def test_on_eviction_inflight_duplicate_demotion_follows_original_result(
    tmp_path, monkeypatch, original_publishes
):
    with _open(tmp_path, num_chunks=4, ssd_slots=4) as h:
        k = [_key(i) for i in range(7)]
        ctx_a = _ctx("a")
        h.manager.on_new_request(ctx_a)
        _fill(h.manager, k[:3], ctx_a)  # slots 0..2 ready, slot 3 free

        h.tier.engine.set_io_paused(False, True)
        ctx_b = _ctx("b", {3: 16, 4: 32})
        h.manager.on_new_request(ctx_b)
        out = h.manager.prepare_store(
            [k[3], k[4]], ctx_b, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out is not None
        assert out.keys_to_store == [k[3]] and out.keys_to_retry == [k[4]]
        assert out.evicted_keys == [k[0]]
        # Fail k3's GPU->DRAM store so its slot returns to the free pool while
        # k0's demotion still owns a WRITING SSD slot.
        h.manager.complete_store(
            [k[3]], ctx_b, trigger=StoreTrigger.ON_COMPUTE, success=False
        )
        assert h.primary.num_reserved_evictions == 1

        # Re-store k0 in DRAM while the first demotion is still in flight.
        ctx_r = _ctx("r")
        h.manager.on_new_request(ctx_r)
        out = h.manager.prepare_store([k[0]], ctx_r, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == [k[0]]
        h.manager.complete_store([k[0]], ctx_r, trigger=StoreTrigger.ON_COMPUTE)
        assert h.primary.num_reserved_evictions == 1

        # Make the re-stored k0 the LRU victim.
        ctx_x = _ctx("x", {1: 16, 2: 32})
        h.manager.on_new_request(ctx_x)
        h.manager.prepare_load([k[1], k[2]], ctx_x)
        h.manager.complete_load([k[1], k[2]], ctx_x)
        h.manager.on_request_finished(ctx_x)

        recorded = []
        real_get_finished = h.tier.get_finished_jobs

        def recording_get_finished():
            results = list(real_get_finished())
            recorded.extend(results)
            return results

        monkeypatch.setattr(h.tier, "get_finished_jobs", recording_get_finished)

        # The two-key offer needs one victim beyond the reserved slot, so it
        # demotes the re-stored k0, an in-flight duplicate of k0's first write.
        ctx_c = _ctx("c", {5: 16, 6: 32})
        h.manager.on_new_request(ctx_c)
        out = h.manager.prepare_store(
            [k[5], k[6]], ctx_c, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out is not None
        assert out.evicted_keys == [k[0]]
        assert h.primary.num_reserved_evictions == 2
        assert h.tier.engine.stats()["duplicate_writes"] == 1

        if original_publishes:
            h.tier.engine.set_io_paused(False, False)
            _wait_idle(h.manager)
        else:
            with _file_size_limit(0):
                h.tier.engine.set_io_paused(False, False)
                _wait_idle(h.manager)

        assert h.primary.num_reserved_evictions == 0
        pool_stats = h.primary._pool.stats()
        engine_stats = h.tier.engine.stats()
        assert engine_stats["store_jobs"] == 2
        assert engine_stats["duplicate_writes"] == 1
        reduced = _reduced(h.manager)
        assert _demotion_metric(reduced, _DEMOTION_SUBMITTED) == 2
        if original_publishes:
            assert pool_stats["eviction_commits"] == 2
            assert pool_stats["eviction_drops"] == 0
            assert engine_stats["store_bytes"] == _ROW_BYTES
            assert engine_stats["failed_jobs"] == 0
            assert h.tier.engine.lookup(k[0]) is True
            assert {
                (r.success, r.transfer_bytes, tuple(r.store_outcomes)) for r in recorded
            } == {
                (True, _ROW_BYTES, (StoreOutcome.PUBLISHED,)),
                (True, 0, (StoreOutcome.INFLIGHT_DUPLICATE,)),
            }
            assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 1
            assert _demotion_metric(reduced, _DEMOTION_RECLAIMED) == 1
            assert _demotion_metric(reduced, _DEMOTION_FAILED) == 0
            assert _demotion_metric(reduced, _DEMOTION_WRITE_BYTES) == _ROW_BYTES
            assert reduced.get(NativeSsdMetrics.WRITE_BYTES) == _ROW_BYTES
        else:
            assert pool_stats["eviction_commits"] == 0
            assert pool_stats["eviction_drops"] == 2
            assert engine_stats["store_bytes"] == 0
            assert engine_stats["failed_jobs"] == 2
            assert engine_stats["short_writes"] == 1
            assert engine_stats["last_errno"] == errno.EFBIG
            assert h.tier.engine.lookup(k[0]) is False
            assert {
                (r.success, r.transfer_bytes, tuple(r.store_outcomes)) for r in recorded
            } == {(False, 0, (StoreOutcome.FAILED,))}
            assert _demotion_metric(reduced, _DEMOTION_COMPLETED) == 0
            assert _demotion_metric(reduced, _DEMOTION_RECLAIMED) == 0
            assert _demotion_metric(reduced, _DEMOTION_FAILED) == 2
            assert _demotion_metric(reduced, _DEMOTION_WRITE_BYTES) == 0
            assert reduced.get(NativeSsdMetrics.WRITE_BYTES, 0) == 0

        # Both freed DRAM slots admit the retried offer.
        out = h.manager.prepare_store(
            [k[5], k[6]], ctx_c, trigger=StoreTrigger.ON_COMPUTE
        )
        assert out is not None and out.keys_to_store == [k[5], k[6]]
        assert out.evicted_keys == [] and out.keys_to_retry == []
        h.manager.complete_store([k[5], k[6]], ctx_c, trigger=StoreTrigger.ON_COMPUTE)
        for ctx in (ctx_a, ctx_b, ctx_r, ctx_c):
            h.manager.on_request_finished(ctx)


# ---------------------------------------------------------------------------
# Published-copy dedupe at the native_ssd boundary
# ---------------------------------------------------------------------------


def test_native_ssd_inflight_write_is_not_a_published_copy_and_dedupes(tmp_path):
    rows = np.zeros((2, _ROW_BYTES), dtype=np.uint8)
    rows[0] = 0x5A
    view = memoryview(rows.view(np.int8))
    spec = TieringOffloadingSpec(
        make_offloading_config(
            engine_id=f"probe-{uuid.uuid4().hex}",
            cpu_bytes_to_use=2 * _ROW_BYTES,
            worker_kv_bytes_per_block=_ROW_BYTES,
            extra_config={
                "cpu_bytes_to_use": 2 * _ROW_BYTES,
                "secondary_tiers": [],
            },
        )
    )
    lock = threading.Lock()
    tier = NativeSsdTierManager(
        offloading_spec=spec,
        parent_ctx=ParentContext(lock=lock, kv_view=view),
        tier_type="native_ssd",
        root_dir=str(tmp_path),
        ssd_bytes_to_use=2 * _ROW_BYTES,
        n_read_threads=1,
        n_write_threads=1,
        use_o_direct=False,
    )
    k0 = _key(0)
    try:
        tier.engine.set_io_paused(False, True)
        tier.submit_store(make_job(1, [k0], [0]))
        # The index entry is in flight: not readable and not a published copy.
        assert tier.engine.lookup(k0) is False
        assert tier.probe_published([k0]) == [False]
        assert tier.lookup(k0, ReqContext(req_id="lookup")) is LookupResult.MISS

        # A duplicate in-flight write is accepted without another pwrite; its
        # single result waits for the original job's publish outcome.
        tier.submit_store(make_job(2, [k0], [1]))
        assert list(tier.get_finished_jobs()) == []
        assert tier.engine.drain(0.0) is False
        engine_stats = tier.engine.stats()
        assert engine_stats["duplicate_writes"] == 1
        assert engine_stats["store_bytes"] == 0
        assert engine_stats["pending_write_jobs"] == 2
        assert tier.probe_published([k0]) == [False]

        tier.engine.set_io_paused(False, False)
        assert tier.engine.drain(5.0) is True
        by_id = {result.job_id: result for result in tier.get_finished_jobs()}
        assert set(by_id) == {1, 2}
        original = by_id[1]
        assert original.job_id == 1 and original.success is True
        assert original.transfer_bytes == _ROW_BYTES
        assert original.store_outcomes == (StoreOutcome.PUBLISHED,)
        duplicate = by_id[2]
        assert duplicate.success is True and duplicate.transfer_bytes == 0
        assert duplicate.store_outcomes == (StoreOutcome.INFLIGHT_DUPLICATE,)
        assert tier.engine.stats()["store_bytes"] == _ROW_BYTES
        assert tier.probe_published([k0]) == [True]
        # The published slot holds the source row bytes.
        assert rows[0].tobytes() == bytes([0x5A]) * _ROW_BYTES
    finally:
        tier.engine.set_io_paused(False, False)
        tier.shutdown()
        view.release()
        rows = None


# ---------------------------------------------------------------------------
# Config gate, config_info and metric definitions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("extra_config", "match"),
    [
        ({"ssd_write_policy": "bogus"}, "ssd_write_policy"),
        (
            {
                "ssd_write_policy": "on_eviction",
                "secondary_tiers": [{"type": "native_ssd"}],
            },
            "primary_backend",
        ),
        (
            {
                "primary_backend": "native",
                "ssd_write_policy": "on_eviction",
                "secondary_tiers": [{"type": "example"}],
            },
            "native_ssd",
        ),
        (
            {
                "primary_backend": "native",
                "ssd_write_policy": "on_eviction",
                "secondary_tiers": [{"type": "native_ssd"}, {"type": "native_ssd"}],
            },
            "exactly one",
        ),
        (
            {
                "primary_backend": "native",
                "ssd_write_policy": "on_eviction",
                "secondary_tiers": [],
            },
            "exactly one",
        ),
    ],
)
def test_tiering_spec_rejects_bad_ssd_write_policy_combinations(extra_config, match):
    with pytest.raises(ValueError, match=match):
        TieringOffloadingSpec(
            make_offloading_config(
                engine_id=f"bad-policy-{uuid.uuid4().hex}",
                cpu_bytes_to_use=4 * _ROW_BYTES,
                worker_kv_bytes_per_block=_ROW_BYTES,
                extra_config=extra_config,
            )
        )


def test_ssd_write_policy_defaults_to_eager_and_is_opt_in_in_config_info(tmp_path):
    eager_spec = _make_spec(tmp_path / "eager", policy="eager")
    assert eager_spec.ssd_write_policy == "eager"
    eager_keys = TieringOffloadingSpec.config_info_keys(
        {"primary_backend": "native", "secondary_tiers": [{"type": "native_ssd"}]}
    )
    assert "ssd_write_policy" not in eager_keys
    assert "ssd_demotion_slot_cap" not in eager_keys
    eager_defs = TieringOffloadingSpec.build_metric_definitions(
        {"primary_backend": "native", "secondary_tiers": [{"type": "native_ssd"}]}
    )
    assert _DEMOTION_SUBMITTED not in eager_defs

    on_spec = _make_spec(tmp_path / "on", policy="on_eviction")
    assert on_spec.ssd_write_policy == "on_eviction"
    extra_config = {
        "primary_backend": "native",
        "ssd_write_policy": "on_eviction",
        "secondary_tiers": [{"type": "native_ssd"}],
    }
    on_keys = TieringOffloadingSpec.config_info_keys(extra_config)
    assert "ssd_write_policy" in on_keys and "ssd_demotion_slot_cap" in on_keys
    on_defs = TieringOffloadingSpec.build_metric_definitions(extra_config)
    for name in (
        _DEMOTION_SUBMITTED,
        _DEMOTION_COMPLETED,
        _DEMOTION_FAILED,
        _DEMOTION_DROPPED,
        _DEMOTION_RECLAIMED,
        _DEMOTION_WRITE_BYTES,
    ):
        assert isinstance(on_defs[name], OffloadingCounterMetadata)
        assert on_defs[name].labelnames == ("tier",)
    reserved = on_defs[_DEMOTION_RESERVED_SLOTS]
    assert isinstance(reserved, OffloadingGaugeMetadata)
    assert reserved.labelnames == ("tier",)

    with _open(tmp_path / "managed") as h:
        info = h.manager.config_info()
        assert info[0]["ssd_write_policy"] == "on_eviction"
        assert info[0]["ssd_demotion_slot_cap"] == 2
        assert set(info[0]) <= set(on_keys)
        assert set(info[1]) <= set(on_keys)


def test_tiering_manager_constructor_validates_ssd_write_policy(tmp_path):
    region = MagicMock()
    region.num_chunks = 2
    region.create_kv_memoryview.return_value = memoryview(
        np.zeros((2, _ROW_BYTES), dtype=np.int8)
    )
    primary = CPUPrimaryTierOffloadingManager(num_chunks=2, mmap_region=region)
    try:
        with pytest.raises(ValueError, match="ssd_write_policy"):
            TieringOffloadingManager(
                lock=threading.Lock(),
                primary_tier=primary,
                ssd_write_policy="bogus",
            )
        with pytest.raises(ValueError, match="native_ssd"):
            TieringOffloadingManager(
                lock=threading.Lock(),
                primary_tier=primary,
                ssd_write_policy="on_eviction",
            )
        # A native_ssd tier needs the native DRAM primary for on_eviction.
        spec = _make_spec(tmp_path, num_chunks=2, ssd_slots=2, policy="eager")
        tier = NativeSsdTierManager(
            offloading_spec=spec,
            parent_ctx=ParentContext(
                lock=threading.Lock(), kv_view=primary.get_kv_memoryview()
            ),
            tier_type="native_ssd",
            root_dir=str(tmp_path / "ssd"),
            ssd_bytes_to_use=2 * _ROW_BYTES,
            n_read_threads=1,
            n_write_threads=1,
            use_o_direct=False,
        )
        try:
            with pytest.raises(ValueError, match=r"native C\+\+ DRAM primary"):
                TieringOffloadingManager(
                    lock=threading.Lock(),
                    primary_tier=primary,
                    secondary_tiers=[tier],
                    ssd_write_policy="on_eviction",
                )
        finally:
            tier.shutdown()
    finally:
        primary.shutdown()
