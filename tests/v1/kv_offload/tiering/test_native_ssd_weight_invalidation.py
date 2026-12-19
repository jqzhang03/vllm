# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-update invalidation of the persistent native_ssd tier.

A same-weight cache reset clears only the primary (DRAM) tier and keeps the
SSD index so later requests can reload. Committing new weights must instead
drop the SSD index after draining and consuming every in-flight job, and the
old completions must not be able to republish an entry. These tests pin down
both paths through the tiering manager, whose reset and invalidation sequence
EngineCore drives from ``finish_weight_update``.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.v1.kv_offload.tiering.test_fs_tier import (
    _BLOCK_ELEMENTS,
    _make_offloading_spec,
    _page_aligned_rand_tensor,
    _parent_ctx,
    key,
    make_job,
)
from vllm.v1.kv_offload.base import (
    LookupResult,
    Medium,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.native_ssd.manager import (
    NativeKVEngine,
    NativeSsdTierManager,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

pytestmark = pytest.mark.skipif(
    NativeKVEngine is None, reason="fs_io_C NativeKVEngine extension not built"
)


def _ctx(req_id: str, keys) -> ReqContext:
    return ReqContext(
        req_id=req_id,
        _offload_key_positions={k: 64 * (i + 1) for i, k in enumerate(keys)},
    )


def _make_managed_tier(
    tmp_path, manager_lock, *, enable_kv_events: bool = False, **tier_kwargs
):
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    block = view.strides[0]
    mock_region = MagicMock()
    mock_region.create_kv_memoryview.return_value = view
    primary = CPUPrimaryTierOffloadingManager(num_chunks=4, mmap_region=mock_region)
    tier = NativeSsdTierManager(
        offloading_spec=_make_offloading_spec(enable_kv_cache_events=enable_kv_events),
        parent_ctx=_parent_ctx(primary.get_kv_memoryview(), manager_lock),
        tier_type="native_ssd",
        root_dir=str(tmp_path),
        ssd_bytes_to_use=4 * block,
        n_read_threads=1,
        n_write_threads=1,
        use_o_direct=False,
        enable_kv_events=enable_kv_events,
        locality="LOCAL",
        **tier_kwargs,
    )
    manager = TieringOffloadingManager(
        primary_tier=primary, secondary_tiers=[tier], lock=manager_lock
    )
    return manager, primary, tier, tensor, block


def _schedule_end(manager: TieringOffloadingManager) -> None:
    manager.on_schedule_end(
        ScheduleEndContext(new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=())
    )


def _settle(manager: TieringOffloadingManager, tier: NativeSsdTierManager) -> None:
    """Let submitted tier jobs finish, then let the manager reap the results."""
    _schedule_end(manager)
    assert tier.engine.drain(5.0) is True
    _schedule_end(manager)


def _store(manager, tier, keys, req_id="seed"):
    ctx = _ctx(req_id, keys)
    manager.on_new_request(ctx)
    out = manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert out is not None and out.keys_to_store == keys
    chunk_ids = [int(c) for c in out.store_spec.chunk_ids]
    manager.complete_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
    _settle(manager, tier)
    return ctx, chunk_ids


def test_same_weight_reset_preserves_ssd_index_and_data(tmp_path, manager_lock):
    """A same-weight reset clears only the primary tier: the SSD index, its
    data and the cached reload decision survive, and the prefix reloads."""
    manager, primary, tier, tensor, block = _make_managed_tier(
        tmp_path, manager_lock, min_reload_chunks=1
    )
    keys = [key(1), key(2)]
    try:
        seed, chunk_ids = _store(manager, tier, keys)
        expected = [tensor[c].numpy().tobytes() for c in chunk_ids]
        manager.on_request_finished(seed)

        reader = _ctx("reader", keys)
        manager.on_new_request(reader)
        manager.reset_cache()
        manager.on_reset_flushed()

        assert primary.lookup(keys[0], reader) is LookupResult.MISS
        assert tier.lookup(keys[0], reader) is LookupResult.HIT
        assert "reader" in tier._reload_decisions
        assert tier.engine.stats()["ready_slots"] == 2

        assert [manager.lookup(k, reader) for k in keys] == [
            LookupResult.HIT_PENDING
        ] * 2
        _settle(manager, tier)
        assert [manager.lookup(k, reader) for k in keys] == [LookupResult.HIT] * 2

        sources = manager.commit_hits(keys, reader)
        assert sources == dict.fromkeys(keys, CacheHitSource.DISK)
        load_spec = manager.prepare_load(keys, reader)
        loaded_ids = [int(c) for c in load_spec.chunk_ids]
        assert [tensor[c].numpy().tobytes() for c in loaded_ids] == expected
        manager.complete_load(keys, reader)
        manager.on_request_finished(reader)
        assert not manager.has_pending_work()
    finally:
        manager.shutdown()
        tier.shutdown()


def test_weight_invalidation_forces_recompute_of_same_prefix(tmp_path, manager_lock):
    """After a weight update the old SSD prefix is gone: lookup misses without
    a load job, and the same keys only become reusable after recomputation."""
    manager, primary, tier, tensor, block = _make_managed_tier(
        tmp_path, manager_lock, min_reload_chunks=1
    )
    keys = [key(1), key(2)]
    try:
        seed, chunk_ids = _store(manager, tier, keys)
        old_bytes = [tensor[c].numpy().tobytes() for c in chunk_ids]
        manager.on_request_finished(seed)

        reader = _ctx("reader", keys)
        manager.on_new_request(reader)
        assert tier.lookup(keys[0], reader) is LookupResult.HIT
        assert tier._reload_decisions["reader"]["allow"] is True

        # What EngineCore.finish_weight_update does: reset local caches and the
        # connector, then drop the persistent tier state.
        manager.reset_cache()
        manager.on_reset_flushed()
        manager.invalidate_persistent_cache()

        assert tier._reload_decisions == {}
        assert tier.engine.lookup(keys[0]) is False
        stats = tier.engine.stats()
        assert stats["ready_slots"] == 0 and stats["resident_bytes"] == 0
        assert stats["load_jobs"] == 0

        # The same token prefix now misses and recomputes; no promotion starts.
        assert manager.lookup(keys[0], reader) is LookupResult.MISS
        assert tier._reload_decisions["reader"]["allow"] is False
        assert tier.engine.stats()["load_jobs"] == 0
        assert tier.engine.stats()["ready_slots"] == 0

        # Recompute the same keys with new-weight bytes and store them again.
        for i, c in enumerate(chunk_ids):
            tensor[c].fill_(float(i + 1))
        recomputed = _ctx("recomputed", keys)
        manager.on_new_request(recomputed)
        out = manager.prepare_store(keys, recomputed, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == keys
        new_chunk_ids = [int(c) for c in out.store_spec.chunk_ids]
        new_bytes = [tensor[c].numpy().tobytes() for c in new_chunk_ids]
        assert new_bytes != old_bytes
        manager.complete_store(keys, recomputed, trigger=StoreTrigger.ON_COMPUTE)
        _settle(manager, tier)
        assert tier.engine.lookup(keys[0]) is True
        assert tier.engine.stats()["ready_slots"] == 2
        manager.on_request_finished(recomputed)

        # A same-weight reset drops the new DRAM copies; a fresh request can
        # then promote the recomputed prefix from SSD again.
        manager.reset_cache()
        manager.on_reset_flushed()
        after = _ctx("after", keys)
        manager.on_new_request(after)
        assert [manager.lookup(k, after) for k in keys] == [
            LookupResult.HIT_PENDING
        ] * 2
        _settle(manager, tier)
        assert [manager.lookup(k, after) for k in keys] == [LookupResult.HIT] * 2
        load_spec = manager.prepare_load(keys, after)
        loaded_ids = [int(c) for c in load_spec.chunk_ids]
        assert [tensor[c].numpy().tobytes() for c in loaded_ids] == new_bytes
        manager.complete_load(keys, after)
        manager.on_request_finished(after)
        manager.on_request_finished(reader)
        assert not manager.has_pending_work()
    finally:
        manager.shutdown()
        tier.shutdown()


def test_invalidation_consumes_unpolled_completion_without_republishing(
    tmp_path, manager_lock
):
    """The old store finished in the engine, but its completion was not polled
    yet. Invalidation drains and consumes it before clear_index(), so neither
    the result nor its stored event can publish the invalidated key later."""
    manager, primary, tier, tensor, block = _make_managed_tier(
        tmp_path, manager_lock, min_reload_chunks=1, enable_kv_events=True
    )
    keys = [key(1), key(2)]
    ctx = _ctx("store", keys)
    try:
        manager.on_new_request(ctx)
        out = manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == keys
        manager.complete_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)

        # The store reached the engine and finished, but the scheduler has not
        # polled its completion yet when the weight update arrives.
        assert tier.engine.drain(5.0) is True
        stats = tier.engine.stats()
        assert stats["pending_write_jobs"] == 0
        assert stats["inflight_write_jobs"] == 1
        assert tier.engine.lookup(keys[0]) is True
        assert len(tier._store_jobs) == 1 and len(manager._jobs) == 1

        manager.invalidate_persistent_cache()

        assert manager._jobs == {}
        assert not manager._deferred_releases
        assert not tier._store_jobs
        assert not list(tier.get_finished_jobs())
        assert tier.events == []
        assert [e for e in manager.take_events() if e.medium is Medium.STORAGE] == []
        stats = tier.engine.stats()
        assert stats["ready_slots"] == 0 and stats["resident_bytes"] == 0
        assert stats["inflight_write_jobs"] == 0
        assert tier.engine.lookup(keys[0]) is False

        # No old completion can replay the invalidated entries: after the old
        # request's DRAM copy is reset too, the same prefix is a MISS.
        manager.on_request_finished(ctx)
        manager.reset_cache()
        manager.on_reset_flushed()
        assert not list(tier.get_finished_jobs())
        reader = _ctx("reader", keys)
        manager.on_new_request(reader)
        loads_before = tier.engine.stats()["load_jobs"]
        assert manager.lookup(keys[0], reader) is LookupResult.MISS
        assert tier.engine.stats()["load_jobs"] == loads_before
        assert tier.engine.stats()["ready_slots"] == 0
        manager.on_request_finished(reader)
        assert not manager.has_pending_work()
    finally:
        manager.shutdown()
        tier.shutdown()


def test_invalidation_clears_every_secondary_tier(tmp_path, manager_lock):
    """Every secondary tier is drained, consumed and invalidated, not just the
    first; a manager without secondary tiers treats it as a no-op."""
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    block = view.strides[0]
    mock_region = MagicMock()
    mock_region.create_kv_memoryview.return_value = view
    primary = CPUPrimaryTierOffloadingManager(num_chunks=4, mmap_region=mock_region)
    tiers = [
        NativeSsdTierManager(
            offloading_spec=_make_offloading_spec(),
            parent_ctx=_parent_ctx(primary.get_kv_memoryview(), manager_lock),
            tier_type="native_ssd",
            root_dir=str(tmp_path / name),
            ssd_bytes_to_use=4 * block,
            n_read_threads=1,
            n_write_threads=1,
            use_o_direct=False,
            min_reload_chunks=1,
        )
        for name in ("ssd-a", "ssd-b")
    ]
    manager = TieringOffloadingManager(
        primary_tier=primary, secondary_tiers=tiers, lock=manager_lock
    )
    keys = [key(1), key(2)]
    try:
        ctx = _ctx("seed", keys)
        manager.on_new_request(ctx)
        out = manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == keys
        manager.complete_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
        _schedule_end(manager)
        for tier in tiers:
            assert tier.engine.drain(5.0) is True
        _schedule_end(manager)
        manager.on_request_finished(ctx)

        reader = _ctx("reader", keys)
        for tier in tiers:
            assert tier.engine.lookup(keys[0]) is True
            assert tier.lookup(keys[0], reader) is LookupResult.HIT
            assert "reader" in tier._reload_decisions

        manager.reset_cache()
        manager.on_reset_flushed()
        manager.invalidate_persistent_cache()

        for tier in tiers:
            assert tier.engine.lookup(keys[0]) is False
            assert tier.engine.stats()["ready_slots"] == 0
            assert tier._reload_decisions == {}
        fresh = _ctx("fresh", keys)
        manager.on_new_request(fresh)
        assert manager.lookup(keys[0], fresh) is LookupResult.MISS
        manager.on_request_finished(fresh)
        assert not manager.has_pending_work()
    finally:
        manager.shutdown()
        for tier in tiers:
            tier.shutdown()


def test_invalidation_without_secondary_tiers_is_a_noop(tmp_path, manager_lock):
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    mock_region = MagicMock()
    mock_region.create_kv_memoryview.return_value = view
    primary = CPUPrimaryTierOffloadingManager(num_chunks=4, mmap_region=mock_region)
    manager = TieringOffloadingManager(
        primary_tier=primary, secondary_tiers=[], lock=manager_lock
    )
    try:
        manager.invalidate_persistent_cache()
        assert not manager.has_pending_work()
    finally:
        manager.shutdown()


def test_tier_invalidation_clears_index_reload_decisions_and_events(tmp_path):
    """The native_ssd hook clears its durable index, cached reload decisions
    and queued old-weight events without truncating the slot file."""
    tensor = _page_aligned_rand_tensor(4, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    block = view.strides[0]
    tier = NativeSsdTierManager(
        offloading_spec=_make_offloading_spec(enable_kv_cache_events=True),
        parent_ctx=_parent_ctx(view),
        tier_type="native_ssd",
        root_dir=str(tmp_path),
        ssd_bytes_to_use=4 * block,
        n_read_threads=1,
        n_write_threads=1,
        use_o_direct=False,
        min_reload_chunks=1,
        enable_kv_events=True,
        locality="LOCAL",
    )
    keys = [key(1), key(2)]
    try:
        tier.submit_store(make_job(1, keys, [0, 1]))
        assert tier.engine.drain(5.0) is True
        [stored] = list(tier.get_finished_jobs())
        assert stored.success is True
        assert len(tier.events) == 1
        file_size = len(Path(tier.slot_file).read_bytes())

        ctx = _ctx("r", keys)
        assert [tier.lookup(k, ctx) for k in keys] == [LookupResult.HIT] * 2
        assert tier._reload_decisions["r"]["allow"] is True

        tier.invalidate_persistent_cache()

        assert tier.engine.lookup(keys[0]) is False
        stats = tier.engine.stats()
        assert stats["ready_slots"] == 0 and stats["resident_bytes"] == 0
        assert stats["pending_write_jobs"] == 0 and stats["inflight_write_jobs"] == 0
        assert tier._reload_decisions == {}
        assert tier.events == []
        assert [tier.lookup(k, ctx) for k in keys] == [LookupResult.MISS] * 2
        assert list(tier.get_finished_jobs()) == []
        assert list(tier.take_events()) == []
        # The preallocated file is kept; only the index was dropped.
        assert len(Path(tier.slot_file).read_bytes()) == file_size
    finally:
        tier.shutdown()
