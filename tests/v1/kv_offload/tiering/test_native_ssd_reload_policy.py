# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reload-threshold / congestion policy of the native_ssd tier.

The SSDs are only useful when promoting a contiguous prefix is cheaper than
recomputing it. These tests pin down the three decisions the tier makes before
any promotion is initiated: admit a long-enough contiguous SSD prefix, reject a
short one (recompute), and fall back to recompute while the read queue is
congested — without touching GPU/DRAM hits that precede the SSD run.
"""

import dataclasses
import threading
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_offload.tiering.test_fs_tier import (
    _BLOCK_ELEMENTS,
    _NUM_BLOCKS,
    _make_offloading_spec,
    _page_aligned_rand_tensor,
    _page_aligned_zero_tensor,
    _parent_ctx,
    key,
    make_job,
)
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
)
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.native_ssd.manager import (
    NativeKVEngine,
    NativeSsdMetrics,
    NativeSsdTierManager,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

pytestmark = pytest.mark.skipif(
    NativeKVEngine is None, reason="fs_io_C NativeKVEngine extension not built"
)


def _tier_and_tensor(tmp_path, **kwargs):
    tensor = _page_aligned_rand_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    block = view.strides[0]
    tier = NativeSsdTierManager(
        offloading_spec=_make_offloading_spec(),
        parent_ctx=_parent_ctx(view),
        tier_type="native_ssd",
        root_dir=str(tmp_path),
        ssd_bytes_to_use=4 * block,
        n_read_threads=2,
        n_write_threads=2,
        **kwargs,
    )
    return tier, tensor, block


def _ctx(req_id: str, keys, tokens_per_block: int = 64) -> ReqContext:
    return ReqContext(
        req_id=req_id,
        _offload_key_positions={
            k: tokens_per_block * (i + 1) for i, k in enumerate(keys)
        },
    )


def _store(tier: NativeSsdTierManager, keys, chunk_ids) -> None:
    tier.submit_store(make_job(1, keys, chunk_ids))
    assert tier._engine.drain(10.0)
    results = list(tier.get_finished_jobs())
    assert len(results) == 1 and results[0].success


def test_short_ssd_prefix_is_rejected_and_recomputed(tmp_path):
    tier, _, _ = _tier_and_tensor(tmp_path, min_reload_chunks=4)
    try:
        keys = [key(i) for i in range(1, 4)]
        _store(tier, keys, [0, 1, 2])
        ctx = _ctx("short", keys)

        assert tier.lookup(keys[0], ctx) is LookupResult.MISS
        decision = tier._reload_decisions["short"]
        assert decision["allow"] is False
        assert decision["run_chunks"] == 3
        assert decision["threshold_chunks"] == 4
        assert decision["reason"] == "prefix_below_threshold"
        # The decision is cached for the request: later keys stay missed and
        # no promotion is ever requested.
        assert tier.lookup(keys[1], ctx) is LookupResult.MISS
        assert tier.lookup(keys[2], ctx) is LookupResult.MISS
        assert tier._reload_allowed == 0
        assert tier._reload_rejected == 1
        assert tier._reload_rejected_chunks == 3

        stats = tier.get_stats()
        assert stats is not None
        assert stats.reduce()[NativeSsdMetrics.RELOAD_REJECTED] == 1
        assert stats.reduce()[NativeSsdMetrics.RELOAD_REJECTED_CHUNKS] == 3
    finally:
        tier.shutdown()


def test_long_enough_ssd_prefix_is_admitted(tmp_path):
    tier, _, _ = _tier_and_tensor(tmp_path, min_reload_chunks=3)
    try:
        keys = [key(i) for i in range(1, 4)]
        _store(tier, keys, [0, 1, 2])
        ctx = _ctx("long", keys)

        assert tier.lookup(keys[0], ctx) is LookupResult.HIT
        decision = tier._reload_decisions["long"]
        assert decision["allow"] is True
        assert decision["run_chunks"] == 3
        assert decision["reason"] == "allowed"
        assert tier._reload_allowed == 1
        # Every key in the admitted run is readable from the cache.
        assert tier.lookup(keys[1], ctx) is LookupResult.HIT
        assert tier.lookup(keys[2], ctx) is LookupResult.HIT
    finally:
        tier.shutdown()


def test_run_stops_at_first_ssd_miss(tmp_path):
    tier, _, _ = _tier_and_tensor(tmp_path, min_reload_chunks=1)
    try:
        keys = [key(i) for i in range(1, 4)]
        # Only key 2 is in SSD among the request's keys; key 3 is absent.
        _store(tier, [key(9), key(2), key(8)], [0, 1, 2])
        ctx = _ctx("gap", [key(1)] + keys[1:])
        # Run starts at the current key and stops at key(3) (not in SSD).
        assert tier.lookup(key(2), ctx) is LookupResult.HIT
        decision = tier._reload_decisions["gap"]
        assert decision["run_chunks"] == 1, decision
        assert decision["threshold_chunks"] == 1
        assert decision["allow"] is True
    finally:
        tier.shutdown()


def test_min_reload_tokens_converts_to_chunks(tmp_path):
    spec = _make_offloading_spec()
    spec.config = dataclasses.replace(
        spec.config,
        groups=(
            OffloadingGroupConfig(
                tokens_per_block=64,
                layer_names=tuple(f"layer{i}" for i in range(28)),
                group_id=0,
            ),
        ),
        model=OffloadingModelConfig(name="test-model", dtype="float32"),
        cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=1),
    )
    tensor = _page_aligned_rand_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    block = view.strides[0]
    tier = NativeSsdTierManager(
        offloading_spec=spec,
        parent_ctx=_parent_ctx(view),
        tier_type="native_ssd",
        root_dir=str(tmp_path),
        ssd_bytes_to_use=4 * block,
        min_reload_tokens=256,
    )
    try:
        assert tier.min_reload_chunks == 4
        keys = [key(i) for i in range(1, 4)]
        _store(tier, keys, [0, 1, 2])
        ctx = _ctx("tokens", keys)
        assert tier.lookup(keys[0], ctx) is LookupResult.MISS
        assert tier._reload_decisions["tokens"]["run_tokens"] == 192
        assert tier._reload_decisions["tokens"]["threshold_chunks"] == 4
    finally:
        tier.shutdown()


def test_congested_read_queue_falls_back_to_recompute(tmp_path):
    tier, _, _ = _tier_and_tensor(
        tmp_path, min_reload_chunks=1, max_reload_inflight_jobs=1
    )
    try:
        keys = [key(i) for i in range(1, 4)]
        _store(tier, keys, [0, 1, 2])
        tier._engine.set_io_paused(True, False)
        try:
            assert tier._engine.submit_load(999, [keys[0]], [0])
            busy = tier._engine.stats()
            assert busy["inflight_read_jobs"] == 1
            assert busy["queued_read_jobs"] == 1

            ctx = _ctx("congested", keys)
            assert tier.lookup(keys[0], ctx) is LookupResult.MISS
            decision = tier._reload_decisions["congested"]
            assert decision["reason"] == "read_queue_congested"
            assert decision["allow"] is False
        finally:
            tier._engine.set_io_paused(False, False)
        assert tier._engine.drain(10.0)
        assert len(list(tier.get_finished_jobs())) == 1

        # Once the queue drained, the next request is admitted again.
        ctx2 = _ctx("calm", keys)
        assert tier.lookup(keys[0], ctx2) is LookupResult.HIT
        assert tier._reload_decisions["calm"]["reason"] == "allowed"
    finally:
        tier.shutdown()


def test_decision_is_cleared_when_request_finishes(tmp_path):
    tier, _, _ = _tier_and_tensor(tmp_path, min_reload_chunks=4)
    try:
        keys = [key(i) for i in range(1, 4)]
        _store(tier, keys, [0, 1, 2])
        ctx = _ctx("finished", keys)
        assert tier.lookup(keys[0], ctx) is LookupResult.MISS
        assert "finished" in tier._reload_decisions
        tier.on_request_finished(ctx)
        assert "finished" not in tier._reload_decisions
        # A new request with the same id is evaluated from scratch.
        assert tier.lookup(keys[0], ctx) is LookupResult.MISS
        assert tier._reload_rejected == 2
    finally:
        tier.shutdown()


def test_gpu_dram_prefix_preserved_before_ssd_threshold(tmp_path):
    """Lookups already served by GPU/DRAM do not count against the SSD run."""
    tensor = _page_aligned_rand_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    block = view.strides[0]

    # Primary (DRAM) holds keys 1 and 2; SSD holds 1, 2 and 3.
    mock_region = MagicMock()
    mock_region.create_kv_memoryview.return_value = view
    lock = threading.Lock()
    primary = CPUPrimaryTierOffloadingManager(
        num_chunks=_NUM_BLOCKS, mmap_region=mock_region
    )
    tier = NativeSsdTierManager(
        offloading_spec=_make_offloading_spec(),
        parent_ctx=_parent_ctx(primary.get_kv_memoryview(), lock),
        tier_type="native_ssd",
        root_dir=str(tmp_path),
        ssd_bytes_to_use=4 * block,
        min_reload_chunks=2,
    )
    manager = TieringOffloadingManager(
        primary_tier=primary, secondary_tiers=[tier], lock=lock
    )
    try:
        keys = [key(i) for i in range(1, 4)]
        ctx = _ctx("mixed", keys)
        manager.on_new_request(ctx)
        # Populate DRAM with keys 1 and 2 (bypassing the tiering cascade so
        # the test controls the SSD contents), and SSD with all three.
        out = primary.prepare_store(keys[:2], ctx, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and out.keys_to_store == keys[:2]
        primary.complete_store(
            keys[:2], ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
        )
        _store(tier, keys, [0, 1, 2])

        # DRAM hits short-circuit before the SSD lookup.
        assert manager.lookup(keys[0], ctx) is LookupResult.HIT
        assert manager.lookup(keys[1], ctx) is LookupResult.HIT

        # At key 3 the SSD run is only one chunk (< 2): the SSD tier returns
        # MISS for the request, but keys 1 and 2 remain readable in DRAM.
        assert manager.lookup(keys[2], ctx) is LookupResult.MISS
        assert manager._pending_load_submissions == {}
        assert manager.lookup(keys[0], ctx) is LookupResult.HIT
        assert manager.lookup(keys[1], ctx) is LookupResult.HIT
    finally:
        tier.shutdown()
        manager.shutdown()


def test_threshold_checked_before_promotion_is_initiated(tmp_path):
    """No promotion is queued for a rejected SSD prefix."""
    tensor = _page_aligned_rand_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)
    view = memoryview(tensor.numpy())
    block = view.strides[0]

    mock_region = MagicMock()
    mock_region.create_kv_memoryview.return_value = view
    lock = threading.Lock()
    primary = CPUPrimaryTierOffloadingManager(
        num_chunks=_NUM_BLOCKS, mmap_region=mock_region
    )
    tier = NativeSsdTierManager(
        offloading_spec=_make_offloading_spec(),
        parent_ctx=_parent_ctx(primary.get_kv_memoryview(), lock),
        tier_type="native_ssd",
        root_dir=str(tmp_path),
        ssd_bytes_to_use=4 * block,
        min_reload_chunks=3,
    )
    manager = TieringOffloadingManager(
        primary_tier=primary, secondary_tiers=[tier], lock=lock
    )
    try:
        keys = [key(i) for i in range(1, 4)]
        _store(tier, keys, [0, 1, 2])
        # A 2-chunk SSD run is below the 3-chunk threshold: recompute.
        ctx = _ctx("reject", keys[:2])
        manager.on_new_request(ctx)

        for k in keys[:2]:
            assert manager.lookup(k, ctx) is LookupResult.MISS
        assert manager._pending_load_submissions == {}
        assert not tier._reload_decisions["reject"]["allow"]
        assert tier._reload_decisions["reject"]["run_chunks"] == 2

        # A request whose SSD run meets the threshold initiates a promotion.
        ctx2 = _ctx("admit", keys)
        manager.on_new_request(ctx2)
        for k in keys:
            assert manager.lookup(k, ctx2) is LookupResult.HIT_PENDING
        assert tier._reload_decisions["admit"]["allow"] is True
        pending = manager._pending_load_submissions
        assert pending and 0 in pending
        assert pending[0]["admit"].keys == keys

        schedule_ctx = ScheduleEndContext(
            new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=[]
        )
        manager.on_schedule_end(schedule_ctx)
        assert tier._engine.drain(10.0)
        # The submitted promotion runs to completion on the C++ engine; the
        # manager only consumes its result at its next polling point.
        finished = list(tier.get_finished_jobs())
        assert len(finished) == 1 and finished[0].success
    finally:
        tier.shutdown()
        manager.shutdown()


def test_qwen3_default_threshold_matches_measured_crossover(tmp_path):
    """Validated Qwen3-0.6B reloads from 5K tokens only; 0 restores always."""
    from tests.v1.kv_offload.tiering.test_native_ssd_tier import (
        _QWEN3_MODEL,
        _QWEN3_SLOT_BYTES,
        _offloading_config,
    )

    spec = TieringOffloadingSpec(_offloading_config())
    assert spec.num_chunks == 4
    for min_tokens, expected_tokens in ((None, 5120), (0, 0)):
        root = tmp_path / ("default" if min_tokens is None else "always")
        tensor = _page_aligned_zero_tensor(4, _QWEN3_SLOT_BYTES, torch.uint8)
        kwargs = {} if min_tokens is None else {"min_reload_tokens": min_tokens}
        tier = NativeSsdTierManager(
            offloading_spec=spec,
            parent_ctx=_parent_ctx(memoryview(tensor.numpy())),
            tier_type="native_ssd",
            root_dir=str(root),
            ssd_bytes_to_use=4 * _QWEN3_SLOT_BYTES,
            use_o_direct=False,
            **kwargs,
        )
        try:
            assert tier.layout_info["validated_qwen3_0_6b"] is True
            assert tier.layout_info["model"] == _QWEN3_MODEL
            assert tier.layout_info["tokens_per_block"] == 64
            assert tier.min_reload_tokens == expected_tokens
            if min_tokens is None:
                assert tier.min_reload_chunks == 80
                assert tier.config_info()["native_ssd_min_reload_tokens"] == "5120"

            keys = [key(i) for i in range(1, 3)]
            _store(tier, keys, [0, 1])
            ctx = _ctx("qwen-short", keys)
            result = tier.lookup(keys[0], ctx)
            if min_tokens is None:
                assert result is LookupResult.MISS
                decision = tier._reload_decisions["qwen-short"]
                assert decision["reason"] == "prefix_below_threshold"
                # 2 chunks x 64 tokens = 128 measured tokens, far below 5K.
                assert decision["run_tokens"] == 128
                assert decision["threshold_chunks"] == 80
            else:
                assert result is LookupResult.HIT
        finally:
            tier.shutdown()
