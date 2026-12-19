# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity and divergence guards for the P2 C++ logical GPU block pool prototype.

The C++ pool is a new, separate extension module
(``vllm/native_kv_block_pool_C.abi3.so``, built by
``cache/p2/build_native_block_pool.sh``); it is not wired into production
Scheduler/KVCacheManager/Coordinator code.  These tests are CPU-only and
compare it against the frozen Python contract from
``tests/v1/core/test_block_pool_trace.py``: the full 40-row Qwen3 trace plus
targeted guards for duplicate-hash eviction order, touch, reset no-op,
outbox ordering, null-block handling and startup validation.
"""

import copy
import json

import pytest

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    BlockStored,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_block_hash,
    init_none_hash,
    maybe_convert_block_hash,
)
from vllm.v1.core.native_block_pool import (
    NativeBlockPool,
    UnsupportedNativePoolConfig,
    diff_trace_rows,
    load_native_block_pool_module,
    run_native_qwen3_trace,
    trace_to_json,
    validate_native_pool_support,
)

from .test_block_pool_trace import (
    BLOCK_SIZE,
    GOLDEN_TRACE,
    MAX_IN_FLIGHT_TOKENS,
    MAX_MODEL_LEN,
    NUM_GPU_BLOCKS,
    make_qwen3_kv_cache_config,
    make_qwen3_manager,
    make_request,
    run_qwen3_trace,
)
from .test_block_pool_trace import trace_to_json as py_trace_to_json

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _deterministic_none_hash():
    init_none_hash(sha256)


@pytest.fixture(scope="module", autouse=True)
def _require_native_extension():
    # The prototype .so is built out-of-tree (no CMake wiring yet).  Skip with
    # an actionable reason only when the artifact is absent; locally it must
    # load and the parity assertions below must run, not skip.
    try:
        load_native_block_pool_module()
    except ImportError as exc:  # pragma: no cover - artifact missing
        pytest.skip(
            "vllm.native_kv_block_pool_C is not built; run "
            f"cache/p2/build_native_block_pool.sh ({exc})"
        )


def _make_small_pool(num_gpu_blocks: int = 8) -> NativeBlockPool:
    return NativeBlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=True,
        hash_block_size=BLOCK_SIZE,
        enable_kv_cache_events=True,
        block_size=BLOCK_SIZE,
        num_hash_lookahead_tokens=0,
    )


def _py_hash_index(pool) -> dict[bytes, list[int]]:
    """Reference snapshot of BlockPool.cached_block_hash_to_block."""
    cache = pool.cached_block_hash_to_block
    out: dict[bytes, list[int]] = {}
    for key, primary in cache._cache.items():
        ids = [primary]
        dups = cache._dup_ids.get(key)
        if dups:
            ids.extend(block_id for block_id in dups if block_id != primary)
        out[bytes(get_block_hash(key))] = ids
    return out


def _types(events) -> list[str]:
    return [type(event).__name__ for event in events]


# ---------------------------------------------------------------------------
# Full trace parity
# ---------------------------------------------------------------------------


def test_native_extension_is_separate_abi3_module():
    module = load_native_block_pool_module()
    assert module.__name__ == "vllm.native_kv_block_pool_C"
    assert module.__file__.endswith("native_kv_block_pool_C.abi3.so")
    assert "fs_io_C" not in module.__file__
    assert hasattr(module, "NativeBlockPool")
    pool = _make_small_pool(4)
    assert pool.num_gpu_blocks == 4
    assert pool.block_size == BLOCK_SIZE
    assert pool.hash_block_size == BLOCK_SIZE
    assert pool.get_num_free_blocks() == 3
    assert pool.get_usage() == 0.0


def test_qwen3_trace_parity_with_native_pool():
    py_trace = run_qwen3_trace()
    py_rows = [row.as_dict() for row in py_trace.rows]
    # Guard: the golden still describes the live Python baseline.
    assert py_rows == GOLDEN_TRACE

    manager = py_trace.manager
    coordinator = manager.coordinator
    assert type(coordinator).__name__ == "UnitaryKVCacheCoordinator"
    single = coordinator.single_type_managers[0]
    init_meta = {
        "kv_cache_groups": len(manager.kv_cache_config.kv_cache_groups),
        "coordinator": type(coordinator).__name__,
        "manager": type(single).__name__,
    }

    requests = {
        "A": make_request("A", 0, 1, 2, 3),
        "B": make_request("B", 0, 1, 2, 3, 4, 5),
        "C": make_request("C", 0, 1, 2, 3, 4, 5, 6, 7),
        "D": make_request("D", 0, 1),
        "R": make_request("R", 0, 1, 2, 3),
    }
    native_trace = run_native_qwen3_trace(
        requests,
        num_gpu_blocks=NUM_GPU_BLOCKS,
        block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        init_meta=init_meta,
    )
    native_rows = [row.as_dict() for row in native_trace.rows]

    diffs = diff_trace_rows(native_rows, GOLDEN_TRACE)
    assert not diffs, "\n".join(diffs)
    assert native_rows == GOLDEN_TRACE
    assert len(native_rows) == len(py_rows) == 40
    assert [row["op"] for row in native_rows].count("alloc") == 8
    assert [row["op"] for row in native_rows].count("free") == 5
    assert [row["op"] for row in native_rows].count("take_events") == 8

    # Same request hashes/labels as the Python baseline (first-seen h0..h7).
    assert native_trace._labels == py_trace._labels
    assert native_trace._external_labels == py_trace._external_labels
    assert len(native_trace._labels) == 8

    # Cross-language JSON stability: identical to the Python trace rendering.
    assert json.loads(trace_to_json(native_trace)) == native_rows
    assert trace_to_json(native_trace) == py_trace_to_json(py_trace)


def test_diff_trace_rows_reports_injected_divergence():
    py_trace = run_qwen3_trace()
    assert diff_trace_rows(py_trace.rows, GOLDEN_TRACE) == []

    # Mutate one state field (free-queue order) and one result field (lookup).
    mutated = copy.deepcopy(GOLDEN_TRACE)
    free_row = next(i for i, row in enumerate(mutated) if row["op"] == "free")
    mutated[free_row]["state"]["free"] = list(
        reversed(mutated[free_row]["state"]["free"])
    )
    lookup_row = next(
        i for i, row in enumerate(mutated) if row["op"] == "lookup_prefix"
    )
    mutated[lookup_row]["result"]["num_tokens"] += BLOCK_SIZE

    diffs = diff_trace_rows(py_trace.rows, mutated)
    assert any(f"row {free_row}" in d and "state mismatch" in d for d in diffs), diffs
    assert any(f"row {lookup_row}" in d and "result mismatch" in d for d in diffs), (
        diffs
    )

    # Swapping two eviction events must be reported as a result mismatch.
    evict_events_row = next(
        i
        for i, row in enumerate(mutated)
        if row["op"] == "take_events"
        and len(row["result"]) == 7
        and all(e["kind"] == "BlockRemoved" for e in row["result"])
    )
    events = mutated[evict_events_row]["result"]
    events[0], events[1] = events[1], events[0]
    diffs = diff_trace_rows(py_trace.rows, mutated)
    assert any(
        f"row {evict_events_row}" in d and "result mismatch" in d for d in diffs
    ), diffs

    # A truncated trace is reported first, not silently zipped.
    short_diffs = diff_trace_rows(py_trace.rows[:-1], GOLDEN_TRACE)
    assert short_diffs and short_diffs[0].startswith("row count mismatch")


# ---------------------------------------------------------------------------
# Explicit divergence guards
# ---------------------------------------------------------------------------


def test_duplicate_hash_eviction_promotes_oldest_duplicate_and_matches_python():
    """Three physical blocks share one hash; eviction order must match Python."""
    request_a = make_request("a", 0)
    request_b = make_request("b", 0)
    request_c = make_request("c", 0)
    h = bytes(request_a.block_hashes[0])
    assert request_a.block_hashes == request_b.block_hashes
    assert request_b.block_hashes == request_c.block_hashes
    external = maybe_convert_block_hash(request_a.block_hashes[0])

    pool = _make_small_pool(8)
    manager = make_qwen3_manager(num_gpu_blocks=8)
    py_pool = manager.block_pool

    def py_cache(request, block_id: int, py_pool=py_pool) -> None:
        py_pool.cache_full_blocks(
            request=request,
            blocks=[py_pool.blocks[block_id]],
            num_cached_blocks=0,
            num_full_blocks=1,
            block_size=BLOCK_SIZE,
            kv_cache_group_id=0,
        )

    # Cache the same one-block hash on blocks 1, 2 and 3.
    for index, (request, block_id) in enumerate(
        [(request_a, 1), (request_b, 2), (request_c, 3)]
    ):
        assert pool.get_new_blocks(1) == [block_id]
        assert [b.block_id for b in py_pool.get_new_blocks(1)] == [block_id]
        pool.cache_full_blocks(request, [block_id], 0, 1, BLOCK_SIZE, 0)
        py_cache(request, block_id)
        # Duplicates never replace the primary (first inserted, block 1).
        assert pool.get_cached_block(h, [0]) == [1]
        assert _py_hash_index(py_pool) == pool.hash_index()
        if index == 0:
            assert pool.hash_index() == {h: [1]}
        elif index == 1:
            assert pool.hash_index() == {h: [1, 2]}
        else:
            assert pool.hash_index() == {h: [1, 2, 3]}
        assert [type(e) for e in pool.take_events()] == [BlockStored]
        assert py_pool.take_events()[0].block_hashes == [external]
        pool.new_step_starts()
        py_pool.new_step_starts()
        pool.free_blocks([block_id])
        py_pool.free_blocks([py_pool.blocks[block_id]])

    assert pool.free_order() == [4, 5, 6, 7, 1, 2, 3]
    assert _py_hash_index(py_pool) == pool.hash_index() == {h: [1, 2, 3]}
    assert pool.get_cached_block(h, [0]) == [1]

    # Evicting the primary promotes the oldest duplicate (2).
    pool.evict_blocks([1])
    py_pool.evict_blocks({1})
    assert pool.hash_index() == _py_hash_index(py_pool) == {h: [2, 3]}
    assert pool.get_cached_block(h, [0]) == [2]
    assert pool.last_outbox == [
        {"kind": "evicted", "block_id": 1},
        {"kind": "hash_removed", "block_id": 1, "hash": h, "group_idx": 0},
    ]
    events = pool.take_events()
    assert _types(events) == ["BlockRemoved"]
    assert events[0].block_hashes == [external]
    assert events[0].group_idx == 0 and events[0].medium == MEDIUM_GPU
    assert [e.block_hashes for e in py_pool.take_events()] == [[external]]
    # Eviction never moves the block in the free queue.
    assert pool.free_order() == [4, 5, 6, 7, 1, 2, 3]

    # Removing a non-primary duplicate keeps the primary first.
    pool.evict_blocks([3])
    py_pool.evict_blocks({3})
    assert pool.hash_index() == _py_hash_index(py_pool) == {h: [2]}
    assert pool.get_cached_block(h, [0]) == [2]
    pool.take_events()
    py_pool.take_events()

    # Removing the last block drops the hash key entirely (no stale primary).
    pool.evict_blocks([2])
    py_pool.evict_blocks({2})
    assert pool.hash_index() == _py_hash_index(py_pool) == {}
    assert pool.get_cached_block(h, [0]) is None
    assert _types(pool.take_events()) == ["BlockRemoved"]
    assert py_pool.get_cached_block(request_a.block_hashes[0], [0]) is None


def test_touch_removes_from_free_queue_and_keeps_refcounts():
    pool = _make_small_pool(6)
    request = make_request("r", 0, 1)
    h0, h1 = (bytes(h) for h in request.block_hashes)

    assert pool.get_new_blocks(2) == [1, 2]
    pool.cache_full_blocks(request, [1, 2], 0, 2, BLOCK_SIZE, 0)
    assert _types(pool.take_events()) == ["BlockStored"]
    pool.new_step_starts()
    pool.free_blocks([2, 1])  # cached -> append (LRU tail)
    assert pool.free_order() == [3, 4, 5, 2, 1]
    assert pool.get_num_free_blocks() == 5
    assert pool.get_usage() == pytest.approx(1 - 5 / 5)

    # Touching block 1 takes it out of the middle of the free queue.
    pool.touch([1])
    assert pool.last_outbox == [{"kind": "accessed", "block_id": 1}]
    assert pool.ref_count(1) == 1
    assert pool.free_order() == [3, 4, 5, 2]
    assert pool.get_num_free_blocks() == 4
    assert pool.get_usage() == pytest.approx(1 - 4 / 5)
    # Queue [3, 4, 5, 2]: three leading uncached blocks, then cached block 2.
    assert pool.get_num_uncached_free_blocks(10) == 3

    # A second touch only bumps ref_cnt; the block stays out of the queue.
    pool.touch([1])
    assert pool.ref_count(1) == 2
    assert pool.free_order() == [3, 4, 5, 2]
    assert pool.last_outbox == [{"kind": "accessed", "block_id": 1}]

    # refs 2 -> 1 -> 0: only the last free appends to the cached LRU tail.
    pool.free_blocks([1])
    assert pool.ref_count(1) == 1
    assert pool.free_order() == [3, 4, 5, 2]
    pool.free_blocks([1])
    assert pool.ref_count(1) == 0
    assert pool.free_order() == [3, 4, 5, 2, 1]
    assert pool.get_num_free_blocks() == 5

    # Touching a cached block does not drop its hash; lookups still hit.
    assert pool.get_cached_block(h0, [0]) == [1]
    assert pool.get_cached_block(h1, [0]) == [2]
    # Null block touch is a no-op (refcount not maintained, no outbox).
    pool.touch([0])
    assert pool.ref_count(0) == 0
    assert pool.last_outbox == []


def test_reset_prefix_cache_noop_while_used_then_clears_queue():
    pool = _make_small_pool(5)
    request = make_request("r", 0, 1)
    assert pool.get_new_blocks(2) == [1, 2]
    pool.cache_full_blocks(request, [1, 2], 0, 2, BLOCK_SIZE, 0)
    pool.take_events()

    before = (
        pool.free_order(),
        pool.hash_index(),
        pool.refs(),
        pool.unmaterialized_ids(),
    )
    # Used blocks: reset returns False and is a strict no-op (no outbox/event).
    assert pool.reset_prefix_cache() is False
    assert pool.last_outbox == []
    assert pool.take_events() == []
    assert (
        pool.free_order(),
        pool.hash_index(),
        pool.refs(),
        pool.unmaterialized_ids(),
    ) == before
    assert pool.get_cached_block(bytes(request.block_hashes[0]), [0]) == [1]

    pool.new_step_starts()
    pool.free_blocks([2, 1])
    queue_before = pool.free_order()
    assert queue_before == [3, 4, 2, 1]
    assert pool.unmaterialized_ids() == []

    # Only null used now: reset clears hashes/state, preserves queue order.
    assert pool.reset_prefix_cache() is True
    assert pool.last_outbox == [{"kind": "all_blocks_cleared"}]
    assert pool.free_order() == queue_before
    assert pool.hash_index() == {}
    assert pool.unmaterialized_ids() == []
    for block_id in (1, 2, 3, 4):
        info = pool.block_info(block_id)
        assert info["has_hash"] is False
        assert info["hash"] == b""
        assert info["hash_num_tokens"] == 0
    assert pool.get_cached_block(bytes(request.block_hashes[0]), [0]) is None
    events = pool.take_events()
    assert _types(events) == ["AllBlocksCleared"]
    assert pool.take_events() == []

    # Allocation resumes from the preserved queue head.
    assert pool.get_new_blocks(2) == [3, 4]
    assert pool.get_num_free_blocks() == 2


def test_outbox_orders_removed_hashes_before_allocations_and_stored_batches():
    pool = _make_small_pool(5)
    request_a = make_request("A", 0, 1)
    request_d = make_request("D", 0, 1)
    h0, h1 = (bytes(h) for h in request_a.block_hashes)

    assert pool.get_new_blocks(2) == [1, 2]
    assert pool.last_outbox == [
        {"kind": "allocated", "block_id": 1},
        {"kind": "allocated", "block_id": 2},
    ]
    pool.cache_full_blocks(request_a, [1, 2], 0, 2, BLOCK_SIZE, 0)
    assert [
        (r["kind"], r["block_id"], r["batch_index"], r["batch_size"])
        for r in pool.last_outbox
    ] == [
        ("hash_stored", 1, 0, 2),
        ("hash_stored", 2, 1, 2),
    ]
    assert pool.last_outbox[0]["hash"] == h0
    assert pool.last_outbox[0]["parent_hash"] is None
    assert pool.last_outbox[0]["num_hash_tokens"] == BLOCK_SIZE
    assert pool.last_outbox[0]["batch_id"] == 0
    assert pool.last_outbox[1]["hash"] == h1
    assert pool.last_outbox[1]["parent_hash"] is None
    assert pool.last_outbox[1]["num_hash_tokens"] == 2 * BLOCK_SIZE
    stored = pool.take_events()
    assert _types(stored) == ["BlockStored"]
    assert stored[0].block_hashes == [
        maybe_convert_block_hash(h) for h in request_a.block_hashes
    ]
    assert stored[0].kv_cache_spec_kind == "full_attention"
    assert stored[0].kv_cache_spec_sliding_window is None
    assert stored[0].extra_keys == [None, None]

    pool.new_step_starts()
    pool.free_blocks([2, 1])
    assert pool.free_order() == [3, 4, 2, 1]
    assert pool.last_outbox == []

    # Re-cache the same two hashes on fresh blocks 3, 4 (duplicates).
    assert pool.get_new_blocks(2) == [3, 4]
    pool.cache_full_blocks(request_d, [3, 4], 0, 2, BLOCK_SIZE, 0)
    assert [r["batch_id"] for r in pool.last_outbox] == [1, 1]
    assert pool.hash_index() == {h0: [1, 3], h1: [2, 4]}
    assert _types(pool.take_events()) == ["BlockStored"]
    pool.new_step_starts()
    pool.free_blocks([4, 3])  # append cached -> queue [2, 1, 4, 3]
    assert pool.free_order() == [2, 1, 4, 3]

    # Allocation pops cached primaries 2 (h1) then 1 (h0): each block emits
    # evicted -> hash_removed -> allocated, so BlockRemoved h1 must precede h0.
    assert pool.get_new_blocks(2) == [2, 1]
    assert pool.last_outbox == [
        {"kind": "evicted", "block_id": 2},
        {"kind": "hash_removed", "block_id": 2, "hash": h1, "group_idx": 0},
        {"kind": "allocated", "block_id": 2},
        {"kind": "evicted", "block_id": 1},
        {"kind": "hash_removed", "block_id": 1, "hash": h0, "group_idx": 0},
        {"kind": "allocated", "block_id": 1},
    ]
    events = pool.take_events()
    assert _types(events) == ["BlockRemoved", "BlockRemoved"]
    assert [e.block_hashes for e in events] == [
        [maybe_convert_block_hash(h1)],
        [maybe_convert_block_hash(h0)],
    ]
    # Blocks 3/4 still hold duplicate entries: evicting the old primaries
    # promoted the oldest duplicates for both keys.
    assert pool.hash_index() == {h0: [3], h1: [4]}
    assert pool.get_cached_block(h0, [0]) == [3]
    assert pool.get_cached_block(h1, [0]) == [4]


def test_null_block_and_alloc_failure_contract():
    pool = _make_small_pool(4)
    null_info = pool.block_info(0)
    assert null_info["is_null"] is True
    assert null_info["ref_cnt"] == 0
    assert null_info["in_free_queue"] is False
    assert null_info["has_hash"] is False
    assert pool.free_order() == [1, 2, 3]
    assert pool.get_num_free_blocks() == 3
    assert pool.get_usage() == 0.0
    assert pool.is_block_writable(0) is False

    # touch/free/evict special-case the null block: no ref, queue or outbox.
    pool.touch([0])
    pool.free_blocks([0])
    pool.evict_blocks([0])
    assert pool.last_outbox == []
    assert pool.ref_count(0) == 0
    assert pool.free_order() == [1, 2, 3]
    assert pool.take_events() == []

    assert pool.get_new_blocks(3) == [1, 2, 3]
    assert pool.get_usage() == 1.0
    assert pool.is_block_writable(1) is True
    with pytest.raises(ValueError, match="Cannot get 1 free blocks"):
        pool.get_new_blocks(1)
    assert pool.free_order() == []
    assert pool.reset_prefix_cache() is False

    # Uncached frees prepend in the given order (LIFO reuse).
    pool.free_blocks([3, 2, 1])
    assert pool.free_order() == [3, 2, 1]
    assert pool.get_num_free_blocks() == 3
    pool.free_blocks([0])  # null again: no-op
    assert pool.free_order() == [3, 2, 1]
    assert pool.reset_prefix_cache() is True
    assert pool.get_new_blocks(1) == [3]


def test_free_blocks_evict_first_prepends_cached_blocks():
    pool = _make_small_pool(6)
    request = make_request("r", 0)
    assert pool.get_new_blocks(1) == [1]
    pool.cache_full_blocks(request, [1], 0, 1, BLOCK_SIZE, 0)
    pool.take_events()
    pool.new_step_starts()
    pool.free_blocks([1])  # cached -> append
    assert pool.free_order() == [2, 3, 4, 5, 1]
    assert pool.get_num_uncached_free_blocks(10) == 4

    # Make block 1 used again, then free it with evict_first=True: it must
    # prepend ahead of the uncached blocks even though it still has a hash.
    pool.touch([1])
    assert pool.free_order() == [2, 3, 4, 5]
    pool.free_blocks([1], evict_first=True)
    assert pool.free_order() == [1, 2, 3, 4, 5]
    assert pool.get_num_uncached_free_blocks(10) == 0
    assert pool.get_cached_block(bytes(request.block_hashes[0]), [0]) == [1]


# ---------------------------------------------------------------------------
# Startup validation (implemented predicate; not wired into production)
# ---------------------------------------------------------------------------


def test_startup_validation_accepts_qwen3_and_rejects_unsupported_contracts():
    manager = make_qwen3_manager()
    info = validate_native_pool_support(manager)
    assert info["backend"] == "cpp-prototype"
    assert info["kv_cache_groups"] == 1
    assert info["coordinator"] == "UnitaryKVCacheCoordinator"
    assert info["manager"] == "FullAttentionManager"
    assert info["block_size"] == BLOCK_SIZE
    assert info["hash_block_size"] == BLOCK_SIZE
    assert info["num_hash_lookahead_tokens"] == 0
    assert info["dcp_world_size"] == 1
    assert info["connector"] is None
    assert info["metrics_collector"] is None

    class OffloadingConnector:
        pass

    class MooncakeConnector:
        pass

    # The production opt-in gate requires a tiering connector; standalone
    # predicate use (as in the parity trace) may omit it.
    with pytest.raises(UnsupportedNativePoolConfig, match="connector is required"):
        validate_native_pool_support(manager, require_connector=True)
    assert (
        validate_native_pool_support(
            manager, connector=OffloadingConnector(), require_connector=True
        )["connector"]
        == "OffloadingConnector"
    )
    assert (
        validate_native_pool_support(manager, connector=OffloadingConnector())[
            "connector"
        ]
        == "OffloadingConnector"
    )
    assert (
        validate_native_pool_support(manager, connector="OffloadingConnector")[
            "connector"
        ]
        == "OffloadingConnector"
    )
    with pytest.raises(UnsupportedNativePoolConfig, match="MooncakeConnector"):
        validate_native_pool_support(manager, connector=MooncakeConnector())
    with pytest.raises(UnsupportedNativePoolConfig, match="dcp_world_size"):
        validate_native_pool_support(manager, dcp_world_size=2)

    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector

    kv_cache_config = make_qwen3_kv_cache_config()
    lookahead_manager = KVCacheManager(
        kv_cache_config=kv_cache_config,
        max_model_len=MAX_MODEL_LEN,
        max_in_flight_tokens=MAX_IN_FLIGHT_TOKENS,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        enable_caching=True,
        enable_kv_cache_events=True,
        num_hash_lookahead_tokens=1,
        dcp_world_size=1,
    )
    with pytest.raises(UnsupportedNativePoolConfig, match="num_hash_lookahead_tokens"):
        validate_native_pool_support(lookahead_manager)

    metrics_manager = KVCacheManager(
        kv_cache_config=kv_cache_config,
        max_model_len=MAX_MODEL_LEN,
        max_in_flight_tokens=MAX_IN_FLIGHT_TOKENS,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        enable_caching=True,
        enable_kv_cache_events=True,
        num_hash_lookahead_tokens=0,
        dcp_world_size=1,
        metrics_collector=KVCacheMetricsCollector(),
    )
    with pytest.raises(UnsupportedNativePoolConfig, match="metrics_collector"):
        validate_native_pool_support(metrics_manager)

    caching_disabled = KVCacheManager(
        kv_cache_config=kv_cache_config,
        max_model_len=MAX_MODEL_LEN,
        max_in_flight_tokens=MAX_IN_FLIGHT_TOKENS,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        enable_caching=False,
        enable_kv_cache_events=True,
        dcp_world_size=1,
    )
    with pytest.raises(UnsupportedNativePoolConfig, match="enable_caching"):
        validate_native_pool_support(caching_disabled)
