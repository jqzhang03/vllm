# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity-trace baseline for the Python BlockPool (Task.md P2 item 1).

Target configuration: Qwen3-0.6B single-group FullAttention as used by the
tiering connector: 28 FullAttention layers, 1 KV cache group, block_size =
hash_block_size = 64, num_hash_lookahead_tokens = 0, dcp_world_size = 1,
enable_caching = True, enable_kv_cache_events = True, 16 GPU blocks (null block
0 + 15 usable). The pool is built through the same production path the
scheduler uses: KVCacheManager -> get_kv_cache_coordinator ->
UnitaryKVCacheCoordinator -> BlockPool.

Trace format
------------
``run_qwen3_trace()`` drives one fixed scenario through public block-pool APIs
and returns ``BlockPoolTrace.rows``. Each ``TraceRow`` has four fields:

* ``op``: operation name (init, alloc, cache_full, lookup_hashes,
  lookup_prefix, touch, free, evict, new_step_starts, take_events,
  reset_prefix_cache).
* ``args``: normalized arguments (block ids, request label, hash labels).
* ``result``: pure-JSON return value of the public API: allocated block ids in
  allocation order, newly cached hash labels, hit block ids + hit tokens,
  boolean reset result, or compact event rows from ``take_events``.
* ``state``: contract-visible snapshot after the operation:

  - ``free``: free-queue block ids in eviction order (front first);
  - ``free_count`` / ``usage``: ``get_num_free_blocks()`` / ``get_usage()``;
  - ``refs``: ``[[block_id, ref_cnt], ...]`` for non-null blocks with refs > 0;
  - ``hashes``: ``{label: [primary_id, duplicate_ids...]}``, primary first and
    duplicates in insertion order;
  - ``unmaterialized``: ids for which ``is_block_unmaterialized`` is True.

``GOLDEN_TRACE`` is the exact expected list for that scenario. A C++ pool can
run the same sequence and compare row by row; ``trace_to_json`` renders stable
JSON for cross-language diffing. Hash labels ``h0``..``h7`` are assigned in
first-seen order: ``h_i`` is the chained hash of the block whose tag is ``i``.

Reachable contract frozen here
------------------------------
* null block: block 0, a single shared object kept out of the free queue; its
  refcount is not maintained; allocation and eviction never return it; reset
  succeeds only when it is the sole used block.
* free-queue order: fresh allocation pops the head (initial order 1..15); free
  of uncached blocks prepends them (LIFO reuse), free of cached blocks appends
  them (LRU). Scheduler release order is reversed allocation order, so the
  chain tail is evicted first. Touching a free cached block removes it from
  the queue; allocating over cached blocks emits BlockRemoved in pop order.
* duplicate hashes: two physical blocks may hold the same key. cache_full emits
  BlockStored even when the key exists; get_cached_block returns the primary
  (first inserted); evicting the primary promotes the oldest remaining
  duplicate and emits BlockRemoved. Keys are never de-duplicated.
* events: cache_full emits one BlockStored per call (new full-block hashes,
  parent = previous block hash or None); caching a duplicate emits BlockStored
  again; eviction (explicit or by allocation) emits one BlockRemoved per hash
  in block-pop order; failed reset emits nothing; successful reset appends
  AllBlocksCleared after clearing state.
* step boundary: cache_full marks newly cached blocks unmaterialized until the
  next new_step_starts.
* reset_prefix_cache: returns False and is a strict no-op while any non-null
  block is used; with only null used it clears both hash maps, block hashes,
  the materialized set and reuse watchers, but preserves the free-queue order.
  Lookups then miss and allocation continues from the same queue head.
* reference sharing (the reachable alias form): two requests may point at the
  same physical block (ref_cnt = 2 via touch); the block leaves the free queue
  and stays out until its last reference is released.

Out of scope for this configuration (asserted not reachable)
-------------------------------------------------------------
* fine-grained partial hits, multi-key hash aliases
  (``cached_block_hashes_by_block``) and copy-on-write (``_partial_hit_reqs`` /
  ``_pending_cow_copies``): ``enable_partial_hash_hits`` is False and
  ``hash_block_size == block_size``, so prefix hits are block-aligned and
  ``FullAttentionManager._cache_partial_tail_block`` returns early.
* MambaManager / SlidingWindowManager semantics (checkpoints, move_block_hashes,
  deprioritize_blocks, unpin_blocks, reuse watchers, the Mamba-only
  ``cache_full_blocks(materialized=True)`` path): there is one FullAttention
  group only.
* ``free_blocks(..., evict_first=True)``: only simple_kv_offload (lazy mode)
  and UMBP pass it; the tiering connector does not. Every golden ``free`` keeps
  ``evict_first=False``.
* cross-pool deferred-free dispatch (a block owned by another pool): one pool.
* metrics collector callbacks and ``emit_cached_block_events`` are optional
  sidecars; the latter is covered separately for requests with
  ``kv_cache_report_mode == "full"``.
* the deferred-release fence stays in the Scheduler (pop_blocks_for_free +
  deferred_frees). A C++ pool must keep popped blocks referenced until the
  scheduler calls free_blocks at the fence; see
  ``test_scheduler_step_deferred_release_fence``.

What a C++ BlockPool must expose for parity
-------------------------------------------
The public operations mirrored above, batched by block id, plus a small
test-only read surface: eviction-ordered free-block iteration, refcount per
block, hash-index primary + duplicate ids in insertion order,
``is_block_unmaterialized``, ``get_num_free_blocks`` and ``get_usage``.
Allocation/eviction/access should return an outbox (allocated/evicted/accessed
ids, removed hash keys) so Python can keep building BlockStored/BlockRemoved
events and metrics in the same order.
"""

import json
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import (
    KVCacheCoordinator,
    UnitaryKVCacheCoordinator,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    ExternalBlockHash,
    get_block_hash,
    get_request_block_hasher,
    init_none_hash,
    maybe_convert_block_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpecKind,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 64
NUM_GPU_BLOCKS = 16
NUM_USABLE_BLOCKS = NUM_GPU_BLOCKS - 1
NUM_LAYERS = 28
MAX_MODEL_LEN = 4096
MAX_IN_FLIGHT_TOKENS = 8192


@pytest.fixture(autouse=True)
def _deterministic_none_hash():
    # sha256 uses a fixed default NONE_HASH seed, so block hashes and the
    # golden trace labels are reproducible across processes.
    init_none_hash(sha256)


def make_qwen3_kv_cache_config(
    num_gpu_blocks: int = NUM_GPU_BLOCKS,
) -> KVCacheConfig:
    """Single FullAttention group shaped like Qwen3-0.6B on the tiering path."""
    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
    )
    layer = FullAttentionManager.layer_config(spec)
    layers = (f"model.layers.{i}.self_attn.attn" for i in range(NUM_LAYERS))
    group = KVCacheGroup.from_layers(dict.fromkeys(layers, layer))
    return KVCacheConfig(
        num_blocks=num_gpu_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[group],
    )


def make_qwen3_manager(num_gpu_blocks: int = NUM_GPU_BLOCKS) -> KVCacheManager:
    return KVCacheManager(
        kv_cache_config=make_qwen3_kv_cache_config(num_gpu_blocks),
        max_model_len=MAX_MODEL_LEN,
        max_in_flight_tokens=MAX_IN_FLIGHT_TOKENS,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        enable_caching=True,
        enable_kv_cache_events=True,
        num_hash_lookahead_tokens=0,
        dcp_world_size=1,
    )


def make_request(request_id: str, *block_tags: int, extra_tokens: int = 0) -> Request:
    """Build a real Request whose block i contains tokens ``tag * 1000 + j``."""
    token_ids = [
        tag * 1000 + offset for tag in block_tags for offset in range(BLOCK_SIZE)
    ]
    token_ids.extend(range(900_000, 900_000 + extra_tokens))
    return Request(
        request_id=request_id,
        prompt_token_ids=token_ids,
        sampling_params=SamplingParams(max_tokens=17),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


def _external(block_hash: BlockHash) -> ExternalBlockHash:
    return maybe_convert_block_hash(block_hash)


@dataclass(frozen=True, slots=True)
class TraceRow:
    op: str
    args: dict[str, Any]
    result: Any
    state: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "args": self.args,
            "result": self.result,
            "state": self.state,
        }


class BlockPoolTrace:
    """Run public BlockPool operations and record a replayable golden trace.

    Args and results are JSON-friendly values only. ``state`` is read through
    the minimal contract surface documented in the module docstring: free-queue
    order and ``ref_cnt`` have no public per-block accessor, while the primary
    plus duplicate block ids under one hash key can only be enumerated from the
    hash index (their order decides which block a lookup returns and which
    block is promoted on eviction).
    """

    def __init__(self, manager: KVCacheManager):
        self.manager = manager
        self.pool = manager.block_pool
        self.requests: dict[str, Request] = {}
        self.rows: list[TraceRow] = []
        self._labels: dict[BlockHash, str] = {}
        self._hash_by_label: dict[str, BlockHash] = {}
        self._external_labels: dict[ExternalBlockHash, str] = {}

    def add_request(
        self, request_id: str, *block_tags: int, extra_tokens: int = 0
    ) -> Request:
        request = make_request(request_id, *block_tags, extra_tokens=extra_tokens)
        self.requests[request_id] = request
        for block_hash in request.block_hashes:
            if block_hash in self._labels:
                continue
            label = f"h{len(self._labels)}"
            self._labels[block_hash] = label
            self._hash_by_label[label] = block_hash
            external = _external(block_hash)
            assert self._external_labels.get(external, label) == label
            self._external_labels[external] = label
        return request

    def _record(self, op: str, args: dict[str, Any], result: Any) -> None:
        self.rows.append(TraceRow(op, args, result, self._snapshot()))

    def _snapshot(self) -> dict[str, Any]:
        pool = self.pool
        cache = pool.cached_block_hash_to_block
        hashes: dict[str, list[int]] = {}
        for key, primary in cache._cache.items():
            label = self._labels[get_block_hash(key)]
            ids = [primary]
            dup_ids = cache._dup_ids.get(key)
            if dup_ids:
                ids.extend(block_id for block_id in dup_ids if block_id != primary)
            hashes[label] = ids
        refs = [
            [block.block_id, block.ref_cnt]
            for block in pool.blocks
            if not block.is_null and block.ref_cnt > 0
        ]
        unmaterialized = [
            block.block_id
            for block in pool.blocks
            if not block.is_null and pool.is_block_unmaterialized(block)
        ]
        free = [
            block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
        ]
        return {
            "free": free,
            "free_count": pool.get_num_free_blocks(),
            "usage": round(pool.get_usage(), 6),
            "refs": refs,
            "hashes": hashes,
            "unmaterialized": unmaterialized,
        }

    def _event_row(self, event: KVCacheEvent) -> dict[str, Any]:
        if isinstance(event, BlockStored):
            return {
                "kind": "BlockStored",
                "hashes": [self._external_labels[h] for h in event.block_hashes],
                "parent": (
                    None
                    if event.parent_block_hash is None
                    else self._external_labels[event.parent_block_hash]
                ),
                "group_idx": event.group_idx,
                "block_size": event.block_size,
                "medium": event.medium,
                "num_tokens": len(event.token_ids),
                "first_token": event.token_ids[0] if event.token_ids else None,
                "last_token": event.token_ids[-1] if event.token_ids else None,
            }
        if isinstance(event, BlockRemoved):
            return {
                "kind": "BlockRemoved",
                "hashes": [self._external_labels[h] for h in event.block_hashes],
                "group_idx": event.group_idx,
                "medium": event.medium,
            }
        if isinstance(event, AllBlocksCleared):
            return {"kind": "AllBlocksCleared"}
        raise AssertionError(f"unexpected event {type(event).__name__}")

    def record_init(self) -> None:
        coordinator = self.manager.coordinator
        manager = coordinator.single_type_managers[0]
        args = {
            "num_gpu_blocks": self.pool.num_gpu_blocks,
            "block_size": BLOCK_SIZE,
            "hash_block_size": self.pool.hash_block_size,
            "num_hash_lookahead_tokens": self.pool.num_hash_lookahead_tokens,
            "enable_caching": self.pool.enable_caching,
            "enable_kv_cache_events": self.pool.enable_kv_cache_events,
            "kv_cache_groups": len(self.manager.kv_cache_config.kv_cache_groups),
            "coordinator": type(coordinator).__name__,
            "manager": type(manager).__name__,
        }
        self._record("init", args, {"null_block_id": self.pool.null_block.block_id})

    def alloc(self, n: int) -> list[int]:
        blocks = self.pool.get_new_blocks(n)
        ids = [block.block_id for block in blocks]
        self._record("alloc", {"n": n}, ids)
        return ids

    def cache_full(
        self,
        request_id: str,
        block_ids: list[int],
        num_cached_blocks: int = 0,
        materialized: bool = False,
    ) -> None:
        request = self.requests[request_id]
        assert len(block_ids) == len(request.block_hashes)
        blocks = [self.pool.blocks[block_id] for block_id in block_ids]
        self.pool.cache_full_blocks(
            request=request,
            blocks=blocks,
            num_cached_blocks=num_cached_blocks,
            num_full_blocks=len(blocks),
            block_size=BLOCK_SIZE,
            kv_cache_group_id=0,
            materialized=materialized,
        )
        new_hashes = [
            self._labels[request.block_hashes[i]]
            for i in range(num_cached_blocks, len(blocks))
        ]
        self._record(
            "cache_full",
            {
                "request": request_id,
                "block_ids": list(block_ids),
                "num_cached_blocks": num_cached_blocks,
                "materialized": materialized,
            },
            {"new_hashes": new_hashes},
        )

    def lookup_hashes(self, *labels: str) -> dict[str, list[int] | None]:
        groups = [0]
        result: dict[str, list[int] | None] = {}
        for label in labels:
            cached = self.pool.get_cached_block(self._hash_by_label[label], groups)
            result[label] = (
                None if cached is None else [block.block_id for block in cached]
            )
        self._record(
            "lookup_hashes", {"hashes": list(labels), "groups": groups}, result
        )
        return result

    def lookup_prefix(self, request_id: str, max_blocks: int) -> dict[str, Any]:
        # Mirrors FullAttentionManager.find_longest_cache_hit phase 1 for one
        # group at block_size == hash_block_size: probe hashes left to right.
        request = self.requests[request_id]
        block_ids: list[int] = []
        for block_hash in request.block_hashes[:max_blocks]:
            cached = self.pool.get_cached_block(block_hash, [0])
            if cached is None:
                break
            block_ids.append(cached[0].block_id)
        result = {
            "block_ids": block_ids,
            "num_tokens": len(block_ids) * BLOCK_SIZE,
        }
        self._record(
            "lookup_prefix",
            {"request": request_id, "max_blocks": max_blocks, "groups": [0]},
            result,
        )
        return result

    def touch(self, block_ids: list[int]) -> None:
        self.pool.touch([self.pool.blocks[block_id] for block_id in block_ids])
        self._record("touch", {"block_ids": list(block_ids)}, None)

    def free(self, ordered_block_ids: list[int], evict_first: bool = False) -> None:
        self.pool.free_blocks(
            [self.pool.blocks[block_id] for block_id in ordered_block_ids],
            evict_first=evict_first,
        )
        self._record(
            "free",
            {
                "ordered_block_ids": list(ordered_block_ids),
                "evict_first": evict_first,
            },
            None,
        )

    def evict(self, block_ids: set[int]) -> None:
        ids = sorted(block_ids)
        self.pool.evict_blocks(set(ids))
        self._record("evict", {"block_ids": ids}, None)

    def take_events(self) -> list[dict[str, Any]]:
        rows = [self._event_row(event) for event in self.pool.take_events()]
        self._record("take_events", {}, rows)
        return rows

    def new_step_starts(self) -> None:
        self.pool.new_step_starts()
        self._record("new_step_starts", {}, None)

    def reset_prefix_cache(self) -> bool:
        result = self.pool.reset_prefix_cache()
        self._record("reset_prefix_cache", {}, result)
        return result


def trace_to_json(trace: BlockPoolTrace) -> str:
    """Stable JSON rendering of a trace for a cross-language parity runner."""
    return json.dumps([row.as_dict() for row in trace.rows], indent=2, sort_keys=True)


def run_qwen3_trace(manager: KVCacheManager | None = None) -> BlockPoolTrace:
    """Run the fixed Qwen3 single-group trace (one row per public pool call)."""
    trace = BlockPoolTrace(manager if manager is not None else make_qwen3_manager())
    trace.add_request("A", 0, 1, 2, 3)
    trace.add_request("B", 0, 1, 2, 3, 4, 5)
    trace.add_request("C", 0, 1, 2, 3, 4, 5, 6, 7)
    trace.add_request("D", 0, 1)
    trace.add_request("R", 0, 1, 2, 3)
    trace.record_init()

    # A fills 4 blocks and caches h0..h3; it stays running.
    trace.alloc(4)
    trace.cache_full("A", [1, 2, 3, 4])
    trace.take_events()
    trace.new_step_starts()

    # B hits A's 4 cached blocks (touch: ref_cnt 2), adds 2 blocks and caches
    # h4, h5 with parent h3.
    trace.lookup_prefix("B", 6)
    trace.touch([1, 2, 3, 4])
    trace.alloc(2)
    trace.cache_full("B", [1, 2, 3, 4, 5, 6], num_cached_blocks=4)
    trace.take_events()
    trace.new_step_starts()

    # Free A while B still references the shared prefix: refs drop 2 -> 1 and
    # nothing enters the free queue. Freeing B releases everything: cached
    # blocks append in reverse allocation order (tail block first for LRU).
    trace.free([4, 3, 2, 1])
    trace.free([6, 5, 4, 3, 2, 1])

    # C hits the 6 cached blocks, touches them (removes them from the queue),
    # adds 2 blocks and caches h6, h7.
    trace.lookup_prefix("C", 8)
    trace.touch([1, 2, 3, 4, 5, 6])
    trace.alloc(2)
    trace.cache_full("C", [1, 2, 3, 4, 5, 6, 7, 8], num_cached_blocks=6)
    trace.take_events()
    trace.new_step_starts()

    # Free C: uncached head 9..15 stays before the cached tail 8..1.
    trace.free([8, 7, 6, 5, 4, 3, 2, 1])

    # D allocates 2 uncached blocks and caches the same prefixes h0, h1 again.
    # Duplicate keys map one hash to two physical blocks (1/9 and 2/10); a
    # second BlockStored is emitted and no BlockRemoved.
    trace.alloc(2)
    trace.cache_full("D", [9, 10])
    trace.take_events()
    trace.new_step_starts()
    trace.lookup_hashes("h0", "h1")

    # Explicit prefix invalidation of block 1 (the primary for h0) emits
    # BlockRemoved h0 and promotes the oldest duplicate (block 9).
    trace.evict({1})
    trace.take_events()
    trace.lookup_hashes("h0", "h1")

    # Free D; then drain the pool: uncached 11..15 first, then allocate over the
    # cached LRU tail 8..1 (block 2 is the h1 primary -> promotes duplicate 10),
    # then blocks 1 (unhashed), 10 (h1) and 9 (h0).
    trace.free([10, 9])
    trace.alloc(5)
    trace.alloc(7)
    trace.take_events()
    trace.alloc(3)
    trace.take_events()

    # All 15 non-null blocks are in use: reset is rejected. Releasing them in
    # reversed allocation order prepends them (all are uncached now), so the
    # pool is empty except null and the queue keeps that exact order.
    trace.reset_prefix_cache()
    trace.free([9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11])

    # Reset now succeeds: hashes are cleared, the queue order is preserved and
    # AllBlocksCleared is appended. R's prefix misses and allocation resumes at
    # the preserved head (9, 10).
    trace.reset_prefix_cache()
    trace.take_events()
    trace.lookup_prefix("R", 4)
    trace.alloc(2)
    return trace


# Filled with the Python baseline: op, args, result, state for each step.
GOLDEN_TRACE: list[dict[str, Any]] = [
    {
        "op": "init",
        "args": {
            "num_gpu_blocks": 16,
            "block_size": 64,
            "hash_block_size": 64,
            "num_hash_lookahead_tokens": 0,
            "enable_caching": True,
            "enable_kv_cache_events": True,
            "kv_cache_groups": 1,
            "coordinator": "UnitaryKVCacheCoordinator",
            "manager": "FullAttentionManager",
        },
        "result": {"null_block_id": 0},
        "state": {
            "free": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 15,
            "usage": 0.0,
            "refs": [],
            "hashes": {},
            "unmaterialized": [],
        },
    },
    {
        "op": "alloc",
        "args": {"n": 4},
        "result": [1, 2, 3, 4],
        "state": {
            "free": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 11,
            "usage": 0.266667,
            "refs": [[1, 1], [2, 1], [3, 1], [4, 1]],
            "hashes": {},
            "unmaterialized": [],
        },
    },
    {
        "op": "cache_full",
        "args": {
            "request": "A",
            "block_ids": [1, 2, 3, 4],
            "num_cached_blocks": 0,
            "materialized": False,
        },
        "result": {"new_hashes": ["h0", "h1", "h2", "h3"]},
        "state": {
            "free": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 11,
            "usage": 0.266667,
            "refs": [[1, 1], [2, 1], [3, 1], [4, 1]],
            "hashes": {"h0": [1], "h1": [2], "h2": [3], "h3": [4]},
            "unmaterialized": [1, 2, 3, 4],
        },
    },
    {
        "op": "take_events",
        "args": {},
        "result": [
            {
                "kind": "BlockStored",
                "hashes": ["h0", "h1", "h2", "h3"],
                "parent": None,
                "group_idx": 0,
                "block_size": 64,
                "medium": "GPU",
                "num_tokens": 256,
                "first_token": 0,
                "last_token": 3063,
            }
        ],
        "state": {
            "free": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 11,
            "usage": 0.266667,
            "refs": [[1, 1], [2, 1], [3, 1], [4, 1]],
            "hashes": {"h0": [1], "h1": [2], "h2": [3], "h3": [4]},
            "unmaterialized": [1, 2, 3, 4],
        },
    },
    {
        "op": "new_step_starts",
        "args": {},
        "result": None,
        "state": {
            "free": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 11,
            "usage": 0.266667,
            "refs": [[1, 1], [2, 1], [3, 1], [4, 1]],
            "hashes": {"h0": [1], "h1": [2], "h2": [3], "h3": [4]},
            "unmaterialized": [],
        },
    },
    {
        "op": "lookup_prefix",
        "args": {"request": "B", "max_blocks": 6, "groups": [0]},
        "result": {"block_ids": [1, 2, 3, 4], "num_tokens": 256},
        "state": {
            "free": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 11,
            "usage": 0.266667,
            "refs": [[1, 1], [2, 1], [3, 1], [4, 1]],
            "hashes": {"h0": [1], "h1": [2], "h2": [3], "h3": [4]},
            "unmaterialized": [],
        },
    },
    {
        "op": "touch",
        "args": {"block_ids": [1, 2, 3, 4]},
        "result": None,
        "state": {
            "free": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 11,
            "usage": 0.266667,
            "refs": [[1, 2], [2, 2], [3, 2], [4, 2]],
            "hashes": {"h0": [1], "h1": [2], "h2": [3], "h3": [4]},
            "unmaterialized": [],
        },
    },
    {
        "op": "alloc",
        "args": {"n": 2},
        "result": [5, 6],
        "state": {
            "free": [7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 9,
            "usage": 0.4,
            "refs": [[1, 2], [2, 2], [3, 2], [4, 2], [5, 1], [6, 1]],
            "hashes": {"h0": [1], "h1": [2], "h2": [3], "h3": [4]},
            "unmaterialized": [],
        },
    },
    {
        "op": "cache_full",
        "args": {
            "request": "B",
            "block_ids": [1, 2, 3, 4, 5, 6],
            "num_cached_blocks": 4,
            "materialized": False,
        },
        "result": {"new_hashes": ["h4", "h5"]},
        "state": {
            "free": [7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 9,
            "usage": 0.4,
            "refs": [[1, 2], [2, 2], [3, 2], [4, 2], [5, 1], [6, 1]],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
            },
            "unmaterialized": [5, 6],
        },
    },
    {
        "op": "take_events",
        "args": {},
        "result": [
            {
                "kind": "BlockStored",
                "hashes": ["h4", "h5"],
                "parent": "h3",
                "group_idx": 0,
                "block_size": 64,
                "medium": "GPU",
                "num_tokens": 128,
                "first_token": 4000,
                "last_token": 5063,
            }
        ],
        "state": {
            "free": [7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 9,
            "usage": 0.4,
            "refs": [[1, 2], [2, 2], [3, 2], [4, 2], [5, 1], [6, 1]],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
            },
            "unmaterialized": [5, 6],
        },
    },
    {
        "op": "new_step_starts",
        "args": {},
        "result": None,
        "state": {
            "free": [7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 9,
            "usage": 0.4,
            "refs": [[1, 2], [2, 2], [3, 2], [4, 2], [5, 1], [6, 1]],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "free",
        "args": {"ordered_block_ids": [4, 3, 2, 1], "evict_first": False},
        "result": None,
        "state": {
            "free": [7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 9,
            "usage": 0.4,
            "refs": [[1, 1], [2, 1], [3, 1], [4, 1], [5, 1], [6, 1]],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "free",
        "args": {"ordered_block_ids": [6, 5, 4, 3, 2, 1], "evict_first": False},
        "result": None,
        "state": {
            "free": [7, 8, 9, 10, 11, 12, 13, 14, 15, 6, 5, 4, 3, 2, 1],
            "free_count": 15,
            "usage": 0.0,
            "refs": [],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "lookup_prefix",
        "args": {"request": "C", "max_blocks": 8, "groups": [0]},
        "result": {"block_ids": [1, 2, 3, 4, 5, 6], "num_tokens": 384},
        "state": {
            "free": [7, 8, 9, 10, 11, 12, 13, 14, 15, 6, 5, 4, 3, 2, 1],
            "free_count": 15,
            "usage": 0.0,
            "refs": [],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "touch",
        "args": {"block_ids": [1, 2, 3, 4, 5, 6]},
        "result": None,
        "state": {
            "free": [7, 8, 9, 10, 11, 12, 13, 14, 15],
            "free_count": 9,
            "usage": 0.4,
            "refs": [[1, 1], [2, 1], [3, 1], [4, 1], [5, 1], [6, 1]],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "alloc",
        "args": {"n": 2},
        "result": [7, 8],
        "state": {
            "free": [9, 10, 11, 12, 13, 14, 15],
            "free_count": 7,
            "usage": 0.533333,
            "refs": [[1, 1], [2, 1], [3, 1], [4, 1], [5, 1], [6, 1], [7, 1], [8, 1]],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "cache_full",
        "args": {
            "request": "C",
            "block_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "num_cached_blocks": 6,
            "materialized": False,
        },
        "result": {"new_hashes": ["h6", "h7"]},
        "state": {
            "free": [9, 10, 11, 12, 13, 14, 15],
            "free_count": 7,
            "usage": 0.533333,
            "refs": [[1, 1], [2, 1], [3, 1], [4, 1], [5, 1], [6, 1], [7, 1], [8, 1]],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [7, 8],
        },
    },
    {
        "op": "take_events",
        "args": {},
        "result": [
            {
                "kind": "BlockStored",
                "hashes": ["h6", "h7"],
                "parent": "h5",
                "group_idx": 0,
                "block_size": 64,
                "medium": "GPU",
                "num_tokens": 128,
                "first_token": 6000,
                "last_token": 7063,
            }
        ],
        "state": {
            "free": [9, 10, 11, 12, 13, 14, 15],
            "free_count": 7,
            "usage": 0.533333,
            "refs": [[1, 1], [2, 1], [3, 1], [4, 1], [5, 1], [6, 1], [7, 1], [8, 1]],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [7, 8],
        },
    },
    {
        "op": "new_step_starts",
        "args": {},
        "result": None,
        "state": {
            "free": [9, 10, 11, 12, 13, 14, 15],
            "free_count": 7,
            "usage": 0.533333,
            "refs": [[1, 1], [2, 1], [3, 1], [4, 1], [5, 1], [6, 1], [7, 1], [8, 1]],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "free",
        "args": {"ordered_block_ids": [8, 7, 6, 5, 4, 3, 2, 1], "evict_first": False},
        "result": None,
        "state": {
            "free": [9, 10, 11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1],
            "free_count": 15,
            "usage": 0.0,
            "refs": [],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "alloc",
        "args": {"n": 2},
        "result": [9, 10],
        "state": {
            "free": [11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1],
            "free_count": 13,
            "usage": 0.133333,
            "refs": [[9, 1], [10, 1]],
            "hashes": {
                "h0": [1],
                "h1": [2],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "cache_full",
        "args": {
            "request": "D",
            "block_ids": [9, 10],
            "num_cached_blocks": 0,
            "materialized": False,
        },
        "result": {"new_hashes": ["h0", "h1"]},
        "state": {
            "free": [11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1],
            "free_count": 13,
            "usage": 0.133333,
            "refs": [[9, 1], [10, 1]],
            "hashes": {
                "h0": [1, 9],
                "h1": [2, 10],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [9, 10],
        },
    },
    {
        "op": "take_events",
        "args": {},
        "result": [
            {
                "kind": "BlockStored",
                "hashes": ["h0", "h1"],
                "parent": None,
                "group_idx": 0,
                "block_size": 64,
                "medium": "GPU",
                "num_tokens": 128,
                "first_token": 0,
                "last_token": 1063,
            }
        ],
        "state": {
            "free": [11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1],
            "free_count": 13,
            "usage": 0.133333,
            "refs": [[9, 1], [10, 1]],
            "hashes": {
                "h0": [1, 9],
                "h1": [2, 10],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [9, 10],
        },
    },
    {
        "op": "new_step_starts",
        "args": {},
        "result": None,
        "state": {
            "free": [11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1],
            "free_count": 13,
            "usage": 0.133333,
            "refs": [[9, 1], [10, 1]],
            "hashes": {
                "h0": [1, 9],
                "h1": [2, 10],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "lookup_hashes",
        "args": {"hashes": ["h0", "h1"], "groups": [0]},
        "result": {"h0": [1], "h1": [2]},
        "state": {
            "free": [11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1],
            "free_count": 13,
            "usage": 0.133333,
            "refs": [[9, 1], [10, 1]],
            "hashes": {
                "h0": [1, 9],
                "h1": [2, 10],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "evict",
        "args": {"block_ids": [1]},
        "result": None,
        "state": {
            "free": [11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1],
            "free_count": 13,
            "usage": 0.133333,
            "refs": [[9, 1], [10, 1]],
            "hashes": {
                "h0": [9],
                "h1": [2, 10],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "take_events",
        "args": {},
        "result": [
            {"kind": "BlockRemoved", "hashes": ["h0"], "group_idx": 0, "medium": "GPU"}
        ],
        "state": {
            "free": [11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1],
            "free_count": 13,
            "usage": 0.133333,
            "refs": [[9, 1], [10, 1]],
            "hashes": {
                "h0": [9],
                "h1": [2, 10],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "lookup_hashes",
        "args": {"hashes": ["h0", "h1"], "groups": [0]},
        "result": {"h0": [9], "h1": [2]},
        "state": {
            "free": [11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1],
            "free_count": 13,
            "usage": 0.133333,
            "refs": [[9, 1], [10, 1]],
            "hashes": {
                "h0": [9],
                "h1": [2, 10],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "free",
        "args": {"ordered_block_ids": [10, 9], "evict_first": False},
        "result": None,
        "state": {
            "free": [11, 12, 13, 14, 15, 8, 7, 6, 5, 4, 3, 2, 1, 10, 9],
            "free_count": 15,
            "usage": 0.0,
            "refs": [],
            "hashes": {
                "h0": [9],
                "h1": [2, 10],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "alloc",
        "args": {"n": 5},
        "result": [11, 12, 13, 14, 15],
        "state": {
            "free": [8, 7, 6, 5, 4, 3, 2, 1, 10, 9],
            "free_count": 10,
            "usage": 0.333333,
            "refs": [[11, 1], [12, 1], [13, 1], [14, 1], [15, 1]],
            "hashes": {
                "h0": [9],
                "h1": [2, 10],
                "h2": [3],
                "h3": [4],
                "h4": [5],
                "h5": [6],
                "h6": [7],
                "h7": [8],
            },
            "unmaterialized": [],
        },
    },
    {
        "op": "alloc",
        "args": {"n": 7},
        "result": [8, 7, 6, 5, 4, 3, 2],
        "state": {
            "free": [1, 10, 9],
            "free_count": 3,
            "usage": 0.8,
            "refs": [
                [2, 1],
                [3, 1],
                [4, 1],
                [5, 1],
                [6, 1],
                [7, 1],
                [8, 1],
                [11, 1],
                [12, 1],
                [13, 1],
                [14, 1],
                [15, 1],
            ],
            "hashes": {"h0": [9], "h1": [10]},
            "unmaterialized": [],
        },
    },
    {
        "op": "take_events",
        "args": {},
        "result": [
            {"kind": "BlockRemoved", "hashes": ["h7"], "group_idx": 0, "medium": "GPU"},
            {"kind": "BlockRemoved", "hashes": ["h6"], "group_idx": 0, "medium": "GPU"},
            {"kind": "BlockRemoved", "hashes": ["h5"], "group_idx": 0, "medium": "GPU"},
            {"kind": "BlockRemoved", "hashes": ["h4"], "group_idx": 0, "medium": "GPU"},
            {"kind": "BlockRemoved", "hashes": ["h3"], "group_idx": 0, "medium": "GPU"},
            {"kind": "BlockRemoved", "hashes": ["h2"], "group_idx": 0, "medium": "GPU"},
            {"kind": "BlockRemoved", "hashes": ["h1"], "group_idx": 0, "medium": "GPU"},
        ],
        "state": {
            "free": [1, 10, 9],
            "free_count": 3,
            "usage": 0.8,
            "refs": [
                [2, 1],
                [3, 1],
                [4, 1],
                [5, 1],
                [6, 1],
                [7, 1],
                [8, 1],
                [11, 1],
                [12, 1],
                [13, 1],
                [14, 1],
                [15, 1],
            ],
            "hashes": {"h0": [9], "h1": [10]},
            "unmaterialized": [],
        },
    },
    {
        "op": "alloc",
        "args": {"n": 3},
        "result": [1, 10, 9],
        "state": {
            "free": [],
            "free_count": 0,
            "usage": 1.0,
            "refs": [
                [1, 1],
                [2, 1],
                [3, 1],
                [4, 1],
                [5, 1],
                [6, 1],
                [7, 1],
                [8, 1],
                [9, 1],
                [10, 1],
                [11, 1],
                [12, 1],
                [13, 1],
                [14, 1],
                [15, 1],
            ],
            "hashes": {},
            "unmaterialized": [],
        },
    },
    {
        "op": "take_events",
        "args": {},
        "result": [
            {"kind": "BlockRemoved", "hashes": ["h1"], "group_idx": 0, "medium": "GPU"},
            {"kind": "BlockRemoved", "hashes": ["h0"], "group_idx": 0, "medium": "GPU"},
        ],
        "state": {
            "free": [],
            "free_count": 0,
            "usage": 1.0,
            "refs": [
                [1, 1],
                [2, 1],
                [3, 1],
                [4, 1],
                [5, 1],
                [6, 1],
                [7, 1],
                [8, 1],
                [9, 1],
                [10, 1],
                [11, 1],
                [12, 1],
                [13, 1],
                [14, 1],
                [15, 1],
            ],
            "hashes": {},
            "unmaterialized": [],
        },
    },
    {
        "op": "reset_prefix_cache",
        "args": {},
        "result": False,
        "state": {
            "free": [],
            "free_count": 0,
            "usage": 1.0,
            "refs": [
                [1, 1],
                [2, 1],
                [3, 1],
                [4, 1],
                [5, 1],
                [6, 1],
                [7, 1],
                [8, 1],
                [9, 1],
                [10, 1],
                [11, 1],
                [12, 1],
                [13, 1],
                [14, 1],
                [15, 1],
            ],
            "hashes": {},
            "unmaterialized": [],
        },
    },
    {
        "op": "free",
        "args": {
            "ordered_block_ids": [9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11],
            "evict_first": False,
        },
        "result": None,
        "state": {
            "free": [9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11],
            "free_count": 15,
            "usage": 0.0,
            "refs": [],
            "hashes": {},
            "unmaterialized": [],
        },
    },
    {
        "op": "reset_prefix_cache",
        "args": {},
        "result": True,
        "state": {
            "free": [9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11],
            "free_count": 15,
            "usage": 0.0,
            "refs": [],
            "hashes": {},
            "unmaterialized": [],
        },
    },
    {
        "op": "take_events",
        "args": {},
        "result": [{"kind": "AllBlocksCleared"}],
        "state": {
            "free": [9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11],
            "free_count": 15,
            "usage": 0.0,
            "refs": [],
            "hashes": {},
            "unmaterialized": [],
        },
    },
    {
        "op": "lookup_prefix",
        "args": {"request": "R", "max_blocks": 4, "groups": [0]},
        "result": {"block_ids": [], "num_tokens": 0},
        "state": {
            "free": [9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11],
            "free_count": 15,
            "usage": 0.0,
            "refs": [],
            "hashes": {},
            "unmaterialized": [],
        },
    },
    {
        "op": "alloc",
        "args": {"n": 2},
        "result": [9, 10],
        "state": {
            "free": [1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11],
            "free_count": 13,
            "usage": 0.133333,
            "refs": [[9, 1], [10, 1]],
            "hashes": {},
            "unmaterialized": [],
        },
    },
]


def test_qwen3_block_pool_trace_matches_golden():
    trace = run_qwen3_trace()
    rows = [row.as_dict() for row in trace.rows]
    assert rows == GOLDEN_TRACE
    # The golden is JSON-stable for a cross-language (C++) parity runner.
    assert json.loads(trace_to_json(trace)) == rows
    assert [row["op"] for row in rows].count("alloc") == 8
    assert [row["op"] for row in rows].count("free") == 5
    assert [row["op"] for row in rows].count("take_events") == 8


def test_qwen3_construction_uses_unitary_full_attention_pool():
    manager = make_qwen3_manager()
    coordinator: KVCacheCoordinator = manager.coordinator
    assert type(manager) is KVCacheManager
    assert type(coordinator) is UnitaryKVCacheCoordinator
    assert len(manager.kv_cache_config.kv_cache_groups) == 1
    assert len(coordinator.single_type_managers) == 1
    assert type(coordinator.single_type_managers[0]) is FullAttentionManager
    assert manager.block_pool is coordinator.block_pool
    pool = manager.block_pool
    assert pool.num_gpu_blocks == NUM_GPU_BLOCKS
    assert pool.hash_block_size == BLOCK_SIZE
    assert pool.enable_caching is True
    assert pool.enable_kv_cache_events is True
    assert pool.num_hash_lookahead_tokens == 0
    assert pool.medium == MEDIUM_GPU
    assert pool.get_num_free_blocks() == NUM_USABLE_BLOCKS
    assert pool.get_usage() == 0.0
    assert manager.kv_cache_config.has_mamba_layers is False
    assert coordinator.enable_partial_hash_hits is False
    assert manager.mamba_shared_prefix_checkpoint is False
    assert manager.state_checkpoint_alignment is None
    assert manager.retained_hit_group_ids == ()


def test_null_block_identity_and_non_evictability():
    manager = make_qwen3_manager()
    pool = manager.block_pool
    null = pool.null_block
    assert null is pool.blocks[0]
    assert null.block_id == 0
    assert null.is_null
    assert null.ref_cnt == 0
    assert null.block_hash is None
    assert null.block_hash_num_tokens is None
    assert all(
        block is not null for block in pool.free_block_queue.iter_blocks_after(None)
    )
    assert not pool.is_block_writable(null)

    # touch/free/evict special-case the null block: its refcount is never
    # maintained and it is never hashed or queued.
    pool.touch([null])
    pool.free_blocks([null])
    pool.evict_blocks({0})
    assert null.ref_cnt == 0
    assert null.block_hash is None
    assert pool.get_num_free_blocks() == NUM_USABLE_BLOCKS
    assert pool.get_usage() == 0.0
    assert pool.take_events() == []

    # Draining the pool returns every non-null block and never the null block.
    allocated = [block.block_id for block in pool.get_new_blocks(NUM_USABLE_BLOCKS)]
    assert allocated == list(range(1, NUM_GPU_BLOCKS))
    assert pool.get_num_free_blocks() == 0
    assert pool.get_usage() == 1.0
    with pytest.raises(ValueError, match="Cannot get 1 free blocks"):
        pool.get_new_blocks(1)

    # Reset cannot evict live blocks; the null block survives it unchanged.
    assert pool.reset_prefix_cache() is False
    assert pool.null_block is null
    pool.free_blocks([pool.blocks[block_id] for block_id in allocated])
    assert pool.reset_prefix_cache() is True
    assert pool.null_block is null
    assert null.is_null and null.ref_cnt == 0 and null.block_hash is None
    assert pool.blocks[0] is null
    assert all(
        block is not null for block in pool.free_block_queue.iter_blocks_after(None)
    )
    events = pool.take_events()
    assert [type(event) for event in events] == [AllBlocksCleared]
    assert [block.block_id for block in pool.get_new_blocks(1)] == [1]


def test_free_queue_uncached_head_cached_tail_and_lru_eviction():
    manager = make_qwen3_manager()
    pool = manager.block_pool
    request = make_request("r", 0, 1, 2, 3)
    blocks = pool.get_new_blocks(4)
    pool.cache_full_blocks(
        request=request,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=4,
        block_size=BLOCK_SIZE,
        kv_cache_group_id=0,
    )
    pool.take_events()
    pool.new_step_starts()

    # Scheduler release order: reversed allocation order, tail block first.
    pool.free_blocks(reversed(blocks))
    expected_tail = [4, 3, 2, 1]
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == [*range(5, NUM_GPU_BLOCKS), *expected_tail]

    # Uncached head (5..15) is handed out before any cached block.
    uncached = pool.get_new_blocks(NUM_USABLE_BLOCKS - 4)
    assert [block.block_id for block in uncached] == list(range(5, NUM_GPU_BLOCKS))
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == expected_tail

    # Cached blocks are evicted LRU-first in free-queue order; each eviction
    # emits BlockRemoved for the hash that block held.
    evicted = pool.get_new_blocks(2)
    assert [block.block_id for block in evicted] == [4, 3]
    events = pool.take_events()
    assert [type(event) for event in events] == [BlockRemoved, BlockRemoved]
    assert [event.block_hashes for event in events] == [
        [_external(request.block_hashes[3])],
        [_external(request.block_hashes[2])],
    ]
    assert all(event.group_idx == 0 for event in events)
    assert all(event.medium == MEDIUM_GPU for event in events)
    assert pool.get_cached_block(request.block_hashes[2], [0]) is None
    assert pool.get_cached_block(request.block_hashes[3], [0]) is None
    assert pool.get_cached_block(request.block_hashes[1], [0]) is not None
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == [2, 1]


def test_manager_cache_flow_matches_trace_path():
    manager = make_qwen3_manager()
    pool = manager.block_pool
    assert pool.get_num_free_blocks() == NUM_USABLE_BLOCKS

    a = make_request("a", 0, 1, 2, 3)
    allocated_a = manager.allocate_slots(a, 4 * BLOCK_SIZE)
    assert allocated_a is not None
    assert allocated_a.get_block_ids() == ([1, 2, 3, 4],)
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == list(range(5, NUM_GPU_BLOCKS))
    events = manager.take_events()
    assert len(events) == 1 and isinstance(events[0], BlockStored)
    assert events[0].block_hashes == [_external(h) for h in a.block_hashes]
    manager.new_step_starts()

    b = make_request("b", 0, 1, 2, 3, 4, 5)
    computed, num_hit, boundary = manager.get_computed_blocks(b)
    assert num_hit == 4 * BLOCK_SIZE
    assert boundary == 0
    assert [block.block_id for block in computed.blocks[0]] == [1, 2, 3, 4]
    assert manager.get_num_cached_tokens(b) == 4 * BLOCK_SIZE
    # The lookup is a probe: no refs taken, no queue movement.
    assert pool.get_num_free_blocks() == 11
    allocated_b = manager.allocate_slots(
        b,
        2 * BLOCK_SIZE,
        num_new_computed_tokens=num_hit,
        new_computed_blocks=computed,
    )
    assert allocated_b is not None
    assert allocated_b.get_block_ids() == ([5, 6],)
    assert manager.get_block_ids(b.request_id) == ([1, 2, 3, 4, 5, 6],)
    assert manager.estimate_cached_tokens(b) == 6 * BLOCK_SIZE
    assert [pool.blocks[i].ref_cnt for i in range(1, 7)] == [2, 2, 2, 2, 1, 1]
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == list(range(7, NUM_GPU_BLOCKS))
    events = manager.take_events()
    assert len(events) == 1 and isinstance(events[0], BlockStored)
    assert events[0].block_hashes == [_external(h) for h in b.block_hashes[4:6]]
    assert events[0].parent_block_hash == _external(b.block_hashes[3])
    manager.new_step_starts()

    # A still holds the shared prefix after its release: refs 2 -> 1 and the
    # blocks never enter the free queue.
    manager.free(a)
    assert [pool.blocks[i].ref_cnt for i in range(1, 5)] == [1, 1, 1, 1]
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == list(range(7, NUM_GPU_BLOCKS))
    manager.free(b)
    assert [pool.blocks[i].ref_cnt for i in range(1, 7)] == [0] * 6
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == [*range(7, NUM_GPU_BLOCKS), 6, 5, 4, 3, 2, 1]
    assert pool.get_num_free_blocks() == NUM_USABLE_BLOCKS
    assert manager.take_events() == []


def test_events_payload_and_evict_before_store_order():
    manager = make_qwen3_manager()
    pool = manager.block_pool
    request = make_request("r", 0, 1, 2, 3)
    assert manager.allocate_slots(request, 4 * BLOCK_SIZE) is not None
    events = manager.take_events()
    assert len(events) == 1
    event = events[0]
    assert isinstance(event, BlockStored)
    assert event.block_hashes == [_external(h) for h in request.block_hashes]
    assert event.parent_block_hash is None
    assert list(event.token_ids) == list(request.all_token_ids)
    assert event.block_size == BLOCK_SIZE
    assert event.group_idx == 0
    assert event.medium == MEDIUM_GPU
    assert event.lora_id is None and event.lora_name is None
    assert event.session_id is None
    assert event.extra_keys == [None] * 4
    assert event.lookahead_token_ids is None
    assert event.kv_cache_spec_kind == KVCacheSpecKind.FULL_ATTENTION.value
    assert event.kv_cache_spec_sliding_window is None
    assert event.locality is None and event.ownership is None
    assert pool.kv_event_queue == []
    assert manager.take_events() == []

    manager.new_step_starts()
    manager.free(request)
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == [*range(5, NUM_GPU_BLOCKS), 4, 3, 2, 1]

    # Consume the uncached head so the next allocation must evict the cached
    # LRU tail 4,3,2,1 (h3,h2,h1,h0), then cache new blocks on those ids.
    assert [block.block_id for block in pool.get_new_blocks(11)] == list(
        range(5, NUM_GPU_BLOCKS)
    )
    old_hashes = [_external(h) for h in request.block_hashes]
    new_request = make_request("new", 10, 11, 12, 13)
    allocated = manager.allocate_slots(new_request, 4 * BLOCK_SIZE)
    assert allocated is not None
    assert allocated.get_block_ids() == ([4, 3, 2, 1],)
    events = manager.take_events()
    assert [type(event) for event in events] == [BlockRemoved] * 4 + [BlockStored]
    assert [event.block_hashes for event in events[:4]] == [
        [block_hash] for block_hash in reversed(old_hashes)
    ]
    assert all(
        event.group_idx == 0 and event.medium == MEDIUM_GPU for event in events[:4]
    )
    stored = events[-1]
    assert isinstance(stored, BlockStored)
    assert stored.block_hashes == [_external(h) for h in new_request.block_hashes]
    assert stored.parent_block_hash is None
    assert list(stored.token_ids) == list(new_request.all_token_ids)
    for i, block_id in enumerate([4, 3, 2, 1]):
        cached = pool.get_cached_block(new_request.block_hashes[i], [0])
        assert cached is not None and cached[0].block_id == block_id


def test_emit_cached_block_events_reports_reused_prefix():
    manager = make_qwen3_manager()
    pool = manager.block_pool
    cached_request = make_request("cached", 0, 1, 2, 3)
    assert manager.allocate_slots(cached_request, 4 * BLOCK_SIZE) is not None
    manager.take_events()
    manager.new_step_starts()

    hit_request = make_request("hit", 0, 1, 2, 3, 4)
    hit_request.kv_cache_report_mode = "full"
    computed, num_hit, _ = manager.get_computed_blocks(hit_request)
    assert num_hit == 4 * BLOCK_SIZE
    assert [block.block_id for block in computed.blocks[0]] == [1, 2, 3, 4]
    # Probing the cache takes no refs and leaves the free queue untouched.
    assert pool.get_num_free_blocks() == 11
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == list(range(5, NUM_GPU_BLOCKS))
    events = manager.take_events()
    assert len(events) == 1 and isinstance(events[0], BlockStored)
    event = events[0]
    assert event.block_hashes == [_external(h) for h in hit_request.block_hashes[:4]]
    assert event.parent_block_hash is None
    assert list(event.token_ids) == list(hit_request.all_token_ids)[: 4 * BLOCK_SIZE]
    assert event.block_size == BLOCK_SIZE
    assert event.group_idx == 0
    assert event.medium == MEDIUM_GPU
    assert event.kv_cache_spec_kind == KVCacheSpecKind.FULL_ATTENTION.value
    assert event.kv_cache_spec_sliding_window is None
    assert event.extra_keys == [None] * 4
    assert event.lookahead_token_ids is None
    assert pool.get_num_free_blocks() == 11
    assert manager.take_events() == []


def test_evict_blocks_removes_only_given_hash_key():
    manager = make_qwen3_manager()
    pool = manager.block_pool
    request = make_request("r", 0, 1, 2, 3)
    assert manager.allocate_slots(request, 4 * BLOCK_SIZE) is not None
    manager.new_step_starts()
    manager.take_events()
    manager.free(request)

    # Evicting block 2 removes only the hash key it owns (h1); the other keys
    # in the chain stay indexed and the block keeps its position in the queue.
    manager.evict_blocks({2})
    events = manager.take_events()
    assert len(events) == 1 and isinstance(events[0], BlockRemoved)
    assert events[0].block_hashes == [_external(request.block_hashes[1])]
    assert events[0].group_idx == 0 and events[0].medium == MEDIUM_GPU
    assert pool.get_cached_block(request.block_hashes[0], [0]) is not None
    assert pool.get_cached_block(request.block_hashes[1], [0]) is None
    assert pool.get_cached_block(request.block_hashes[2], [0]) is not None
    assert pool.get_cached_block(request.block_hashes[3], [0]) is not None
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == [*range(5, NUM_GPU_BLOCKS), 4, 3, 2, 1]
    assert pool.blocks[2].block_hash is None
    assert all(pool.blocks[i].block_hash is not None for i in (1, 3, 4))

    # Downstream keys are still present, but a prefix lookup stops at the gap.
    lookup = make_request("lookup", 0, 1, 2, 3)
    computed, num_hit, _ = manager.get_computed_blocks(lookup)
    assert num_hit == BLOCK_SIZE
    assert [block.block_id for block in computed.blocks[0]] == [1]


def test_reset_prefix_cache_contract():
    manager = make_qwen3_manager()
    pool = manager.block_pool
    request = make_request("r", 0, 1)
    allocated = manager.allocate_slots(request, 2 * BLOCK_SIZE)
    assert allocated is not None and allocated.get_block_ids() == ([1, 2],)
    manager.new_step_starts()
    manager.take_events()

    queue_before = [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ]
    refs_before = [
        [block.block_id, block.ref_cnt]
        for block in pool.blocks
        if not block.is_null and block.ref_cnt > 0
    ]
    # A failed reset is a strict no-op: no state change and no event.
    assert manager.reset_prefix_cache() is False
    assert manager.take_events() == []
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == queue_before
    assert [
        [block.block_id, block.ref_cnt]
        for block in pool.blocks
        if not block.is_null and block.ref_cnt > 0
    ] == refs_before
    assert pool.get_cached_block(request.block_hashes[0], [0]) is not None

    manager.free(request)
    queue_before = [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ]
    assert queue_before == [*range(3, NUM_GPU_BLOCKS), 2, 1]
    # With only null used, reset clears hashes/state but keeps queue order.
    assert manager.reset_prefix_cache() is True
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == queue_before
    assert pool.cached_block_hashes_by_block == {}
    assert all(
        block.block_hash is None and block.block_hash_num_tokens is None
        for block in pool.blocks
    )
    assert pool.get_cached_block(request.block_hashes[0], [0]) is None
    assert pool.is_block_unmaterialized(pool.blocks[1]) is False
    events = manager.take_events()
    assert [type(event) for event in events] == [AllBlocksCleared]
    # Queue order is preserved: allocation resumes at the uncached head 3, 4.
    assert [block.block_id for block in pool.get_new_blocks(2)] == [3, 4]


def test_qwen3_scope_excludes_aliases_cow_mamba_and_evict_first():
    manager = make_qwen3_manager()
    coordinator = manager.coordinator
    pool = manager.block_pool
    single_manager = coordinator.single_type_managers[0]
    assert type(single_manager) is FullAttentionManager
    assert coordinator.enable_partial_hash_hits is False
    assert manager.kv_cache_config.has_mamba_layers is False
    assert manager.mamba_shared_prefix_checkpoint is False
    assert manager.state_checkpoint_alignment is None
    assert manager.retained_hit_group_ids == ()

    # Cache a 3-block prefix, keep its request alive, then extend it with 37
    # tokens (a partial tail block). Hits stay block-aligned and the tail is
    # neither hashed nor copy-on-write redirected.
    prefix = make_request("prefix", 0, 1, 2)
    assert manager.allocate_slots(prefix, 3 * BLOCK_SIZE) is not None
    manager.new_step_starts()
    manager.take_events()

    partial = make_request("partial", 0, 1, 2, extra_tokens=37)
    computed, num_hit, _ = manager.get_computed_blocks(partial)
    assert num_hit == 3 * BLOCK_SIZE and num_hit % BLOCK_SIZE == 0
    assert [block.block_id for block in computed.blocks[0]] == [1, 2, 3]
    allocated = manager.allocate_slots(
        partial,
        37,
        num_new_computed_tokens=num_hit,
        new_computed_blocks=computed,
    )
    assert allocated is not None and allocated.get_block_ids() == ([4],)
    assert manager.get_block_ids(partial.request_id) == ([1, 2, 3, 4],)
    assert len(partial.block_hashes) == 3
    assert pool.cached_block_hashes_by_block == {}
    assert single_manager._partial_hit_reqs == {}
    assert single_manager._pending_cow_copies == []
    assert manager.take_kv_cache_block_copies() == ([], [])
    assert manager.take_mamba_prefill_checkpoints() == ({}, [])
    assert manager.take_boundary_state_offloads() == {}
    assert pool._reuse_watchers == {}
    # No CoW: block 4 is owned exclusively by `partial`, while the prefix
    # blocks are shared by ordinary refcounts (ref_cnt == 2).
    assert [pool.blocks[i].ref_cnt for i in (1, 2, 3, 4)] == [2, 2, 2, 1]
    assert manager.take_events() == []

    # Freeing the partial request puts its uncached tail at the queue head and
    # appends the cached prefix to the LRU tail.
    manager.free(prefix)
    manager.free(partial)
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == [4, *range(5, NUM_GPU_BLOCKS), 3, 2, 1]

    # The golden trace never uses the evict_first (lazy offload / UMBP) path,
    # alias hashes or reuse watchers.
    trace = run_qwen3_trace()
    assert all(
        row.args["evict_first"] is False for row in trace.rows if row.op == "free"
    )
    assert trace.pool.cached_block_hashes_by_block == {}
    assert trace.pool._reuse_watchers == {}


def test_pop_blocks_for_free_holds_references_until_fence_release():
    manager = make_qwen3_manager()
    pool = manager.block_pool
    request = make_request("r", 0, 1, 2)
    assert manager.allocate_slots(request, 3 * BLOCK_SIZE) is not None
    manager.new_step_starts()
    manager.take_events()

    # The scheduler pops bookkeeping before the fence: the pool still owns the
    # references, so the blocks cannot be handed to another request yet.
    held = manager.pop_blocks_for_free(request)
    assert [block.block_id for block in held] == [1, 2, 3]
    assert manager.get_blocks(request.request_id).get_block_ids() == ([],)
    assert pool.get_num_free_blocks() == 12
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == list(range(4, NUM_GPU_BLOCKS))
    assert [pool.blocks[i].ref_cnt for i in (1, 2, 3)] == [1, 1, 1]

    # At the fence the scheduler calls free_blocks(reversed(blocks)): cached
    # prefix blocks append to the LRU tail in allocation order.
    pool.free_blocks(reversed(held))
    assert pool.get_num_free_blocks() == NUM_USABLE_BLOCKS
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == [*range(4, NUM_GPU_BLOCKS), 3, 2, 1]
    assert [pool.blocks[i].ref_cnt for i in (1, 2, 3)] == [0, 0, 0]


def test_scheduler_step_deferred_release_fence():
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    from .utils import create_requests, create_scheduler

    scheduler = create_scheduler(
        block_size=BLOCK_SIZE,
        num_blocks=NUM_GPU_BLOCKS,
        enable_prefix_caching=True,
        async_scheduling=True,
        max_num_batched_tokens=4096,
        max_model_len=2048,
    )
    # The production gate (overlapping batches + KV-consumer connector) is
    # covered in test_deferred_block_free.py; force the mechanism here so the
    # pool-side fence is frozen independently of the connector.
    scheduler.defer_block_free = True
    manager = scheduler.kv_cache_manager
    coordinator = manager.coordinator
    pool = manager.block_pool
    assert type(coordinator) is UnitaryKVCacheCoordinator
    assert type(coordinator.single_type_managers[0]) is FullAttentionManager
    assert pool.hash_block_size == BLOCK_SIZE
    assert pool.num_gpu_blocks == NUM_GPU_BLOCKS
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == list(range(1, NUM_GPU_BLOCKS))

    request = create_requests(
        num_requests=1,
        num_tokens=3 * BLOCK_SIZE,
        max_tokens=5,
        stop_token_ids=[42],
        block_size=BLOCK_SIZE,
    )[0]
    scheduler.add_request(request)

    def runner_output(scheduler_output):
        req_ids = list(scheduler_output.num_scheduled_tokens)
        return ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[0] for _ in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )

    # Prefill (step 1) plus a speculatively over-scheduled decode (step 2).
    out0 = scheduler.schedule()
    assert out0.num_scheduled_tokens == {request.request_id: 3 * BLOCK_SIZE}
    assert manager.get_block_ids(request.request_id) == ([1, 2, 3],)
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == list(range(4, NUM_GPU_BLOCKS))
    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens == {request.request_id: 1}
    assert manager.get_block_ids(request.request_id) == ([1, 2, 3, 4],)
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == list(range(5, NUM_GPU_BLOCKS))
    assert scheduler.sched_step_seq == 2
    assert scheduler.processed_step_seq == 0
    # Blocks 1..3 are full and cached; the decode block 4 is not hashed yet.
    assert [i for i in range(1, 5) if pool.blocks[i].block_hash is not None] == [
        1,
        2,
        3,
    ]

    # Abort while both steps are in flight: bookkeeping is popped, but the pool
    # is untouched and the blocks stay held against the newest step fence.
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert len(scheduler.deferred_frees) == 1
    fence, held_blocks = scheduler.deferred_frees[0]
    assert fence == 2
    assert [block.block_id for block in held_blocks] == [1, 2, 3, 4]
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == list(range(5, NUM_GPU_BLOCKS))
    assert pool.get_num_free_blocks() == 11
    assert manager.get_blocks(request.request_id).get_block_ids() == ([],)

    # Step 1's output does not cross the fence: blocks are still withheld.
    scheduler.update_from_output(out0, runner_output(out0))
    assert scheduler.processed_step_seq == 1
    assert len(scheduler.deferred_frees) == 1
    assert pool.get_num_free_blocks() == 11
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == list(range(5, NUM_GPU_BLOCKS))

    # Only the newest in-flight step's output releases them, in scheduler free
    # order: uncached block 4 is prepended to the head, cached blocks 3,2,1 are
    # appended to the LRU tail.
    scheduler.update_from_output(out1, runner_output(out1))
    assert scheduler.processed_step_seq == 2
    assert not scheduler.deferred_frees
    assert pool.get_num_free_blocks() == NUM_USABLE_BLOCKS
    assert [
        block.block_id for block in pool.free_block_queue.iter_blocks_after(None)
    ] == [4, *range(5, NUM_GPU_BLOCKS), 3, 2, 1]
    assert pool.blocks[4].block_hash is None
    assert all(pool.blocks[i].block_hash is not None for i in (1, 2, 3))
