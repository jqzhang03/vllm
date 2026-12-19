# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Python adapter for the P2 C++ logical GPU block pool prototype.

Status: **opt-in prototype, not wired into production.**  No Scheduler,
KVCacheManager or Coordinator code calls this module, no config flag selects
it, and the production Python ``BlockPool`` remains the only backend.  See
``cache/p2/P2_NOTES.md`` for the proposed injection path.

The C++ pool (``csrc/native_kv_block_pool.{h,cpp}``, exposed by the separate
``vllm.native_kv_block_pool_C`` extension) owns only block metadata: fixed
block ids 0..N-1, reference counts, the free queue, the prefix-cache hash
index, the unmaterialized set and an ordered outbox of state transitions.
This module:

* loads the separate extension (never ``vllm.fs_io_C``),
* translates outbox records into real ``KVCacheEvent`` objects using Python
  ``Request`` metadata (the C++ pool does not know token ids),
* validates the strict single-group Qwen3 FullAttention startup contract,
* replays the frozen 40-row trace from
  ``tests/v1/core/test_block_pool_trace.py`` against the C++ pool, and reports
  row-level diffs against ``GOLDEN_TRACE``.

Contract scope (matching the frozen trace): one FullAttention group,
``block_size == hash_block_size``, ``num_hash_lookahead_tokens == 0``,
``enable_caching=True``, ``dcp_world_size == 1``, no partial hits, no CoW, no
Mamba/SWA groups, no reuse watchers, no metrics collector and no multi-pool
deferred frees.  Unsupported configurations are rejected by
:func:`validate_native_pool_support`; they are not silently downgraded.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    ExternalBlockHash,
    maybe_convert_block_hash,
    resolve_block_hashes,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.request import Request

_NATIVE_MODULE = None


def load_native_block_pool_module():
    """Import the separate ``vllm.native_kv_block_pool_C`` abi3 extension."""
    global _NATIVE_MODULE
    if _NATIVE_MODULE is None:
        from vllm import native_kv_block_pool_C

        _NATIVE_MODULE = native_kv_block_pool_C
    return _NATIVE_MODULE


class UnsupportedNativePoolConfig(ValueError):
    """The opt-in native pool does not support this configuration/path."""


# Only the tiering offloading connector is on the validated Qwen3 path.  The
# check is by class name here so the adapter does not import connector modules
# (and the scheduler wiring stays untouched during the experiment window).
SUPPORTED_CONNECTOR_TYPES = frozenset({"OffloadingConnector"})


def _validate_connector(connector: Any | None, reasons: list[str]) -> str | None:
    if connector is None:
        return None
    name = connector if isinstance(connector, str) else type(connector).__name__
    if name not in SUPPORTED_CONNECTOR_TYPES:
        reasons.append(
            f"connector {name!r} is not supported (only "
            f"{sorted(SUPPORTED_CONNECTOR_TYPES)})"
        )
    return name


def validate_native_pool_support(
    manager: KVCacheManager,
    *,
    connector: Any | None = None,
    dcp_world_size: int = 1,
    require_connector: bool = False,
) -> dict[str, Any]:
    """Strict startup validation for the opt-in C++ block pool.

    Returns a small contract description when the configuration is supported,
    otherwise raises :class:`UnsupportedNativePoolConfig` listing every reason.
    This is the predicate a Scheduler/Coordinator would call before replacing
    the ``BlockPool``; it is implemented and tested here but **not invoked**
    from production code.
    """
    reasons: list[str] = []
    kv_cache_config = manager.kv_cache_config
    coordinator = manager.coordinator
    pools = [manager.block_pool]

    if type(coordinator).__name__ != "UnitaryKVCacheCoordinator":
        reasons.append(
            f"coordinator {type(coordinator).__name__} is not UnitaryKVCacheCoordinator"
        )
    groups = kv_cache_config.kv_cache_groups
    if len(groups) != 1:
        reasons.append(f"expected 1 KV cache group, got {len(groups)}")
    managers = getattr(coordinator, "single_type_managers", ())
    if len(managers) != 1:
        reasons.append(f"expected 1 single-type manager, got {len(managers)}")
    if managers and type(managers[0]).__name__ != "FullAttentionManager":
        reasons.append(
            f"single-type manager {type(managers[0]).__name__} is not "
            "FullAttentionManager"
        )
    if groups and groups[0].manager_cls.__name__ != "FullAttentionManager":
        reasons.append(
            f"group manager {groups[0].manager_cls.__name__} is not "
            "FullAttentionManager"
        )
    if getattr(coordinator, "enable_partial_hash_hits", True):
        reasons.append("enable_partial_hash_hits is True")
    if getattr(kv_cache_config, "has_mamba_layers", True):
        reasons.append("has_mamba_layers is True")
    if getattr(kv_cache_config, "needs_kv_cache_zeroing", False):
        reasons.append("needs_kv_cache_zeroing is True")
    if getattr(manager, "mamba_shared_prefix_checkpoint", False):
        reasons.append("mamba_shared_prefix_checkpoint is enabled")
    if getattr(manager, "state_checkpoint_alignment", None) is not None:
        reasons.append("state_checkpoint_alignment is set")
    if getattr(manager, "retained_hit_group_ids", ()) != ():
        reasons.append("retained_hit_group_ids is non-empty")
    if getattr(manager, "metrics_collector", None) is not None:
        reasons.append(
            "metrics_collector is enabled (prototype does not wire metrics "
            "collector callbacks)"
        )
    if not getattr(manager, "enable_caching", False):
        reasons.append("enable_caching is False")

    pool = pools[0]
    block_size = getattr(pool, "hash_block_size", None)
    if managers:
        block_size = getattr(managers[0], "block_size", block_size)
    if getattr(pool, "hash_block_size", None) != block_size:
        reasons.append(
            f"hash_block_size {getattr(pool, 'hash_block_size', None)} != "
            f"block_size {block_size}"
        )
    if getattr(pool, "num_hash_lookahead_tokens", 1) != 0:
        reasons.append("num_hash_lookahead_tokens != 0")
    if dcp_world_size != 1 or getattr(coordinator, "dcp_world_size", 1) != 1:
        reasons.append("dcp_world_size != 1")
    if connector is None and require_connector:
        reasons.append("tiering connector is required for the opt-in path (got None)")
    connector_name = _validate_connector(connector, reasons)

    if reasons:
        raise UnsupportedNativePoolConfig(
            "native block pool opt-in rejected: " + "; ".join(reasons)
        )
    return {
        "backend": "cpp-prototype",
        "num_gpu_blocks": getattr(pool, "num_gpu_blocks", None),
        "block_size": block_size,
        "hash_block_size": getattr(pool, "hash_block_size", None),
        "enable_caching": bool(getattr(pool, "enable_caching", False)),
        "enable_kv_cache_events": bool(getattr(pool, "enable_kv_cache_events", False)),
        "num_hash_lookahead_tokens": 0,
        "kv_cache_groups": 1,
        "coordinator": type(coordinator).__name__,
        "manager": type(managers[0]).__name__ if managers else None,
        "connector": connector_name,
        "dcp_world_size": 1,
        "metrics_collector": None,
    }


class NativeBlockPool:
    """Block-id adapter over ``native_kv_block_pool_C.NativeBlockPool``.

    Mirrors the subset of the Python ``BlockPool`` reachable on the Qwen3
    single-group tiering path.  ``cache_full_blocks`` and ``take_events``
    build real ``BlockStored`` / ``BlockRemoved`` / ``AllBlocksCleared``
    objects from the C++ outbox plus Python ``Request`` metadata.  The outbox
    itself contains only block ids and hash keys, so event order is decided by
    the C++ pool while payloads stay in Python.
    """

    def __init__(
        self,
        *,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        block_size: int | None = None,
        num_hash_lookahead_tokens: int = 0,
        medium: str = MEDIUM_GPU,
    ) -> None:
        module = load_native_block_pool_module()
        if block_size is None:
            block_size = hash_block_size
        self._native = module.NativeBlockPool(
            num_blocks=num_gpu_blocks,
            block_size=block_size,
            hash_block_size=hash_block_size,
            enable_caching=enable_caching,
            enable_kv_cache_events=enable_kv_cache_events,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            medium=medium,
        )
        self.num_gpu_blocks = num_gpu_blocks
        self.block_size = block_size
        self.hash_block_size = hash_block_size
        self.enable_caching = enable_caching
        self.enable_kv_cache_events = enable_kv_cache_events
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.medium = medium
        self._pending_events: list[KVCacheEvent] = []
        # Outbox records consumed by the most recent mutating call (tests and
        # debugging only; metrics callbacks are not wired).
        self.last_outbox: list[dict[str, Any]] = []

    # ---- outbox -> Python events ----

    def _build_block_stored(
        self, ctx: dict[str, Any], stored: Sequence[dict[str, Any]]
    ) -> BlockStored:
        request = ctx["request"]
        block_size = ctx["block_size"]
        num_cached = ctx["num_cached_blocks"]
        num_full = ctx["num_full_blocks"]
        hashes = [maybe_convert_block_hash(BlockHash(rec["hash"])) for rec in stored]
        if num_cached == 0:
            parent: ExternalBlockHash | None = None
        else:
            parent = maybe_convert_block_hash(
                BlockHash(ctx["block_hashes"][num_cached - 1])
            )
        token_ids = list(
            request.all_token_ids[num_cached * block_size : num_full * block_size]
        )
        lora_request = getattr(request, "lora_request", None)
        # KVCacheManager.take_events() normally annotates this from
        # kv_cache_event_metadata; the adapter sets the single supported kind.
        from vllm.v1.kv_cache_interface import KVCacheSpecKind

        return BlockStored(
            block_hashes=hashes,
            parent_block_hash=parent,
            token_ids=token_ids,
            block_size=block_size,
            lora_id=lora_request.adapter_id if lora_request else None,
            medium=self.medium,
            lora_name=lora_request.name if lora_request else None,
            # Extra keys (multimodal / cache salt / prompt embeds) are not
            # assembled by the prototype adapter; the Qwen3 text-only trace has
            # none.  See cache/p2/P2_NOTES.md for the remaining payload gap.
            extra_keys=[None] * len(hashes),
            group_idx=ctx["group_idx"],
            kv_cache_spec_kind=KVCacheSpecKind.FULL_ATTENTION.value,
            kv_cache_spec_sliding_window=None,
            session_id=getattr(request, "session_id", None),
            lookahead_token_ids=None,
        )

    def _drain_outbox(self, event_ctx: dict[str, Any] | None = None):
        records = self._native.take_outbox()
        self.last_outbox = records
        stored: list[dict[str, Any]] = []
        for rec in records:
            kind = rec["kind"]
            if kind == "hash_removed":
                if self.enable_kv_cache_events:
                    self._pending_events.append(
                        BlockRemoved(
                            block_hashes=[
                                maybe_convert_block_hash(BlockHash(rec["hash"]))
                            ],
                            medium=self.medium,
                            group_idx=rec["group_idx"],
                        )
                    )
            elif kind == "hash_stored":
                stored.append(rec)
            elif kind == "all_blocks_cleared" and self.enable_kv_cache_events:
                self._pending_events.append(AllBlocksCleared())
            # "allocated" / "evicted" / "accessed" are metrics hooks.  The
            # prototype does not wire KVCacheMetricsCollector; startup
            # validation rejects a manager that enables it.
        if (
            event_ctx is not None
            and self.enable_kv_cache_events
            and event_ctx["num_cached_blocks"] < event_ctx["num_full_blocks"]
        ):
            # Python BlockPool appends one BlockStored per cache_full_blocks
            # call that has at least one new full block, after any removals.
            self._pending_events.append(self._build_block_stored(event_ctx, stored))
        return records

    # ---- BlockPool-like operations on block ids ----

    def get_new_blocks(self, num_blocks: int) -> list[int]:
        ids = self._native.get_new_blocks(num_blocks)
        self._drain_outbox()
        return ids

    def cache_full_blocks(
        self,
        request: Request,
        block_ids: Sequence[int],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_id: int = 0,
        materialized: bool = False,
    ) -> None:
        block_ids_list = [int(block_id) for block_id in block_ids]
        block_hashes = resolve_block_hashes(
            request.block_hashes, self.hash_block_size, block_size
        )
        if len(block_ids_list) < num_full_blocks:
            raise ValueError("block_ids must cover num_full_blocks entries")
        hashes = [bytes(block_hashes[i]) for i in range(num_full_blocks)]
        self._native.cache_full_blocks(
            block_ids=block_ids_list,
            hashes=hashes,
            num_cached_blocks=num_cached_blocks,
            num_full_blocks=num_full_blocks,
            block_size=block_size,
            group_idx=kv_cache_group_id,
            materialized=materialized,
        )
        self._drain_outbox(
            {
                "request": request,
                "block_hashes": hashes,
                "num_cached_blocks": num_cached_blocks,
                "num_full_blocks": num_full_blocks,
                "block_size": block_size,
                "group_idx": kv_cache_group_id,
            }
        )

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[int] | None:
        if kv_cache_group_ids != [0]:
            raise ValueError("NativeBlockPool prototype supports only kv cache group 0")
        primary = self._native.get_cached_block(hash=bytes(block_hash))
        return None if primary is None else [primary]

    def lookup_prefix(self, block_hashes: Sequence[BlockHash]) -> list[int]:
        """Primary block ids of the longest cached prefix (stops at a miss)."""
        return self._native.lookup_prefix(
            hashes=[bytes(block_hash) for block_hash in block_hashes]
        )

    def touch(self, block_ids: Iterable[int]) -> None:
        self._native.touch(block_ids=[int(block_id) for block_id in block_ids])
        self._drain_outbox()

    def free_blocks(
        self, ordered_block_ids: Iterable[int], evict_first: bool = False
    ) -> None:
        self._native.free_blocks(
            ordered_block_ids=[int(block_id) for block_id in ordered_block_ids],
            evict_first=evict_first,
        )
        self._drain_outbox()

    def evict_blocks(self, block_ids: Iterable[int]) -> None:
        # Iteration order is the caller's; the trace recorder sorts ids like
        # BlockPoolTrace.evict does.  BlockPool itself iterates a set.
        self._native.evict_blocks(block_ids=[int(block_id) for block_id in block_ids])
        self._drain_outbox()

    def new_step_starts(self) -> None:
        self._native.new_step_starts()

    def reset_prefix_cache(self) -> bool:
        result = self._native.reset_prefix_cache()
        self._drain_outbox()
        return result

    def take_events(self) -> list[KVCacheEvent]:
        events = self._pending_events
        self._pending_events = []
        return events

    # ---- parity / introspection surface ----

    def get_num_free_blocks(self) -> int:
        return self._native.get_num_free_blocks()

    def get_usage(self) -> float:
        return self._native.get_usage()

    def get_num_uncached_free_blocks(self, limit: int) -> int:
        return self._native.get_num_uncached_free_blocks(limit=limit)

    def free_order(self) -> list[int]:
        return self._native.free_order()

    def refs(self) -> list[list[int]]:
        return self._native.refs()

    def hash_index(self) -> dict[bytes, list[int]]:
        """``{raw BlockHash: [primary, duplicates in insertion order]}``."""
        return self._native.hash_index()

    def unmaterialized_ids(self) -> list[int]:
        return self._native.unmaterialized_ids()

    def ref_count(self, block_id: int) -> int:
        return self._native.ref_count(block_id=block_id)

    def is_block_unmaterialized(self, block_id: int) -> bool:
        return self._native.is_block_unmaterialized(block_id=block_id)

    def is_block_writable(self, block_id: int) -> bool:
        return self._native.is_block_writable(block_id=block_id)

    def block_info(self, block_id: int) -> dict[str, Any]:
        return self._native.block_info(block_id=block_id)


# ---------------------------------------------------------------------------
# Golden-trace parity recorder for the native pool
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeTraceRow:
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


class NativeBlockPoolTrace:
    """Record the same rows as ``BlockPoolTrace`` while driving the C++ pool.

    Requests and hash labels are registered exactly like
    ``BlockPoolTrace.add_request`` (first-seen labels ``h0``..``h7``), so the
    resulting rows are directly comparable with ``GOLDEN_TRACE``.
    """

    def __init__(
        self,
        pool: NativeBlockPool,
        *,
        init_meta: dict[str, Any] | None = None,
    ) -> None:
        self.pool = pool
        self.requests: dict[str, Request] = {}
        self.rows: list[NativeTraceRow] = []
        self._labels: dict[BlockHash, str] = {}
        self._hash_by_label: dict[str, BlockHash] = {}
        self._external_labels: dict[ExternalBlockHash, str] = {}
        meta = {
            "kv_cache_groups": 1,
            "coordinator": "UnitaryKVCacheCoordinator",
            "manager": "FullAttentionManager",
        }
        if init_meta is not None:
            meta.update(init_meta)
        self.init_meta = meta

    def register_request(self, request_id: str, request: Request) -> Request:
        self.requests[request_id] = request
        for block_hash in request.block_hashes:
            if block_hash in self._labels:
                continue
            label = f"h{len(self._labels)}"
            self._labels[block_hash] = label
            self._hash_by_label[label] = block_hash
            external = maybe_convert_block_hash(block_hash)
            assert self._external_labels.get(external, label) == label
            self._external_labels[external] = label
        return request

    def _record(self, op: str, args: dict[str, Any], result: Any) -> None:
        self.rows.append(NativeTraceRow(op, args, result, self._snapshot()))

    def _snapshot(self) -> dict[str, Any]:
        hashes: dict[str, list[int]] = {}
        for key, ids in self.pool.hash_index().items():
            hashes[self._labels[BlockHash(key)]] = list(ids)
        return {
            "free": self.pool.free_order(),
            "free_count": self.pool.get_num_free_blocks(),
            "usage": round(self.pool.get_usage(), 6),
            "refs": self.pool.refs(),
            "hashes": hashes,
            "unmaterialized": self.pool.unmaterialized_ids(),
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
        pool = self.pool
        args = {
            "num_gpu_blocks": pool.num_gpu_blocks,
            "block_size": pool.block_size,
            "hash_block_size": pool.hash_block_size,
            "num_hash_lookahead_tokens": pool.num_hash_lookahead_tokens,
            "enable_caching": pool.enable_caching,
            "enable_kv_cache_events": pool.enable_kv_cache_events,
            "kv_cache_groups": self.init_meta["kv_cache_groups"],
            "coordinator": self.init_meta["coordinator"],
            "manager": self.init_meta["manager"],
        }
        self._record("init", args, {"null_block_id": 0})

    def alloc(self, n: int) -> list[int]:
        ids = self.pool.get_new_blocks(n)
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
        self.pool.cache_full_blocks(
            request=request,
            block_ids=block_ids,
            num_cached_blocks=num_cached_blocks,
            num_full_blocks=len(block_ids),
            block_size=self.pool.block_size,
            kv_cache_group_id=0,
            materialized=materialized,
        )
        new_hashes = [
            self._labels[request.block_hashes[i]]
            for i in range(num_cached_blocks, len(block_ids))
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
            result[label] = None if cached is None else list(cached)
        self._record(
            "lookup_hashes", {"hashes": list(labels), "groups": groups}, result
        )
        return result

    def lookup_prefix(self, request_id: str, max_blocks: int) -> dict[str, Any]:
        request = self.requests[request_id]
        block_ids = self.pool.lookup_prefix(request.block_hashes[:max_blocks])
        result = {
            "block_ids": block_ids,
            "num_tokens": len(block_ids) * self.pool.block_size,
        }
        self._record(
            "lookup_prefix",
            {"request": request_id, "max_blocks": max_blocks, "groups": [0]},
            result,
        )
        return result

    def touch(self, block_ids: list[int]) -> None:
        self.pool.touch(block_ids)
        self._record("touch", {"block_ids": list(block_ids)}, None)

    def free(self, ordered_block_ids: list[int], evict_first: bool = False) -> None:
        self.pool.free_blocks(ordered_block_ids, evict_first=evict_first)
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
        self.pool.evict_blocks(ids)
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


_QWEN3_REQUEST_ORDER = ("A", "B", "C", "D", "R")


def run_native_qwen3_trace(
    requests: dict[str, Request],
    *,
    num_gpu_blocks: int = 16,
    block_size: int = 64,
    hash_block_size: int = 64,
    init_meta: dict[str, Any] | None = None,
) -> NativeBlockPoolTrace:
    """Run the fixed Qwen3 scenario against the C++ pool.

    Mirrors ``tests/v1/core/test_block_pool_trace.py:run_qwen3_trace()`` line
    for line, using the same ``Request`` objects (and therefore the same
    chained block hashes and labels) as the Python baseline.
    """
    pool = NativeBlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=True,
        hash_block_size=hash_block_size,
        enable_kv_cache_events=True,
        block_size=block_size,
        num_hash_lookahead_tokens=0,
    )
    trace = NativeBlockPoolTrace(pool, init_meta=init_meta)
    for request_id in _QWEN3_REQUEST_ORDER:
        trace.register_request(request_id, requests[request_id])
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
    # nothing enters the free queue.  Freeing B releases everything: cached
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

    # All 15 non-null blocks are in use: reset is rejected.
    trace.reset_prefix_cache()
    trace.free([9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11])

    # Reset now succeeds; R's prefix misses and allocation resumes at 9, 10.
    trace.reset_prefix_cache()
    trace.take_events()
    trace.lookup_prefix("R", 4)
    trace.alloc(2)
    return trace


def trace_to_json(trace: NativeBlockPoolTrace) -> str:
    """Stable JSON rendering, comparable with the Python baseline's output."""
    return json.dumps([row.as_dict() for row in trace.rows], indent=2, sort_keys=True)


def diff_trace_rows(
    actual: Sequence[dict[str, Any] | NativeTraceRow],
    expected: Sequence[dict[str, Any] | NativeTraceRow],
) -> list[str]:
    """Return human-readable row-level mismatches; empty means exact parity."""
    diffs: list[str] = []
    if len(actual) != len(expected):
        diffs.append(
            f"row count mismatch: actual={len(actual)} expected={len(expected)}"
        )
    for i, (a_raw, e_raw) in enumerate(zip(actual, expected)):
        a = a_raw.as_dict() if hasattr(a_raw, "as_dict") else a_raw
        e = e_raw.as_dict() if hasattr(e_raw, "as_dict") else e_raw
        for field in ("op", "args", "result", "state"):
            if a.get(field) != e.get(field):
                diffs.append(
                    f"row {i} ({e.get('op')}): {field} mismatch\n"
                    f"  actual:   {json.dumps(a.get(field), sort_keys=True)}\n"
                    f"  expected: {json.dumps(e.get(field), sort_keys=True)}"
                )
    return diffs
