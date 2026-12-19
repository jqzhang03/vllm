# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native DRAM primary tier for ``TieringOffloadingManager``.

Selected with ``kv_connector_extra_config["primary_backend"] = "native"`` when
using ``TieringOffloadingSpec``.  The C++ ``vllm.fs_io_C.NativeDramPool`` owns
everything the Python primary tier keeps in its ``CPUOffloadingManager`` and
``LRUCachePolicy``: slot allocation/free, the key index, reference counts,
write-pending state and the request-rank LRU eviction order.  This manager
keeps the request/admission/event/stats orchestration and reuses the existing
``SharedOffloadRegion`` primary mmap and GPU<->DRAM copy stream unchanged.

Supported configuration is intentionally narrow:

- ``eviction_policy`` must be ``"lru"`` (the default); ARC and custom policies
  are rejected.
- ``cache_policy_module_path`` is rejected (no out-of-tree policies).
- ``store_threshold`` must be below 2; the native pool has no admission
  tracker.
- ``cpu.retain`` / ``cpu.release`` KV hints are not implemented in native
  mode, and request-scoped invalidation hints are ignored.  Requests still
  use the normal LRU path; only the lease-based retention protection differs
  from the Python primary tier.

Everything else mirrors ``CPUPrimaryTierOffloadingManager``: same chunk-id
allocation order, same LRU recency rules, same prepare_store/complete_store
and partial-offer/retry contract, same tiering aliases, and the same
``CPUOffloadingMetrics`` gauge/counter/histogram names.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    ConfigInfoMapping,
    LoadStoreSpec,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.common import (
    CPULoadStoreSpec,
    CPUOffloadingInfo,
    CPUOffloadingMetrics,
)
from vllm.v1.kv_offload.cpu.policies.base import order_request_keys
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.metrics.cache_hit_source import CacheHitSource

try:  # Compiled into vllm.fs_io_C next to the native SSD slot engine.
    from vllm.fs_io_C import NativeDramPool  # pyright: ignore[reportMissingImports]
except ImportError:  # pragma: no cover - exercised only on unbuilt checkouts
    NativeDramPool = None  # type: ignore[assignment,misc]

logger = init_logger(__name__)

# Mirrors the lookup_state() values exposed by NativeDramPool.
_DRAM_MISS = 0
_DRAM_HIT = 1
_DRAM_WRITE_PENDING = 2

# How many finished req_ids to remember for detecting late accesses.
_MAX_RECENTLY_FINISHED_REQ_IDS = 1024

_NATIVE_UNSUPPORTED_HINT = (
    "primary_backend='native' only implements LRU eviction; set "
    "eviction_policy='lru', remove cache_policy_module_path and keep "
    "store_threshold < 2"
)


def validate_native_primary_config(extra_config: Mapping[str, Any]) -> None:
    """Reject ``TieringOffloadingSpec`` options the native primary tier lacks."""
    eviction_policy = extra_config.get("eviction_policy", "lru")
    if eviction_policy != "lru":
        raise ValueError(
            f"primary_backend='native' supports eviction_policy='lru' only; "
            f"got {eviction_policy!r}. {_NATIVE_UNSUPPORTED_HINT}."
        )
    if extra_config.get("cache_policy_module_path"):
        raise ValueError(
            "primary_backend='native' does not support out-of-tree cache "
            f"policies (cache_policy_module_path is set). {_NATIVE_UNSUPPORTED_HINT}."
        )
    store_threshold = int(extra_config.get("store_threshold", 0))
    if store_threshold >= 2:
        raise ValueError(
            "primary_backend='native' supports store_threshold < 2 only; "
            f"got {store_threshold}. {_NATIVE_UNSUPPORTED_HINT}."
        )


@dataclass(slots=True)
class _RequestCacheAccess:
    """Cache keys observed by one request, grouped in prefix order."""

    key_groups: dict[int, list[OffloadKey]] = field(default_factory=dict)
    seen_keys: set[OffloadKey] = field(default_factory=set)
    inserted_keys: set[OffloadKey] = field(default_factory=set)
    reused_keys: set[OffloadKey] = field(default_factory=set)
    store_miss_keys: set[OffloadKey] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class EvictionVictim:
    """An LRU chunk retained in the DRAM pool for demotion to a secondary tier."""

    key: OffloadKey
    chunk_id: int


@dataclass(slots=True)
class DeferredStoreResult:
    """A store allocated from free slots only, and the capacity it still needs."""

    output: PrepareStoreOutput
    capacity_shortfall: int


def _positions_for(req_context: ReqContext, keys: Iterable[OffloadKey]) -> list[int]:
    """End-token positions for the native pool: -1 stands for "no position"."""
    positions: list[int] = []
    for key in keys:
        position = req_context.get_offload_key_position(key)
        positions.append(-1 if position is None else int(position))
    return positions


def _removed_details_to_stats(
    stats: OffloadingConnectorStats,
    removed: Sequence[Mapping[str, Any]],
    reason: str,
) -> None:
    """Emit the CPU chunk metrics for chunks the pool reported as removed."""
    now = time.monotonic()
    for info in removed:
        if info["was_ready"]:
            stats.observe_histogram(
                CPUOffloadingMetrics.CPU_CHUNK_LIFETIME,
                now - info["ready_time"],
                labelvalues=(reason,),
            )
        if reason != "eviction":
            continue
        if info["ever_used"]:
            stats.observe_histogram(
                CPUOffloadingMetrics.CPU_CHUNK_IDLE_BEFORE_EVICT,
                now - info["last_demand_time"],
            )
        stats.increase_counter(
            CPUOffloadingMetrics.CPU_CHUNK_EVICTIONS,
            labelvalues=("true" if info["ever_used"] else "false",),
        )


class NativeDramPrimaryTierManager(OffloadingManager):
    """DRAM primary tier whose slot/key/refcount/LRU state lives in C++.

    The public surface matches ``CPUPrimaryTierOffloadingManager`` (the
    ``OffloadingManager`` methods plus the tiering read/write aliases and
    deferred-release helpers) so ``TieringOffloadingManager`` composes it
    unchanged.
    """

    def __init__(
        self,
        num_chunks: int,
        mmap_region: SharedOffloadRegion,
        *,
        cache_policy: str = "lru",
        cache_policy_module_path: str | None = None,
        enable_events: bool = False,
        store_threshold: int = 1,
        max_tracker_size: int = 64_000,
        info: CPUOffloadingInfo | None = None,
    ):
        if NativeDramPool is None:
            raise RuntimeError(
                "NativeDramPool is unavailable: vllm.fs_io_C was built without "
                "the native DRAM pool. Rebuild the fs_io_C extension."
            )
        if cache_policy != "lru":
            raise ValueError(
                f"NativeDramPrimaryTierManager supports eviction_policy='lru' "
                f"only; got {cache_policy!r}."
            )
        if cache_policy_module_path is not None:
            raise ValueError(
                "NativeDramPrimaryTierManager does not support out-of-tree "
                "cache policies (cache_policy_module_path is set)."
            )
        if store_threshold >= 2:
            raise ValueError(
                "NativeDramPrimaryTierManager supports store_threshold < 2 "
                f"only; got {store_threshold}."
            )
        if num_chunks < 0:
            raise ValueError(f"num_chunks must be >= 0, got {num_chunks}")
        region_chunks = getattr(mmap_region, "num_chunks", None)
        if isinstance(region_chunks, int) and region_chunks != num_chunks:
            raise ValueError(
                "mmap_region does not match num_chunks "
                f"({region_chunks} != {num_chunks})"
            )

        self.medium: Medium = Medium.CPU
        self._num_chunks: int = num_chunks
        self._config_info: ConfigInfoMapping = (
            info.as_config_info() if info is not None else {}
        )
        self.store_threshold: int = store_threshold
        self.max_tracker_size: int = max_tracker_size
        self.stores_skipped_in_current_batch: int = 0
        self.allocation_sizes_in_current_batch: list[int] = []

        self._mmap_region = mmap_region
        self._kv_memoryview = mmap_region.create_kv_memoryview()
        chunk_bytes = (
            int(self._kv_memoryview.strides[0]) if self._kv_memoryview.strides else 0
        )
        self._pool: Any = NativeDramPool(
            self._memoryview_address(self._kv_memoryview, num_chunks, chunk_bytes),
            num_chunks,
            chunk_bytes,
        )

        self.events: list[OffloadingEvent] | None = [] if enable_events else None
        self._chunk_stats = OffloadingConnectorStats()
        self._request_accesses: dict[str, _RequestCacheAccess] = {}
        self._finished_req_ids: OrderedDict[str, None] = OrderedDict()
        self._deferred_release_chunk_ids: set[int] = set()
        self._shutdown_done = False

        # Tiering reads ``complete_read`` inside its cascade completion path.
        self.complete_read = self.complete_load

    @staticmethod
    def _memoryview_address(view: memoryview, num_chunks: int, chunk_bytes: int) -> int:
        """Base address of the primary mmap backing ``view`` (metadata only)."""
        if num_chunks == 0 or chunk_bytes == 0:
            return 0
        try:
            import numpy as np

            array = np.asarray(view)
            return int(array.ctypes.data)
        except Exception:
            return 0

    # --- request access tracking (matches CPUOffloadingManager) ---

    def _get_request_cache_access(self, req_context: ReqContext) -> _RequestCacheAccess:
        state = self._request_accesses.get(req_context.req_id)
        if state is None:
            if req_context.req_id in self._finished_req_ids:
                del self._finished_req_ids[req_context.req_id]
                logger.warning(
                    "Request %s used the CPU offload cache after it finished; "
                    "tracking it as a new request.",
                    req_context.req_id,
                )
            state = _RequestCacheAccess()
            self._request_accesses[req_context.req_id] = state
        return state

    def _record_request_cache_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
        inserted_keys: Iterable[OffloadKey] = (),
        reused_keys: Iterable[OffloadKey] = (),
    ) -> None:
        state = self._get_request_cache_access(req_context)
        new_keys: list[OffloadKey] = []
        for key in keys:
            if key in state.seen_keys:
                continue
            group_idx = get_offload_group_idx(key)
            state.key_groups.setdefault(group_idx, []).append(key)
            state.seen_keys.add(key)
            new_keys.append(key)
        if new_keys:
            self._pool.on_request_access(
                new_keys, req_context.req_id, _positions_for(req_context, new_keys)
            )
        state.inserted_keys.update(inserted_keys)
        # Re-reading a chunk inserted by this request is an internal transfer
        # (for example, a tiering cascade), not a second cache access.
        state.reused_keys.update(
            key for key in reused_keys if key not in state.inserted_keys
        )

    def _mark_demands(self, keys: Iterable[OffloadKey], at: float) -> None:
        newly_used = self._pool.on_demand(list(keys), at)
        for info in newly_used:
            self._chunk_stats.observe_histogram(
                CPUOffloadingMetrics.CPU_CHUNK_TIME_TO_FIRST_DEMAND,
                at - info["ready_time"],
            )

    def on_demand(self, keys: Iterable[OffloadKey], at: float) -> None:
        """Record consumer demand on the keys still resident at time ``at``."""
        self._mark_demands(keys, at)

    # --- chunk helpers ---

    def _add_removed_event(self, keys: Iterable[OffloadKey]) -> None:
        key_list = list(keys)
        if key_list and self.events is not None:
            self.events.append(
                OffloadingEvent(keys=key_list, medium=self.medium, removed=True)
            )

    def invalidate(self, keys: Iterable[OffloadKey]) -> list[OffloadKey]:
        """Drop unpinned keys now; pinned ones are dropped at last release."""
        result = self._pool.invalidate(list(keys))
        return self._remove_reported(result, "invalidation")

    def _remove_reported(
        self,
        result: Mapping[str, Any],
        reason: str,
        *,
        metadata_only: bool = False,
    ) -> list[OffloadKey]:
        removed_keys: list[OffloadKey] = result["removed_keys"]
        _removed_details_to_stats(self._chunk_stats, result["removed"], reason)
        if removed_keys and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=list(removed_keys),
                    medium=self.medium,
                    removed=True,
                    metadata_only=metadata_only,
                )
            )
        return removed_keys

    # --- OffloadingManager surface ---

    def get_num_available_chunks(self) -> int:
        """Chunks allocatable now: free plus idle (evictable) cached chunks."""
        return self._pool.get_num_available_chunks()

    def get_num_free_chunks(self) -> int:
        """Chunks allocatable without evicting any resident DRAM data."""
        return self._pool.num_free()

    def is_evictable(self, key: OffloadKey) -> bool | None:
        return self._pool.is_evictable(key)

    def is_invalidated(self, key: OffloadKey) -> bool:
        """Whether an invalidated chunk of the key waits for its transfers."""
        return self._pool.is_invalidated(key)

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        self._finished_req_ids.pop(req_context.req_id, None)
        self._get_request_cache_access(req_context)
        return RequestOffloadingContext()

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        state = self._pool.lookup_state(key)
        if state == _DRAM_HIT:
            return LookupResult.HIT
        if state == _DRAM_WRITE_PENDING:
            return LookupResult.HIT_PENDING
        return LookupResult.MISS

    @override
    def commit_hits(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> Mapping[OffloadKey, CacheHitSource] | None:
        if not keys or any(
            self.lookup(key, req_context) is LookupResult.MISS for key in keys
        ):
            return None
        return dict.fromkeys(keys, CacheHitSource.HOST)

    def _prepare_load(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        record_access: bool,
    ) -> LoadStoreSpec:
        key_list = list(keys)
        if record_access:
            self._mark_demands(key_list, time.monotonic())
        chunk_ids = self._pool.prepare_load(key_list)
        if record_access:
            self._record_request_cache_access(
                key_list, req_context, reused_keys=key_list
            )
        return CPULoadStoreSpec(chunk_ids)

    @override
    def prepare_load(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        return self._prepare_load(keys, req_context, record_access=True)

    def complete_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        result = self._pool.complete_load(list(keys))
        self._remove_reported(result, "invalidation")

    @override
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        return self._prepare_store(keys, req_context, allow_partial=True, drain=drain)[
            0
        ]

    def prepare_store_deferred(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        drain: bool = False,
    ) -> DeferredStoreResult | None:
        """Allocate a store from free slots only; never evict inside the pool.

        ``capacity_shortfall`` is the number of offered chunks that still need
        DRAM slots before the whole offer fits.  The caller demotes victims for
        that capacity and retries the offer on a later step.
        """
        output, shortfall = self._prepare_store(
            keys,
            req_context,
            allow_partial=True,
            drain=drain,
            allow_inline_eviction=False,
        )
        if output is None:
            return None
        return DeferredStoreResult(output=output, capacity_shortfall=shortfall)

    def _prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        allow_partial: bool = False,
        drain: bool = False,
        allow_inline_eviction: bool = True,
    ) -> tuple[PrepareStoreOutput | None, int]:
        keys = list(keys)
        state = self._get_request_cache_access(req_context)
        # Partition the original offer before admission filtering.  Ready
        # resident chunks are request reuses; other resident keys are pending
        # writes or invalidated chunks that are still holding their slots.
        keys_to_store: list[OffloadKey] = []
        ready_existing_keys: list[OffloadKey] = []
        evictable_existing_keys: set[OffloadKey] = set()
        for key in keys:
            lookup_state = self._pool.lookup_state(key)
            if lookup_state == _DRAM_MISS:
                keys_to_store.append(key)
                continue
            if lookup_state == _DRAM_HIT:
                ready_existing_keys.append(key)
            if self._pool.is_evictable(key):
                evictable_existing_keys.add(key)

        new_store_misses = [
            key for key in keys_to_store if key not in state.store_miss_keys
        ]
        if new_store_misses:
            state.store_miss_keys.update(new_store_misses)

        recorded_keys = set(keys_to_store)
        recorded_keys.update(ready_existing_keys)
        self._record_request_cache_access(
            (key for key in keys if key in recorded_keys),
            req_context,
            reused_keys=ready_existing_keys,
        )

        if not keys_to_store:
            return (
                PrepareStoreOutput(
                    keys_to_store=[],
                    store_spec=CPULoadStoreSpec([]),
                    evicted_keys=[],
                ),
                0,
            )

        keys_to_retry: list[OffloadKey] = []
        free_chunks = self._pool.num_free()
        capacity_shortfall = max(0, len(keys_to_store) - free_chunks)
        if allow_partial:
            if allow_inline_eviction:
                # Offered chunks are not evicted, so they are not room for the offer.
                num_storable_keys = self._pool.get_num_available_chunks() - len(
                    evictable_existing_keys
                )
            else:
                num_storable_keys = free_chunks
            if len(keys_to_store) > num_storable_keys:
                # Store the lowest positions, so that the groups stay aligned.
                order = {
                    key: (
                        math.inf
                        if (position := req_context.get_offload_key_position(key))
                        is None
                        else position,
                        offer_idx,
                    )
                    for offer_idx, key in enumerate(keys)
                }
                keys_by_position = sorted(keys_to_store, key=order.__getitem__)
                # Retry each group from its first key that does not fit, resident
                # keys included, as the connector offers all of them again.
                group_cuts: dict[int, tuple[float, int]] = {}
                for key in keys_by_position[num_storable_keys:]:
                    group_cuts.setdefault(get_offload_group_idx(key), order[key])
                keys_to_retry = [
                    key
                    for key in keys
                    if (cut := group_cuts.get(get_offload_group_idx(key))) is not None
                    and order[key] >= cut
                ]
                retried_keys = set(keys_to_retry)
                keys_to_store = [k for k in keys_to_store if k not in retried_keys]
                if not keys_to_store:
                    return (
                        PrepareStoreOutput(
                            keys_to_store=[],
                            store_spec=CPULoadStoreSpec([]),
                            evicted_keys=[],
                            keys_to_retry=keys_to_retry,
                        ),
                        capacity_shortfall,
                    )
        elif not allow_inline_eviction and capacity_shortfall > 0:
            return None, capacity_shortfall

        self.allocation_sizes_in_current_batch.append(len(keys_to_store))

        # Chunks from the original input are excluded from eviction candidates:
        # a chunk that was already stored must remain in the cache after this
        # call.  A drain also protects the request's stored prefix.
        protected = set(keys)
        if drain:
            protected |= state.inserted_keys

        prepared = self._pool.prepare_store(
            keys_to_store,
            req_context.req_id,
            _positions_for(req_context, keys_to_store),
            list(protected),
            allow_eviction=allow_inline_eviction,
        )
        if prepared is None:
            return None, capacity_shortfall

        to_evict: list[OffloadKey] = prepared["evicted_keys"]
        _removed_details_to_stats(self._chunk_stats, prepared["evicted"], "eviction")
        self._add_removed_event(to_evict)

        state.inserted_keys.update(keys_to_store)
        return (
            PrepareStoreOutput(
                keys_to_store=keys_to_store,
                store_spec=CPULoadStoreSpec(prepared["chunk_ids"]),
                evicted_keys=to_evict,
                keys_to_retry=keys_to_retry,
            ),
            capacity_shortfall,
        )

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        success: bool = True,
    ) -> list[OffloadKey]:
        """Complete a store; returns the keys removed instead of made loadable."""
        return self._complete_store(keys, req_context, success)

    def _complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> list[OffloadKey]:
        result = self._pool.complete_store(list(keys), success, time.monotonic())
        stored_keys: list[OffloadKey] = result["stored_keys"]
        removed_keys: list[OffloadKey] = result["removed_keys"]
        if removed_keys:
            _removed_details_to_stats(
                self._chunk_stats, result["removed"], "invalidation"
            )
            if self.events is not None:
                self.events.append(
                    OffloadingEvent(
                        keys=list(removed_keys),
                        medium=self.medium,
                        removed=True,
                        metadata_only=True,
                    )
                )
        if stored_keys and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=list(stored_keys),
                    medium=self.medium,
                    removed=False,
                    removal_expected=True,
                    req_id=req_context.req_id,
                    positions=[
                        req_context.get_offload_key_position(key) for key in stored_keys
                    ],
                )
            )
        return removed_keys

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        self._finalize_request_access(req_context)

    def _finalize_request_access(
        self, req_context: ReqContext
    ) -> _RequestCacheAccess | None:
        """Report the request's accesses and refresh recency in prefix order."""
        state = self._request_accesses.pop(req_context.req_id, None)
        self._finished_req_ids[req_context.req_id] = None
        self._finished_req_ids.move_to_end(req_context.req_id)
        if len(self._finished_req_ids) > _MAX_RECENTLY_FINISHED_REQ_IDS:
            self._finished_req_ids.popitem(last=False)
        if state is None:
            return None
        key_groups = []
        for group_idx in sorted(state.key_groups):
            keys = state.key_groups[group_idx]
            positions = {
                key: position
                for key in keys
                if (position := req_context.get_offload_key_position(key)) is not None
            }
            if len(positions) == len(keys):
                keys = sorted(keys, key=positions.__getitem__)
            key_groups.append(tuple(keys))
        # LRUCachePolicy.on_request_finished applies _update_recency to
        # reversed(order_request_keys(key_groups, req_context)), so the head
        # key ends up most recent.
        ordered = order_request_keys(key_groups, req_context)
        self._pool.on_request_finished(req_context.req_id, list(reversed(ordered)))
        return state

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        return False

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        for transfer in context.transfers:
            if transfer.trigger is None:
                self.complete_load(transfer.keys, transfer.req_context)
            else:
                self.complete_store(
                    transfer.keys,
                    transfer.req_context,
                    trigger=transfer.trigger,
                    success=transfer.success,
                )
        return StepResult(events=list(self.take_events()), stats=self.get_stats())

    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is None:
            return
        # Detach the batch up front so a partially consumed drain cannot
        # replay cleanup against a key a retry has since re-allocated.
        events, self.events = self.events, []
        for event in events:
            if event.metadata_only:
                # A retry may already own this key before cleanup is drained.
                keys = [
                    key
                    for key in event.keys
                    if self._pool.lookup_state(key) == _DRAM_MISS
                ]
                if not keys:
                    continue
                event = OffloadingEvent(
                    keys=keys,
                    medium=event.medium,
                    removed=event.removed,
                    locality=event.locality,
                    ownership=event.ownership,
                    removal_expected=event.removal_expected,
                    metadata_only=True,
                    req_id=event.req_id,
                    positions=event.positions,
                )
            yield event

    @override
    def reset_cache(self) -> None:
        assert not self._deferred_release_chunk_ids, (
            "reset_cache with deferred-release chunks: a tier may still write to them"
        )
        assert self.num_reserved_evictions == 0, (
            "reset_cache with reserved evictions: a demotion may still read them"
        )
        self._request_accesses.clear()
        self._finished_req_ids.clear()
        self._pool.reset()

    @override
    def config_info(self) -> Sequence[ConfigInfoMapping]:
        """Report the CPU cache facts of the one cache this manager holds."""
        return [self._config_info]

    def get_stats(self) -> OffloadingConnectorStats | None:
        stats, self._chunk_stats = self._chunk_stats, OffloadingConnectorStats()
        snapshot = self._pool.stats()

        # Compute cache usage exactly like CPUOffloadingManager.get_stats().
        num_used = (
            snapshot["num_allocated"]
            - snapshot["free_list_size"]
            - snapshot["evictable_chunks"]
        )
        usage = num_used / self._num_chunks if self._num_chunks > 0 else 0.0
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC, usage)

        for allocation_size in self.allocation_sizes_in_current_batch:
            stats.observe_histogram(
                CPUOffloadingMetrics.CPU_ALLOCATION_SIZE, allocation_size
            )
        self.allocation_sizes_in_current_batch.clear()

        write_usage = (
            snapshot["write_pending_chunks"] / self._num_chunks
            if self._num_chunks > 0
            else 0.0
        )
        read_usage = max(usage - write_usage, 0.0)
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_WRITE_USAGE_PERC, write_usage)
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_READ_USAGE_PERC, read_usage)

        # No retention leases in native mode: nothing resident is retained.
        resident = snapshot["resident_chunks"]
        resident_perc = resident / self._num_chunks if self._num_chunks > 0 else 0.0
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC, 0.0)
        stats.set_gauge(CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC, resident_perc)
        return stats

    # --- CPUPrimaryTierOffloadingManager aliases ---

    def prepare_write(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        """Prepare a secondary-to-primary write. It has no store trigger."""
        return self._prepare_store(keys, req_context, allow_partial=False)[0]

    def prepare_write_free(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        """Prepare a secondary-to-primary write from free slots only.

        Never evicts resident data: returns None when the whole offer does not
        fit the currently free slots. Used by bounded prefetch so on-demand
        promotions keep their reserved room.
        """
        return self._prepare_store(
            keys, req_context, allow_partial=False, allow_inline_eviction=False
        )[0]

    def complete_write(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        """Complete a secondary-to-primary write."""
        self._complete_store(keys, req_context, success)

    def prepare_read(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        """Pin chunks without recording a request access."""
        return self._prepare_load(keys, req_context, record_access=False)

    def defer_write_release(self, keys: Collection[OffloadKey]) -> list[int]:
        """Fail pending writes like complete_write(False), deferring release."""
        key_list = list(keys)
        chunk_ids = self._pool.defer_write_release(key_list)
        self._deferred_release_chunk_ids.update(chunk_ids)
        if chunk_ids and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=key_list,
                    medium=self.medium,
                    removed=True,
                    metadata_only=True,
                )
            )
        return chunk_ids

    def release_deferred_write(self, chunk_ids: Iterable[int]) -> None:
        """Complete a deferred release: return the chunks to the free pool."""
        chunk_id_list = list(chunk_ids)
        for chunk_id in chunk_id_list:
            self._deferred_release_chunk_ids.remove(chunk_id)
        self._pool.release_deferred_write(chunk_id_list)

    @property
    def num_deferred_release_chunks(self) -> int:
        return len(self._deferred_release_chunk_ids)

    # --- on_eviction demotion support ---

    def reserve_evictions(
        self,
        offered_keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        drain: bool = False,
        max_count: int,
    ) -> list[EvictionVictim]:
        """Atomically retain up to ``max_count`` LRU eviction victims.

        Offered chunks and, for a drain, this request's already-stored prefix
        are protected.  The victims are returned in LRU order; their slots stay
        out of the free pool and the evictable set until ``commit_evictions``
        or ``drop_evictions`` releases them.
        """
        if max_count <= 0:
            return []
        keys = list(offered_keys)
        state = self._get_request_cache_access(req_context)
        protected = set(keys)
        if drain:
            protected |= state.inserted_keys
        infos = self._pool.reserve_evictions(max_count, list(protected))
        if not infos:
            return []
        victims = [
            EvictionVictim(key=info["key"], chunk_id=int(info["chunk_id"]))
            for info in infos
        ]
        _removed_details_to_stats(self._chunk_stats, infos, "eviction")
        self._add_removed_event([victim.key for victim in victims])
        return victims

    def commit_evictions(self, chunk_ids: Iterable[int]) -> None:
        """Release reserved victims whose SSD copy is available."""
        ids = [int(chunk_id) for chunk_id in chunk_ids]
        if ids:
            self._pool.commit_evictions(ids)

    def drop_evictions(self, chunk_ids: Iterable[int]) -> None:
        """Release reserved victims whose demotion was dropped."""
        ids = [int(chunk_id) for chunk_id in chunk_ids]
        if ids:
            self._pool.drop_evictions(ids)

    @property
    def num_reserved_evictions(self) -> int:
        """Slots currently retained as eviction victims (in-flight demotions)."""
        return self._pool.num_reserved_evictions()

    def get_kv_memoryview(self) -> memoryview:
        """Return the memoryview over the primary tier's KV cache buffer."""
        return self._kv_memoryview

    @override
    def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self._pool.shutdown()
        self._kv_memoryview.release()
        self._mmap_region.cleanup()
