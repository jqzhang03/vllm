# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TieringOffloadingManager: Multi-tier KV cache offloading orchestrator.

This manager coordinates between a CPU primary tier (with direct GPU access)
and zero or more secondary tiers (Storage, Network, etc.) to provide
hierarchical KV cache offloading.

Key Design Principles:
1. When a chunk is stored to the primary tier, cascade it to secondary tiers
   that accept stores for the request
2. Primary tier is the gateway — Secondary tiers cannot access GPU memory
   directly; all data flows through the CPU primary tier
3. Staged promotion — Chunks in secondary tiers must be promoted to the
   primary tier before GPU can access them
4. Transparent retry mechanism — Return None from lookup() to signal
   "data is being promoted, try later"
5. ref_cnt as eviction protection — primary.prepare_read() increments ref_cnt,
   protecting chunks from eviction until complete_read() is called
"""

import functools
import threading
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    ConfigInfoMapping,
    LoadStoreSpec,
    LookupResult,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    OffloadPolicy,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.nvtx_trace import mark
from vllm.v1.kv_offload.tiering.base import (
    TIER_LABEL,
    ClaimResult,
    JobId,
    JobResult,
    ParentManager,
    SecondaryTierManager,
    StoreOutcome,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.metrics import TieringMetricsTracker
from vllm.v1.metrics.cache_hit_source import CacheHitSource

logger = init_logger(__name__)


# Default pause between tier-poll rounds; the user-facing default of the
# ``tier_poll_interval_s`` extra-config key. A round is a non-blocking sweep, so
# this sets how long a peer's request can sit unserved; 1 ms is three orders of
# magnitude below the model step it hides, and matches the pause the p2p tier's
# own drain loops and EngineCoreProc's GIL-yield sleep already use.
DEFAULT_TIER_POLL_INTERVAL_S = 0.001
# How long a round waits for the manager lock before giving up and retrying.
# Bounded so the thread stays responsive to shutdown even if a caller holds the
# lock for a long time, or leaked it.
_TIER_POLL_LOCK_TIMEOUT_S = 1.0
# Warn after this much continuous failure to acquire the lock. Above the 5 s
# warning drain_jobs() emits, so a slow reset_cache() does not warn twice.
_TIER_POLL_STALL_WARN_S = 30.0
# Back off after this much continuous failure (time, not rounds, so a brief
# fault doesn't trip it). Never exit: an idle engine would leave peers unserved.
_TIER_POLL_BACK_OFF_AFTER_S = 30.0
# Minimum wait between rounds while backing off.
_TIER_POLL_BACKOFF_S = 1.0
# Minimum spacing between failure logs.
_TIER_POLL_ERROR_LOG_INTERVAL_S = 30.0
# How long shutdown() waits for the thread to finish its round.
_TIER_POLL_JOIN_TIMEOUT_S = 5.0


@dataclass(frozen=True, slots=True)
class PrefetchConfig:
    """Bounded queued-request SSD->DRAM prefetch policy (first version).

    Disabled when ``max_requests <= 0``. All budgets are all-or-nothing for a
    candidate's contiguous SSD prefix: insufficient budget defers prefetch.
    """

    max_requests: int = 0
    max_chunks: int = 0
    max_bytes: int = 0
    max_inflight_jobs: int = 0
    reserve_free_chunks: int = 0
    timeout_s: float = 0.0

    @property
    def enabled(self) -> bool:
        return self.max_requests > 0

    def validate(self) -> None:
        if self.max_requests < 0:
            raise ValueError("prefetch_max_requests must be >= 0")
        if self.enabled:
            if self.max_chunks <= 0 or self.max_bytes <= 0:
                raise ValueError(
                    "prefetch_max_requests requires positive "
                    "prefetch_max_chunks and prefetch_max_bytes"
                )
            if self.max_inflight_jobs <= 0:
                raise ValueError(
                    "prefetch_max_requests requires positive prefetch_max_inflight_jobs"
                )
        if self.reserve_free_chunks < 0:
            raise ValueError("prefetch_reserve_free_chunks must be >= 0")
        if self.timeout_s < 0:
            raise ValueError("prefetch_timeout_s must be >= 0")


@dataclass(slots=True)
class _PrefetchEntry:
    """One request's admitted prefetch run (keys not yet consumed/evicted)."""

    req_id: str
    keys: list[OffloadKey]
    started_at: float


@dataclass(slots=True)
class PendingPromotion:
    """Accumulator for chunks awaiting submit_load() for one (tier, request)."""

    req_context: ReqContext
    keys: list[OffloadKey] = field(default_factory=list)
    # True when this batch was admitted by bounded queued-request prefetch:
    # its primary allocation must come from free DRAM slots only.
    prefetch: bool = False


@dataclass(slots=True)
class RequestState:
    # Context from the request's latest manager call, forwarded on the calls
    # the manager makes for it later (cascades, plan pins, finalization).
    req_context: ReqContext
    pending_primary_stores: int = 0
    is_finished: bool = False
    request_level_tiers: set[int] | None = None
    skip_cascade_tiers: set[int] | None = None
    pending_cascade_keys: list[OffloadKey] = field(default_factory=list)
    # Provenance of secondary-tier promotions not yet adopted by commit_hits().
    promotion_sources: dict[OffloadKey, CacheHitSource] = field(default_factory=dict)
    # Committed plan's key -> source map, populated only by commit_hits().
    plan_sources: dict[OffloadKey, CacheHitSource] = field(default_factory=dict)
    # Commit pins held on readable chunks of the committed plan.
    commit_pins: set[OffloadKey] = field(default_factory=set)

    # Promotion jobs submitted on account of this request.
    promotion_job_ids: set[JobId] = field(default_factory=set)

    # Remaining promotion demand budget for the current scheduler step;
    # None until the request's first initiate_promotion of the step.
    _promotion_budget: int | None = None
    _evictable_primary_hits: set[OffloadKey] = field(default_factory=set)

    def on_evictable_primary_hit(self, key: OffloadKey):
        self._evictable_primary_hits.add(key)

    def on_initiate_promotion(self, primary_tier: CPUOffloadingManager) -> bool:
        """Return true if promotion initiation doesn't exceed budget."""
        if self._promotion_budget is None:
            self._promotion_budget = primary_tier.get_num_available_chunks()
        self._promotion_budget -= 1
        # primary_tier.get_num_available_chunks() also counts the number of
        # evictable chunks. Factor this requests keys in the evictable list
        # so we don't double count the budget.
        return self._promotion_budget - len(self._evictable_primary_hits) >= 0

    def reset_promotion_budget(self):
        self._promotion_budget = None
        self._evictable_primary_hits.clear()


PrimaryAllocFn = Callable[
    [Collection[OffloadKey], ReqContext], tuple[list[OffloadKey], np.ndarray] | None
]


class TieringTransferJob(TransferJob):
    """TransferJob whose keys/chunk_ids are memoized in `_keys_chunks`.

    A promotion job passes `alloc_fn` and materializes lazily, on the
    tier's first access, by claiming primary slots through it. A cascade
    job passes `chunk_ids` instead and is materialized at construction.
    A demotion job (primary pressure to SSD) is also materialized at
    construction; its chunk ids are primary slots reserved for eviction and
    its completion commits or drops that reservation.
    `_keys_chunks is None` means the claim has not been materialized yet.
    """

    def __init__(
        self,
        job_id: JobId,
        req_context: ReqContext,
        keys: Collection[OffloadKey],
        is_promotion: bool,
        alloc_fn: PrimaryAllocFn | None = None,
        chunk_ids: np.ndarray | None = None,
        is_demotion: bool = False,
    ):
        super().__init__(job_id, req_context, is_promotion=is_promotion)
        self.is_demotion = is_demotion
        self.requested_keys = keys
        self._alloc_fn = alloc_fn
        self._is_alloc_failed = False
        self._is_cancelled = False
        self._keys_chunks: tuple[Collection[OffloadKey], np.ndarray] | None = None

        assert not (is_promotion and is_demotion), (
            "A job cannot be both a promotion and a demotion"
        )
        if is_promotion:
            assert alloc_fn is not None and chunk_ids is None, (
                "Promotion jobs materialize lazily"
            )
        else:
            # Materialized at construction
            assert chunk_ids is not None and alloc_fn is None, (
                "Cascade jobs must materialize at construction"
            )
            assert len(chunk_ids) == len(keys), "Mismatch between chunk IDs and keys"
            self._keys_chunks = (keys, chunk_ids)

    def is_materialized(self) -> bool:
        return self._keys_chunks is not None

    def maybe_cancel(self) -> bool:
        """Cancel if not already materialized. Cancellation denies job
        materialization. Run under manager lock.
        """
        if self._is_cancelled or self.is_materialized():
            return False
        self._is_cancelled = True
        return True

    def materialize(self) -> bool:
        if not self.is_promotion:
            # Cascade jobs materialize at construction
            return True

        if self.is_cancelled:
            return False

        assert self._keys_chunks is None and not self._is_alloc_failed, (
            f"TransferJob {self.job_id} materialized more than once"
        )
        assert self._alloc_fn is not None
        alloc = self._alloc_fn(self.requested_keys, self.req_context)
        if alloc is None:
            self._is_alloc_failed = True
            return False
        self._keys_chunks = alloc
        return True

    @property
    def is_cancelled(self) -> bool:
        return self._is_cancelled

    @property
    def keys(self) -> Collection[OffloadKey]:
        if self._keys_chunks is None:
            raise ValueError("TransferJob not materialized; call materialize() first")
        return self._keys_chunks[0]

    @property
    def chunk_ids(self) -> np.ndarray:
        if self._keys_chunks is None:
            raise ValueError("TransferJob not materialized; call materialize() first")
        return self._keys_chunks[1]


class JobMetadata(NamedTuple):
    transfer_job: TieringTransferJob
    tier_idx: int


class _SecondaryCopy(NamedTuple):
    """Where a key was found, or that no tier has converged yet."""

    tier_idx: int | None
    result: LookupResult


class _DeferredRelease(NamedTuple):
    event: threading.Event
    tier_idx: int
    chunk_ids: list[int]
    deferred_at: float


class CPUPrimaryTierOffloadingManager(CPUOffloadingManager):
    """CPUOffloadingManager with a primary/secondary transfer interface.

    The inherited prepare_store/complete_store/prepare_load/complete_load are the
    GPU-facing operations. These aliases expose the same operations
    from the secondary tier perspective, where read/write refers to secondary
    accessing primary. This avoids confusion when reading TieringOffloadingManager
    code (e.g. calling prepare_load inside a cascade/store path would be misleading).
    """

    def __init__(
        self,
        num_chunks: int,
        mmap_region: SharedOffloadRegion,
        **cpu_manager_kwargs: Any,
    ):
        super().__init__(num_chunks=num_chunks, **cpu_manager_kwargs)
        self._mmap_region = mmap_region
        # read/write is for CPU<->secondary transfers,
        # load/store is for CPU<->GPU transfers.
        # These aliases avoid calling prepare_load inside a store path.
        self.complete_read = self.complete_load
        # Chunks of failed writes the writer may still be filling; their
        # release to the free pool is deferred until release_deferred_write().
        self._deferred_release_chunk_ids: set[int] = set()

        self._kv_memoryview = mmap_region.create_kv_memoryview()

    def prepare_write(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        """Prepare a secondary-to-primary write. It has no store trigger."""
        return self._prepare_store(keys, req_context)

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
        """Pin chunks without recording a request access: for a
        CPU-to-secondary transfer, or to hold a committed plan until its load.

        Cascade reads and commit pins are implementation details of tiering,
        not request accesses, so they must not alter request-scoped recency.
        """
        return self._prepare_load(keys, req_context, record_access=False)

    def defer_write_release(self, keys: Collection[OffloadKey]) -> list[int]:
        """Fail pending writes like `complete_write(False)`, deferring the release.

        The keys leave the cache (lookups miss and a later store allocates a
        fresh chunk), while the chunks stay counted as write-pending and out
        of the free pool. Returns the deferred chunk ids, to be passed to
        `release_deferred_write` once the writer can no longer touch them.
        """
        chunk_ids: list[int] = []
        for key in keys:
            chunk = self._policy.get(key)
            # Every key must still be pending, or a chunk the tier may still
            # write to would go unheld.
            assert chunk is not None and not chunk.is_ready, (
                f"defer_write_release: key {key!r} is not a pending write"
            )
            self._policy.remove(key)
            self._retention.on_chunk_evicted(key)
            self._deferred_release_chunk_ids.add(chunk.chunk_id)
            chunk_ids.append(chunk.chunk_id)
        if chunk_ids and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=list(keys),
                    medium=self.medium,
                    removed=True,
                    metadata_only=True,
                )
            )
        return chunk_ids

    def release_deferred_write(self, chunk_ids: Iterable[int]) -> None:
        """Complete a deferred release: return the chunks to the free pool."""
        for chunk_id in chunk_ids:
            self._deferred_release_chunk_ids.remove(chunk_id)
            self._num_write_pending_chunks -= 1
            self._free_list.append(chunk_id)

    @property
    def num_deferred_release_chunks(self) -> int:
        return len(self._deferred_release_chunk_ids)

    @override
    def reset_cache(self) -> None:
        assert not self._deferred_release_chunk_ids, (
            "reset_cache with deferred-release chunks: a tier may still write to them"
        )
        super().reset_cache()

    def get_kv_memoryview(self) -> memoryview:
        """Return the memoryview over the primary tier's KV cache buffer.

        The view has shape (num_chunks, row_stride_bytes) and is backed by the
        SharedOffloadRegion mmap.  Secondary tiers address chunk *c* as
        `view[c]`.
        """
        return self._kv_memoryview

    @override
    def shutdown(self) -> None:
        super().shutdown()
        self._kv_memoryview.release()
        self._mmap_region.cleanup()


class _SecondaryTierFacingParent(ParentManager):
    """Wrapper that implements ParentManager by delegating to the
    TieringOffloadingManager with exclude_tier_idx set to the origin tier."""

    __slots__ = ("_m", "_origin_idx")

    def __init__(
        self,
        manager: "TieringOffloadingManager",
        tier_idx: int,
    ):
        self._m = manager
        self._origin_idx = tier_idx

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return self._m.on_new_request(req_context, exclude_tier_idx=self._origin_idx)

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        return self._m.lookup(key, req_context, exclude_tier_idx=self._origin_idx)

    def claim_hits(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        promote: bool = True,
    ) -> ClaimResult:
        # Settle finished jobs first, as lookup does.
        self._m._maybe_process_finished_jobs()
        return self._m._claim(keys, req_context, self._origin_idx, promote=promote)

    def on_request_finished(self, req_context: ReqContext) -> None:
        return self._m.on_request_finished(
            req_context, exclude_tier_idx=self._origin_idx
        )

    def on_demand(self, keys: Collection[OffloadKey], at: float) -> None:
        self._m.primary_tier.on_demand(keys, at)


class TieringOffloadingManager(OffloadingManager):
    """Orchestrates multi-tier KV cache offloading.

    This manager coordinates between a CPU primary tier (with direct GPU access)
    and zero or more secondary tiers (Storage, Network, etc.) to provide
    hierarchical KV cache offloading.

    Key internal state:
      - Minimal state tracking; relies on secondary tiers to report completion
        via get_finished_jobs()
      - Secondary tiers return JobResult objects containing all necessary
        information
      - job_id_counter: monotonically increasing counter for job IDs
    """

    def __init__(
        self,
        lock: threading.Lock,
        primary_tier: CPUPrimaryTierOffloadingManager,
        secondary_tiers: list[SecondaryTierManager] | None = None,
        tier_poll_interval_s: float = DEFAULT_TIER_POLL_INTERVAL_S,
        ssd_write_policy: str = "eager",
        prefetch_config: PrefetchConfig | None = None,
    ):
        """Initialize the TieringOffloadingManager.

        Args:
            lock: Manager lock, to be held when calling into this Manager's
                functions (for example by the secondary tiers).
            primary_tier: The primary tier manager (CPU-based).
            secondary_tiers: List of secondary tier managers (e.g., Storage,
                            Network). Can be None or empty list.
            tier_poll_interval_s: Pause between tier-poll rounds for
                tiers that set tolerates_off_thread_polling. Zero or negative
                disables the thread, leaving those tiers serviced once per
                engine step as before.
            ssd_write_policy: When secondary-tier writes happen for a store.
                "eager" (default) cascades every completed primary store.
                "on_eviction" writes a chunk only when primary allocation
                pressure evicts it; requires the native DRAM primary and
                exactly one native_ssd secondary tier.
            prefetch_config: Bounded queued-request SSD->DRAM prefetch policy.
                Disabled by default; when enabled it requires the native DRAM
                primary with one native_ssd tier. Prefetch allocates free DRAM
                slots only (never evicts), so it is valid under both eager and
                on_eviction write policies.

        """
        # Guards this manager and every tier it composes, the primary tier
        # included. A real lock because the tier-poll thread enters the
        # manager too; the primary tier has none of its own.
        self._lock = lock
        self.primary_tier: CPUPrimaryTierOffloadingManager = primary_tier
        self.secondary_tiers = secondary_tiers or []
        if ssd_write_policy not in ("eager", "on_eviction"):
            raise ValueError(
                "ssd_write_policy must be 'eager' or 'on_eviction'; "
                f"got {ssd_write_policy!r}"
            )
        if ssd_write_policy == "on_eviction":
            if (
                len(self.secondary_tiers) != 1
                or self.secondary_tiers[0].tier_type != "native_ssd"
            ):
                raise ValueError(
                    "ssd_write_policy='on_eviction' supports exactly one "
                    "native_ssd secondary tier"
                )
            if not hasattr(primary_tier, "prepare_store_deferred"):
                raise ValueError(
                    "ssd_write_policy='on_eviction' requires the native C++ "
                    "DRAM primary tier"
                )
        self._ssd_write_policy = ssd_write_policy
        self._prefetch_cfg = prefetch_config or PrefetchConfig()
        self._prefetch_cfg.validate()
        if self._prefetch_cfg.enabled and (
            len(self.secondary_tiers) != 1
            or self.secondary_tiers[0].tier_type != "native_ssd"
            or not hasattr(primary_tier, "prepare_write_free")
        ):
            raise ValueError(
                "bounded prefetch requires the native DRAM primary tier and "
                "exactly one native_ssd secondary tier"
            )
        # Slots held by in-flight demotions are capped at half the primary's
        # slots (a non-empty pool keeps at least one so it can make progress).
        num_primary_chunks = self.primary_tier._num_chunks
        self._demotion_slot_cap = (
            max(1, num_primary_chunks // 2) if num_primary_chunks > 0 else 0
        )

        self._job_id_counter: int = 0
        # Job tracking: maps job_id to metadata for all in-flight transfers.
        # TransferJob.is_promotion distinguishes direction:
        #   True:  secondary → primary (promotion)
        #   False: primary → secondary (cascade)
        self._jobs: dict[JobId, JobMetadata] = {}
        # Finished promotions whose failed chunks await release until the tier
        # sets their JobResult.deferred_release event.
        self._deferred_releases: dict[JobId, _DeferredRelease] = {}
        # Set by reset_cache() until on_reset_flushed(); see lookup().
        self._promotions_held = False
        primary_view = self.primary_tier.get_kv_memoryview()
        assert primary_view.strides is not None
        self._chunk_size = int(primary_view.strides[0])
        self._metrics = TieringMetricsTracker(
            tier_types=[tier.tier_type for tier in self.secondary_tiers],
            num_primary_chunks=self.primary_tier._num_chunks,
            primary_chunk_size=primary_view.strides[0],
        )

        # Pending promotion requests accumulated during lookup() calls; flushed
        # as one batched submit_load() per (tier, request) in on_schedule_end().
        # Keyed by (tier_idx, req_context.req_id) so multiple lookup() calls for
        # the same request within a step coalesce into one PendingPromotion.
        self._pending_load_submissions: dict[int, dict[str, PendingPromotion]] = {}

        # Gate for once-per-step execution of _maybe_process_finished_jobs().
        # Reset at the end of each step in on_schedule_end().
        self._processed_jobs_this_step: bool = False

        # Per-request state for prepared GPU->primary stores and finalization.
        # Secondary tiers are finalized only after pending primary stores reach
        # complete_store(), since complete_store() can still submit cascades.
        self._req_state: dict[str, RequestState] = {}

        # Cached ParentManager wrappers for each secondary tier.
        self._tier_parents: dict[SecondaryTierManager, _SecondaryTierFacingParent] = {
            tier: _SecondaryTierFacingParent(self, tier_idx)
            for tier_idx, tier in enumerate(self.secondary_tiers)
        }

        self._tier_index: dict[SecondaryTierManager, int] = {
            tier: i for i, tier in enumerate(self.secondary_tiers)
        }

        # Tiers that serve external requests, and so must also be serviced
        # between engine steps.
        self._polled_tiers: list[SecondaryTierManager] = [
            tier for tier in self.secondary_tiers if tier.tolerates_off_thread_polling
        ]
        self._tier_poll_interval_s = tier_poll_interval_s
        self._tier_poll_stop = threading.Event()
        self._tier_poll_thread: threading.Thread | None = None
        self._start_tier_poll_thread()

        # set of keys being promoted
        self._inflight_promotion_keys: set[OffloadKey] = set()
        # Requests whose promotion failed to allocate primary slots
        # atleast once. Request discarded in _maybe_finalize_request.
        self._promotion_failed_requests: set[str] = set()

        # Bounded queued-request prefetch bookkeeping (first version).
        self._prefetch_entries: dict[str, _PrefetchEntry] = {}
        self._prefetch_active_requests: set[str] = set()
        # Keys admitted by prefetch and not yet consumed/evicted/cancelled.
        self._prefetch_keys: set[OffloadKey] = set()
        # Prefetch promotion jobs created at flush, active until completion.
        self._prefetch_job_keys: dict[JobId, set[OffloadKey]] = {}
        # Jobs for which a native cancel_load was requested.
        self._prefetch_cancel_requested: set[JobId] = set()
        # Keys an admitted prefix relies on as shared in-flight progress (owned
        # by another admission or on-demand promotion), per consumer req_id.
        self._prefetch_consumers: dict[str, set[OffloadKey]] = {}

    @override
    def on_workers_ready(self) -> None:
        for tier in self.secondary_tiers:
            tier.start_background_init()

    @property
    @override
    def lock(self) -> threading.Lock:
        return self._lock

    # ------------------------------------------------------------------
    # Tier polling
    # ------------------------------------------------------------------

    def _start_tier_poll_thread(self) -> None:
        """Start the tier-poll thread, if any tier asked for one."""
        if not self._polled_tiers or self._tier_poll_interval_s <= 0:
            return
        self._tier_poll_thread = threading.Thread(
            target=self._tier_poll_loop,
            name="vllm_offload_tier_poll",
            daemon=True,
        )
        self._tier_poll_thread.start()
        logger.info(
            "KV offload tier-poll thread started for tier(s) %s, interval %.3fs",
            [tier.tier_type for tier in self._polled_tiers],
            self._tier_poll_interval_s,
        )

    def _stop_tier_poll_thread(self) -> None:
        """Stop and join the tier-poll thread.

        Must run before any tier teardown: the thread drives tier transports,
        and closing one underneath it can crash the process rather than raise.
        """
        self._tier_poll_stop.set()
        thread = self._tier_poll_thread
        if thread is None:
            return
        thread.join(timeout=_TIER_POLL_JOIN_TIMEOUT_S)
        if thread.is_alive():
            logger.error(
                "KV offload tier-poll thread did not exit within %.1fs",
                _TIER_POLL_JOIN_TIMEOUT_S,
            )
        else:
            self._tier_poll_thread = None

    def _tier_poll_loop(self) -> None:
        stalled_since: float | None = None
        # Current failure run: start, count, and last log time.
        failing_since: float | None = None
        failures = 0
        last_error_log = 0.0
        backing_off = False
        backoff_s = max(self._tier_poll_interval_s, _TIER_POLL_BACKOFF_S)
        while not self._tier_poll_stop.is_set():
            if not self._lock.acquire(timeout=_TIER_POLL_LOCK_TIMEOUT_S):
                now = time.monotonic()
                if stalled_since is None:
                    stalled_since = now
                elif now - stalled_since > _TIER_POLL_STALL_WARN_S:
                    logger.warning(
                        "KV offload tier-poll thread has not acquired the "
                        "manager lock for %.0fs; peer requests are only being "
                        "served at engine-step boundaries.",
                        now - stalled_since,
                    )
                    stalled_since = None
                continue
            stalled_since = None
            try:
                self.poll_tiers()
                failing_since = None
                failures = 0
            except Exception:
                # Keep retrying so peers are served while idle. Rate-limit
                # logs: traceback on the first failure, a summary after.
                now = time.monotonic()
                if failing_since is None:
                    failing_since = now
                failures += 1
                if now - last_error_log >= _TIER_POLL_ERROR_LOG_INTERVAL_S:
                    last_error_log = now
                    if failures == 1:
                        logger.exception("KV offload tier-poll round failed")
                    else:
                        logger.warning(
                            "KV offload tier-poll thread has failed %d "
                            "consecutive rounds (%.0fs); still retrying so "
                            "peers are served while the engine is idle.",
                            failures,
                            now - failing_since,
                        )
            finally:
                self._lock.release()
            if (
                failing_since is not None
                and time.monotonic() - failing_since >= _TIER_POLL_BACK_OFF_AFTER_S
            ):
                if not backing_off:
                    logger.error(
                        "KV offload tier-poll thread backing off to %.1fs "
                        "after %.0fs of consecutive failures; it keeps "
                        "retrying so peers are still served while the engine "
                        "is idle.",
                        backoff_s,
                        _TIER_POLL_BACK_OFF_AFTER_S,
                    )
                    backing_off = True
                self._tier_poll_stop.wait(backoff_s)
                continue
            backing_off = False
            # Yield unconditionally, and only after release(). Python locks are
            # not fair, so a release-then-reacquire loop could starve the
            # scheduler thread; this pause is what bounds its wait to one round.
            self._tier_poll_stop.wait(self._tier_poll_interval_s)

    def poll_tiers(self) -> None:
        """Advance the control plane of tiers that cannot wait for a step.

        Polls those tiers for finished jobs and lets them serve whatever their
        counterpart has asked for -- the same two steps on_schedule_end() runs,
        narrowed to the tiers that opted in.

        Excludes _flush_pending_promotions() and _flush_pending_cascades() by
        design: both are per-step batching points, and running them here would
        fragment batches the scheduler thread accumulated during schedule(). A
        promotion that a lookup() from this path initiates therefore waits for
        the next on_schedule_end() to be submitted.

        The caller must hold self.lock for the whole call. serve_external_requests()
        relies on that: it establishes lookup() HITs and then pins them, and the
        two must not be separated by an eviction.

        Serving can look keys up through the parent, and lookup() runs the
        step's once-per-step poll. From here that poll would reach every tier
        off-thread, re-enter the serving tier's get_finished_jobs() from inside
        its own serve, and leave the gate set so the next step skips its poll.
        The round has just polled its tiers itself, so it holds the gate shut
        for its duration and then puts it back untouched.
        """
        gate = self._processed_jobs_this_step
        self._processed_jobs_this_step = True
        try:
            self._process_finished_jobs(self._polled_tiers)
            for tier in self._polled_tiers:
                tier.serve_external_requests(self._tier_parents[tier])
        finally:
            self._processed_jobs_this_step = gate

    @property
    def _transfer_jobs(self) -> dict[JobId, JobMetadata]:
        return self._jobs

    def _next_job_id(self) -> JobId:
        """Generate a unique job ID for async transfer tracking."""
        job_id = self._job_id_counter
        self._job_id_counter += 1
        return job_id

    def _register_job(self, transfer_job: TieringTransferJob, tier_idx: int) -> None:
        job_metadata = JobMetadata(transfer_job, tier_idx)
        self._jobs[transfer_job.job_id] = job_metadata
        if transfer_job.is_promotion:
            # A shared prefetch record can outlive its owner's request state.
            state = self._req_state.get(transfer_job.req_context.req_id)
            if state is not None:
                state.promotion_job_ids.add(transfer_job.job_id)
        self._metrics.on_job_registered(job_metadata)

    def _pop_job(self, job_id: JobId) -> JobMetadata | None:
        job_metadata = self._jobs.pop(job_id, None)
        if job_metadata is not None and job_metadata.transfer_job.is_promotion:
            state = self._req_state.get(job_metadata.transfer_job.req_context.req_id)
            if state is not None:
                state.promotion_job_ids.discard(job_id)
        return job_metadata

    def _maybe_process_finished_jobs(self):
        """Poll secondary tiers for completed jobs (at most once per step).

        Guarded by _processed_jobs_this_step: the first call in an engine step
        does the actual polling; subsequent calls are no-ops. The flag is reset
        in on_schedule_end() at the end of each step.
        """
        if self._processed_jobs_this_step:
            return
        self._processed_jobs_this_step = True
        self._process_finished_jobs()

    def _maybe_update_plan_sources(
        self, job_metadata: JobMetadata, failed_keys: Collection[OffloadKey]
    ):
        """Update request load sources for failed keys of a transfer job"""
        transfer_job = job_metadata.transfer_job
        state = self._req_state.get(transfer_job.req_context.req_id)
        if state is not None:
            source = self.secondary_tiers[job_metadata.tier_idx].cache_hit_source
            for key in failed_keys:
                if state.promotion_sources.get(key) == source:
                    del state.promotion_sources[key]
                if state.plan_sources.get(key) == source:
                    del state.plan_sources[key]

    def _complete_promotion(
        self, job_metadata: JobMetadata, completed_job: JobResult
    ) -> None:
        transfer_job = job_metadata.transfer_job
        self._finish_prefetch_job(transfer_job, completed_job)
        mark(
            f"kv:dram_ready req={transfer_job.req_context.req_id} "
            f"job={completed_job.job_id} success={completed_job.success} "
            f"keys={len(completed_job.successful_keys or ())}"
        )

        if transfer_job.is_cancelled:
            assert not transfer_job.is_materialized()
            return

        self._inflight_promotion_keys.difference_update(transfer_job.requested_keys)

        if not transfer_job.is_materialized():
            ## Promotion failed. lets not doom the request into a retry loop.
            req_id = transfer_job.req_context.req_id
            if req_id in self._req_state:
                self._promotion_failed_requests.add(req_id)
            self._maybe_update_plan_sources(
                job_metadata, set(transfer_job.requested_keys)
            )
            return

        if completed_job.success:
            successful_keys = transfer_job.keys
        else:
            successful_keys = completed_job.successful_keys or ()
            assert set(transfer_job.keys).issuperset(successful_keys), (
                f"Finished promotion job_id {completed_job.job_id} "
                "reported unknown successful keys"
            )
        failed_keys = set(transfer_job.keys) - set(successful_keys)

        # Keys the promotion skipped because they were already in the
        # primary and were not fetched from the tier for this request; drop
        # their entries so they are reported as host hits.
        already_in_primary = set(transfer_job.requested_keys) - set(transfer_job.keys)
        self._maybe_update_plan_sources(job_metadata, failed_keys | already_in_primary)

        if successful_keys:
            self.primary_tier.complete_write(
                successful_keys,
                transfer_job.req_context,
                True,
            )
            self._pin_for_plans(successful_keys)
        if not failed_keys:
            assert completed_job.deferred_release is None
        elif completed_job.deferred_release is not None:
            chunk_ids = self.primary_tier.defer_write_release(failed_keys)
            self._deferred_releases[completed_job.job_id] = _DeferredRelease(
                event=completed_job.deferred_release,
                tier_idx=job_metadata.tier_idx,
                chunk_ids=chunk_ids,
                deferred_at=time.monotonic(),
            )
            self._metrics.on_release_deferred(job_metadata.tier_idx, len(chunk_ids))
        else:
            self.primary_tier.complete_write(
                failed_keys,
                transfer_job.req_context,
                False,
            )

    def _process_finished_jobs(
        self,
        tiers: Sequence[SecondaryTierManager] | None = None,
    ):
        """Unconditionally poll secondary tiers for completed jobs.

        This method:
        1. Calls get_finished_jobs() on each secondary tier
        2. For completed stores (primary→secondary): calls primary.complete_read()
           to decrement ref_cnt
        3. For completed loads (secondary→primary): calls primary.complete_write()
           to make chunks available

        Args:
            tiers: Tiers to poll. Defaults to every secondary tier. Pass a
                subset to poll only the tiers a caller is responsible for, so
                a tier that expects to be polled on the scheduler thread is
                not dragged elsewhere.

        """
        if tiers is None:
            tiers = self.secondary_tiers
        for tier in tiers:
            i = self._tier_index[tier]
            finished_jobs = list(tier.get_finished_jobs())
            tier.report_demand(self._tier_parents[tier])
            for completed_job in finished_jobs:
                job_id = completed_job.job_id
                job_metadata = self._pop_job(job_id)
                assert job_metadata is not None, (
                    f"Finished job_id {job_id} from tier #{i}"
                    f" ({tier.tier_type}) not in _jobs"
                )
                assert job_metadata.tier_idx == i, (
                    f"Finished job_id {job_id} reported by tier #{i}"
                    f" but belongs to tier #{job_metadata.tier_idx}"
                )
                transfer_job = job_metadata.transfer_job
                assert (
                    transfer_job.is_promotion or completed_job.deferred_release is None
                )
                self._metrics.on_job_finished(job_metadata, completed_job)

                if transfer_job.is_promotion:
                    # secondary→primary transfer (promotion) completed.
                    # Make chunks available in primary tier.
                    self._complete_promotion(job_metadata, completed_job)
                elif transfer_job.is_demotion:
                    # primary→secondary demotion completed: release the
                    # primary slots retained for it.
                    self._complete_demotion(job_metadata, completed_job)
                else:
                    # primary→secondary transfer completed.
                    # Decrement ref_cnt on primary chunks.
                    self.primary_tier.complete_read(
                        transfer_job.keys, transfer_job.req_context
                    )
                    self._update_backpressure(tier, job_metadata, completed_job)
            if self._deferred_releases:
                self._complete_deferred_releases(i)

    def _complete_deferred_releases(self, tier_idx: int) -> None:
        released = [
            job_id
            for job_id, deferred in self._deferred_releases.items()
            if deferred.tier_idx == tier_idx and deferred.event.is_set()
        ]
        now = time.monotonic()
        for job_id in released:
            deferred = self._deferred_releases.pop(job_id)
            self.primary_tier.release_deferred_write(deferred.chunk_ids)
            self._metrics.on_deferred_release_done(
                tier_idx, len(deferred.chunk_ids), now - deferred.deferred_at
            )

    def _complete_demotion(
        self, job_metadata: JobMetadata, completed_job: JobResult
    ) -> None:
        """Release the primary slots a finished demotion retained, per key.

        A newly published key commits its reservation and counts as a
        completed write; a key covered by an already-READY copy or by another
        job's in-flight write commits as reclaimed (no new bytes); a failed
        key drops its reservation.  Tiers that report no per-key outcomes keep
        the whole-job success rule.
        """
        transfer_job = job_metadata.transfer_job
        chunk_ids = [int(chunk_id) for chunk_id in transfer_job.chunk_ids]
        tier_idx = job_metadata.tier_idx
        tier = self.secondary_tiers[tier_idx]
        outcomes = completed_job.store_outcomes
        if outcomes is None:
            if completed_job.success:
                self.primary_tier.commit_evictions(chunk_ids)
                self._metrics.on_demotion_completed(
                    tier_idx,
                    len(chunk_ids),
                    completed_job.transfer_bytes or 0,
                )
            else:
                self.primary_tier.drop_evictions(chunk_ids)
                self._metrics.on_demotion_failed(tier_idx, len(chunk_ids))
        else:
            outcomes = tuple(StoreOutcome(outcome) for outcome in outcomes)
            if len(outcomes) != len(chunk_ids):
                raise ValueError(
                    f"demotion job {completed_job.job_id} reported "
                    f"{len(outcomes)} store outcomes for {len(chunk_ids)} chunks"
                )
            published: list[int] = []
            reclaimed: list[int] = []
            failed: list[int] = []
            for chunk_id, outcome in zip(chunk_ids, outcomes, strict=True):
                if outcome is StoreOutcome.PUBLISHED:
                    published.append(chunk_id)
                elif outcome in (
                    StoreOutcome.REPLICA,
                    StoreOutcome.INFLIGHT_DUPLICATE,
                ):
                    reclaimed.append(chunk_id)
                elif outcome is StoreOutcome.FAILED:
                    failed.append(chunk_id)
                else:
                    raise ValueError(
                        f"unknown store outcome {outcome!r} for demotion job "
                        f"{completed_job.job_id}"
                    )
            # Actual bytes must match the newly published keys exactly; a
            # mismatch would mean committing reservations for bytes that were
            # never written (or dropping reservations for bytes that were).
            expected_bytes = len(published) * tier.block_size_bytes
            if completed_job.transfer_bytes != expected_bytes:
                raise ValueError(
                    f"demotion job {completed_job.job_id} reports "
                    f"{completed_job.transfer_bytes} transfer bytes but "
                    f"{len(published)} published keys x {tier.block_size_bytes} "
                    f"bytes = {expected_bytes}"
                )
            if completed_job.success != (not failed):
                raise ValueError(
                    f"demotion job {completed_job.job_id} success="
                    f"{completed_job.success} disagrees with "
                    f"{len(failed)} failed keys"
                )
            for chunk_id in published:
                self.primary_tier.commit_evictions([chunk_id])
            for chunk_id in reclaimed:
                self.primary_tier.commit_evictions([chunk_id])
            for chunk_id in failed:
                self.primary_tier.drop_evictions([chunk_id])
            if published:
                self._metrics.on_demotion_completed(
                    tier_idx, len(published), expected_bytes
                )
            if reclaimed:
                self._metrics.on_demotion_reclaimed(tier_idx, len(reclaimed))
            if failed:
                self._metrics.on_demotion_failed(tier_idx, len(failed))
        self._update_backpressure(
            self.secondary_tiers[tier_idx], job_metadata, completed_job
        )

    def _should_store_to_tier(
        self, tier: SecondaryTierManager, num_blocks: int
    ) -> bool:
        # A read-only tier never accepts stores; skipping the job here (rather
        # than in the tier) avoids pinning primary chunks for a job that would
        # never complete.
        if not tier.access_mode.can_write:
            return False
        detector = tier.bp_detector
        if detector is None:
            return True
        return detector.should_store(num_blocks)

    def _update_backpressure(
        self,
        tier: SecondaryTierManager,
        job_metadata: JobMetadata,
        completed_job: JobResult,
    ) -> None:
        detector = tier.bp_detector
        if detector is None:
            return
        was_under_pressure = detector.is_under_pressure()
        if completed_job.success:
            tj = job_metadata.transfer_job
            num_bytes = (
                completed_job.transfer_bytes
                if completed_job.transfer_bytes is not None
                else len(tj.keys) * tier.block_size_bytes
            )
            finished_at = completed_job.finished_at
            if finished_at is None:
                finished_at = time.monotonic()
            detector.update(finished_at - tj.submit_time, num_bytes)
        else:
            detector.on_store_failed()
        if detector.is_under_pressure() != was_under_pressure:
            tier_idx = self._tier_index[tier]
            logger.info(
                "Tier #%d (%s) back-pressure %s (stats=%s)",
                tier_idx,
                tier.tier_type,
                "activated" if detector.is_under_pressure() else "cleared",
                detector.stats,
            )

    @override
    def lookup(
        self,
        key: OffloadKey,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> LookupResult:
        """Check whether a single chunk is offloaded and ready.

        Algorithm:
            1. Process any completed async jobs first.
            2. Query primary tier — short-circuit on hit or in-flight.
            3. On primary miss, query secondary tiers — stop on first
               hit and initiate promotion.

        Args:
            key: Chunk hash to look up.
            req_context: Per-request context.
            exclude_tier_idx: Skip this tier index during the lookup.

        Returns:
            HIT       — chunk is ready in the primary tier.
            HIT_PENDING — chunk found but not yet readable: a write in
                        flight on the primary tier, or a promotion
                        queued or started.
            RETRY     — a secondary tier has not converged.
            MISS      — chunk not found in any tier, primary is full
                        and cannot accept a promotion, or promotions are
                        held after a cache reset (see reset_cache()).

        """
        # Poll first so a promotion that finished since the last call is
        # already reflected as HIT (not stale HIT_PENDING/MISS) below, and
        # so chunks freed by cascade or promotion completions are evictable
        # in time for a promotion this lookup may initiate.
        self._maybe_process_finished_jobs()
        state = self._record_req_context(req_context)

        start_time = time.monotonic()
        primary_hit = self.primary_tier.lookup(key, req_context)
        lookup_duration = time.monotonic() - start_time
        self._metrics.on_lookup(
            req_context,
            key,
            self._metrics.primary_tier_label,
            primary_hit,
            lookup_duration,
        )
        if primary_hit is LookupResult.HIT:
            self._claim_prefetch_progress(req_context.req_id, key)
            if self.primary_tier.is_evictable(key):
                assert state is not None
                state.on_evictable_primary_hit(key)
            return LookupResult.HIT
        if primary_hit is LookupResult.HIT_PENDING:
            # A pending primary write for a prefetched key (its promotion has
            # materialized) is shared progress this request relies on.
            self._claim_prefetch_progress(req_context.req_id, key)
            return LookupResult.HIT_PENDING
        if self._promotions_held:
            return LookupResult.MISS

        any_retry = False
        for i, tier in enumerate(self.secondary_tiers):
            if i == exclude_tier_idx:
                continue
            if not tier.access_mode.can_read:
                # A write-only tier never serves loads.
                continue
            if not req_context.load_tier_filter.allows(tier.medium, tier.locality):
                continue
            labelvalues = self._metrics.tier_label(i)
            start_time = time.monotonic()
            result = tier.lookup(key, req_context)
            lookup_duration = time.monotonic() - start_time
            if result is LookupResult.HIT:
                self._metrics.on_lookup(
                    req_context,
                    key,
                    labelvalues,
                    result,
                    lookup_duration,
                )
                promoted = self._initiate_promotion(i, key, req_context)
                return LookupResult.MISS if not promoted else LookupResult.HIT_PENDING
            if result is LookupResult.RETRY:
                any_retry = True
            self._metrics.on_lookup(
                req_context,
                key,
                labelvalues,
                result,
                lookup_duration,
            )

        if any_retry:
            return LookupResult.RETRY
        return LookupResult.MISS

    @override
    def commit_hits(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> Mapping[OffloadKey, CacheHitSource] | None:
        """Record the set a request will read and return its provenance.

        The lookup walk queues promotion and records first; this call reconciles the
        recorded set with what the request will actually read, refuses the
        whole set if a key is not present, and returns the key -> source map.
        All-or-nothing: a set it cannot take is released and None returned.

        Runs while the request is considered for scheduling, before its device
        blocks are allocated; an unscheduled request's pins are released at
        the end of the step. A repeat call reconciles the plan and re-pins
        readable keys; an empty set releases it.

        Args:
            keys: Every key the load will read.
            req_context: Per-request context.

        Returns:
            A mapping from each key to the tier it came from, or None if part
            of the set cannot be served from offloaded cache.

        """
        self._maybe_process_finished_jobs()
        req_id = req_context.req_id
        state = self._get_req_state(req_context)
        if not keys:
            self._release_plan(req_id)
            return None
        keys = list(dict.fromkeys(keys))

        wanted = set(keys)
        for key in [k for k in state.plan_sources if k not in wanted]:
            del state.plan_sources[key]
        # A key the re-commit dropped needs no protection.
        self._unpin(state, [k for k in state.commit_pins if k not in wanted])

        # A recorded key can be evicted while the plan waits; check every key.
        for key in keys:
            result = self.primary_tier.lookup(key, req_context)
            promotion_pending = key in self._inflight_promotion_keys

            if result is LookupResult.MISS and not promotion_pending:
                self._release_plan(req_id)
                return None

            if result is LookupResult.HIT and promotion_pending:
                # The CPU copy became ready before the promotion finished.
                state.promotion_sources.pop(key, None)
                state.plan_sources[key] = CacheHitSource.HOST

        # Adopt fresh promotion provenance over prior plan sources. A key whose
        # promotion was initiated by another request (queued prefetch) still
        # carries its tier provenance, not a host hit; otherwise classify as host.
        for key in keys:
            source = state.promotion_sources.pop(key, None)
            if source is not None:
                state.plan_sources[key] = source
            elif key not in state.plan_sources:
                state.plan_sources[key] = (
                    self._promotion_source_for_key(key) or CacheHitSource.HOST
                )
        state.promotion_sources.clear()
        self._consume_prefetch_for_commit(req_id, keys)
        self._pin_readable(state, keys)
        return {key: state.plan_sources[key] for key in keys}

    def _pin_readable(self, state: RequestState, keys: Collection[OffloadKey]) -> None:
        """Pin the plan's `keys` that are readable and not pinned yet."""
        req_context = state.req_context
        to_pin = [
            key
            for key in dict.fromkeys(keys)
            if key not in state.commit_pins
            and self.primary_tier.lookup(key, req_context) is LookupResult.HIT
        ]
        if not to_pin:
            return
        # Internal housekeeping; prepare_load records the request access.
        self.primary_tier.prepare_read(to_pin, req_context)
        state.commit_pins.update(to_pin)

    def _unpin(self, state: RequestState, keys: Collection[OffloadKey]) -> None:
        """Release the plan's commit pins on `keys`; a load's own pins are
        separate."""
        to_release = [key for key in dict.fromkeys(keys) if key in state.commit_pins]
        if not to_release:
            return
        state.commit_pins.difference_update(to_release)
        # Drops the one reference `_pin_readable`'s prepare_read took per key.
        self.primary_tier.complete_load(to_release, state.req_context)

    def _get_req_state(self, req_context: ReqContext) -> RequestState:
        """Return the request's state, storing this call's context on it."""
        state = self._req_state[req_context.req_id]
        state.req_context = req_context
        return state

    def _record_req_context(self, req_context: ReqContext) -> RequestState | None:
        """Store this call's context on the request's state, if it is tracked."""
        state = self._req_state.get(req_context.req_id)
        if state is not None:
            state.req_context = req_context
        return state

    def _release_plan(self, req_id: str) -> None:
        """Drop a request's committed plan, releasing everything it took."""
        state = self._req_state.get(req_id)
        if state is not None:
            self._unpin(state, list(state.commit_pins))
            state.plan_sources.clear()
            state.promotion_sources.clear()

    def _promotion_allocation(
        self,
        tier_idx: int,
        offload_keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> tuple[list[OffloadKey], np.ndarray] | None:
        """Allocate primary tier slots for promotion"""
        primary_write_result = self.primary_tier.prepare_write(
            offload_keys, req_context
        )

        if primary_write_result is None:
            # Primary tier is full
            self._metrics.on_promotion_allocation_failure()
            return None

        store_spec = primary_write_result.store_spec
        assert isinstance(store_spec, CPULoadStoreSpec)

        self._note_prefetch_evictions(primary_write_result.evicted_keys)
        self._metrics.on_promotion_allocated(tier_idx, len(store_spec.chunk_ids))
        return primary_write_result.keys_to_store, store_spec.chunk_ids

    @staticmethod
    def _read_queue_capacity(tier: SecondaryTierManager) -> int:
        """Tighter positive native read cap (hard and explicit); 0 = unlimited."""
        caps = [
            int(getattr(tier, "max_inflight_jobs", 0) or 0),
            int(getattr(tier, "max_reload_inflight_jobs", 0) or 0),
        ]
        return min((cap for cap in caps if cap > 0), default=0)

    @staticmethod
    def _inflight_read_jobs(tier: SecondaryTierManager) -> int:
        engine = getattr(tier, "engine", None)
        return int(engine.stats()["inflight_read_jobs"]) if engine is not None else 0

    def _read_queue_slot_available(self, tier_idx: int, req_id: str) -> bool:
        """Whether a new read job for `req_id` fits the effective queue capacity."""
        tier = self.secondary_tiers[tier_idx]
        capacity = self._read_queue_capacity(tier)
        if capacity <= 0:
            return True
        pending_by_ctx = self._pending_load_submissions.get(tier_idx, {})
        # Keys joining this request's staged job add no new read job.
        new_jobs = 0 if req_id in pending_by_ctx else 1
        return (
            self._inflight_read_jobs(tier) + len(pending_by_ctx) + new_jobs <= capacity
        )

    def _initiate_promotion(
        self,
        tier_idx: int,
        key: OffloadKey,
        req_context: ReqContext,
    ) -> bool:
        """Queue a chunk for promotion from a secondary tier to the primary tier.

        No primary slots are allocated here. The chunk is recorded in
        _inflight_promotion_keys (so subsequent lookups see it as in-flight),
        and _flush_pending_promotions() later submits one batched job per
        (tier, request). Primary slots are allocated lazily by
        TieringTransferJob.materialize(), when the tier first needs them.

        Args:
            tier_idx: The secondary tier index to promote from
            key: Chunk to promote
            req_context: Per-request context forwarded to the promotion job.

        Returns:
            True if promotion was scheduled or already in flight.
            False if the request's promotion demand this step exceeds primary
            tier availability, if promotion already failed for the request,
            or if primary still holds an invalidated chunk of the key.

        """
        # An invalidated chunk stays in primary until its transfers finish and drops
        # what is written into it, so promoting the key, even in flight, cannot hit.
        if self.primary_tier.is_invalidated(key):
            return False
        if key in self._inflight_promotion_keys:
            self._claim_prefetch_progress(req_context.req_id, key)
            return True

        if req_context.req_id in self._promotion_failed_requests:
            return False

        # Admit at most the effective native read-queue capacity. Same-step
        # staged jobs count, so an on-demand burst is refused here as congested
        # instead of being submitted and rejected by the engine.
        if not self._read_queue_slot_available(tier_idx, req_context.req_id):
            return False

        # Verify if the promotion would exceed budget.
        state = self._req_state[req_context.req_id]
        if not state.on_initiate_promotion(self.primary_tier):
            return False

        # Record promotion source until commit_hits() adopts it into the plan.
        state.promotion_sources[key] = self.secondary_tiers[tier_idx].cache_hit_source

        # Defer submit_load to on_schedule_end(). Group by (tier, request) so
        # each request's chunks are submitted as one batched job per tier.
        tier_pending = self._pending_load_submissions.setdefault(tier_idx, {})
        ctx_id = req_context.req_id
        if ctx_id not in tier_pending:
            tier_pending[ctx_id] = PendingPromotion(
                keys=[],
                req_context=req_context,
            )
        entry = tier_pending[ctx_id]
        entry.keys.append(key)
        mark(
            f"kv:promotion_initiate req={req_context.req_id} "
            f"pos={req_context.get_offload_key_position(key)} "
            f"pending={len(entry.keys)}"
        )
        self._inflight_promotion_keys.add(key)
        return True

    # ------------------------------------------------------------------
    # Bounded queued-request SSD -> DRAM prefetch (first version)
    # ------------------------------------------------------------------

    @property
    def prefetch_enabled(self) -> bool:
        return self._prefetch_cfg.enabled

    def prefetch_request(
        self, req_context: ReqContext, keys: Sequence[OffloadKey]
    ) -> int:
        """Consider a queued request's ordered prefix for bounded prefetch.

        Called by the connector scheduler for a request that is in the
        scheduler queue but was not scheduled in this step. ``keys`` start at
        the first chunk not covered by locally computed (GPU) tokens. Existing
        primary hits and already in-flight promotions are skipped; the first
        primary miss starts the contiguous SSD prefix that must then pass
        reload admission and every prefetch budget as a whole. Nothing is
        initiated when any budget is insufficient: the probe is simply retried
        on a later step.

        Returns the number of chunks admitted for this request (0 = deferred).
        """
        if not self._prefetch_cfg.enabled:
            return 0
        req_id = req_context.req_id
        if (
            req_id in self._prefetch_active_requests
            or req_id in self._prefetch_entries
            or req_id not in self._req_state
        ):
            return 0
        key_list = list(dict.fromkeys(keys))
        admitted = self._prefetch_admit(req_context, key_list) if key_list else 0
        self._metrics.on_prefetch_probe(
            admitted=admitted > 0,
            chunks=admitted,
            bytes=admitted * self._chunk_size,
        )
        return admitted

    def _pending_load_state(self) -> tuple[set[OffloadKey], int]:
        """Keys and prefetch-entry count of promotions staged but not submitted."""
        keys: set[OffloadKey] = set()
        prefetch_entries = 0
        for by_ctx in self._pending_load_submissions.values():
            for entry in by_ctx.values():
                keys.update(entry.keys)
                if entry.prefetch:
                    prefetch_entries += 1
        return keys, prefetch_entries

    def _claim_prefetch_progress(self, req_id: str, key: OffloadKey) -> None:
        """Record that `req_id` relies on prefetched progress it does not own."""
        if key not in self._prefetch_keys:
            return
        entry = self._prefetch_entries.get(req_id)
        if entry is not None and key in entry.keys:
            return
        self._prefetch_consumers.setdefault(req_id, set()).add(key)

    def _prefetch_key_wanted(self, key: OffloadKey) -> bool:
        """Whether any active admission, claim or committed plan needs `key`."""
        if any(key in entry.keys for entry in self._prefetch_entries.values()):
            return True
        if any(key in claimed for claimed in self._prefetch_consumers.values()):
            return True
        return any(key in state.plan_sources for state in self._req_state.values())

    def _drop_pending_prefetch_keys(
        self, keys: Collection[OffloadKey]
    ) -> set[OffloadKey]:
        """Drop staged prefetch keys before submission; returns the dropped set."""
        if not keys:
            return set()
        dropping = set(keys)
        dropped: set[OffloadKey] = set()
        for tier_idx, pending_by_ctx in list(self._pending_load_submissions.items()):
            for req_id, entry in list(pending_by_ctx.items()):
                if not entry.prefetch:
                    continue
                drop = [k for k in entry.keys if k in dropping]
                if not drop:
                    continue
                entry.keys = [k for k in entry.keys if k not in dropping]
                dropped.update(drop)
                if not entry.keys:
                    pending_by_ctx.pop(req_id, None)
            if not pending_by_ctx:
                self._pending_load_submissions.pop(tier_idx, None)
        self._inflight_promotion_keys.difference_update(dropped)
        return dropped

    def _release_unwanted_prefetch_keys(self, keys: Collection[OffloadKey]) -> None:
        """Settle prefetched keys that no active owner, claim or plan still needs.

        Unsubmitted chunks are dropped before submission; an in-flight job is
        cancelled through the tier only when every key it carries is unwanted
        (a job with wanted or already-consumed keys must keep running). Keys
        whose job cannot be cancelled count as unused.
        """
        settle = {
            key
            for key in keys
            if key in self._prefetch_keys and not self._prefetch_key_wanted(key)
        }
        if not settle:
            return
        cancelled: set[OffloadKey] = set()
        for job_id, job_keys in list(self._prefetch_job_keys.items()):
            hit = job_keys & settle
            if not hit or not job_keys <= settle:
                continue
            job_meta = self._jobs.get(job_id)
            if job_meta is None:
                continue
            tier = self.secondary_tiers[job_meta.tier_idx]
            cancel = getattr(tier, "cancel_load", None)
            if cancel is not None and cancel(job_id):
                self._prefetch_cancel_requested.add(job_id)
                cancelled |= hit
        self._drop_pending_prefetch_keys(settle - cancelled)
        unowned = settle - cancelled
        self._prefetch_keys.difference_update(settle)
        for job_id, job_keys in list(self._prefetch_job_keys.items()):
            remaining = job_keys - settle
            if remaining != job_keys:
                self._prefetch_job_keys[job_id] = remaining
        if cancelled:
            self._metrics.on_prefetch_cancelled(len(cancelled))
        if unowned:
            self._metrics.on_prefetch_unused(len(unowned))
        for entry in list(self._prefetch_entries.values()):
            entry.keys = [key for key in entry.keys if key in self._prefetch_keys]
            if not entry.keys:
                self._drop_prefetch_entry(entry.req_id)

    def _prune_prefetch_pending(self) -> None:
        """Drop staged prefetch keys whose last owner, claim or plan has gone."""
        pending = {
            key
            for by_ctx in self._pending_load_submissions.values()
            for entry in by_ctx.values()
            if entry.prefetch
            for key in entry.keys
        }
        stale = {key for key in pending if not self._prefetch_key_wanted(key)}
        if not stale:
            return
        self._release_unwanted_prefetch_keys(stale)
        self._drop_pending_prefetch_keys(stale)

    def _prefetch_admit(self, req_context: ReqContext, keys: list[OffloadKey]) -> int:
        cfg = self._prefetch_cfg
        if len(self.secondary_tiers) != 1:
            return 0
        tier_idx = 0
        tier = self.secondary_tiers[tier_idx]
        probe_max = getattr(tier, "probe_prefetch_run", None)
        if probe_max is None:
            return 0
        state = self._req_state[req_context.req_id]

        # Chunks already resident in DRAM and promotions already in flight need
        # no budget; the contiguous SSD probe starts at the first chunk that is
        # neither.
        shared: list[OffloadKey] = []
        start = len(keys)
        for i, key in enumerate(keys):
            if key in self._inflight_promotion_keys:
                shared.append(key)
                continue  # shared in-flight progress
            result = self.primary_tier.lookup(key, req_context)
            if result is LookupResult.MISS:
                start = i
                break
            if result is LookupResult.HIT and self.primary_tier.is_evictable(key):
                state.on_evictable_primary_hit(key)
            # HIT / HIT_PENDING: existing DRAM content is not prefetched again.
        if start >= len(keys):
            return 0

        candidate = keys[start:]
        try:
            run, _reason = probe_max(candidate, req_context)
        except Exception:  # pragma: no cover - a tier probe must not kill scheduling
            logger.exception("Prefetch probe failed for request %s", req_context.req_id)
            return 0
        if run <= 0:
            return 0
        prefix = candidate[:run]

        # Split the contiguous prefix into shared in-flight progress (already
        # covered by another promotion job) and the unique new chunks this
        # admission will actually read itself. Only the new chunks are budgeted
        # and counted.
        new_keys: list[OffloadKey] = []
        for key in prefix:
            if key in self._inflight_promotion_keys:
                shared.append(key)
            elif self.primary_tier.lookup(key, req_context) is LookupResult.MISS:
                new_keys.append(key)
            # Resident chunks inside the prefix (sparse primary hits) need no
            # budget; they are already readable.
        if not new_keys:
            return 0
        n = len(new_keys)
        nbytes = n * self._chunk_size

        # All-or-nothing budgets for the whole prefix's new unique chunks.
        if len(self._prefetch_active_requests) >= cfg.max_requests:
            return 0
        if len(self._prefetch_keys) + n > cfg.max_chunks:
            return 0
        if (len(self._prefetch_keys) + n) * self._chunk_size > cfg.max_bytes:
            return 0

        # Promotions staged in this step are not submitted yet, but they will
        # become jobs and DRAM allocations at flush. Count both so same-step
        # arrivals cannot exceed the job budget or consume the free-slot reserve.
        pending_keys, pending_prefetch_entries = self._pending_load_state()
        tier_pending = self._pending_load_submissions.get(tier_idx, {})
        if (
            len(self._prefetch_job_keys) + pending_prefetch_entries
            >= cfg.max_inflight_jobs
        ):
            return 0
        # The native read queue is capped by both the hard job limit and the
        # explicit reload limit (the tighter positive cap wins). Count jobs
        # already submitted and every job staged this step (on-demand and
        # prefetch), and leave at least one read slot for an on-demand reload.
        capacity = self._read_queue_capacity(tier)
        if capacity > 0 and (
            self._inflight_read_jobs(tier) + len(tier_pending) + 1 >= capacity
        ):
            return 0
        free_chunks = int(self.primary_tier.get_num_free_chunks())
        if free_chunks - len(pending_keys) - n < cfg.reserve_free_chunks:
            return 0
        # Do not merge prefetch keys into an on-demand promotion batch already
        # staged for this request in the same step (that batch may evict).
        if req_context.req_id in tier_pending:
            return 0

        admitted_keys: list[OffloadKey] = []
        for key in new_keys:
            if not self._initiate_promotion(tier_idx, key, req_context):
                # Roll back the prefixes queued so far: budget is all-or-nothing.
                for done_key in admitted_keys:
                    self._inflight_promotion_keys.discard(done_key)
                    state.promotion_sources.pop(done_key, None)
                pending = self._pending_load_submissions.get(tier_idx, {})
                entry = pending.get(req_context.req_id)
                if entry is not None:
                    done = set(admitted_keys)
                    entry.keys = [k for k in entry.keys if k not in done]
                    if not entry.keys:
                        pending.pop(req_context.req_id, None)
                        if not pending:
                            self._pending_load_submissions.pop(tier_idx, None)
                return 0
            admitted_keys.append(key)

        entry = self._pending_load_submissions[tier_idx][req_context.req_id]
        entry.prefetch = True
        self._prefetch_entries[req_context.req_id] = _PrefetchEntry(
            req_id=req_context.req_id,
            keys=list(new_keys),
            started_at=time.monotonic(),
        )
        self._prefetch_active_requests.add(req_context.req_id)
        self._prefetch_keys.update(new_keys)
        if shared:
            self._prefetch_consumers.setdefault(req_context.req_id, set()).update(
                shared
            )
        mark(
            f"kv:prefetch_admit req={req_context.req_id} new={n} "
            f"shared={len(shared)} skipped={start} bytes={nbytes}"
        )
        return n

    def _prefetch_allocation(
        self,
        tier_idx: int,
        offload_keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> tuple[list[OffloadKey], np.ndarray] | None:
        """Primary allocation for a prefetch promotion: free slots only."""
        prepare_free = getattr(self.primary_tier, "prepare_write_free", None)
        primary_write_result = (
            prepare_free(offload_keys, req_context)
            if prepare_free is not None
            else None
        )
        if primary_write_result is None:
            self._metrics.on_promotion_allocation_failure()
            return None
        store_spec = primary_write_result.store_spec
        assert isinstance(store_spec, CPULoadStoreSpec)
        self._metrics.on_promotion_allocated(tier_idx, len(store_spec.chunk_ids))
        self._note_prefetch_evictions(primary_write_result.evicted_keys)
        return primary_write_result.keys_to_store, store_spec.chunk_ids

    def _note_prefetch_evictions(self, keys: Iterable[OffloadKey]) -> None:
        """Count prefetched-and-ready chunks evicted before any plan used them."""
        evicted = [key for key in keys if key in self._prefetch_keys]
        if not evicted:
            return
        evicted_set = set(evicted)
        self._prefetch_keys.difference_update(evicted_set)
        for entry in list(self._prefetch_entries.values()):
            entry.keys = [k for k in entry.keys if k not in evicted_set]
            if not entry.keys:
                self._drop_prefetch_entry(entry.req_id)
        self._metrics.on_prefetch_evicted(len(evicted_set))

    def _drop_prefetch_entry(self, req_id: str) -> None:
        self._prefetch_entries.pop(req_id, None)
        self._prefetch_active_requests.discard(req_id)

    def _finish_prefetch_job(
        self, transfer_job: TieringTransferJob, completed_job: JobResult
    ) -> None:
        """Settle prefetch bookkeeping for one finished prefetch job."""
        prefetched = self._prefetch_job_keys.pop(completed_job.job_id, None)
        if not prefetched:
            self._prefetch_cancel_requested.discard(completed_job.job_id)
            return
        if not transfer_job.is_materialized():
            ok: set[OffloadKey] = set()
        elif completed_job.success:
            ok = set(transfer_job.keys)
        else:
            ok = set(completed_job.successful_keys or ())
        active = prefetched & self._prefetch_keys
        bad = active - ok
        if bad:
            self._prefetch_keys.difference_update(bad)
            for entry in list(self._prefetch_entries.values()):
                entry.keys = [k for k in entry.keys if k not in bad]
                if not entry.keys:
                    self._drop_prefetch_entry(entry.req_id)
            if completed_job.job_id in self._prefetch_cancel_requested:
                self._metrics.on_prefetch_cancelled(len(bad))
            else:
                self._metrics.on_prefetch_unused(len(bad))
        self._prefetch_cancel_requested.discard(completed_job.job_id)

    def _consume_prefetch_for_commit(
        self, req_id: str, keys: Collection[OffloadKey]
    ) -> None:
        """Settle prefetch ownership when a committed plan adopts `keys`.

        Committed prefetched chunks count as consumed. Keys of the owning
        request that the (possibly shortened) plan does not use are counted as
        unused only when no other owner, claim or committed plan still needs
        them; shared chunks adopted by a different request are consumed the
        same way.
        """
        used = {key for key in keys if key in self._prefetch_keys}
        if used:
            self._prefetch_keys.difference_update(used)
            self._metrics.on_prefetch_consumed(len(used))
            for entry in list(self._prefetch_entries.values()):
                entry.keys = [k for k in entry.keys if k not in used]
                if not entry.keys:
                    self._drop_prefetch_entry(entry.req_id)
        entry = self._prefetch_entries.get(req_id)
        if entry is not None:
            leftover = [k for k in entry.keys if k in self._prefetch_keys]
            self._drop_prefetch_entry(req_id)
            # Shared leftovers may still be claimed by another request.
            self._release_unwanted_prefetch_keys(leftover)
        # The plan now covers any shared keys this request relied on.
        self._release_shared_claims(req_id)

    def _release_shared_claims(self, req_id: str) -> None:
        """Drop one consumer's shared-progress claims; settle released keys."""
        claimed = self._prefetch_consumers.pop(req_id, None)
        if not claimed:
            return
        self._release_unwanted_prefetch_keys(claimed)

    def _cancel_prefetch_for_request(self, req_id: str) -> None:
        """Release a finishing/timed-out request's prefetch ownership.

        Pending records and in-flight jobs keep running while another active
        admission, shared claim or committed plan still needs their keys;
        chunks with no remaining holder settle as cancelled or unused.
        """
        self._release_shared_claims(req_id)
        entry = self._prefetch_entries.pop(req_id, None)
        self._prefetch_active_requests.discard(req_id)
        if entry is not None:
            self._release_unwanted_prefetch_keys(entry.keys)
        # A shared pending record may outlive its admission entry; settle keys
        # whose last holder has gone before they are submitted.
        self._prune_prefetch_pending()

    def _clear_prefetch_bookkeeping(self) -> None:
        """Drop all prefetch ownership and budgets at reset/invalidation."""
        self._prefetch_entries.clear()
        self._prefetch_active_requests.clear()
        self._prefetch_keys.clear()
        self._prefetch_job_keys.clear()
        self._prefetch_cancel_requested.clear()
        self._prefetch_consumers.clear()

    def _maybe_cancel_timed_out_prefetch(self) -> None:
        timeout_s = self._prefetch_cfg.timeout_s
        if timeout_s <= 0 or not self._prefetch_entries:
            return
        now = time.monotonic()
        for req_id, entry in list(self._prefetch_entries.items()):
            if now - entry.started_at > timeout_s:
                self._cancel_prefetch_for_request(req_id)

    def _plans_containing(
        self, keys: Collection[OffloadKey]
    ) -> list[tuple[RequestState, list[OffloadKey]]]:
        """Committed plans holding any of `keys`, each with those keys."""
        plans: list[tuple[RequestState, list[OffloadKey]]] = []
        for state in self._req_state.values():
            if not state.plan_sources:
                continue
            common = [key for key in keys if key in state.plan_sources]
            if common:
                plans.append((state, common))
        return plans

    def _plan_has_pending_key(self, state: RequestState) -> bool:
        """Whether a committed key has not landed yet.

        A plan whose keys are all pinned waits on nothing. Otherwise an
        unpinned key may be in flight, or resident or gone once the plan's
        pins were released, so check where each one is.
        """
        if len(state.plan_sources) == len(state.commit_pins):
            return False
        return any(
            self._locate(key, state.req_context, promote=False)[0]
            is LookupResult.HIT_PENDING
            for key in state.plan_sources
            if key not in state.commit_pins
        )

    def _pin_for_plans(self, keys: Collection[OffloadKey]) -> None:
        """Pin newly readable chunks for every plan that committed them."""
        for state, plan_keys in self._plans_containing(keys):
            self._pin_readable(state, plan_keys)

    def _find_secondary_copy(
        self,
        key: OffloadKey,
        req_context: ReqContext,
        exclude_tier_idx: int | None = None,
    ) -> _SecondaryCopy | None:
        """Return the first secondary copy of `key`, or RETRY if no tier has
        converged; None when no allowed tier holds it."""
        any_retry = False
        for i, tier in enumerate(self.secondary_tiers):
            if i == exclude_tier_idx:
                continue
            if not tier.access_mode.can_read:
                continue
            if not req_context.load_tier_filter.allows(tier.medium, tier.locality):
                continue
            result = tier.lookup(key, req_context)
            if result is LookupResult.HIT:
                return _SecondaryCopy(i, result)
            if result is LookupResult.RETRY:
                any_retry = True
        if any_retry:
            return _SecondaryCopy(None, LookupResult.RETRY)
        return None

    def _promotion_source_for_key(self, key: OffloadKey) -> CacheHitSource | None:
        """Tier provenance of an in-flight promotion another request started."""
        for job_meta in self._jobs.values():
            transfer_job = job_meta.transfer_job
            if (
                transfer_job.is_promotion
                and transfer_job.is_materialized()
                and key in transfer_job.requested_keys
            ):
                return self.secondary_tiers[job_meta.tier_idx].cache_hit_source
        if key in self._inflight_promotion_keys or key in self._prefetch_keys:
            # Pending promotion / prefetched-ready key: attribute the tier hit
            # source so shared or already-completed prefetch progress is disk.
            for tier in self.secondary_tiers:
                source = tier.cache_hit_source
                if source is not None:
                    return source
        return None

    def _locate(
        self,
        key: OffloadKey,
        req_context: ReqContext,
        exclude_tier_idx: int | None = None,
        *,
        promote: bool = True,
    ) -> tuple[LookupResult, int | None]:
        """Where `key` is now, and the tier to promote it from if it is not
        resident. HIT_PENDING without a tier is a primary write in flight."""
        result = self.primary_tier.lookup(key, req_context)
        if result is LookupResult.MISS and key in self._inflight_promotion_keys:
            # A queued promotion claims its primary slot when it materializes.
            return LookupResult.HIT_PENDING, None
        if result is not LookupResult.MISS or not promote or self._promotions_held:
            return result, None
        copy = self._find_secondary_copy(key, req_context, exclude_tier_idx)
        if copy is None:
            return LookupResult.MISS, None
        if copy.result is LookupResult.RETRY:
            return LookupResult.RETRY, None
        return LookupResult.HIT_PENDING, copy.tier_idx

    def _flush_pending_promotions(self) -> None:
        """Submit one batched submit_load() per (tier, request).

        Called from on_schedule_end() at the end of each scheduler step,
        flushing all promotion requests deferred during lookup().
        """
        if not self._pending_load_submissions:
            return

        for tier_idx, pending_by_ctx in self._pending_load_submissions.items():
            tier = self.secondary_tiers[tier_idx]
            for entry in pending_by_ctx.values():
                alloc_fn = functools.partial(
                    self._prefetch_allocation
                    if entry.prefetch
                    else self._promotion_allocation,
                    tier_idx,
                )
                job_id = self._next_job_id()
                job_metadata = TieringTransferJob(
                    is_promotion=True,
                    job_id=job_id,
                    req_context=entry.req_context,
                    keys=entry.keys,
                    alloc_fn=alloc_fn,
                )
                self._register_job(job_metadata, tier_idx)
                if entry.prefetch:
                    self._prefetch_job_keys[job_id] = {
                        k for k in entry.keys if k in self._prefetch_keys
                    }
                mark(
                    f"kv:promotion_submit req={entry.req_context.req_id} "
                    f"job={job_id} keys={len(entry.keys)} "
                    f"prefetch={int(entry.prefetch)}"
                )
                tier.submit_load(job_metadata)

        self._pending_load_submissions.clear()

    @override
    def prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        """Prepare chunks to be loaded from primary tier to GPU.

        Callers only pass keys already confirmed HIT by lookup() earlier this
        step.

        This increments ref_cnt on the chunks in the primary tier, protecting
        them from eviction during the transfer.

        Args:
            keys: Chunks to prepare for loading.
            req_context: Per-request context.

        Returns:
            LoadStoreSpec for reading from primary tier.

        """
        spec = self.primary_tier.prepare_load(keys, req_context)
        self._record_req_context(req_context)
        # The load now pins its own chunks; the plan's pins can go.
        self._release_plan(req_context.req_id)
        return spec

    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """Mark chunks as done loading from primary tier to GPU.

        This decrements ref_cnt on the chunks in the primary tier, allowing
        them to be evicted again.

        Args:
            keys: Chunks that finished loading.
            req_context: Per-request context.

        """
        self.primary_tier.complete_load(keys, req_context)
        self._record_req_context(req_context)

    @override
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        """Prepare chunks to be stored from GPU to primary tier.

        CRITICAL: This method polls for finished jobs FIRST to ensure that any
        completed async transfers have their ref_cnt decremented before the
        primary tier makes eviction decisions.

        For request-level tiers, chunks already present in the primary tier
        are immediately cascaded via submit_store().

        Args:
            keys: Chunks to prepare for storing.
            req_context: Per-request context.
            trigger: Why the connector asks for the store.
            drain: Whether the store continues a finished request's tail.

        Returns:
            PrepareStoreOutput describing where to store chunks and what was
            evicted, or None if store cannot proceed.

        """
        # Step 1: Poll for completed async jobs FIRST
        # _process_finished_jobs() handles two kinds of completions here:
        #  - Cascade completions (store to a secondary tier, either a local
        #    cascade or a store job created for a remote requester via
        #    claim_hits()): decrements ref_cnt on the primary chunks
        #    that were read, making them evictable again once ref_cnt hits 0.
        #  - Promotion completions (secondary->primary loads): sets a
        #    not-yet-ready chunk's ref_cnt from -1 to 0 via complete_write(),
        #    making it evictable for the first time.
        # Both must be accounted for before the eviction decision below.
        # Unconditional, not _maybe_process_finished_jobs(): eviction must see
        # the freshest completions, and on_schedule_end now runs at the very end
        # of the step, so the once-per-step gate would otherwise still be set by
        # this step's first lookup() and skip the poll.
        self._processed_jobs_this_step = True
        self._process_finished_jobs()
        state = self._get_req_state(req_context)

        if self._ssd_write_policy == "on_eviction":
            return self._prepare_store_on_eviction(
                keys, req_context, state, trigger=trigger, drain=drain
            )

        # Step 2: Store to primary tier (new chunks only).
        # Cascading of these newly-stored chunks to participating tiers
        # happens later in complete_store(), after the GPU→Primary transfer
        # completes.
        primary_result = self.primary_tier.prepare_store(
            keys, req_context, trigger=trigger, drain=drain
        )

        if primary_result is None:
            return None

        self._note_prefetch_evictions(primary_result.evicted_keys)
        if primary_result.keys_to_store:
            state.pending_primary_stores += 1

        # Step 3: For request-level tiers, cascade chunks already in primary
        request_level_tiers = state.request_level_tiers
        if request_level_tiers:
            # Keys to store cascade once stored, and keys to retry when offered
            # again.
            deferred_keys = set(primary_result.keys_to_store)
            deferred_keys.update(primary_result.keys_to_retry)
            keys_already_in_primary = tuple(k for k in keys if k not in deferred_keys)
            if keys_already_in_primary:
                self._cascade_existing_chunks_to_request_level_tiers(
                    keys_already_in_primary, req_context, request_level_tiers
                )

        return primary_result

    def _prepare_store_on_eviction(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        state: RequestState,
        *,
        trigger: StoreTrigger,
        drain: bool,
    ) -> PrepareStoreOutput | None:
        """Prepare a store when SSD writes happen on primary eviction pressure.

        Allocation only uses free slots; the part that does not fit is retried
        by the connector.  A capacity shortfall retains LRU victims in the
        primary and demotes them asynchronously, so the retried offer finds
        their slots on a later step.  A hand-off offer is not repeated, so it
        never starts demotions.
        """
        deferred = self.primary_tier.prepare_store_deferred(
            keys, req_context, drain=drain
        )
        if deferred is None:
            return None
        result = deferred.output
        if deferred.capacity_shortfall > 0 and trigger is StoreTrigger.ON_COMPUTE:
            result.evicted_keys.extend(
                self._start_demotions(
                    keys,
                    req_context,
                    drain=drain,
                    capacity_shortfall=deferred.capacity_shortfall,
                )
            )
        self._note_prefetch_evictions(result.evicted_keys)
        if result.keys_to_store:
            state.pending_primary_stores += 1
        return result

    def _start_demotions(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        drain: bool,
        capacity_shortfall: int,
    ) -> list[OffloadKey]:
        """Retain LRU victims for a shortfall and demote them asynchronously.

        At most half the primary's slots are held by in-flight demotions.
        Slots already reserved count as future free capacity, so retrying an
        offer while its demotion is in flight does not evict more victims.
        A victim whose SSD copy is already published is reclaimed directly;
        others are submitted as one demotion job, or dropped when the tier
        cannot accept a write.  Returns every victim key in LRU order.
        """
        tier_idx = 0
        tier = self.secondary_tiers[tier_idx]
        reserved = self.primary_tier.num_reserved_evictions
        budget = self._demotion_slot_cap - reserved
        needed = capacity_shortfall - reserved
        if budget <= 0 or needed <= 0:
            return []
        victims = self.primary_tier.reserve_evictions(
            keys, req_context, drain=drain, max_count=min(needed, budget)
        )
        if not victims:
            return []

        published = tier.probe_published([victim.key for victim in victims])
        to_demote = []
        for victim, is_published in zip(victims, published, strict=True):
            if is_published:
                self.primary_tier.commit_evictions([victim.chunk_id])
                self._metrics.on_demotion_reclaimed(tier_idx, 1)
            else:
                to_demote.append(victim)

        if to_demote and self._should_store_to_tier(tier, len(to_demote)):
            job = TieringTransferJob(
                job_id=self._next_job_id(),
                req_context=req_context,
                keys=[victim.key for victim in to_demote],
                is_promotion=False,
                chunk_ids=np.array([victim.chunk_id for victim in to_demote]),
                is_demotion=True,
            )
            self._register_job(job, tier_idx)
            self._metrics.on_demotion_submitted(tier_idx, len(to_demote))
            tier.submit_store(job)
        elif to_demote:
            self.primary_tier.drop_evictions([victim.chunk_id for victim in to_demote])
            self._metrics.on_demotion_dropped(tier_idx, len(to_demote))

        return [victim.key for victim in victims]

    def _cascade_existing_chunks_to_request_level_tiers(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        request_level_tiers: set[int],
    ) -> None:
        """For tiers that requested request-level policy, submit_store() for
        chunks that are already present in the primary tier.

        A key whose primary write is still in flight (HIT_PENDING) cannot be
        dropped: prepare_store already excluded it as present, and the
        scheduler advances past its chunk, so no path offers it again. Park it
        instead. MISS keys are dropped, since nothing is there to read.

        The primary tier resolves every key it holds, so RETRY cannot reach
        here. Parking on it would have no guarantee of ever draining, which is
        what makes parking HIT_PENDING safe, so it is rejected rather than
        guessed at.
        """
        state = self._req_state[req_context.req_id]
        ready_keys = []
        for key in keys:
            result = self.primary_tier.lookup(key, req_context)
            if result is LookupResult.HIT:
                ready_keys.append(key)
            elif result is LookupResult.HIT_PENDING:
                state.pending_cascade_keys.append(key)
            else:
                assert result is LookupResult.MISS, (
                    f"primary tier returned {result} for a cascade key"
                )
        if not ready_keys:
            return

        for tier_idx in request_level_tiers:
            tier = self.secondary_tiers[tier_idx]
            if not self._should_store_to_tier(tier, len(ready_keys)):
                continue
            claim = self._claim(ready_keys, req_context, tier_idx, promote=False)
            assert not claim.pending_keys and not claim.missing_keys
            if claim.job is not None:
                tier.submit_store(claim.job)

    def _flush_pending_cascades(self) -> None:
        """Retry request-level cascades parked on an in-flight primary write.

        A parked key always resolves, to HIT or to MISS, so the set drains and
        a request cannot be held from finalization forever.
        """
        for req_id, state in list(self._req_state.items()):
            if not state.pending_cascade_keys:
                continue
            assert state.request_level_tiers
            keys, state.pending_cascade_keys = state.pending_cascade_keys, []
            self._cascade_existing_chunks_to_request_level_tiers(
                keys, state.req_context, state.request_level_tiers
            )
            self._maybe_finalize_request(req_id)

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        success: bool = True,
    ) -> None:
        """Mark chunks as done storing from GPU to primary tier.

        This is where secondary tier cascading happens — after chunks are
        confirmed to be in the primary tier, they are cascaded to secondary
        tiers that accept stores for this request.

        For each secondary tier:
        1. Call primary.prepare_read() to get LoadStoreSpec AND increment
           ref_cnt (protecting chunks during async transfer)
        2. Call tier.submit_store() to start async transfer: primary→secondary
        3. Track the job in _store_jobs dictionary

        Args:
            keys: Chunks that finished storing.
            req_context: Per-request context forwarded to primary.prepare_read().
            trigger: The trigger given to the matching prepare_store().
            success: Whether the GPU→primary transfer succeeded.

        """
        # Step 1: Complete store in primary tier (makes chunks loadable)
        dropped_keys = self.primary_tier.complete_store(
            keys, req_context, trigger=trigger, success=success
        )
        if success:
            self._pin_for_plans(keys)

        req_id = req_context.req_id
        state = self._get_req_state(req_context)
        if success and dropped_keys:
            # Invalidated keys were dropped instead of stored.
            dropped = set(dropped_keys)
            keys = [key for key in keys if key not in dropped]
        # Under on_eviction only the primary copy is published here; SSD writes
        # start from primary eviction pressure in prepare_store().
        if success and keys and self._ssd_write_policy == "eager":
            # Each participating tier gets its own pin for the async transfer.
            skip_tiers = state.skip_cascade_tiers
            for tier_idx, tier in enumerate(self.secondary_tiers):
                if skip_tiers is not None and tier_idx in skip_tiers:
                    continue
                if not self._should_store_to_tier(tier, len(keys)):
                    continue
                claim = self._claim(keys, req_context, tier_idx, promote=False)
                assert not claim.pending_keys and not claim.missing_keys
                if claim.job is not None:
                    tier.submit_store(claim.job)

        # Note: The async transfers are now in flight. Their completion is
        # tracked via get_finished_jobs() / _maybe_process_finished_jobs().
        assert state.pending_primary_stores > 0
        state.pending_primary_stores -= 1
        self._maybe_finalize_request(req_id)

    def _claim(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        tier_idx: int,
        *,
        promote: bool = True,
    ) -> ClaimResult:
        """Shared claim path. `tier_idx` is excluded from promotion discovery."""
        keys = list(dict.fromkeys(keys))

        resident: list[OffloadKey] = []
        pending: list[OffloadKey] = []
        missing: list[OffloadKey] = []
        to_promote: list[tuple[int, OffloadKey]] = []

        for key in keys:
            result, source_tier = self._locate(
                key, req_context, tier_idx, promote=promote
            )
            if result is LookupResult.HIT:
                resident.append(key)
            elif result is LookupResult.HIT_PENDING:
                if source_tier is None:
                    pending.append(key)
                else:
                    to_promote.append((source_tier, key))
            else:
                (pending if result is LookupResult.RETRY else missing).append(key)

        job: TieringTransferJob | None = None
        # Pin residents now: a promotion claims its primary slot later, when it
        # materializes, and that allocation can evict idle chunks.
        if resident:
            # A serve claim is not a local load: pin without touching the
            # request's recency.
            primary_chunks_spec = self.primary_tier.prepare_read(resident, req_context)
            assert isinstance(primary_chunks_spec, CPULoadStoreSpec)
            job = TieringTransferJob(
                is_promotion=False,
                job_id=self._next_job_id(),
                req_context=req_context,
                keys=resident,
                chunk_ids=primary_chunks_spec.chunk_ids,
            )
            self._register_job(job, tier_idx)

        rejected: list[OffloadKey] = []
        # A key the request's promotion budget cannot cover is rejected.
        for source_tier, key in to_promote:
            if self._initiate_promotion(source_tier, key, req_context):
                pending.append(key)
            else:
                rejected.append(key)
        return ClaimResult(job, pending, missing, rejected)

    @override
    def on_new_request(
        self,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> RequestOffloadingContext:
        """Query each secondary tier for its offload policy preference.

        Returns REQUEST_LEVEL if ANY secondary tier wants request-level.
        Record request-level and cascade opt-out decisions separately.
        """
        state = RequestState(req_context=req_context)
        self._metrics.on_new_request(req_context)
        for tier_idx, tier in enumerate(self.secondary_tiers):
            if tier_idx == exclude_tier_idx:
                continue
            tier_ctx = tier.on_new_request(req_context)
            if not tier_ctx.receives_stores:
                if state.skip_cascade_tiers is None:
                    state.skip_cascade_tiers = set()
                state.skip_cascade_tiers.add(tier_idx)
            if tier_ctx.policy == OffloadPolicy.REQUEST_LEVEL:
                if state.request_level_tiers is None:
                    state.request_level_tiers = set()
                state.request_level_tiers.add(tier_idx)
        self.primary_tier.on_new_request(req_context)
        self._req_state[req_context.req_id] = state

        policy = (
            OffloadPolicy.REQUEST_LEVEL
            if state.request_level_tiers
            else OffloadPolicy.CHUNK_LEVEL
        )
        return RequestOffloadingContext(policy=policy)

    @override
    def on_request_finished(
        self,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> None:
        self.primary_tier.on_request_finished(req_context)
        state = self._get_req_state(req_context)
        state.is_finished = True
        # A plan that never reached prepare_load gives its pins back now.
        self._release_plan(req_context.req_id)
        self._cancel_request_promotions(req_context.req_id)
        self._maybe_finalize_request(req_context.req_id, exclude_tier_idx)

    def _maybe_cancel_promotion(self, job_id: JobId) -> None:
        job_meta = self._jobs[job_id]
        transfer_job = job_meta.transfer_job
        assert transfer_job.is_promotion
        if transfer_job.maybe_cancel():
            assert not transfer_job.is_materialized()
            # Cancellation prevents materialization. Safe to update
            # inflight promotion keys book-keeping.
            self._inflight_promotion_keys.difference_update(transfer_job.requested_keys)
            self._maybe_update_plan_sources(job_meta, transfer_job.requested_keys)

    def _cancel_request_promotions(self, req_id: str) -> None:
        """Stop a finished request's promotions before they materialize.

        Drops queued (not yet submitted) on-demand promotions and cancels
        unmaterialized in-flight on-demand promotion jobs. Prefetch progress is
        released through the shared-aware settlement in
        ``_cancel_prefetch_for_request``: pending records and in-flight jobs
        another request still claims or plans are kept.
        """
        # Shared-progress claims go first; the request no longer relies on keys
        # other admissions are promoting (orphans are released).
        self._release_shared_claims(req_id)
        # Drop pending on-demand submissions for the request. Prefetch records
        # stay for remaining holders and are settled by the release below.
        for tier_idx, pending_by_ctx in list(self._pending_load_submissions.items()):
            entry = pending_by_ctx.get(req_id)
            if entry is not None and not entry.prefetch:
                del pending_by_ctx[req_id]
                self._inflight_promotion_keys.difference_update(entry.keys)
            if not pending_by_ctx:
                del self._pending_load_submissions[tier_idx]

        # Cancel submitted promotions, that are still unmaterialized
        # for the request.
        state = self._req_state[req_id]
        for job_id in state.promotion_job_ids:
            self._maybe_cancel_promotion(job_id)
        self._cancel_prefetch_for_request(req_id)

    def _maybe_finalize_request(
        self,
        req_id: str,
        exclude_tier_idx: int | None = None,
    ) -> None:
        """Finalize secondary tiers once no more cascades can be submitted.

        Their finalization is delayed until pending GPU->primary stores
        finish, since those callbacks may still submit secondary stores.
        """
        state = self._req_state[req_id]
        if not state.is_finished:
            return
        if state.pending_primary_stores != 0:
            return
        if state.pending_cascade_keys:
            return

        for tier_idx, tier in enumerate(self.secondary_tiers):
            if tier_idx == exclude_tier_idx:
                continue
            tier.on_request_finished(state.req_context)
        self._metrics.on_request_finished(state.req_context)
        if self._prefetch_entries.get(req_id) is not None:
            self._cancel_prefetch_for_request(req_id)
        del self._req_state[req_id]
        self._promotion_failed_requests.discard(req_id)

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
        return StepResult(
            pending=self.has_pending_work(),
            events=list(self.take_events()),
            stats=self.get_stats(),
        )

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        """End-of-schedule hook: process finished jobs, flush deferred
        promotions, and reset the per-step gate.

        Called once per scheduler step, as the last manager call of the step,
        from OffloadingConnectorScheduler.build_connector_meta().
        """
        # Catch-all poll: guarantees jobs are processed even on steps where
        # lookup()/prepare_store() were never called (e.g. no requests
        # scheduled but a tier still has_pending_work()).
        self._maybe_process_finished_jobs()

        for tier in self.secondary_tiers:
            tier.serve_external_requests(self._tier_parents[tier])

        # Reset the per-step gate AFTER serve_external_requests so that
        # lookup() calls within it skip redundant _process_finished_jobs().
        self._processed_jobs_this_step = False

        # A plan whose request was not scheduled this step must not hold pins
        # while it waits for device blocks. A plan still waiting for one of its
        # chunks to land (its own promotion, or another request's promotion or
        # store) keeps them: it waits on data, and dropping the pins only
        # invites evictions that the next commit would have to repair.
        # Release before the flush, so a promotion that claims its slot as it is
        # submitted finds the space these pins held.
        live = context.live_plan_req_ids
        for req_id, req_state in self._req_state.items():
            if req_id in live or not req_state.commit_pins:
                continue
            if self._plan_has_pending_key(req_state):
                continue
            self._unpin(req_state, list(req_state.commit_pins))
        self._flush_pending_promotions()
        self._maybe_cancel_timed_out_prefetch()
        self._promotion_failed_requests.difference_update(context.preempted_req_ids)
        # The demand budget is per step: a request's next lookup walk starts
        # from the primary tier's availability at that time.
        for req_state in self._req_state.values():
            req_state.reset_promotion_budget()

        # Keys parked by this step's prepare_store cannot have completed yet, so
        # they are simply re-parked here and retried on the next step. That is
        # safe: _maybe_finalize_request() holds off while pending_cascade_keys is
        # non-empty, so nothing finalizes early and the list still drains.
        self._flush_pending_cascades()
        self.primary_tier.on_schedule_end(context)
        for tier in self.secondary_tiers:
            tier.on_schedule_end(context)

        for req_id in context.new_req_ids:
            state = self._req_state.get(req_id)
            if state is None:
                continue
            self._metrics.on_request_allocated(state.req_context)

        return self.has_pending_work()

    def has_pending_work(self) -> bool:
        """Report whether outstanding work needs an engine step to finish.

        Work a live tier-poll thread finishes on its own, other than
        promotions, is excluded, so an engine that only serves peers can go
        idle.
        """
        if self._polled_tiers:
            # Without a live thread, or with another tier a peer lookup can
            # promote from, only a step makes progress.
            thread = self._tier_poll_thread
            if thread is None or not thread.is_alive() or len(self.secondary_tiers) > 1:
                return True
            # Promotions emit stored events; see StepResult.pending.
            return any(
                state.pending_cascade_keys for state in self._req_state.values()
            ) or any(job.transfer_job.is_promotion for job in self._jobs.values())
        return (
            bool(self._jobs)
            or bool(self._deferred_releases)
            or any(state.pending_cascade_keys for state in self._req_state.values())
            or any(tier.has_pending_work() for tier in self.secondary_tiers)
        )

    def take_events(self) -> Iterable[OffloadingEvent]:
        """Yield events owned by the primary and secondary tiers.

        Yields:
            New OffloadingEvents collected by each tier since the last call.

        """
        yield from self.primary_tier.take_events()
        for tier in self.secondary_tiers:
            yield from tier.take_events()

    @override
    def reset_cache(self) -> None:
        """Reset transfer bookkeeping and primary-tier cache.

        Called during sleep, weight update, or resume. Each secondary tier
        drains its in-flight transfers via drain_jobs() so no tier I/O is
        touching primary memory before the primary tier is reset. A stuck
        tier will block here visibly — preferable to silent corruption
        from reusing primary slots while a transfer is mid-copy.

        Secondary tiers are intentionally not reset: persistent stores
        (FS, network) keep their data across resets. Active request state is
        retained so those requests can continue after the reset; finished
        requests are finalized and removed.

        Promotions are then held until on_reset_flushed(): a worker may still
        write a freed primary chunk for a job in flight at the reset (a late
        DMA), so no promotion may fill one meanwhile. lookup() is also reached
        from serve_external_requests() through each tier's ParentManager, so
        the hold sits here rather than in the scheduler. While held, a chunk
        missing from the primary tier is a MISS, so the request recomputes it
        and a peer is told it is absent; RETRY would instead stall both until
        the hold is released.
        """
        for tier in self.secondary_tiers:
            tier.drain_jobs()
        # All tier I/O has stopped; consume their completion notifications
        # so manager bookkeeping is consistent before the primary reset.
        self._process_finished_jobs()
        assert not self._jobs
        assert not self._deferred_releases, (
            "drain_jobs() returned with deferred releases still pending"
        )
        if self._ssd_write_policy == "on_eviction":
            assert self.primary_tier.num_reserved_evictions == 0, (
                "drain_jobs() returned with reserved evictions still pending"
            )

        # _inflight_promotion_keys are updated as soon as promotions are initiated.
        # Work in _pending_load_submissions are never submitted (cleared below).
        for _, pending_by_ctx in self._pending_load_submissions.items():
            for entry in pending_by_ctx.values():
                self._inflight_promotion_keys.difference_update(entry.keys)
        assert not self._inflight_promotion_keys, (
            "inflight promotion keys survived drain + pending-submission removal"
        )

        # Deferred promotion submissions reserve primary slots that the
        # reset below invalidates; their submit_load() has not yet been
        # called so no tier I/O is touching that memory.
        self._pending_load_submissions.clear()
        self._clear_prefetch_bookkeeping()
        for state in self._req_state.values():
            state.promotion_sources.clear()
            state.plan_sources.clear()
            state.commit_pins.clear()
        self._promotion_failed_requests.clear()
        self._metrics.assert_idle()

        finished_req_ids = []
        for req_id, state in self._req_state.items():
            state.pending_primary_stores = 0
            state.pending_cascade_keys.clear()
            if not state.is_finished:
                continue
            for tier in self.secondary_tiers:
                tier.on_request_finished(state.req_context)
            self._metrics.on_request_finished(state.req_context)
            finished_req_ids.append(req_id)

        self.primary_tier.reset_cache()

        for req_id in finished_req_ids:
            del self._req_state[req_id]
        self._processed_jobs_this_step = False

        for tier in self.secondary_tiers:
            if tier.bp_detector is not None:
                tier.bp_detector.reset()
        self._promotions_held = bool(self.secondary_tiers)

    @override
    def invalidate_persistent_cache(self) -> None:
        """Drop data that secondary tiers keep across reset_cache().

        Called after a weight update was committed, following reset_cache():
        the primary tier is already empty and promotions are held until the
        reset fence is flushed. Drain and consume any remaining tier jobs
        first, so no completion can republish a key after its tier index is
        cleared. Active request state is retained; a tier clears its own
        per-request decisions (such as cached reload decisions) in the hook.
        """
        for tier in self.secondary_tiers:
            tier.drain_jobs()
        self._process_finished_jobs()
        assert not self._jobs
        assert not self._deferred_releases, (
            "drain_jobs() returned with deferred releases still pending"
        )
        if self._ssd_write_policy == "on_eviction":
            assert self.primary_tier.num_reserved_evictions == 0, (
                "drain_jobs() returned with reserved evictions still pending"
            )
        self._clear_prefetch_bookkeeping()
        for tier in self.secondary_tiers:
            tier.invalidate_persistent_cache()
        self._processed_jobs_this_step = False

    @override
    def on_reset_flushed(self) -> None:
        self._promotions_held = False

    def get_stats(self) -> OffloadingConnectorStats | None:
        stats = self.primary_tier.get_stats()

        if stats is not None and stats.is_empty():
            stats = None

        self._metrics.record_backpressure(self.secondary_tiers)
        demotion_reserved = (
            self.primary_tier.num_reserved_evictions
            if self._ssd_write_policy == "on_eviction"
            else None
        )
        metrics_stats = self._metrics.take_stats(demotion_reserved)
        if metrics_stats is not None:
            if stats is None:
                stats = metrics_stats
            else:
                stats.aggregate(metrics_stats)

        for tier in self.secondary_tiers:
            tier_stats = tier.get_stats()
            if tier_stats is None or tier_stats.is_empty():
                continue
            if stats is None:
                stats = tier_stats
            else:
                stats.aggregate(tier_stats)

        return stats

    @override
    def config_info(self) -> Sequence[ConfigInfoMapping]:
        """Return one mapping for each tier, primary tier first, with TIER_LABEL.

        Raises:
            ValueError: If the primary tier returns more than one mapping.

        """
        (primary_info,) = self.primary_tier.config_info()
        primary_tier_info = dict(primary_info)
        primary_tier_info[TIER_LABEL] = self._metrics.primary_tier_label[0]
        if self._ssd_write_policy != "eager":
            primary_tier_info["ssd_write_policy"] = self._ssd_write_policy
            primary_tier_info["ssd_demotion_slot_cap"] = self._demotion_slot_cap
        tier_infos = [primary_tier_info]

        for tier in self.secondary_tiers:
            tier_info = dict(tier.config_info())
            tier_info[TIER_LABEL] = self._metrics.tier_label(self._tier_index[tier])[0]
            tier_infos.append(tier_info)

        return tier_infos

    @override
    def shutdown(self) -> None:
        """Shut down secondary tiers before releasing primary resources.

        Stops the tier-poll thread first: it drives tier transports, and
        tearing one down underneath it (closing a socket, destroying a ZMQ
        context) can take the process down rather than raise. If the thread
        will not exit, hold the manager lock across tier teardown so it cannot
        be mid-round, and raise if even that is unavailable -- tearing a tier
        down under a live round risks a crash, and skipping it silently would
        leak the primary's shared memory region.

        Unlike every other manager method, call this WITHOUT holding
        self.lock: it takes the lock itself, which is not reentrant, and the
        tier-poll thread needs the lock free to notice the stop request
        and exit. A caller that does hold it only gets the RuntimeError above,
        after waiting out the timeout.

        Every secondary tier is given a shutdown attempt. If any shutdown
        fails, preserve the primary mmap because a failed tier may still use it.
        """
        self._stop_tier_poll_thread()
        if self._tier_poll_thread is not None:
            if not self._lock.acquire(timeout=_TIER_POLL_JOIN_TIMEOUT_S):
                raise RuntimeError(
                    "KV offload tier-poll thread is still running and the "
                    "manager lock is unavailable; secondary tiers were not "
                    "shut down. shutdown() must be called without holding "
                    "manager.lock."
                )
            try:
                self._shutdown_tiers()
            finally:
                self._lock.release()
            return
        self._shutdown_tiers()

    def _shutdown_tiers(self) -> None:
        shutdown_error: Exception | None = None
        for tier_idx, tier in enumerate(self.secondary_tiers):
            try:
                tier.shutdown()
            except Exception as exc:
                shutdown_error = exc
                logger.exception(
                    "Failed to shut down secondary tier #%d "
                    "(tier_type=%s, impl_class=%s)",
                    tier_idx,
                    tier.tier_type,
                    type(tier).__name__,
                )

        if shutdown_error is not None:
            raise shutdown_error

        self.primary_tier.shutdown()
