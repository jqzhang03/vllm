# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TieringOffloadingSpec: Spec for multi-tier KV cache offloading.

This spec creates a TieringOffloadingManager with a CPU primary tier
and configurable secondary tiers (e.g., Storage, Network).

Configuration via kv_connector_extra_config:
  - cpu_bytes_to_use: (required) Bytes to allocate for CPU primary tier
  - block_size: (optional) Tokens per offloaded chunk (default: GPU block size)
  - eviction_policy: (optional) Primary tier eviction policy: built-in "lru"/
    "arc", or the name of a policy registered via CachePolicyFactory, or an
    out-of-tree CachePolicy class name paired with cache_policy_module_path
    (default: "lru")
  - cache_policy_module_path: (optional) Python import path to load
    eviction_policy from when it names an out-of-tree CachePolicy not
    registered via CachePolicyFactory
  - primary_backend: (optional) Primary-tier implementation: "python" (default,
    the existing CPUOffloadingManager-based tier) or "native" (the C++
    NativeDramPrimaryTierManager; requires eviction_policy="lru", no custom
    policy and store_threshold < 2; retention hints are unsupported)
  - ssd_write_policy: (optional) When secondary-tier stores are written:
    "eager" (default) cascades every completed primary store; "on_eviction"
    writes a chunk only when primary allocation pressure evicts it.  The
    latter requires primary_backend="native" and exactly one native_ssd tier.
  - secondary_tiers: (optional) List of secondary tier configurations
    Each secondary tier config is a dict with:
      - type: (required) Type of secondary tier (e.g., "example", "fs",
        "p2p", "obj"), or the class name of an out-of-tree
        SecondaryTierManager paired with module_path.
      - module_path: (optional) Python import path to load 'type' from
        when it names an out-of-tree SecondaryTierManager not registered
        via SecondaryTierFactory.register_tier()
      - Additional tier-specific parameters are passed directly to the tier
        constructor. See each tier's documentation for supported parameters.

Example configuration:
{
    "cpu_bytes_to_use": 10737418240,  # 10 GB
    "block_size": 16,
    "eviction_policy": "lru",
    "secondary_tiers": [
        {
            "type": "example",
            "custom_param": 67
        }
    ]
}

Example out-of-tree tier configuration:
{
    "cpu_bytes_to_use": 10737418240,
    "secondary_tiers": [
        {
            "type": "MyCustomTier",
            "module_path": "my_package.my_module",
            "custom_param": "value"
        }
    ]
}
"""

import threading
from collections.abc import Mapping
from typing import Any

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    OffloadingCounterMetadata,
    OffloadingGaugeMetadata,
    OffloadingHistogramMetadata,
    OffloadingManager,
    OffloadingMetricMetadata,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    REGION_SEGMENTS,
    SharedOffloadRegion,
)
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker
from vllm.v1.kv_offload.tiering.base import (
    TIER_LABEL,
    ParentContext,
    SecondaryTierManager,
    TieringOffloadingMetrics,
)
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.manager import (
    DEFAULT_TIER_POLL_INTERVAL_S,
    CPUPrimaryTierOffloadingManager,
    PrefetchConfig,
    TieringOffloadingManager,
)

logger = init_logger(__name__)


class TieringOffloadingSpec(CPUOffloadingSpec):
    """Spec for multi-tier KV cache offloading.

    Creates a TieringOffloadingManager with:
    - Primary tier: CPU (LRU or ARC eviction policy)
    - Secondary tiers: Configurable via extra_config

    The CPU primary tier has direct GPU access and serves as the gateway for
    all GPU↔offload operations. Secondary tiers cannot directly access GPU
    memory and must transfer data through the primary tier.
    """

    BLOCK_SIZE_ALIGNMENT = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    SHARED_REGION_PER_RANK = False
    # create_worker certifies every layer for canonical offload.
    supports_canonical_layout = True

    @classmethod
    @override
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        metrics = super().build_metric_definitions(extra_config)
        metrics[TieringOffloadingMetrics.LOOKUP_SYNC_DELAY] = (
            OffloadingHistogramMetadata(
                documentation=(
                    "Histogram of blocking time spent in a per-chunk tier lookup "
                    "that resolved as a hit or miss, labeled by tier, in seconds. "
                    "DEPRECATED in v0.36.0, hidden in v0.37.0 and removed in "
                    "v0.38.0. Use vllm:kv_offload_tiering_lookup_sync_time_seconds "
                    "and vllm:kv_offload_tiering_lookup_keys_queried instead."
                ),
                labelnames=(TIER_LABEL,),
                buckets=(
                    0.00001,
                    0.00005,
                    0.0001,
                    0.0005,
                    0.001,
                    0.005,
                    0.01,
                    0.05,
                    0.1,
                    0.5,
                    1,
                ),
            )
        )
        metrics[TieringOffloadingMetrics.LOOKUP_SYNC_TIME] = OffloadingCounterMetadata(
            documentation=(
                "Total blocking time spent in tier lookup calls, whatever their "
                "result, in seconds, labeled by tier."
            ),
            labelnames=(TIER_LABEL,),
        )
        metrics[TieringOffloadingMetrics.LOOKUP_KEYS_QUERIED] = (
            OffloadingCounterMetadata(
                documentation=(
                    "Number of keys covered by the lookup calls timed in "
                    "vllm:kv_offload_tiering_lookup_sync_time_seconds, labeled "
                    "by tier."
                ),
                labelnames=(TIER_LABEL,),
            )
        )
        metrics[TieringOffloadingMetrics.LOOKUP_ASYNC_DELAY] = (
            OffloadingHistogramMetadata(
                documentation=(
                    "Histogram of wall-clock time from a per-chunk tier lookup "
                    "first returning retry until that same tier lookup resolves "
                    "as a hit or miss, labeled by tier, in seconds."
                ),
                labelnames=(TIER_LABEL,),
                buckets=(
                    0.0001,
                    0.0005,
                    0.001,
                    0.005,
                    0.01,
                    0.05,
                    0.1,
                    0.5,
                    1,
                    5,
                    10,
                ),
            )
        )
        metrics[TieringOffloadingMetrics.READ_BYTES] = OffloadingCounterMetadata(
            documentation=(
                "Actual bytes read from secondary tiers into the primary tier, "
                "labeled by tier. Includes chunks completed past a failed gap on "
                "a partial read; use "
                "vllm:kv_offload_tiering_read_reusable_bytes for the contiguous "
                "prefix a request can reload."
            ),
            labelnames=(TIER_LABEL,),
        )
        metrics[TieringOffloadingMetrics.READ_TIME] = OffloadingCounterMetadata(
            documentation=(
                "Actual time spent reading from secondary tiers into the primary "
                "tier, in seconds, labeled by tier (partial reads included). "
                "Tiers that do not report per-job transfer time have no series "
                "here. Use vllm:kv_offload_tiering_promotion_latency_seconds "
                "for tier-independent promotion timing."
            ),
            labelnames=(TIER_LABEL,),
        )
        metrics[TieringOffloadingMetrics.READ_REUSABLE_BYTES] = (
            OffloadingCounterMetadata(
                documentation=(
                    "Contiguous reusable prefix bytes of promotion jobs, i.e. the "
                    "keys the request can actually reload (successful_keys), "
                    "labeled by tier. On a partial read this is no larger than "
                    "the actual bytes read."
                ),
                labelnames=(TIER_LABEL,),
            )
        )
        metrics[TieringOffloadingMetrics.WRITE_BYTES] = OffloadingCounterMetadata(
            documentation=(
                "Actual bytes written from the primary tier to secondary tiers, "
                "labeled by tier. For a store this equals the newly published "
                "write bytes; replicas and in-flight duplicates add none, and "
                "bytes published before a later write failure are included."
            ),
            labelnames=(TIER_LABEL,),
        )
        metrics[TieringOffloadingMetrics.WRITE_TIME] = OffloadingCounterMetadata(
            documentation=(
                "Actual write I/O time from the primary tier to secondary tiers, "
                "in seconds, labeled by tier (partial writes included). Excludes "
                "time a deduplicated store waited for another job's publish "
                "(vllm:kv_offload_tiering_write_wait_time)."
            ),
            labelnames=(TIER_LABEL,),
        )
        metrics[TieringOffloadingMetrics.WRITE_WAIT_TIME] = OffloadingCounterMetadata(
            documentation=(
                "Total time, in seconds, that store jobs waited for another "
                "job's in-flight publish to settle (in-flight duplicates), "
                "labeled by tier. Separate from the actual write I/O time."
            ),
            labelnames=(TIER_LABEL,),
        )
        metrics[TieringOffloadingMetrics.PROMOTION_JOB_FAILURES] = (
            OffloadingCounterMetadata(
                documentation=(
                    "Number of failed secondary-tier promotion jobs, labeled by tier."
                ),
                labelnames=(TIER_LABEL,),
            )
        )
        metrics[TieringOffloadingMetrics.CASCADE_JOB_FAILURES] = (
            OffloadingCounterMetadata(
                documentation=(
                    "Number of failed secondary-tier cascade jobs, labeled by tier."
                ),
                labelnames=(TIER_LABEL,),
            )
        )
        metrics[TieringOffloadingMetrics.CHUNK_QUERIES] = OffloadingCounterMetadata(
            documentation=(
                "Number of chunk lookup queries sent to a tier, labeled by tier."
            ),
            labelnames=(TIER_LABEL,),
        )
        metrics[TieringOffloadingMetrics.CHUNK_HITS] = OffloadingCounterMetadata(
            documentation="Number of chunk lookup hits in a tier, labeled by tier.",
            labelnames=(TIER_LABEL,),
        )
        metrics[TieringOffloadingMetrics.PROMOTION_ALLOCATION_FAILURES] = (
            OffloadingCounterMetadata(
                documentation=(
                    "Number of promotion attempts that failed because the "
                    "primary tier could not allocate space."
                ),
            )
        )
        metrics[TieringOffloadingMetrics.PRIMARY_WRITE_USAGE_PERC] = (
            OffloadingGaugeMetadata(
                documentation=(
                    "Current fraction of primary-tier space used by writes from "
                    "secondary tiers, labeled by tier."
                ),
                labelnames=(TIER_LABEL,),
            )
        )
        metrics[TieringOffloadingMetrics.PRIMARY_READ_USAGE_PERC] = (
            OffloadingGaugeMetadata(
                documentation=(
                    "Current fraction of primary-tier space used by reads to "
                    "secondary tiers, labeled by tier."
                ),
                labelnames=(TIER_LABEL,),
            )
        )
        metrics[TieringOffloadingMetrics.ACTIVE_PROMOTION_JOBS] = (
            OffloadingGaugeMetadata(
                documentation=(
                    "Number of active secondary-tier promotion jobs, labeled by tier."
                ),
                labelnames=(TIER_LABEL,),
            )
        )
        metrics[TieringOffloadingMetrics.ACTIVE_CASCADE_JOBS] = OffloadingGaugeMetadata(
            documentation=(
                "Number of active secondary-tier cascade jobs, labeled by tier."
            ),
            labelnames=(TIER_LABEL,),
        )
        metrics[TieringOffloadingMetrics.DEFERRED_RELEASE_CHUNKS] = (
            OffloadingGaugeMetadata(
                documentation=(
                    "Number of primary-tier chunks of failed promotions whose release "
                    "to the free pool is deferred until the tier confirms its I/O can "
                    "no longer write to them, labeled by tier."
                ),
                labelnames=(TIER_LABEL,),
            )
        )
        metrics[TieringOffloadingMetrics.DEFERRED_RELEASE_HOLD] = (
            OffloadingHistogramMetadata(
                documentation=(
                    "Histogram of how long a failed promotion's primary-tier "
                    "chunks were held before their deferred release completed, "
                    "observed at release, labeled by tier, in seconds."
                ),
                labelnames=(TIER_LABEL,),
                buckets=(0.01, 0.05, 0.1, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120),
            )
        )
        metrics[TieringOffloadingMetrics.PROMOTION_LATENCY] = (
            OffloadingHistogramMetadata(
                documentation=(
                    "Histogram of per-job latency for secondary-tier promotion "
                    "attempts, measured from job creation until the tiering "
                    "manager observes completion so that tier queueing is "
                    "included, labeled by tier and result, in seconds. Includes "
                    "failed attempts."
                ),
                labelnames=(TIER_LABEL, "result"),
                buckets=(
                    0.005,
                    0.01,
                    0.025,
                    0.05,
                    0.1,
                    0.25,
                    0.5,
                    1,
                    2.5,
                    5,
                    10,
                    30,
                    60,
                ),
            )
        )

        if extra_config.get("ssd_write_policy", "eager") != "eager":
            metrics[TieringOffloadingMetrics.DEMOTION_SUBMITTED] = (
                OffloadingCounterMetadata(
                    documentation=(
                        "Number of primary-tier chunks handed to a secondary "
                        "tier as asynchronous demotion write jobs when primary "
                        "allocation pressure evicts them."
                    ),
                    labelnames=(TIER_LABEL,),
                )
            )
            metrics[TieringOffloadingMetrics.DEMOTION_COMPLETED] = (
                OffloadingCounterMetadata(
                    documentation=(
                        "Number of demoted chunks whose secondary-tier copy was "
                        "published after a successful write."
                    ),
                    labelnames=(TIER_LABEL,),
                )
            )
            metrics[TieringOffloadingMetrics.DEMOTION_FAILED] = (
                OffloadingCounterMetadata(
                    documentation=(
                        "Number of demoted chunks whose write failed or was "
                        "rejected; their primary slot was released after "
                        "consuming the completion."
                    ),
                    labelnames=(TIER_LABEL,),
                )
            )
            metrics[TieringOffloadingMetrics.DEMOTION_DROPPED] = (
                OffloadingCounterMetadata(
                    documentation=(
                        "Number of eviction victims released without a demotion "
                        "write because the secondary tier could not accept one "
                        "(read-only or back-pressure)."
                    ),
                    labelnames=(TIER_LABEL,),
                )
            )
            metrics[TieringOffloadingMetrics.DEMOTION_RECLAIMED] = (
                OffloadingCounterMetadata(
                    documentation=(
                        "Number of eviction victims reclaimed directly because "
                        "the secondary tier already published a readable copy."
                    ),
                    labelnames=(TIER_LABEL,),
                )
            )
            metrics[TieringOffloadingMetrics.DEMOTION_WRITE_BYTES] = (
                OffloadingCounterMetadata(
                    documentation=(
                        "Total bytes written by successful demotion jobs; a "
                        "write the tier deduplicated against an in-flight copy "
                        "contributes zero."
                    ),
                    labelnames=(TIER_LABEL,),
                )
            )
            metrics[TieringOffloadingMetrics.DEMOTION_RESERVED_SLOTS] = (
                OffloadingGaugeMetadata(
                    documentation=(
                        "Number of primary-tier slots currently retained for "
                        "in-flight demotions."
                    ),
                    labelnames=(TIER_LABEL,),
                )
            )

        metrics[TieringOffloadingMetrics.PREFETCH_PROBES] = OffloadingCounterMetadata(
            documentation=(
                "Number of queued-request SSD prefetch probes. Separate from "
                "lookup()/engine lookup counters."
            )
        )
        metrics[TieringOffloadingMetrics.PREFETCH_REQUESTS] = OffloadingCounterMetadata(
            documentation=(
                "Number of queued requests admitted for bounded SSD->DRAM "
                "prefetch (a request is admitted only when its whole contiguous "
                "prefix fits the request/chunk/byte/read-queue budgets)."
            )
        )
        metrics[TieringOffloadingMetrics.PREFETCH_CHUNKS] = OffloadingCounterMetadata(
            documentation="Chunks admitted for queued-request prefetch."
        )
        metrics[TieringOffloadingMetrics.PREFETCH_BYTES] = OffloadingCounterMetadata(
            documentation=(
                "Bytes admitted for queued-request prefetch (chunks x primary "
                "chunk size)."
            )
        )
        metrics[TieringOffloadingMetrics.PREFETCH_DEFERRED] = OffloadingCounterMetadata(
            documentation=(
                "Prefetch probes deferred because a budget was insufficient, "
                "the SSD prefix failed reload admission, or no contiguous "
                "prefix existed."
            )
        )
        metrics[TieringOffloadingMetrics.PREFETCH_CONSUMED_CHUNKS] = (
            OffloadingCounterMetadata(
                documentation=(
                    "Prefetched chunks actually adopted by a scheduled "
                    "request's committed plan."
                )
            )
        )
        metrics[TieringOffloadingMetrics.PREFETCH_UNUSED_CHUNKS] = (
            OffloadingCounterMetadata(
                documentation=(
                    "Prefetched chunks never consumed (request finished, "
                    "prefix shortened, or request cancelled)."
                )
            )
        )
        metrics[TieringOffloadingMetrics.PREFETCH_CANCELLED_CHUNKS] = (
            OffloadingCounterMetadata(
                documentation=(
                    "Prefetched chunks stopped by cancel_load (cancelled or "
                    "timed-out prefetch without another on-demand consumer)."
                )
            )
        )
        metrics[TieringOffloadingMetrics.PREFETCH_EVICTED_CHUNKS] = (
            OffloadingCounterMetadata(
                documentation=(
                    "Prefetched-and-ready chunks evicted from DRAM before any "
                    "request consumed them."
                )
            )
        )

        for tier_config, tier_cls in cls._get_secondary_tiers(extra_config):
            metrics.update(tier_cls.build_metric_definitions(tier_config))

        metrics[TieringOffloadingMetrics.BACKPRESSURE_STORE_LATENCY_EMA] = (
            OffloadingGaugeMetadata(
                documentation=(
                    "Exponential moving average of store latency "
                    "for back-pressure detection, in s/MiB."
                ),
                labelnames=(TIER_LABEL,),
            )
        )
        metrics[TieringOffloadingMetrics.BACKPRESSURE_STORES_DROPPED] = (
            OffloadingCounterMetadata(
                documentation=(
                    "Number of store operations dropped due to "
                    "back-pressure on a secondary tier."
                ),
                labelnames=(TIER_LABEL,),
            )
        )
        metrics[TieringOffloadingMetrics.BACKPRESSURE_BLOCKS_DROPPED] = (
            OffloadingCounterMetadata(
                documentation=(
                    "Number of blocks dropped due to back-pressure on a secondary tier."
                ),
                labelnames=(TIER_LABEL,),
            )
        )

        return metrics

    def __init__(self, config: OffloadingConfig):
        super().__init__(config)
        # Redeclare for mypy: parent sets this but `--follow-imports skip` hides it
        self._manager: OffloadingManager | None = None

        self.primary_backend = self.extra_config.get("primary_backend") or "python"
        if self.primary_backend not in ("python", "native"):
            raise ValueError(
                "primary_backend must be 'python' or 'native'; "
                f"got {self.primary_backend!r}"
            )
        if self.primary_backend == "native":
            from vllm.v1.kv_offload.native_dram.manager import (
                validate_native_primary_config,
            )

            validate_native_primary_config(self.extra_config)

        # Parse secondary tier configurations
        self.secondary_tier_configs = self.extra_config.get("secondary_tiers", [])
        if not isinstance(self.secondary_tier_configs, list):
            raise ValueError("secondary_tiers must be a list of tier configurations")

        self.ssd_write_policy: str = self.extra_config.get("ssd_write_policy", "eager")
        if self.ssd_write_policy not in ("eager", "on_eviction"):
            raise ValueError(
                "ssd_write_policy must be 'eager' or 'on_eviction'; "
                f"got {self.ssd_write_policy!r}"
            )
        if self.ssd_write_policy == "on_eviction":
            if self.primary_backend != "native":
                raise ValueError(
                    "ssd_write_policy='on_eviction' requires "
                    "primary_backend='native' (the C++ DRAM primary tier)"
                )
            if (
                len(self.secondary_tier_configs) != 1
                or not isinstance(self.secondary_tier_configs[0], dict)
                or self.secondary_tier_configs[0].get("type") != "native_ssd"
            ):
                raise ValueError(
                    "ssd_write_policy='on_eviction' supports exactly one "
                    "'native_ssd' secondary tier"
                )

        # Bounded queued-request SSD->DRAM prefetch (first version); disabled by
        # default. All budgets are all-or-nothing per candidate prefix.
        self.prefetch_config = PrefetchConfig(
            max_requests=int(self.extra_config.get("prefetch_max_requests", 0)),
            max_chunks=int(self.extra_config.get("prefetch_max_chunks", 0)),
            max_bytes=int(self.extra_config.get("prefetch_max_bytes", 0)),
            max_inflight_jobs=int(
                self.extra_config.get("prefetch_max_inflight_jobs", 0)
            ),
            reserve_free_chunks=int(
                self.extra_config.get("prefetch_reserve_free_chunks", 0)
            ),
            timeout_s=float(self.extra_config.get("prefetch_timeout_s", 0.0)),
        )
        self.prefetch_config.validate()

        if self.async_init:
            for _, tier_cls in self._get_secondary_tiers(self.extra_config):
                if not tier_cls.allows_deferred_primary:
                    logger.warning(
                        "%s requires synchronous primary memory setup; "
                        "disabling async_init",
                        tier_cls.__name__,
                    )
                    self.async_init = False
                    break

        # Pause between tier-poll rounds for tiers that need servicing
        # between engine steps. Zero or negative disables the thread, which
        # restores per-step servicing.
        self.tier_poll_interval_s = float(
            self.extra_config.get("tier_poll_interval_s", DEFAULT_TIER_POLL_INTERVAL_S)
        )

        # Backpressure config is merged field-by-field in priority order
        # (highest first):
        #   1. Per-tier ``backpressure`` dict in the tier config
        #   2. Top-level ``backpressure`` in kv_connector_extra_config
        # Merging per field (rather than per whole dict) means a partial
        # tier override still inherits missing fields from the top-level
        # default, so the resolved dict reaching the factory is complete.
        # Within each tier's resolved dict, tier-type-aware water marks
        # are filled in last so a bare ``"backpressure": {}`` picks up
        # sensible thresholds for the storage medium.
        bp_defaults = self.extra_config.get("backpressure")

        for tier_cfg in self.secondary_tier_configs:
            tier_override = tier_cfg.get("backpressure")
            # Overlay from lowest to highest precedence so higher-precedence
            # fields win while lower-precedence ones fill in the gaps.
            merged: dict[str, Any] = {}
            for source in (bp_defaults, tier_override):
                if source:
                    merged.update(source)
            # Only set a resolved dict when at least one source contributed
            # (or an explicit ``backpressure`` key was present, e.g. ``{}``),
            # so tiers without any backpressure config stay unconfigured.
            if merged or "backpressure" in tier_cfg:
                tier_cfg["backpressure"] = merged

        # Scheduler-side mmap (rank=None); kept for cleanup
        self._scheduler_mmap: SharedOffloadRegion | None = None

        # Set by create_worker when canonical_layout is enabled: True when
        # every layer's canonical bytes are parallelism-agnostic (portable),
        # False when some layers use the opaque fallback (exact-topology only)
        self.all_layers_portable: bool | None = None

        # engine_id is unique per DP replica (suffixed with _dp{rank} in both
        # the Ray and multiprocessing paths), so it names a per-replica offload
        # region.
        self._engine_id = config.engine_id

    @override
    def get_manager(self) -> OffloadingManager:
        """Get the TieringOffloadingManager.

        Creates a TieringOffloadingManager with:
        - Primary tier: CPU (LRU or ARC)
        - Secondary tiers: As configured in extra_config

        Returns:
            TieringOffloadingManager instance

        """
        if not self._manager:
            if int(self.extra_config.get("store_threshold", 0)) >= 2:
                raise ValueError(
                    "store_threshold is not supported for TieringOffloadingSpec"
                )

            scheduler_mmap: SharedOffloadRegion | None = None
            primary_tier: CPUPrimaryTierOffloadingManager | None = None
            secondary_tiers: list[SecondaryTierManager] = []
            try:
                # Create scheduler-side SharedOffloadRegion (rank=None) so the
                # primary tier can eagerly create a memoryview over _base.
                scheduler_mmap = SharedOffloadRegion(
                    engine_id=self._engine_id,
                    num_chunks=self.num_chunks,
                    rank=None,
                    kv_bytes_per_chunk=self.kv_bytes_per_chunk,
                    cpu_page_size=self.cpu_page_size_per_worker,
                    num_segments=REGION_SEGMENTS,
                    populate=False,
                )
                self._scheduler_mmap = scheduler_mmap

                # Create primary tier (CPU-based).  The default stays the
                # Python CPUOffloadingManager; "native" swaps in the C++-owned
                # slot pool while keeping the same SharedOffloadRegion.
                if self.primary_backend == "native":
                    from vllm.v1.kv_offload.native_dram.manager import (
                        NativeDramPrimaryTierManager,
                    )

                    native_primary = NativeDramPrimaryTierManager(
                        num_chunks=self.num_chunks,
                        mmap_region=scheduler_mmap,
                        **self._cpu_manager_kwargs(),
                    )
                    primary_tier = native_primary  # type: ignore[assignment]
                else:
                    primary_tier = CPUPrimaryTierOffloadingManager(
                        num_chunks=self.num_chunks,
                        mmap_region=scheduler_mmap,
                        **self._cpu_manager_kwargs(),
                    )

                # Create secondary tiers. The lock is shared by the tiers and
                # the tiering manager composed below.
                parent_ctx = ParentContext(
                    lock=threading.Lock(),
                    kv_view=primary_tier.get_kv_memoryview(),
                )
                for i, tier_config in enumerate(self.secondary_tier_configs):
                    tier = SecondaryTierFactory.create_secondary_tier(
                        tier_config, parent_ctx, self
                    )
                    secondary_tiers.append(tier)
                    logger.info(
                        "Created secondary tier #%d (%s)",
                        i,
                        tier.tier_type,
                    )

                # Create TieringOffloadingManager. GPU↔CPU transfers use the inherited
                # get_worker(). Secondary tier transfers are handled by the
                # secondary tier managers and need no additional workers here.
                tiering_manager = TieringOffloadingManager(
                    lock=parent_ctx.lock,
                    primary_tier=primary_tier,
                    secondary_tiers=secondary_tiers,
                    tier_poll_interval_s=self.tier_poll_interval_s,
                    ssd_write_policy=self.ssd_write_policy,
                    prefetch_config=self.prefetch_config,
                )
                self._manager = tiering_manager
            except Exception:
                for tier in reversed(secondary_tiers):
                    try:
                        tier.shutdown()
                    except Exception:
                        logger.exception(
                            "Failed to shut down secondary tier during "
                            "initialization cleanup"
                        )
                if primary_tier is not None:
                    try:
                        primary_tier.shutdown()
                    except Exception:
                        logger.exception(
                            "Failed to shut down primary tier during "
                            "initialization cleanup"
                        )
                elif scheduler_mmap is not None:
                    try:
                        scheduler_mmap.cleanup()
                    except Exception:
                        logger.exception(
                            "Failed to clean up scheduler mmap during "
                            "initialization cleanup"
                        )
                self._scheduler_mmap = None
                raise

            logger.info(
                "Created TieringOffloadingManager with primary tier "
                "(%s, %s chunks) and %s secondary tier(s)",
                self.eviction_policy,
                self.num_chunks,
                len(secondary_tiers),
            )
            if self.primary_backend == "native":
                logger.info("Primary tier backend: native C++ DRAM slot pool")
            logger.info("SSD write policy: %s", self.ssd_write_policy)
            if self.secondary_tier_configs and not (
                self.config.replicated_layout
                or (
                    self.config.canonical_layout
                    and self.config.parallel.is_parallelism_agnostic
                )
            ):
                logger.warning(
                    "Secondary-tier KV is only valid for engines with the same "
                    "parallel configuration; sharing it across TP sizes needs "
                    "canonical_layout=true in kv_connector_extra_config, "
                    "parallelism-agnostic KV cache layers, and no PP, DCP or PCP."
                )

        return self._manager

    @classmethod
    @override
    def config_info_keys(cls, extra_config: dict[str, Any]) -> tuple[str, ...]:
        """Return TIER_LABEL and the label names of all tiers, with no repeat."""
        # dict.fromkeys() keeps one copy of a name that two tier types share.
        keys = dict.fromkeys(super().config_info_keys(extra_config))
        keys[TIER_LABEL] = None
        if extra_config.get("ssd_write_policy", "eager") != "eager":
            keys["ssd_write_policy"] = None
            keys["ssd_demotion_slot_cap"] = None
        for tier_config, tier_cls in cls._get_secondary_tiers(extra_config):
            tier_keys = tier_cls.config_info_keys(tier_config)
            assert TIER_LABEL not in tier_keys, (
                f"{tier_cls.__name__} must not declare the reserved label "
                f"{TIER_LABEL!r}"
            )
            keys.update(dict.fromkeys(tier_keys))
        return tuple(keys)

    @classmethod
    def _get_secondary_tiers(
        cls, extra_config: Mapping[str, Any]
    ) -> list[tuple[dict[str, Any], type[SecondaryTierManager]]]:
        """Resolve every configured secondary tier to its manager class.

        Args:
            extra_config: kv_connector_extra_config of this instance.

        Returns:
            One (tier config, tier class) pair for each secondary tier, in
            configuration order. That order sets the tier index.

        Raises:
            ValueError: If secondary_tiers is not a list.

        """
        secondary_tier_configs = extra_config.get("secondary_tiers", [])
        if not isinstance(secondary_tier_configs, list):
            raise ValueError("secondary_tiers must be a list of tier configurations")

        tiers = []
        for tier_config in secondary_tier_configs:
            assert isinstance(tier_config, dict)
            tier_cls = SecondaryTierFactory.get_tier_class(tier_config)
            tiers.append((tier_config, tier_cls))
        return tiers

    @override
    def _uses_shared_region(self) -> bool:
        # Tiering always allocates on the shared region (every platform), so the
        # replicated-layout gate must not be narrowed by the CPU spec's
        # capabilities check.
        return True

    @override
    def _num_kv_copies(self) -> int:
        return super()._num_kv_copies() // self.config.canonical_kv_replicas

    @override
    def create_worker(self, kv_caches: CanonicalKVCaches) -> CPUOffloadingWorker:
        if self.secondary_tier_configs and self.config.parallel.world_size > 1:
            _reject_workers_across_nodes()
        runtime = get_device_runtime()
        worker_index = self.config.parallel.rank
        rank = (
            0
            if self.replicated_layout
            else worker_index // self.config.canonical_kv_replicas
        )
        prefault_shard = self._replicated_prefault_shard
        worker_mmap = SharedOffloadRegion(
            engine_id=self._engine_id,
            num_chunks=self.num_chunks,
            rank=rank,
            kv_bytes_per_chunk=self.kv_bytes_per_chunk,
            cpu_page_size=self.cpu_page_size_per_worker,
            num_segments=REGION_SEGMENTS,
            populate_shard=None if self.async_init else prefault_shard,
            populate=not self.async_init,
            registrar=runtime,
        )
        try:
            if self.config.canonical_layout:
                self._validate_canonical_refs(kv_caches)
            return CPUOffloadingWorker(
                kv_caches=kv_caches,
                blocks_per_chunk=self.blocks_per_chunk,
                num_cpu_chunks=self.num_chunks,
                mmap_region=worker_mmap,
                canonical_layout=self.config.canonical_layout,
                native_copy_plan=bool(self.extra_config.get("native_copy_plan", False)),
                defer_host_setup=self.async_init,
                prefault_shard=prefault_shard,
                pin_pace=self.async_init_pin_pace,
                runtime=runtime,
            )
        except Exception:
            worker_mmap.cleanup()
            raise

    def _validate_canonical_refs(self, kv_caches: CanonicalKVCaches) -> None:
        """Require a mapping on every ref and record layer portability.

        Fails loudly rather than persist direct-layout bytes under a
        canonical format identity."""
        all_refs = [
            ref for group_refs in kv_caches.group_data_refs for ref in group_refs
        ]
        if any(ref.mapping is None for ref in all_refs):
            raise RuntimeError(
                "canonical_layout was requested but the KV cache layout "
                "could not be certified for canonical offload (offload "
                "workers must be exactly the TP group, and packed / "
                "cross-layer KV layouts are not supported). Remove "
                "canonical_layout from kv_connector_extra_config."
            )
        self.all_layers_portable = all(
            ref.mapping is not None and ref.mapping.parallelism_agnostic
            for ref in all_refs
        )
        if self.config.parallel.is_parallelism_agnostic and not (
            self.all_layers_portable
        ):
            # The scheduler-side storage namespace was already collapsed on
            # the static portability claim; opaque per-topology bytes must
            # not land in it.
            raise RuntimeError(
                "canonical_layout could not certify every layer as "
                "parallelism-agnostic, but the storage namespace is shared "
                "across topologies. Remove canonical_layout from "
                "kv_connector_extra_config or disable parallel-agnostic "
                "secondary tiers."
            )
        logger.info(
            "Canonical KV layout enabled (all_layers_portable=%s)",
            self.all_layers_portable,
        )


def _reject_workers_across_nodes() -> None:
    """Reject secondary tiers on an engine whose workers span nodes.

    Secondary tiers run in the engine core and read only its node's CPU
    region, which lacks the slots of workers on other nodes (#54415). An
    engine's workers form a grid of TP, PP and PCP groups, so they share one
    node if every such group does. Collective over each group.
    """
    from vllm.distributed.parallel_state import (
        get_pcp_group,
        get_pp_group,
        get_tp_group,
        in_the_same_node_as,
    )

    # Every rank must join every collective before any of them raises.
    spans = [
        group.world_size > 1
        and not all(in_the_same_node_as(group.cpu_group, source_rank=0))
        for group in (get_tp_group(), get_pp_group(), get_pcp_group())
    ]
    if any(spans):
        raise NotImplementedError(
            "TieringOffloadingSpec secondary tiers are not supported on "
            "engines whose workers span several nodes."
        )
