# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native SSD secondary tier backed by the C++ KV cache engine.

Configuration (``secondary_tiers`` entry)::

    {
        "type": "native_ssd",
        "root_dir": "/mnt/nvme/kv_cache",
        "ssd_bytes_to_use": 8589934592,  # fixed slot-file quota
        "n_read_threads": 2,
        "n_write_threads": 2,
        "max_inflight_jobs": 64,
        "use_o_direct": null,  # null = probe and prefer O_DIRECT
        # Opt-in bounded intra-job parallel read (0 = legacy sequential path):
        "read_parallel_min_chunks": 0,  # e.g. 64 to enable
        "read_sub_batch_chunks": 32,
        "read_max_parallel_batches": 2,
        "read_max_inflight_chunks": 0,  # 0 = unlimited
        "read_max_inflight_bytes": 0,  # 0 = unlimited
        # Congestion cap: with this many readable load jobs outstanding, a
        # parallel job keeps only one active sub-batch (0 = off).
        "read_congestion_min_jobs": 0,
    }

The C++ engine (``vllm.fs_io_C.NativeKVEngine``) owns the slot file, key
index, byte quota, LRU order, reference counts and bounded read/write job
queues.  This adapter only translates ``OffloadKey``s and the tiering
manager's ``TransferJob``s, validates the Qwen3-0.6B layout, and reports
``JobResult``s / metrics.  Bytes stay in the exact order of the primary
(DRAM) chunk, so one GPU block is one contiguous SSD slot.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, ClassVar

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    ConfigInfoMapping,
    Locality,
    LookupResult,
    Medium,
    OffloadingCounterMetadata,
    OffloadingEvent,
    OffloadingGaugeMetadata,
    OffloadingMetricMetadata,
    OffloadKey,
    ReqContext,
)
from vllm.v1.kv_offload.nvtx_trace import mark
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    SecondaryTierManager,
    StoreOutcome,
    TransferJob,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

try:  # The extension is compiled into vllm.fs_io_C (same target as fs IO helpers).
    from vllm.fs_io_C import NativeKVEngine  # pyright: ignore[reportMissingImports]
except ImportError:  # pragma: no cover - exercised only on unbuilt checkouts
    NativeKVEngine = None  # type: ignore[assignment,misc]

logger = init_logger(__name__)

# Qwen3-0.6B: 28 layers, 16 Q heads, 8 KV heads, head_dim 128, BF16 KV, GQA
# where two Q heads share one KV head.  One tensor page per layer holds K and V
# for one block (2 * 8 * 128 * tokens * 2 bytes).
_QWEN3_0_6B_LAYERS = 28
_QWEN3_0_6B_KV_HEADS = 8
_QWEN3_0_6B_HEAD_DIM = 128
_BF16_BYTES = 2
_PAGE_ALIGNMENT = 4096
_DEFAULT_SSD_BYTES = 8 << 30
# FLASH_ATTN on the validated SM120 build uses LBHNC; LBNHC is the other
# Qwen3 GQA page layout the byte-count check covers (both have the same size).
_QWEN3_LAYOUTS = ("LBNHC", "LBHNC")
# Measured on the validated Qwen3-0.6B / RTX 5060 Ti / WSL2 setup with
# sequential SSD reads: reloading a 4K prefix was no faster than recomputing,
# while 5K was faster at both 1 and 4 req/s (170 ms vs 200 ms), and 6K-8K
# benefited more.  Validated Qwen3-0.6B configs therefore reload by default
# from 5K tokens onward; pass min_reload_tokens=0 to always reload on a hit.
_QWEN3_DEFAULT_MIN_RELOAD_TOKENS = 5120


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class NativeSsdMetrics:
    """Prometheus metric names emitted by the native SSD tier."""

    READ_BYTES = "vllm:kv_offload_native_ssd_read_bytes"
    WRITE_BYTES = "vllm:kv_offload_native_ssd_write_bytes"
    LOOKUP_HITS = "vllm:kv_offload_native_ssd_lookup_hits"
    LOOKUP_MISSES = "vllm:kv_offload_native_ssd_lookup_misses"
    EVICTIONS = "vllm:kv_offload_native_ssd_evictions"
    QUEUE_REJECTIONS = "vllm:kv_offload_native_ssd_queue_rejections"
    IO_ERRORS = "vllm:kv_offload_native_ssd_io_errors"
    SHORT_READS = "vllm:kv_offload_native_ssd_short_reads"
    SHORT_WRITES = "vllm:kv_offload_native_ssd_short_writes"
    CANCELLED_READ_JOBS = "vllm:kv_offload_native_ssd_cancelled_read_jobs"
    FAILED_JOBS = "vllm:kv_offload_native_ssd_failed_jobs"
    DUPLICATE_WRITES = "vllm:kv_offload_native_ssd_duplicate_writes"
    RELOAD_ALLOWED = "vllm:kv_offload_native_ssd_reload_decisions_allowed"
    RELOAD_REJECTED = "vllm:kv_offload_native_ssd_reload_decisions_rejected"
    RELOAD_REJECTED_CHUNKS = "vllm:kv_offload_native_ssd_reload_rejected_chunks"
    RESIDENT_BYTES = "vllm:kv_offload_native_ssd_resident_bytes"
    RESIDENT_SLOTS = "vllm:kv_offload_native_ssd_resident_slots"
    CAPACITY_BYTES = "vllm:kv_offload_native_ssd_capacity_bytes"
    INFLIGHT_READ_JOBS = "vllm:kv_offload_native_ssd_inflight_read_jobs"
    INFLIGHT_WRITE_JOBS = "vllm:kv_offload_native_ssd_inflight_write_jobs"


def _metric_definitions() -> dict[str, OffloadingMetricMetadata]:
    return {
        NativeSsdMetrics.READ_BYTES: OffloadingCounterMetadata(
            documentation=(
                "Total bytes read from the native SSD tier into the CPU primary tier."
            )
        ),
        NativeSsdMetrics.WRITE_BYTES: OffloadingCounterMetadata(
            documentation=(
                "Total bytes written from the CPU primary tier to the native SSD tier."
            )
        ),
        NativeSsdMetrics.LOOKUP_HITS: OffloadingCounterMetadata(
            documentation="Native SSD tier lookups that matched a ready slot."
        ),
        NativeSsdMetrics.LOOKUP_MISSES: OffloadingCounterMetadata(
            documentation="Native SSD tier lookups that missed."
        ),
        NativeSsdMetrics.EVICTIONS: OffloadingCounterMetadata(
            documentation=(
                "Native SSD slots evicted by the LRU policy to admit new writes."
            )
        ),
        NativeSsdMetrics.QUEUE_REJECTIONS: OffloadingCounterMetadata(
            documentation=(
                "Transfers rejected because the per-direction native job "
                "queue was full."
            )
        ),
        NativeSsdMetrics.IO_ERRORS: OffloadingCounterMetadata(
            documentation=(
                "Native SSD slot I/O calls that failed with a non-short-read/"
                "write error."
            )
        ),
        NativeSsdMetrics.SHORT_READS: OffloadingCounterMetadata(
            documentation=(
                "Native SSD slot reads that hit end-of-file (truncated slot file)."
            )
        ),
        NativeSsdMetrics.SHORT_WRITES: OffloadingCounterMetadata(
            documentation=(
                "Native SSD slot writes that returned a short write or ENOSPC/"
                "EFBIG/EDQUOT."
            )
        ),
        NativeSsdMetrics.CANCELLED_READ_JOBS: OffloadingCounterMetadata(
            documentation="Native SSD load jobs cancelled by request or timeout."
        ),
        NativeSsdMetrics.FAILED_JOBS: OffloadingCounterMetadata(
            documentation="Native SSD transfer jobs that failed."
        ),
        NativeSsdMetrics.DUPLICATE_WRITES: OffloadingCounterMetadata(
            documentation=(
                "Store keys skipped because the native SSD already held them."
            )
        ),
        NativeSsdMetrics.RELOAD_ALLOWED: OffloadingCounterMetadata(
            documentation=(
                "SSD prefix reload decisions that admitted a promotion after "
                "the configured threshold/congestion check."
            )
        ),
        NativeSsdMetrics.RELOAD_REJECTED: OffloadingCounterMetadata(
            documentation=(
                "SSD prefix reload decisions that fell back to recompute "
                "instead of promoting."
            )
        ),
        NativeSsdMetrics.RELOAD_REJECTED_CHUNKS: OffloadingCounterMetadata(
            documentation=(
                "Contiguous SSD chunks left to recompute by rejected reload decisions."
            )
        ),
        NativeSsdMetrics.RESIDENT_BYTES: OffloadingGaugeMetadata(
            documentation="Bytes held by published slots in the native SSD tier."
        ),
        NativeSsdMetrics.RESIDENT_SLOTS: OffloadingGaugeMetadata(
            documentation="Published slots in the native SSD tier."
        ),
        NativeSsdMetrics.CAPACITY_BYTES: OffloadingGaugeMetadata(
            documentation="Fixed byte quota of the native SSD tier."
        ),
        NativeSsdMetrics.INFLIGHT_READ_JOBS: OffloadingGaugeMetadata(
            documentation=(
                "Native SSD load jobs queued or executing (not yet reclaimed)."
            )
        ),
        NativeSsdMetrics.INFLIGHT_WRITE_JOBS: OffloadingGaugeMetadata(
            documentation=(
                "Native SSD store jobs queued or executing (not yet reclaimed)."
            )
        ),
    }


class NativeSsdTierManager(SecondaryTierManager):
    """Secondary tier that stores KV chunks in a preallocated C++ slot file."""

    allows_deferred_primary: ClassVar[bool] = True
    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(
        self,
        offloading_spec: OffloadingSpec,
        parent_ctx: ParentContext,
        tier_type: str,
        root_dir: str,
        ssd_bytes_to_use: int | None = None,
        num_slots: int | None = None,
        n_read_threads: int = 2,
        n_write_threads: int = 2,
        max_inflight_jobs: int = 64,
        read_parallel_min_chunks: int = 0,
        read_sub_batch_chunks: int = 32,
        read_max_parallel_batches: int = 2,
        read_max_inflight_chunks: int = 0,
        read_max_inflight_bytes: int = 0,
        read_congestion_min_jobs: int = 0,
        use_o_direct: bool | None = None,
        slot_file: str | None = None,
        attention_backend: str | None = None,
        min_reload_tokens: int | None = None,
        min_reload_chunks: int | None = None,
        max_reload_inflight_jobs: int | None = None,
        enable_kv_events: bool = False,
        locality: str | None = None,
        backpressure_detector: BackpressureDetector | None = None,
        access_mode: str = "readwrite",
    ) -> None:
        if NativeKVEngine is None:
            raise RuntimeError(
                "native_ssd requires the vllm.fs_io_C extension with "
                "NativeKVEngine; rebuild the extension (csrc/native_kv_cache*.cpp)."
            )
        super().__init__(
            offloading_spec,
            parent_ctx,
            tier_type,
            backpressure_detector,
            access_mode=access_mode,
        )
        if not self.access_mode.can_write:
            raise ValueError(
                "native_ssd preallocates and owns a local slot file, so "
                "access_mode must allow writes (use 'readwrite' or 'write')"
            )
        if not root_dir:
            raise ValueError("native_ssd requires a non-empty root_dir")
        self.root_dir = os.fspath(root_dir)
        self.locality = Locality(locality) if locality is not None else None
        self.attention_backend = attention_backend
        if (min_reload_tokens or 0) < 0 or (min_reload_chunks or 0) < 0:
            raise ValueError("min_reload_tokens/min_reload_chunks must be >= 0")
        if (max_reload_inflight_jobs or 0) < 0:
            raise ValueError("max_reload_inflight_jobs must be >= 0")

        self._block_size = self.block_size_bytes
        if self._block_size <= 0:
            raise ValueError(
                f"native_ssd needs a positive chunk stride, got {self._block_size}"
            )
        if read_parallel_min_chunks < 0:
            raise ValueError("read_parallel_min_chunks must be >= 0")
        if read_sub_batch_chunks < 1:
            raise ValueError("read_sub_batch_chunks must be >= 1")
        if read_max_parallel_batches < 1:
            raise ValueError("read_max_parallel_batches must be >= 1")
        if read_max_inflight_chunks < 0:
            raise ValueError("read_max_inflight_chunks must be >= 0")
        if read_max_inflight_bytes < 0:
            raise ValueError("read_max_inflight_bytes must be >= 0")
        if read_congestion_min_jobs < 0:
            raise ValueError("read_congestion_min_jobs must be >= 0")
        if (
            read_max_inflight_chunks > 0
            and read_max_inflight_chunks < read_sub_batch_chunks
        ):
            raise ValueError(
                "read_max_inflight_chunks must be 0 (unlimited) or >= "
                "read_sub_batch_chunks"
            )
        if (
            read_max_inflight_bytes > 0
            and read_max_inflight_bytes < read_sub_batch_chunks * self._block_size
        ):
            raise ValueError(
                "read_max_inflight_bytes must be 0 (unlimited) or >= "
                "read_sub_batch_chunks * slot_bytes"
            )
        self.read_parallel_min_chunks = int(read_parallel_min_chunks)
        self.read_sub_batch_chunks = int(read_sub_batch_chunks)
        self.read_max_parallel_batches = int(read_max_parallel_batches)
        self.read_max_inflight_chunks = int(read_max_inflight_chunks)
        self.read_max_inflight_bytes = int(read_max_inflight_bytes)
        self.read_congestion_min_jobs = int(read_congestion_min_jobs)

        # The C++ engine works on the raw DRAM staging rows.  Keep a flat byte
        # view of the primary memoryview and remember its address for the
        # lifetime of the engine.
        view = self._primary_kv_view
        if len(view.shape) < 1 or view.shape[0] <= 0:
            raise ValueError(
                f"primary KV view must be non-empty, got shape={view.shape}"
            )
        num_region_chunks = int(view.shape[0])
        flat = view.cast("B")
        if flat.nbytes != num_region_chunks * self._block_size:
            raise ValueError(
                "primary KV view is not a contiguous (num_chunks, chunk_bytes) "
                f"buffer: shape={view.shape}, nbytes={flat.nbytes}, "
                f"num_chunks={num_region_chunks}, "
                f"chunk_bytes={self._block_size}"
            )
        self._region_view = flat
        self._region_ptr = int(ctypes.addressof(ctypes.c_char.from_buffer(flat)))

        self.layout_info = self._validate_and_describe_layout()
        if min_reload_tokens is None and min_reload_chunks is None:
            min_reload_tokens = (
                _QWEN3_DEFAULT_MIN_RELOAD_TOKENS
                if self.layout_info.get("validated_qwen3_0_6b")
                else 0
            )
        self.min_reload_tokens = int(min_reload_tokens or 0)
        self.min_reload_chunks = int(min_reload_chunks or 0)
        self.max_inflight_jobs = int(max_inflight_jobs)
        self.max_reload_inflight_jobs = int(max_reload_inflight_jobs or 0)
        tokens_per_block = self.layout_info.get("tokens_per_block")
        if self.min_reload_tokens > 0:
            if not tokens_per_block:
                raise ValueError(
                    "min_reload_tokens needs a known tokens_per_block in the "
                    "offloading config; use min_reload_chunks instead"
                )
            self.min_reload_chunks = max(
                self.min_reload_chunks,
                (self.min_reload_tokens + int(tokens_per_block) - 1)
                // int(tokens_per_block),
            )
        self._resolve_capacity(ssd_bytes_to_use, num_slots)

        os.makedirs(self.root_dir, exist_ok=True)
        if slot_file is None:
            slot_file = os.path.join(self.root_dir, "native_ssd.slots")
        elif not os.path.isabs(slot_file):
            slot_file = os.path.join(self.root_dir, slot_file)
        self.slot_file = slot_file

        self.events: list[OffloadingEvent] | None = None
        if enable_kv_events:
            if getattr(
                getattr(offloading_spec, "kv_events_config", None),
                "enable_kv_cache_events",
                False,
            ):
                self.events = []
            else:
                logger.warning(
                    "enable_kv_events is set on secondary tier '%s' but KV "
                    "cache events are disabled globally; the tier will not "
                    "emit events.",
                    tier_type,
                )

        self._store_jobs: dict[int, TransferJob] = {}
        self._rejected_results: list[JobResult] = []
        self._job_errors: dict[int, BaseException] = {}
        self._last_stats: dict[str, Any] = {}
        self._reload_decisions: dict[str, dict[str, Any]] = {}
        self._reload_allowed = 0
        self._reload_rejected = 0
        self._reload_rejected_chunks = 0
        self._last_reload_counts = (0, 0, 0)
        self._shutdown = False

        o_direct_arg = -1 if use_o_direct is None else (1 if use_o_direct else 0)
        self._engine = NativeKVEngine(
            self.slot_file,
            self.num_slots,
            self._block_size,
            self._region_ptr,
            num_region_chunks,
            self._block_size,
            int(n_read_threads),
            int(n_write_threads),
            self.max_inflight_jobs,
            o_direct_arg,
            _PAGE_ALIGNMENT,
            read_parallel_min_chunks=self.read_parallel_min_chunks,
            read_sub_batch_chunks=self.read_sub_batch_chunks,
            read_max_parallel_batches=self.read_max_parallel_batches,
            read_max_inflight_chunks=self.read_max_inflight_chunks,
            read_max_inflight_bytes=self.read_max_inflight_bytes,
            read_congestion_min_jobs=self.read_congestion_min_jobs,
        )
        engine_stats = self._engine.stats()
        self.io_mode: str = "o_direct" if engine_stats["use_o_direct"] else "buffered"
        self._last_stats = engine_stats
        self.layout_info.update(
            {
                "num_slots": self.num_slots,
                "slot_bytes": self._block_size,
                "slot_stride": engine_stats["slot_stride"],
                "capacity_bytes": engine_stats["capacity_bytes"],
                "file_size_bytes": engine_stats["file_size_bytes"],
                "io_mode": self.io_mode,
                "o_direct_requested": o_direct_arg,
                "o_direct_supported": engine_stats["o_direct_supported"],
                "preallocated": engine_stats["preallocated"],
                "read_threads": int(n_read_threads),
                "write_threads": int(n_write_threads),
                "max_inflight_jobs": self.max_inflight_jobs,
                "read_parallel_min_chunks": self.read_parallel_min_chunks,
                "read_sub_batch_chunks": self.read_sub_batch_chunks,
                "read_max_parallel_batches": self.read_max_parallel_batches,
                "read_max_inflight_chunks": self.read_max_inflight_chunks,
                "read_max_inflight_bytes": self.read_max_inflight_bytes,
                "read_congestion_min_jobs": self.read_congestion_min_jobs,
                "attention_backend": attention_backend,
                "slot_file": self.slot_file,
                "min_reload_tokens": self.min_reload_tokens,
                "min_reload_chunks": self.min_reload_chunks,
                "max_reload_inflight_jobs": self.max_reload_inflight_jobs,
            }
        )
        self._write_layout_record()
        logger.info(
            "native_ssd tier ready: model=%s layout=%s tokens_per_block=%s "
            "bytes_per_chunk=%s slots=%s capacity=%.2f GiB io_mode=%s "
            "threads=%s/%s max_inflight=%s read_parallel=min:%s/sub:%s/max:%s "
            "budgets:%s/%s file=%s",
            self.layout_info.get("model"),
            self.layout_info.get("kv_cache_layout"),
            self.layout_info.get("tokens_per_block"),
            self._block_size,
            self.num_slots,
            self.num_slots * self._block_size / (1 << 30),
            self.io_mode,
            n_read_threads,
            n_write_threads,
            max_inflight_jobs,
            self.read_parallel_min_chunks,
            self.read_sub_batch_chunks,
            self.read_max_parallel_batches,
            self.read_max_inflight_chunks,
            self.read_max_inflight_bytes,
            self.slot_file,
        )

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _validate_and_describe_layout(self) -> dict[str, Any]:
        """Validate the adapter-side KV layout before handing bytes to C++.

        The C++ engine only receives byte spans and slot descriptors; shape
        knowledge (Qwen3-0.6B GQA, 28 layers, BF16, 64-token blocks) lives here.
        """
        spec = self._offloading_spec
        config = getattr(spec, "config", None)
        info: dict[str, Any] = {
            "bytes_per_chunk": int(self._block_size),
            "blocks_per_chunk": 1,
        }
        if config is None:
            return info

        model = getattr(config, "model", None)
        cache = getattr(config, "cache", None)
        parallel = getattr(config, "parallel", None)
        groups = tuple(getattr(config, "groups", ()) or ())
        model_name = str(getattr(model, "name", ""))
        dtype = str(getattr(model, "dtype", ""))
        layout = getattr(config, "kv_cache_layout", None)
        tokens_per_block = int(groups[0].tokens_per_block) if groups else None
        info.update(
            {
                "model": model_name,
                "dtype": dtype,
                "model_max_model_len": int(getattr(model, "max_model_len", 0) or 0),
                "kv_cache_layout": str(layout) if layout is not None else None,
                "tokens_per_block": tokens_per_block,
                "blocks_per_chunk": int(getattr(cache, "blocks_per_chunk", 1)),
                "world_size": int(getattr(parallel, "world_size", 1)),
                "tp_size": int(getattr(parallel, "tp_size", 1)),
                "canonical_layout": bool(getattr(config, "canonical_layout", False)),
                "num_kv_groups": len(groups),
                "num_layers": sum(len(g.layer_names) for g in groups),
            }
        )

        blocks_per_chunk = info["blocks_per_chunk"]
        if blocks_per_chunk != 1:
            raise ValueError(
                "native_ssd currently maps exactly one GPU block to one offload "
                f"chunk; got blocks_per_chunk={blocks_per_chunk}"
            )
        if info["world_size"] != 1:
            raise ValueError(
                "native_ssd v1 supports a single worker (TP=1, PP=1): got "
                f"world_size={info['world_size']}"
            )
        if info["canonical_layout"]:
            raise ValueError(
                "native_ssd stores the worker's direct LBNHC pages; "
                "canonical_layout is not supported yet"
            )
        spec_chunk_bytes = getattr(spec, "kv_bytes_per_chunk", None)
        if isinstance(spec_chunk_bytes, int) and spec_chunk_bytes != self._block_size:
            raise ValueError(
                "primary view chunk stride does not match the offloading spec: "
                f"view={self._block_size}, spec={spec_chunk_bytes}"
            )

        normalized_name = model_name.rsplit("/", 1)[-1].lower()
        is_qwen3_0_6b = "qwen3-0.6b" in normalized_name
        if is_qwen3_0_6b:
            if "bfloat16" not in dtype.lower() and dtype.lower() not in ("bf16",):
                raise ValueError(
                    f"native_ssd validates Qwen3-0.6B with BF16 KV; got dtype={dtype}"
                )
            if layout is not None and str(layout) not in _QWEN3_LAYOUTS:
                raise ValueError(
                    "native_ssd validates the Qwen3-0.6B LBNHC/LBHNC KV cache "
                    f"layout; got {layout}"
                )
            if info["num_kv_groups"] != 1 or info["num_layers"] != _QWEN3_0_6B_LAYERS:
                raise ValueError(
                    "native_ssd validates Qwen3-0.6B as 28 attention layers in "
                    f"one KV group; got groups={info['num_kv_groups']}, "
                    f"layers={info['num_layers']}"
                )
            layer_bytes = (
                2  # K and V
                * _QWEN3_0_6B_KV_HEADS
                * _QWEN3_0_6B_HEAD_DIM
                * _BF16_BYTES
                * tokens_per_block
            )
            expected = layer_bytes * _QWEN3_0_6B_LAYERS
            expected_aligned = _align_up(expected, _PAGE_ALIGNMENT)
            if self._block_size != expected_aligned:
                raise ValueError(
                    "Qwen3-0.6B layout mismatch: expected "
                    f"{expected_aligned} bytes per {tokens_per_block}-token block "
                    f"(28 layers x 2 x 8 KV heads x 128 x 2B), got "
                    f"{self._block_size}"
                )
            info.update(
                {
                    "validated_qwen3_0_6b": True,
                    "layer_page_bytes": layer_bytes,
                    "kv_bytes_per_token": layer_bytes // tokens_per_block,
                }
            )
        else:
            info["validated_qwen3_0_6b"] = False
            logger.warning(
                "native_ssd layout validation is certified only for "
                "Qwen3-0.6B BF16 LBNHC; proceeding with structural checks for "
                "model %r (bytes_per_chunk=%s)",
                model_name,
                self._block_size,
            )
        return info

    def _resolve_capacity(
        self, ssd_bytes_to_use: int | None, num_slots: int | None
    ) -> None:
        if num_slots is None and ssd_bytes_to_use is None:
            ssd_bytes_to_use = _DEFAULT_SSD_BYTES
        if num_slots is not None:
            num_slots = int(num_slots)
            if num_slots <= 0:
                raise ValueError(f"num_slots must be positive, got {num_slots}")
            if (
                ssd_bytes_to_use is not None
                and int(ssd_bytes_to_use) // self._block_size != num_slots
            ):
                raise ValueError(
                    "num_slots and ssd_bytes_to_use disagree: "
                    f"{num_slots} slots x {self._block_size} bytes != "
                    f"{ssd_bytes_to_use} bytes"
                )
            self.num_slots = num_slots
        else:
            assert ssd_bytes_to_use is not None
            quota = int(ssd_bytes_to_use)
            if quota <= 0:
                raise ValueError(
                    f"ssd_bytes_to_use must be positive, got {ssd_bytes_to_use}"
                )
            self.num_slots = quota // self._block_size
            if self.num_slots <= 0:
                raise ValueError(
                    f"ssd_bytes_to_use={quota} is smaller than one "
                    f"{self._block_size}-byte slot"
                )
            if quota % self._block_size:
                logger.warning(
                    "ssd_bytes_to_use=%d is not a multiple of the %d-byte chunk; "
                    "rounding down to %d bytes (%d slots)",
                    quota,
                    self._block_size,
                    self.num_slots * self._block_size,
                    self.num_slots,
                )

    def _write_layout_record(self) -> None:
        """Persist the startup layout snapshot next to the slot file."""
        record = dict(self.layout_info)
        record["engine_id"] = str(
            getattr(getattr(self._offloading_spec, "config", None), "engine_id", "")
        )
        record["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        path = os.path.join(self.root_dir, "native_ssd_config.json")
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2, sort_keys=True)
        except OSError as exc:  # pragma: no cover - diagnostics only
            logger.warning("Could not write native_ssd layout record %s: %s", path, exc)

    # ------------------------------------------------------------------
    # SecondaryTierManager API
    # ------------------------------------------------------------------

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if self._reload_policy_enabled():
            decision = self._reload_decisions.get(req_context.req_id)
            if decision is None:
                decision = self._decide_reload(key, req_context)
                self._reload_decisions[req_context.req_id] = decision
            if not decision["allow"]:
                return LookupResult.MISS
        return LookupResult.HIT if self._engine.lookup(key) else LookupResult.MISS

    @override
    def probe_published(self, keys: Iterable[OffloadKey]) -> list[bool]:
        """Whether each key has a published (READY) copy in the slot index.

        Deliberately bypasses the reload policy and the engine's lookup
        counters: this is a policy probe for demotion deduplication, not a
        scheduler lookup.
        """
        return [bool(hit) for hit in self._engine.probe_many(list(keys))]

    def probe_prefetch_run(
        self, keys: Iterable[OffloadKey], req_context: ReqContext
    ) -> tuple[int, str]:
        """Contiguous READY SSD prefix eligible for queued-request prefetch.

        Uses ``probe_many`` (no engine lookup counters) and applies the same
        reload admission policy as ``lookup`` (threshold and read-queue
        congestion) without caching a reload decision for the request. A
        scheduled lookup later re-evaluates its own policy as usual.
        """
        key_list = list(keys)
        hits = self._engine.probe_many(key_list)
        run = 0
        for hit in hits:
            if not hit:
                break
            run += 1
        if run == 0:
            return 0, "no_ssd_prefix"
        if self.min_reload_chunks and run < self.min_reload_chunks:
            return 0, "prefix_below_threshold"
        capacity = self.read_queue_capacity()
        if capacity > 0:
            busy = int(self._engine.stats()["inflight_read_jobs"])
            if busy >= capacity:
                return 0, "read_queue_congested"
        return run, "allowed"

    def cancel_load(self, job_id: int) -> bool:
        """Cancel an unfinished native load; its partial result is reported.

        Returns True when the load was still active and is now being cancelled
        (the engine stops between items / after running sub-batches and emits
        its single FinishedJob with the readable prefix).
        """
        return bool(self._engine.cancel_load(job_id))

    def _reload_policy_enabled(self) -> bool:
        return self.min_reload_chunks > 0 or self.max_reload_inflight_jobs > 0

    def read_queue_capacity(self) -> int:
        """Effective cap on outstanding native read jobs (0 = unlimited).

        The C++ engine enforces the hard ``max_inflight_jobs`` limit itself;
        the explicit reload cap is layered on top for read admission. The
        tighter positive limit is the effective capacity.
        """
        caps = [
            cap
            for cap in (self.max_inflight_jobs, self.max_reload_inflight_jobs)
            if cap > 0
        ]
        return min(caps) if caps else 0

    def _decide_reload(
        self, key: OffloadKey, req_context: ReqContext
    ) -> dict[str, Any]:
        """Decide once per request whether its contiguous SSD prefix is promoted.

        The scheduler walks prefix keys in order and stops at the first MISS;
        GPU and primary-tier hits are resolved before this tier's lookup is
        reached.  When the first SSD lookup for a request arrives, inspect the
        request's full ordered key list to measure the contiguous run that is
        available in SSD and only then admit the promotion.  A run shorter than
        the configured threshold (or a congested read queue) is reported as
        MISS so the scheduler recomputes instead of waiting on I/O.
        """
        run_chunks = 0
        keys: list[OffloadKey] = []
        try:
            if req_context.get_offload_key_position(key) is not None:
                keys = list(req_context.get_prefix_keys(None))
        except Exception:  # pragma: no cover - custom ReqContext without ordering
            keys = []

        if keys and key in keys:
            start = keys.index(key)
            tail = keys[start:]
            # probe_many keeps this lookahead out of the lookup counters: it is
            # a policy probe, not a scheduler lookup.
            hits = self._engine.probe_many(tail)
            for hit in hits:
                if not hit:
                    break
                run_chunks += 1
        elif keys:
            # The current key is past the enumerated prefix; fall back to a
            # single-key probe so the decision still reflects availability.
            run_chunks = 1 if self._engine.lookup(key) else 0
            keys = [key]
        else:
            # No ordering metadata on this context: keep the historical
            # always-reload-on-hit behaviour rather than guessing a length.
            return {"allow": True, "run_chunks": None, "reason": "no_key_order"}

        allow = run_chunks > 0
        reason = "allowed"
        if allow and run_chunks < self.min_reload_chunks:
            allow = False
            reason = "prefix_below_threshold"
        if allow and self.max_reload_inflight_jobs > 0:
            stats = self._engine.stats()
            # inflight covers every accepted-but-unreclaimed read job (queued,
            # executing, or finished-and-not-yet-polled).
            busy = int(stats["inflight_read_jobs"])
            if busy >= self.max_reload_inflight_jobs:
                allow = False
                reason = "read_queue_congested"
        if allow:
            self._reload_allowed += 1
        else:
            self._reload_rejected += 1
            self._reload_rejected_chunks += run_chunks
        tokens_per_block = self.layout_info.get("tokens_per_block")
        decision = {
            "allow": allow,
            "run_chunks": run_chunks,
            "run_tokens": (
                run_chunks * int(tokens_per_block) if tokens_per_block else None
            ),
            "threshold_chunks": self.min_reload_chunks,
            "reason": reason,
            "req_id": req_context.req_id,
        }
        logger.debug(
            "native_ssd reload decision for %s: %s", req_context.req_id, decision
        )
        return decision

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        self._reload_decisions.pop(req_context.req_id, None)

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        keys = list(job_metadata.keys)
        chunk_ids = [int(cid) for cid in job_metadata.chunk_ids]
        self._store_jobs[job_id] = job_metadata
        if not self._engine.submit_store(job_id, keys, chunk_ids):
            self._store_jobs.pop(job_id, None)
            self._rejected_results.append(
                JobResult(
                    job_id=job_id,
                    success=False,
                    transfer_bytes=0,
                    finished_at=time.monotonic(),
                    store_outcomes=(StoreOutcome.FAILED,) * len(keys),
                )
            )

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        try:
            # submit_load() runs on the scheduler thread with the manager lock
            # held, so materialization is safe here; the C++ engine did the
            # blocking I/O off-thread afterwards.
            materialized = job_metadata.materialize()
        except BaseException as exc:
            self._job_errors[job_id] = exc
            return
        if not materialized:
            # Primary allocation failed: complete without transferring so the
            # manager marks the promotion as failed and recomputes.
            self._rejected_results.append(
                JobResult(
                    job_id=job_id,
                    success=True,
                    transfer_bytes=0,
                    finished_at=time.monotonic(),
                )
            )
            return
        keys = list(job_metadata.keys)
        chunk_ids = [int(cid) for cid in job_metadata.chunk_ids]
        mark(
            f"kv:ssd_load_submit job={job_id} "
            f"req={job_metadata.req_context.req_id} keys={len(keys)}"
        )
        if not self._engine.submit_load(job_id, keys, chunk_ids):
            self._rejected_results.append(
                JobResult(
                    job_id=job_id,
                    success=False,
                    transfer_bytes=0,
                    finished_at=time.monotonic(),
                )
            )

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        if self._job_errors:
            raise next(iter(self._job_errors.values()))
        results: list[JobResult] = []
        if self._rejected_results:
            results.extend(self._rejected_results)
            self._rejected_results.clear()
        for finished in self._engine.poll_finished():
            job_id = finished["job_id"]
            success = bool(finished["success"])
            transfer_time = finished["transfer_time"]
            transfer_bytes = finished["transfer_bytes"]
            wait_time = finished["wait_time"]
            finished_at = finished["finished_at"]
            if finished["is_load"]:
                mark(
                    f"kv:ssd_load_done job={job_id} success={success} "
                    f"bytes={transfer_bytes}"
                )
                if success:
                    results.append(
                        JobResult(
                            job_id=job_id,
                            success=True,
                            transfer_time=transfer_time,
                            transfer_bytes=transfer_bytes,
                            wait_time=wait_time,
                            finished_at=finished_at,
                        )
                    )
                else:
                    successful = finished["successful_keys"]
                    results.append(
                        JobResult(
                            job_id=job_id,
                            success=False,
                            successful_keys=(tuple(successful) if successful else None),
                            transfer_time=transfer_time,
                            transfer_bytes=transfer_bytes,
                            wait_time=wait_time,
                            finished_at=finished_at,
                        )
                    )
                continue

            store_job = self._store_jobs.pop(job_id, None)
            outcomes = tuple(StoreOutcome(code) for code in finished["store_outcomes"])
            if store_job is not None and len(outcomes) != len(store_job.keys):
                raise ValueError(
                    f"native_ssd job {job_id}: engine reported {len(outcomes)} "
                    f"store outcomes for {len(store_job.keys)} keys"
                )
            if self.events is not None:
                if store_job is not None and store_job.keys:
                    keys = list(store_job.keys)
                    # A stored event only covers keys this job newly published;
                    # replicas and in-flight duplicates were (or are being)
                    # announced by the job that wrote the bytes.
                    published = [
                        key
                        for key, outcome in zip(keys, outcomes, strict=True)
                        if outcome is StoreOutcome.PUBLISHED
                    ]
                    if published:
                        self.events.append(
                            OffloadingEvent(
                                keys=published,
                                medium=self.medium,
                                removed=False,
                                locality=self.locality,
                                req_id=store_job.req_context.req_id,
                                positions=[
                                    store_job.req_context.get_offload_key_position(k)
                                    for k in published
                                ],
                            )
                        )
                evicted = finished["evicted_keys"]
                if evicted:
                    self.events.append(
                        OffloadingEvent(
                            keys=list(evicted),
                            medium=self.medium,
                            removed=True,
                            locality=self.locality,
                        )
                    )
            results.append(
                JobResult(
                    job_id=job_id,
                    success=success,
                    transfer_time=transfer_time,
                    transfer_bytes=transfer_bytes,
                    wait_time=wait_time,
                    finished_at=finished_at,
                    store_outcomes=outcomes,
                )
            )
        return results

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    @override
    def drain_jobs(self) -> None:
        """Block until the C++ engine has no queued or executing job."""
        self._engine.drain()

    @override
    def invalidate_persistent_cache(self) -> None:
        """Drop the durable slot index and reload decisions after a weight update.

        The manager has drained every job and consumed its completion before
        calling this, so clear_index() sees no pending I/O and no late
        completion can republish a key. The preallocated slot file is kept:
        only the index is dropped, so old bytes become unreachable and their
        slots are reused by later stores.
        """
        self._engine.clear_index()
        self._reload_decisions.clear()
        self._store_jobs.clear()
        self._rejected_results.clear()
        self._job_errors.clear()
        if self.events is not None:
            self.events.clear()

    @override
    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        try:
            self._engine.drain()
        finally:
            self._engine.shutdown()
        # Drop this tier's own cast view of the primary mapping so the primary
        # SharedOffloadRegion can close its mmap once every view is released.
        # (The base-class ``_primary_kv_view`` is caller-owned and is released
        # by the primary tier itself; releasing it here would invalidate a
        # standalone caller's memoryview.)  Releasing an already-released
        # memoryview is a no-op.
        with contextlib.suppress(Exception):
            self._region_view.release()
        self._store_jobs.clear()
        self._job_errors.clear()

    @override
    def get_stats(self) -> OffloadingConnectorStats | None:
        stats = OffloadingConnectorStats()
        current = self._engine.stats()
        previous = self._last_stats
        self._last_stats = current

        def delta(name: str) -> int:
            return max(int(current.get(name, 0)) - int(previous.get(name, 0)), 0)

        stats.increase_counter(NativeSsdMetrics.READ_BYTES, delta("load_bytes"))
        stats.increase_counter(NativeSsdMetrics.WRITE_BYTES, delta("store_bytes"))
        stats.increase_counter(NativeSsdMetrics.LOOKUP_HITS, delta("hits"))
        stats.increase_counter(NativeSsdMetrics.LOOKUP_MISSES, delta("misses"))
        stats.increase_counter(NativeSsdMetrics.EVICTIONS, delta("evictions"))
        stats.increase_counter(
            NativeSsdMetrics.QUEUE_REJECTIONS, delta("queue_rejections")
        )
        stats.increase_counter(NativeSsdMetrics.IO_ERRORS, delta("io_errors"))
        stats.increase_counter(NativeSsdMetrics.SHORT_READS, delta("short_reads"))
        stats.increase_counter(NativeSsdMetrics.SHORT_WRITES, delta("short_writes"))
        stats.increase_counter(
            NativeSsdMetrics.CANCELLED_READ_JOBS, delta("cancelled_read_jobs")
        )
        stats.increase_counter(NativeSsdMetrics.FAILED_JOBS, delta("failed_jobs"))
        stats.increase_counter(
            NativeSsdMetrics.DUPLICATE_WRITES, delta("duplicate_writes")
        )
        last_allowed, last_rejected, last_chunks = self._last_reload_counts
        self._last_reload_counts = (
            self._reload_allowed,
            self._reload_rejected,
            self._reload_rejected_chunks,
        )
        stats.increase_counter(
            NativeSsdMetrics.RELOAD_ALLOWED,
            self._reload_allowed - last_allowed,
        )
        stats.increase_counter(
            NativeSsdMetrics.RELOAD_REJECTED,
            self._reload_rejected - last_rejected,
        )
        stats.increase_counter(
            NativeSsdMetrics.RELOAD_REJECTED_CHUNKS,
            self._reload_rejected_chunks - last_chunks,
        )
        stats.set_gauge(NativeSsdMetrics.RESIDENT_BYTES, current["resident_bytes"])
        stats.set_gauge(NativeSsdMetrics.RESIDENT_SLOTS, current["ready_slots"])
        stats.set_gauge(NativeSsdMetrics.CAPACITY_BYTES, current["capacity_bytes"])
        stats.set_gauge(
            NativeSsdMetrics.INFLIGHT_READ_JOBS,
            current["inflight_read_jobs"],
        )
        stats.set_gauge(
            NativeSsdMetrics.INFLIGHT_WRITE_JOBS,
            current["inflight_write_jobs"],
        )
        return stats

    # ------------------------------------------------------------------
    # Static config facts / metric definitions
    # ------------------------------------------------------------------

    @classmethod
    @override
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        return _metric_definitions()

    @classmethod
    @override
    def config_info_keys(cls, tier_config: dict[str, Any]) -> tuple[str, ...]:
        return (
            "native_ssd_io_mode",
            "native_ssd_num_slots",
            "native_ssd_slot_bytes",
            "native_ssd_blocks_per_chunk",
            "native_ssd_model",
            "native_ssd_kv_layout",
            "native_ssd_attention_backend",
            "native_ssd_min_reload_tokens",
            "native_ssd_min_reload_chunks",
            "native_ssd_max_reload_inflight_jobs",
            "native_ssd_read_parallel_min_chunks",
            "native_ssd_read_sub_batch_chunks",
            "native_ssd_read_max_parallel_batches",
            "native_ssd_read_max_inflight_chunks",
            "native_ssd_read_max_inflight_bytes",
            "native_ssd_read_congestion_min_jobs",
        )

    @override
    def config_info(self) -> ConfigInfoMapping:
        return {
            "native_ssd_io_mode": self.io_mode,
            "native_ssd_num_slots": str(self.num_slots),
            "native_ssd_slot_bytes": str(self._block_size),
            "native_ssd_blocks_per_chunk": "1",
            "native_ssd_model": str(self.layout_info.get("model", "")),
            "native_ssd_kv_layout": str(self.layout_info.get("kv_cache_layout") or ""),
            "native_ssd_attention_backend": str(self.attention_backend or ""),
            "native_ssd_min_reload_tokens": str(self.min_reload_tokens),
            "native_ssd_min_reload_chunks": str(self.min_reload_chunks),
            "native_ssd_max_reload_inflight_jobs": str(self.max_reload_inflight_jobs),
            "native_ssd_read_parallel_min_chunks": str(self.read_parallel_min_chunks),
            "native_ssd_read_sub_batch_chunks": str(self.read_sub_batch_chunks),
            "native_ssd_read_max_parallel_batches": str(self.read_max_parallel_batches),
            "native_ssd_read_max_inflight_chunks": str(self.read_max_inflight_chunks),
            "native_ssd_read_max_inflight_bytes": str(self.read_max_inflight_bytes),
            "native_ssd_read_congestion_min_jobs": str(self.read_congestion_min_jobs),
        }

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def engine(self):
        """The underlying C++ engine (tests and diagnostics)."""
        return self._engine
