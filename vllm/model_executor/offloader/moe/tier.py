# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Three-tier (GPU slot / pinned DRAM / SSD) cache for routed MoE experts.

The KV-cache C++ engine is reused for its byte-slot bookkeeping: a
``NativeDramPool`` owns the warm DRAM chunks (LRU, references, write-pending
state), a ``NativeKVEngine`` owns the read-only SSD slots and its bounded
asynchronous read queue, and the GPU side adds fixed slot buffers with CUDA
events.  Expert packages are read-only, so the SSD copy is authoritative and
GPU/DRAM eviction never writes back.

A complete expert package is one slot: ``w13`` (gate+up) followed by ``w2``.
The GPU buffers are shared by every MoE layer; each layer has its own
``_expert_map`` (global expert -> GPU slot, -1 for not resident) that is filled
per wave before calling the modular expert kernel.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import torch

from . import expert_pack, native
from .config import MoeOffloadConfig

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_NEG = -1


@dataclass
class _Job:
    job_id: int
    keys: list[bytes]
    gids: list[int]
    chunk_ids: list[int]
    purpose: str
    layer: int
    submitted_at: float


@dataclass
class _H2D:
    event: Any
    keys: list[bytes]
    gids: list[int]
    slots: list[int]
    purpose: str
    layer: int
    issued_at: float


@dataclass
class _Counters:
    layer_calls: int = 0
    steps: int = 0
    tokens: int = 0
    demand_unique: int = 0
    demand_gpu_hits: int = 0
    demand_gpu_misses: int = 0
    demand_dram_hits: int = 0
    demand_ssd_jobs: int = 0
    demand_ssd_keys: int = 0
    demand_ssd_bytes: int = 0
    ssd_failures: int = 0
    repair_attempts: int = 0
    repairs_ok: int = 0
    unrecoverable: int = 0
    gpu_evictions: int = 0
    gpu_evictions_prefetch: int = 0
    waves: int = 0
    wave_splits: int = 0
    h2d_keys: int = 0
    h2d_bytes: int = 0
    pending_h2d_at_end: int = 0
    dram_evictions: int = 0
    dram_prefetch_wasted: int = 0
    prefetch_predictions: int = 0
    prefetch_ssd_jobs: int = 0
    prefetch_ssd_keys: int = 0
    prefetch_ssd_bytes: int = 0
    prefetch_gpu_issued: int = 0
    prefetch_used: int = 0
    prefetch_ontime: int = 0
    prefetch_late: int = 0
    prefetch_wasted: int = 0
    prefetch_wasted_bytes: int = 0
    prefetch_dram_hits: int = 0
    prefetch_dram_wasted: int = 0
    prefetch_inflight_waits: int = 0
    # timings (seconds, summed over calls)
    t_prepare_store: float = 0.0
    t_ssd_wait: float = 0.0
    t_h2d_issue: float = 0.0
    t_kernel: float = 0.0
    t_layer_total: float = 0.0


class MoeExpertTier:
    """GPU-slot + DRAM + SSD cache for DeepSeek-V2-Lite routed experts."""

    def __init__(self, cfg: MoeOffloadConfig, manifest: dict):
        self.cfg = cfg
        self.manifest = manifest
        self.first_moe_layer = int(manifest.get("first_moe_layer", 1))
        self.num_moe_layers = int(manifest["num_moe_layers"])
        self.num_experts = int(manifest["num_experts"])
        self.num_layers = int(manifest["num_layers"])
        self.w13_shape = tuple(manifest["w13_shape"])
        self.w2_shape = tuple(manifest["w2_shape"])
        self.w13_bytes = int(manifest["w13_bytes"])
        self.w2_bytes = int(manifest["w2_bytes"])
        self.slot_bytes = int(manifest["slot_bytes"])
        self.slot_stride = int(manifest.get("slot_stride", self.slot_bytes))
        self.num_slots = int(manifest["num_slots"])
        self.pack_dir = cfg.pack_dir
        self.slots_path = os.path.join(
            self.pack_dir, manifest.get("slots_file", "slots.bin")
        )

        if self.w13_bytes + self.w2_bytes != self.slot_bytes:
            raise ValueError("manifest w13_bytes + w2_bytes != slot_bytes")
        if self.num_slots != self.num_moe_layers * self.num_experts:
            raise ValueError(
                f"manifest num_slots={self.num_slots} != "
                f"{self.num_moe_layers} x {self.num_experts}"
            )
        if cfg.gpu_slots < 1 or cfg.gpu_slots > self.num_slots:
            raise ValueError(
                f"gpu_slots={cfg.gpu_slots} out of range [1,{self.num_slots}]"
            )
        if cfg.dram_slots < 1:
            raise ValueError(f"dram_slots={cfg.dram_slots} must be positive")
        if cfg.prefetch not in ("off", "layer", "freq"):
            raise ValueError(f"unknown prefetch mode {cfg.prefetch!r}")

        self.gpu_slots = int(cfg.gpu_slots)
        self.dram_slots = int(cfg.dram_slots)
        if self.gpu_slots < 2:
            raise ValueError("gpu_slots must be >= 2 (slot 0 is the zero dummy expert)")
        # Slot 0 is permanently zero and never allocated to an expert: routed
        # entries that are not part of the current wave are redirected to it.
        self.dummy_slot = 0
        self.num_expert_slots = self.gpu_slots - 1
        self._capacity_limit = self.num_expert_slots
        # A wave's new experts are staged through pinned DRAM one-for-one, so a
        # wave can never need more DRAM chunks than the warm pool holds.
        self.wave_cap = self._compute_wave_cap()
        self.max_inflight = int(cfg.max_inflight_jobs)
        self.prefetch_mode = cfg.prefetch

        # Global expert ids: gid = (layer - first_moe_layer) * num_experts + expert.
        self.key_list: list[bytes] = []
        self.gid_of_key: dict[bytes, int] = {}
        for layer in range(
            self.first_moe_layer, self.first_moe_layer + self.num_moe_layers
        ):
            for expert in range(self.num_experts):
                key = expert_pack.slot_key(layer, expert)
                self.key_list.append(key)
                self.gid_of_key[key] = len(self.key_list) - 1
        self._keys = self.key_list

        dev = torch.device("cuda")
        t0 = time.perf_counter()
        self.gpu_w13 = torch.empty(
            self.gpu_slots, *self.w13_shape, dtype=torch.bfloat16, device=dev
        )
        self.gpu_w2 = torch.empty(
            self.gpu_slots, *self.w2_shape, dtype=torch.bfloat16, device=dev
        )
        self.gpu_w13_u8 = self.gpu_w13.view(torch.uint8).view(
            self.gpu_slots, self.w13_bytes
        )
        self.gpu_w2_u8 = self.gpu_w2.view(torch.uint8).view(
            self.gpu_slots, self.w2_bytes
        )
        # Zero-weight dummy expert row used for out-of-wave routed entries.
        self.gpu_w13[self.dummy_slot].zero_()
        self.gpu_w2[self.dummy_slot].zero_()
        self.gpu_alloc_time_s = time.perf_counter() - t0
        self.gpu_allocated_bytes = (
            self.gpu_slots * self.w13_bytes + self.gpu_slots * self.w2_bytes
        )

        # ---- GPU slot metadata -------------------------------------------------
        s = self.gpu_slots
        self._gpu_slot_gid = [-1] * s
        self._gpu_gid_slot: dict[int, int] = {}
        self._gpu_ref = [0] * s
        self._gpu_gen = [0] * s
        # Slot 0 stays reserved for the zero dummy expert.
        self._gpu_free = list(range(s - 1, 0, -1))
        self._gpu_lru: OrderedDict[int, int] = OrderedDict()
        self._gpu_ready_event: list[Any] = [None] * s
        self._gpu_last_event: list[Any] = [None] * s
        self._gpu_pf_hold = [False] * s
        self._prefetch_gpu_gids: set[int] = set()
        self._prefetch_completed_ok: set[int] = set()
        self._pf_gid_issue_time: dict[int, float] = {}
        self._pf_gid_used_time: dict[int, float] = {}

        # ---- DRAM warm tier -----------------------------------------------------
        t0 = time.perf_counter()
        pinned_ok = False
        self.pin_error = ""
        # O_DIRECT reads require the DRAM destination to be page aligned.  The
        # pinned allocator may hand out a sub-page offset (it is only guaranteed
        # to be >= 512 B aligned), which makes every read fail with EINVAL, so
        # always carve the region from an over-allocated buffer at a 4096 B
        # aligned offset.
        try:
            # NB: model construction runs inside a ``torch.device("cuda")``
            # default-device context; pin_memory needs an explicit CPU device.
            raw = torch.empty(
                self.dram_slots * self.slot_bytes + 4096,
                dtype=torch.uint8,
                pin_memory=cfg.pinned,
                device="cpu",
            )
            if cfg.pinned:
                pinned_ok = bool(raw.is_pinned())
        except Exception as exc:  # pageable fallback
            raw = torch.empty(
                self.dram_slots * self.slot_bytes + 4096,
                dtype=torch.uint8,
                device="cpu",
            )
            self.pin_error = repr(exc)
        align = (-raw.data_ptr()) % 4096
        self._pinned_storage = raw
        self._pinned = raw[align : align + self.dram_slots * self.slot_bytes].view(
            self.dram_slots, self.slot_bytes
        )
        assert self._pinned.data_ptr() % 4096 == 0
        self.pinned_ok = pinned_ok
        self.pinned_bytes = self.dram_slots * self.slot_bytes
        self.dram_alloc_time_s = time.perf_counter() - t0
        self._pinned_ptr = self._pinned.data_ptr()
        self._dram = native.make_dram_pool(
            self._pinned_ptr, self.dram_slots, self.slot_bytes
        )
        self._dram_ptr = self._pinned_ptr
        # Keys loaded into DRAM by a prefetch job and not yet demanded/evicted.
        self._prefetch_loaded_keys: set[bytes] = set()
        self._prefetch_dram_pending_keys: set[bytes] = set()

        # ---- SSD tier -----------------------------------------------------------
        t0 = time.perf_counter()
        # O_DIRECT into a pageable buffer fails on this kernel; fall back to
        # buffered I/O when pinning was not possible.
        effective_o_direct = cfg.use_o_direct if pinned_ok else 0
        self._engine = native.make_ssd_engine(
            slots_path=self.slots_path,
            num_slots=self.num_slots,
            slot_bytes=self.slot_bytes,
            region_ptr=self._pinned_ptr,
            region_chunks=self.dram_slots,
            chunk_bytes=self.slot_bytes,
            read_threads=cfg.read_threads,
            write_threads=cfg.write_threads,
            max_inflight_jobs=self.max_inflight,
            use_o_direct=effective_o_direct,
        )
        self.ssd_open_time_s = time.perf_counter() - t0
        self._adopted = bool(
            self._engine.adopt_ready(self._keys, list(range(self.num_slots)))
        )
        if not self._adopted:
            raise RuntimeError("NativeKVEngine.adopt_ready rejected the expert index")
        try:
            from vllm.logger import init_logger

            init_logger(__name__).info(
                "MoE expert offload: pack=%s slots=%d gpu_slots=%d dram_slots=%d "
                "prefetch=%s pinned=%s pin_aligned=%s io_mode=%s read_threads=%d "
                "max_inflight=%d wave_cap=%d",
                self.pack_dir,
                self.num_slots,
                self.gpu_slots,
                self.dram_slots,
                self.prefetch_mode,
                self.pinned_ok,
                self._pinned.data_ptr() % 4096 == 0,
                self._engine.io_mode,
                cfg.read_threads,
                self.max_inflight,
                self.wave_cap,
            )
        except Exception:
            pass

        # ---- runtime state ------------------------------------------------------
        self._copy_stream = torch.cuda.Stream() if cfg.copy_stream else None
        self._jobs: dict[int, _Job] = {}
        self._key_inflight: dict[bytes, int] = {}
        self._pending_h2d: list[_H2D] = []
        self._next_job_id = 0
        self._emap: dict[int, torch.Tensor] = {}
        self._layer_modules: dict[int, Any] = {}
        self._layer_index: dict[int, int] = {}
        self._last_step_routing: dict[int, list[int]] = {}
        self._cur_routing: dict[int, list[int]] = {}
        self._freq: dict[int, dict[int, int]] = {}
        self._step = -1
        self._last_layer_seen = -1
        self._repair_attempts: dict[bytes, int] = {}
        self._trace_file = None
        if cfg.trace_path:
            parent = os.path.dirname(cfg.trace_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._trace_file = open(  # noqa: SIM115 - closed in close()
                cfg.trace_path, "a", buffering=1
            )
        self._stats_dumped = False
        self._debug = os.environ.get("VLLM_MOE_DEBUG", "") == "1"
        self._phase = "init"
        atexit.register(self._atexit)
        self.t0 = time.time()
        self.stats = _Counters()
        self._demand_active = False
        self._prefetch_max_gpu = 1
        self._update_prefetch_limit()

    # ------------------------------------------------------------------ helpers
    def _update_prefetch_limit(self) -> None:
        self._prefetch_max_gpu = max(1, min(self._capacity_limit // 4, 96))

    def _wait_for_prefetch_jobs(self) -> None:
        while any(job.purpose == "prefetch" for job in self._jobs.values()):
            self._pump_once(wait=True)

    def _compute_wave_cap(self) -> int:
        base = int(self.cfg.wave_slots) if self.cfg.wave_slots > 0 else self.gpu_slots
        return max(
            1,
            min(base, self.gpu_slots, self.dram_slots, self._capacity_limit),
        )

    def set_gpu_capacity_limit(self, n: int) -> None:
        """Restrict the usable expert slots to ``n`` (effective GPU capacity).

        Only meaningful on an empty cache; call ``reset_all(clear_state=True)``
        before or after.  Used for matched capacity sweeps inside one process.
        """
        if not (1 <= n <= self.num_expert_slots):
            raise ValueError(f"capacity limit {n} outside [1, {self.num_expert_slots}]")
        self._capacity_limit = int(n)
        self._gpu_free = list(range(int(n), 0, -1))
        self.wave_cap = self._compute_wave_cap()
        self._update_prefetch_limit()

    def set_prefetch_mode(self, mode: str) -> None:
        if mode not in ("off", "layer", "freq"):
            raise ValueError(f"unknown prefetch mode {mode!r}")
        self.prefetch_mode = mode

    @staticmethod
    def layer_index_from_name(name: str) -> int:
        match = _LAYER_RE.search(name)
        if match is None:
            raise ValueError(f"cannot parse layer index from {name!r}")
        return int(match.group(1))

    def register_layer(self, layer_module: Any, layer_idx: int) -> None:
        if not (
            self.first_moe_layer
            <= layer_idx
            < self.first_moe_layer + self.num_moe_layers
        ):
            raise ValueError(
                f"layer {layer_idx} outside MoE range "
                f"[{self.first_moe_layer}, "
                f"{self.first_moe_layer + self.num_moe_layers - 1}]"
            )
        if layer_idx in self._emap:
            if self._layer_modules[layer_idx] is layer_module:
                return
            raise RuntimeError(f"layer {layer_idx} registered twice")
        # ``RoutedExperts.expert_map`` stays None: the Triton kernel is given
        # slot ids directly (layer_global -> slot gather in _run_wave).  The
        # Triton ``moe_align_block_size`` counts experts by the id it receives,
        # so expert_map values above num_experts-1 would index its per-expert
        # counters out of bounds; identity slot ids avoid that entirely.
        emap = torch.full((self.num_experts,), -1, dtype=torch.int32, device="cuda")
        if layer_module.expert_map is not None:
            raise RuntimeError(
                "MoE expert offload requires expert_map=None (DP/EP off)"
            )
        layer_module._moe_offload_layer = layer_idx
        self._emap[layer_idx] = emap
        self._layer_modules[layer_idx] = layer_module
        self._layer_index[id(layer_module)] = layer_idx

    def _key(self, gid: int) -> bytes:
        return self._keys[gid]

    # ------------------------------------------------------------- GPU metadata
    def _gpu_alloc(self, gid: int) -> int:
        """Allocate a GPU slot for ``gid`` (evicting LRU unpinned slots)."""
        if self._gpu_free:
            slot = self._gpu_free.pop()
        else:
            slot = self._evict_gpu_lru()
            if slot is None:
                # Prefetch holds / in-flight copies can block eviction; let them
                # finish, then retry once.
                self._reap_events(wait_for_all=True)
                slot = self._evict_gpu_lru()
            if slot is None:
                raise RuntimeError(
                    f"GPU expert slots exhausted: gpu_slots={self.gpu_slots}, "
                    f"refs={sum(1 for r in self._gpu_ref if r)}, "
                    f"prefetch_inflight={len(self._prefetch_gpu_gids)}"
                )
        self._gpu_gen[slot] += 1
        self._gpu_slot_gid[slot] = gid
        self._gpu_gid_slot[gid] = slot
        self._gpu_lru[gid] = slot
        self._gpu_ready_event[slot] = None
        # NB: _gpu_last_event[slot] is intentionally kept: it fences the H2D
        # copy that is about to overwrite this slot against the last kernel
        # that read the previous resident expert.
        self._gpu_pf_hold[slot] = False
        return slot

    def _evict_gpu_lru(self) -> int | None:
        for gid, slot in self._gpu_lru.items():
            if self._gpu_ref[slot] != 0:
                continue
            ev = self._gpu_ready_event[slot]
            if ev is not None and not ev.query():
                continue  # H2D still in flight; cannot overwrite yet
            self._gpu_lru.pop(gid)
            del self._gpu_gid_slot[gid]
            self._gpu_slot_gid[slot] = -1
            self.stats.gpu_evictions += 1
            if gid in self._prefetch_gpu_gids:
                # Prefetched into GPU but never demanded: wasted transfer.
                self._prefetch_gpu_gids.discard(gid)
                self._prefetch_completed_ok.discard(gid)
                self._pf_gid_issue_time.pop(gid, None)
                self.stats.prefetch_wasted += 1
                self.stats.prefetch_wasted_bytes += self.slot_bytes
                self.stats.gpu_evictions_prefetch += 1
            self._gpu_ready_event[slot] = None
            self._gpu_gen[slot] += 1
            return slot
        return None

    def _start_h2d(
        self,
        gid: int,
        slot: int,
        chunk_id: int,
        purpose: str,
        layer: int,
        track_unpin: bool = True,
    ) -> Any:
        """Copy one expert package from a pinned DRAM chunk to a GPU slot."""
        t0 = time.perf_counter()
        src = self._pinned[chunk_id]
        last_ev = self._gpu_last_event[slot]
        if self._copy_stream is not None:
            if last_ev is not None and not last_ev.query():
                self._copy_stream.wait_event(last_ev)
            with torch.cuda.stream(self._copy_stream):
                self.gpu_w13_u8[slot].copy_(src[: self.w13_bytes], non_blocking=True)
                self.gpu_w2_u8[slot].copy_(src[self.w13_bytes :], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self._copy_stream)
        else:
            if last_ev is not None and not last_ev.query():
                torch.cuda.current_stream().wait_event(last_ev)
            self.gpu_w13_u8[slot].copy_(src[: self.w13_bytes], non_blocking=True)
            self.gpu_w2_u8[slot].copy_(src[self.w13_bytes :], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
        self._gpu_last_event[slot] = None
        self._gpu_ready_event[slot] = ev
        if track_unpin:
            self._pending_h2d.append(
                _H2D(
                    event=ev,
                    keys=[self._key(gid)],
                    gids=[gid],
                    slots=[slot],
                    purpose=purpose,
                    layer=layer,
                    issued_at=t0,
                )
            )
        self.stats.h2d_keys += 1
        self.stats.h2d_bytes += self.slot_bytes
        self.stats.t_h2d_issue += time.perf_counter() - t0
        return ev

    def _reap_events(self, wait_for_all: bool = False) -> None:
        """Mark completed H2D copies ready, release prefetch holds, unpin DRAM."""
        for slot, ev in enumerate(self._gpu_ready_event):
            if ev is None:
                continue
            done = ev.query()
            if not done and wait_for_all:
                ev.synchronize()
                done = True
            if not done:
                continue
            gid = self._gpu_slot_gid[slot]
            self._gpu_ready_event[slot] = None
            if self._gpu_pf_hold[slot]:
                self._gpu_pf_hold[slot] = False
                self._gpu_ref[slot] = max(0, self._gpu_ref[slot] - 1)
            if gid in self._prefetch_gpu_gids:
                self._prefetch_completed_ok.add(gid)
        self._drain_pending_unpins()

    def _drain_pending_unpins(self, sync: bool = False) -> None:
        if not self._pending_h2d:
            return
        remaining: list[_H2D] = []
        for h in self._pending_h2d:
            done = h.event.query()
            if not done and sync:
                h.event.synchronize()
                done = True
            if done:
                self._dram.complete_load(h.keys)
            else:
                remaining.append(h)
        self._pending_h2d = remaining

    # ------------------------------------------------------------------- SSD I/O
    def _enqueue_load(
        self, keys: list[bytes], chunk_ids: list[int], purpose: str, layer: int
    ) -> _Job | None:
        self._next_job_id += 1
        job_id = self._next_job_id
        ok = self._engine.submit_load(job_id, keys, chunk_ids)
        if not ok:
            return None
        job = _Job(
            job_id=job_id,
            keys=list(keys),
            gids=[self.gid_of_key[k] for k in keys],
            chunk_ids=list(chunk_ids),
            purpose=purpose,
            layer=layer,
            submitted_at=time.perf_counter(),
        )
        self._jobs[job_id] = job
        for key in keys:
            self._key_inflight[key] = job_id
        if purpose == "demand":
            self.stats.demand_ssd_jobs += 1
            self.stats.demand_ssd_keys += len(keys)
            self.stats.demand_ssd_bytes += len(keys) * self.slot_bytes
        else:
            self.stats.prefetch_ssd_jobs += 1
            self.stats.prefetch_ssd_keys += len(keys)
            self.stats.prefetch_ssd_bytes += len(keys) * self.slot_bytes
        return job

    def _pump_once(self, wait: bool) -> None:
        finished = self._engine.poll_finished()
        if finished:
            for fin in finished:
                self._handle_finished(fin)
        elif wait:
            time.sleep(0.0002)

    def _wait_keys(self, keys: list[bytes]) -> None:
        while any(key in self._key_inflight for key in keys):
            self._pump_once(wait=True)

    def _wait_job(self, job: _Job) -> None:
        self._wait_keys(job.keys)

    def _handle_finished(self, fin: dict) -> None:
        job = self._jobs.pop(fin["job_id"], None)
        if job is None:
            return
        for key in job.keys:
            self._key_inflight.pop(key, None)
        successful = set(fin.get("successful_keys", []))
        ok_keys = [k for k in job.keys if k in successful]
        bad_keys = [k for k in job.keys if k not in successful]
        now = time.monotonic()
        if ok_keys:
            self._dram.complete_store(ok_keys, True, now)
            if job.purpose == "prefetch":
                for key in ok_keys:
                    self._prefetch_dram_pending_keys.discard(key)
                    self._prefetch_loaded_keys.add(key)
        if bad_keys:
            self.stats.ssd_failures += len(bad_keys)
            self._dram.complete_store(bad_keys, False, now)
            for key in bad_keys:
                self._prefetch_dram_pending_keys.discard(key)
            self._recover_failed(job, bad_keys)
        if job.purpose == "prefetch" and ok_keys and self.cfg.prefetch_gpu:
            self._prefetch_to_gpu([self.gid_of_key[k] for k in ok_keys], job.layer)

    def _recover_failed(self, job: _Job, bad_keys: list[bytes]) -> None:
        """Repair corrupt/missing SSD slots from the source checkpoint and retry."""
        retry: list[bytes] = []
        for key in bad_keys:
            # A failed multi-key load only invalidates the first unreadable
            # slot; the keys after it stay READY and indexed.  Re-adopting them
            # would fail by contract, so just retry their load.
            if self._engine.lookup(key):
                retry.append(key)
                continue
            attempt = self._repair_attempts.get(key, 0)
            if attempt >= 2:
                self.stats.unrecoverable += 1
                continue
            self._repair_attempts[key] = attempt + 1
            self.stats.repair_attempts += 1
            slot = self.gid_of_key[key]  # slot id == global expert id
            try:
                expert_pack.repair_slot(self.pack_dir, self.manifest, slot)
                adopted = bool(self._engine.adopt_ready([key], [slot]))
                if not adopted:
                    raise RuntimeError(f"adopt_ready failed for repaired slot {slot}")
                self.stats.repairs_ok += 1
                retry.append(key)
            except Exception as exc:  # noqa: BLE001 - surfaced through unrecoverable count
                self._repair_error = repr(exc)
                self.stats.unrecoverable += 1
        if not retry:
            return
        res = self._dram.prepare_store(
            retry, "", [], protected_keys=[], allow_eviction=True
        )
        if res is None:
            self._drain_pending_unpins(sync=True)
            res = self._dram.prepare_store(
                retry, "", [], protected_keys=[], allow_eviction=True
            )
        if res is None:
            self.stats.unrecoverable += len(retry)
            return
        new_job = self._enqueue_load(retry, res["chunk_ids"], job.purpose, job.layer)
        if new_job is None:
            self.stats.unrecoverable += len(retry)
            for key in retry:
                self._dram.remove([key])

    # ------------------------------------------------------------- demand path
    def _ensure_dram_ready(self, gids: list[int], layer: int) -> dict[int, int]:
        """Block until every gid's package is ready in pinned DRAM; return chunk ids."""
        keys = [self._key(g) for g in gids]
        t0 = time.perf_counter()
        # 1) Wait for any in-flight prefetch loads covering these keys.
        pending = [k for k in keys if k in self._key_inflight]
        if pending:
            self.stats.prefetch_inflight_waits += len(pending)
            self._wait_keys(pending)
        # 2) Allocate DRAM chunks and read the remaining misses from SSD.
        states = self._dram.lookup_many(keys)
        # Keys already ready in DRAM are this wave's warm hits: protect them
        # from being selected as eviction victims while allocating the misses.
        ready_keys = [k for k, st in zip(keys, states) if st == 1]
        missing = [k for k, st in zip(keys, states) if st not in (1, 2)]
        if missing:
            t_prep = time.perf_counter()
            res = self._dram.prepare_store(
                missing,
                "",
                [],
                protected_keys=ready_keys,
                allow_eviction=True,
            )
            if res is None:
                self._drain_pending_unpins(sync=True)
                res = self._dram.prepare_store(
                    missing,
                    "",
                    [],
                    protected_keys=ready_keys,
                    allow_eviction=True,
                )
            self.stats.t_prepare_store += time.perf_counter() - t_prep
            if res is None:
                raise RuntimeError(
                    f"DRAM expert pool exhausted: dram_slots={self.dram_slots}, "
                    f"need={len(missing)}, pinned={sum(1 for h in self._pending_h2d)}"
                )
            evicted = res.get("evicted_keys", [])
            if evicted:
                self.stats.dram_evictions += len(evicted)
                for key in evicted:
                    if key in self._prefetch_loaded_keys:
                        self._prefetch_loaded_keys.discard(key)
                        self.stats.prefetch_dram_wasted += 1
            # Demand must always find a read-queue slot: prefetch is capped below.
            job = None
            attempts = 0
            while job is None:
                job = self._enqueue_load(missing, res["chunk_ids"], "demand", layer)
                if job is None:
                    attempts += 1
                    if attempts > 64:
                        raise RuntimeError("SSD read queue did not drain")
                    self._pump_once(wait=True)
            self._wait_job(job)
        # 3) Re-check: every key must now be READY in DRAM.
        states = self._dram.lookup_many(keys)
        not_ready = [k for k, st in zip(keys, states) if st != 1]
        if not_ready:
            est = self._engine.stats()
            raise RuntimeError(
                f"expert load failed for {len(not_ready)} keys "
                f"(first={not_ready[0]!r}); states={states}; "
                f"repairs={self.stats.repairs_ok}, "
                f"unrecoverable={self.stats.unrecoverable}; "
                f"engine io_errors={est.get('io_errors')}, "
                f"short_reads={est.get('short_reads')}, "
                f"failed_jobs={est.get('failed_jobs')}, "
                f"pinned_align={self._pinned.data_ptr() % 4096}, "
                f"pinned_ok={self.pinned_ok}"
            )
        # 4) Pin, refresh recency, return chunk ids.
        chunk_ids = self._dram.prepare_load(keys)
        self._dram.on_request_finished("moe-demand", list(reversed(keys)))
        self.stats.t_ssd_wait += time.perf_counter() - t0
        return {g: c for g, c in zip(gids, chunk_ids)}

    # --------------------------------------------------------------- prefetching
    def _predict_for(self, layer: int) -> list[int]:
        prev = list(self._last_step_routing.get(layer, []))
        if self.prefetch_mode == "layer":
            return prev
        if self.prefetch_mode == "freq":
            freq = self._freq.get(layer, {})
            top = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
            extra = [g for g, _ in top if g not in prev][
                : max(0, self.cfg.prefetch_top)
            ]
            return prev + extra
        return []

    def _schedule_prefetch(self, layer: int) -> None:
        next_layer = layer + 1
        if next_layer >= self.first_moe_layer + self.num_moe_layers:
            return
        pred = self._predict_for(next_layer)
        if not pred:
            return
        for gid in pred:
            if gid in self._gpu_gid_slot or gid in self._prefetch_gpu_gids:
                continue
            key = self._key(gid)
            if key in self._key_inflight:
                continue
            states = self._dram.lookup_many([key])
            state = states[0]
            if state == 1:
                self._prefetch_to_gpu([gid], next_layer)
            elif state == 0:
                if len(self._jobs) >= max(1, self.max_inflight - 1):
                    continue
                if (
                    len(self._prefetch_loaded_keys)
                    + len(self._prefetch_dram_pending_keys)
                    >= self.dram_slots
                ):
                    continue
                res = self._dram.prepare_store(
                    [key], "", [], protected_keys=[], allow_eviction=True
                )
                if res is None:
                    continue
                for ev_key in res.get("evicted_keys", []):
                    self.stats.dram_evictions += 1
                    if ev_key in self._prefetch_loaded_keys:
                        self._prefetch_loaded_keys.discard(ev_key)
                        self.stats.prefetch_dram_wasted += 1
                job = self._enqueue_load(
                    [key], res["chunk_ids"], "prefetch", next_layer
                )
                if job is None:
                    self._dram.remove([key])
                else:
                    self._prefetch_dram_pending_keys.add(key)

    def _prefetch_to_gpu(self, gids: list[int], layer: int) -> None:
        for gid in gids:
            if gid in self._gpu_gid_slot or gid in self._prefetch_gpu_gids:
                continue
            if len(self._prefetch_gpu_gids) >= self._prefetch_max_gpu:
                return
            key = self._key(gid)
            if self._dram.lookup_many([key])[0] != 1:
                continue
            try:
                slot = self._gpu_alloc(gid)
            except RuntimeError:
                return
            chunk = self._dram.prepare_load([key])[0]
            self._prefetch_gpu_gids.add(gid)
            self._prefetch_completed_ok.discard(gid)
            self._pf_gid_issue_time[gid] = time.perf_counter()
            self._gpu_ref[slot] += 1
            self._gpu_pf_hold[slot] = True
            self._prefetch_loaded_keys.discard(key)
            self._start_h2d(gid, slot, chunk, "prefetch", layer)
            self.stats.prefetch_gpu_issued += 1

    # --------------------------------------------------------------- wave path
    def _reserve_hits(self, gids: list[int]) -> list[int]:
        """Pin GPU-resident experts and convert prefetch holds to demand holds."""
        hits: list[int] = []
        for gid in gids:
            slot = self._gpu_gid_slot.get(gid)
            if slot is None:
                continue
            ev = self._gpu_ready_event[slot]
            if gid in self._prefetch_gpu_gids:
                self._prefetch_gpu_gids.discard(gid)
                self.stats.prefetch_used += 1
                if gid in self._prefetch_completed_ok:
                    self.stats.prefetch_ontime += 1
                else:
                    self.stats.prefetch_late += 1
                self._prefetch_completed_ok.discard(gid)
                if ev is not None:
                    torch.cuda.current_stream().wait_event(ev)
                    self._gpu_ready_event[slot] = None
                if self._gpu_pf_hold[slot]:
                    self._gpu_pf_hold[slot] = False
                else:
                    self._gpu_ref[slot] += 1
                self._pf_gid_used_time[gid] = time.perf_counter()
            else:
                if ev is not None:
                    torch.cuda.current_stream().wait_event(ev)
                    self._gpu_ready_event[slot] = None
                self._gpu_ref[slot] += 1
            self._gpu_lru.move_to_end(gid)
            hits.append(gid)
        return hits

    def _run_wave(
        self,
        layer_idx: int,
        wave: list[int],
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        layer_module: Any,
    ) -> torch.Tensor:
        stats = self.stats
        self._reap_events()
        hits = self._reserve_hits(wave)
        hits_set = set(hits)
        missing = [g for g in wave if g not in hits_set]
        wave_slots: list[int] = []
        if self._debug:
            print(
                f"[moe-debug]   wave-start layer={layer_idx} n={len(wave)} "
                f"hits={len(hits)} missing={len(missing)} "
                f"wave={wave[:6]}...",
                flush=True,
            )
        if missing:
            self._demand_active = True
            t_io0 = time.perf_counter()
            try:
                cur = torch.cuda.current_stream()
                slots: dict[int, int] = {}
                # 1) GPU slot for every miss.  A prefetch may have grabbed the
                #    gid while an earlier layer was pumping; adopt that slot.
                for gid in missing:
                    slot = self._gpu_gid_slot.get(gid)
                    if slot is not None:
                        if gid in self._prefetch_gpu_gids:
                            self._prefetch_gpu_gids.discard(gid)
                            stats.prefetch_used += 1
                            if gid in self._prefetch_completed_ok:
                                stats.prefetch_ontime += 1
                            else:
                                stats.prefetch_late += 1
                            self._prefetch_completed_ok.discard(gid)
                            if self._gpu_pf_hold[slot]:
                                self._gpu_pf_hold[slot] = False
                            else:
                                self._gpu_ref[slot] += 1
                        else:
                            self._gpu_ref[slot] += 1
                        ev = self._gpu_ready_event[slot]
                        if ev is not None:
                            cur.wait_event(ev)
                            self._gpu_ready_event[slot] = None
                        self._gpu_lru.move_to_end(gid)
                    else:
                        slot = self._gpu_alloc(gid)
                        self._gpu_ref[slot] = 1
                    slots[gid] = slot
                # 2) Split misses into DRAM hits and SSD loads.
                keys = [self._key(g) for g in missing]
                pending = [k for k in keys if k in self._key_inflight]
                if pending:
                    stats.prefetch_inflight_waits += len(pending)
                    self._wait_keys(pending)
                states = self._dram.lookup_many(keys)
                ready = [g for g, st in zip(missing, states) if st == 1]
                not_ready = [g for g, st in zip(missing, states) if st != 1]
                # 3) DRAM hits: copy to GPU and release their chunks so the SSD
                #    misses of this wave can reuse the same DRAM slots.
                if ready:
                    ready_keys = [self._key(g) for g in ready]
                    ready_chunks = self._dram.prepare_load(ready_keys)
                    self._dram.on_request_finished(
                        "moe-demand", list(reversed(ready_keys))
                    )
                    evs = []
                    for g, c in zip(ready, ready_chunks):
                        evs.append(
                            self._start_h2d(
                                g, slots[g], c, "demand", layer_idx, track_unpin=False
                            )
                        )
                        key = self._key(g)
                        if key in self._prefetch_loaded_keys:
                            self._prefetch_loaded_keys.discard(key)
                            stats.prefetch_dram_hits += 1
                    for ev in evs:
                        if not ev.query():
                            ev.synchronize()
                        cur.wait_event(ev)
                    for g in ready:
                        self._gpu_ready_event[slots[g]] = None
                    self._dram.complete_load(ready_keys)
                    stats.demand_dram_hits += len(ready)
                # 4) SSD misses: allocate DRAM, load, pin and copy.
                if not_ready:
                    nk = [self._key(g) for g in not_ready]
                    t_prep = time.perf_counter()
                    res = self._dram.prepare_store(
                        nk, "", [], protected_keys=[], allow_eviction=True
                    )
                    if res is None:
                        self._wait_for_prefetch_jobs()
                        self._drain_pending_unpins(sync=True)
                        res = self._dram.prepare_store(
                            nk, "", [], protected_keys=[], allow_eviction=True
                        )
                    if res is None:
                        while self._jobs:
                            self._pump_once(wait=True)
                        self._drain_pending_unpins(sync=True)
                        res = self._dram.prepare_store(
                            nk, "", [], protected_keys=[], allow_eviction=True
                        )
                    stats.t_prepare_store += time.perf_counter() - t_prep
                    if res is None:
                        raise RuntimeError(
                            "DRAM expert pool exhausted: "
                            f"dram_slots={self.dram_slots}, "
                            f"need={len(nk)}, ready={len(ready)}, "
                            f"pending_h2d={len(self._pending_h2d)}"
                        )
                    evicted = res.get("evicted_keys", [])
                    if evicted:
                        stats.dram_evictions += len(evicted)
                        for key in evicted:
                            if key in self._prefetch_loaded_keys:
                                self._prefetch_loaded_keys.discard(key)
                                stats.prefetch_dram_wasted += 1
                    job = None
                    attempts = 0
                    while job is None:
                        job = self._enqueue_load(
                            nk, res["chunk_ids"], "demand", layer_idx
                        )
                        if job is None:
                            attempts += 1
                            if attempts > 64:
                                raise RuntimeError("SSD read queue did not drain")
                            self._pump_once(wait=True)
                    self._wait_keys(nk)
                    states2 = self._dram.lookup_many(nk)
                    bad = [k for k, st in zip(nk, states2) if st != 1]
                    if bad:
                        est = self._engine.stats()
                        raise RuntimeError(
                            f"expert load failed for {len(bad)} keys "
                            f"(first={bad[0]!r}); repairs={stats.repairs_ok}, "
                            f"unrecoverable={stats.unrecoverable}; "
                            f"engine io_errors={est.get('io_errors')}, "
                            f"short_reads={est.get('short_reads')}, "
                            f"failed_jobs={est.get('failed_jobs')}"
                        )
                    chunks = self._dram.prepare_load(nk)
                    self._dram.on_request_finished("moe-demand", list(reversed(nk)))
                    for g, c in zip(not_ready, chunks):
                        self._start_h2d(g, slots[g], c, "demand", layer_idx)
                    for g in not_ready:
                        ev = self._gpu_ready_event[slots[g]]
                        if ev is not None:
                            cur.wait_event(ev)
                            self._gpu_ready_event[slots[g]] = None
                if self._debug:
                    print(
                        f"[moe-debug]     wave loaded missing={len(missing)} "
                        f"dram_hits={len(ready)}",
                        flush=True,
                    )
            finally:
                self._demand_active = False
                # demand wait: SSD reads + DRAM hit copies/H2D + queue waits
                stats.t_ssd_wait += time.perf_counter() - t_io0

        # Publish the layer-global -> physical slot map for this wave and
        # rewrite the routing ids to slot ids (out-of-wave entries -> dummy 0).
        emap_cpu = torch.full((self.num_experts,), _NEG, dtype=torch.int32)
        wave_slots: list[int] = []
        for gid in wave:
            slot = self._gpu_gid_slot[gid]
            emap_cpu[gid % self.num_experts] = slot
            wave_slots.append(slot)
        emap = self._emap[layer_idx]
        emap.copy_(emap_cpu)
        routed_ids = emap.index_select(0, topk_ids.to(torch.int64).reshape(-1)).view_as(
            topk_ids
        )
        routed_ids.clamp_(min=self.dummy_slot)
        if self._debug:
            print(
                f"[moe-debug]     emap published, launching kernel "
                f"routed_max={int(routed_ids.max()) if routed_ids.numel() else -1}",
                flush=True,
            )

        t_k = time.perf_counter()
        out = layer_module.forward_modular(
            x=hidden_states,
            topk_weights=topk_weights,
            topk_ids=routed_ids,
            shared_experts=None,
            shared_experts_input=None,
        )
        stats.t_kernel += time.perf_counter() - t_k
        if self._debug:
            torch.cuda.synchronize()  # noqa: TID251 - debug diagnostic
            print(
                f"[moe-debug]   wave layer={layer_idx} n={len(wave)} "
                f"slots={wave_slots} "
                f"hits={len(hits)} missing={len(missing)} out={tuple(out.shape)}",
                flush=True,
            )

        ev = torch.cuda.Event()
        ev.record()
        for slot in wave_slots:
            self._gpu_last_event[slot] = ev
        for gid in wave:
            slot = self._gpu_gid_slot[gid]
            self._gpu_ref[slot] = max(0, self._gpu_ref[slot] - 1)
        return out

    def forward_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        layer_module: Any,
    ) -> torch.Tensor:
        """Execute one MoE layer with tiered routed-expert weight residency."""
        t_start = time.perf_counter()
        stats = self.stats
        stats.layer_calls += 1
        if layer_idx == self.first_moe_layer or layer_idx <= self._last_layer_seen:
            self._step += 1
            stats.steps += 1
            self._last_step_routing = self._cur_routing
            self._cur_routing = {}
        self._last_layer_seen = layer_idx

        ids_cpu = topk_ids.detach().to("cpu", dtype=torch.int32).reshape(-1)
        valid = ids_cpu[ids_cpu >= 0]
        uniq, counts = torch.unique(valid, return_counts=True)
        uniq_list = uniq.tolist()
        count_list = counts.tolist()
        base = (layer_idx - self.first_moe_layer) * self.num_experts
        gids = [base + int(e) for e in uniq_list]
        count_by_gid = {base + int(e): int(c) for e, c in zip(uniq_list, count_list)}
        stats.tokens += int(hidden_states.shape[0])
        stats.demand_unique += len(gids)
        if not gids:
            try:
                from vllm.logger import init_logger

                init_logger(__name__).warning(
                    "MoE offload: layer %d has no valid topk ids "
                    "(hidden=%s ids=%s dtype=%s min=%s max=%s neg=%d step=%d calls=%d)",
                    layer_idx,
                    tuple(hidden_states.shape),
                    tuple(topk_ids.shape),
                    topk_ids.dtype,
                    int(ids_cpu.min()) if ids_cpu.numel() else None,
                    int(ids_cpu.max()) if ids_cpu.numel() else None,
                    int((ids_cpu < 0).sum()),
                    self._step,
                    stats.layer_calls,
                )
            except Exception:
                pass
            stats.t_layer_total += time.perf_counter() - t_start
            return torch.zeros_like(hidden_states)
        self._cur_routing[layer_idx] = list(gids)
        freq = self._freq.setdefault(layer_idx, {})
        for gid, count in count_by_gid.items():
            freq[gid] = freq.get(gid, 0) + count
        if self._trace_file is not None:
            self._trace_file.write(
                json.dumps(
                    {
                        "phase": self._phase,
                        "step": self._step,
                        "layer": layer_idx,
                        "tokens": int(hidden_states.shape[0]),
                        "unique": uniq_list,
                        "counts": count_list,
                    }
                )
                + "\n"
            )
        if self._debug:
            print(
                f"[moe-debug] layer={layer_idx} step={self._step} "
                f"tokens={hidden_states.shape[0]} uniq={len(gids)} "
                f"gpu_res={len(self._gpu_gid_slot)} "
                f"dram_res={self._dram.num_resident()} "
                f"waves_cap={self.wave_cap} calls={stats.layer_calls}",
                flush=True,
            )

        gpu_hits = [g for g in gids if g in self._gpu_gid_slot]
        stats.demand_gpu_hits += len(gpu_hits)
        stats.demand_gpu_misses += len(gids) - len(gpu_hits)

        cap = self.wave_cap
        if len(gids) > cap:
            ordered = gpu_hits + [g for g in gids if g not in set(gpu_hits)]
            ordered.sort(
                key=lambda g: (
                    0 if g in self._gpu_gid_slot else 1,
                    -count_by_gid.get(g, 0),
                )
            )
            waves = [ordered[i : i + cap] for i in range(0, len(ordered), cap)]
            stats.wave_splits += 1
        else:
            waves = [gids]
        stats.waves += len(waves)

        out: torch.Tensor | None = None
        for wave in waves:
            if not wave:
                continue
            wave_out = self._run_wave(
                layer_idx, wave, hidden_states, topk_weights, topk_ids, layer_module
            )
            if out is None:
                out = wave_out
            else:
                out.add_(wave_out)
        assert out is not None

        if self.prefetch_mode != "off":
            self._schedule_prefetch(layer_idx)
        if (
            self.cfg.stats_interval_layers
            and stats.layer_calls % self.cfg.stats_interval_layers == 0
        ):
            self.dump_stats()
        stats.t_layer_total += time.perf_counter() - t_start
        return out

    # ---------------------------------------------------------------- reporting
    def reset_all(self, clear_state: bool = True) -> None:
        """Reset counters/step history (and optionally all residency state)."""
        self._reap_events(wait_for_all=True)
        self._drain_pending_unpins(sync=True)
        self.stats = _Counters()
        self._step = -1
        self._last_layer_seen = -1
        self._last_step_routing = {}
        self._cur_routing = {}
        self._freq = {}
        self._pf_gid_issue_time.clear()
        self._pf_gid_used_time.clear()
        self._repair_attempts.clear()
        self._demand_active = False
        if clear_state:
            s = self.gpu_slots
            self._gpu_slot_gid = [-1] * s
            self._gpu_gid_slot = {}
            self._gpu_ref = [0] * s
            self._gpu_gen = [0] * s
            self._gpu_free = list(range(self._capacity_limit, 0, -1))
            self._gpu_lru.clear()
            self._gpu_ready_event = [None] * s
            self._gpu_last_event = [None] * s
            self._gpu_pf_hold = [False] * s
            self._prefetch_gpu_gids.clear()
            self._prefetch_completed_ok.clear()
            self._prefetch_loaded_keys.clear()
            self._prefetch_dram_pending_keys.clear()
            self._pending_h2d = []
            self._jobs.clear()
            self._key_inflight.clear()
            self._dram.reset()
        self.t0 = time.time()

    def set_phase(self, name: str) -> None:
        self._phase = name

    def snapshot(self) -> dict:
        stats = self.stats
        try:
            mem_free, mem_total = torch.cuda.mem_get_info()  # noqa: TID251
        except Exception:
            mem_free, mem_total = -1, -1
        rss = hwm = -1
        try:
            with open("/proc/self/status") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1]) * 1024
                    elif line.startswith("VmHWM:"):
                        hwm = int(line.split()[1]) * 1024
        except Exception:
            pass
        snap = {
            "config": self.cfg.as_dict(),
            "manifest": {
                k: self.manifest.get(k)
                for k in (
                    "format",
                    "version",
                    "model",
                    "dtype",
                    "quantization",
                    "packing",
                    "num_layers",
                    "first_moe_layer",
                    "num_moe_layers",
                    "num_experts",
                    "hidden_size",
                    "moe_intermediate_size",
                    "slot_bytes",
                    "num_slots",
                    "file_bytes",
                    "created_at",
                )
            },
            "phase": self._phase,
            "elapsed_s": time.time() - self.t0,
            "counters": stats.__dict__.copy(),
            "derived": {
                "gpu_hit_rate": (
                    stats.demand_gpu_hits / stats.demand_unique
                    if stats.demand_unique
                    else 0.0
                ),
                "gpu_resident": len(self._gpu_gid_slot),
                "gpu_pinned": sum(1 for r in self._gpu_ref if r > 0),
                "dram_resident": self._dram.num_resident(),
                "dram_free": self._dram.num_free(),
                "dram_evictable": self._dram.num_evictable(),
                "dram_pending": self._dram.num_write_pending(),
                "prefetch_outstanding_gpu": len(self._prefetch_gpu_gids),
                "prefetch_loaded_dram_keys": len(self._prefetch_loaded_keys),
                "inflight_ssd_jobs": len(self._jobs),
                "pending_h2d": len(self._pending_h2d),
                "gpu_resident_gids": sorted(self._gpu_gid_slot),
            },
            "memory": {
                "torch_cuda_allocated": torch.cuda.memory_allocated(),  # noqa: TID251
                "torch_cuda_reserved": torch.cuda.memory_reserved(),  # noqa: TID251
                "torch_cuda_max_allocated": torch.cuda.max_memory_allocated(),  # noqa: TID251
                "torch_cuda_max_reserved": torch.cuda.max_memory_reserved(),  # noqa: TID251
                "cuda_mem_free": mem_free,
                "cuda_mem_total": mem_total,
                "rss_bytes": rss,
                "rss_hwm_bytes": hwm,
                "pinned_bytes": self.pinned_bytes,
                "pinned_ok": self.pinned_ok,
                "gpu_slot_bytes": self.gpu_allocated_bytes,
            },
            "dram_pool_stats": self._dram.stats(),
            "ssd_engine_stats": self._engine.stats(),
            "ssd_io_mode": self._engine.io_mode,
            "adopted": self._adopted,
        }
        return snap

    def dump_stats(self, path: str | None = None) -> str | None:
        path = path or self.cfg.stats_path
        if not path:
            return None
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.snapshot(), fh, indent=2, default=str)
        os.replace(tmp, path)
        self._stats_dumped = True
        return path

    def _atexit(self) -> None:
        try:
            # Let in-flight copies finish, release DRAM pins and flush counters.
            self._reap_events(wait_for_all=True)
            if self.cfg.stats_path and not self._stats_dumped:
                self.dump_stats()
        except Exception:
            pass

    def close(self) -> None:
        self._reap_events(wait_for_all=True)
        if self.cfg.stats_path:
            self.dump_stats()
        with contextlib.suppress(Exception):
            self._engine.shutdown()
        with contextlib.suppress(Exception):
            self._dram.shutdown()
        if self._trace_file is not None:
            self._trace_file.close()
            self._trace_file = None
