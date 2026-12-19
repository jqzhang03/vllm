# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Thin constructors around the existing C++ KV-cache engine bindings.

The MoE expert cache reuses ``NativeDramPool`` (DRAM slots / refs / LRU) and
``NativeKVEngine`` (SSD slots / bounded async reads) from ``vllm.fs_io_C``.
"""

from __future__ import annotations

try:
    from vllm.fs_io_C import NativeDramPool, NativeKVEngine
except ImportError as exc:  # pragma: no cover - only on unbuilt checkouts
    raise ImportError(
        "MoE expert offload needs vllm.fs_io_C with NativeDramPool and "
        "NativeKVEngine (build the fs_io target)."
    ) from exc

_PAGE_ALIGNMENT = 4096


def make_dram_pool(region_ptr: int, num_chunks: int, chunk_bytes: int):
    return NativeDramPool(int(region_ptr), int(num_chunks), int(chunk_bytes))


def make_ssd_engine(
    *,
    slots_path: str,
    num_slots: int,
    slot_bytes: int,
    region_ptr: int,
    region_chunks: int,
    chunk_bytes: int,
    read_threads: int,
    write_threads: int,
    max_inflight_jobs: int,
    use_o_direct: int,
):
    return NativeKVEngine(
        slots_path,
        int(num_slots),
        int(slot_bytes),
        int(region_ptr),
        int(region_chunks),
        int(chunk_bytes),
        int(read_threads),
        int(write_threads),
        int(max_inflight_jobs),
        int(use_o_direct),
        _PAGE_ALIGNMENT,
    )
