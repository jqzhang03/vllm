# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the C++ cross-layer copy plan (`fs_io_C.NativeCopyPlan`).

The synthetic mapping mirrors the validated Qwen3-0.6B direct layout: 28
layers, 8 KV heads, head dim 128, BF16 K+V, 64 tokens per block (262,144 B per
layer page, 7,340,032 B per DRAM chunk), one KV group, blocks_per_chunk == 1.
The Python reference for the direct layout is `CopyPlanner._fill_direct_ops`.
"""

import time

import numpy as np
import pytest
import torch

from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CopyRun,
    DevicePointers,
    GPULoadStoreSpec,
)
from vllm.v1.kv_offload.cpu import worker as worker_module
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.engines.base import CopyBatch, CopyEngine, CopyStream
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.worker import CopyPlanner, TensorRows
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

fs_io_C = pytest.importorskip("vllm.fs_io_C")
NativeCopyPlan = getattr(fs_io_C, "NativeCopyPlan", None)
pytestmark = pytest.mark.skipif(
    NativeCopyPlan is None,
    reason="vllm.fs_io_C was built without NativeCopyPlan (csrc/native_kv_copy*)",
)

NUM_LAYERS = 28
# 2 (K+V) * 8 KV heads * 128 head dim * 2 B (BF16) * 64 tokens.
PAGE_SIZE = 2 * 8 * 128 * 2 * 64
CHUNK_BYTES = NUM_LAYERS * PAGE_SIZE
CPU_BASE = 0x7F00_0000_0000
GPU_BASE = 0x7F10_0000_0000
NUM_GPU_BLOCKS = 64
NUM_CHUNKS = 32


def _qwen3_layout(
    *, gpu_block_outer: bool = False, cpu_layer_gap: int = 0
) -> tuple[list[TensorRows], list[int], int]:
    """Synthetic 28-layer LBHNC direct-layout mapping.

    By default, CPU rows are carved consecutively from each DRAM chunk row
    (layer-major within a chunk, row stride = CHUNK_BYTES) and each GPU layer
    owns `NUM_GPU_BLOCKS` contiguous pages (layer-major, as LBHNC places the
    layer dimension outermost). `gpu_block_outer=True` instead packs each
    block's 28 layer pages contiguously; `cpu_layer_gap` inserts a gap between
    CPU layer rows, which breaks CPU-side cross-layer contiguity.
    """
    cpu_row_stride = CHUNK_BYTES + NUM_LAYERS * cpu_layer_gap
    rows = [
        TensorRows(
            base=CPU_BASE + layer * (PAGE_SIZE + cpu_layer_gap),
            stride=cpu_row_stride,
            size=PAGE_SIZE,
            num_rows=NUM_CHUNKS,
        )
        for layer in range(NUM_LAYERS)
    ]
    if gpu_block_outer:
        gpu_layer_stride = PAGE_SIZE
        gpu_block_stride = CHUNK_BYTES
    else:
        gpu_layer_stride = NUM_GPU_BLOCKS * PAGE_SIZE
        gpu_block_stride = PAGE_SIZE
    gpu_layer_bases = [
        GPU_BASE + layer * gpu_layer_stride for layer in range(NUM_LAYERS)
    ]
    return rows, gpu_layer_bases, gpu_block_stride


def _qwen3_refs() -> list[list[CanonicalKVCacheRef]]:
    return [
        [
            CanonicalKVCacheRef(tensor_idx=layer, page_size_bytes=PAGE_SIZE)
            for layer in range(NUM_LAYERS)
        ]
    ]


def _device_ptrs(layout, block_ids) -> DevicePointers:
    """Flat DevicePointers.ptrs exactly as resolve_device_pointers emits them."""
    _, gpu_layer_bases, gpu_block_stride = layout
    block_ids_u64 = np.asarray(block_ids, dtype=np.uint64)
    ptrs = np.concatenate(
        [
            np.uint64(base) + block_ids_u64 * np.uint64(gpu_block_stride)
            for base in gpu_layer_bases
        ]
    ).astype(np.uint64)
    return DevicePointers(
        ptrs=ptrs,
        sizes=np.full(len(ptrs), PAGE_SIZE, dtype=np.uint64),
        group_block_counts=(len(block_ids_u64),),
        group_data_ref_counts=(len(gpu_layer_bases),),
        block_indices=(0,),
    )


def _python_descriptors(
    rows: list[TensorRows],
    refs: list[list[CanonicalKVCacheRef]],
    device_ptrs: DevicePointers,
    chunk_ids,
    device_to_cpu: bool,
):
    """Fill descriptors the existing way: CopyPlanner._fill_direct_ops."""
    planner = CopyPlanner(rows, 1, refs, device_to_cpu)
    num_ops = planner._estimate_max_copy_ops(device_ptrs.group_block_counts)
    src = np.empty(num_ops, dtype=np.uint64)
    dst = np.empty(num_ops, dtype=np.uint64)
    sizes = np.empty(num_ops, dtype=np.int64)
    op_idx, num_bytes = planner._fill_ops(
        device_ptrs, CPULoadStoreSpec(list(chunk_ids)), src, dst, sizes
    )
    assert op_idx == num_ops
    return src[:op_idx], dst[:op_idx], sizes[:op_idx], num_bytes


def _native_plan(rows, refs, blocks_per_chunk: int = 1):
    return NativeCopyPlan(
        [(r.base, r.stride, r.size, r.num_rows) for r in rows],
        [[(ref.tensor_idx, ref.page_size_bytes) for ref in group] for group in refs],
        blocks_per_chunk,
    )


def _canonical(src, dst, sizes):
    """Order-insensitive byte mapping: sort by src and merge same-shift runs."""
    merged: list[tuple[int, int, int]] = []
    for s, d, z in sorted(zip(src.tolist(), dst.tolist(), sizes.tolist())):
        if (
            merged
            and merged[-1][0] + merged[-1][2] == s
            and merged[-1][1] + merged[-1][2] == d
        ):
            merged[-1] = (merged[-1][0], merged[-1][1], merged[-1][2] + z)
        else:
            merged.append((s, d, z))
    return merged


def _descriptors(plan, device_ptrs, chunk_ids, device_to_cpu, coalesce=True):
    build = plan.build_store if device_to_cpu else plan.build_load
    return build(
        device_ptrs.ptrs,
        chunk_ids,
        device_ptrs.group_block_counts,
        coalesce=coalesce,
    )


def _handler_descriptors(handler, device_ptrs, chunk_ids):
    num_ops = handler._estimate_max_copy_ops(device_ptrs.group_block_counts)
    src = np.empty(num_ops, dtype=np.uint64)
    dst = np.empty(num_ops, dtype=np.uint64)
    sizes = np.empty(num_ops, dtype=np.int64)
    op_idx, num_bytes = handler._fill_ops(
        device_ptrs, CPULoadStoreSpec(list(chunk_ids)), src, dst, sizes
    )
    return src[:op_idx], dst[:op_idx], sizes[:op_idx], num_bytes


_BATCHES = [
    ([0], [0]),
    ([5], [3]),
    ([0, 1, 2, 3], [7, 2, 5, 0]),
    ([1, 4, 6, 8, 11], [31, 3, 17, 0, 8]),
    (list(range(12)), list(range(15, 3, -1))),
]


@pytest.mark.parametrize("device_to_cpu", [True, False])
@pytest.mark.parametrize("block_ids,chunk_ids", _BATCHES)
def test_descriptors_match_python_fill(device_to_cpu, block_ids, chunk_ids):
    layout = _qwen3_layout()
    rows, _, _ = layout
    refs = _qwen3_refs()
    device_ptrs = _device_ptrs(layout, block_ids)
    py_src, py_dst, py_sizes, py_bytes = _python_descriptors(
        rows, refs, device_ptrs, chunk_ids, device_to_cpu
    )
    plan = _native_plan(rows, refs)

    src, dst, sizes = _descriptors(plan, device_ptrs, chunk_ids, device_to_cpu)

    # Total coverage is unchanged: one full DRAM chunk per block.
    assert int(sizes.sum()) == py_bytes == len(chunk_ids) * CHUNK_BYTES
    # Byte-for-byte address mapping, order-insensitive: uncoalesced C++
    # descriptors are the exact multiset of Python per-(block, ref) copies,
    # and coalesced descriptors cover the same ordered byte correspondence.
    plain = _descriptors(plan, device_ptrs, chunk_ids, device_to_cpu, coalesce=False)
    assert sorted(zip(*(a.tolist() for a in plain))) == sorted(
        zip(py_src.tolist(), py_dst.tolist(), py_sizes.tolist())
    )
    assert _canonical(src, dst, sizes) == _canonical(py_src, py_dst, py_sizes)
    # The validated LBHNC GPU layout is layer-major, so adjacent layers of a
    # block are not contiguous and coalescing cannot reduce the count.
    assert len(src) == len(py_src) == len(chunk_ids) * NUM_LAYERS
    assert len(src) <= plan.max_copy_ops(device_ptrs.group_block_counts)


@pytest.mark.parametrize("device_to_cpu", [True, False])
def test_addresses_follow_page_mapping(device_to_cpu):
    """The plan's descriptors are the actual (GPU page, DRAM row) addresses."""
    layout = _qwen3_layout()
    rows, gpu_layer_bases, gpu_block_stride = layout
    plan = _native_plan(rows, _qwen3_refs())
    block_id, chunk_id = 9, 4
    device_ptrs = _device_ptrs(layout, [block_id])

    src, dst, sizes = _descriptors(plan, device_ptrs, [chunk_id], device_to_cpu)

    expected = []
    for layer, gpu_base in enumerate(gpu_layer_bases):
        gpu = gpu_base + block_id * gpu_block_stride
        cpu = CPU_BASE + chunk_id * CHUNK_BYTES + layer * PAGE_SIZE
        pair = (gpu, cpu, PAGE_SIZE) if device_to_cpu else (cpu, gpu, PAGE_SIZE)
        expected.append(pair)
    assert sorted(zip(src.tolist(), dst.tolist(), sizes.tolist())) == sorted(expected)


@pytest.mark.parametrize("device_to_cpu", [True, False])
def test_coalesces_layers_when_both_sides_contiguous(device_to_cpu):
    """One descriptor per block when its 28 layer pages are contiguous on both
    the GPU (block-outer packing) and the DRAM side (concatenated chunk row)."""
    layout = _qwen3_layout(gpu_block_outer=True)
    rows, _, _ = layout
    refs = _qwen3_refs()
    plan = _native_plan(rows, refs)
    block_ids = [7, 2, 9, 4]
    chunk_ids = [11, 3, 8, 0]
    device_ptrs = _device_ptrs(layout, block_ids)

    py_src, py_dst, py_sizes, py_bytes = _python_descriptors(
        rows, refs, device_ptrs, chunk_ids, device_to_cpu
    )
    src, dst, sizes = _descriptors(plan, device_ptrs, chunk_ids, device_to_cpu)

    assert len(src) == len(chunk_ids)
    assert sizes.tolist() == [CHUNK_BYTES] * len(chunk_ids)
    assert int(sizes.sum()) == py_bytes
    assert _canonical(src, dst, sizes) == _canonical(py_src, py_dst, py_sizes)
    assert len(src) <= plan.max_copy_ops(device_ptrs.group_block_counts)
    assert plan.max_copy_ops(device_ptrs.group_block_counts) == len(py_src)
    for i, (block_id, chunk_id) in enumerate(zip(block_ids, chunk_ids)):
        gpu = GPU_BASE + block_id * CHUNK_BYTES
        cpu = CPU_BASE + chunk_id * CHUNK_BYTES
        expected = (gpu, cpu, CHUNK_BYTES) if device_to_cpu else (cpu, gpu, CHUNK_BYTES)
        assert (int(src[i]), int(dst[i]), int(sizes[i])) == expected


@pytest.mark.parametrize("device_to_cpu", [True, False])
def test_no_coalesce_when_only_gpu_side_contiguous(device_to_cpu):
    """GPU layer pages are adjacent but DRAM rows have gaps: no merge."""
    layout = _qwen3_layout(gpu_block_outer=True, cpu_layer_gap=4096)
    rows, _, _ = layout
    refs = _qwen3_refs()
    plan = _native_plan(rows, refs)
    block_ids = [7, 2, 9, 4]
    chunk_ids = [11, 3, 8, 0]
    device_ptrs = _device_ptrs(layout, block_ids)
    py_src, py_dst, py_sizes, _ = _python_descriptors(
        rows, refs, device_ptrs, chunk_ids, device_to_cpu
    )

    src, dst, sizes = _descriptors(plan, device_ptrs, chunk_ids, device_to_cpu)

    assert len(src) == len(py_src) == len(chunk_ids) * NUM_LAYERS
    assert _canonical(src, dst, sizes) == _canonical(py_src, py_dst, py_sizes)


@pytest.mark.parametrize("device_to_cpu", [True, False])
def test_no_coalesce_when_only_cpu_side_contiguous(device_to_cpu):
    """Validated LBHNC GPU layout (layer-major): only the DRAM side is
    contiguous across layers, so the descriptors must stay split."""
    layout = _qwen3_layout()
    rows, _, _ = layout
    refs = _qwen3_refs()
    plan = _native_plan(rows, refs)
    block_ids = [5, 1, 2]
    chunk_ids = [4, 0, 2]
    device_ptrs = _device_ptrs(layout, block_ids)
    py_src, py_dst, py_sizes, _ = _python_descriptors(
        rows, refs, device_ptrs, chunk_ids, device_to_cpu
    )

    src, dst, sizes = _descriptors(plan, device_ptrs, chunk_ids, device_to_cpu)

    assert len(src) == len(py_src) == len(chunk_ids) * NUM_LAYERS
    assert _canonical(src, dst, sizes) == _canonical(py_src, py_dst, py_sizes)


@pytest.mark.parametrize("device_to_cpu", [True, False])
@pytest.mark.parametrize(
    "block_ids,chunk_ids,expected_ops",
    [
        ((2, 3, 4), (1, 2, 3), 1),
        ((2, 3, 4), (1, 2, 4), 2),
        ((2, 4, 5), (1, 2, 3), 2),
        ((0, 1), (5, 3), 2),
    ],
)
def test_coalesces_across_consecutive_blocks(
    device_to_cpu, block_ids, chunk_ids, expected_ops
):
    """Chaining may also merge adjacent blocks, but only while both sides stay
    contiguous (block-outer GPU pages and consecutive DRAM chunks here)."""
    page = 0x1000
    layers, chunks = 4, 8
    rows = [
        TensorRows(
            base=CPU_BASE + i * page,
            stride=layers * page,
            size=page,
            num_rows=chunks,
        )
        for i in range(layers)
    ]
    refs = [
        [CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=page) for i in range(layers)]
    ]
    ptrs = np.asarray(
        [
            GPU_BASE + block_id * layers * page + layer * page
            for layer in range(layers)
            for block_id in block_ids
        ],
        dtype=np.uint64,
    )
    device_ptrs = DevicePointers(
        ptrs=ptrs,
        sizes=np.full(len(ptrs), page, dtype=np.uint64),
        group_block_counts=(len(block_ids),),
        group_data_ref_counts=(layers,),
        block_indices=(0,),
    )
    py_src, py_dst, py_sizes, _ = _python_descriptors(
        rows, refs, device_ptrs, chunk_ids, device_to_cpu
    )
    plan = _native_plan(rows, refs)

    src, dst, sizes = _descriptors(plan, device_ptrs, chunk_ids, device_to_cpu)

    assert len(src) == expected_ops
    assert _canonical(src, dst, sizes) == _canonical(py_src, py_dst, py_sizes)
    # Merged descriptors may span several source descriptors, so their sizes
    # are multiples of the layer page.
    assert all(int(size) % page == 0 for size in sizes)
    assert int(sizes.sum()) == len(block_ids) * layers * page


@pytest.mark.parametrize("device_to_cpu", [True, False])
def test_multi_block_batch_equals_per_block_batches(device_to_cpu):
    """A batch of blocks is one submission; each block keeps its own chunk."""
    layout = _qwen3_layout()
    rows, _, _ = layout
    refs = _qwen3_refs()
    plan = _native_plan(rows, refs)
    block_ids = [5, 19, 0, 31, 7, 12, 44, 3]
    chunk_ids = [9, 1, 12, 4, 7, 0, 15, 2]
    device_ptrs = _device_ptrs(layout, block_ids)

    src, dst, sizes = _descriptors(plan, device_ptrs, chunk_ids, device_to_cpu)

    single_src, single_dst, single_sizes = [], [], []
    for block_id, chunk_id in zip(block_ids, chunk_ids):
        s, d, z = _descriptors(
            plan, _device_ptrs(layout, [block_id]), [chunk_id], device_to_cpu
        )
        assert int(z.sum()) == CHUNK_BYTES
        single_src.extend(s.tolist())
        single_dst.extend(d.tolist())
        single_sizes.extend(z.tolist())
    assert _canonical(src, dst, sizes) == _canonical(
        np.asarray(single_src, dtype=np.uint64),
        np.asarray(single_dst, dtype=np.uint64),
        np.asarray(single_sizes, dtype=np.int64),
    )
    assert int(sizes.sum()) == len(chunk_ids) * CHUNK_BYTES

    # Each chunk's DRAM bytes are covered by that chunk only, in row order.
    cpu_side = dst if device_to_cpu else src
    intervals = sorted((int(a), int(a) + int(z)) for a, z in zip(cpu_side, sizes))
    runs: list[tuple[int, int]] = []
    for start, end in intervals:
        if runs and runs[-1][1] == start:
            runs[-1] = (runs[-1][0], end)
        else:
            runs.append((start, end))
    expected_runs: list[tuple[int, int]] = []
    for chunk in sorted(set(chunk_ids)):
        start = CPU_BASE + chunk * CHUNK_BYTES
        end = CPU_BASE + (chunk + 1) * CHUNK_BYTES
        if expected_runs and expected_runs[-1][1] == start:
            expected_runs[-1] = (expected_runs[-1][0], end)
        else:
            expected_runs.append((start, end))
    assert runs == expected_runs


@pytest.mark.parametrize("device_to_cpu", [True, False])
def test_multi_group_plan_matches_python_planner(device_to_cpu):
    """Per-group block counts select each group's slice of DevicePointers.ptrs."""
    page = 0x100
    layers = 3
    rows = [
        TensorRows(
            base=CPU_BASE + i * page, stride=layers * page, size=page, num_rows=4
        )
        for i in range(layers)
    ]
    refs = [
        [CanonicalKVCacheRef(0, page), CanonicalKVCacheRef(1, page)],
        [CanonicalKVCacheRef(2, page)],
    ]
    group_block_counts = (3, 2)
    block_ids = [1, 0, 2, 1, 3]  # group 0: 3 blocks, group 1: 2 blocks
    chunk_ids = [2, 0, 3, 1, 2]
    layer_blocks = (
        (0, block_ids[:3]),
        (1, block_ids[:3]),
        (2, block_ids[3:]),
    )
    gpu_ptrs = [
        GPU_BASE + layer * 4 * page + block * page
        for layer, group_blocks in layer_blocks
        for block in group_blocks
    ]
    ptrs = np.asarray(gpu_ptrs, dtype=np.uint64)
    device_ptrs = DevicePointers(
        ptrs=ptrs,
        sizes=np.full(len(ptrs), page, dtype=np.uint64),
        group_block_counts=group_block_counts,
        group_data_ref_counts=(2, 1),
        block_indices=(0, 0),
    )
    plan = _native_plan(rows, refs)

    py_src, py_dst, py_sizes, py_bytes = _python_descriptors(
        rows, refs, device_ptrs, chunk_ids, device_to_cpu
    )
    src, dst, sizes = _descriptors(plan, device_ptrs, chunk_ids, device_to_cpu)

    assert plan.num_groups == 2
    assert plan.num_refs == 3
    assert plan.max_copy_ops(group_block_counts) == len(py_src) == 8
    assert int(sizes.sum()) == py_bytes == 8 * page
    assert len(src) == len(py_src)
    assert _canonical(src, dst, sizes) == _canonical(py_src, py_dst, py_sizes)


def test_invalid_inputs_are_rejected():
    layout = _qwen3_layout()
    rows, _, _ = layout
    refs = _qwen3_refs()
    plan = _native_plan(rows, refs)
    device_ptrs = _device_ptrs(layout, [1, 2])
    src, dst, sizes = _descriptors(plan, device_ptrs, [0, 1], True)

    # fill() writes the same descriptors build_store() allocates.
    filled_src = np.empty(len(src), dtype=np.uint64)
    filled_dst = np.empty(len(src), dtype=np.uint64)
    filled_sizes = np.empty(len(src), dtype=np.int64)
    op_idx, num_bytes = plan.fill(
        device_ptrs.ptrs,
        np.array([0, 1], dtype=np.int32),
        None,
        True,
        filled_src,
        filled_dst,
        filled_sizes,
    )
    assert op_idx == len(src)
    assert num_bytes == int(sizes.sum())
    np.testing.assert_array_equal(filled_src[:op_idx], src)
    np.testing.assert_array_equal(filled_dst[:op_idx], dst)
    np.testing.assert_array_equal(filled_sizes[:op_idx], sizes)

    with pytest.raises(ValueError, match="blocks_per_chunk"):
        _native_plan(rows, refs, blocks_per_chunk=2)
    with pytest.raises(ValueError, match="chunk id"):
        plan.build_store(device_ptrs.ptrs, [0, NUM_CHUNKS])
    with pytest.raises(ValueError, match="device pointers"):
        plan.build_store(device_ptrs.ptrs[:-1], [0, 1])
    with pytest.raises(ValueError, match="chunk ids"):
        plan.build_store(device_ptrs.ptrs, [0, 1], (3,))
    with pytest.raises(ValueError, match="capacity"):
        plan.fill(
            device_ptrs.ptrs,
            [0, 1],
            None,
            True,
            np.empty(4, dtype=np.uint64),
            np.empty(4, dtype=np.uint64),
            np.empty(4, dtype=np.int64),
        )


def test_copy_planner_native_flag_matches_default_and_falls_back():
    layout = _qwen3_layout()
    rows, _, _ = layout
    refs = _qwen3_refs()
    block_ids = [4, 0, 7, 1, 2]
    chunk_ids = [3, 0, 6, 2, 5]
    device_ptrs = _device_ptrs(layout, block_ids)
    default = CopyPlanner(rows, 1, refs, True)
    assert default._native_copy_plan is None

    for device_to_cpu in (True, False):
        expected = _python_descriptors(
            rows, refs, device_ptrs, chunk_ids, device_to_cpu
        )
        native = CopyPlanner(rows, 1, refs, device_to_cpu, native_copy_plan=True)
        assert isinstance(native._native_copy_plan, NativeCopyPlan)
        actual = _handler_descriptors(native, device_ptrs, chunk_ids)
        assert actual[3] == expected[3]
        assert _canonical(*actual[:3]) == _canonical(*expected[:3])

    # blocks_per_chunk != 1 stays on the Python planner.
    planner = CopyPlanner(rows, 2, refs, True, native_copy_plan=True)
    assert planner._native_copy_plan is None

    # Canonical layouts are mapping-driven and never use the direct plan.
    mapping = CanonicalPageMapping(
        canonical_page_size_bytes=0x20,
        local_page_size_bytes=0x40,
        runs=(
            CopyRun(
                local_offset=0,
                canonical_offset=0,
                fragment_size=0x10,
                num_fragments=2,
                local_stride=0x20,
                canonical_stride=0x10,
            ),
        ),
        num_writers=1,
        writer_index=0,
        parallelism_agnostic=True,
    )
    canonical_ref = CanonicalKVCacheRef(
        tensor_idx=0, page_size_bytes=0x40, mapping=mapping
    )
    canonical_rows = [TensorRows(base=CPU_BASE, stride=0x40, size=0x40, num_rows=4)]
    planner = CopyPlanner(
        canonical_rows,
        1,
        [[canonical_ref]],
        True,
        canonical_layout=True,
        native_copy_plan=True,
    )
    assert planner._native_copy_plan is None


class _UnusedCopyStream(CopyStream):
    def wait_for_compute(self) -> None:
        raise AssertionError("no transfer expected")

    def wait_for(self, previous: CopyStream) -> None:
        raise AssertionError("no transfer expected")

    def submit(self, batch: CopyBatch, num_ops: int) -> None:
        raise AssertionError("no transfer expected")

    def abort(self) -> None:
        raise AssertionError("no transfer expected")

    def done(self) -> bool:
        raise AssertionError("no transfer expected")

    def synchronize(self) -> None:
        raise AssertionError("no transfer expected")

    def elapsed_seconds(self) -> float:
        raise AssertionError("no transfer expected")


class _UnusedCopyEngine(CopyEngine):
    def __init__(self, device_to_cpu: bool) -> None:
        self.device_to_cpu = device_to_cpu

    def new_stream(self) -> CopyStream:
        return _UnusedCopyStream()

    def new_batch(self, num_ops: int) -> CopyBatch:
        raise AssertionError("no transfer expected")


class _UnusedRuntime(DeviceRuntime):
    def create_copy_engine(
        self,
        *,
        device_to_cpu: bool,
        host_memory_is_pinned: bool,
        page_sizes,
    ) -> CopyEngine:
        return _UnusedCopyEngine(device_to_cpu)


def test_worker_threads_native_copy_plan_to_all_handlers(monkeypatch):
    """`CPUOffloadingWorker(native_copy_plan=True)` gives every direction the
    C++ planner; the default stays off."""
    monkeypatch.setattr(worker_module, "PIN_MEMORY", False)
    page = 0x100
    num_layers = 4
    num_gpu_blocks = 8
    num_chunks = 6
    kv_caches = CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(
                tensor=torch.empty((num_gpu_blocks, page), dtype=torch.int8),
                page_size_bytes=page,
            )
            for _ in range(num_layers)
        ],
        group_data_refs=[
            [
                CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=page)
                for i in range(num_layers)
            ]
        ],
    )
    kwargs = dict(
        kv_caches=kv_caches,
        blocks_per_chunk=1,
        num_cpu_chunks=num_chunks,
        runtime=_UnusedRuntime(),
    )
    default_worker = worker_module.CPUOffloadingWorker(**kwargs)
    native_worker = worker_module.CPUOffloadingWorker(**kwargs, native_copy_plan=True)
    try:
        handlers = (
            ("_store_handler", True),
            ("_load_handler", False),
            ("_expedited_load_handler", False),
        )
        for name, _ in handlers:
            assert getattr(default_worker, name)._native_copy_plan is None
            assert isinstance(
                getattr(native_worker, name)._native_copy_plan, NativeCopyPlan
            )
        device_ptrs = resolve_device_pointers(
            GPULoadStoreSpec([5, 1, 7], group_sizes=(3,), block_indices=(0,)),
            kv_caches,
        )
        chunk_ids = [2, 0, 4]
        for name, device_to_cpu in handlers:
            native_handler = getattr(native_worker, name)
            expected = _python_descriptors(
                [TensorRows.of(t) for t in native_handler.cpu_tensors],
                kv_caches.group_data_refs,
                device_ptrs,
                chunk_ids,
                device_to_cpu,
            )
            actual = _handler_descriptors(native_handler, device_ptrs, chunk_ids)
            default = _handler_descriptors(
                getattr(default_worker, name), device_ptrs, chunk_ids
            )
            assert actual[3] == expected[3] == default[3]
            assert len(actual[0]) == len(expected[0]) == len(default[0])
            assert _canonical(*actual[:3]) == _canonical(*expected[:3])
            assert actual[3] == 3 * num_layers * page
    finally:
        default_worker.shutdown()
        native_worker.shutdown()


def test_cpu_spec_threads_native_copy_plan_flag(monkeypatch):
    """`native_copy_plan` comes from kv_connector_extra_config, default off."""
    from unittest.mock import MagicMock

    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module
    from tests.v1.kv_offload.test_factory import _create_spec, _install_runtime

    _install_runtime(monkeypatch, shared_region=False)
    worker_calls: list[dict] = []

    def fake_worker_ctor(**kwargs):
        worker_calls.append(kwargs)
        return MagicMock()

    monkeypatch.setattr(cpu_spec_module, "CPUOffloadingWorker", fake_worker_ctor)
    for extra_config, expected in (({"native_copy_plan": True}, True), ({}, False)):
        spec = _create_spec(
            worker_kv_bytes_per_block=4096,
            world_size=4,
            extra_config=extra_config,
        )
        spec.create_worker(MagicMock())
        assert worker_calls[-1]["native_copy_plan"] is expected


def test_tiering_spec_threads_native_copy_plan_flag(monkeypatch):
    """TieringOffloadingSpec.create_worker forwards the same extra-config flag."""
    from unittest.mock import MagicMock

    import vllm.v1.kv_offload.tiering.spec as tiering_spec_module
    from tests.v1.kv_offload.test_factory import _create_spec, _install_runtime

    _install_runtime(monkeypatch, shared_region=False)
    worker_calls: list[dict] = []
    monkeypatch.setattr(
        tiering_spec_module, "SharedOffloadRegion", lambda **kwargs: MagicMock()
    )

    def fake_worker_ctor(**kwargs):
        worker_calls.append(kwargs)
        return MagicMock()

    monkeypatch.setattr(tiering_spec_module, "CPUOffloadingWorker", fake_worker_ctor)
    for extra_config, expected in (({"native_copy_plan": True}, True), ({}, False)):
        spec = _create_spec(
            spec_name="TieringOffloadingSpec",
            worker_kv_bytes_per_block=4096,
            world_size=4,
            extra_config=extra_config,
        )
        spec.create_worker(MagicMock())
        assert worker_calls[-1]["native_copy_plan"] is expected


def test_descriptor_build_microbenchmark():
    """C++ descriptor construction outperforms the Python fill for a batch of
    64 blocks; prints both timings for the record (see COPY_PLAN.md)."""
    layout = _qwen3_layout()
    rows, _, _ = layout
    refs = _qwen3_refs()
    plan = _native_plan(rows, refs)
    block_ids = list(range(NUM_GPU_BLOCKS))
    chunk_ids = list(range(NUM_CHUNKS)) * 2
    device_ptrs = _device_ptrs(layout, block_ids)
    python_planner = CopyPlanner(rows, 1, refs, True)
    device_ptrs = _device_ptrs(layout, block_ids[: len(chunk_ids)])
    num_ops = python_planner._estimate_max_copy_ops(device_ptrs.group_block_counts)
    python_src = np.empty(num_ops, dtype=np.uint64)
    python_dst = np.empty(num_ops, dtype=np.uint64)
    python_sizes = np.empty(num_ops, dtype=np.int64)
    cpu_spec = CPULoadStoreSpec(chunk_ids)
    native_src = np.empty(num_ops, dtype=np.uint64)
    native_dst = np.empty(num_ops, dtype=np.uint64)
    native_sizes = np.empty(num_ops, dtype=np.int64)

    def python_fill():
        python_planner._fill_ops(
            device_ptrs, cpu_spec, python_src, python_dst, python_sizes
        )

    def native_fill():
        plan.fill(
            device_ptrs.ptrs,
            chunk_ids,
            device_ptrs.group_block_counts,
            True,
            native_src,
            native_dst,
            native_sizes,
        )

    def timed(fn, repetitions=200) -> float:
        fn()  # warmup
        start = time.perf_counter()
        for _ in range(repetitions):
            fn()
        return (time.perf_counter() - start) / repetitions * 1e6

    python_us = timed(python_fill)
    native_us = timed(native_fill)
    print(
        f"\n{len(chunk_ids)} blocks x {NUM_LAYERS} layers: "
        f"python={python_us:.1f} us, native={native_us:.1f} us "
        f"({python_us / native_us:.1f}x)"
    )
    assert _canonical(
        python_src[:num_ops], python_dst[:num_ops], python_sizes[:num_ops]
    ) == _canonical(native_src[:num_ops], native_dst[:num_ops], native_sizes[:num_ops])
