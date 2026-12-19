// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Native cross-layer copy plan for the direct (worker-private) KV offloading
// layout.  Built once from the actual page mapping, it turns a batch of block
// transfers into flat (src, dst, size) descriptor lists for the GPU<->DRAM
// copy stream.  Both sides of a transfer are addressed from resolved page
// pointers; only `blocks_per_chunk == 1` (one GPU block per DRAM chunk) is
// modelled, so callers fall back to the Python planner for other layouts.
//
// The plan is independent of PyTorch and of the vLLM Python package;
// `native_kv_copy_py.cpp` is the only translation layer.

#pragma once

#include <Python.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace vllm_native_kv {

// Where the rows of one CPU KV tensor are: row c starts at `base + c * stride`
// and holds `size` bytes.  Mirrors the Python `TensorRows`.
struct NativeCopyRows {
  uint64_t base = 0;
  uint64_t stride = 0;
  uint64_t size = 0;
  int64_t num_rows = 0;
};

// One layer's slice inside the CPU tensor row `tensor_idx`: `page_size_bytes`
// starting at `cpu_offset`.  The direct layout uses `cpu_offset == 0`.
struct NativeCopyRef {
  int64_t tensor_idx = 0;
  int64_t page_size_bytes = 0;
  int64_t cpu_offset = 0;
};

class NativeCopyPlan {
 public:
  // `rows` is indexed by `tensor_idx`; `groups` holds, per KV cache group, the
  // refs in `DevicePointers.ptrs` order: ref r of group g owns pointers
  // [dev_offset + r * group_blocks, +group_blocks).
  //
  // Throws std::invalid_argument when the mapping is not a direct 1:1 layout
  // (blocks_per_chunk != 1) or a ref addresses bytes outside its tensor row.
  NativeCopyPlan(std::vector<NativeCopyRows> rows,
                 std::vector<std::vector<NativeCopyRef>> groups,
                 int64_t blocks_per_chunk);

  int64_t num_tensors() const { return static_cast<int64_t>(rows_.size()); }
  int64_t num_groups() const { return static_cast<int64_t>(groups_.size()); }
  int64_t num_refs() const { return num_refs_; }
  int64_t blocks_per_chunk() const { return 1; }

  // Upper bound (exact when not coalescing) on the descriptors of one
  // transfer.  `group_block_counts` holds the number of blocks per group.
  int64_t max_copy_ops(const std::vector<int64_t>& group_block_counts) const;

  // Fill descriptors for one transfer.
  //   gpu_ptrs: flat per-group/per-ref/per-block device pointers, as in
  //             `DevicePointers.ptrs`; length must be
  //             sum_g(group_block_counts[g] * refs[g].size()).
  //   chunk_ids: one CPU chunk id per block, in `cpu_spec.block_ids` order;
  //              length must be sum_g(group_block_counts[g]).
  //   device_to_cpu: true -> store (GPU is source, CPU is destination),
  //                  false -> load (CPU is source, GPU is destination).
  //   coalesce: merge consecutive descriptors only while BOTH addresses stay
  //             contiguous (prev.src + prev.size == src and
  //             prev.dst + prev.size == dst), preserving byte coverage.
  // Returns (number of descriptors written, bytes copied).
  //
  // Descriptors are emitted block-major (block -> refs in group order), so
  // adjacent layer pages of a block merge when both sides are contiguous.
  // Throws std::invalid_argument on shape mismatch, std::out_of_range on an
  // out-of-range chunk id, and std::length_error when `capacity` is too small.
  std::pair<int64_t, int64_t> fill(const uint64_t* gpu_ptrs,
                                   int64_t num_gpu_ptrs,
                                   const int64_t* chunk_ids,
                                   int64_t num_chunk_ids,
                                   const int64_t* group_block_counts,
                                   int64_t num_groups, bool device_to_cpu,
                                   bool coalesce, uint64_t* src, uint64_t* dst,
                                   int64_t* sizes, int64_t capacity) const;

 private:
  struct Ref {
    uint64_t cpu_base = 0;    // rows[tensor_idx].base + cpu_offset
    uint64_t cpu_stride = 0;  // rows[tensor_idx].stride
    uint64_t page_size = 0;   // page_size_bytes
    int64_t num_rows = 0;     // rows[tensor_idx].num_rows
  };

  std::vector<NativeCopyRows> rows_;
  std::vector<std::vector<Ref>> groups_;
  int64_t num_refs_ = 0;
};

}  // namespace vllm_native_kv

// Add `NativeCopyPlan` to the fs_io_C module.  Returns 0 on success and -1
// with a Python exception set on failure.
int native_kv_copy_init_module(PyObject* module);
