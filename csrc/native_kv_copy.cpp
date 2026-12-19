// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "native_kv_copy.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace vllm_native_kv {
namespace {

constexpr uint64_t kMaxU64 = ~uint64_t{0};

std::string group_error(size_t g, const char* message) {
  return "group " + std::to_string(g) + ": " + message;
}

}  // namespace

NativeCopyPlan::NativeCopyPlan(std::vector<NativeCopyRows> rows,
                               std::vector<std::vector<NativeCopyRef>> groups,
                               int64_t blocks_per_chunk) {
  if (blocks_per_chunk != 1) {
    throw std::invalid_argument(
        "NativeCopyPlan supports only blocks_per_chunk == 1 (one GPU block "
        "per CPU chunk); use the Python copy planner for other layouts");
  }
  if (groups.empty()) {
    throw std::invalid_argument("NativeCopyPlan needs at least one KV group");
  }
  rows_ = std::move(rows);
  groups_.reserve(groups.size());
  for (size_t g = 0; g < groups.size(); ++g) {
    const auto& specs = groups[g];
    if (specs.empty()) {
      throw std::invalid_argument(group_error(g, "no data refs"));
    }
    std::vector<Ref> refs;
    refs.reserve(specs.size());
    for (size_t r = 0; r < specs.size(); ++r) {
      const NativeCopyRef& spec = specs[r];
      const std::string where =
          group_error(g, ("ref " + std::to_string(r)).c_str());
      if (spec.tensor_idx < 0 ||
          spec.tensor_idx >= static_cast<int64_t>(rows_.size())) {
        throw std::invalid_argument(
            where + ": tensor_idx " + std::to_string(spec.tensor_idx) +
            " is outside the rows list (size " +
            std::to_string(rows_.size()) + ")");
      }
      const NativeCopyRows& row =
          rows_[static_cast<size_t>(spec.tensor_idx)];
      if (spec.page_size_bytes <= 0) {
        throw std::invalid_argument(where + ": page_size_bytes must be > 0");
      }
      if (spec.cpu_offset < 0) {
        throw std::invalid_argument(where + ": cpu_offset must be >= 0");
      }
      if (row.num_rows <= 0) {
        throw std::invalid_argument(
            where + ": tensor " + std::to_string(spec.tensor_idx) +
            " has no rows");
      }
      const uint64_t offset = static_cast<uint64_t>(spec.cpu_offset);
      const uint64_t page = static_cast<uint64_t>(spec.page_size_bytes);
      if (offset > row.size || page > row.size - offset ||
          row.base > kMaxU64 - offset) {
        throw std::invalid_argument(
            where + ": page [" + std::to_string(offset) + ", " +
            std::to_string(offset + page) + ") does not fit tensor row of " +
            std::to_string(row.size) + " bytes");
      }
      refs.push_back(Ref{row.base + offset, row.stride, page, row.num_rows});
    }
    num_refs_ += static_cast<int64_t>(refs.size());
    groups_.push_back(std::move(refs));
  }
}

int64_t NativeCopyPlan::max_copy_ops(
    const std::vector<int64_t>& group_block_counts) const {
  if (group_block_counts.size() != groups_.size()) {
    throw std::invalid_argument(
        "group_block_counts has " +
        std::to_string(group_block_counts.size()) + " entries, expected " +
        std::to_string(groups_.size()));
  }
  int64_t total = 0;
  for (size_t g = 0; g < groups_.size(); ++g) {
    const int64_t blocks = group_block_counts[g];
    if (blocks < 0) {
      throw std::invalid_argument(group_error(g, "negative block count"));
    }
    const int64_t refs = static_cast<int64_t>(groups_[g].size());
    if (blocks > 0 && refs > (INT64_MAX - total) / blocks) {
      throw std::length_error("too many copy descriptors");
    }
    total += blocks * refs;
  }
  return total;
}

std::pair<int64_t, int64_t> NativeCopyPlan::fill(
    const uint64_t* gpu_ptrs, int64_t num_gpu_ptrs, const int64_t* chunk_ids,
    int64_t num_chunk_ids, const int64_t* group_block_counts,
    int64_t num_groups, bool device_to_cpu, bool coalesce, uint64_t* src,
    uint64_t* dst, int64_t* sizes, int64_t capacity) const {
  if (num_groups != static_cast<int64_t>(groups_.size())) {
    throw std::invalid_argument(
        "group_block_counts has " + std::to_string(num_groups) +
        " entries, expected " + std::to_string(groups_.size()));
  }
  if (capacity < 0 || (capacity > 0 && (src == nullptr || dst == nullptr ||
                                        sizes == nullptr))) {
    throw std::invalid_argument("descriptor buffers are missing");
  }
  int64_t total_blocks = 0;
  int64_t total_ptrs = 0;
  for (size_t g = 0; g < groups_.size(); ++g) {
    const int64_t blocks = group_block_counts[g];
    if (blocks < 0) {
      throw std::invalid_argument(group_error(g, "negative block count"));
    }
    if (blocks > 0 &&
        static_cast<int64_t>(groups_[g].size()) >
            (INT64_MAX - total_ptrs) / blocks) {
      throw std::length_error("too many device pointers");
    }
    total_blocks += blocks;
    total_ptrs += blocks * static_cast<int64_t>(groups_[g].size());
  }
  if (num_chunk_ids != total_blocks) {
    throw std::invalid_argument(
        "expected " + std::to_string(total_blocks) +
        " CPU chunk ids (one per block), got " + std::to_string(num_chunk_ids));
  }
  if (num_gpu_ptrs != total_ptrs) {
    throw std::invalid_argument(
        "expected " + std::to_string(total_ptrs) + " device pointers, got " +
        std::to_string(num_gpu_ptrs));
  }

  int64_t count = 0;
  int64_t num_bytes = 0;
  int64_t dev_offset = 0;
  int64_t block_offset = 0;
  for (size_t g = 0; g < groups_.size(); ++g) {
    const std::vector<Ref>& refs = groups_[g];
    const int64_t blocks = group_block_counts[g];
    for (int64_t b = 0; b < blocks; ++b) {
      const int64_t chunk = chunk_ids[block_offset + b];
      for (size_t r = 0; r < refs.size(); ++r) {
        const Ref& ref = refs[r];
        if (chunk < 0 || chunk >= ref.num_rows) {
          throw std::out_of_range(
              "CPU chunk id " + std::to_string(chunk) +
              " is outside [0, " + std::to_string(ref.num_rows) + ")");
        }
        const uint64_t gpu_ptr =
            gpu_ptrs[dev_offset + static_cast<int64_t>(r) * blocks + b];
        if (ref.cpu_stride != 0 &&
            static_cast<uint64_t>(chunk) >
                (kMaxU64 - ref.cpu_base) / ref.cpu_stride) {
          throw std::out_of_range("CPU chunk address overflows uint64");
        }
        const uint64_t cpu_ptr =
            ref.cpu_base + static_cast<uint64_t>(chunk) * ref.cpu_stride;
        const uint64_t s = device_to_cpu ? gpu_ptr : cpu_ptr;
        const uint64_t d = device_to_cpu ? cpu_ptr : gpu_ptr;
        if (coalesce && count > 0) {
          const uint64_t prev_size = static_cast<uint64_t>(sizes[count - 1]);
          if (src[count - 1] <= kMaxU64 - prev_size &&
              dst[count - 1] <= kMaxU64 - prev_size &&
              src[count - 1] + prev_size == s &&
              dst[count - 1] + prev_size == d) {
            sizes[count - 1] += static_cast<int64_t>(ref.page_size);
            num_bytes += static_cast<int64_t>(ref.page_size);
            continue;
          }
        }
        if (count >= capacity) {
          throw std::length_error(
              "descriptor capacity " + std::to_string(capacity) +
              " is too small for the coalesced transfer");
        }
        src[count] = s;
        dst[count] = d;
        sizes[count] = static_cast<int64_t>(ref.page_size);
        ++count;
        num_bytes += static_cast<int64_t>(ref.page_size);
      }
    }
    dev_offset += blocks * static_cast<int64_t>(refs.size());
    block_offset += blocks;
  }
  return {count, num_bytes};
}

}  // namespace vllm_native_kv
