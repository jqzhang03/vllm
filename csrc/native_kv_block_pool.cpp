// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "native_kv_block_pool.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace vllm_native_kv {

namespace {

constexpr int32_t kGroupIdx = 0;

OutboxRecord make_record(OutboxKind kind, int32_t block_id) {
  OutboxRecord rec;
  rec.kind = kind;
  rec.block_id = block_id;
  return rec;
}

}  // namespace

NativeBlockPool::NativeBlockPool(int32_t num_blocks, int32_t block_size,
                                 int32_t hash_block_size, bool enable_caching,
                                 bool enable_kv_cache_events,
                                 int32_t num_hash_lookahead_tokens,
                                 std::string medium)
    : num_blocks_(num_blocks),
      block_size_(block_size),
      hash_block_size_(hash_block_size),
      enable_caching_(enable_caching),
      enable_kv_cache_events_(enable_kv_cache_events),
      num_hash_lookahead_tokens_(num_hash_lookahead_tokens),
      medium_(std::move(medium)) {
  if (num_blocks_ < 1) {
    throw std::invalid_argument("num_blocks must be positive");
  }
  if (block_size_ < 1) {
    throw std::invalid_argument("block_size must be positive");
  }
  if (hash_block_size_ < 1 || hash_block_size_ > block_size_ ||
      block_size_ % hash_block_size_ != 0) {
    throw std::invalid_argument(
        "hash_block_size must be positive and divide block_size");
  }
  if (num_hash_lookahead_tokens_ < 0) {
    throw std::invalid_argument("num_hash_lookahead_tokens must be non-negative");
  }

  blocks_.resize(static_cast<size_t>(num_blocks_));
  // Initial free order is 0..num_blocks-1; block 0 is then popped as the
  // shared null block and never enters the queue again.
  for (int32_t i = 0; i < num_blocks_; ++i) {
    blocks_[i].prev = (i > 0) ? i - 1 : -1;
    blocks_[i].next = (i + 1 < num_blocks_) ? i + 1 : -1;
    blocks_[i].in_free = true;
  }
  head_ = 0;
  tail_ = num_blocks_ - 1;
  num_free_ = num_blocks_;
  const int32_t null_id = pop_front_internal();
  if (null_id != 0) {
    throw std::logic_error("null block must be block id 0");
  }
  blocks_[0].is_null = true;
}

void NativeBlockPool::check_block_id(int32_t block_id) const {
  if (block_id < 0 || block_id >= num_blocks_) {
    std::ostringstream os;
    os << "Invalid block_id " << block_id << " (num_blocks=" << num_blocks_
       << ")";
    throw std::out_of_range(os.str());
  }
}

int32_t NativeBlockPool::pop_front_internal() {
  if (head_ < 0) {
    throw std::runtime_error("free queue is empty");
  }
  const int32_t id = head_;
  const int32_t next_id = blocks_[id].next;
  head_ = next_id;
  if (next_id >= 0) {
    blocks_[next_id].prev = -1;
  } else {
    tail_ = -1;
  }
  blocks_[id].prev = -1;
  blocks_[id].next = -1;
  blocks_[id].in_free = false;
  --num_free_;
  return id;
}

void NativeBlockPool::push_front(int32_t block_id) {
  BlockState& block = blocks_[block_id];
  if (block.in_free) {
    throw std::runtime_error("push_front: block already in the free queue");
  }
  block.prev = -1;
  block.next = head_;
  if (head_ >= 0) {
    blocks_[head_].prev = block_id;
  } else {
    tail_ = block_id;
  }
  head_ = block_id;
  block.in_free = true;
  ++num_free_;
}

void NativeBlockPool::push_back(int32_t block_id) {
  BlockState& block = blocks_[block_id];
  if (block.in_free) {
    throw std::runtime_error("push_back: block already in the free queue");
  }
  block.prev = tail_;
  block.next = -1;
  if (tail_ >= 0) {
    blocks_[tail_].next = block_id;
  } else {
    head_ = block_id;
  }
  tail_ = block_id;
  block.in_free = true;
  ++num_free_;
}

void NativeBlockPool::remove_from_free(int32_t block_id) {
  BlockState& block = blocks_[block_id];
  if (!block.in_free) {
    throw std::runtime_error("remove_from_free: block is not in the free queue");
  }
  if (block.prev >= 0) {
    blocks_[block.prev].next = block.next;
  } else {
    head_ = block.next;
  }
  if (block.next >= 0) {
    blocks_[block.next].prev = block.prev;
  } else {
    tail_ = block.prev;
  }
  block.prev = -1;
  block.next = -1;
  block.in_free = false;
  --num_free_;
}

bool NativeBlockPool::pop_hash_entry(const std::string& hash,
                                     int32_t block_id) {
  auto it = cache_.find(hash);
  if (it == cache_.end()) {
    return false;
  }
  std::vector<int32_t>& ids = it->second.ids;
  auto pos = std::find(ids.begin(), ids.end(), block_id);
  if (pos == ids.end()) {
    return false;
  }
  // Erasing ids[0] promotes the oldest duplicate into the primary slot;
  // removing any duplicate keeps the primary first and the remaining
  // duplicates in insertion order.
  ids.erase(pos);
  if (ids.empty()) {
    cache_.erase(it);
  }
  return true;
}

bool NativeBlockPool::evict_block_hash(int32_t block_id) {
  BlockState& block = blocks_[block_id];
  if (!block.has_hash) {
    return false;
  }
  const std::string hash = block.hash;
  const bool popped = pop_hash_entry(hash, block_id);
  block.has_hash = false;
  block.hash.clear();
  block.hash_num_tokens = 0;
  if (!popped) {
    return false;
  }
  outbox_.push_back(make_record(OutboxKind::kEvicted, block_id));
  OutboxRecord removed = make_record(OutboxKind::kHashRemoved, block_id);
  removed.hash = hash;
  removed.group_idx = kGroupIdx;
  outbox_.push_back(std::move(removed));
  return true;
}

std::vector<int32_t> NativeBlockPool::get_new_blocks(int32_t n) {
  if (n < 0) {
    throw std::invalid_argument("num_blocks must be non-negative");
  }
  if (n > num_free_) {
    std::ostringstream os;
    os << "Cannot get " << n << " free blocks from the pool";
    throw std::invalid_argument(os.str());
  }
  std::vector<int32_t> ids;
  ids.reserve(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) {
    const int32_t id = pop_front_internal();
    BlockState& block = blocks_[id];
    if (enable_caching_ && block.has_hash) {
      evict_block_hash(id);
    }
    if (block.ref_cnt != 0) {
      throw std::runtime_error("allocated block has a non-zero ref_cnt");
    }
    block.ref_cnt = 1;
    outbox_.push_back(make_record(OutboxKind::kAllocated, id));
    ids.push_back(id);
  }
  return ids;
}

void NativeBlockPool::cache_full_blocks(const std::vector<int32_t>& block_ids,
                                        const std::vector<std::string>& hashes,
                                        int32_t num_cached_blocks,
                                        int32_t num_full_blocks,
                                        int32_t block_size, int32_t group_idx,
                                        bool materialized) {
  if (group_idx != kGroupIdx) {
    throw std::invalid_argument(
        "NativeBlockPool supports only kv_cache_group_id 0");
  }
  if (block_size != block_size_) {
    throw std::invalid_argument("block_size does not match the pool layout");
  }
  if (num_cached_blocks < 0 || num_full_blocks < 0 ||
      num_cached_blocks > num_full_blocks) {
    throw std::invalid_argument("invalid cached/full block counts");
  }
  if (hashes.size() < static_cast<size_t>(num_full_blocks) ||
      block_ids.size() < static_cast<size_t>(num_full_blocks)) {
    throw std::invalid_argument(
        "block_ids and hashes must cover num_full_blocks entries");
  }
  if (num_cached_blocks >= num_full_blocks) {
    return;
  }

  const int64_t batch_id = next_batch_id_++;
  std::vector<OutboxRecord> stored;
  stored.reserve(static_cast<size_t>(num_full_blocks - num_cached_blocks));
  for (int32_t i = num_cached_blocks; i < num_full_blocks; ++i) {
    const int32_t id = block_ids[static_cast<size_t>(i)];
    check_block_id(id);
    BlockState& block = blocks_[id];
    if (block.is_null) {
      continue;
    }
    const std::string& hash = hashes[static_cast<size_t>(i)];
    if (hash.empty()) {
      throw std::invalid_argument("block hash must not be empty");
    }
    const int64_t num_hash_tokens =
        static_cast<int64_t>(i + 1) * static_cast<int64_t>(block_size);
    // A full block being re-cached (e.g. a partial entry growing to a full
    // hash) first drops its old hash and emits BlockRemoved before the batch.
    if (block.has_hash) {
      if (block.hash_num_tokens >= num_hash_tokens) {
        throw std::runtime_error(
            "block is already hashed at the same or a longer prefix");
      }
      evict_block_hash(id);
    }
    cache_[hash].ids.push_back(id);
    block.has_hash = true;
    block.hash = hash;
    block.hash_num_tokens = num_hash_tokens;
    if (!materialized) {
      block.unmaterialized = true;
    }
    OutboxRecord rec = make_record(OutboxKind::kHashStored, id);
    rec.hash = hash;
    rec.group_idx = group_idx;
    rec.block_size = block_size;
    rec.num_hash_tokens = num_hash_tokens;
    rec.batch_id = batch_id;
    rec.batch_index = static_cast<int32_t>(stored.size());
    if (num_cached_blocks > 0) {
      rec.has_parent = true;
      rec.parent_hash = hashes[static_cast<size_t>(num_cached_blocks - 1)];
    }
    stored.push_back(std::move(rec));
  }
  const int32_t batch_size = static_cast<int32_t>(stored.size());
  for (OutboxRecord& rec : stored) {
    rec.batch_size = batch_size;
    outbox_.push_back(std::move(rec));
  }
}

int32_t NativeBlockPool::get_cached_block(const std::string& hash) const {
  auto it = cache_.find(hash);
  if (it == cache_.end() || it->second.ids.empty()) {
    return -1;
  }
  return it->second.ids.front();
}

std::vector<int32_t> NativeBlockPool::lookup_prefix(
    const std::vector<std::string>& hashes) const {
  std::vector<int32_t> ids;
  ids.reserve(hashes.size());
  for (const std::string& hash : hashes) {
    const int32_t id = get_cached_block(hash);
    if (id < 0) {
      break;
    }
    ids.push_back(id);
  }
  return ids;
}

void NativeBlockPool::touch(const std::vector<int32_t>& block_ids) {
  for (const int32_t id : block_ids) {
    check_block_id(id);
    BlockState& block = blocks_[id];
    if (block.is_null) {
      continue;
    }
    if (block.ref_cnt == 0) {
      if (!block.in_free) {
        throw std::runtime_error("touched block with ref_cnt 0 is not in queue");
      }
      remove_from_free(id);
    } else if (block.in_free) {
      throw std::runtime_error("block with ref_cnt > 0 is in the free queue");
    }
    ++block.ref_cnt;
    outbox_.push_back(make_record(OutboxKind::kAccessed, id));
  }
}

void NativeBlockPool::free_blocks(
    const std::vector<int32_t>& ordered_block_ids, bool evict_first) {
  std::vector<int32_t> evict_first_blocks;
  std::vector<int32_t> evict_last_blocks;
  evict_first_blocks.reserve(ordered_block_ids.size());
  evict_last_blocks.reserve(ordered_block_ids.size());
  for (const int32_t id : ordered_block_ids) {
    check_block_id(id);
    BlockState& block = blocks_[id];
    if (block.is_null) {
      continue;  // Null block ref_cnt is not maintained.
    }
    if (block.in_free) {
      throw std::runtime_error("free_blocks: block is already free");
    }
    if (block.ref_cnt <= 0) {
      throw std::runtime_error("free_blocks: block has ref_cnt == 0");
    }
    --block.ref_cnt;
    if (block.ref_cnt != 0) {
      continue;
    }
    // Uncached blocks reuse LIFO (prepend); cached blocks stay on the LRU tail
    // (append) unless evict_first is requested.
    if (evict_first || !enable_caching_ || !block.has_hash) {
      evict_first_blocks.push_back(id);
    } else {
      evict_last_blocks.push_back(id);
    }
  }
  // prepend_n([a, b]) puts a before b before the old head.
  for (auto it = evict_first_blocks.rbegin(); it != evict_first_blocks.rend();
       ++it) {
    push_front(*it);
  }
  for (const int32_t id : evict_last_blocks) {
    push_back(id);
  }
}

void NativeBlockPool::evict_blocks(const std::vector<int32_t>& block_ids) {
  for (const int32_t id : block_ids) {
    if (id < 0 || id >= num_blocks_) {
      std::ostringstream os;
      os << "Invalid block_id " << id << " >= " << num_blocks_ << ". "
         << "This indicates a bug in the KV connector - workers should only "
         << "report block IDs that were allocated by the scheduler.";
      throw std::out_of_range(os.str());
    }
    if (blocks_[id].is_null) {
      continue;
    }
    evict_block_hash(id);
  }
}

void NativeBlockPool::new_step_starts() {
  for (BlockState& block : blocks_) {
    block.unmaterialized = false;
  }
}

bool NativeBlockPool::reset_prefix_cache() {
  const int32_t num_used_blocks = num_blocks_ - num_free_;
  if (num_used_blocks != 1) {
    // Only the null block may be used.  Strict no-op: no state change, no
    // outbox record.
    return false;
  }
  cache_.clear();
  for (BlockState& block : blocks_) {
    block.has_hash = false;
    block.hash.clear();
    block.hash_num_tokens = 0;
    block.unmaterialized = false;
  }
  outbox_.push_back(make_record(OutboxKind::kAllBlocksCleared, -1));
  return true;
}

std::vector<OutboxRecord> NativeBlockPool::take_outbox() {
  std::vector<OutboxRecord> out = std::move(outbox_);
  outbox_.clear();
  return out;
}

std::vector<int32_t> NativeBlockPool::free_order() const {
  std::vector<int32_t> ids;
  ids.reserve(static_cast<size_t>(num_free_));
  for (int32_t id = head_; id >= 0; id = blocks_[id].next) {
    ids.push_back(id);
  }
  return ids;
}

std::vector<std::pair<int32_t, int32_t>> NativeBlockPool::refs() const {
  std::vector<std::pair<int32_t, int32_t>> out;
  for (int32_t i = 0; i < num_blocks_; ++i) {
    if (!blocks_[i].is_null && blocks_[i].ref_cnt > 0) {
      out.emplace_back(i, blocks_[i].ref_cnt);
    }
  }
  return out;
}

std::vector<std::pair<std::string, std::vector<int32_t>>>
NativeBlockPool::hash_index() const {
  std::vector<std::pair<std::string, std::vector<int32_t>>> out;
  out.reserve(cache_.size());
  for (const auto& entry : cache_) {
    out.emplace_back(entry.first, entry.second.ids);
  }
  // Deterministic snapshot ordering: by primary block id.
  std::sort(out.begin(), out.end(),
            [](const auto& lhs, const auto& rhs) {
              const int32_t lp = lhs.second.empty() ? -1 : lhs.second.front();
              const int32_t rp = rhs.second.empty() ? -1 : rhs.second.front();
              if (lp != rp) {
                return lp < rp;
              }
              return lhs.first < rhs.first;
            });
  return out;
}

std::vector<int32_t> NativeBlockPool::unmaterialized_ids() const {
  std::vector<int32_t> out;
  for (int32_t i = 0; i < num_blocks_; ++i) {
    if (!blocks_[i].is_null && blocks_[i].unmaterialized) {
      out.push_back(i);
    }
  }
  return out;
}

int32_t NativeBlockPool::get_num_uncached_free_blocks(int32_t limit) const {
  int32_t count = 0;
  for (int32_t id = head_; id >= 0 && count < limit; id = blocks_[id].next) {
    if (blocks_[id].has_hash) {
      break;
    }
    ++count;
  }
  return count;
}

double NativeBlockPool::get_usage() const {
  const int32_t total = num_blocks_ - 1;
  if (total <= 0) {
    return 0.0;
  }
  return 1.0 - static_cast<double>(num_free_) / static_cast<double>(total);
}

int32_t NativeBlockPool::ref_count(int32_t block_id) const {
  check_block_id(block_id);
  return blocks_[block_id].ref_cnt;
}

bool NativeBlockPool::is_block_unmaterialized(int32_t block_id) const {
  check_block_id(block_id);
  return blocks_[block_id].unmaterialized;
}

bool NativeBlockPool::is_block_writable(int32_t block_id) const {
  check_block_id(block_id);
  const BlockState& block = blocks_[block_id];
  return !block.is_null && block.ref_cnt == 1 && !block.has_hash;
}

NativeBlockInfo NativeBlockPool::block_info(int32_t block_id) const {
  check_block_id(block_id);
  const BlockState& block = blocks_[block_id];
  NativeBlockInfo info;
  info.block_id = block_id;
  info.ref_cnt = block.ref_cnt;
  info.is_null = block.is_null;
  info.in_free_queue = block.in_free;
  info.has_hash = block.has_hash;
  info.hash = block.hash;
  info.hash_num_tokens = block.hash_num_tokens;
  info.unmaterialized = block.unmaterialized;
  info.writable = !block.is_null && block.ref_cnt == 1 && !block.has_hash;
  return info;
}

}  // namespace vllm_native_kv
