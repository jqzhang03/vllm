// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Implementation of the native DRAM primary-tier pool.  See native_kv_dram.h.

#include "native_kv_dram.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace vllm_native_kv {

bool NativeDramPool::EvictableLess::operator()(const EvictableEntry& a,
                                               const EvictableEntry& b) const
    noexcept {
  if (a.rank1 != b.rank1) {
    return a.rank1 < b.rank1;
  }
  if (a.rank2 != b.rank2) {
    return a.rank2 < b.rank2;
  }
  const size_t n = std::min(a.key.size(), b.key.size());
  const int cmp = n == 0 ? 0 : std::memcmp(a.key.data(), b.key.data(), n);
  if (cmp != 0) {
    return cmp < 0;
  }
  return a.key.size() < b.key.size();
}

NativeDramPool::NativeDramPool(uint64_t region_ptr, int64_t num_chunks,
                               int64_t chunk_bytes)
    : num_chunks_(num_chunks),
      chunk_bytes_(chunk_bytes),
      region_ptr_(region_ptr) {
  if (num_chunks < 0) {
    throw std::invalid_argument("num_chunks must be >= 0");
  }
  if (chunk_bytes < 0) {
    throw std::invalid_argument("chunk_bytes must be >= 0");
  }
  slots_.resize(static_cast<size_t>(num_chunks));
}

NativeDramPool::~NativeDramPool() = default;

void NativeDramPool::check_open_locked() const {
  if (closed_) {
    throw std::runtime_error("NativeDramPool is shut down");
  }
}

int64_t NativeDramPool::get_request_rank_locked(const std::string& req_id) {
  const auto it = request_ranks_.find(req_id);
  if (it != request_ranks_.end()) {
    return it->second;
  }
  const int64_t rank = ++next_rank_;
  request_ranks_[req_id] = rank;
  return rank;
}

void NativeDramPool::set_rank_locked(int64_t chunk_id, const std::string& key,
                                     int64_t rank1, int64_t rank2) {
  Slot& slot = slots_[static_cast<size_t>(chunk_id)];
  if (slot.in_evictable) {
    evictable_.erase(EvictableEntry{slot.rank1, slot.rank2, key});
    slot.rank1 = rank1;
    slot.rank2 = rank2;
    evictable_.insert(EvictableEntry{rank1, rank2, key});
  } else {
    slot.rank1 = rank1;
    slot.rank2 = rank2;
  }
}

void NativeDramPool::add_evictable_locked(int64_t chunk_id,
                                          const std::string& key) {
  Slot& slot = slots_[static_cast<size_t>(chunk_id)];
  if (slot.in_evictable) {
    return;
  }
  slot.in_evictable = true;
  evictable_.insert(EvictableEntry{slot.rank1, slot.rank2, key});
}

void NativeDramPool::remove_evictable_locked(int64_t chunk_id,
                                             const std::string& key) {
  Slot& slot = slots_[static_cast<size_t>(chunk_id)];
  if (!slot.in_evictable) {
    return;
  }
  evictable_.erase(EvictableEntry{slot.rank1, slot.rank2, key});
  slot.in_evictable = false;
}

void NativeDramPool::fill_chunk_info_locked(int64_t chunk_id,
                                            const std::string& key,
                                            bool was_ready,
                                            DramChunkInfo& out) const {
  const Slot& slot = slots_[static_cast<size_t>(chunk_id)];
  out.key = key;
  out.chunk_id = chunk_id;
  out.ready_time = slot.ready_time;
  out.last_demand_time = slot.last_demand_time;
  out.ever_used = slot.ever_used;
  out.was_ready = was_ready;
}

// ---------------------------------------------------------------------------
// Lookup / capacity
// ---------------------------------------------------------------------------

DramLookupState NativeDramPool::lookup_state(const std::string& key) const {
  std::lock_guard<std::mutex> lock(mu_);
  ++lookups_;
  const auto it = index_.find(key);
  if (it == index_.end()) {
    ++misses_;
    return kDramMiss;
  }
  const Slot& slot = slots_[static_cast<size_t>(it->second)];
  if (slot.invalidated) {
    ++misses_;
    return kDramInvalidated;
  }
  if (slot.state == kWriting) {
    ++misses_;
    return kDramWritePending;
  }
  ++hits_;
  return kDramHit;
}

bool NativeDramPool::lookup(const std::string& key) const {
  return lookup_state(key) == kDramHit;
}

std::vector<DramLookupState> NativeDramPool::lookup_many(
    const std::vector<std::string>& keys) const {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<DramLookupState> out;
  out.reserve(keys.size());
  for (const std::string& key : keys) {
    ++lookups_;
    const auto it = index_.find(key);
    if (it == index_.end()) {
      ++misses_;
      out.push_back(kDramMiss);
      continue;
    }
    const Slot& slot = slots_[static_cast<size_t>(it->second)];
    if (slot.invalidated) {
      ++misses_;
      out.push_back(kDramInvalidated);
    } else if (slot.state == kWriting) {
      ++misses_;
      out.push_back(kDramWritePending);
    } else {
      ++hits_;
      out.push_back(kDramHit);
    }
  }
  return out;
}

std::optional<bool> NativeDramPool::is_evictable(const std::string& key) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = index_.find(key);
  if (it == index_.end()) {
    return std::nullopt;
  }
  const Slot& slot = slots_[static_cast<size_t>(it->second)];
  return slot.state == kReady && slot.refs == 0;
}

bool NativeDramPool::is_invalidated(const std::string& key) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = index_.find(key);
  if (it == index_.end()) {
    return false;
  }
  return slots_[static_cast<size_t>(it->second)].invalidated;
}

int64_t NativeDramPool::num_free() const {
  std::lock_guard<std::mutex> lock(mu_);
  return num_chunks_ - num_allocated_ + static_cast<int64_t>(free_list_.size());
}

int64_t NativeDramPool::num_evictable() const {
  std::lock_guard<std::mutex> lock(mu_);
  return static_cast<int64_t>(evictable_.size());
}

int64_t NativeDramPool::num_write_pending() const {
  std::lock_guard<std::mutex> lock(mu_);
  int64_t writing = 0;
  for (const auto& entry : index_) {
    if (slots_[static_cast<size_t>(entry.second)].state == kWriting) {
      ++writing;
    }
  }
  return writing + static_cast<int64_t>(deferred_.size());
}

int64_t NativeDramPool::num_deferred_release() const {
  std::lock_guard<std::mutex> lock(mu_);
  return static_cast<int64_t>(deferred_.size());
}

int64_t NativeDramPool::num_resident() const {
  std::lock_guard<std::mutex> lock(mu_);
  return num_allocated_ - static_cast<int64_t>(free_list_.size());
}

int64_t NativeDramPool::get_num_available_chunks() const {
  std::lock_guard<std::mutex> lock(mu_);
  return num_chunks_ - num_allocated_ +
         static_cast<int64_t>(free_list_.size() + evictable_.size());
}

// ---------------------------------------------------------------------------
// Recency tracking
// ---------------------------------------------------------------------------

void NativeDramPool::on_request_access(const std::vector<std::string>& keys,
                                       const std::string& req_id,
                                       const std::vector<int64_t>& positions) {
  if (!positions.empty() && positions.size() != keys.size()) {
    throw std::invalid_argument(
        "on_request_access: positions must match keys in length");
  }
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  const int64_t request_rank = get_request_rank_locked(req_id);
  for (size_t i = 0; i < keys.size(); ++i) {
    const int64_t position = positions.empty() ? -1 : positions[i];
    if (position < 0) {
      continue;
    }
    const auto it = index_.find(keys[i]);
    if (it == index_.end()) {
      continue;
    }
    const int64_t chunk_id = it->second;
    const Slot& slot = slots_[static_cast<size_t>(chunk_id)];
    const int64_t rank2 = -position;
    if (slot.rank1 > request_rank ||
        (slot.rank1 == request_rank && slot.rank2 >= rank2)) {
      continue;
    }
    set_rank_locked(chunk_id, keys[i], request_rank, rank2);
  }
}

void NativeDramPool::on_request_finished(
    const std::string& req_id, const std::vector<std::string>& keys_tail_to_head) {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  request_ranks_.erase(req_id);
  for (const std::string& key : keys_tail_to_head) {
    const auto it = index_.find(key);
    if (it == index_.end()) {
      continue;
    }
    const int64_t chunk_id = it->second;
    ++next_rank_;
    set_rank_locked(chunk_id, key, next_rank_, 0);
  }
}

// ---------------------------------------------------------------------------
// Store path
// ---------------------------------------------------------------------------

std::optional<DramPrepareStoreResult> NativeDramPool::prepare_store(
    const std::vector<std::string>& keys, const std::string& req_id,
    const std::vector<int64_t>& positions,
    const std::vector<std::string>& protected_keys, bool allow_eviction) {
  if (!positions.empty() && positions.size() != keys.size()) {
    throw std::invalid_argument(
        "prepare_store: positions must match keys in length");
  }
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  if (keys.size() > static_cast<size_t>(num_chunks_)) {
    return std::nullopt;
  }

  std::unordered_set<std::string> offered;
  offered.reserve(keys.size());
  for (const std::string& key : keys) {
    if (!offered.insert(key).second) {
      throw std::invalid_argument("prepare_store: duplicate key in offer");
    }
    if (index_.find(key) != index_.end()) {
      throw std::invalid_argument(
          "prepare_store: key is already resident in the pool");
    }
  }

  DramPrepareStoreResult result;
  result.chunk_ids.reserve(keys.size());

  const int64_t free_chunks =
      num_chunks_ - num_allocated_ + static_cast<int64_t>(free_list_.size());
  const int64_t need = static_cast<int64_t>(keys.size()) - free_chunks;
  if (need > 0) {
    if (!allow_eviction ||
        need > static_cast<int64_t>(evictable_.size())) {
      return std::nullopt;
    }
    std::unordered_set<std::string> protected_set(protected_keys.begin(),
                                                  protected_keys.end());
    std::vector<EvictableEntry> selected;
    selected.reserve(static_cast<size_t>(need));
    for (const EvictableEntry& entry : evictable_) {
      if (protected_set.find(entry.key) != protected_set.end()) {
        continue;
      }
      selected.push_back(entry);
      if (selected.size() == static_cast<size_t>(need)) {
        break;
      }
    }
    if (selected.size() < static_cast<size_t>(need)) {
      return std::nullopt;
    }
    result.evicted_keys.reserve(selected.size());
    result.evicted.reserve(selected.size());
    for (const EvictableEntry& entry : selected) {
      const auto it = index_.find(entry.key);
      if (it == index_.end()) {
        continue;  // Unreachable: evictable_ and index_ stay in sync.
      }
      const int64_t chunk_id = it->second;
      DramChunkInfo info;
      fill_chunk_info_locked(chunk_id, entry.key, /*was_ready=*/true, info);
      remove_evictable_locked(chunk_id, entry.key);
      index_.erase(it);
      Slot& slot = slots_[static_cast<size_t>(chunk_id)];
      slot = Slot{};
      free_list_.push_back(chunk_id);
      result.evicted_keys.push_back(entry.key);
      result.evicted.push_back(std::move(info));
      ++evictions_;
    }
  }

  const size_t num_fresh = static_cast<size_t>(std::min<int64_t>(
      static_cast<int64_t>(keys.size()), num_chunks_ - num_allocated_));
  result.chunk_ids.resize(keys.size());
  for (size_t i = 0; i < num_fresh; ++i) {
    const int64_t chunk_id = num_allocated_++;
    slots_[static_cast<size_t>(chunk_id)] = Slot{};
    result.chunk_ids[i] = chunk_id;
  }
  for (size_t i = num_fresh; i < keys.size(); ++i) {
    if (free_list_.empty()) {
      throw std::runtime_error("prepare_store: free list underflow");
    }
    const int64_t chunk_id = free_list_.back();
    free_list_.pop_back();
    slots_[static_cast<size_t>(chunk_id)] = Slot{};
    result.chunk_ids[i] = chunk_id;
  }

  for (size_t i = 0; i < keys.size(); ++i) {
    const int64_t chunk_id = result.chunk_ids[i];
    Slot& slot = slots_[static_cast<size_t>(chunk_id)];
    slot.state = kWriting;
    slot.invalidated = false;
    slot.ever_used = false;
    slot.deferred_release = false;
    slot.in_evictable = false;
    slot.refs = 0;
    slot.ready_time = 0.0;
    slot.last_demand_time = 0.0;
    const int64_t position = positions.empty() ? -1 : positions[i];
    if (position < 0) {
      ++next_rank_;
      slot.rank1 = next_rank_;
      slot.rank2 = 0;
    } else {
      slot.rank1 = get_request_rank_locked(req_id);
      slot.rank2 = -position;
    }
    index_[keys[i]] = chunk_id;
    ++store_inserts_;
  }
  return result;
}

// ---------------------------------------------------------------------------
// Reserved evictions (LRU victims retained for demotion)
// ---------------------------------------------------------------------------

std::vector<DramChunkInfo> NativeDramPool::reserve_evictions(
    int64_t max_count, const std::vector<std::string>& protected_keys) {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  std::vector<DramChunkInfo> out;
  if (max_count <= 0) {
    return out;
  }
  const size_t limit = static_cast<size_t>(max_count);
  std::unordered_set<std::string> protected_set(protected_keys.begin(),
                                                protected_keys.end());
  std::vector<EvictableEntry> selected;
  selected.reserve(std::min(limit, evictable_.size()));
  for (const EvictableEntry& entry : evictable_) {
    if (protected_set.find(entry.key) != protected_set.end()) {
      continue;
    }
    selected.push_back(entry);
    if (selected.size() == limit) {
      break;
    }
  }
  out.reserve(selected.size());
  for (const EvictableEntry& entry : selected) {
    const auto it = index_.find(entry.key);
    if (it == index_.end()) {
      continue;  // Unreachable: evictable_ and index_ stay in sync.
    }
    const int64_t chunk_id = it->second;
    DramChunkInfo info;
    fill_chunk_info_locked(chunk_id, entry.key, /*was_ready=*/true, info);
    remove_evictable_locked(chunk_id, entry.key);
    index_.erase(it);
    Slot& slot = slots_[static_cast<size_t>(chunk_id)];
    slot = Slot{};
    slot.state = kReserved;
    reserved_evictions_.insert(chunk_id);
    out.push_back(std::move(info));
    ++evictions_;
  }
  return out;
}

int64_t NativeDramPool::release_reserved_evictions(
    const std::vector<int64_t>& chunk_ids, bool committed) {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  std::unordered_set<int64_t> seen;
  for (const int64_t chunk_id : chunk_ids) {
    if (reserved_evictions_.find(chunk_id) == reserved_evictions_.end()) {
      throw std::invalid_argument(
          "chunk is not awaiting an eviction release");
    }
    if (!seen.insert(chunk_id).second) {
      throw std::invalid_argument("duplicate chunk id in eviction release");
    }
  }
  for (const int64_t chunk_id : chunk_ids) {
    reserved_evictions_.erase(chunk_id);
    slots_[static_cast<size_t>(chunk_id)] = Slot{};
    free_list_.push_back(chunk_id);
    if (committed) {
      ++eviction_commits_;
    } else {
      ++eviction_drops_;
    }
  }
  return static_cast<int64_t>(chunk_ids.size());
}

int64_t NativeDramPool::commit_evictions(
    const std::vector<int64_t>& chunk_ids) {
  return release_reserved_evictions(chunk_ids, /*committed=*/true);
}

int64_t NativeDramPool::drop_evictions(const std::vector<int64_t>& chunk_ids) {
  return release_reserved_evictions(chunk_ids, /*committed=*/false);
}

int64_t NativeDramPool::num_reserved_evictions() const {
  std::lock_guard<std::mutex> lock(mu_);
  return static_cast<int64_t>(reserved_evictions_.size());
}

DramCompleteStoreResult NativeDramPool::complete_store(
    const std::vector<std::string>& keys, bool success, double now) {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  DramCompleteStoreResult result;
  for (const std::string& key : keys) {
    const auto it = index_.find(key);
    if (it == index_.end()) {
      continue;
    }
    const int64_t chunk_id = it->second;
    Slot& slot = slots_[static_cast<size_t>(chunk_id)];
    if (slot.state != kWriting) {
      // Already ready (CPU manager skips `chunk.is_ready` entries too).
      continue;
    }
    if (success && !slot.invalidated) {
      slot.state = kReady;
      slot.refs = 0;
      slot.ready_time = now;
      slot.last_demand_time = now;
      slot.ever_used = false;
      add_evictable_locked(chunk_id, key);
      result.stored_keys.push_back(key);
      ++store_completed_;
    } else {
      DramChunkInfo info;
      fill_chunk_info_locked(chunk_id, key, /*was_ready=*/false, info);
      index_.erase(it);
      slot = Slot{};
      free_list_.push_back(chunk_id);
      result.removed_keys.push_back(key);
      result.removed.push_back(std::move(info));
      ++store_failed_;
    }
  }
  return result;
}

std::vector<int64_t> NativeDramPool::defer_write_release(
    const std::vector<std::string>& keys) {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  std::vector<int64_t> chunk_ids;
  chunk_ids.reserve(keys.size());
  for (const std::string& key : keys) {
    const auto it = index_.find(key);
    if (it == index_.end() ||
        slots_[static_cast<size_t>(it->second)].state != kWriting) {
      throw std::invalid_argument(
          "defer_write_release: key is not a pending write");
    }
    const int64_t chunk_id = it->second;
    Slot& slot = slots_[static_cast<size_t>(chunk_id)];
    index_.erase(it);
    slot.deferred_release = true;
    deferred_.insert(chunk_id);
    chunk_ids.push_back(chunk_id);
    ++deferred_writes_;
  }
  return chunk_ids;
}

int64_t NativeDramPool::release_deferred_write(
    const std::vector<int64_t>& chunk_ids) {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  int64_t released = 0;
  for (const int64_t chunk_id : chunk_ids) {
    const auto it = deferred_.find(chunk_id);
    if (it == deferred_.end()) {
      throw std::invalid_argument(
          "release_deferred_write: chunk is not awaiting a deferred release");
    }
    deferred_.erase(it);
    Slot& slot = slots_[static_cast<size_t>(chunk_id)];
    slot = Slot{};
    free_list_.push_back(chunk_id);
    ++released;
    ++deferred_released_;
  }
  return released;
}

// ---------------------------------------------------------------------------
// Load path
// ---------------------------------------------------------------------------

std::vector<int64_t> NativeDramPool::prepare_load(
    const std::vector<std::string>& keys) {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  std::vector<int64_t> chunk_ids;
  chunk_ids.reserve(keys.size());
  for (const std::string& key : keys) {
    const auto it = index_.find(key);
    if (it == index_.end()) {
      throw std::invalid_argument("prepare_load: key is not in the pool");
    }
    const int64_t chunk_id = it->second;
    Slot& slot = slots_[static_cast<size_t>(chunk_id)];
    if (slot.state != kReady) {
      throw std::invalid_argument("prepare_load: key is not ready for reading");
    }
    if (slot.refs == 0) {
      remove_evictable_locked(chunk_id, key);
    }
    ++slot.refs;
    chunk_ids.push_back(chunk_id);
  }
  return chunk_ids;
}

DramCompleteLoadResult NativeDramPool::complete_load(
    const std::vector<std::string>& keys) {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  DramCompleteLoadResult result;
  for (const std::string& key : keys) {
    const auto it = index_.find(key);
    if (it == index_.end()) {
      throw std::invalid_argument("complete_load: key is not in the pool");
    }
    const int64_t chunk_id = it->second;
    Slot& slot = slots_[static_cast<size_t>(chunk_id)];
    if (slot.refs <= 0) {
      throw std::invalid_argument("complete_load: key has no references");
    }
    --slot.refs;
    if (slot.refs > 0) {
      continue;
    }
    if (slot.invalidated) {
      DramChunkInfo info;
      fill_chunk_info_locked(chunk_id, key, /*was_ready=*/true, info);
      index_.erase(it);
      slot = Slot{};
      free_list_.push_back(chunk_id);
      result.removed_keys.push_back(key);
      result.removed.push_back(std::move(info));
      ++invalidations_;
    } else {
      add_evictable_locked(chunk_id, key);
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Invalidation / removal / demand
// ---------------------------------------------------------------------------

DramInvalidateResult NativeDramPool::invalidate(
    const std::vector<std::string>& keys) {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  DramInvalidateResult result;
  for (const std::string& key : keys) {
    const auto it = index_.find(key);
    if (it == index_.end()) {
      continue;
    }
    const int64_t chunk_id = it->second;
    Slot& slot = slots_[static_cast<size_t>(chunk_id)];
    if (slot.invalidated) {
      continue;
    }
    if (slot.state == kReady && slot.refs == 0) {
      DramChunkInfo info;
      fill_chunk_info_locked(chunk_id, key, /*was_ready=*/true, info);
      remove_evictable_locked(chunk_id, key);
      index_.erase(it);
      slot = Slot{};
      free_list_.push_back(chunk_id);
      result.removed_keys.push_back(key);
      result.removed.push_back(std::move(info));
      ++invalidations_;
    } else {
      slot.invalidated = true;
    }
  }
  return result;
}

DramInvalidateResult NativeDramPool::remove(
    const std::vector<std::string>& keys) {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  DramInvalidateResult result;
  for (const std::string& key : keys) {
    const auto it = index_.find(key);
    if (it == index_.end()) {
      continue;
    }
    const int64_t chunk_id = it->second;
    Slot& slot = slots_[static_cast<size_t>(chunk_id)];
    DramChunkInfo info;
    fill_chunk_info_locked(chunk_id, key, slot.state == kReady, info);
    if (slot.in_evictable) {
      remove_evictable_locked(chunk_id, key);
    }
    index_.erase(it);
    slot = Slot{};
    free_list_.push_back(chunk_id);
    result.removed_keys.push_back(key);
    result.removed.push_back(std::move(info));
  }
  return result;
}

std::vector<DramDemandInfo> NativeDramPool::on_demand(
    const std::vector<std::string>& keys, double at) {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  std::vector<DramDemandInfo> newly_used;
  for (const std::string& key : keys) {
    const auto it = index_.find(key);
    if (it == index_.end()) {
      continue;
    }
    Slot& slot = slots_[static_cast<size_t>(it->second)];
    if (slot.state != kReady || at < slot.ready_time) {
      continue;
    }
    ++demands_;
    slot.last_demand_time = std::max(slot.last_demand_time, at);
    if (!slot.ever_used) {
      slot.ever_used = true;
      ++first_demands_;
      newly_used.push_back(DramDemandInfo{key, slot.ready_time});
    }
  }
  return newly_used;
}

// ---------------------------------------------------------------------------
// Reset / shutdown / stats
// ---------------------------------------------------------------------------

void NativeDramPool::reset() {
  std::lock_guard<std::mutex> lock(mu_);
  check_open_locked();
  if (!deferred_.empty()) {
    throw std::runtime_error(
        "reset: deferred-release chunks are still outstanding");
  }
  if (!reserved_evictions_.empty()) {
    throw std::runtime_error(
        "reset: reserved evictions are still outstanding");
  }
  for (int64_t chunk_id = 0; chunk_id < num_allocated_; ++chunk_id) {
    slots_[static_cast<size_t>(chunk_id)] = Slot{};
  }
  index_.clear();
  free_list_.clear();
  evictable_.clear();
  request_ranks_.clear();
  deferred_.clear();
  reserved_evictions_.clear();
  num_allocated_ = 0;
  next_rank_ = 0;
}

void NativeDramPool::shutdown() {
  std::lock_guard<std::mutex> lock(mu_);
  closed_ = true;
}

bool NativeDramPool::closed() const {
  std::lock_guard<std::mutex> lock(mu_);
  return closed_;
}

DramStats NativeDramPool::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  DramStats s;
  s.num_chunks = num_chunks_;
  s.chunk_bytes = chunk_bytes_;
  s.region_ptr = static_cast<int64_t>(region_ptr_);
  s.num_allocated = num_allocated_;
  s.free_list_size = static_cast<int64_t>(free_list_.size());
  s.free_chunks =
      num_chunks_ - num_allocated_ + static_cast<int64_t>(free_list_.size());
  s.evictable_chunks = static_cast<int64_t>(evictable_.size());
  s.deferred_release_chunks = static_cast<int64_t>(deferred_.size());
  s.reserved_eviction_chunks =
      static_cast<int64_t>(reserved_evictions_.size());
  s.resident_chunks = num_allocated_ - static_cast<int64_t>(free_list_.size());
  s.request_ranks = static_cast<int64_t>(request_ranks_.size());
  s.next_rank = next_rank_;
  s.closed = closed_;

  int64_t writing = 0;
  for (const auto& entry : index_) {
    const Slot& slot = slots_[static_cast<size_t>(entry.second)];
    if (slot.state == kReady) {
      ++s.ready_chunks;
      if (slot.refs > 0) {
        ++s.pinned_chunks;
      }
    } else if (slot.state == kWriting) {
      ++writing;
    }
  }
  s.write_pending_chunks = writing + s.deferred_release_chunks;
  s.used_chunks = s.resident_chunks - s.evictable_chunks;

  s.lookups = lookups_;
  s.hits = hits_;
  s.misses = misses_;
  s.store_inserts = store_inserts_;
  s.store_completed = store_completed_;
  s.store_failed = store_failed_;
  s.evictions = evictions_;
  s.eviction_commits = eviction_commits_;
  s.eviction_drops = eviction_drops_;
  s.invalidations = invalidations_;
  s.deferred_writes = deferred_writes_;
  s.deferred_released = deferred_released_;
  s.demands = demands_;
  s.first_demands = first_demands_;
  return s;
}

}  // namespace vllm_native_kv
