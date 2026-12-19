// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Native DRAM primary-tier bookkeeping for the tiering KV offloading engine.
//
// The pool owns everything the Python CPU primary tier keeps in its
// CPUOffloadingManager / LRUCachePolicy pair: the slot pool (fresh high-water
// allocation plus a LIFO free list), the key index, reference counts, the LRU
// eviction order (request-rank based, matching LRUCachePolicy), write-pending
// state, invalidation and deferred write releases.
//
// It deliberately does not move bytes.  Chunk ids index the rows of the
// existing SharedOffloadRegion mmap; the existing GPU<->DRAM CUDA copy stream
// keeps working on those ids.  The engine is independent of PyTorch and of the
// vLLM Python package; `native_kv_dram_py.cpp` is the only translation layer.

#pragma once

#include <Python.h>

#include <cstdint>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vllm_native_kv {

// State reported by lookup_state(), mirroring CPUOffloadingManager.lookup():
//   kMiss          -> LookupResult.MISS
//   kHit           -> LookupResult.HIT
//   kWritePending  -> LookupResult.HIT_PENDING
//   kInvalidated   -> LookupResult.MISS (and is_invalidated(key) is True)
enum DramLookupState : int {
  kDramMiss = 0,
  kDramHit = 1,
  kDramWritePending = 2,
  kDramInvalidated = 3,
};

// Details of one chunk that left the cache.  Timestamps are in the caller's
// clock domain (the Python manager passes time.monotonic()), so the adapter can
// emit the CPU lifetime / idle-before-evict histograms without reading a
// different clock.
struct DramChunkInfo {
  std::string key;
  int64_t chunk_id = 0;
  double ready_time = 0.0;
  double last_demand_time = 0.0;
  bool ever_used = false;
  // False for a chunk removed while it was still write-pending (a failed
  // store, invalidation of a pending write, or a deferred release).
  bool was_ready = false;
};

struct DramPrepareStoreResult {
  std::vector<int64_t> chunk_ids;
  std::vector<std::string> evicted_keys;
  std::vector<DramChunkInfo> evicted;
};

struct DramCompleteLoadResult {
  std::vector<std::string> removed_keys;
  std::vector<DramChunkInfo> removed;
};

struct DramCompleteStoreResult {
  std::vector<std::string> stored_keys;
  std::vector<std::string> removed_keys;
  std::vector<DramChunkInfo> removed;
};

struct DramInvalidateResult {
  std::vector<std::string> removed_keys;
  std::vector<DramChunkInfo> removed;
};

struct DramDemandInfo {
  std::string key;
  double ready_time = 0.0;
};

struct DramStats {
  // Static layout facts.
  int64_t num_chunks = 0;
  int64_t chunk_bytes = 0;
  int64_t region_ptr = 0;

  // Residency snapshot.
  int64_t num_allocated = 0;
  int64_t free_chunks = 0;
  int64_t free_list_size = 0;
  int64_t evictable_chunks = 0;
  int64_t write_pending_chunks = 0;
  int64_t deferred_release_chunks = 0;
  // Slots retained as LRU eviction victims while they are demoted (removed
  // from the key index and the evictable set, held out of the free pool).
  int64_t reserved_eviction_chunks = 0;
  int64_t resident_chunks = 0;
  int64_t used_chunks = 0;
  int64_t ready_chunks = 0;
  int64_t pinned_chunks = 0;

  // Recency bookkeeping snapshot.
  int64_t request_ranks = 0;
  int64_t next_rank = 0;

  bool closed = false;

  // Cumulative diagnostics (not reset by reset()).
  uint64_t lookups = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t store_inserts = 0;
  uint64_t store_completed = 0;
  uint64_t store_failed = 0;
  uint64_t evictions = 0;
  uint64_t eviction_commits = 0;
  uint64_t eviction_drops = 0;
  uint64_t invalidations = 0;
  uint64_t deferred_writes = 0;
  uint64_t deferred_released = 0;
  uint64_t demands = 0;
  uint64_t first_demands = 0;
};

// Fixed-capacity DRAM slot pool with CPUOffloadingManager(LRU) semantics.
//
// Threading: all public methods lock an internal mutex, so the pool is safe to
// call from multiple Python threads (the tiering manager still serializes most
// operations under its own lock).  No method blocks on I/O.
class NativeDramPool {
 public:
  // `region_ptr` is the base address of the SharedOffloadRegion mmap (metadata
  // only; the pool never dereferences it).  `num_chunks` is the number of
  // addressable rows; row `c` lives at `region_ptr + c * chunk_bytes`.
  NativeDramPool(uint64_t region_ptr, int64_t num_chunks, int64_t chunk_bytes);
  ~NativeDramPool();

  NativeDramPool(const NativeDramPool&) = delete;
  NativeDramPool& operator=(const NativeDramPool&) = delete;

  DramLookupState lookup_state(const std::string& key) const;
  bool lookup(const std::string& key) const;
  std::vector<DramLookupState> lookup_many(
      const std::vector<std::string>& keys) const;

  // None when the key is not resident, otherwise whether it can be evicted now
  // (ready and ref_cnt == 0).  Mirrors CPUOffloadingManager.is_evictable().
  std::optional<bool> is_evictable(const std::string& key) const;
  bool is_invalidated(const std::string& key) const;

  // Capacity queries (same formulas as CPUOffloadingManager).
  //   get_num_available_chunks = free + evictable
  int64_t get_num_available_chunks() const;
  int64_t num_free() const;
  int64_t num_evictable() const;
  int64_t num_write_pending() const;
  int64_t num_deferred_release() const;
  int64_t num_resident() const;

  // LRUCachePolicy.on_request_access(): raise the rank of resident keys to
  // (request_rank, -position) when strictly greater.  `positions` may be empty
  // (all None) or have one entry per key; a negative position means "no
  // position" and is skipped, matching the Python policy.
  void on_request_access(const std::vector<std::string>& keys,
                         const std::string& req_id,
                         const std::vector<int64_t>& positions);

  // Allocate slots for `keys` (all missing, unique), evicting LRU unpinned
  // ready chunks first when free capacity is insufficient.  `protected_keys`
  // are never evicted (the offer's own keys, plus a drain's inserted keys).
  // Returns nullopt, making no changes, when the eviction cannot be satisfied.
  // Chunk ids are fresh ids ascending first and reused ids from the LIFO free
  // list afterwards; evictions are appended to the free list in LRU order,
  // matching CPUOffloadingManager._allocate_chunks / _prepare_store.
  // `allow_eviction=false` never selects victims: the call returns nullopt
  // when the offer does not fit in the free slots.
  std::optional<DramPrepareStoreResult> prepare_store(
      const std::vector<std::string>& keys, const std::string& req_id,
      const std::vector<int64_t>& positions,
      const std::vector<std::string>& protected_keys,
      bool allow_eviction = true);

  // Atomically select up to `max_count` LRU evictable chunks (skipping
  // `protected_keys`), remove them from the key index and the evictable set,
  // and retain their slots as eviction victims.  A reserved slot stays out of
  // the free pool and out of the evictable set until commit_evictions() or
  // drop_evictions() releases it, so a concurrent pin or allocation can never
  // take it.  Returns the retained chunks in LRU order.
  std::vector<DramChunkInfo> reserve_evictions(
      int64_t max_count, const std::vector<std::string>& protected_keys);

  // Release reserved eviction slots to the free pool.  commit_evictions()
  // records a victim whose SSD copy is available; drop_evictions() records a
  // discarded copy (failed/not-accepted/cancelled demotion).  Both return the
  // number of slots released.
  int64_t commit_evictions(const std::vector<int64_t>& chunk_ids);
  int64_t drop_evictions(const std::vector<int64_t>& chunk_ids);
  int64_t num_reserved_evictions() const;

  // Pin ready chunks (CPUOffloadingManager._prepare_load).  Throws
  // std::invalid_argument for a missing or not-ready key.
  std::vector<int64_t> prepare_load(const std::vector<std::string>& keys);

  // Unpin chunks; an invalidated chunk that reaches ref_cnt 0 is removed
  // (CPUOffloadingManager.complete_load).
  DramCompleteLoadResult complete_load(const std::vector<std::string>& keys);

  // Complete a store: WRITING -> READY (evictable) on success, or remove it on
  // failure / invalidation.  `now` is the ready time for a stored chunk.
  DramCompleteStoreResult complete_store(const std::vector<std::string>& keys,
                                         bool success, double now);

  // Fail pending writes while holding their chunks out of the free pool until
  // release_deferred_write() (CPUPrimaryTierOffloadingManager).
  std::vector<int64_t> defer_write_release(
      const std::vector<std::string>& keys);
  int64_t release_deferred_write(const std::vector<int64_t>& chunk_ids);

  // Drop keys: unpinned chunks are removed now, pinned ones are marked
  // invalidated and removed when their last reference is released.
  DramInvalidateResult invalidate(const std::vector<std::string>& keys);

  // Unconditional removal of indexed keys (cleanup helper; frees chunks now).
  DramInvalidateResult remove(const std::vector<std::string>& keys);

  // Record demand at caller time `at`; returns the keys demanded for the first
  // time (for the time-to-first-demand histogram).
  std::vector<DramDemandInfo> on_demand(const std::vector<std::string>& keys,
                                        double at);

  // Finish a request: drop its provisional request rank, then refresh recency
  // for `keys_tail_to_head` (each gets a fresh (next_rank, 0) rank, so the last
  // key listed ends up most recent).  Mirrors LRUCachePolicy.on_request_finished.
  void on_request_finished(const std::string& req_id,
                           const std::vector<std::string>& keys_tail_to_head);

  // Clear all residency and recency state (slot ids restart at 0).  Throws
  // std::runtime_error while deferred-release chunks are outstanding.
  void reset();

  // Stop accepting work.  Idempotent; resident state is left for stats().
  void shutdown();
  bool closed() const;

  DramStats stats() const;

 private:
  enum SlotState : uint8_t {
    kFree = 0,
    kWriting = 1,
    kReady = 2,
    kReserved = 3,
  };

  struct Slot {
    SlotState state = kFree;
    bool invalidated = false;
    bool ever_used = false;
    bool deferred_release = false;
    bool in_evictable = false;
    int32_t refs = 0;
    int64_t rank1 = 0;
    int64_t rank2 = 0;
    double ready_time = 0.0;
    double last_demand_time = 0.0;
  };

  struct EvictableEntry {
    int64_t rank1;
    int64_t rank2;
    std::string key;
  };

  struct EvictableLess {
    bool operator()(const EvictableEntry& a,
                    const EvictableEntry& b) const noexcept;
  };

  void check_open_locked() const;
  int64_t get_request_rank_locked(const std::string& req_id);
  void set_rank_locked(int64_t chunk_id, const std::string& key, int64_t rank1,
                       int64_t rank2);
  void add_evictable_locked(int64_t chunk_id, const std::string& key);
  void remove_evictable_locked(int64_t chunk_id, const std::string& key);
  void fill_chunk_info_locked(int64_t chunk_id, const std::string& key,
                              bool was_ready, DramChunkInfo& out) const;
  int64_t release_reserved_evictions(const std::vector<int64_t>& chunk_ids,
                                     bool committed);

  mutable std::mutex mu_;
  bool closed_ = false;

  int64_t num_chunks_ = 0;
  int64_t chunk_bytes_ = 0;
  uint64_t region_ptr_ = 0;
  int64_t num_allocated_ = 0;
  int64_t next_rank_ = 0;

  std::vector<Slot> slots_;
  std::unordered_map<std::string, int64_t> index_;
  std::vector<int64_t> free_list_;
  std::set<EvictableEntry, EvictableLess> evictable_;
  std::unordered_map<std::string, int64_t> request_ranks_;
  // Chunks of failed promotions whose free-pool release is deferred.  Their
  // slots stay in state kWriting until release_deferred_write().
  std::unordered_set<int64_t> deferred_;
  // Slots retained as LRU eviction victims for demotion (state kReserved).
  std::unordered_set<int64_t> reserved_evictions_;

  // Cumulative diagnostics.  The lookup counters are updated from const
  // lookup methods, so they are mutable under the same mutex.
  mutable uint64_t lookups_ = 0;
  mutable uint64_t hits_ = 0;
  mutable uint64_t misses_ = 0;
  uint64_t store_inserts_ = 0;
  uint64_t store_completed_ = 0;
  uint64_t store_failed_ = 0;
  uint64_t evictions_ = 0;
  uint64_t eviction_commits_ = 0;
  uint64_t eviction_drops_ = 0;
  uint64_t invalidations_ = 0;
  uint64_t deferred_writes_ = 0;
  uint64_t deferred_released_ = 0;
  uint64_t demands_ = 0;
  uint64_t first_demands_ = 0;
};

}  // namespace vllm_native_kv

// Add `NativeDramPool` to the fs_io_C module.  Returns 0 on success and -1
// with a Python exception set on failure.
int native_kv_dram_init_module(PyObject* module);
