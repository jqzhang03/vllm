// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// P2 prototype: C++ logical GPU block pool for the single-group Qwen3
// FullAttention contract frozen by tests/v1/core/test_block_pool_trace.py.
//
// This header is intentionally independent of torch and of the existing
// fs_io_C target: csrc/native_kv_block_pool_py.cpp builds a separate
// native_kv_block_pool_C extension module so experiments can keep using the
// Python BlockPool while the prototype is evaluated.  It is NOT wired into
// the production Scheduler/KVCacheManager/Coordinator path.
//
// The pool owns only metadata: block ids 0..num_blocks-1, reference counts,
// the free queue, the prefix-cache hash index and an ordered outbox of state
// transitions.  GPU tensors, CUDA copies, request bookkeeping and KV event
// payloads (which need Python Request metadata) stay in Python.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vllm_native_kv {

// Ordered state-transition records.  Python drains them with take_outbox()
// and turns them into vllm KVCacheEvent objects (BlockStored, BlockRemoved,
// AllBlocksCleared) or metrics callbacks in the same order.
enum class OutboxKind : uint8_t {
  // A block was popped from the free queue and ref_cnt 0 -> 1.
  kAllocated = 0,
  // A block's cached hash entry was removed (allocation or explicit evict).
  kEvicted = 1,
  // touch() incremented a block's ref_cnt.
  kAccessed = 2,
  // One hash key was removed from the prefix index for kHashRemoved.block_id.
  kHashRemoved = 3,
  // One hash key was inserted for kHashStored.block_id inside a cache_full
  // batch.  A BlockStored event is emitted for the whole batch.
  kHashStored = 4,
  // reset_prefix_cache() cleared the index and all block hashes.
  kAllBlocksCleared = 5,
};

struct OutboxRecord {
  OutboxKind kind = OutboxKind::kAllocated;
  int32_t block_id = -1;
  // kHashRemoved / kHashStored: raw BlockHash bytes (without group suffix).
  std::string hash;
  // kHashStored: raw BlockHash of the parent block (hashes[num_cached - 1]).
  std::string parent_hash;
  bool has_parent = false;
  // kHashRemoved / kHashStored: kv cache group id (always 0 in this prototype).
  int32_t group_idx = 0;
  int32_t block_size = 0;
  // kHashStored: prefix tokens covered by this block's full-block hash.
  int64_t num_hash_tokens = 0;
  // kHashStored: one batch_id per cache_full_blocks() call, batch_index in
  // stored order and batch_size == number of stored hashes in that call.
  int64_t batch_id = 0;
  int32_t batch_index = 0;
  int32_t batch_size = 0;
};

struct BlockHashEntry {
  // Block ids for one hash key: primary first, duplicates in insertion order.
  // Pop of ids[0] promotes ids[1]; keys are never de-duplicated.
  std::vector<int32_t> ids;
};

struct NativeBlockInfo {
  int32_t block_id = 0;
  int32_t ref_cnt = 0;
  bool is_null = false;
  bool in_free_queue = false;
  bool has_hash = false;
  std::string hash;
  int64_t hash_num_tokens = 0;
  bool unmaterialized = false;
  bool writable = false;
};

class NativeBlockPool {
 public:
  // Qwen3 single-group contract configuration:
  //   block_size == hash_block_size, num_hash_lookahead_tokens == 0,
  //   enable_caching == true.  group 0 is the only supported KV cache group.
  // Throws std::invalid_argument for an unsupported basic configuration.
  NativeBlockPool(int32_t num_blocks, int32_t block_size, int32_t hash_block_size,
                  bool enable_caching, bool enable_kv_cache_events,
                  int32_t num_hash_lookahead_tokens, std::string medium);
  ~NativeBlockPool() = default;

  NativeBlockPool(const NativeBlockPool&) = delete;
  NativeBlockPool& operator=(const NativeBlockPool&) = delete;

  // ---- configuration / counters ----
  int32_t num_blocks() const { return num_blocks_; }
  int32_t block_size() const { return block_size_; }
  int32_t hash_block_size() const { return hash_block_size_; }
  int32_t num_hash_lookahead_tokens() const { return num_hash_lookahead_tokens_; }
  bool enable_caching() const { return enable_caching_; }
  bool enable_kv_cache_events() const { return enable_kv_cache_events_; }
  const std::string& medium() const { return medium_; }
  int32_t group_idx() const { return 0; }

  int32_t get_num_free_blocks() const { return num_free_; }
  // Leading uncached free blocks a fresh allocation would pop, capped at limit.
  int32_t get_num_uncached_free_blocks(int32_t limit) const;
  // 1 - free / (num_blocks - 1); 0.0 when only the null block exists.
  double get_usage() const;

  // ---- mutations (mirror BlockPool public operations on block ids) ----
  // Pop n blocks from the free-queue head, in order.  Cached blocks that are
  // popped are evicted first (BlockRemoved outbox records in pop order).
  // Throws std::invalid_argument("Cannot get N free blocks from the pool").
  std::vector<int32_t> get_new_blocks(int32_t n);

  // Cache full blocks [num_cached_blocks, num_full_blocks) using the raw
  // BlockHash list `hashes` (one entry per request block, length >=
  // num_full_blocks).  A new block gets hash_num_tokens == (i+1)*block_size.
  // An already-hashed block removes its old hash before re-inserting (only
  // legal when its old hash covered fewer tokens).  materialized=False marks
  // new blocks unmaterialized until new_step_starts().
  void cache_full_blocks(const std::vector<int32_t>& block_ids,
                         const std::vector<std::string>& hashes,
                         int32_t num_cached_blocks, int32_t num_full_blocks,
                         int32_t block_size, int32_t group_idx,
                         bool materialized);

  // Primary block id for the hash key, or -1 on a miss.
  int32_t get_cached_block(const std::string& hash) const;
  // Primary block ids for the longest cached prefix of `hashes` (stops at the
  // first miss).  Mirrors FullAttentionManager.find_longest_cache_hit phase 1.
  std::vector<int32_t> lookup_prefix(const std::vector<std::string>& hashes) const;

  // Increment ref counts; ref_cnt 0 -> 1 removes the block from the free queue.
  void touch(const std::vector<int32_t>& block_ids);

  // Decrement ref counts.  Blocks reaching 0 are prepended when uncached (or
  // evict_first), appended when cached: LIFO reuse vs LRU eviction.
  void free_blocks(const std::vector<int32_t>& ordered_block_ids,
                   bool evict_first);

  // Remove the cached hash of each block id (in the given order) without
  // touching ref counts or free-queue membership.  Blocks with ref_cnt > 0
  // stay allocated; they simply lose their prefix-cache entry.
  void evict_blocks(const std::vector<int32_t>& block_ids);

  // Mark all blocks cached in prior steps as materialized.
  void new_step_starts();

  // Succeeds only when the null block is the sole used block.  Clears the hash
  // index, every block's hash and the unmaterialized set, keeps the free-queue
  // order and emits kAllBlocksCleared.  A failed reset is a strict no-op.
  bool reset_prefix_cache();

  // Drain ordered state-transition records (see OutboxKind).  A cache_full
  // batch's kHashStored records are appended after any kHashRemoved records
  // emitted while re-hashing blocks in the same call.
  std::vector<OutboxRecord> take_outbox();

  // ---- parity / introspection surface ----
  // Free-queue block ids in eviction order (head first; null never present).
  std::vector<int32_t> free_order() const;
  // [[block_id, ref_cnt], ...] for non-null blocks with ref_cnt > 0, by id.
  std::vector<std::pair<int32_t, int32_t>> refs() const;
  // Prefix index: (hash, [primary, duplicate ids in insertion order]), sorted
  // by primary block id for stable snapshots.
  std::vector<std::pair<std::string, std::vector<int32_t>>> hash_index() const;
  // Non-null unmaterialized block ids in ascending block id order.
  std::vector<int32_t> unmaterialized_ids() const;

  int32_t ref_count(int32_t block_id) const;
  bool is_block_unmaterialized(int32_t block_id) const;
  bool is_block_writable(int32_t block_id) const;
  NativeBlockInfo block_info(int32_t block_id) const;

 private:
  void check_block_id(int32_t block_id) const;

  // Intrusive doubly-linked free queue over block ids.  head_ / tail_ are -1
  // when empty; every queued block has in_free == true and ref_cnt == 0.
  int32_t pop_front_internal();
  void push_front(int32_t block_id);
  void push_back(int32_t block_id);
  void remove_from_free(int32_t block_id);

  // Remove hash key -> block_id from the index, promoting the oldest duplicate
  // when the primary is popped.  Returns true if the entry existed.
  bool pop_hash_entry(const std::string& hash, int32_t block_id);
  // Remove a block's cached hash, reset its hash metadata and append
  // kEvicted + kHashRemoved outbox records when an entry was actually removed.
  bool evict_block_hash(int32_t block_id);

  int32_t num_blocks_ = 0;
  int32_t block_size_ = 0;
  int32_t hash_block_size_ = 0;
  bool enable_caching_ = false;
  bool enable_kv_cache_events_ = false;
  int32_t num_hash_lookahead_tokens_ = 0;
  std::string medium_;

  struct BlockState {
    int32_t ref_cnt = 0;
    bool is_null = false;
    bool in_free = false;
    bool has_hash = false;
    bool unmaterialized = false;
    std::string hash;
    int64_t hash_num_tokens = 0;
    int32_t prev = -1;
    int32_t next = -1;
  };

  std::vector<BlockState> blocks_;
  std::unordered_map<std::string, BlockHashEntry> cache_;
  std::vector<OutboxRecord> outbox_;
  int64_t next_batch_id_ = 0;

  int32_t head_ = -1;
  int32_t tail_ = -1;
  int32_t num_free_ = 0;
};

}  // namespace vllm_native_kv
