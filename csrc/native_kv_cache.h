// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Native KV cache engine: a fixed-capacity, slot-addressed cache that owns the
// SSD tier bookkeeping (key index, byte quota, LRU, reference protection,
// bounded read/write job queues) and performs the block I/O on its own worker
// threads.  Bytes are stored in the exact order they appear in the DRAM staging
// chunk, so one chunk is one contiguous slot (no per-layer translation).
//
// The engine is deliberately independent of PyTorch and of the vLLM Python
// package; `native_kv_cache_py.cpp` is the only translation layer.

#pragma once

#include <Python.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace vllm_native_kv {

// Mirrors Task.md: one GPU block maps to one offload chunk in the first
// version.  Reading/writing a chunk always transfers `slot_bytes` bytes.
struct JobItem {
  std::string key;
  int32_t slot;
  uint64_t generation;
  int32_t chunk_id;
};

// Per-submitted-key result of a store job.  A key ends up READY either because
// this job wrote it (kPublished), because a READY copy already existed
// (kReplica), or because it followed an in-flight write that published
// (kInflightDuplicate).  Everything else is kFailed: a short write, an invalid
// chunk, an insufficient-capacity rejection, a duplicate whose original write
// failed, or an entry not reached after an earlier failure.
enum class StoreOutcome : uint8_t {
  kPublished = 0,
  kReplica = 1,
  kInflightDuplicate = 2,
  kFailed = 3,
};

struct FinishedJob {
  int64_t job_id = 0;
  bool is_load = false;
  bool success = false;
  // Keys (subset of the job's keys) whose bytes made it to their destination.
  // For a successful job this is all of the job's keys; for a failed load it is
  // the prefix that loaded before the first bad chunk (matches the filesystem
  // tier's partial-success contract).
  std::vector<std::string> successful_keys;
  // Store jobs only: one outcome per submitted key, in submission order.
  // Empty for load jobs.
  std::vector<StoreOutcome> store_outcomes;
  // Keys evicted from the SSD index to make room for this store job, in LRU
  // order.
  std::vector<std::string> evicted_keys;
  // Actual bytes transferred: bytes read for a load (including chunks read
  // past a failed gap on the parallel path), newly published bytes for a store.
  // Zero for every job that performed no I/O, including deduplicated stores.
  int64_t transfer_bytes = 0;
  // Seconds the job's own worker spent moving bytes (start -> its last write
  // or read).  A deduplicated store does no I/O itself and reports 0 here:
  // time it spent following another job's publish is `wait_time` instead.
  double transfer_time = 0.0;
  // Seconds the job waited between submit() and being picked by a worker.
  // Zero for a job that never entered a worker queue (deduplicated store).
  double queue_time = 0.0;
  // Seconds a store job spent waiting for an in-flight duplicate's writer to
  // publish or fail its keys: from its own writes ending (or from submit() for
  // a job with no writes of its own) until all followed keys settled.  Always
  // 0 for loads and for store jobs without in-flight duplicates.
  double wait_time = 0.0;
  // `time.monotonic()`-compatible wall clock (CLOCK_MONOTONIC) at completion.
  double finished_at = 0.0;
};

struct EngineStats {
  // Static layout facts.
  int64_t num_slots = 0;
  int64_t slot_bytes = 0;
  int64_t slot_stride = 0;
  int64_t capacity_bytes = 0;
  int64_t file_size_bytes = 0;
  int64_t region_chunks = 0;
  int read_threads = 0;
  int write_threads = 0;
  int max_inflight_jobs = 0;
  bool use_o_direct = false;
  bool o_direct_supported = false;
  int o_direct_requested = -1;
  bool preallocated = false;
  bool closed = false;
  bool paused_reads = false;
  bool paused_writes = false;
  int last_errno = 0;

  // Residency snapshot.
  int64_t ready_slots = 0;
  int64_t writing_slots = 0;
  int64_t pinned_slots = 0;
  int64_t free_slots = 0;
  int64_t resident_bytes = 0;

  // Queue snapshot.
  int64_t inflight_read_jobs = 0;
  int64_t inflight_write_jobs = 0;
  int64_t queued_read_jobs = 0;
  int64_t queued_write_jobs = 0;
  int64_t pending_read_jobs = 0;
  int64_t pending_write_jobs = 0;

  // Monotonic counters.
  uint64_t lookups = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t store_jobs = 0;
  uint64_t load_jobs = 0;
  uint64_t completed_jobs = 0;
  uint64_t failed_jobs = 0;
  uint64_t store_bytes = 0;
  uint64_t load_bytes = 0;
  uint64_t duplicate_writes = 0;
  uint64_t evictions = 0;
  uint64_t short_reads = 0;
  uint64_t short_writes = 0;
  uint64_t io_errors = 0;
  uint64_t queue_rejections = 0;
  uint64_t read_batches_dispatched = 0;
  uint64_t read_batches_completed = 0;
  uint64_t read_batches_cancelled = 0;
  uint64_t cancelled_read_jobs = 0;

  // Bounded intra-job parallel read snapshot.
  int64_t parallel_read_jobs = 0;
  int64_t queued_read_tasks = 0;
  int64_t running_read_tasks = 0;
  // Sub-batch chunks/bytes dispatched but not yet finished (queued + running).
  int64_t inflight_read_chunks = 0;
  int64_t inflight_read_bytes = 0;
  int64_t peak_inflight_read_chunks = 0;
  int64_t peak_inflight_read_bytes = 0;
};

// Fixed-capacity SSD slot cache.
//
// Threading: all public methods are safe to call from one or more Python
// threads; I/O is performed by `read_threads` + `write_threads` internal
// worker threads so submit_* never blocks on device I/O.
class NativeKVEngine {
 public:
  // `region_ptr` is the base address of the DRAM staging region: a contiguous
  // array of `region_chunks` rows of `chunk_bytes` bytes.  `chunk_bytes` must
  // equal `slot_bytes`.  `use_o_direct`: -1 auto-probe, 0 buffered, 1 prefer
  // O_DIRECT (falls back to buffered when the filesystem rejects it).
  // `test_fail_thread_start_at` is a test hook: when non-negative, the
  // constructor throws instead of starting that zero-based worker thread.
  NativeKVEngine(const std::string& path, int64_t num_slots, int64_t slot_bytes,
                 uint64_t region_ptr, int64_t region_chunks,
                 int64_t chunk_bytes, int read_threads, int write_threads,
                 int max_inflight_jobs, int use_o_direct, int64_t alignment,
                 int test_fail_thread_start_at = -1,
                 int read_parallel_min_chunks = 0,
                 int read_sub_batch_chunks = 32,
                 int read_max_parallel_batches = 2,
                 int64_t read_max_inflight_chunks = 0,
                 int64_t read_max_inflight_bytes = 0,
                 int read_congestion_min_jobs = 0);
  ~NativeKVEngine();

  NativeKVEngine(const NativeKVEngine&) = delete;
  NativeKVEngine& operator=(const NativeKVEngine&) = delete;

  bool lookup(const std::string& key);
  std::vector<bool> lookup_many(const std::vector<std::string>& keys);
  // Same predicate as lookup() but without touching lookup/hit/miss counters.
  // Used by the tier's reload-policy lookahead, which must not inflate the
  // lookup metrics of the scheduler's own prefix walk.
  std::vector<bool> probe_many(const std::vector<std::string>& keys);

  // Submit a store (DRAM -> SSD) or load (SSD -> DRAM) job.  Returns false when
  // the direction's in-flight job budget (jobs submitted but not yet polled) is
  // full; the caller must then synthesize the failure itself.  Invalid chunk
  // ids produce a failed completion rather than an exception.
  bool submit_store(int64_t job_id, std::vector<std::string> keys,
                    std::vector<int64_t> chunk_ids);
  bool submit_load(int64_t job_id, std::vector<std::string> keys,
                   std::vector<int64_t> chunk_ids);

  // Cancel an unfinished load job.  Stops dispatching its remaining
  // sub-batches and drops queued ones; already-running sub-batches finish and
  // the job's single FinishedJob reports success=false with the contiguous
  // prefix read so far.  Returns false for an unknown, finished (late) or
  // duplicate cancel.
  bool cancel_load(int64_t job_id);

  // Remove and return every finished job since the last call.  Decrements the
  // direction's in-flight job budget, allowing new submits.
  std::vector<FinishedJob> poll_finished();

  // Block until no submitted job is queued or executing.  Completions remain
  // in the finished queue for poll_finished().  timeout_s < 0 waits forever.
  bool drain(double timeout_s);

  // Drop the key index without truncating the file.  Requires no active I/O.
  void clear_index();

  // Adopt pre-existing on-disk slot contents into the key index without I/O.
  // keys and slots must have equal length, keys unique, slots unique and in
  // [0, num_slots).  Each slot must currently be free (kFree, not in LRU, no
  // refs) and each key must not already be indexed.  On success: slot.state
  // = kReady, invalid=false, key set, generation++, free-list entry removed,
  // slot appended to the LRU in argument order (oldest first), index_[key] =
  // slot.  Validates everything before mutating anything; returns true on
  // success, false (no changes) on invalid input.  Throws std::runtime_error
  // when the engine is shut down.
  bool adopt_ready(const std::vector<std::string>& keys,
                   const std::vector<int64_t>& slots);

  // Diagnostics used by deterministic concurrency tests: while paused, workers
  // do not start queued jobs of that direction.
  void set_io_paused(bool pause_reads, bool pause_writes);
  // Diagnostics used by deterministic concurrency tests: delay the start of
  // one sub-batch (job_id, zero-based batch_index) by `seconds`.  One-shot.
  void set_read_batch_delay(int64_t job_id, size_t batch_index, double seconds);

  // Stop accepting work, let queued jobs finish, join workers, close the file.
  // Idempotent.
  void shutdown();

  EngineStats stats() const;
  const std::string& path() const { return path_; }
  bool closed() const;

 private:
  enum SlotState : uint8_t { kFree = 0, kWriting = 1, kReady = 2 };

  struct Slot {
    SlotState state = kFree;
    bool invalid = false;
    bool in_lru = false;
    uint32_t refs = 0;
    uint64_t generation = 0;
    std::string key;
    std::list<int>::iterator lru_it;
  };

  struct Job;

  struct StoreEntry {
    StoreOutcome outcome = StoreOutcome::kFailed;
    // An in-flight duplicate stays pending until the writing slot it follows
    // is either published or freed by the job that owns it.
    bool pending = false;
    int32_t dep_slot = -1;
    uint64_t dep_generation = 0;
  };

  enum class LoadItemState : uint8_t { kPending = 0, kOk = 1, kFailed = 2 };

  struct Job {
    int64_t job_id = 0;
    bool is_load = false;
    std::chrono::steady_clock::time_point submit_time;
    std::chrono::steady_clock::time_point start_time;
    // Store jobs with own writes: when the worker finished its last item.
    std::chrono::steady_clock::time_point writes_done_time;
    std::vector<JobItem> items;
    // Store jobs: entries[] index of every items[] entry.
    std::vector<size_t> item_entries;
    std::vector<std::string> all_keys;
    std::vector<std::string> evicted_keys;
    // Store jobs: one entry per submitted key, aligned with all_keys.  Load
    // jobs leave this empty.
    std::vector<StoreEntry> entries;
    // Set once the write loop (or submit, for a job with no writes) finished.
    bool writes_done = false;
    // Store jobs that follow another job's in-flight write for at least one
    // key; only they can report a non-zero wait_time.
    bool had_pending = false;
    // Set by cancel_load(); an in-flight job stops reading between items (the
    // sequential path) or lets its running sub-batches finish (parallel).
    bool cancelled = false;
    // Load jobs split into sub-batches (parallel read path).
    bool parallel = false;
    std::vector<LoadItemState> item_states;  // aligned with items
    size_t num_batches = 0;
    size_t next_batch = 0;     // next sub-batch index to dispatch
    size_t active_batches = 0;  // dispatched, not yet finished
    bool failed = false;       // a sub-batch failed; stop dispatching
  };

  struct ReadTask {
    std::shared_ptr<Job> job;
    size_t batch_index = 0;
    size_t start = 0;
    size_t count = 0;
  };

  void worker_loop(bool is_read, int index);
  void execute_write(Job& job, char* scratch);
  void execute_load(Job& job, char* scratch);
  void execute_read_task(const std::shared_ptr<Job>& job, char* scratch,
                         size_t start, size_t count, size_t batch_index);

  // Return 0 on success and a negative internal code on failure:
  //   -1 short read/write, -2 I/O error (errno is recorded in stats).
  int write_slot(uint32_t slot, const char* src, char* scratch);
  int read_slot(uint32_t slot, char* dst, char* scratch);

  void push_finished_locked(FinishedJob job);
  void lru_push_back_locked(int slot);
  void lru_push_front_locked(int slot);
  void lru_erase_locked(int slot);
  void free_slot_locked(int slot);
  void invalidate_slot_locked(int slot);
  // Hand a fully resolved store job to poll_finished() and release its
  // in-flight/pending budget.  Requires mu_ held.
  void finish_store_job_locked(const Job& job);
  // Resolve pending in-flight duplicate entries against their dependency slots
  // and finalize every waiting store job whose entries are all settled.
  // Requires mu_ held.
  void resolve_store_waiters_locked();
  // Hand a finished load job to poll_finished(), releasing its budget and
  // cancel-registry entry.  Requires mu_ held.
  void finish_load_job_locked(const Job& job, bool success,
                              std::vector<std::string> successful_keys,
                              int64_t transfer_bytes);
  // Release one pinned, still-unread load item back to the cold end of the LRU
  // (or free it when another reader already invalidated the slot).
  void release_load_item_cold_locked(const JobItem& item);
  void release_load_items_from_locked(const Job& job, size_t from);
  // Dispatch ready sub-batches round-robin within the per-job and global
  // budgets.  Requires mu_ held.
  void dispatch_parallel_reads_locked();
  // Stop further dispatch for a job, drop its queued sub-batches and release
  // their in-flight budget.  Requires mu_ held.
  void stop_dispatching_read_job_locked(Job& job);
  void rotate_read_job_to_back_locked(const Job& job);
  // Release unread items and report the one FinishedJob of a parallel read job.
  void finalize_parallel_load_job_locked(const Job& job);

  std::string path_;
  int fd_ = -1;
  bool closed_ = false;
  bool stop_ = false;
  bool pause_reads_ = false;
  bool pause_writes_ = false;
  bool use_o_direct_ = false;
  bool o_direct_supported_ = false;
  bool preallocated_ = false;
  int o_direct_requested_ = -1;
  int64_t alignment_ = 4096;
  int64_t slot_bytes_ = 0;
  int64_t slot_stride_ = 0;
  int64_t num_slots_ = 0;
  uint64_t region_ptr_ = 0;
  int64_t region_chunks_ = 0;
  int64_t chunk_bytes_ = 0;
  int read_threads_ = 0;
  int write_threads_ = 0;
  int max_inflight_jobs_ = 64;
  int read_parallel_min_chunks_ = 0;
  int read_sub_batch_chunks_ = 32;
  int read_max_parallel_batches_ = 2;
  int64_t read_max_inflight_chunks_ = 0;
  int64_t read_max_inflight_bytes_ = 0;
  // When > 0 and at least this many readable load jobs (parallel + queued
  // sequential) are outstanding, a parallel job may run at most one active
  // sub-batch so short/on-demand reads keep a worker. 0 disables.
  int read_congestion_min_jobs_ = 0;

  // Scratch buffers for O_DIRECT when a caller buffer is not aligned.  One per
  // worker thread (thread_local storage is avoided so the engine owns it).
  struct IoScratch {
    char* buf = nullptr;
    int64_t size = 0;
  };
  std::vector<IoScratch> read_scratch_;
  std::vector<IoScratch> write_scratch_;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::vector<Slot> slots_;
  std::vector<int> free_slots_;
  std::list<int> lru_;  // oldest at front, most recently used at back
  std::unordered_map<std::string, int> index_;
  std::deque<std::shared_ptr<Job>> read_q_;
  std::deque<std::shared_ptr<Job>> write_q_;
  // Parallel read state: jobs with pending sub-batches in round-robin order,
  // queued (not yet started) sub-batch tasks, and jobs that can be cancelled.
  std::deque<std::shared_ptr<Job>> read_parallel_jobs_;
  std::deque<ReadTask> read_task_q_;
  std::vector<std::shared_ptr<Job>> active_load_jobs_;
  std::map<std::pair<int64_t, size_t>, double> read_batch_delays_;
  // Accepted async store jobs not yet reported through poll_finished(), in
  // submission order.  A job with in-flight duplicate entries stays here until
  // the original writes settle and its own entries are resolved.
  std::vector<std::shared_ptr<Job>> waiting_store_jobs_;
  std::deque<FinishedJob> finished_;
  uint64_t next_generation_ = 1;
  int64_t pending_read_ = 0;
  int64_t pending_write_ = 0;
  int64_t inflight_read_ = 0;
  int64_t inflight_write_ = 0;
  int64_t parallel_read_job_count_ = 0;
  int64_t running_read_tasks_ = 0;
  int64_t inflight_read_chunks_ = 0;
  int64_t inflight_read_bytes_ = 0;
  int64_t peak_inflight_read_chunks_ = 0;
  int64_t peak_inflight_read_bytes_ = 0;
  std::vector<std::thread> threads_;

  // Counters (guarded by mu_, except during single-threaded construction).
  EngineStats counters_;
};

}  // namespace vllm_native_kv

// Add `NativeKVEngine` and `NativeKVEngineError` to the fs_io_C module.
// Returns 0 on success and -1 with a Python exception set on failure.
int native_kv_cache_init_module(PyObject* module);
