// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Implementation of the native KV cache engine.  See native_kv_cache.h.

#include "native_kv_cache.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_set>

#if defined(O_DIRECT)
constexpr int kODirectFlag = O_DIRECT;
#else
constexpr int kODirectFlag = 0;
#endif

namespace vllm_native_kv {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
  // Completion timings are reported counters: never let clock adjustment or a
  // missing timestamp surface as a negative duration.
  return std::max(0.0, std::chrono::duration<double>(b - a).count());
}

double monotonic_now() {
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

int64_t align_up(int64_t value, int64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

bool pointer_is_aligned(const void* ptr, int64_t alignment) {
  return (reinterpret_cast<uintptr_t>(ptr) % static_cast<uintptr_t>(alignment)) ==
         0;
}

std::string describe_errno(int err) {
  return std::string(std::strerror(err)) + " (errno " + std::to_string(err) + ")";
}

// Probe O_DIRECT on the target filesystem with an aligned page write, mirroring
// the filesystem tier's own probe.  Returns false on any failure.
bool probe_o_direct(const std::string& path, int64_t alignment) {
  if (kODirectFlag == 0) {
    return false;
  }
  const std::filesystem::path target(path);
  const std::filesystem::path dir =
      target.has_parent_path() ? target.parent_path() : ".";
  const std::string probe =
      (dir / (".native_kv_odirect_probe." +
              std::to_string(static_cast<long>(::getpid())) + "." +
              std::to_string(static_cast<unsigned long long>(
                  Clock::now().time_since_epoch().count()))))
          .string();
  const int fd =
      ::open(probe.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | kODirectFlag,
             0600);
  if (fd < 0) {
    return false;
  }
  void* buf = nullptr;
  if (::posix_memalign(&buf, static_cast<size_t>(alignment),
                       static_cast<size_t>(alignment)) != 0) {
    ::close(fd);
    ::unlink(probe.c_str());
    return false;
  }
  std::memset(buf, 0, static_cast<size_t>(alignment));
  const ssize_t written = ::write(fd, buf, static_cast<size_t>(alignment));
  std::free(buf);
  ::close(fd);
  ::unlink(probe.c_str());
  return written == static_cast<ssize_t>(alignment);
}

}  // namespace

// ---------------------------------------------------------------------------
// Construction / destruction
// ---------------------------------------------------------------------------

NativeKVEngine::NativeKVEngine(const std::string& path, int64_t num_slots,
                               int64_t slot_bytes, uint64_t region_ptr,
                               int64_t region_chunks, int64_t chunk_bytes,
                               int read_threads, int write_threads,
                               int max_inflight_jobs, int use_o_direct,
                               int64_t alignment,
                               int test_fail_thread_start_at,
                               int read_parallel_min_chunks,
                               int read_sub_batch_chunks,
                               int read_max_parallel_batches,
                               int64_t read_max_inflight_chunks,
                               int64_t read_max_inflight_bytes,
                               int read_congestion_min_jobs)
    : path_(path),
      o_direct_requested_(use_o_direct),
      alignment_(alignment),
      slot_bytes_(slot_bytes),
      num_slots_(num_slots),
      region_ptr_(region_ptr),
      region_chunks_(region_chunks),
      chunk_bytes_(chunk_bytes),
      read_threads_(read_threads),
      write_threads_(write_threads),
      max_inflight_jobs_(max_inflight_jobs),
      read_parallel_min_chunks_(read_parallel_min_chunks),
      read_sub_batch_chunks_(read_sub_batch_chunks),
      read_max_parallel_batches_(read_max_parallel_batches),
      read_max_inflight_chunks_(read_max_inflight_chunks),
      read_max_inflight_bytes_(read_max_inflight_bytes),
      read_congestion_min_jobs_(read_congestion_min_jobs) {
  if (path_.empty()) {
    throw std::invalid_argument("path must not be empty");
  }
  if (num_slots_ <= 0) {
    throw std::invalid_argument("num_slots must be positive");
  }
  if (slot_bytes_ <= 0) {
    throw std::invalid_argument("slot_bytes must be positive");
  }
  if (region_ptr_ == 0) {
    throw std::invalid_argument("region_ptr must be non-null");
  }
  if (region_chunks_ <= 0) {
    throw std::invalid_argument("region_chunks must be positive");
  }
  if (chunk_bytes_ != slot_bytes_) {
    throw std::invalid_argument(
        "chunk_bytes must equal slot_bytes: one DRAM chunk maps to one slot");
  }
  if (region_chunks_ > static_cast<int64_t>(INT32_MAX)) {
    throw std::invalid_argument("region_chunks exceeds the int32 chunk id range");
  }
  if (read_threads_ < 1 || read_threads_ > 64) {
    throw std::invalid_argument("read_threads must be in [1, 64]");
  }
  if (write_threads_ < 1 || write_threads_ > 64) {
    throw std::invalid_argument("write_threads must be in [1, 64]");
  }
  if (max_inflight_jobs_ < 1 || max_inflight_jobs_ > 64) {
    throw std::invalid_argument("max_inflight_jobs must be in [1, 64]");
  }
  if (alignment_ < 1 || alignment_ > (1 << 20) ||
      (alignment_ & (alignment_ - 1)) != 0) {
    throw std::invalid_argument("alignment must be a power of two in [1, 1048576]");
  }
  if (read_parallel_min_chunks_ < 0) {
    throw std::invalid_argument("read_parallel_min_chunks must be >= 0");
  }
  if (read_sub_batch_chunks_ < 1) {
    throw std::invalid_argument("read_sub_batch_chunks must be >= 1");
  }
  if (read_max_parallel_batches_ < 1) {
    throw std::invalid_argument("read_max_parallel_batches must be >= 1");
  }
  if (read_max_inflight_chunks_ < 0) {
    throw std::invalid_argument("read_max_inflight_chunks must be >= 0");
  }
  if (read_max_inflight_bytes_ < 0) {
    throw std::invalid_argument("read_max_inflight_bytes must be >= 0");
  }
  if (read_congestion_min_jobs_ < 0) {
    throw std::invalid_argument("read_congestion_min_jobs must be >= 0");
  }
  if (read_max_inflight_chunks_ > 0 &&
      read_max_inflight_chunks_ < read_sub_batch_chunks_) {
    throw std::invalid_argument(
        "read_max_inflight_chunks must be 0 (unlimited) or >= "
        "read_sub_batch_chunks");
  }
  if (read_max_inflight_bytes_ > 0 &&
      read_max_inflight_bytes_ <
          static_cast<int64_t>(read_sub_batch_chunks_) * slot_bytes_) {
    throw std::invalid_argument(
        "read_max_inflight_bytes must be 0 (unlimited) or >= "
        "read_sub_batch_chunks * slot_bytes");
  }

  slot_stride_ = align_up(slot_bytes_, alignment_);
  if (slot_stride_ < 0 ||
      num_slots_ > std::numeric_limits<int64_t>::max() / slot_stride_) {
    throw std::invalid_argument("slot file size overflows int64");
  }
  const int64_t file_bytes = num_slots_ * slot_stride_;

  // slots / index are sized before any thread starts; they never reallocate.
  slots_.resize(static_cast<size_t>(num_slots_));
  free_slots_.reserve(static_cast<size_t>(num_slots_));
  for (int i = static_cast<int>(num_slots_) - 1; i >= 0; --i) {
    free_slots_.push_back(i);
  }

  try {
    std::filesystem::path fs_path(path_);
    if (fs_path.has_parent_path()) {
      std::error_code ec;
      std::filesystem::create_directories(fs_path.parent_path(), ec);
      if (ec) {
        throw std::runtime_error("cannot create parent directory of " + path_ +
                                 ": " + ec.message());
      }
    }

    // O_DIRECT requires aligned byte counts and offsets; only the fully aligned
    // slot layout can use it.  Otherwise buffered I/O is the recorded mode.
    const bool eligible = (slot_stride_ == slot_bytes_) &&
                          (slot_bytes_ % alignment_ == 0);
    if (use_o_direct != 0 && eligible) {
      o_direct_supported_ = probe_o_direct(path_, alignment_);
    } else {
      o_direct_supported_ = false;
    }
    use_o_direct_ = (use_o_direct != 0) && eligible && o_direct_supported_;

    int flags = O_RDWR | O_CREAT | O_CLOEXEC;
    if (use_o_direct_) {
      flags |= kODirectFlag;
    }
    fd_ = ::open(path_.c_str(), flags, 0644);
    if (fd_ < 0 && use_o_direct_) {
      // The probe passed but the final open still refuses O_DIRECT; fall back
      // to buffered I/O rather than failing the whole tier.
      use_o_direct_ = false;
      fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    }
    if (fd_ < 0) {
      throw std::runtime_error("cannot open slot file " + path_ + ": " +
                               describe_errno(errno));
    }
    if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
      const int err = errno;
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("slot file " + path_ +
                               " is already owned by another engine: " +
                               describe_errno(err));
    }

    // Fixed capacity: size the file once and reserve its extents so a later
    // ENOSPC cannot surface after the cache has started publishing hits.
    if (::ftruncate(fd_, static_cast<off_t>(file_bytes)) != 0) {
      throw std::runtime_error("ftruncate(" + path_ + ", " +
                               std::to_string(file_bytes) +
                               ") failed: " + describe_errno(errno));
    }
    bool preallocated = false;
#if defined(__linux__)
    if (::fallocate(fd_, 0, 0, static_cast<off_t>(file_bytes)) == 0) {
      preallocated = true;
    }
#endif
    preallocated_ = preallocated;

    if (use_o_direct_) {
      read_scratch_.resize(static_cast<size_t>(read_threads_));
      write_scratch_.resize(static_cast<size_t>(write_threads_));
      for (auto& scratch : read_scratch_) {
        scratch.size = slot_bytes_;
        if (::posix_memalign(reinterpret_cast<void**>(&scratch.buf),
                             static_cast<size_t>(alignment_),
                             static_cast<size_t>(slot_bytes_)) != 0) {
          throw std::runtime_error("posix_memalign failed for read scratch");
        }
      }
      for (auto& scratch : write_scratch_) {
        scratch.size = slot_bytes_;
        if (::posix_memalign(reinterpret_cast<void**>(&scratch.buf),
                             static_cast<size_t>(alignment_),
                             static_cast<size_t>(slot_bytes_)) != 0) {
          throw std::runtime_error("posix_memalign failed for write scratch");
        }
      }
    }

    // Snapshot the static facts; dynamic counters live in counters_.
    counters_.num_slots = num_slots_;
    counters_.slot_bytes = slot_bytes_;
    counters_.slot_stride = slot_stride_;
    counters_.capacity_bytes = num_slots_ * slot_bytes_;
    counters_.file_size_bytes = file_bytes;
    counters_.region_chunks = region_chunks_;
    counters_.read_threads = read_threads_;
    counters_.write_threads = write_threads_;
    counters_.max_inflight_jobs = max_inflight_jobs_;
    counters_.use_o_direct = use_o_direct_;
    counters_.o_direct_supported = o_direct_supported_;
    counters_.o_direct_requested = o_direct_requested_;
    counters_.preallocated = preallocated_;

    threads_.reserve(static_cast<size_t>(read_threads_ + write_threads_));
    auto start_worker = [&](bool is_read, int index) {
      const int ordinal = static_cast<int>(threads_.size());
      if (ordinal == test_fail_thread_start_at) {
        throw std::runtime_error(
            "injected worker thread start failure at index " +
            std::to_string(ordinal));
      }
      threads_.emplace_back(&NativeKVEngine::worker_loop, this, is_read, index);
    };
    for (int i = 0; i < read_threads_; ++i) {
      start_worker(true, i);
    }
    for (int i = 0; i < write_threads_; ++i) {
      start_worker(false, i);
    }
  } catch (...) {
    // Workers block on cv_ until stop_; shutdown() wakes and joins them, then
    // frees the scratch buffers and closes the slot file (releasing the flock).
    shutdown();
    throw;
  }
}

NativeKVEngine::~NativeKVEngine() {
  try {
    shutdown();
  } catch (...) {
    // Destructors must not throw.
  }
}

// ---------------------------------------------------------------------------
// Slot I/O helpers
// ---------------------------------------------------------------------------

int NativeKVEngine::write_slot(uint32_t slot, const char* src, char* scratch) {
  const off_t offset =
      static_cast<off_t>(slot) * static_cast<off_t>(slot_stride_);
  const size_t count = static_cast<size_t>(slot_bytes_);
  const char* buf = src;
  if (use_o_direct_ &&
      !(pointer_is_aligned(src, alignment_) && slot_bytes_ % alignment_ == 0)) {
    std::memcpy(scratch, src, count);
    buf = scratch;
  }

  size_t done = 0;
  while (done < count) {
    const ssize_t n =
        ::pwrite(fd_, buf + done, count - done, offset + static_cast<off_t>(done));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = errno;
      std::lock_guard<std::mutex> lk(mu_);
      counters_.last_errno = err;
      if (done > 0 || err == EFBIG || err == ENOSPC || err == EDQUOT) {
        counters_.short_writes++;
        return -1;
      }
      counters_.io_errors++;
      return -2;
    }
    if (n == 0) {
      std::lock_guard<std::mutex> lk(mu_);
      counters_.short_writes++;
      return -1;
    }
    done += static_cast<size_t>(n);
  }
  return 0;
}

int NativeKVEngine::read_slot(uint32_t slot, char* dst, char* scratch) {
  const off_t offset =
      static_cast<off_t>(slot) * static_cast<off_t>(slot_stride_);
  const size_t count = static_cast<size_t>(slot_bytes_);
  const bool direct =
      !use_o_direct_ ||
      (pointer_is_aligned(dst, alignment_) && slot_bytes_ % alignment_ == 0);
  char* buf = direct ? dst : scratch;

  size_t done = 0;
  while (done < count) {
    const ssize_t n =
        ::pread(fd_, buf + done, count - done, offset + static_cast<off_t>(done));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      std::lock_guard<std::mutex> lk(mu_);
      counters_.last_errno = errno;
      counters_.io_errors++;
      return -2;
    }
    if (n == 0) {
      // File shrank under us: fixed-capacity slots never legitimately end
      // early, so the slot is corrupt and its key must be dropped.
      std::lock_guard<std::mutex> lk(mu_);
      counters_.short_reads++;
      return -1;
    }
    done += static_cast<size_t>(n);
  }
  if (!direct) {
    std::memcpy(dst, scratch, count);
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Lookup
// ---------------------------------------------------------------------------

bool NativeKVEngine::lookup(const std::string& key) {
  std::lock_guard<std::mutex> lk(mu_);
  counters_.lookups++;
  const auto it = index_.find(key);
  const bool hit = it != index_.end() &&
                   slots_[static_cast<size_t>(it->second)].state == kReady &&
                   !slots_[static_cast<size_t>(it->second)].invalid;
  if (hit) {
    counters_.hits++;
  } else {
    counters_.misses++;
  }
  return hit;
}

std::vector<bool> NativeKVEngine::lookup_many(
    const std::vector<std::string>& keys) {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<bool> out;
  out.reserve(keys.size());
  for (const auto& key : keys) {
    counters_.lookups++;
    const auto it = index_.find(key);
    const bool hit = it != index_.end() &&
                     slots_[static_cast<size_t>(it->second)].state == kReady &&
                     !slots_[static_cast<size_t>(it->second)].invalid;
    if (hit) {
      counters_.hits++;
    } else {
      counters_.misses++;
    }
    out.push_back(hit);
  }
  return out;
}

std::vector<bool> NativeKVEngine::probe_many(
    const std::vector<std::string>& keys) {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<bool> out;
  out.reserve(keys.size());
  for (const auto& key : keys) {
    const auto it = index_.find(key);
    out.push_back(it != index_.end() &&
                  slots_[static_cast<size_t>(it->second)].state == kReady &&
                  !slots_[static_cast<size_t>(it->second)].invalid);
  }
  return out;
}

// ---------------------------------------------------------------------------
// LRU / slot helpers (call with mu_ held)
// ---------------------------------------------------------------------------

void NativeKVEngine::lru_push_back_locked(int slot) {
  Slot& sl = slots_[static_cast<size_t>(slot)];
  lru_.push_back(slot);
  sl.lru_it = std::prev(lru_.end());
  sl.in_lru = true;
}

void NativeKVEngine::lru_push_front_locked(int slot) {
  Slot& sl = slots_[static_cast<size_t>(slot)];
  lru_.push_front(slot);
  sl.lru_it = lru_.begin();
  sl.in_lru = true;
}

void NativeKVEngine::lru_erase_locked(int slot) {
  Slot& sl = slots_[static_cast<size_t>(slot)];
  if (sl.in_lru) {
    lru_.erase(sl.lru_it);
    sl.in_lru = false;
  }
}

void NativeKVEngine::free_slot_locked(int slot) {
  Slot& sl = slots_[static_cast<size_t>(slot)];
  lru_erase_locked(slot);
  sl.state = kFree;
  sl.invalid = false;
  sl.refs = 0;
  sl.key.clear();
  sl.generation = 0;
  free_slots_.push_back(slot);
}

void NativeKVEngine::push_finished_locked(FinishedJob job) {
  finished_.push_back(std::move(job));
  cv_.notify_all();
}

// ---------------------------------------------------------------------------
// Submit paths
// ---------------------------------------------------------------------------

bool NativeKVEngine::submit_store(int64_t job_id, std::vector<std::string> keys,
                                  std::vector<int64_t> chunk_ids) {
  if (keys.size() != chunk_ids.size()) {
    throw std::invalid_argument("keys and chunk_ids must have equal length");
  }
  const auto now = Clock::now();
  std::lock_guard<std::mutex> lk(mu_);
  if (closed_) {
    throw std::runtime_error("NativeKVEngine is shut down");
  }
  if (inflight_write_ >= max_inflight_jobs_) {
    counters_.queue_rejections++;
    return false;
  }
  counters_.store_jobs++;

  FinishedJob immediate;
  immediate.job_id = job_id;
  immediate.is_load = false;
  auto fail_immediately = [&](size_t num_keys) {
    immediate.success = false;
    immediate.transfer_bytes = 0;
    immediate.store_outcomes.assign(num_keys, StoreOutcome::kFailed);
    immediate.finished_at = monotonic_now();
    counters_.failed_jobs++;
    push_finished_locked(std::move(immediate));
    inflight_write_++;
    return true;
  };

  bool invalid_chunk = false;
  for (int64_t cid : chunk_ids) {
    if (cid < 0 || cid >= region_chunks_) {
      invalid_chunk = true;
      break;
    }
  }
  if (invalid_chunk) {
    return fail_immediately(keys.size());
  }
  if (keys.empty()) {
    immediate.success = true;
    immediate.transfer_bytes = 0;
    immediate.finished_at = monotonic_now();
    counters_.completed_jobs++;
    push_finished_locked(std::move(immediate));
    inflight_write_++;
    return true;
  }

  // Reserve room for every new key before mutating the cache, so a job that
  // does not fit fails without having evicted unrelated entries.
  size_t new_count = 0;
  {
    std::unordered_set<std::string> seen;
    for (const auto& key : keys) {
      if (index_.find(key) != index_.end()) {
        continue;
      }
      if (seen.insert(key).second) {
        new_count++;
      }
    }
  }
  const int64_t available =
      static_cast<int64_t>(free_slots_.size()) + static_cast<int64_t>(lru_.size());
  if (static_cast<int64_t>(new_count) > available) {
    return fail_immediately(keys.size());
  }

  auto job = std::make_shared<Job>();
  job->job_id = job_id;
  job->is_load = false;
  job->submit_time = now;
  job->all_keys = keys;
  job->entries.resize(keys.size());
  bool has_pending = false;

  for (size_t i = 0; i < keys.size(); ++i) {
    const std::string& key = keys[i];
    StoreEntry& entry = job->entries[i];
    const auto existing = index_.find(key);
    if (existing != index_.end()) {
      // A ready or in-flight write already covers this key: skip the redundant
      // write (a duplicate write costs no I/O and keeps the published bytes).
      counters_.duplicate_writes++;
      const int32_t slot = static_cast<int32_t>(existing->second);
      const Slot& sl = slots_[static_cast<size_t>(slot)];
      if (sl.state == kReady && !sl.invalid) {
        entry.outcome = StoreOutcome::kReplica;
      } else {
        // Another job, or an earlier entry of this job, is still writing the
        // key.  Follow that write's publish result instead of guessing.
        entry.pending = true;
        entry.dep_slot = slot;
        entry.dep_generation = sl.generation;
        has_pending = true;
      }
      continue;
    }

    int slot;
    if (!free_slots_.empty()) {
      slot = free_slots_.back();
      free_slots_.pop_back();
    } else {
      // LRU contains only READY, unpinned slots.
      slot = lru_.front();
      lru_.pop_front();
      Slot& victim = slots_[static_cast<size_t>(slot)];
      victim.in_lru = false;
      job->evicted_keys.push_back(victim.key);
      index_.erase(victim.key);
      counters_.evictions++;
      victim.state = kFree;
      victim.key.clear();
      victim.refs = 0;
      victim.invalid = false;
    }
    Slot& sl = slots_[static_cast<size_t>(slot)];
    sl.state = kWriting;
    sl.invalid = false;
    sl.refs = 0;
    sl.key = key;
    sl.generation = next_generation_++;
    index_.emplace(key, slot);
    job->item_entries.push_back(i);
    job->items.push_back(
        JobItem{key, static_cast<int32_t>(slot), sl.generation,
                static_cast<int32_t>(chunk_ids[i])});
  }

  job->had_pending = has_pending;
  if (job->items.empty() && !has_pending) {
    // Every key already had a READY copy: resolve without touching a worker.
    immediate.success = true;
    immediate.successful_keys = job->all_keys;
    immediate.store_outcomes.assign(keys.size(), StoreOutcome::kReplica);
    immediate.evicted_keys = job->evicted_keys;
    immediate.transfer_bytes = 0;
    immediate.finished_at = monotonic_now();
    counters_.completed_jobs++;
    push_finished_locked(std::move(immediate));
    inflight_write_++;
    return true;
  }

  pending_write_++;
  inflight_write_++;
  job->writes_done = job->items.empty();
  waiting_store_jobs_.push_back(job);
  if (!job->items.empty()) {
    write_q_.push_back(job);
  }
  cv_.notify_all();
  return true;
}

bool NativeKVEngine::submit_load(int64_t job_id, std::vector<std::string> keys,
                                 std::vector<int64_t> chunk_ids) {
  if (keys.size() != chunk_ids.size()) {
    throw std::invalid_argument("keys and chunk_ids must have equal length");
  }
  const auto now = Clock::now();
  std::lock_guard<std::mutex> lk(mu_);
  if (closed_) {
    throw std::runtime_error("NativeKVEngine is shut down");
  }
  if (inflight_read_ >= max_inflight_jobs_) {
    counters_.queue_rejections++;
    return false;
  }
  counters_.load_jobs++;

  FinishedJob immediate;
  immediate.job_id = job_id;
  immediate.is_load = true;

  bool invalid_chunk = false;
  for (int64_t cid : chunk_ids) {
    if (cid < 0 || cid >= region_chunks_) {
      invalid_chunk = true;
      break;
    }
  }
  if (invalid_chunk) {
    immediate.success = false;
    immediate.transfer_bytes = 0;
    immediate.finished_at = monotonic_now();
    counters_.failed_jobs++;
    push_finished_locked(std::move(immediate));
    inflight_read_++;
    return true;
  }
  if (keys.empty()) {
    immediate.success = true;
    immediate.transfer_bytes = 0;
    immediate.finished_at = monotonic_now();
    counters_.completed_jobs++;
    push_finished_locked(std::move(immediate));
    inflight_read_++;
    return true;
  }

  auto job = std::make_shared<Job>();
  job->job_id = job_id;
  job->is_load = true;
  job->submit_time = now;
  job->all_keys = keys;

  // Pin the longest readable prefix.  Missing or invalid keys stop the batch;
  // the manager sees those keys as a miss and recomputes them.
  for (size_t i = 0; i < keys.size(); ++i) {
    const auto it = index_.find(keys[i]);
    if (it == index_.end()) {
      break;
    }
    const int slot = it->second;
    Slot& sl = slots_[static_cast<size_t>(slot)];
    if (sl.state != kReady || sl.invalid) {
      break;
    }
    if (sl.refs == 0) {
      lru_erase_locked(slot);  // pin: the slot cannot be evicted until unpinned
    }
    sl.refs++;
    job->items.push_back(
        JobItem{keys[i], static_cast<int32_t>(slot), sl.generation,
                static_cast<int32_t>(chunk_ids[i])});
  }

  if (job->items.empty()) {
    immediate.success = false;
    immediate.transfer_bytes = 0;
    immediate.finished_at = monotonic_now();
    counters_.failed_jobs++;
    push_finished_locked(std::move(immediate));
    inflight_read_++;
    return true;
  }

  job->parallel =
      read_parallel_min_chunks_ > 0 &&
      job->items.size() >= static_cast<size_t>(read_parallel_min_chunks_);
  if (job->parallel) {
    job->item_states.assign(job->items.size(), LoadItemState::kPending);
    const size_t batch = static_cast<size_t>(read_sub_batch_chunks_);
    job->num_batches = (job->items.size() + batch - 1) / batch;
  }
  pending_read_++;
  inflight_read_++;
  active_load_jobs_.push_back(job);
  if (job->parallel) {
    parallel_read_job_count_++;
    read_parallel_jobs_.push_back(job);
    dispatch_parallel_reads_locked();
  } else {
    read_q_.push_back(job);
  }
  cv_.notify_all();
  return true;
}

// ---------------------------------------------------------------------------
// Worker paths
// ---------------------------------------------------------------------------

void NativeKVEngine::finish_store_job_locked(const Job& job) {
  FinishedJob f;
  f.job_id = job.job_id;
  f.is_load = false;
  f.success = true;
  f.store_outcomes.reserve(job.entries.size());
  f.successful_keys.reserve(job.entries.size());
  size_t published = 0;
  for (size_t i = 0; i < job.entries.size(); ++i) {
    const StoreOutcome outcome = job.entries[i].outcome;
    f.store_outcomes.push_back(outcome);
    if (outcome == StoreOutcome::kFailed) {
      f.success = false;
      continue;
    }
    f.successful_keys.push_back(job.all_keys[i]);
    if (outcome == StoreOutcome::kPublished) {
      published++;
    }
  }
  f.evicted_keys = job.evicted_keys;
  // Only a kPublished entry transferred bytes; deduplicated entries wrote none.
  f.transfer_bytes = static_cast<int64_t>(published) * slot_bytes_;
  const auto finish = Clock::now();
  if (job.items.empty()) {
    // A pure in-flight duplicate never entered a worker queue: all of its
    // elapsed time is waiting for the followed writer to publish or fail.
    f.transfer_time = 0.0;
    f.queue_time = 0.0;
    f.wait_time = seconds_between(job.submit_time, finish);
  } else {
    const auto io_done = job.writes_done_time.time_since_epoch().count() == 0
                             ? finish
                             : job.writes_done_time;
    f.transfer_time = seconds_between(job.start_time, io_done);
    f.queue_time = seconds_between(job.submit_time, job.start_time);
    f.wait_time = job.had_pending ? seconds_between(io_done, finish) : 0.0;
  }
  f.finished_at = monotonic_now();
  if (!f.success) {
    counters_.failed_jobs++;
  }
  counters_.completed_jobs++;
  push_finished_locked(std::move(f));
  pending_write_--;
  cv_.notify_all();
}

void NativeKVEngine::resolve_store_waiters_locked() {
  for (size_t idx = 0; idx < waiting_store_jobs_.size();) {
    Job& job = *waiting_store_jobs_[idx];
    if (!job.writes_done) {
      ++idx;
      continue;
    }
    size_t pending = 0;
    for (size_t i = 0; i < job.entries.size(); ++i) {
      StoreEntry& entry = job.entries[i];
      if (!entry.pending) {
        continue;
      }
      const Slot& sl = slots_[static_cast<size_t>(entry.dep_slot)];
      if (sl.generation == entry.dep_generation && sl.state == kWriting) {
        pending++;
        continue;
      }
      const auto it = index_.find(job.all_keys[i]);
      const bool available = sl.generation == entry.dep_generation &&
                             sl.state == kReady && !sl.invalid &&
                             it != index_.end() && it->second == entry.dep_slot;
      entry.outcome =
          available ? StoreOutcome::kInflightDuplicate : StoreOutcome::kFailed;
      entry.pending = false;
    }
    if (pending == 0) {
      finish_store_job_locked(job);
      waiting_store_jobs_.erase(
          waiting_store_jobs_.begin() + static_cast<std::ptrdiff_t>(idx));
      continue;
    }
    ++idx;
  }
}

void NativeKVEngine::execute_write(Job& job, char* scratch) {
  bool failed = false;
  for (size_t i = 0; i < job.items.size(); ++i) {
    const JobItem& item = job.items[i];
    const char* src = reinterpret_cast<const char*>(
        region_ptr_ +
        static_cast<uint64_t>(item.chunk_id) * static_cast<uint64_t>(chunk_bytes_));
    if (write_slot(static_cast<uint32_t>(item.slot), src, scratch) != 0) {
      failed = true;
      break;
    }
    {
      // Publish the key only after its whole slot reached the file.
      std::lock_guard<std::mutex> lk(mu_);
      Slot& sl = slots_[static_cast<size_t>(item.slot)];
      if (sl.generation == item.generation && sl.state == kWriting) {
        sl.state = kReady;
        sl.refs = 0;
        sl.invalid = false;
        lru_push_back_locked(item.slot);
        counters_.store_bytes += static_cast<uint64_t>(slot_bytes_);
        job.entries[job.item_entries[i]].outcome = StoreOutcome::kPublished;
      } else {
        failed = true;
      }
    }
    if (failed) {
      break;
    }
  }

  std::lock_guard<std::mutex> lk(mu_);
  // Keys not published by this job leave the index so a later lookup misses and
  // the request recomputes; their slots are returned to the free pool.
  for (size_t i = 0; i < job.items.size(); ++i) {
    const JobItem& item = job.items[i];
    if (job.entries[job.item_entries[i]].outcome == StoreOutcome::kPublished) {
      continue;
    }
    Slot& sl = slots_[static_cast<size_t>(item.slot)];
    if (sl.generation == item.generation && sl.state == kWriting) {
      const auto it = index_.find(item.key);
      if (it != index_.end() && it->second == item.slot) {
        index_.erase(it);
      }
      free_slot_locked(item.slot);
    }
  }
  job.writes_done = true;
  job.writes_done_time = Clock::now();
  // The tail entries above are now failed; resolve in-flight duplicates against
  // the settled slots and emit every job that no longer waits on a write.
  resolve_store_waiters_locked();
}

void NativeKVEngine::finish_load_job_locked(
    const Job& job, bool success, std::vector<std::string> successful_keys,
    int64_t transfer_bytes) {
  FinishedJob f;
  f.job_id = job.job_id;
  f.is_load = true;
  f.success = success;
  f.successful_keys = std::move(successful_keys);
  f.transfer_bytes = transfer_bytes;
  const auto finish = Clock::now();
  const auto start = job.start_time.time_since_epoch().count() == 0
                         ? job.submit_time
                         : job.start_time;
  f.transfer_time = seconds_between(start, finish);
  f.queue_time = seconds_between(job.submit_time, start);
  f.finished_at = monotonic_now();
  if (!success) {
    counters_.failed_jobs++;
  }
  counters_.completed_jobs++;
  for (auto it = active_load_jobs_.begin(); it != active_load_jobs_.end();
       ++it) {
    if (it->get() == &job) {
      active_load_jobs_.erase(it);
      break;
    }
  }
  if (job.parallel) {
    parallel_read_job_count_--;
  }
  push_finished_locked(std::move(f));
  pending_read_--;
  cv_.notify_all();
}

void NativeKVEngine::release_load_item_cold_locked(const JobItem& item) {
  Slot& sl = slots_[static_cast<size_t>(item.slot)];
  if (sl.generation != item.generation) {
    return;
  }
  if (sl.refs > 0) {
    sl.refs--;
  }
  if (sl.refs == 0) {
    if (sl.invalid) {
      free_slot_locked(item.slot);
    } else if (!sl.in_lru) {
      // Not read, so restore at the cold end rather than refreshing it.
      lru_push_front_locked(item.slot);
    }
  }
}

void NativeKVEngine::release_load_items_from_locked(const Job& job, size_t from) {
  for (size_t j = from; j < job.items.size(); ++j) {
    release_load_item_cold_locked(job.items[j]);
  }
}

void NativeKVEngine::stop_dispatching_read_job_locked(Job& job) {
  read_parallel_jobs_.erase(
      std::remove_if(read_parallel_jobs_.begin(), read_parallel_jobs_.end(),
                     [&job](const std::shared_ptr<Job>& candidate) {
                       return candidate.get() == &job;
                     }),
      read_parallel_jobs_.end());
  for (auto it = read_task_q_.begin(); it != read_task_q_.end();) {
    if (it->job.get() == &job) {
      job.active_batches--;
      inflight_read_chunks_ -= static_cast<int64_t>(it->count);
      inflight_read_bytes_ -= static_cast<int64_t>(it->count) * slot_bytes_;
      counters_.read_batches_cancelled++;
      it = read_task_q_.erase(it);
    } else {
      ++it;
    }
  }
}

void NativeKVEngine::rotate_read_job_to_back_locked(const Job& job) {
  const auto it = std::find_if(
      read_parallel_jobs_.begin(), read_parallel_jobs_.end(),
      [&job](const std::shared_ptr<Job>& candidate) {
        return candidate.get() == &job;
      });
  if (it == read_parallel_jobs_.end()) {
    return;
  }
  std::shared_ptr<Job> job_ptr = *it;
  read_parallel_jobs_.erase(it);
  if (!job.failed && !job.cancelled && job.next_batch < job.num_batches) {
    read_parallel_jobs_.push_back(std::move(job_ptr));
  }
}

void NativeKVEngine::dispatch_parallel_reads_locked() {
  if (read_parallel_jobs_.empty()) {
    return;
  }
  bool progress = true;
  while (progress) {
    progress = false;
    // Under read congestion (several readable load jobs outstanding, including
    // queued short/sequential jobs), a parallel job may keep only one
    // sub-batch active so other loads get a worker instead of waiting behind
    // a long job's second batch.
    const bool congested =
        read_congestion_min_jobs_ > 0 &&
        pending_read_ >= static_cast<size_t>(read_congestion_min_jobs_);
    const size_t active_limit =
        congested ? 1 : static_cast<size_t>(read_max_parallel_batches_);
    const size_t count_jobs = read_parallel_jobs_.size();
    for (size_t k = 0; k < count_jobs; ++k) {
      std::shared_ptr<Job> job = read_parallel_jobs_.front();
      read_parallel_jobs_.pop_front();
      if (job->failed || job->cancelled ||
          job->next_batch >= job->num_batches) {
        continue;
      }
      if (job->active_batches >= active_limit) {
        read_parallel_jobs_.push_back(job);
        continue;
      }
      const size_t batch = static_cast<size_t>(read_sub_batch_chunks_);
      const size_t start = job->next_batch * batch;
      const size_t count = std::min(batch, job->items.size() - start);
      if (read_max_inflight_chunks_ > 0 &&
          inflight_read_chunks_ + static_cast<int64_t>(count) >
              read_max_inflight_chunks_) {
        read_parallel_jobs_.push_back(job);
        continue;
      }
      if (read_max_inflight_bytes_ > 0 &&
          inflight_read_bytes_ + static_cast<int64_t>(count) * slot_bytes_ >
              read_max_inflight_bytes_) {
        read_parallel_jobs_.push_back(job);
        continue;
      }
      const size_t batch_index = job->next_batch;
      job->next_batch++;
      job->active_batches++;
      if (job->start_time.time_since_epoch().count() == 0) {
        job->start_time = Clock::now();
      }
      inflight_read_chunks_ += static_cast<int64_t>(count);
      inflight_read_bytes_ += static_cast<int64_t>(count) * slot_bytes_;
      peak_inflight_read_chunks_ =
          std::max(peak_inflight_read_chunks_, inflight_read_chunks_);
      peak_inflight_read_bytes_ =
          std::max(peak_inflight_read_bytes_, inflight_read_bytes_);
      counters_.read_batches_dispatched++;
      read_task_q_.push_back(ReadTask{job, batch_index, start, count});
      if (job->next_batch < job->num_batches) {
        read_parallel_jobs_.push_back(job);
      }
      progress = true;
    }
  }
}

void NativeKVEngine::finalize_parallel_load_job_locked(const Job& job) {
  for (size_t i = 0; i < job.items.size(); ++i) {
    if (job.item_states[i] == LoadItemState::kPending) {
      release_load_item_cold_locked(job.items[i]);
    }
  }
  size_t prefix = 0;
  size_t ok_count = 0;
  bool in_prefix = true;
  for (size_t i = 0; i < job.items.size(); ++i) {
    const bool ok = job.item_states[i] == LoadItemState::kOk;
    if (ok) {
      ok_count++;
    }
    if (in_prefix && ok) {
      prefix++;
    } else {
      in_prefix = false;
    }
  }
  const bool missing_tail = job.items.size() < job.all_keys.size();
  const bool success = !job.failed && !job.cancelled && !missing_tail &&
                       prefix == job.items.size();
  std::vector<std::string> successful;
  if (success) {
    successful = job.all_keys;
  } else {
    successful.reserve(prefix);
    for (size_t i = 0; i < prefix; ++i) {
      successful.push_back(job.items[i].key);
    }
  }
  finish_load_job_locked(job, success, std::move(successful),
                         static_cast<int64_t>(ok_count) * slot_bytes_);
}

void NativeKVEngine::execute_read_task(const std::shared_ptr<Job>& job_ptr,
                                       char* scratch, size_t start, size_t count,
                                       size_t batch_index) {
  Job& job = *job_ptr;
  double delay = 0.0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = read_batch_delays_.find({job.job_id, batch_index});
    if (it != read_batch_delays_.end()) {
      delay = it->second;
      read_batch_delays_.erase(it);
    }
  }
  if (delay > 0.0) {
    std::this_thread::sleep_for(std::chrono::duration<double>(delay));
  }

  const size_t end = std::min(start + count, job.items.size());
  for (size_t i = start; i < end; ++i) {
    const JobItem& item = job.items[i];
    char* dst = reinterpret_cast<char*>(
        region_ptr_ +
        static_cast<uint64_t>(item.chunk_id) * static_cast<uint64_t>(chunk_bytes_));
    const int rc = read_slot(static_cast<uint32_t>(item.slot), dst, scratch);
    std::lock_guard<std::mutex> lk(mu_);
    Slot& sl = slots_[static_cast<size_t>(item.slot)];
    if (sl.generation != item.generation) {
      // A pinned slot must never be reused; leave the foreign slot alone.
      job.item_states[i] = LoadItemState::kFailed;
      if (!job.failed) {
        job.failed = true;
        stop_dispatching_read_job_locked(job);
      }
      break;
    }
    if (rc == 0) {
      if (sl.refs > 0) {
        sl.refs--;
      }
      if (sl.invalid) {
        if (sl.refs == 0) {
          free_slot_locked(item.slot);
        }
      } else if (sl.refs == 0 && !sl.in_lru) {
        lru_push_back_locked(item.slot);
      }
      job.item_states[i] = LoadItemState::kOk;
      counters_.load_bytes += static_cast<uint64_t>(slot_bytes_);
      continue;
    }
    // Corrupt slot: invalidate it and release this item's reference.  The rest
    // of this sub-batch stays unread; other running sub-batches finish on
    // their own, then the job finalizes and releases every unread item.
    if (!job.failed) {
      job.failed = true;
      stop_dispatching_read_job_locked(job);
    }
    const auto it = index_.find(item.key);
    if (it != index_.end() && it->second == item.slot) {
      index_.erase(it);
    }
    lru_erase_locked(item.slot);
    sl.invalid = true;
    if (sl.refs > 0) {
      sl.refs--;
    }
    if (sl.refs == 0) {
      free_slot_locked(item.slot);
    }
    job.item_states[i] = LoadItemState::kFailed;
    break;
  }

  std::lock_guard<std::mutex> lk(mu_);
  job.active_batches--;
  if (running_read_tasks_ > 0) {
    running_read_tasks_--;
  }
  inflight_read_chunks_ -= static_cast<int64_t>(count);
  inflight_read_bytes_ -= static_cast<int64_t>(count) * slot_bytes_;
  counters_.read_batches_completed++;
  if (job.failed || job.cancelled) {
    stop_dispatching_read_job_locked(job);
  } else {
    rotate_read_job_to_back_locked(job);
  }
  const bool settled = job.active_batches == 0 &&
                       (job.failed || job.cancelled ||
                        job.next_batch >= job.num_batches);
  if (settled) {
    finalize_parallel_load_job_locked(job);
  }
  dispatch_parallel_reads_locked();
  cv_.notify_all();
}

void NativeKVEngine::execute_load(Job& job, char* scratch) {
  size_t ok = 0;
  int64_t bytes = 0;
  bool failed = false;
  bool cancelled = false;

  for (size_t i = 0; i < job.items.size(); ++i) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (job.cancelled) {
        cancelled = true;
        break;
      }
    }
    const JobItem& item = job.items[i];
    char* dst = reinterpret_cast<char*>(
        region_ptr_ +
        static_cast<uint64_t>(item.chunk_id) * static_cast<uint64_t>(chunk_bytes_));
    const int rc = read_slot(static_cast<uint32_t>(item.slot), dst, scratch);

    std::lock_guard<std::mutex> lk(mu_);
    Slot& sl = slots_[static_cast<size_t>(item.slot)];
    if (sl.generation != item.generation) {
      // A pinned slot must never be reused; treat a mismatch defensively as a
      // failed load and leave the (foreign) slot alone.
      failed = true;
      break;
    }
    if (rc == 0) {
      if (sl.refs > 0) {
        sl.refs--;
      }
      if (sl.invalid) {
        if (sl.refs == 0) {
          free_slot_locked(item.slot);
        }
      } else if (sl.refs == 0 && !sl.in_lru) {
        // A successful read refreshes SSD recency; failed or aborted reads do
        // not.
        lru_push_back_locked(item.slot);
      }
      ok++;
      bytes += slot_bytes_;
      counters_.load_bytes += static_cast<uint64_t>(slot_bytes_);
      continue;
    }

    failed = true;
    // Invalidate the corrupt slot and unpin the rest of the batch.  A slot
    // shared by two concurrent readers is freed only after its last reference
    // is released.
    for (size_t j = i; j < job.items.size(); ++j) {
      const JobItem& rem = job.items[j];
      Slot& rs = slots_[static_cast<size_t>(rem.slot)];
      if (rs.generation != rem.generation) {
        continue;
      }
      if (rs.refs > 0) {
        rs.refs--;
      }
      if (j == i) {
        const auto it = index_.find(rem.key);
        if (it != index_.end() && it->second == rem.slot) {
          index_.erase(it);
        }
        lru_erase_locked(rem.slot);
        rs.invalid = true;
      }
      if (rs.refs == 0) {
        if (rs.invalid) {
          free_slot_locked(rem.slot);
        } else if (!rs.in_lru) {
          // Not read, so restore at the cold end rather than refreshing it.
          lru_push_front_locked(rem.slot);
        }
      }
    }
    break;
  }

  std::lock_guard<std::mutex> lk(mu_);
  if (cancelled) {
    // Unread items return to the cold end, as if the batch had failed before
    // them; none of them is invalidated.
    release_load_items_from_locked(job, ok);
  }
  const bool missing_tail = job.items.size() < job.all_keys.size();
  const bool success =
      !failed && !cancelled && !missing_tail && ok == job.items.size();
  std::vector<std::string> successful;
  if (success) {
    successful = job.all_keys;
  } else {
    successful.reserve(ok);
    for (size_t i = 0; i < ok; ++i) {
      successful.push_back(job.items[i].key);
    }
  }
  finish_load_job_locked(job, success, std::move(successful), bytes);
}

void NativeKVEngine::worker_loop(bool is_read, int index) {
  char* scratch = nullptr;
  if (use_o_direct_) {
    scratch = is_read ? read_scratch_[static_cast<size_t>(index)].buf
                      : write_scratch_[static_cast<size_t>(index)].buf;
  }
  for (;;) {
    std::shared_ptr<Job> job;
    ReadTask task;
    bool has_task = false;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] {
        if (!is_read) {
          return stop_ || (!pause_writes_ && !write_q_.empty());
        }
        return stop_ || (!pause_reads_ &&
                         (!read_task_q_.empty() || !read_q_.empty()));
      });
      if (is_read) {
        if (!pause_reads_ && !read_task_q_.empty()) {
          task = read_task_q_.front();
          read_task_q_.pop_front();
          has_task = true;
          running_read_tasks_++;
        } else if (!pause_reads_ && !read_q_.empty()) {
          job = read_q_.front();
          read_q_.pop_front();
          job->start_time = Clock::now();
        } else if (read_task_q_.empty() && read_q_.empty()) {
          if (stop_) {
            dispatch_parallel_reads_locked();
            if (!read_task_q_.empty()) {
              continue;
            }
            return;
          }
          continue;
        } else {
          continue;
        }
      } else {
        if (write_q_.empty()) {
          if (stop_) {
            return;
          }
          continue;
        }
        job = write_q_.front();
        write_q_.pop_front();
        job->start_time = Clock::now();
      }
    }
    if (is_read) {
      if (has_task) {
        execute_read_task(task.job, scratch, task.start, task.count,
                          task.batch_index);
      } else {
        execute_load(*job, scratch);
      }
    } else {
      execute_write(*job, scratch);
    }
  }
}

bool NativeKVEngine::cancel_load(int64_t job_id) {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<std::shared_ptr<Job>> matches;
  for (const auto& job : active_load_jobs_) {
    if (job->job_id == job_id) {
      matches.push_back(job);
    }
  }
  bool cancelled_any = false;
  for (const auto& job_ptr : matches) {
    Job& job = *job_ptr;
    if (job.cancelled) {
      continue;
    }
    job.cancelled = true;
    cancelled_any = true;
    counters_.cancelled_read_jobs++;
    if (job.parallel) {
      stop_dispatching_read_job_locked(job);
      if (job.active_batches == 0) {
        finalize_parallel_load_job_locked(job);
      }
    } else {
      const auto it = std::find(read_q_.begin(), read_q_.end(), job_ptr);
      if (it != read_q_.end()) {
        // Never started: release every pinned item at the cold end and report
        // the failed job now.
        read_q_.erase(it);
        release_load_items_from_locked(job, 0);
        std::vector<std::string> successful;
        finish_load_job_locked(job, false, std::move(successful), 0);
      }
      // Otherwise a worker is executing it; it checks `cancelled` between items
      // and finishes through the normal path.
    }
  }
  if (cancelled_any) {
    dispatch_parallel_reads_locked();
    cv_.notify_all();
  }
  return cancelled_any;
}

void NativeKVEngine::set_read_batch_delay(int64_t job_id, size_t batch_index,
                                          double seconds) {
  if (seconds < 0.0) {
    throw std::invalid_argument("read batch delay must be >= 0");
  }
  std::lock_guard<std::mutex> lk(mu_);
  read_batch_delays_[{job_id, batch_index}] = seconds;
}

// ---------------------------------------------------------------------------
// Poll / drain / reset / shutdown / stats
// ---------------------------------------------------------------------------

std::vector<FinishedJob> NativeKVEngine::poll_finished() {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<FinishedJob> out(finished_.begin(), finished_.end());
  finished_.clear();
  for (const auto& job : out) {
    if (job.is_load) {
      if (inflight_read_ > 0) {
        inflight_read_--;
      }
    } else if (inflight_write_ > 0) {
      inflight_write_--;
    }
  }
  return out;
}

bool NativeKVEngine::drain(double timeout_s) {
  std::unique_lock<std::mutex> lk(mu_);
  auto done = [&] { return pending_read_ == 0 && pending_write_ == 0; };
  if (timeout_s < 0) {
    cv_.wait(lk, done);
    return true;
  }
  return cv_.wait_for(lk, std::chrono::duration<double>(timeout_s), done);
}

void NativeKVEngine::clear_index() {
  std::lock_guard<std::mutex> lk(mu_);
  if (pending_read_ != 0 || pending_write_ != 0) {
    throw std::runtime_error(
        "clear_index requires drained I/O (call drain() first)");
  }
  index_.clear();
  lru_.clear();
  free_slots_.clear();
  for (int i = static_cast<int>(num_slots_) - 1; i >= 0; --i) {
    slots_[static_cast<size_t>(i)] = Slot{};
    free_slots_.push_back(i);
  }
}

bool NativeKVEngine::adopt_ready(const std::vector<std::string>& keys,
                                 const std::vector<int64_t>& slots) {
  std::lock_guard<std::mutex> lk(mu_);
  if (closed_) {
    throw std::runtime_error("NativeKVEngine is shut down");
  }
  if (keys.size() != slots.size()) {
    return false;
  }
  // Validate the whole batch before touching any slot, so a bad entry leaves
  // the index, free list and LRU exactly as they were.
  std::unordered_set<std::string> seen_keys;
  seen_keys.reserve(keys.size());
  std::unordered_set<int> seen_slots;
  seen_slots.reserve(slots.size());
  std::vector<int> adopted;
  adopted.reserve(slots.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    if (!seen_keys.insert(keys[i]).second ||
        index_.find(keys[i]) != index_.end()) {
      return false;
    }
    if (slots[i] < 0 || slots[i] >= num_slots_) {
      return false;
    }
    const int slot = static_cast<int>(slots[i]);
    if (!seen_slots.insert(slot).second) {
      return false;
    }
    const Slot& sl = slots_[static_cast<size_t>(slot)];
    if (sl.state != kFree || sl.invalid || sl.in_lru || sl.refs != 0) {
      return false;
    }
    adopted.push_back(slot);
  }
  free_slots_.erase(
      std::remove_if(free_slots_.begin(), free_slots_.end(),
                     [&](int slot) { return seen_slots.count(slot) != 0; }),
      free_slots_.end());
  for (size_t i = 0; i < keys.size(); ++i) {
    Slot& sl = slots_[static_cast<size_t>(adopted[i])];
    sl.state = kReady;
    sl.invalid = false;
    sl.refs = 0;
    sl.key = keys[i];
    sl.generation = next_generation_++;
    index_.emplace(sl.key, adopted[i]);
    lru_push_back_locked(adopted[i]);
  }
  return true;
}

void NativeKVEngine::set_io_paused(bool pause_reads, bool pause_writes) {
  std::lock_guard<std::mutex> lk(mu_);
  pause_reads_ = pause_reads;
  pause_writes_ = pause_writes;
  cv_.notify_all();
}

void NativeKVEngine::shutdown() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) {
      return;
    }
    closed_ = true;
    stop_ = true;
    pause_reads_ = false;
    pause_writes_ = false;
    dispatch_parallel_reads_locked();
    cv_.notify_all();
  }
  for (auto& t : threads_) {
    if (t.joinable()) {
      t.join();
    }
  }
  threads_.clear();
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  for (auto& scratch : read_scratch_) {
    std::free(scratch.buf);
    scratch.buf = nullptr;
    scratch.size = 0;
  }
  for (auto& scratch : write_scratch_) {
    std::free(scratch.buf);
    scratch.buf = nullptr;
    scratch.size = 0;
  }
}

bool NativeKVEngine::closed() const {
  std::lock_guard<std::mutex> lk(mu_);
  return closed_;
}

EngineStats NativeKVEngine::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  EngineStats out = counters_;
  out.closed = closed_;
  out.paused_reads = pause_reads_;
  out.paused_writes = pause_writes_;
  out.ready_slots = 0;
  out.writing_slots = 0;
  out.pinned_slots = 0;
  out.free_slots = 0;
  for (const auto& sl : slots_) {
    if (sl.state == kReady) {
      out.ready_slots++;
    } else if (sl.state == kWriting) {
      out.writing_slots++;
    } else {
      out.free_slots++;
    }
    if (sl.refs > 0) {
      out.pinned_slots++;
    }
  }
  out.resident_bytes = out.ready_slots * slot_bytes_;
  out.inflight_read_jobs = inflight_read_;
  out.inflight_write_jobs = inflight_write_;
  out.queued_read_jobs = static_cast<int64_t>(read_q_.size());
  out.queued_write_jobs = static_cast<int64_t>(write_q_.size());
  out.pending_read_jobs = pending_read_;
  out.pending_write_jobs = pending_write_;
  out.parallel_read_jobs = parallel_read_job_count_;
  out.queued_read_tasks = static_cast<int64_t>(read_task_q_.size());
  out.running_read_tasks = running_read_tasks_;
  out.inflight_read_chunks = inflight_read_chunks_;
  out.inflight_read_bytes = inflight_read_bytes_;
  out.peak_inflight_read_chunks = peak_inflight_read_chunks_;
  out.peak_inflight_read_bytes = peak_inflight_read_bytes_;
  return out;
}

}  // namespace vllm_native_kv
